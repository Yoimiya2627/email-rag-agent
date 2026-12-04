"""Offline tests for Phase 3 W2 LLM specialist optimizations and streaming contracts."""
from __future__ import annotations

import ast
import copy
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import httpx
import pytest
from openai import APIStatusError, APITimeoutError

import config.settings as cfg
from agents import analyzer_agent, summarizer_agent, writer_agent
from agents.runtime import (
    ContextBudgetExceeded,
    RunCancelled,
    RunContext,
    RunDeadlineExceeded,
    use_run_context,
)
from core import generator
from core.evidence import text_hash
from core.memory import ConversationMemory
from core.model_errors import PermanentModelProviderError
from core.model_outcomes import ModelOutputError, outcome_metadata
from models.schemas import AgentRequest, SearchResult

REPO_ROOT = Path(__file__).resolve().parent.parent


def _delta(content=None, *, finish=None, reasoning=None, refusal=None, tool_calls=None):
    return NS(
        choices=[
            NS(
                delta=NS(
                    content=content,
                    reasoning_content=reasoning,
                    refusal=refusal,
                    tool_calls=tool_calls,
                ),
                finish_reason=finish,
            )
        ]
    )


def _usage_chunk():
    return NS(choices=[], usage=NS(prompt_tokens=10, completion_tokens=5, total_tokens=15))


class FakeStream:
    def __init__(self, chunks, *, fail=None, close_error=None):
        self._chunks = list(chunks)
        self._fail = fail
        self._close_error = close_error
        self.closed = 0

    def __iter__(self):
        for chunk in self._chunks:
            yield chunk
        if self._fail is not None:
            raise self._fail

    def close(self):
        self.closed += 1
        if self._close_error is not None:
            raise self._close_error


def _mock_client(return_value=None, *, side_effect=None):
    create = Mock(return_value=return_value, side_effect=side_effect)
    return NS(chat=NS(completions=NS(create=create)))


def _search_result(email_id="e1", chunk_id="c1", content="Quoted price is 500.", **metadata):
    meta = {
        "email_id": email_id,
        "sender": "alice@example.test",
        "date": "2026-09-01T10:00:00Z",
        "subject": "Quarterly budget",
        "index_generation": "g1",
        "source_sha256": text_hash(content),
        **metadata,
    }
    return SearchResult(
        email_id=email_id,
        chunk_id=chunk_id,
        content=content,
        score=0.95,
        metadata=meta,
    )


def _sample_stats():
    daily = [{"date": f"2026-08-{day:02d}", "count": (day % 5) + 1} for day in range(1, 31)]
    senders = [{"sender": f"user{i}@example.test", "count": 50 - i * 5} for i in range(1, 6)]
    return {
        "total_emails": 150,
        "top5_senders": senders,
        "label_distribution": {"work": 90, "finance": 40, "urgent": 20},
        "daily_counts": daily,
        "source_version": "gen-20260901-abcdef1234567890",
        "source_set_hash": "a" * 64,
        "coverage": {
            "scope": "indexed_filter_set",
            "indexed_email_total": 150,
            "matched_total": 150,
            "metadata_rows_scanned": 220,
            "complete_within_index_scope": True,
            "mailbox_complete": False,
            "missing_selected_ids": [],
            "filters": {"sender": "", "labels": [], "start_inclusive": None, "end_exclusive": None},
            "unread_attachments": 4,
            "attachment_inventory_unknown_emails": 2,
            "suspect_decode_emails": 1,
        },
        "date_bucketing": {
            "timezone": "UTC+08:00",
            "unknown_date_emails": 0,
            "naive_date_policy": "configured_timezone_ambiguous_dates_unknown",
        },
        "display_limits": {
            "senders": 5,
            "labels": 10,
            "active_dates": 30,
            "omitted_senders": 12,
            "omitted_labels": 0,
            "omitted_active_dates": 3,
        },
    }


def _sdk_404():
    return APIStatusError(
        "PRIVATE_SECRET_CANARY",
        response=httpx.Response(404, request=httpx.Request("POST", "https://offline.invalid/v1")),
        body={"secret": "PRIVATE_SECRET_CANARY"},
    )


# ── 1. core/generator.py: iter_stream_completion & compact divider ───────────


def test_iter_stream_completion_normal_flow_ignores_reasoning_and_closes():
    raw = FakeStream(
        [
            _delta(None, reasoning="private chain"),
            _delta("Hello"),
            _delta(", "),
            _delta("world!"),
            _delta(None, finish="stop"),
            _usage_chunk(),
        ]
    )
    tokens = list(generator.iter_stream_completion(raw))
    assert tokens == ["Hello", ", ", "world!"]
    assert raw.closed == 1


def test_iter_stream_completion_timeout_cancellation_and_api_timeout():
    # Expired run deadline closes stream and propagates RunDeadlineExceeded
    raw_expired = FakeStream([_delta("late"), _delta(None, finish="stop")])
    with use_run_context(RunContext(deadline=time.monotonic() - 1)):
        with pytest.raises(RunDeadlineExceeded):
            list(generator.iter_stream_completion(raw_expired))
    assert raw_expired.closed == 1

    # Cancelled run closes stream and propagates RunCancelled
    cancel = threading.Event()
    cancel.set()
    raw_cancelled = FakeStream([_delta("late"), _delta(None, finish="stop")])
    with use_run_context(RunContext(cancel_event=cancel)):
        with pytest.raises(RunCancelled):
            list(generator.iter_stream_completion(raw_cancelled))
    assert raw_cancelled.closed == 1

    # APITimeoutError propagates directly without being wrapped as ModelOutputError
    timeout_err = APITimeoutError(request=httpx.Request("POST", "https://offline.invalid/v1"))
    raw_api_timeout = FakeStream([_delta("partial")], fail=timeout_err)
    with pytest.raises(APITimeoutError):
        list(generator.iter_stream_completion(raw_api_timeout))
    assert raw_api_timeout.closed == 1


@pytest.mark.parametrize("finish", ["length", "content_filter", None])
def test_iter_stream_completion_truncation_raises_model_output_error(finish):
    raw = FakeStream([_delta("part-1 "), _delta("part-2"), _delta(None, finish=finish)])
    seen = []
    with pytest.raises(ModelOutputError) as caught:
        for tok in generator.iter_stream_completion(raw):
            seen.append(tok)
    assert "".join(seen) == "part-1 part-2"
    assert caught.value.partial_text == "part-1 part-2"
    assert caught.value.completion_status == "incomplete"
    assert caught.value.error_code == "model_output_incomplete"
    assert caught.value.finish_reason == (finish if finish in {"length", "content_filter"} else None)
    assert raw.closed == 1


def test_iter_stream_completion_empty_and_unexpected_stream_error():
    raw_empty = FakeStream([_delta("   "), _delta(None, finish="stop")])
    with pytest.raises(ModelOutputError) as caught:
        list(generator.iter_stream_completion(raw_empty))
    assert caught.value.error_code == "empty_model_response"
    assert caught.value.metadata["status"] == "empty_model_response"
    assert raw_empty.closed == 1

    raw_boom = FakeStream([_delta("abc")], fail=RuntimeError("transport reset"))
    with pytest.raises(ModelOutputError) as caught:
        list(generator.iter_stream_completion(raw_boom))
    assert caught.value.partial_text == "abc"
    assert caught.value.completion_status == "error"
    assert caught.value.error_code == "model_stream_failed"
    assert raw_boom.closed == 1


def test_iter_stream_completion_refusal_and_tool_calls_rejected():
    # Refusal with no content -> empty_model_response (never leaks refusal as answer)
    raw_refusal_only = FakeStream([_delta(None, refusal="I cannot comply"), _delta(None, finish="stop")])
    with pytest.raises(ModelOutputError) as caught:
        list(generator.iter_stream_completion(raw_refusal_only))
    assert caught.value.error_code == "empty_model_response"
    assert caught.value.partial_text == ""
    assert raw_refusal_only.closed == 1

    # Partial content + refusal with stop -> incomplete
    raw_refusal_partial = FakeStream(
        [_delta("partial"), _delta(None, refusal="blocked", finish="stop")]
    )
    with pytest.raises(ModelOutputError) as caught:
        list(generator.iter_stream_completion(raw_refusal_partial))
    assert caught.value.partial_text == "partial"
    assert caught.value.completion_status == "incomplete"
    assert caught.value.error_code == "model_output_incomplete"
    assert raw_refusal_partial.closed == 1

    # Partial content + tool_calls even if provider reports stop -> incomplete with tool_calls
    raw_tool_calls = FakeStream(
        [_delta("checking"), _delta(None, tool_calls=[NS(id="tc1")], finish="stop")]
    )
    with pytest.raises(ModelOutputError) as caught:
        list(generator.iter_stream_completion(raw_tool_calls))
    assert caught.value.partial_text == "checking"
    assert caught.value.completion_status == "incomplete"
    assert caught.value.finish_reason == "tool_calls"
    assert caught.value.error_code == "model_output_incomplete"
    assert raw_tool_calls.closed == 1


def test_iter_stream_completion_permanent_error_and_non_masking_close(caplog):
    # Permanent error must NOT be masked when close() fails
    perm = PermanentModelProviderError(404, "summarize")
    raw_perm = FakeStream(
        [_delta("partial")],
        fail=perm,
        close_error=RuntimeError("CLOSE_CANARY_SECRET"),
    )
    with pytest.raises(PermanentModelProviderError) as caught:
        list(generator.iter_stream_completion(raw_perm))
    assert caught.value is perm
    assert raw_perm.closed == 1
    assert "CLOSE_CANARY_SECRET" not in caplog.text

    # ModelOutputError (truncation) must NOT be masked when close() fails
    raw_trunc = FakeStream(
        [_delta("partial"), _delta(None, finish="length")],
        close_error=RuntimeError("CLOSE_FAILURE"),
    )
    with pytest.raises(ModelOutputError) as caught:
        list(generator.iter_stream_completion(raw_trunc))
    assert caught.value.finish_reason == "length"
    assert raw_trunc.closed == 1

    # Normal completion DOES propagate close() error when no active error exists
    raw_normal_close_fail = FakeStream(
        [_delta("ok"), _delta(None, finish="stop")],
        close_error=RuntimeError("cleanup failed"),
    )
    with pytest.raises(RuntimeError, match="cleanup failed"):
        list(generator.iter_stream_completion(raw_normal_close_fail))
    assert raw_normal_close_fail.closed == 1


def test_build_context_uses_compact_divider_and_preserves_coverage_json():
    r1 = _search_result("e1", "c1", "First body", attachments=[{"filename": "a.pdf", "status": "not_read"}])
    r2 = _search_result("e2", "c2", "Second body", attachments=[])
    rendered = generator.build_context([r1, r2])
    assert "\n\n---\n\n" in rendered
    assert "—" * 40 not in rendered
    # Default source_coverage JSON formatting with ": " spacing remains intact.
    assert '"unread_attachments": 1' in rendered
    assert '"unread_attachments": 0' in rendered


def test_stream_generate_delegates_to_iter_stream_completion(monkeypatch):
    called = []
    real_iter = generator.iter_stream_completion

    def spy_iter(stream, **kwargs):
        called.append(stream)
        return real_iter(stream, **kwargs)

    raw = FakeStream([_delta("tok1"), _delta("tok2"), _delta(None, finish="stop")])
    monkeypatch.setattr(generator, "_get_client", lambda: _mock_client(raw))
    monkeypatch.setattr(generator, "iter_stream_completion", spy_iter)

    assert list(generator.stream_generate("q", [_search_result()])) == ["tok1", "tok2"]
    assert len(called) == 1
    assert raw.closed == 1


# ── 2. agents/analyzer_agent.py: compact stats, prompt & streaming ───────────


def test_compact_stats_for_prompt_strips_hashes_compresses_kv_and_reduces_size():
    original = _sample_stats()
    snapshot = copy.deepcopy(original)

    compact = analyzer_agent._compact_stats_for_prompt(original)

    # Original stats must never be mutated.
    assert original == snapshot
    assert "source_set_hash" not in compact
    assert "source_version" not in compact
    assert compact["daily_counts"] == {row["date"]: row["count"] for row in original["daily_counts"]}
    assert compact["top5_senders"] == {row["sender"]: row["count"] for row in original["top5_senders"]}
    assert compact["coverage"] == original["coverage"]
    assert compact["date_bucketing"] == original["date_bucketing"]
    assert compact["display_limits"] == original["display_limits"]

    compact_json = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    verbose_json = json.dumps(original, ensure_ascii=False, indent=2)
    assert len(compact_json) < len(verbose_json) * 0.55

    # Defensive handling for varied/missing structures.
    assert analyzer_agent._compact_stats_for_prompt({"total_emails": 0}) == {"total_emails": 0}
    assert analyzer_agent._compact_stats_for_prompt(
        {"daily_counts": {"2026-09-01": 2}, "top5_senders": [("a@b", 3)]}
    ) == {"daily_counts": {"2026-09-01": 2}, "top5_senders": {"a@b": 3}}
    weird = {"daily_counts": [{"unexpected": 1}], "top5_senders": [{"bad": "shape"}]}
    assert analyzer_agent._compact_stats_for_prompt(weird) == weird


def test_analyzer_run_uses_compact_prompt_concise_rules_and_preserves_original_metadata(monkeypatch):
    stats = _sample_stats()
    snapshot = copy.deepcopy(stats)
    reply = NS(choices=[NS(finish_reason="stop", message=NS(content="共150封邮件，峰值在8月。"))])
    model = _mock_client(reply)
    monkeypatch.setattr(analyzer_agent, "OpenAI", Mock(return_value=model))
    monkeypatch.setattr(analyzer_agent, "compute_email_stats", lambda: stats)

    resp = analyzer_agent.AnalyzerAgent().run(AgentRequest(query="分析一下邮件分布"))

    sent = model.chat.completions.create.call_args.kwargs["messages"]
    system_prompt = sent[0]["content"]
    user_prompt = sent[-1]["content"]

    # Concise decode guidance + all original honesty/coverage/truthfulness rules preserved.
    assert "结论先行" in system_prompt
    assert "逐日明细" in system_prompt
    assert "coverage" in system_prompt
    assert "未读附件" in system_prompt
    assert "解码疑点" in system_prompt
    assert "日期较新" in system_prompt

    # Prompt omits hashes and uses compact JSON.
    assert stats["source_set_hash"] not in user_prompt
    assert stats["source_version"] not in user_prompt
    assert '"2026-08-01":2' in user_prompt
    assert '"user1@example.test":45' in user_prompt
    assert "\n  " not in user_prompt

    # Original stats untouched and preserved in metadata.
    assert stats == snapshot
    assert resp.metadata["source_set_hash"] == snapshot["source_set_hash"]
    assert resp.metadata["source_version"] == snapshot["source_version"]
    assert resp.metadata["daily_counts"] == snapshot["daily_counts"]
    assert resp.metadata["top5_senders"] == snapshot["top5_senders"]
    assert resp.metadata["status"] == "success"
    assert resp.metadata["finish_reason"] == "stop"


@pytest.mark.parametrize("request_arg", [AgentRequest(query="统计发件人"), "统计发件人"])
def test_analyzer_stream_run_streams_tokens_and_preserves_stats(monkeypatch, request_arg):
    stats = _sample_stats()
    snapshot = copy.deepcopy(stats)
    raw = FakeStream([_delta("结论："), _delta("共150封。"), _delta(None, finish="stop")])
    model = _mock_client(raw)
    monkeypatch.setattr(analyzer_agent, "OpenAI", Mock(return_value=model))
    monkeypatch.setattr(analyzer_agent, "compute_email_stats", lambda: stats)

    handle = analyzer_agent.AnalyzerAgent().stream_run(request_arg)
    assert handle.sources == []
    assert handle.base_metadata == snapshot
    # Stream is lazy: provider not called until tokens are consumed.
    assert model.chat.completions.create.call_count == 0

    tokens = list(handle.tokens)
    assert tokens == ["结论：", "共150封。"]
    assert raw.closed == 1
    assert model.chat.completions.create.call_args.kwargs["stream"] is True

    resp = handle.finish("".join(tokens))
    assert resp.answer == "结论：共150封。"
    assert resp.sources == []
    assert resp.metadata["source_set_hash"] == snapshot["source_set_hash"]
    assert resp.metadata["daily_counts"] == snapshot["daily_counts"]
    assert resp.metadata["status"] == "success"
    assert resp.metadata["finish_reason"] == "stop"
    assert stats == snapshot


def test_analyzer_stream_run_preserves_base_metadata_on_model_output_error(monkeypatch):
    stats = _sample_stats()
    raw = FakeStream([_delta("半截统计"), _delta(None, finish="length")])
    model = _mock_client(raw)
    monkeypatch.setattr(analyzer_agent, "OpenAI", Mock(return_value=model))
    monkeypatch.setattr(analyzer_agent, "compute_email_stats", lambda: stats)

    handle = analyzer_agent.AnalyzerAgent().stream_run(AgentRequest(query="分析"))
    with pytest.raises(ModelOutputError) as caught:
        list(handle.tokens)
    merged = {**handle.base_metadata, **caught.value.metadata}
    assert merged["total_emails"] == stats["total_emails"]
    assert merged["source_set_hash"] == stats["source_set_hash"]
    assert merged["daily_counts"] == stats["daily_counts"]
    assert merged["status"] == "incomplete"
    assert merged["finish_reason"] == "length"
    assert raw.closed == 1


# ── 3. agents/summarizer_agent.py: streaming, evidence & retrieve compat ─────


def test_summarizer_stream_run_evidence_visibility_only_after_completion(monkeypatch):
    row = _search_result("e1", "c1", "Budget approved for Q3.")
    raw = FakeStream([_delta("1. "), _delta("核心议题：Q3预算。"), _delta(None, finish="stop")])
    model = _mock_client(raw)
    run = RunContext()
    monkeypatch.setattr(summarizer_agent, "OpenAI", Mock(return_value=model))
    monkeypatch.setattr(summarizer_agent, "retrieve", lambda *args, **kwargs: [row])

    with use_run_context(run):
        handle = summarizer_agent.SummarizerAgent().stream_run(AgentRequest(query="总结Q3预算"))
        # Must NOT pre-populate model_visible_evidence before create_completion succeeds.
        assert "model_visible_evidence" not in handle.base_metadata
        assert handle.base_metadata["sources_kind"] == "retrieved_candidates"
        assert handle.base_metadata["coverage"]["selected_chunks"] == 1
        assert handle.sources == [row]
        assert run.generation_evidence_refs == []

        tokens = list(handle.tokens)
        assert tokens == ["1. ", "核心议题：Q3预算。"]
        assert len(run.generation_evidence_refs) == 1
        assert "model_visible_evidence" not in handle.base_metadata

        resp = handle.finish("".join(tokens))

    assert resp.answer == "1. 核心议题：Q3预算。"
    assert resp.sources == [row]
    assert resp.metadata["model_visible_evidence"] == run.generation_evidence_refs
    assert resp.metadata["status"] == "success"
    assert resp.metadata["finish_reason"] == "stop"
    assert raw.closed == 1


def test_summarizer_stream_run_does_not_claim_evidence_when_create_completion_fails(monkeypatch):
    row = _search_result("e1", "c1", "Sensitive proposal")
    model = _mock_client(side_effect=RuntimeError("offline failure"))
    run = RunContext()
    monkeypatch.setattr(summarizer_agent, "OpenAI", Mock(return_value=model))
    monkeypatch.setattr(summarizer_agent, "retrieve", lambda *args, **kwargs: [row])

    with use_run_context(run):
        handle = summarizer_agent.SummarizerAgent().stream_run(AgentRequest(query="总结"))
        assert "model_visible_evidence" not in handle.base_metadata
        with pytest.raises(RuntimeError, match="offline failure"):
            list(handle.tokens)
        assert run.generation_evidence_refs == []
        assert "model_visible_evidence" not in handle.base_metadata
        # Even if finish() is called defensively after failure, it must not fabricate visibility.
        failed_resp = handle.finish("")
        assert "model_visible_evidence" not in failed_resp.metadata

    # Context budget rejection before provider call also leaves evidence empty.
    tiny = RunContext(context_char_limit=10)
    model_budget = _mock_client(FakeStream([_delta("x"), _delta(None, finish="stop")]))
    monkeypatch.setattr(summarizer_agent, "OpenAI", Mock(return_value=model_budget))
    with use_run_context(tiny), pytest.raises(ContextBudgetExceeded):
        summarizer_agent.SummarizerAgent().stream_run(AgentRequest(query="总结"))
    assert tiny.generation_evidence_refs == []
    assert model_budget.chat.completions.create.call_count == 0


def test_summarizer_stream_run_preserves_base_metadata_on_model_output_error(monkeypatch):
    row = _search_result("e1", "c1", "Project update")
    raw = FakeStream([_delta("1. 半截摘要"), _delta(None, finish="length")])
    model = _mock_client(raw)
    run = RunContext()
    monkeypatch.setattr(summarizer_agent, "OpenAI", Mock(return_value=model))
    monkeypatch.setattr(summarizer_agent, "retrieve", lambda *args, **kwargs: [row])

    with use_run_context(run):
        handle = summarizer_agent.SummarizerAgent().stream_run(AgentRequest(query="总结项目"))
        with pytest.raises(ModelOutputError) as caught:
            list(handle.tokens)
    merged = {**handle.base_metadata, **caught.value.metadata}
    assert merged["sources_kind"] == "retrieved_candidates"
    assert merged["coverage"]["mailbox_complete"] is False
    assert merged["citation_check"] == "identity_only_not_entailment"
    assert "model_visible_evidence" not in handle.base_metadata
    assert merged["status"] == "incomplete"
    assert merged["finish_reason"] == "length"
    assert len(run.generation_evidence_refs) == 1
    assert raw.closed == 1


def test_summarizer_stream_run_empty_retrieval_deterministic_fast_path(monkeypatch):
    model = _mock_client(side_effect=AssertionError("LLM must not be called"))
    monkeypatch.setattr(summarizer_agent, "OpenAI", Mock(return_value=model))
    monkeypatch.setattr(summarizer_agent, "retrieve", lambda *args, **kwargs: [])

    agent = summarizer_agent.SummarizerAgent()
    sync_resp = agent.run(AgentRequest(query="找不到邮件"))
    handle = agent.stream_run(AgentRequest(query="找不到邮件"))

    tokens = list(handle.tokens)
    assert tokens == [sync_resp.answer]
    assert handle.sources == []
    assert handle.base_metadata == {}
    stream_resp = handle.finish("".join(tokens))
    assert stream_resp.answer == sync_resp.answer
    assert stream_resp.sources == sync_resp.sources
    assert stream_resp.metadata == sync_resp.metadata
    assert outcome_metadata(stream_resp.answer)["status"] == "success"
    assert model.chat.completions.create.call_count == 0


def test_summarizer_strict_retrieve_signature_and_optional_query_params(monkeypatch):
    calls = []

    def strict_retrieve(query, *, filters=None, top_n=None, fetch_k=None, history=None):
        calls.append((query, filters, top_n, fetch_k, history))
        return []

    model = _mock_client()
    monkeypatch.setattr(summarizer_agent, "OpenAI", Mock(return_value=model))
    monkeypatch.setattr(summarizer_agent, "retrieve", strict_retrieve)

    agent = summarizer_agent.SummarizerAgent()
    # Neither run() nor stream_run() may pass rewritten_query=None or reference_time=None.
    agent.run(AgentRequest(query="q1"))
    agent.run(AgentRequest(query="q2"), rewritten_query=None, reference_time=None)
    list(agent.stream_run(AgentRequest(query="q3"), rewritten_query=None, reference_time=None).tokens)
    assert [c[0] for c in calls] == ["q1", "q2", "q3"]

    # When provided (non-None), both optional params are forwarded.
    forwarded = []

    def flexible_retrieve(query, **kwargs):
        forwarded.append((query, kwargs))
        return []

    monkeypatch.setattr(summarizer_agent, "retrieve", flexible_retrieve)
    ref_time = datetime(2026, 9, 1, 8, 0, tzinfo=timezone.utc)
    agent.run(AgentRequest(query="q4"), rewritten_query="expanded q4", reference_time=ref_time)
    list(agent.stream_run(AgentRequest(query="q5"), rewritten_query="expanded q5", reference_time=ref_time).tokens)
    assert forwarded[0][1]["rewritten_query"] == "expanded q4"
    assert forwarded[0][1]["reference_time"] == ref_time
    assert forwarded[1][1]["rewritten_query"] == "expanded q5"
    assert forwarded[1][1]["reference_time"] == ref_time


# ── 4. agents/writer_agent.py: streaming, fast paths & retrieve compat ───────


def test_writer_stream_run_incremental_tokens_coverage_evidence_and_error(monkeypatch):
    row = _search_result(
        "e1",
        "c1",
        "Please confirm the attached quote.",
        attachments=[{"filename": "quote.pdf", "status": "not_read"}],
    )
    email = {
        "email_id": "e1",
        "sender": "alice@example.test",
        "date": "2026-09-01T10:00:00Z",
        "subject": "Quote",
        "body": row.content,
        "chunks": [row.model_dump()],
    }
    raw = FakeStream([_delta("您好，"), _delta("附件条款需先核对。"), _delta(None, finish="stop")])
    model = _mock_client(raw)
    run = RunContext()
    memory = ConversationMemory()
    memory.add("user", "请保持礼貌。")
    memory.add("assistant", "好的。")

    monkeypatch.setattr(writer_agent, "retrieve", lambda *args, **kwargs: [row])
    monkeypatch.setattr(writer_agent, "get_indexed_email", lambda eid: email)
    monkeypatch.setattr(writer_agent, "_get_client", lambda: model)

    with use_run_context(run):
        handle = writer_agent.WriterAgent().stream_run(
            AgentRequest(query="查找报价邮件"),
            memory=memory,
            instruction="礼貌说明待核对附件",
        )
        assert handle.sources == [row]
        assert handle.base_metadata["coverage"]["unread_attachments"] == 1
        assert run.generation_evidence_refs == []

        tokens = list(handle.tokens)
        assert tokens == ["您好，", "附件条款需先核对。"]
        assert len(run.generation_evidence_refs) == 1
        resp = handle.finish("".join(tokens))

    sent = model.chat.completions.create.call_args.kwargs["messages"]
    assert sent[1:-1] == memory.to_messages()
    assert '"unread_attachments": 1' in sent[-1]["content"]
    assert "礼貌说明待核对附件" in sent[-1]["content"]
    assert resp.answer == "您好，附件条款需先核对。"
    assert resp.sources == [row]
    assert resp.metadata["coverage"]["unread_attachments"] == 1
    assert resp.metadata["status"] == "success"
    assert resp.metadata["finish_reason"] == "stop"
    assert raw.closed == 1

    # ModelOutputError preserves coverage via handle.base_metadata.
    raw_trunc = FakeStream([_delta("您好，"), _delta(None, finish="length")])
    monkeypatch.setattr(writer_agent, "_get_client", lambda: _mock_client(raw_trunc))
    handle_err = writer_agent.WriterAgent().stream_run(AgentRequest(query="回复报价"))
    with pytest.raises(ModelOutputError) as caught:
        list(handle_err.tokens)
    merged = {**handle_err.base_metadata, **caught.value.metadata}
    assert merged["coverage"]["unread_attachments"] == 1
    assert merged["status"] == "incomplete"
    assert merged["finish_reason"] == "length"
    assert raw_trunc.closed == 1


def test_writer_stream_run_deterministic_fast_paths(monkeypatch):
    model = _mock_client(side_effect=AssertionError("LLM must not be called"))
    monkeypatch.setattr(writer_agent, "_get_client", lambda: model)

    # Path A: empty retrieval
    load_mock = Mock(side_effect=AssertionError("get_indexed_email must not be called"))
    monkeypatch.setattr(writer_agent, "retrieve", lambda *args, **kwargs: [])
    monkeypatch.setattr(writer_agent, "get_indexed_email", load_mock)

    agent = writer_agent.WriterAgent()
    sync_empty = agent.run(AgentRequest(query="回复"))
    handle_empty = agent.stream_run(AgentRequest(query="回复"))
    tokens_empty = list(handle_empty.tokens)
    assert tokens_empty == [sync_empty.answer]
    assert handle_empty.sources == []
    assert handle_empty.base_metadata == {}
    resp_empty = handle_empty.finish("".join(tokens_empty))
    assert resp_empty.answer == sync_empty.answer
    assert resp_empty.sources == sync_empty.sources
    assert resp_empty.metadata == sync_empty.metadata
    assert outcome_metadata(resp_empty.answer)["status"] == "success"

    # Path B: target email unavailable
    row = _search_result("e-missing", "c1", "gone")
    monkeypatch.setattr(writer_agent, "retrieve", lambda *args, **kwargs: [row])
    monkeypatch.setattr(writer_agent, "get_indexed_email", lambda eid: {"error": "not found"})

    sync_missing = agent.run(AgentRequest(query="回复"))
    handle_missing = agent.stream_run(AgentRequest(query="回复"))
    tokens_missing = list(handle_missing.tokens)
    assert tokens_missing == [sync_missing.answer]
    assert handle_missing.sources == []
    assert handle_missing.base_metadata == {}
    resp_missing = handle_missing.finish("".join(tokens_missing))
    assert resp_missing.answer == sync_missing.answer
    assert resp_missing.sources == sync_missing.sources
    assert resp_missing.metadata == sync_missing.metadata
    assert outcome_metadata(resp_missing.answer)["status"] == "success"
    assert model.chat.completions.create.call_count == 0


def test_writer_strict_retrieve_signature_and_optional_query_params(monkeypatch):
    calls = []

    def strict_retrieve(query, *, filters=None, top_n=None, fetch_k=None, history=None):
        calls.append((query, filters, top_n, fetch_k, history))
        return []

    monkeypatch.setattr(writer_agent, "retrieve", strict_retrieve)

    agent = writer_agent.WriterAgent()
    agent.run(AgentRequest(query="w1"))
    agent.run(AgentRequest(query="w2"), rewritten_query=None, reference_time=None)
    list(agent.stream_run(AgentRequest(query="w3"), rewritten_query=None, reference_time=None).tokens)
    assert [c[0] for c in calls] == ["w1", "w2", "w3"]

    forwarded = []

    def flexible_retrieve(query, **kwargs):
        forwarded.append((query, kwargs))
        return []

    monkeypatch.setattr(writer_agent, "retrieve", flexible_retrieve)
    ref_time = datetime(2026, 9, 2, 8, 0, tzinfo=timezone.utc)
    agent.run(AgentRequest(query="w4"), rewritten_query="expanded w4", reference_time=ref_time)
    list(agent.stream_run(AgentRequest(query="w5"), rewritten_query="expanded w5", reference_time=ref_time).tokens)
    assert forwarded[0][1]["rewritten_query"] == "expanded w4"
    assert forwarded[0][1]["reference_time"] == ref_time
    assert forwarded[1][1]["rewritten_query"] == "expanded w5"
    assert forwarded[1][1]["reference_time"] == ref_time


# ── 5. Sentinels & Python 3.10 AST compatibility ─────────────────────────────


def test_sentinels_exposed_consistently_and_detect_monkeypatch(monkeypatch):
    assert analyzer_agent.AnalyzerAgent._REAL_RUN is analyzer_agent.AnalyzerAgent.run
    assert analyzer_agent._REAL_RUN is analyzer_agent.AnalyzerAgent.run
    assert analyzer_agent.AnalyzerAgent()._REAL_RUN is analyzer_agent.AnalyzerAgent.run

    assert summarizer_agent.SummarizerAgent._REAL_RUN is summarizer_agent.SummarizerAgent.run
    assert summarizer_agent._REAL_RUN is summarizer_agent.SummarizerAgent.run
    assert summarizer_agent.SummarizerAgent()._REAL_RUN is summarizer_agent.SummarizerAgent.run

    assert writer_agent.WriterAgent._REAL_RUN is writer_agent.WriterAgent.run
    assert writer_agent._REAL_RUN is writer_agent.WriterAgent.run
    assert writer_agent.WriterAgent()._REAL_RUN is writer_agent.WriterAgent.run

    assert writer_agent._REAL_DRAFT_REPLY is writer_agent.draft_reply_for_email
    assert writer_agent.WriterAgent._REAL_DRAFT_REPLY is writer_agent.draft_reply_for_email
    assert writer_agent.WriterAgent()._REAL_DRAFT_REPLY is writer_agent.draft_reply_for_email

    # Monkeypatching .run or draft_reply_for_email is detected cleanly via sentinels.
    monkeypatch.setattr(analyzer_agent.AnalyzerAgent, "run", lambda self, req, memory=None: None)
    monkeypatch.setattr(summarizer_agent.SummarizerAgent, "run", lambda self, req, memory=None: None)
    monkeypatch.setattr(writer_agent.WriterAgent, "run", lambda self, req, memory=None: None)
    monkeypatch.setattr(writer_agent, "draft_reply_for_email", lambda email, instruction="", **kw: "patched")

    assert analyzer_agent.AnalyzerAgent.run is not analyzer_agent.AnalyzerAgent._REAL_RUN
    assert summarizer_agent.SummarizerAgent.run is not summarizer_agent.SummarizerAgent._REAL_RUN
    assert writer_agent.WriterAgent.run is not writer_agent.WriterAgent._REAL_RUN
    assert writer_agent.draft_reply_for_email is not writer_agent._REAL_DRAFT_REPLY
    assert writer_agent.draft_reply_for_email is not writer_agent.WriterAgent._REAL_DRAFT_REPLY


def test_specialist_stream_early_close_closes_provider_stream(monkeypatch):
    # Analyzer early close
    raw_a = FakeStream([_delta("t1"), _delta("t2"), _delta(None, finish="stop")])
    monkeypatch.setattr(analyzer_agent, "OpenAI", Mock(return_value=_mock_client(raw_a)))
    monkeypatch.setattr(analyzer_agent, "compute_email_stats", lambda: {"total_emails": 1})
    h_a = analyzer_agent.AnalyzerAgent().stream_run(AgentRequest(query="stats"))
    assert next(h_a.tokens) == "t1"
    h_a.tokens.close()
    assert raw_a.closed == 1

    # Summarizer early close
    row = _search_result("e1", "c1", "body")
    raw_s = FakeStream([_delta("s1"), _delta("s2"), _delta(None, finish="stop")])
    monkeypatch.setattr(summarizer_agent, "OpenAI", Mock(return_value=_mock_client(raw_s)))
    monkeypatch.setattr(summarizer_agent, "retrieve", lambda *args, **kwargs: [row])
    h_s = summarizer_agent.SummarizerAgent().stream_run(AgentRequest(query="sum"))
    assert next(h_s.tokens) == "s1"
    h_s.tokens.close()
    assert raw_s.closed == 1

    # Writer early close
    email = {"email_id": "e1", "body": row.content, "chunks": [row.model_dump()]}
    raw_w = FakeStream([_delta("w1"), _delta("w2"), _delta(None, finish="stop")])
    monkeypatch.setattr(writer_agent, "retrieve", lambda *args, **kwargs: [row])
    monkeypatch.setattr(writer_agent, "get_indexed_email", lambda eid: email)
    monkeypatch.setattr(writer_agent, "_get_client", lambda: _mock_client(raw_w))
    h_w = writer_agent.WriterAgent().stream_run(AgentRequest(query="reply"))
    assert next(h_w.tokens) == "w1"
    h_w.tokens.close()
    assert raw_w.closed == 1


def test_w2_files_parse_with_python_310_ast():
    w2_files = [
        REPO_ROOT / "core" / "generator.py",
        REPO_ROOT / "agents" / "analyzer_agent.py",
        REPO_ROOT / "agents" / "summarizer_agent.py",
        REPO_ROOT / "agents" / "writer_agent.py",
        REPO_ROOT / "tests" / "test_perf_llm_specialists.py",
    ]
    for path in w2_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path), feature_version=(3, 10))
        assert isinstance(tree, ast.Module)
