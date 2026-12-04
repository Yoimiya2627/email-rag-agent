"""Offline API/SSE tests for Phase 3 W5: unified planner wiring, pre-context plan
reuse with context-consistency guard, and full-intent specialist streaming.
"""
from __future__ import annotations

import ast
import copy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest

import agents.analyzer_agent as analyzer_mod
import agents.coordinator as coord_mod
import agents.mailbox_status_agent as status_mod
import agents.retriever_agent as retriever_mod
import agents.summarizer_agent as summarizer_mod
import agents.writer_agent as writer_mod
import api.main as api
from api.sessions import SessionStore
import config.settings as cfg
import core.generator as generator_mod
import core.pipeline as pipeline_mod
from core.evidence import text_hash
from frontend.client import StreamAccumulator
from models.schemas import AgentResponse, IntentType, SearchResult

REPO_ROOT = Path(__file__).resolve().parent.parent


def _reply(content, *, finish="stop", reasoning=None, tool_calls=None, refusal=None):
    return NS(
        choices=[
            NS(
                finish_reason=finish,
                message=NS(
                    content=content,
                    reasoning_content=reasoning,
                    tool_calls=tool_calls,
                    refusal=refusal,
                ),
            )
        ]
    )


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


class FakeStream:
    def __init__(self, chunks, *, fail=None):
        self._chunks = list(chunks)
        self._fail = fail
        self.closed = 0

    def __iter__(self):
        for chunk in self._chunks:
            yield chunk
        if self._fail is not None:
            raise self._fail

    def close(self):
        self.closed += 1


def _mock_client(return_value=None, *, side_effect=None):
    create = Mock(return_value=return_value, side_effect=side_effect)
    return NS(chat=NS(completions=NS(create=create)))


def _hit(email_id="e1", chunk_id="e1_0", content="星舟项目预算已批准为5000元。", **metadata):
    meta = {
        "email_id": email_id,
        "sender": "alice@example.test",
        "date": "2026-09-10T10:00:00+08:00",
        "subject": "星舟项目预算",
        "labels": '["财务"]',
        "index_generation": "g1",
        "source_sha256": text_hash(content),
        **metadata,
    }
    return SearchResult(
        chunk_id=chunk_id,
        email_id=email_id,
        content=content,
        score=0.95,
        metadata=meta,
    )


def _sample_stats():
    daily = [{"date": f"2026-08-{day:02d}", "count": (day % 5) + 1} for day in range(1, 15)]
    senders = [{"sender": f"user{i}@example.test", "count": 40 - i * 5} for i in range(1, 6)]
    return {
        "total_emails": 120,
        "top5_senders": senders,
        "label_distribution": {"work": 80, "finance": 40},
        "daily_counts": daily,
        "source_version": "gen-20260910-abcdef1234567890",
        "source_set_hash": "b" * 64,
        "coverage": {
            "scope": "indexed_filter_set",
            "indexed_email_total": 120,
            "matched_total": 120,
            "metadata_rows_scanned": 180,
            "complete_within_index_scope": True,
            "mailbox_complete": False,
            "missing_selected_ids": [],
            "filters": {"sender": "", "labels": [], "start_inclusive": None, "end_exclusive": None},
            "unread_attachments": 2,
            "attachment_inventory_unknown_emails": 1,
            "suspect_decode_emails": 0,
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
            "omitted_senders": 3,
            "omitted_labels": 0,
            "omitted_active_dates": 0,
        },
    }


def _parse_sse(response) -> dict:
    assert response.status_code == 200, response.text
    events = []
    done = False
    acc = StreamAccumulator()
    for line in response.text.splitlines():
        if not line.startswith("data: "):
            continue
        raw = line[6:]
        if raw == "[DONE]":
            done = True
            acc.feed("[DONE]")
            continue
        payload = json.loads(raw)
        events.append(payload)
        acc.feed(payload)
    tokens = [ev["token"] for ev in events if "token" in ev]
    intents = [ev["intent"] for ev in events if "intent" in ev]
    terminal = next((ev for ev in reversed(events) if "metadata" in ev), None)
    return {
        "events": events,
        "tokens": tokens,
        "intents": intents,
        "terminal": terminal,
        "done": done,
        "result": acc.result(),
    }


@pytest.fixture(autouse=True)
def _isolated_api_defaults(monkeypatch, tmp_path):
    store = SessionStore(path=tmp_path / "sessions.sqlite3")
    monkeypatch.setattr(api, "sessions", store)
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "local")
    monkeypatch.setattr(cfg, "ENABLE_UNIFIED_QUERY_PLANNER", True, raising=False)
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", True, raising=False)
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", True)
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
    monkeypatch.setattr(cfg, "ENABLE_CONTEXT_SUMMARY", False)
    monkeypatch.setattr(cfg, "ENABLE_CONTEXT_CANDIDATES", False)
    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(cfg, "DEEPSEEK_THINKING_MODE", "disabled", raising=False)
    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", "", raising=False)
    monkeypatch.setattr(cfg, "MODEL_REVISION", None, raising=False)
    monkeypatch.setattr(cfg, "MODEL_CONTEXT_PROFILES", {}, raising=False)
    monkeypatch.setattr(cfg, "AGENT_RUN_TIMEOUT", 60.0)
    monkeypatch.setattr(cfg, "LLM_TIMEOUT", 30)
    return store


# ── 1. /chat/stream RETRIEVE: 2 LLM calls (not 4) + monkeypatch fallbacks ────


def test_chat_stream_retrieve_executes_two_llm_calls_not_four(monkeypatch):
    fixed_now = datetime(2026, 9, 10, 14, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", False)

    hit = _hit()
    planner_client = _mock_client(
        _reply('{"intent":"retrieve","query":"星舟项目预算","sender":"alice","date_hint":"","labels":[]}')
    )
    raw_stream = FakeStream(
        [_delta("星舟项目"), _delta("预算为5000元"), _delta("[e1#e1_0]。"), _delta(None, finish="stop")]
    )
    gen_client = _mock_client(raw_stream)
    forbidden_pipeline = Mock(side_effect=AssertionError("pipeline LLM must not run when plan_query seeded filters"))

    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_client)
    monkeypatch.setattr(generator_mod, "_get_client", lambda: gen_client)
    monkeypatch.setattr(pipeline_mod, "_get_client", forbidden_pipeline)
    monkeypatch.setattr(pipeline_mod, "hybrid_search", lambda q, top_k=None, filters=None: [hit])
    monkeypatch.setattr(pipeline_mod, "rerank", lambda q, rows, top_n=None: rows[:top_n])

    prepare_calls = []
    real_prepare = retriever_mod.RetrieverAgent.prepare_contexts

    def spy_prepare(self, query, **kwargs):
        prepare_calls.append((query, dict(kwargs)))
        return real_prepare(self, query, **kwargs)

    monkeypatch.setattr(retriever_mod.RetrieverAgent, "prepare_contexts", spy_prepare)

    response = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "找一下alice发来的星舟项目预算邮件", "session_id": "ret-2calls"},
    )
    parsed = _parse_sse(response)

    assert parsed["done"] is True
    assert parsed["intents"] == ["retrieve"]
    assert parsed["tokens"] == ["星舟项目", "预算为5000元", "[e1#e1_0]。"]
    assert parsed["result"]["answer"] == "星舟项目预算为5000元[e1#e1_0]。"
    assert parsed["terminal"]["sources"][0]["email_id"] == "e1"
    assert parsed["terminal"]["metadata"]["status"] == "success"
    assert parsed["terminal"]["metadata"]["completion_status"] == "complete"
    assert len(parsed["terminal"]["metadata"]["model_visible_evidence"]) == 1
    assert raw_stream.closed == 1

    # Exactly 2 LLM calls total: plan_query (1) + stream_generate (1), 0 in pipeline!
    assert planner_client.chat.completions.create.call_count == 1
    assert gen_client.chat.completions.create.call_count == 1
    forbidden_pipeline.assert_not_called()

    assert len(prepare_calls) == 1
    assert prepare_calls[0][1]["filters"] == {
        "query": "星舟项目预算",
        "sender": "alice",
        "date_hint": "",
        "labels": [],
    }
    assert prepare_calls[0][1]["rewritten_query"] == "星舟项目预算"
    assert prepare_calls[0][1]["reference_time"] == fixed_now

    # Committed cleanly to session history
    with api.sessions.turn("local", "ret-2calls") as memory:
        assert memory.to_messages()[-1] == {
            "role": "assistant",
            "content": "星舟项目预算为5000元[e1#e1_0]。",
        }


def test_chat_stream_retrieve_respects_patched_pipeline_extract_filters(monkeypatch):
    hit = _hit()
    planner_client = _mock_client(
        _reply('{"intent":"retrieve","query":"预算","sender":"","date_hint":"","labels":[]}')
    )
    raw_stream = FakeStream([_delta("回答"), _delta(None, finish="stop")])
    gen_client = _mock_client(raw_stream)
    extracted = []

    def fake_extract(q, **kwargs):
        extracted.append(q)
        return {"query": q, "sender": "", "date_hint": "", "labels": []}

    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_client)
    monkeypatch.setattr(generator_mod, "_get_client", lambda: gen_client)
    monkeypatch.setattr(pipeline_mod, "extract_filters", fake_extract)
    monkeypatch.setattr(pipeline_mod, "rewrite_query", lambda q, history=None: q)
    monkeypatch.setattr(pipeline_mod, "hybrid_search", lambda q, top_k=None, filters=None: [hit])
    monkeypatch.setattr(pipeline_mod, "rerank", lambda q, rows, top_n=None: rows[:top_n])

    response = TestClient(api.app).post("/chat/stream", json={"query": "找预算邮件", "session_id": "ret-fb"})
    parsed = _parse_sse(response)
    assert parsed["done"] is True
    assert parsed["tokens"] == ["回答"]
    assert extracted == ["找预算邮件"]


# ── 2. /chat/stream ANALYZE: incremental tokens, full stats, ModelOutputError ─


def test_chat_stream_analyze_streams_tokens_preserves_full_stats_and_merges_on_error(monkeypatch):
    stats = _sample_stats()
    snapshot = copy.deepcopy(stats)
    monkeypatch.setattr(analyzer_mod, "compute_email_stats", lambda: stats)

    # Normal incremental streaming
    planner_ok = _mock_client(_reply('{"intent":"analyze"}'))
    raw_ok = FakeStream([_delta("结论："), _delta("共120封邮件，"), _delta("主要来自user1。"), _delta(None, finish="stop")])
    analyze_ok = _mock_client(raw_ok)
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_ok)
    monkeypatch.setattr(analyzer_mod, "OpenAI", Mock(return_value=analyze_ok))

    resp_ok = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "分析一下邮件统计分布", "session_id": "ana-ok"},
    )
    parsed_ok = _parse_sse(resp_ok)

    assert parsed_ok["done"] is True
    assert parsed_ok["intents"] == ["analyze"]
    assert parsed_ok["tokens"] == ["结论：", "共120封邮件，", "主要来自user1。"]
    assert parsed_ok["result"]["answer"] == "结论：共120封邮件，主要来自user1。"
    assert parsed_ok["terminal"]["sources"] == []
    meta_ok = parsed_ok["terminal"]["metadata"]
    assert meta_ok["status"] == "success"
    assert meta_ok["completion_status"] == "complete"
    assert meta_ok["finish_reason"] == "stop"
    assert meta_ok["total_emails"] == snapshot["total_emails"]
    assert meta_ok["source_set_hash"] == snapshot["source_set_hash"]
    assert meta_ok["source_version"] == snapshot["source_version"]
    assert meta_ok["daily_counts"] == snapshot["daily_counts"]
    assert meta_ok["top5_senders"] == snapshot["top5_senders"]
    assert meta_ok["coverage"] == snapshot["coverage"]
    assert stats == snapshot
    assert raw_ok.closed == 1
    assert planner_ok.chat.completions.create.call_count == 1
    assert analyze_ok.chat.completions.create.call_count == 1
    assert analyze_ok.chat.completions.create.call_args.kwargs["stream"] is True

    # ModelOutputError (truncated finish_reason="length") MUST merge base stats with exc.metadata
    planner_err = _mock_client(_reply('{"intent":"analyze"}'))
    raw_err = FakeStream([_delta("半截统计"), _delta(None, finish="length")])
    analyze_err = _mock_client(raw_err)
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_err)
    monkeypatch.setattr(analyzer_mod, "OpenAI", Mock(return_value=analyze_err))

    resp_err = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "分析一下邮件统计分布", "session_id": "ana-err"},
    )
    parsed_err = _parse_sse(resp_err)

    assert parsed_err["done"] is True
    assert parsed_err["tokens"] == ["半截统计"]
    assert parsed_err["terminal"]["error"]
    meta_err = parsed_err["terminal"]["metadata"]
    assert meta_err["status"] == "incomplete"
    assert meta_err["completion_status"] == "incomplete"
    assert meta_err["finish_reason"] == "length"
    assert meta_err["error_code"] == "model_output_incomplete"
    # Full original stats MUST NOT be lost on ModelOutputError!
    assert meta_err["total_emails"] == snapshot["total_emails"]
    assert meta_err["source_set_hash"] == snapshot["source_set_hash"]
    assert meta_err["source_version"] == snapshot["source_version"]
    assert meta_err["daily_counts"] == snapshot["daily_counts"]
    assert meta_err["top5_senders"] == snapshot["top5_senders"]
    assert meta_err["coverage"] == snapshot["coverage"]
    assert raw_err.closed == 1
    with api.sessions.turn("local", "ana-err") as memory:
        assert memory.to_messages() == []


# ── 3. /chat/stream SUMMARIZE: tokens, evidence visibility, error & fast path ─


def test_chat_stream_summarize_tokens_evidence_error_and_empty_fast_path(monkeypatch):
    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)
    hit = _hit()
    forbidden_pipeline = Mock(side_effect=AssertionError("pipeline LLM must not run"))
    monkeypatch.setattr(pipeline_mod, "_get_client", forbidden_pipeline)
    monkeypatch.setattr(pipeline_mod, "hybrid_search", lambda q, top_k=None, filters=None: [hit])
    monkeypatch.setattr(pipeline_mod, "rerank", lambda q, rows, top_n=None: rows[:top_n])

    # Case A: Normal incremental streaming -> populates model_visible_evidence on done
    planner_ok = _mock_client(
        _reply('{"intent":"summarize","query":"星舟预算","sender":"alice","date_hint":"","labels":[]}')
    )
    raw_ok = FakeStream(
        [_delta("1. 核心议题："), _delta("星舟项目预算为5000元[e1#e1_0]。"), _delta(None, finish="stop")]
    )
    sum_ok = _mock_client(raw_ok)
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_ok)
    monkeypatch.setattr(summarizer_mod, "OpenAI", Mock(return_value=sum_ok))

    resp_ok = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "总结alice发来的星舟预算邮件", "session_id": "sum-ok"},
    )
    parsed_ok = _parse_sse(resp_ok)

    assert parsed_ok["done"] is True
    assert parsed_ok["intents"] == ["summarize"]
    assert parsed_ok["tokens"] == ["1. 核心议题：", "星舟项目预算为5000元[e1#e1_0]。"]
    assert len(parsed_ok["terminal"]["sources"]) == 1
    meta_ok = parsed_ok["terminal"]["metadata"]
    assert meta_ok["status"] == "success"
    assert meta_ok["completion_status"] == "complete"
    assert meta_ok["finish_reason"] == "stop"
    assert meta_ok["sources_kind"] == "retrieved_candidates"
    assert meta_ok["coverage"]["selected_chunks"] == 1
    assert meta_ok["coverage"]["mailbox_complete"] is False
    assert len(meta_ok["model_visible_evidence"]) == 1
    assert meta_ok["model_visible_evidence"][0]["email_id"] == "e1"
    assert raw_ok.closed == 1
    forbidden_pipeline.assert_not_called()
    with api.sessions.turn("local", "sum-ok") as memory:
        assert memory.to_messages()[-1]["content"] == "1. 核心议题：星舟项目预算为5000元[e1#e1_0]。"

    # Case B: ModelOutputError -> OMITS model_visible_evidence while preserving coverage/sources_kind
    planner_err = _mock_client(
        _reply('{"intent":"summarize","query":"星舟预算","sender":"alice","date_hint":"","labels":[]}')
    )
    raw_err = FakeStream([_delta("1. 半截摘要"), _delta(None, finish="length")])
    sum_err = _mock_client(raw_err)
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_err)
    monkeypatch.setattr(summarizer_mod, "OpenAI", Mock(return_value=sum_err))

    resp_err = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "总结alice发来的星舟预算邮件", "session_id": "sum-err"},
    )
    parsed_err = _parse_sse(resp_err)

    assert parsed_err["done"] is True
    assert parsed_err["tokens"] == ["1. 半截摘要"]
    assert parsed_err["terminal"]["error"]
    meta_err = parsed_err["terminal"]["metadata"]
    assert meta_err["status"] == "incomplete"
    assert meta_err["completion_status"] == "incomplete"
    assert meta_err["finish_reason"] == "length"
    assert meta_err["sources_kind"] == "retrieved_candidates"
    assert meta_err["coverage"]["selected_chunks"] == 1
    assert meta_err["coverage"]["mailbox_complete"] is False
    assert meta_err["citation_check"] == "identity_only_not_entailment"
    assert "model_visible_evidence" not in meta_err
    assert raw_err.closed == 1
    with api.sessions.turn("local", "sum-err") as memory:
        assert memory.to_messages() == []

    # Case C: Empty retrieval deterministic fast path -> no false empty_model_response & no LLM call
    planner_empty = _mock_client(
        _reply('{"intent":"summarize","query":"不存在的邮件","sender":"","date_hint":"","labels":[]}')
    )
    sum_forbidden = _mock_client(side_effect=AssertionError("Summarizer LLM must not run on empty retrieval"))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_empty)
    monkeypatch.setattr(summarizer_mod, "OpenAI", Mock(return_value=sum_forbidden))
    monkeypatch.setattr(pipeline_mod, "hybrid_search", lambda q, top_k=None, filters=None: [])
    monkeypatch.setattr(pipeline_mod, "rerank", lambda q, rows, top_n=None: [])

    resp_empty = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "总结不存在的邮件", "session_id": "sum-empty"},
    )
    parsed_empty = _parse_sse(resp_empty)

    assert parsed_empty["done"] is True
    assert parsed_empty["tokens"] == ["未找到相关邮件，无法生成摘要。"]
    assert "error" not in parsed_empty["terminal"]
    assert parsed_empty["terminal"]["metadata"]["status"] == "success"
    assert parsed_empty["terminal"]["metadata"]["completion_status"] == "complete"
    assert parsed_empty["terminal"]["metadata"]["error_code"] is None
    assert sum_forbidden.chat.completions.create.call_count == 0


# ── 4. /chat/stream WRITE_REPLY: tokens, error, fast path & monkeypatch fallbacks


def test_chat_stream_write_reply_tokens_error_fast_path_and_fallbacks(monkeypatch):
    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)
    hit = _hit(attachments=[{"filename": "quote.pdf", "status": "not_read"}])
    email_doc = {
        "email_id": hit.email_id,
        "sender": "alice@example.test",
        "date": "2026-09-10T10:00:00+08:00",
        "subject": "星舟项目预算",
        "body": hit.content,
        "chunks": [hit.model_dump()],
    }
    forbidden_pipeline = Mock(side_effect=AssertionError("pipeline LLM must not run"))
    monkeypatch.setattr(pipeline_mod, "_get_client", forbidden_pipeline)
    monkeypatch.setattr(pipeline_mod, "hybrid_search", lambda q, top_k=None, filters=None: [hit])
    monkeypatch.setattr(pipeline_mod, "rerank", lambda q, rows, top_n=None: rows[:top_n])
    monkeypatch.setattr(writer_mod, "get_indexed_email", lambda eid: email_doc)

    # Case A: Normal incremental streaming
    planner_ok = _mock_client(
        _reply('{"intent":"write_reply","query":"星舟预算","sender":"alice","date_hint":"","labels":[]}')
    )
    raw_ok = FakeStream([_delta("您好，Alice："), _delta("附件报价待核对后回复。"), _delta(None, finish="stop")])
    writer_ok = _mock_client(raw_ok)
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_ok)
    monkeypatch.setattr(writer_mod, "_get_client", lambda: writer_ok)

    resp_ok = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "帮我回复alice的星舟预算邮件", "session_id": "wr-ok"},
    )
    parsed_ok = _parse_sse(resp_ok)

    assert parsed_ok["done"] is True
    assert parsed_ok["intents"] == ["write_reply"]
    assert parsed_ok["tokens"] == ["您好，Alice：", "附件报价待核对后回复。"]
    assert parsed_ok["terminal"]["metadata"]["status"] == "success"
    assert parsed_ok["terminal"]["metadata"]["coverage"]["unread_attachments"] == 1
    assert len(parsed_ok["terminal"]["sources"]) == 1
    assert raw_ok.closed == 1
    forbidden_pipeline.assert_not_called()

    # Case B: ModelOutputError preserves coverage and omits model_visible_evidence
    planner_err = _mock_client(
        _reply('{"intent":"write_reply","query":"星舟预算","sender":"alice","date_hint":"","labels":[]}')
    )
    raw_err = FakeStream([_delta("您好，Alice："), _delta(None, finish="length")])
    writer_err = _mock_client(raw_err)
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_err)
    monkeypatch.setattr(writer_mod, "_get_client", lambda: writer_err)

    resp_err = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "帮我回复alice的星舟预算邮件", "session_id": "wr-err"},
    )
    parsed_err = _parse_sse(resp_err)

    assert parsed_err["done"] is True
    assert parsed_err["tokens"] == ["您好，Alice："]
    assert parsed_err["terminal"]["error"]
    meta_err = parsed_err["terminal"]["metadata"]
    assert meta_err["status"] == "incomplete"
    assert meta_err["finish_reason"] == "length"
    assert meta_err["coverage"]["unread_attachments"] == 1
    assert "model_visible_evidence" not in meta_err
    assert raw_err.closed == 1
    with api.sessions.turn("local", "wr-err") as memory:
        assert memory.to_messages() == []

    # Case C: Unavailable target email deterministic fast path
    planner_missing = _mock_client(
        _reply('{"intent":"write_reply","query":"星舟预算","sender":"alice","date_hint":"","labels":[]}')
    )
    writer_forbidden = _mock_client(side_effect=AssertionError("Writer LLM must not run when target email unavailable"))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_missing)
    monkeypatch.setattr(writer_mod, "_get_client", lambda: writer_forbidden)
    monkeypatch.setattr(writer_mod, "get_indexed_email", lambda eid: {"error": "not found"})

    resp_missing = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "帮我回复alice的星舟预算邮件", "session_id": "wr-missing"},
    )
    parsed_missing = _parse_sse(resp_missing)

    assert parsed_missing["done"] is True
    assert parsed_missing["tokens"] == ["目标邮件已不可用，请重新检索后起草。"]
    assert "error" not in parsed_missing["terminal"]
    assert parsed_missing["terminal"]["metadata"]["status"] == "success"
    assert parsed_missing["terminal"]["metadata"]["error_code"] is None
    assert writer_forbidden.chat.completions.create.call_count == 0

    # Case D: Monkeypatched draft_reply_for_email -> falls back to non-streaming route()
    monkeypatch.setattr(writer_mod, "get_indexed_email", lambda eid: email_doc)
    draft_calls = []

    def patched_draft(email, instruction="", *, history=None):
        draft_calls.append((email["email_id"], instruction))
        return "PATCHED DRAFT REPLY"

    planner_fb1 = _mock_client(
        _reply('{"intent":"write_reply","query":"星舟预算","sender":"alice","date_hint":"","labels":[]}')
    )
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_fb1)
    monkeypatch.setattr(writer_mod, "draft_reply_for_email", patched_draft)
    monkeypatch.setattr(
        writer_mod.WriterAgent,
        "stream_run",
        Mock(side_effect=AssertionError("stream_run must be bypassed when draft_reply_for_email is patched")),
    )

    resp_fb1 = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "帮我回复alice的星舟预算邮件", "session_id": "wr-fb-draft"},
    )
    parsed_fb1 = _parse_sse(resp_fb1)
    assert parsed_fb1["done"] is True
    assert parsed_fb1["result"]["answer"] == "PATCHED DRAFT REPLY"
    assert draft_calls == [("e1", "帮我回复alice的星舟预算邮件")]

    # Case E: Monkeypatched WriterAgent.run -> falls back to non-streaming route()
    monkeypatch.setattr(writer_mod, "draft_reply_for_email", writer_mod._REAL_DRAFT_REPLY)
    run_calls = []

    def patched_run(self, request, memory=None, **kwargs):
        run_calls.append((request.query, kwargs))
        return AgentResponse(answer="PATCHED RUN REPLY", sources=[])

    planner_fb2 = _mock_client(
        _reply('{"intent":"write_reply","query":"星舟预算","sender":"alice","date_hint":"","labels":[]}')
    )
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_fb2)
    monkeypatch.setattr(writer_mod.WriterAgent, "run", patched_run)

    resp_fb2 = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "帮我回复alice的星舟预算邮件", "session_id": "wr-fb-run"},
    )
    parsed_fb2 = _parse_sse(resp_fb2)
    assert parsed_fb2["done"] is True
    assert parsed_fb2["result"]["answer"] == "PATCHED RUN REPLY"
    assert len(run_calls) == 1
    assert run_calls[0][1]["filters"]["sender"] == "alice"


# ── 5. /chat & /chat/stream status_candidate pre-context plan reuse guard ────


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream"])
def test_status_candidate_pre_context_plan_reused_when_no_history_and_no_task_context(monkeypatch, endpoint):
    query = "上个月项目邮件里大概提到了多少次预算接入方案"
    assert status_mod.status_candidate(query) is True
    assert status_mod.is_mailbox_status_question(query) is False

    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)
    hit = _hit(date="2026-08-15T10:00:00+08:00")

    planner_client = _mock_client(
        _reply('{"intent":"retrieve","query":"预算接入方案","sender":"","date_hint":"上月","labels":[]}')
    )
    forbidden_pipeline = Mock(side_effect=AssertionError("Pre-context plan must be reused with 0 pipeline LLM calls"))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_client)
    monkeypatch.setattr(pipeline_mod, "_get_client", forbidden_pipeline)
    monkeypatch.setattr(pipeline_mod, "hybrid_search", lambda q, top_k=None, filters=None: [hit])
    monkeypatch.setattr(pipeline_mod, "rerank", lambda q, rows, top_n=None: rows[:top_n])

    if endpoint == "/chat":
        gen_client = _mock_client(_reply("共提到3次[e1#e1_0]。"))
    else:
        gen_client = _mock_client(FakeStream([_delta("共提到3次"), _delta("[e1#e1_0]。"), _delta(None, finish="stop")]))
    monkeypatch.setattr(generator_mod, "_get_client", lambda: gen_client)

    resp = TestClient(api.app).post(endpoint, json={"query": query, "session_id": f"fresh-{endpoint}"})
    if endpoint == "/chat":
        assert resp.status_code == 200
        assert "3次" in resp.json()["answer"]
    else:
        parsed = _parse_sse(resp)
        assert parsed["done"] is True
        assert "3次" in parsed["result"]["answer"]

    # Planner ran ONCE in _direct_chat_reply, 0 pipeline LLM calls, 1 generation call!
    assert planner_client.chat.completions.create.call_count == 1
    assert gen_client.chat.completions.create.call_count == 1
    forbidden_pipeline.assert_not_called()


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream"])
@pytest.mark.parametrize("context_source", ["history", "task_context"])
def test_status_candidate_drops_pre_context_plan_when_history_or_task_context_present(
    monkeypatch, endpoint, context_source
):
    query = "上个月项目邮件里大概提到了多少次预算接入方案"
    assert status_mod.status_candidate(query) is True
    assert status_mod.is_mailbox_status_question(query) is False

    sid = f"ctx-{context_source}-{endpoint.replace('/', '_')}"
    if context_source == "history":
        with api.sessions.turn("local", sid) as memory:
            memory.append_turn("我们正在看星舟2025项目", "好的，已记录星舟2025项目。")
    else:
        # Empty history (include_in_context=False), but non-empty task_context["text"] via explicit fact!
        with api.sessions.turn("local", sid) as memory:
            turn_id = memory.append_turn(
                "仅查看星舟2025项目",
                "未完成",
                metadata={"status": "incomplete", "completion_status": "incomplete"},
                include_in_context=False,
            )
        api.sessions.set_task_fact(
            "local",
            sid,
            "project_scope",
            "星舟2025项目",
            source_turn_id=turn_id,
            expected_version=0,
            explicit_user=True,
        )
        with api.sessions.turn("local", sid) as memory:
            assert memory.to_messages() == []

    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)
    hit = _hit(date="2026-08-15T10:00:00+08:00")

    # Pre-context plan in _direct_chat_reply produces an initial plan (e.g. without session context).
    planner_client = _mock_client(
        _reply('{"intent":"retrieve","query":"预算接入方案","sender":"","date_hint":"上月","labels":[]}')
    )
    # Downstream pipeline MUST re-extract filters WITH full history / task_context!
    pipeline_seen_messages = []

    def fake_pipeline_create(**kwargs):
        pipeline_seen_messages.append(kwargs["messages"])
        return _reply('{"query":"星舟2025项目 预算接入方案","sender":"","date_hint":"上月","labels":[]}')

    pipeline_client = _mock_client(side_effect=fake_pipeline_create)
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_client)
    monkeypatch.setattr(pipeline_mod, "_get_client", lambda: pipeline_client)
    monkeypatch.setattr(pipeline_mod, "hybrid_search", lambda q, top_k=None, filters=None: [hit])
    monkeypatch.setattr(pipeline_mod, "rerank", lambda q, rows, top_n=None: rows[:top_n])

    if endpoint == "/chat":
        gen_client = _mock_client(_reply("星舟2025共提到2次[e1#e1_0]。"))
    else:
        gen_client = _mock_client(FakeStream([_delta("星舟2025共提到2次"), _delta("[e1#e1_0]。"), _delta(None, finish="stop")]))
    monkeypatch.setattr(generator_mod, "_get_client", lambda: gen_client)

    resp = TestClient(api.app).post(endpoint, json={"query": query, "session_id": sid})
    if endpoint == "/chat":
        assert resp.status_code == 200
        assert "2次" in resp.json()["answer"]
    else:
        parsed = _parse_sse(resp)
        assert parsed["done"] is True
        assert "2次" in parsed["result"]["answer"]

    # Intent WAS reused (planner called only ONCE in _direct_chat_reply, NOT re-classified!).
    assert planner_client.chat.completions.create.call_count == 1
    # Pre-context plan.filters WAS dropped -> pipeline extracted filters with full session context!
    assert pipeline_client.chat.completions.create.call_count >= 1
    serialized_pipeline_msgs = json.dumps(pipeline_seen_messages, ensure_ascii=False)
    assert "星舟2025项目" in serialized_pipeline_msgs


# ── 6. /chat & /chat/stream fail-closed handling on plan.filter_error ────────


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream"])
@pytest.mark.parametrize(
    "bad_planner_json",
    [
        '{"intent":"retrieve","query":"预算","sender":"","date_hint":"3月26日","labels":[]}',
        '{"intent":"summarize","query":"预算","sender":"","date_hint":null,"labels":[]}',
        '{"intent":"write_reply","query":"预算","recipient":"bob"}',
    ],
)
def test_chat_and_stream_fail_closed_on_plan_filter_error(monkeypatch, endpoint, bad_planner_json):
    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)
    planner_client = _mock_client(_reply(bad_planner_json))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_client)
    monkeypatch.setattr(
        pipeline_mod,
        "hybrid_search",
        Mock(side_effect=AssertionError("hybrid_search must never run on filter_error")),
    )
    monkeypatch.setattr(
        generator_mod,
        "_get_client",
        Mock(side_effect=AssertionError("generator must never run on filter_error")),
    )
    monkeypatch.setattr(
        summarizer_mod,
        "OpenAI",
        Mock(side_effect=AssertionError("summarizer must never run on filter_error")),
    )
    monkeypatch.setattr(
        writer_mod,
        "_get_client",
        Mock(side_effect=AssertionError("writer must never run on filter_error")),
    )

    sid = f"fail-closed-{abs(hash((endpoint, bad_planner_json))) % 10000}"
    resp = TestClient(api.app).post(endpoint, json={"query": "处理相关预算邮件", "session_id": sid})
    if endpoint == "/chat":
        assert resp.status_code == 409
    else:
        parsed = _parse_sse(resp)
        assert parsed["done"] is True
        assert parsed["tokens"] == []
        assert parsed["terminal"]["error"]
        assert parsed["terminal"]["metadata"]["status"] == "error"
        assert parsed["terminal"]["metadata"]["completion_status"] == "error"

    with api.sessions.turn("local", sid) as memory:
        assert memory.to_messages() == []


# ── 7. Strict-signature monkeypatched route and classify_intent compatibility ─


def test_strict_signature_route_and_classify_intent_compatibility(monkeypatch):
    # A. Strict api.route(request, memory=None, intent=None) (no `plan` param) on /chat
    #    even when status_candidate populated classified["plan"]!
    query = "上个月项目邮件里大概提到了多少次预算接入方案"
    planner_client = _mock_client(
        _reply('{"intent":"retrieve","query":"预算接入方案","sender":"","date_hint":"上月","labels":[]}')
    )
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_client)
    seen_route = []

    def strict_route(request, memory=None, intent=None):
        seen_route.append((request.query, intent))
        return AgentResponse(answer="STRICT ROUTE OK", sources=[])

    monkeypatch.setattr(api, "route", strict_route)
    resp_chat = TestClient(api.app).post("/chat", json={"query": query, "session_id": "strict-chat"})
    assert resp_chat.status_code == 200
    assert resp_chat.json()["answer"] == "STRICT ROUTE OK"
    assert seen_route == [(query, IntentType.RETRIEVE)]

    # B. Strict agents.coordinator.route(request, memory=None, intent=None) on /chat/stream ANALYZE fallback
    seen_stream_route = []

    def strict_coord_route(request, memory=None, intent=None):
        seen_stream_route.append((request.query, intent))
        return AgentResponse(answer="STRICT STREAM ROUTE OK", sources=[])

    monkeypatch.setattr(api, "route", api._REAL_ROUTE)
    monkeypatch.setattr(coord_mod, "route", strict_coord_route)
    monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(_reply('{"intent":"analyze"}')))
    resp_stream_route = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "统计一下邮件分布", "session_id": "strict-stream-route"},
    )
    parsed_sr = _parse_sse(resp_stream_route)
    assert parsed_sr["done"] is True
    assert parsed_sr["result"]["answer"] == "STRICT STREAM ROUTE OK"
    assert seen_stream_route == [("统计一下邮件分布", IntentType.ANALYZE)]

    # C. Monkeypatching api.main.classify_intent (strict 1-arg returning bare string)
    monkeypatch.setattr(coord_mod, "route", api._REAL_ROUTE)
    monkeypatch.setattr(
        coord_mod,
        "plan_query",
        Mock(side_effect=AssertionError("plan_query must not be called when api.main.classify_intent is patched")),
    )
    monkeypatch.setattr(api, "classify_intent", lambda q: "retrieve")
    monkeypatch.setattr(pipeline_mod, "retrieve", lambda q, history=None: [])
    monkeypatch.setattr(generator_mod, "stream_generate", lambda q, ctx, history=None: iter(["API PATCHED OK"]))

    resp_api_cls = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "找一下报价邮件", "session_id": "strict-api-cls"},
    )
    parsed_api_cls = _parse_sse(resp_api_cls)
    assert parsed_api_cls["done"] is True
    assert parsed_api_cls["intents"] == ["retrieve"]
    assert parsed_api_cls["result"]["answer"] == "API PATCHED OK"

    # D. Monkeypatching agents.coordinator.classify_intent (strict 1-arg returning IntentType)
    monkeypatch.setattr(api, "classify_intent", api._REAL_CLASSIFY_INTENT)
    monkeypatch.setattr(coord_mod, "classify_intent", lambda q: IntentType.RETRIEVE)
    resp_coord_cls = TestClient(api.app).post(
        "/chat/stream",
        json={"query": "找一下合同邮件", "session_id": "strict-coord-cls"},
    )
    parsed_coord_cls = _parse_sse(resp_coord_cls)
    assert parsed_coord_cls["done"] is True
    assert parsed_coord_cls["intents"] == ["retrieve"]
    assert parsed_coord_cls["result"]["answer"] == "API PATCHED OK"


# ── 8. Specialist fallbacks (Analyzer/Summarizer.run) & flag off & pre-ctx err ─


def test_chat_stream_analyzer_and_summarizer_run_monkeypatch_fallbacks(monkeypatch):
    # Patched AnalyzerAgent.run -> falls back to route()
    monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(_reply('{"intent":"analyze"}')))
    monkeypatch.setattr(
        analyzer_mod.AnalyzerAgent,
        "run",
        lambda self, req, memory=None: AgentResponse(answer="PATCHED ANALYZE RUN", sources=[]),
    )
    monkeypatch.setattr(
        analyzer_mod.AnalyzerAgent,
        "stream_run",
        Mock(side_effect=AssertionError("stream_run must be bypassed when AnalyzerAgent.run is patched")),
    )
    resp_a = TestClient(api.app).post("/chat/stream", json={"query": "统计邮件", "session_id": "fb-ana"})
    parsed_a = _parse_sse(resp_a)
    assert parsed_a["done"] is True
    assert parsed_a["result"]["answer"] == "PATCHED ANALYZE RUN"

    # Patched SummarizerAgent.run -> falls back to route()
    monkeypatch.setattr(
        coord_mod,
        "_get_client",
        lambda: _mock_client(_reply('{"intent":"summarize","query":"预算","sender":"","date_hint":"","labels":[]}')),
    )
    monkeypatch.setattr(
        summarizer_mod.SummarizerAgent,
        "run",
        lambda self, req, memory=None, **kw: AgentResponse(answer="PATCHED SUMMARIZE RUN", sources=[]),
    )
    monkeypatch.setattr(
        summarizer_mod.SummarizerAgent,
        "stream_run",
        Mock(side_effect=AssertionError("stream_run must be bypassed when SummarizerAgent.run is patched")),
    )
    resp_s = TestClient(api.app).post("/chat/stream", json={"query": "总结预算邮件", "session_id": "fb-sum"})
    parsed_s = _parse_sse(resp_s)
    assert parsed_s["done"] is True
    assert parsed_s["result"]["answer"] == "PATCHED SUMMARIZE RUN"


def test_chat_stream_planner_disabled_flag_falls_back_to_classify_intent(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_UNIFIED_QUERY_PLANNER", False)
    planner_client = _mock_client(_reply('{"intent":"retrieve"}'))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_client)
    monkeypatch.setattr(pipeline_mod, "retrieve", lambda q, history=None: [_hit()])
    monkeypatch.setattr(generator_mod, "stream_generate", lambda q, ctx, history=None: iter(["FLAG OFF OK"]))

    resp = TestClient(api.app).post("/chat/stream", json={"query": "找一下报价邮件", "session_id": "flag-off"})
    parsed = _parse_sse(resp)
    assert parsed["done"] is True
    assert parsed["result"]["answer"] == "FLAG OFF OK"
    # classify_intent uses _INTENT_SYSTEM with compact max_tokens=128
    sent = planner_client.chat.completions.create.call_args.kwargs
    assert sent["max_tokens"] == 128
    assert sent["messages"][0]["content"] == coord_mod._INTENT_SYSTEM


def test_status_candidate_pre_context_filter_error_fails_closed_fresh_but_drops_with_history(monkeypatch):
    query = "3月26日邮件里大概提到了多少次接入方案"
    assert status_mod.status_candidate(query) is True
    assert status_mod.is_mailbox_status_question(query) is False

    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)
    bad_pre_plan = _reply('{"intent":"retrieve","query":"接入方案","sender":"","date_hint":"3月26日","labels":[]}')

    # Fresh session: pre-context filter_error fails closed on both /chat and /chat/stream.
    monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(bad_pre_plan))
    monkeypatch.setattr(
        pipeline_mod,
        "_get_client",
        Mock(side_effect=AssertionError("pipeline must not run when fresh pre-context plan has filter_error")),
    )
    assert TestClient(api.app).post("/chat", json={"query": query, "session_id": "pre-err-fresh-chat"}).status_code == 409
    parsed_err = _parse_sse(
        TestClient(api.app).post("/chat/stream", json={"query": query, "session_id": "pre-err-fresh-stream"})
    )
    assert parsed_err["done"] is True
    assert parsed_err["terminal"]["error"]
    assert parsed_err["terminal"]["metadata"]["status"] == "error"

    # Existing history: drops stale pre-context plan (and its filter_error), extracts filters with history!
    sid = "pre-err-with-history"
    with api.sessions.turn("local", sid) as memory:
        memory.append_turn("查看2026年3月的接入邮件", "好的，已锁定2026年。")
    hit = _hit(date="2026-03-26T10:00:00+08:00")
    monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(bad_pre_plan))
    monkeypatch.setattr(
        pipeline_mod,
        "_get_client",
        lambda: _mock_client(_reply('{"query":"接入方案","sender":"","date_hint":"2026-03-26","labels":[]}')),
    )
    monkeypatch.setattr(pipeline_mod, "hybrid_search", lambda q, top_k=None, filters=None: [hit])
    monkeypatch.setattr(pipeline_mod, "rerank", lambda q, rows, top_n=None: rows[:top_n])
    monkeypatch.setattr(
        generator_mod,
        "_get_client",
        lambda: _mock_client(FakeStream([_delta("2026年3月26日共提到1次。"), _delta(None, finish="stop")])),
    )
    parsed_ok = _parse_sse(TestClient(api.app).post("/chat/stream", json={"query": query, "session_id": sid}))
    assert parsed_ok["done"] is True
    assert "error" not in parsed_ok["terminal"]
    assert "2026年3月26日" in parsed_ok["result"]["answer"]


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream"])
@pytest.mark.parametrize("patched_attr", ["extract_filters", "rewrite_query", "retrieve"])
def test_pre_context_plan_filter_error_deferred_to_patched_pipeline_on_chat_and_stream(
    monkeypatch, endpoint, patched_attr
):
    query = "3月26日邮件里大概提到了多少次接入方案"
    assert status_mod.status_candidate(query) is True
    assert status_mod.is_mailbox_status_question(query) is False

    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", patched_attr == "rewrite_query")
    hit = _hit(date="2026-03-26T10:00:00+08:00")

    bad_pre_plan = _reply('{"intent":"retrieve","query":"接入方案","sender":"","date_hint":"3月26日","labels":[]}')
    monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(bad_pre_plan))
    monkeypatch.setattr(pipeline_mod, "hybrid_search", lambda q, top_k=None, filters=None: [hit])
    monkeypatch.setattr(pipeline_mod, "rerank", lambda q, rows, top_n=None: rows[:top_n])

    pipeline_called = []
    if patched_attr == "extract_filters":
        def fake_extract(q, **kwargs):
            pipeline_called.append(("extract_filters", q))
            return {"query": "接入方案", "sender": "", "date_hint": "2026-03-26", "labels": []}

        monkeypatch.setattr(pipeline_mod, "extract_filters", fake_extract)
    elif patched_attr == "rewrite_query":
        def fake_rewrite(q, history=None):
            pipeline_called.append(("rewrite_query", q))
            return "2026-03-26 接入方案"

        monkeypatch.setattr(pipeline_mod, "rewrite_query", fake_rewrite)
        monkeypatch.setattr(
            pipeline_mod,
            "_get_client",
            lambda: _mock_client(_reply('{"query":"接入方案","sender":"","date_hint":"2026-03-26","labels":[]}')),
        )
    else:
        def fake_retrieve(q, **kwargs):
            pipeline_called.append(("retrieve", q))
            return [hit]

        monkeypatch.setattr(pipeline_mod, "retrieve", fake_retrieve)
        monkeypatch.setattr(
            pipeline_mod,
            "_get_client",
            lambda: _mock_client(_reply('{"query":"接入方案","sender":"","date_hint":"2026-03-26","labels":[]}')),
        )

    if endpoint == "/chat":
        monkeypatch.setattr(generator_mod, "_get_client", lambda: _mock_client(_reply("PATCHED PIPELINE OK")))
    else:
        monkeypatch.setattr(
            generator_mod,
            "_get_client",
            lambda: _mock_client(FakeStream([_delta("PATCHED PIPELINE OK"), _delta(None, finish="stop")])),
        )

    sid = f"defect2-{patched_attr}-{endpoint.replace('/', '_')}"
    resp = TestClient(api.app).post(endpoint, json={"query": query, "session_id": sid})
    if endpoint == "/chat":
        assert resp.status_code == 200, resp.text
        assert resp.json()["answer"] == "PATCHED PIPELINE OK"
    else:
        parsed = _parse_sse(resp)
        assert parsed["done"] is True
        assert "error" not in parsed["terminal"]
        assert parsed["terminal"]["metadata"]["status"] == "success"
        assert parsed["result"]["answer"] == "PATCHED PIPELINE OK"

    if patched_attr in ("extract_filters", "rewrite_query") or endpoint == "/chat/stream":
        assert len(pipeline_called) == 1
        assert pipeline_called[0][0] == patched_attr


# ── 9. Specialist disconnect closes handle.tokens & provider stream ──────────


def test_chat_stream_specialist_closes_stream_on_early_disconnect(monkeypatch):
    stats = _sample_stats()
    monkeypatch.setattr(analyzer_mod, "compute_email_stats", lambda: stats)
    monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(_reply('{"intent":"analyze"}')))

    raw = FakeStream([_delta("tok1"), _delta("tok2"), _delta("tok3"), _delta(None, finish="stop")])
    monkeypatch.setattr(analyzer_mod, "OpenAI", Mock(return_value=_mock_client(raw)))

    # Close the streaming response right after consuming the first token event.
    client = TestClient(api.app)
    with client.stream("POST", "/chat/stream", json={"query": "分析统计", "session_id": "ana-cancel"}) as resp:
        assert resp.status_code == 200
        seen_token = False
        for line in resp.iter_lines():
            if line.startswith("data: ") and '"token"' in line:
                seen_token = True
                break
        assert seen_token is True

    # Producer's finally closes handle.tokens -> closes underlying provider stream cleanly.
    import time
    deadline = time.monotonic() + 2.0
    while raw.closed == 0 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert raw.closed == 1


# ── 10. Python 3.10 AST compatibility ────────────────────────────────────────


def test_w5_files_parse_with_python_310_ast():
    w5_files = [
        REPO_ROOT / "api" / "main.py",
        REPO_ROOT / "tests" / "test_perf_llm_streaming.py",
    ]
    for path in w5_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path), feature_version=(3, 10))
        assert isinstance(tree, ast.Module)
