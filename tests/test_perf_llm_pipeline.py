"""Phase 3 W3 offline tests for fused rewrite+filter extraction, pre-computed
rewritten_query handling, scoring_query invariants, Wave 1 helper wiring,
monkeypatch sentinels, and Python 3.10 AST compliance.
"""
from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
import inspect
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

import config.settings as cfg
from core.filters import LABEL_REQUEST_RE
import core.pipeline as pipeline
from models.schemas import SearchResult

ROOT = Path(__file__).resolve().parents[1]


def _hit(
    chunk_id: str = "c1",
    email_id: str = "e1",
    content: str = "星舟项目批准预算为 500 万元",
    **metadata,
) -> SearchResult:
    base_meta = {
        "sender": "alice@example.test",
        "date": "2026-11-01T10:00:00+08:00",
        "subject": "星舟项目预算",
        "labels": ["财务"],
    }
    base_meta.update(metadata)
    return SearchResult(
        chunk_id=chunk_id,
        email_id=email_id,
        content=content,
        score=0.9,
        metadata=base_meta,
    )


def _completion(content: str):
    return NS(
        choices=[
            NS(
                finish_reason="stop",
                message=NS(content=content, tool_calls=None, refusal=None),
            )
        ]
    )


@pytest.fixture(autouse=True)
def isolated_pipeline_settings(monkeypatch):
    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(cfg, "DEEPSEEK_THINKING_MODE", "disabled", raising=False)
    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", "", raising=False)
    monkeypatch.setattr(cfg, "MODEL_REVISION", None, raising=False)
    monkeypatch.setattr(cfg, "MODEL_CONTEXT_PROFILES", {}, raising=False)
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", False)
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", True, raising=False)
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
    monkeypatch.setattr(cfg, "RETRIEVAL_TIMEZONE", "")
    monkeypatch.setattr(cfg, "RETRIEVAL_TIMEZONE_OFFSET_HOURS", 8)


# ── 1. Exports, sentinels, signatures & static prompt contracts ─────────────


def test_exports_sentinels_and_signatures():
    assert pipeline._LABEL_REQUEST is LABEL_REQUEST_RE
    assert pipeline._REAL_RETRIEVE is pipeline.retrieve
    assert pipeline._REAL_REWRITE_QUERY is pipeline.rewrite_query
    assert pipeline._REAL_EXTRACT_FILTERS is pipeline.extract_filters

    retrieve_params = inspect.signature(pipeline.retrieve).parameters
    assert list(retrieve_params) == [
        "query",
        "filters",
        "top_n",
        "fetch_k",
        "rerank_limit",
        "history",
        "diagnostics",
        "reference_time",
        "rewritten_query",
    ]
    assert retrieve_params["rewritten_query"].kind is inspect.Parameter.KEYWORD_ONLY
    assert retrieve_params["rewritten_query"].default is None

    extract_params = inspect.signature(pipeline.extract_filters).parameters
    assert list(extract_params) == ["query", "diagnostics", "history", "rewrite"]
    assert extract_params["history"].default is None
    assert extract_params["rewrite"].default is False

    # Fused system prompt stays 100% static and shares exact _FILTER_SYSTEM prefix for KV cache reuse.
    assert pipeline._FUSED_REWRITE_FILTER_SYSTEM.startswith(pipeline._FILTER_SYSTEM)
    assert "sender" in pipeline._FUSED_REWRITE_FILTER_SYSTEM
    assert "历史只用于消解指代" in pipeline._FUSED_REWRITE_FILTER_SYSTEM


# ── 2. Fused retrieve() cuts 2 LLM calls down to 1 ──────────────────────────


def test_fused_retrieve_single_turn_uses_one_call_and_preserves_scoring_invariant(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", True)
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", True)
    monkeypatch.setattr(pipeline, "_get_client", lambda: object())

    llm_calls = []

    def fake_complete(*args, **kwargs):
        llm_calls.append(kwargs)
        payload = {
            "query": "星舟项目 批准预算 金额",
            "sender": "alice@example.test",
            "date_hint": "上周",
            "labels": [],
        }
        return _completion(json.dumps(payload, ensure_ascii=False))

    search_seen = []
    rerank_seen = []
    row = _hit(date="2026-10-28T10:00:00+08:00")

    monkeypatch.setattr(pipeline, "create_completion", fake_complete)
    monkeypatch.setattr(
        pipeline,
        "hybrid_search",
        lambda q, **kw: search_seen.append((q, kw)) or [row],
    )
    monkeypatch.setattr(
        pipeline,
        "rerank",
        lambda q, results, **kw: rerank_seen.append(q) or results,
    )

    details = {}
    ref = datetime(2026, 11, 2, 10, 0, tzinfo=timezone(timedelta(hours=8)))
    out = pipeline.retrieve(
        "上周 alice 发来的那个星舟预算大概批了多少钱？",
        diagnostics=details,
        reference_time=ref,
    )

    assert len(llm_calls) == 1
    assert llm_calls[0]["stage"] == "filter"
    assert llm_calls[0]["messages"][0]["content"] == pipeline._FUSED_REWRITE_FILTER_SYSTEM
    assert details["rewritten_query"] == "星舟项目 批准预算 金额"
    assert details["search_query"] == "星舟项目 批准预算 金额"
    # Single-turn V7 paired_acceptance invariant: scoring_query stays the original query!
    assert details["scoring_query"] == "上周 alice 发来的那个星舟预算大概批了多少钱？"
    assert rerank_seen == ["上周 alice 发来的那个星舟预算大概批了多少钱？"]
    assert details["extraction"]["status"] == "ok"
    assert details["extraction"]["attempt_count"] == 1
    assert details["extraction"]["applied_filters"]["sender"] == "alice@example.test"
    assert search_seen[0][0] == "星舟项目 批准预算 金额"
    assert search_seen[0][1]["filters"].sender == "alice@example.test"
    assert out == [row]


def test_fused_retrieve_multi_turn_uses_one_call_and_scores_with_resolved_query(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", False)
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", True)
    monkeypatch.setattr(pipeline, "_get_client", lambda: object())

    history = [
        {"role": "user", "content": "帮我查标签为财务的星舟项目邮件"},
        {"role": "assistant", "content": "找到一封关于星舟项目预算评审的邮件。"},
    ]
    llm_calls = []

    def fake_complete(*args, **kwargs):
        llm_calls.append(kwargs)
        return _completion(
            json.dumps(
                {
                    "query": "星舟项目 批准预算",
                    "sender": "",
                    "date_hint": "",
                    "labels": ["财务"],
                },
                ensure_ascii=False,
            )
        )

    rerank_seen = []
    row = _hit(labels=["财务"])
    monkeypatch.setattr(pipeline, "create_completion", fake_complete)
    monkeypatch.setattr(pipeline, "hybrid_search", lambda q, **kw: [row])
    monkeypatch.setattr(
        pipeline,
        "rerank",
        lambda q, results, **kw: rerank_seen.append(q) or results,
    )

    details = {}
    out = pipeline.retrieve("那它批了多少预算？", history=history, diagnostics=details)

    assert len(llm_calls) == 1
    assert llm_calls[0]["stage"] == "filter"
    sent_messages = llm_calls[0]["messages"]
    assert sent_messages[0]["content"] == pipeline._FUSED_REWRITE_FILTER_SYSTEM
    assert sent_messages[1:3] == history
    assert sent_messages[-1]["content"].endswith("那它批了多少预算？")
    assert details["rewritten_query"] == "星舟项目 批准预算"
    assert details["filters"]["labels"] == ["财务"]
    # Multi-turn scoring invariant: reranker sees the resolved query.
    assert details["scoring_query"] == "星舟项目 批准预算"
    assert rerank_seen == ["星舟项目 批准预算"]
    assert details["extraction"]["status"] == "ok"
    assert details["extraction"]["attempt_count"] == 1
    assert out == [row]

    # Also works cleanly without caller-supplied diagnostics dict.
    llm_calls.clear()
    out_plain = pipeline.retrieve("那它批了多少预算？", history=history)
    assert len(llm_calls) == 1
    assert out_plain == [row]


def test_fused_retrieve_falls_back_to_original_query_when_model_query_is_blank(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", True)
    monkeypatch.setattr(pipeline, "_get_client", lambda: object())
    monkeypatch.setattr(
        pipeline,
        "create_completion",
        lambda *a, **kw: _completion('{"query":"   ","sender":"alice","date_hint":"","labels":[]}'),
    )
    search_seen = []
    rerank_seen = []
    monkeypatch.setattr(pipeline, "hybrid_search", lambda q, **kw: search_seen.append(q) or [_hit()])
    monkeypatch.setattr(pipeline, "rerank", lambda q, results, **kw: rerank_seen.append(q) or results)

    history = [
        {"role": "user", "content": "查一下 alice 的邮件"},
        {"role": "assistant", "content": "好的。"},
    ]
    details = {}
    pipeline.retrieve("那最新的进展是什么？", history=history, diagnostics=details)
    assert details["rewritten_query"] == "那最新的进展是什么？"
    assert details["search_query"] == "那最新的进展是什么？"
    assert details["scoring_query"] == "那最新的进展是什么？"
    assert search_seen == ["那最新的进展是什么？"]
    assert rerank_seen == ["那最新的进展是什么？"]


# ── 3. Fusion disabled & single-turn no-rewrite fallbacks ───────────────────


@pytest.mark.parametrize(
    "enable_rewrite,history",
    [
        (True, None),
        (False, [{"role": "user", "content": "星舟项目"}, {"role": "assistant", "content": "收到"}]),
    ],
)
def test_disabling_fusion_falls_back_to_two_llm_calls(monkeypatch, enable_rewrite, history):
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", False)
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", enable_rewrite)
    monkeypatch.setattr(pipeline, "_get_client", lambda: object())

    llm_calls = []

    def fake_complete(*args, **kwargs):
        llm_calls.append(kwargs)
        if kwargs["stage"] == "rewrite":
            return _completion("星舟项目 预算审批")
        return _completion('{"query":"星舟项目 预算","sender":"","date_hint":"","labels":[]}')

    monkeypatch.setattr(pipeline, "create_completion", fake_complete)
    monkeypatch.setattr(pipeline, "hybrid_search", lambda q, **kw: [_hit()])
    monkeypatch.setattr(pipeline, "rerank", lambda q, results, **kw: results)

    details = {}
    pipeline.retrieve("它批了多少？", history=history, diagnostics=details)

    assert [c["stage"] for c in llm_calls] == ["rewrite", "filter"]
    assert llm_calls[1]["messages"][0]["content"] == pipeline._FILTER_SYSTEM
    assert details["rewritten_query"] == "星舟项目 预算审批"
    assert details["extraction"]["attempt_count"] == 1
    assert details["scoring_query"] == ("星舟项目 预算审批" if history else "它批了多少？")


def test_single_turn_with_query_rewrite_disabled_uses_exact_filter_system(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", True)
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", False)
    monkeypatch.setattr(pipeline, "_get_client", lambda: object())

    llm_calls = []
    monkeypatch.setattr(
        pipeline,
        "create_completion",
        lambda *a, **kw: llm_calls.append(kw) or _completion('{"query":"预算","sender":"","date_hint":"","labels":[]}'),
    )
    monkeypatch.setattr(pipeline, "hybrid_search", lambda q, **kw: [_hit()])
    monkeypatch.setattr(pipeline, "rerank", lambda q, results, **kw: results)

    pipeline.retrieve("查一下预算邮件")
    assert len(llm_calls) == 1
    assert llm_calls[0]["stage"] == "filter"
    assert llm_calls[0]["messages"][0]["content"] == pipeline._FILTER_SYSTEM


# ── 4. Monkeypatch protection sentinels bypass fusion ───────────────────────


def test_monkeypatching_rewrite_query_bypasses_fusion_and_invokes_patched(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", True)
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", True)
    monkeypatch.setattr(pipeline, "_get_client", lambda: object())

    rewrite_calls = []

    def patched_rewrite(q, history=None):
        rewrite_calls.append((q, history))
        return "PATCHED_REWRITE"

    llm_calls = []
    monkeypatch.setattr(pipeline, "rewrite_query", patched_rewrite)
    monkeypatch.setattr(
        pipeline,
        "create_completion",
        lambda *a, **kw: llm_calls.append(kw)
        or _completion('{"query":"PATCHED_QUERY","sender":"","date_hint":"","labels":[]}'),
    )
    monkeypatch.setattr(pipeline, "hybrid_search", lambda q, **kw: [_hit()])
    monkeypatch.setattr(pipeline, "rerank", lambda q, results, **kw: results)

    history = [{"role": "user", "content": "前文"}, {"role": "assistant", "content": "回复"}]
    details = {}
    pipeline.retrieve("原问题", history=history, diagnostics=details)

    assert rewrite_calls == [("原问题", history)]
    assert len(llm_calls) == 1
    assert llm_calls[0]["stage"] == "filter"
    assert llm_calls[0]["messages"][0]["content"] == pipeline._FILTER_SYSTEM
    assert details["rewritten_query"] == "PATCHED_REWRITE"
    assert details["scoring_query"] == "PATCHED_REWRITE"


def test_monkeypatching_extract_filters_bypasses_fusion_and_invokes_patched(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", True)
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", True)
    monkeypatch.setattr(pipeline, "_get_client", lambda: object())

    llm_calls = []
    monkeypatch.setattr(
        pipeline,
        "create_completion",
        lambda *a, **kw: llm_calls.append(kw) or _completion("REWRITTEN_BY_MODEL"),
    )

    extract_calls = []

    # Deliberately strict 1-arg signature to ensure fusion bypass does NOT pass history/rewrite kwargs.
    def strict_patched_extract(q):
        extract_calls.append(q)
        return {"query": "FROM_PATCHED_EXTRACT", "sender": "", "date_hint": "", "labels": []}

    monkeypatch.setattr(pipeline, "extract_filters", strict_patched_extract)
    search_seen = []
    monkeypatch.setattr(pipeline, "hybrid_search", lambda q, **kw: search_seen.append(q) or [_hit()])
    monkeypatch.setattr(pipeline, "rerank", lambda q, results, **kw: results)

    history = [{"role": "user", "content": "前文"}, {"role": "assistant", "content": "回复"}]
    pipeline.retrieve("原问题", history=history)

    assert [c["stage"] for c in llm_calls] == ["rewrite"]
    assert extract_calls == ["REWRITTEN_BY_MODEL"]
    assert search_seen == ["FROM_PATCHED_EXTRACT"]


# ── 5. Direct extract_filters & multi-turn fused sanitization ───────────────


def test_direct_extract_filters_sends_exact_filter_system_and_original_request(monkeypatch):
    monkeypatch.setattr(pipeline, "_get_client", lambda: object())
    monkeypatch.setattr(
        pipeline,
        "_now",
        lambda: datetime(2026, 12, 4, 19, 10, 0, tzinfo=timezone(timedelta(hours=8))),
    )
    built_kwargs = []
    real_build = pipeline.build_model_messages

    def spy_build(*args, **kwargs):
        built_kwargs.append((args, dict(kwargs)))
        return real_build(*args, **kwargs)

    sent = []
    monkeypatch.setattr(pipeline, "build_model_messages", spy_build)
    monkeypatch.setattr(
        pipeline,
        "create_completion",
        lambda *a, **kw: sent.append(kw["messages"])
        or _completion('{"query":"budget","sender":"","date_hint":"","labels":["导入邮件"]}'),
    )

    query = "请检索导入邮件中的项目预算"
    out = pipeline.extract_filters(query)

    assert sent[0][0]["content"] == pipeline._FILTER_SYSTEM
    assert built_kwargs[0][1]["original_request"] == query
    assert built_kwargs[0][1]["history"] is None
    # Single-turn hallucinated label stripped AND original query restored.
    assert out == {"query": query, "sender": "", "date_hint": "", "labels": []}

    # Empty history with rewrite=False still keeps exact _FILTER_SYSTEM.
    sent.clear()
    pipeline.extract_filters(query, history=[])
    assert sent[0][0]["content"] == pipeline._FILTER_SYSTEM


def test_multi_turn_fused_extract_filters_label_guard_and_fail_closed_unknown_keys(monkeypatch):
    monkeypatch.setattr(pipeline, "_get_client", lambda: object())
    monkeypatch.setattr(
        pipeline,
        "_now",
        lambda: datetime(2026, 11, 2, 12, 0, tzinfo=timezone(timedelta(hours=8))),
    )

    built_calls = []
    real_build = pipeline.build_model_messages

    def spy_build(*args, **kwargs):
        built_calls.append(dict(kwargs))
        return real_build(*args, **kwargs)

    monkeypatch.setattr(pipeline, "build_model_messages", spy_build)

    # Case 1: User asked for label in history -> preserve labels and resolved query.
    history_user_label = [
        {"role": "user", "content": "找标签为财务的星舟项目邮件"},
        {"role": "assistant", "content": "已找到 2 封邮件。"},
    ]
    monkeypatch.setattr(
        pipeline,
        "create_completion",
        lambda *a, **kw: _completion(
            json.dumps(
                {"query": "星舟项目 预算", "sender": "", "date_hint": "上周", "labels": ["财务"]},
                ensure_ascii=False,
            )
        ),
    )
    diag1 = {}
    out1 = pipeline.extract_filters("那上周的呢？", diagnostics=diag1, history=history_user_label, rewrite=True)
    assert out1 == {"query": "星舟项目 预算", "sender": "", "date_hint": "上周", "labels": ["财务"]}
    assert diag1["status"] == "ok"
    assert built_calls[-1]["history"] == history_user_label
    assert built_calls[-1]["original_request"] == "那上周的呢？"

    # Case 2: Only assistant mentioned "标签" -> strip hallucinated label, KEEP resolved query!
    history_assistant_label = [
        {"role": "user", "content": "查一下星舟项目邮件"},
        {"role": "assistant", "content": "该邮件标签是项目文档。"},
    ]
    monkeypatch.setattr(
        pipeline,
        "create_completion",
        lambda *a, **kw: _completion(
            json.dumps(
                {"query": "星舟项目 批准预算", "sender": "", "date_hint": "", "labels": ["项目文档"]},
                ensure_ascii=False,
            )
        ),
    )
    out2 = pipeline.extract_filters(
        "那它的预算是多少？", history=history_assistant_label, rewrite=True
    )
    assert out2 == {"query": "星舟项目 批准预算", "sender": "", "date_hint": "", "labels": []}

    # Case 3: Unknown filter key fails closed and preserves parsed_filters in diagnostics.
    bad_payload = {
        "query": "星舟项目 预算",
        "sender": "",
        "date_hint": "",
        "labels": [],
        "recipient": "bob@example.test",
    }
    monkeypatch.setattr(
        pipeline,
        "create_completion",
        lambda *a, **kw: _completion(json.dumps(bad_payload, ensure_ascii=False)),
    )
    diag3 = {}
    with pytest.raises(ValueError, match="无法可靠解析"):
        pipeline.extract_filters(
            "发给 bob 的呢？", diagnostics=diag3, history=history_user_label, rewrite=True
        )
    assert diag3["status"] == "error"
    assert diag3["attempt_count"] == 1
    assert diag3["parsed_filters"] == bad_payload

    # Case 4: Missing-year date hint fails closed inside fused retrieve() before hybrid_search.
    monkeypatch.setattr(
        pipeline,
        "create_completion",
        lambda *a, **kw: _completion('{"query":"星舟项目","sender":"","date_hint":"3月26日","labels":[]}'),
    )
    monkeypatch.setattr(
        pipeline,
        "hybrid_search",
        Mock(side_effect=AssertionError("hybrid_search must not run on invalid date_hint")),
    )
    ret_diag = {}
    with pytest.raises(ValueError, match="无法可靠解析"):
        pipeline.retrieve("那 3 月 26 日的那封呢？", history=history_user_label, diagnostics=ret_diag)
    assert ret_diag["stage"] == "extract_filters"
    assert ret_diag["extraction"]["parsed_filters"]["date_hint"] == "3月26日"


# ── 6. Pre-computed filters + rewritten_query (0 LLM calls) & scoring_query ─


def test_precomputed_filters_and_rewritten_query_make_zero_llm_calls_and_keep_invariants(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", True)
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", True)
    monkeypatch.setattr(
        pipeline,
        "create_completion",
        Mock(side_effect=AssertionError("0 LLM calls allowed when filters + rewritten_query are pre-computed")),
    )
    monkeypatch.setattr(
        pipeline,
        "rewrite_query",
        Mock(side_effect=AssertionError("rewrite_query must not be called")),
    )
    monkeypatch.setattr(
        pipeline,
        "extract_filters",
        Mock(side_effect=AssertionError("extract_filters must not be called")),
    )

    search_seen = []
    rerank_seen = []
    row = _hit(sender="alice@example.test")
    monkeypatch.setattr(
        pipeline,
        "hybrid_search",
        lambda q, **kw: search_seen.append((q, kw)) or [row],
    )
    monkeypatch.setattr(
        pipeline,
        "rerank",
        lambda q, results, **kw: rerank_seen.append(q) or results,
    )

    # Single-turn with filters["query"] present:
    d_single = {}
    out_single = pipeline.retrieve(
        "原单轮问题",
        filters={"query": "过滤后搜索词", "sender": "alice", "date_hint": "", "labels": []},
        rewritten_query="改写后的查询",
        diagnostics=d_single,
    )
    assert out_single == [row]
    assert d_single["rewritten_query"] == "改写后的查询"
    assert d_single["search_query"] == "过滤后搜索词"
    assert d_single["scoring_query"] == "原单轮问题"
    assert search_seen[-1][0] == "过滤后搜索词"
    assert rerank_seen[-1] == "原单轮问题"

    # Multi-turn with filters["query"] stripped (e.g. Self-RAG retry):
    history = [{"role": "user", "content": "星舟项目"}, {"role": "assistant", "content": "详情"}]
    d_multi = {}
    out_multi = pipeline.retrieve(
        "它的审批金额？",
        filters={"sender": "alice", "date_hint": "", "labels": []},
        rewritten_query="星舟项目 审批金额",
        history=history,
        diagnostics=d_multi,
    )
    assert out_multi == [row]
    assert d_multi["rewritten_query"] == "星舟项目 审批金额"
    assert d_multi["search_query"] == "星舟项目 审批金额"
    assert d_multi["scoring_query"] == "星舟项目 审批金额"
    assert search_seen[-1][0] == "星舟项目 审批金额"
    assert rerank_seen[-1] == "星舟项目 审批金额"

    # Multi-turn with empty rewritten_query="" falls back to original query.
    d_empty = {}
    pipeline.retrieve(
        "原追问",
        filters={"sender": "alice"},
        rewritten_query="",
        history=history,
        diagnostics=d_empty,
    )
    assert d_empty["rewritten_query"] == "原追问"
    assert d_empty["search_query"] == "原追问"
    assert d_empty["scoring_query"] == "原追问"
    assert rerank_seen[-1] == "原追问"


def test_precomputed_rewritten_query_without_filters_skips_rewrite_only(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", True)
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", True)
    monkeypatch.setattr(pipeline, "_get_client", lambda: object())

    llm_calls = []
    monkeypatch.setattr(
        pipeline,
        "create_completion",
        lambda *a, **kw: llm_calls.append(kw)
        or _completion('{"query":"星舟预算","sender":"","date_hint":"","labels":[]}'),
    )
    rerank_seen = []
    monkeypatch.setattr(pipeline, "hybrid_search", lambda q, **kw: [_hit()])
    monkeypatch.setattr(pipeline, "rerank", lambda q, results, **kw: rerank_seen.append(q) or results)

    history = [{"role": "user", "content": "星舟项目"}, {"role": "assistant", "content": "ok"}]
    details = {}
    pipeline.retrieve("预算多少？", rewritten_query="星舟项目预算多少", history=history, diagnostics=details)

    assert [c["stage"] for c in llm_calls] == ["filter"]
    assert llm_calls[0]["messages"][0]["content"] == pipeline._FILTER_SYSTEM
    assert llm_calls[0]["messages"][-1]["content"].endswith("星舟项目预算多少")
    assert details["rewritten_query"] == "星舟项目预算多少"
    assert details["scoring_query"] == "星舟项目预算多少"
    assert rerank_seen == ["星舟项目预算多少"]

    # Non-string rewritten_query fails closed before any LLM call.
    llm_calls.clear()
    with pytest.raises(ValueError, match="rewritten_query"):
        pipeline.retrieve("预算多少？", rewritten_query=123)
    assert llm_calls == []


# ── 7. Wave 1 helper wiring: router_model / revision / stage_max_tokens ─────


def test_rewrite_and_filter_wire_router_model_revision_and_stage_max_tokens(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", True)
    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(cfg, "DEEPSEEK_THINKING_MODE", "disabled")
    monkeypatch.setattr(cfg, "MODEL_REVISION", "primary-rev-2026")
    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", "deepseek-chat")
    monkeypatch.setattr(
        cfg,
        "MODEL_CONTEXT_PROFILES",
        {"deepseek-chat": {"revision": "router-rev-1", "stages": {"filter": {"revision": "router-filter-rev-2"}}}},
    )
    monkeypatch.setattr(pipeline, "_get_client", lambda: object())

    build_calls = []
    real_build = pipeline.build_model_messages

    def spy_build(*args, **kwargs):
        build_calls.append(dict(kwargs))
        return real_build(*args, **kwargs)

    llm_calls = []

    def fake_complete(*args, **kwargs):
        llm_calls.append(kwargs)
        if kwargs["stage"] == "rewrite":
            return _completion("rewritten")
        return _completion('{"query":"q","sender":"","date_hint":"","labels":[]}')

    monkeypatch.setattr(pipeline, "build_model_messages", spy_build)
    monkeypatch.setattr(pipeline, "create_completion", fake_complete)

    assert pipeline.rewrite_query("原问题") == "rewritten"
    assert pipeline.extract_filters("原问题")["query"] == "q"

    assert build_calls[0]["model"] == "deepseek-chat"
    assert build_calls[0]["model_revision"] == "router-rev-1"
    assert build_calls[0]["max_output_tokens"] == 256
    assert llm_calls[0]["model"] == "deepseek-chat"
    assert llm_calls[0]["max_tokens"] == 256

    assert build_calls[1]["model"] == "deepseek-chat"
    assert build_calls[1]["model_revision"] == "router-filter-rev-2"
    assert build_calls[1]["max_output_tokens"] == 256
    assert llm_calls[1]["model"] == "deepseek-chat"
    assert llm_calls[1]["max_tokens"] == 256

    # Independent router model without profile must NOT inherit primary MODEL_REVISION.
    monkeypatch.setattr(cfg, "MODEL_CONTEXT_PROFILES", {})
    build_calls.clear()
    llm_calls.clear()
    pipeline.extract_filters("原问题")
    assert build_calls[0]["model"] == "deepseek-chat"
    assert build_calls[0]["model_revision"] is None
    assert llm_calls[0]["max_tokens"] == 256

    # Primary V4 model on official endpoint with thinking disabled -> compact 256.
    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", "")
    build_calls.clear()
    llm_calls.clear()
    pipeline.rewrite_query("原问题")
    pipeline.extract_filters("原问题")
    assert [c["model"] for c in llm_calls] == ["deepseek-v4-flash", "deepseek-v4-flash"]
    assert [c["max_tokens"] for c in llm_calls] == [256, 256]
    assert [b["model_revision"] for b in build_calls] == ["primary-rev-2026", "primary-rev-2026"]

    # Primary V4 model on non-official proxy -> safe thinking budget 1500.
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://proxy.example.com/v1")
    build_calls.clear()
    llm_calls.clear()
    pipeline.rewrite_query("原问题")
    pipeline.extract_filters("原问题")
    assert [c["max_tokens"] for c in llm_calls] == [1500, 1500]
    assert [b["max_output_tokens"] for b in build_calls] == [1500, 1500]

    # Reasoning router model always gets thinking budget 1500.
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", "deepseek-reasoner")
    build_calls.clear()
    llm_calls.clear()
    pipeline.extract_filters("原问题", rewrite=True)
    assert llm_calls[0]["model"] == "deepseek-reasoner"
    assert llm_calls[0]["max_tokens"] == 1500
    assert build_calls[0]["max_output_tokens"] == 1500


def test_fused_retrieve_end_to_end_through_real_create_completion_and_accounting(monkeypatch):
    from agents.runtime import RunContext, use_run_context
    from core.model_clients import model_metrics_snapshot

    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", True)
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", True)
    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(cfg, "DEEPSEEK_THINKING_MODE", "disabled")

    captured = []

    def sdk_create(**kwargs):
        captured.append(kwargs)
        return NS(
            choices=[
                NS(
                    finish_reason="stop",
                    message=NS(
                        content='{"query":"星舟项目预算","sender":"","date_hint":"","labels":["导入邮件"]}',
                        tool_calls=None,
                        refusal=None,
                    ),
                )
            ],
            usage=NS(prompt_tokens=120, completion_tokens=25, total_tokens=145, prompt_cache_hit_tokens=64),
        )

    fake_sdk = NS(
        base_url="https://api.deepseek.com",
        chat=NS(completions=NS(create=sdk_create)),
    )
    monkeypatch.setattr(pipeline, "_get_client", lambda: fake_sdk)
    monkeypatch.setattr(pipeline, "hybrid_search", lambda q, **kw: [_hit()])
    monkeypatch.setattr(pipeline, "rerank", lambda q, results, **kw: results)

    query = "请检索导入邮件中的星舟项目预算"
    run = RunContext()
    details = {}
    with use_run_context(run):
        out = pipeline.retrieve(query, diagnostics=details)

    assert len(out) == 1
    assert len(captured) == 1
    assert captured[0]["max_tokens"] == 256
    assert captured[0]["messages"][0]["content"] == pipeline._FUSED_REWRITE_FILTER_SYSTEM
    # Single-turn hallucinated label stripped & original query restored.
    assert details["filters"] == {"query": query, "sender": "", "date_hint": "", "labels": []}
    assert details["rewritten_query"] == query
    assert details["scoring_query"] == query

    snap = model_metrics_snapshot(run)
    assert snap["call_count"] == 1
    assert snap["calls"][0]["stage"] == "filter"
    assert snap["calls"][0]["reserved_output_tokens"] == 256
    assert run.context_metrics["provider_cache_hit_tokens_total"] == 64


# ── 8. Python 3.10 AST compatibility ────────────────────────────────────────


@pytest.mark.parametrize("rel_path", ["core/pipeline.py", "tests/test_perf_llm_pipeline.py"])
def test_phase3_pipeline_files_parse_under_python_310(rel_path):
    source = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path, feature_version=(3, 10))
    assert isinstance(tree, ast.Module)
