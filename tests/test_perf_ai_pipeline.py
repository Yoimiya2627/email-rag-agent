"""Phase 1 performance & contract tests for AI/Reranker/Pipeline/MCP/Warmup/Sessions."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

import agents.agent_loop as loop_mod
import agents.mailbox_status_agent as status_mod
import agents.tools as tools_mod
import api.main as api
import config.settings as cfg
import core.context_budget as budget_mod
import core.pipeline as pipeline_mod
import core.reranker as reranker_mod
from agents.mcp_adapter import (
    MCPToolBackend,
    REFERENCE_CLOCK_META,
    StreamableHttpMCPClient,
)
from api.sessions import SessionBusyError, SessionStore
from models.schemas import AgentRequest, AgentResponse, IntentType, SearchResult


def _hit(chunk_id: str, email_id: str | None = None, content: str = "evidence", score: float = 0.5) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        email_id=email_id or f"email-{chunk_id}",
        content=content,
        score=score,
        metadata={"subject": f"subj-{chunk_id}", "sender": "alice@example.test", "date": "2026-09-01"},
    )


# ── 1. Cross-Encoder offline-first loading & length-sorted micro-batching ───


def test_cross_encoder_loads_offline_first_and_falls_back_only_on_cache_miss(monkeypatch):
    module = ModuleType("sentence_transformers")
    calls = []

    def constructor(name, **kwargs):
        calls.append((name, dict(kwargs)))
        if kwargs.get("local_files_only"):
            err = OSError("Cannot find the requested files in the disk cache")
            raise err
        return NS(model_name=name, online=True)

    module.CrossEncoder = constructor
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(reranker_mod, "_cross_encoder", None)
    monkeypatch.setattr(reranker_mod, "_cross_encoder_key", None)

    model = reranker_mod._get_cross_encoder()
    assert model.online is True
    assert len(calls) == 2
    assert calls[0][1]["local_files_only"] is True
    assert calls[1][1]["local_files_only"] is False

    # Cached locally on first try -> zero online calls.
    calls.clear()
    monkeypatch.setattr(reranker_mod, "_cross_encoder", None)
    monkeypatch.setattr(reranker_mod, "_cross_encoder_key", None)
    module.CrossEncoder = lambda name, **kwargs: calls.append(kwargs) or NS(cached=True)
    cached = reranker_mod._get_cross_encoder()
    assert cached.cached is True
    assert len(calls) == 1 and calls[0]["local_files_only"] is True


def test_cross_encoder_length_sorts_microbatches_and_preserves_exact_score_parity(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "RERANKER_BACKEND", "cross_encoder", raising=False)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "cpu", raising=False)
    monkeypatch.setattr(cfg, "RERANK_INPUT_CHAR_LIMIT", 1200, raising=False)
    reranker_mod.reset_circuit_breaker()

    # Deterministic content-based scorer so output depends solely on pair text.
    score_by_doc = {
        "short-a": 1.2,
        "L" * 400 + "-best": 9.8,
        "M" * 120 + "-mid": 4.5,
        "tiny": 7.7,
        "L" * 350 + "-low": -2.1,
        "M" * 90 + "-tie1": 3.0,
        "M" * 90 + "-tie2": 3.0,
    }
    observed = {}

    class RecordingCrossEncoder:
        def predict(self, pairs, batch_size=32, show_progress_bar=None):
            observed["pairs"] = list(pairs)
            observed["batch_size"] = batch_size
            observed["show_progress_bar"] = show_progress_bar
            return [score_by_doc[doc] for _q, doc in pairs]

    monkeypatch.setattr(reranker_mod, "_get_cross_encoder", lambda: RecordingCrossEncoder())
    docs = list(score_by_doc.keys())
    candidates = [_hit(f"c{i}", content=doc, score=0.1 * (len(docs) - i)) for i, doc in enumerate(docs)]

    out = reranker_mod.rerank("预算审批", candidates, top_n=len(candidates))

    # Predict received pairs sorted descending by combined length with CPU micro-batch size 4.
    pair_lens = [len(q) + len(d) for q, d in observed["pairs"]]
    assert pair_lens == sorted(pair_lens, reverse=True)
    assert observed["batch_size"] == 4
    assert observed["show_progress_bar"] is False

    # Unsorted scores map back to exact original items and preserve original order on ties.
    expected_ids = ["c1", "c3", "c2", "c5", "c6", "c0", "c4"]
    assert [r.chunk_id for r in out] == expected_ids
    assert [r.score for r in out] == [9.8, 7.7, 4.5, 3.0, 3.0, 1.2, -2.1]

    # Configurable CROSS_ENCODER_BATCH_SIZE override works too.
    monkeypatch.setattr(cfg, "CROSS_ENCODER_BATCH_SIZE", 8, raising=False)
    reranker_mod.rerank("预算审批", candidates, top_n=3)
    assert observed["batch_size"] == 8


# ── 2. search_emails top-K rerank_limit cap without mixing score scales ─────


def test_retrieve_rerank_limit_scores_head_only_and_keeps_tail_strictly_behind(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "RERANKER_BACKEND", "cross_encoder", raising=False)
    reranker_mod.reset_circuit_breaker()

    # 30 RRF candidates with positive RRF scores (0.03 .. 0.001).
    rrf_hits = [_hit(f"c{i}", email_id=f"e{i}", content=f"doc-{i}", score=0.03 - i * 0.0005) for i in range(30)]
    monkeypatch.setattr(pipeline_mod, "hybrid_search", lambda q, **kw: list(rrf_hits))

    scored_pairs = []

    class NegativeLogitEncoder:
        # Deliberately emit NEGATIVE logits (below tail's positive RRF scores!)
        # to prove reranked head is NEVER re-sorted/mixed with RRF tail scores.
        def predict(self, pairs, batch_size=32, show_progress_bar=None):
            scored_pairs.extend(pairs)
            return [-10.0 + float(doc.split("-")[1]) * 0.1 for _q, doc in pairs]

    monkeypatch.setattr(reranker_mod, "_get_cross_encoder", lambda: NegativeLogitEncoder())

    diagnostics = {}
    out = pipeline_mod.retrieve("budget", filters={}, top_n=25, fetch_k=30, rerank_limit=6, diagnostics=diagnostics)

    # Only top 6 candidates were scored by the Cross-Encoder.
    assert len(scored_pairs) == 6
    assert diagnostics["rerank_limit"] == 6
    assert diagnostics["rerank_scored_count"] == 6
    assert len(out) == 25

    # Head (first 6) is reranked by Cross-Encoder logits (-9.5 .. -10.0) -> c5..c0.
    assert [r.chunk_id for r in out[:6]] == ["c5", "c4", "c3", "c2", "c1", "c0"]
    assert all(r.score < 0 for r in out[:6])
    # Tail (indices 6..24) stays strictly behind head in original RRF order (c6..c24),
    # even though tail RRF scores (>0) are numerically larger than head logits (<0)!
    assert [r.chunk_id for r in out[6:]] == [f"c{i}" for i in range(6, 25)]
    assert all(r.score > 0 for r in out[6:])

    with pytest.raises(ValueError, match="rerank_limit"):
        pipeline_mod.retrieve("budget", filters={}, rerank_limit=0)


def test_search_emails_caps_rerank_limit_and_preserves_dedup_and_pagination(monkeypatch):
    captured = {}

    def fake_retrieve(query, *, filters=None, top_n=None, fetch_k=None, rerank_limit=None, **kw):
        captured.update(top_n=top_n, fetch_k=fetch_k, rerank_limit=rerank_limit)
        # Include duplicate email_ids across head and tail to test deduplication.
        return [
            _hit("c0", email_id="e0", score=-1.0),
            _hit("c0_dup", email_id="e0", score=-2.0),
            _hit("c1", email_id="e1", score=-3.0),
            _hit("c2", email_id="e2", score=0.02),
            _hit("c3", email_id="e3", score=0.01),
            _hit("c1_dup", email_id="e1", score=0.005),
            _hit("c4", email_id="e4", score=0.001),
        ]

    monkeypatch.setattr(tools_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(cfg, "SEARCH_PAGE_CANDIDATES", 100, raising=False)

    page1 = tools_mod.search_emails(query="budget-cap-test", limit=3)
    assert captured == {"top_n": 100, "fetch_k": 100, "rerank_limit": 20}
    assert [item["email_id"] for item in page1["items"]] == ["e0", "e1", "e2"]
    assert page1["has_more"] is True and page1["next_cursor"]

    # Pagination cursor reuses cached snapshot without calling retrieve again.
    monkeypatch.setattr(tools_mod, "retrieve", Mock(side_effect=AssertionError("snapshot must be reused")))
    page2 = tools_mod.search_emails(query="budget-cap-test", limit=3, cursor=page1["next_cursor"])
    assert [item["email_id"] for item in page2["items"]] == ["e3", "e4"]
    assert page2["has_more"] is False


# ── 3. KV prefix cache friendliness & relative-date preservation ────────────


def test_extract_filters_keeps_system_prompt_static_and_places_reference_time_in_user(monkeypatch):
    monkeypatch.setattr(cfg, "RETRIEVAL_TIMEZONE", "")
    monkeypatch.setattr(cfg, "RETRIEVAL_TIMEZONE_OFFSET_HOURS", 8)
    tz = timezone(timedelta(hours=8))
    current_now = [datetime(2026, 12, 4, 19, 10, 12, 123456, tzinfo=tz)]
    monkeypatch.setattr(pipeline_mod, "_now", lambda: current_now[0])
    monkeypatch.setattr(pipeline_mod, "_get_client", lambda: object())

    sent = []

    def fake_complete(*args, **kwargs):
        sent.append(kwargs["messages"])
        return NS(choices=[NS(finish_reason="stop", message=NS(content='{"query":"预算","sender":"","date_hint":"上周","labels":[]}'))])

    monkeypatch.setattr(pipeline_mod, "create_completion", fake_complete)

    first = pipeline_mod.extract_filters("上周关于预算的邮件")
    current_now[0] = datetime(2026, 12, 4, 19, 10, 48, 987654, tzinfo=tz)
    second = pipeline_mod.extract_filters("上周关于预算的邮件")
    assert first["date_hint"] == second["date_hint"] == "上周"

    # System prompt is 100% static (no timestamp injected at all!).
    assert sent[0][0]["content"] == sent[1][0]["content"] == pipeline_mod._FILTER_SYSTEM
    assert "2026-12-04" not in sent[0][0]["content"]
    # Dynamic reference timestamp is cleanly truncated to minute in the user message.
    assert "2026-12-04T19:10:00+08:00" in sent[0][-1]["content"]
    assert "2026-12-04T19:10:00+08:00" in sent[1][-1]["content"]
    assert "123456" not in sent[0][-1]["content"]
    assert sent[0][-1]["content"].endswith("上周关于预算的邮件")


def test_agent_loop_system_prompt_is_kv_cache_stable_within_hour(monkeypatch):
    monkeypatch.setattr(cfg, "RETRIEVAL_TIMEZONE", "")
    monkeypatch.setattr(cfg, "RETRIEVAL_TIMEZONE_OFFSET_HOURS", 8)
    tz = timezone(timedelta(hours=8))

    t1 = datetime(2026, 12, 4, 19, 2, 11, 111111, tzinfo=tz)
    t2 = datetime(2026, 12, 4, 19, 58, 59, 999999, tzinfo=tz)
    t3 = datetime(2026, 12, 4, 20, 1, 0, 123456, tzinfo=tz)

    monkeypatch.setattr(pipeline_mod, "_now", lambda: t1)
    p1 = loop_mod._system_prompt()
    monkeypatch.setattr(pipeline_mod, "_now", lambda: t2)
    p2 = loop_mod._system_prompt()
    monkeypatch.setattr(pipeline_mod, "_now", lambda: t3)
    p3 = loop_mod._system_prompt()

    # Exact byte-for-byte identical system prompt across the entire hour.
    assert p1 == p2
    assert "111111" not in p1 and "2026-12-04T19:00:00+08:00" in p1
    # Even across hours, the entire static prefix (rules + timezone + DST) stays identical!
    static = loop_mod._static_system_prompt()
    assert p1.startswith(static) and p3.startswith(static)


# ── 4. Zero double classify_intent on non-status status_candidate queries ───


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream"])
def test_non_status_candidate_calls_classify_intent_only_once(tmp_path, monkeypatch, endpoint):
    store = SessionStore(path=tmp_path / "sessions.sqlite3")
    monkeypatch.setattr(api, "sessions", store)
    monkeypatch.setattr(cfg, "ENABLE_CONTEXT_SUMMARY", False)
    monkeypatch.setattr(cfg, "ENABLE_CONTEXT_CANDIDATES", False)

    # Matches status_candidate (mentions 邮箱 + 多少) but NOT deterministic is_mailbox_status_question.
    query = "上个月项目邮件里大概提到了多少次预算接入方案"
    assert status_mod.status_candidate(query) is True
    assert status_mod.is_mailbox_status_question(query) is False

    classify_calls = []

    def fake_classify(q, history=None):
        classify_calls.append(q)
        return IntentType.ANALYZE

    monkeypatch.setattr("agents.coordinator.classify_intent", fake_classify)
    monkeypatch.setattr(
        "agents.analyzer_agent.AnalyzerAgent.run",
        lambda self, req, memory=None: AgentResponse(answer="统计完成", sources=[], metadata={"status": "success"}),
    )

    client = TestClient(api.app)
    response = client.post(endpoint, json={"query": query, "session_id": f"dedup-{endpoint.strip('/')}"})
    assert response.status_code == 200
    assert len(classify_calls) == 1

    # Direct backward-compatible caller without classified_out still returns None.
    classify_calls.clear()
    assert status_mod.direct_mailbox_status_response(AgentRequest(query=query), "local") is None
    assert len(classify_calls) == 1


# ── 5. Warmup completeness & turn-local context_state memoization ───────────


def test_warm_components_warms_reranker_and_lexical_index_gracefully(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "RERANKER_BACKEND", "cross_encoder", raising=False)
    monkeypatch.setattr(cfg, "ENABLE_BM25", True)

    calls = []
    monkeypatch.setattr(api, "verify_collection_readiness", lambda: calls.append("verify") or {"chunk_count": 5})
    monkeypatch.setattr("core.embedder.embed_texts", lambda texts: calls.append("embed") or [[0.0]])
    monkeypatch.setattr("core.generator._get_client", lambda: calls.append("client") or object())
    monkeypatch.setattr("core.reranker._get_cross_encoder", lambda: calls.append("reranker") or object())
    monkeypatch.setattr("core.retriever._get_bm25_index", lambda: calls.append("bm25") or ("idx", [], []))

    result = api._warm_components()
    assert calls == ["verify", "embed", "client", "reranker", "bm25"]
    assert result["reranker"] == "initialized"
    assert result["lexical_index"] == "initialized"

    # Empty or missing lexical index degrades gracefully without failing warmup.
    monkeypatch.setattr("core.retriever._get_bm25_index", lambda: None)
    assert api._warm_components()["lexical_index"] == "empty"
    monkeypatch.setattr("core.retriever._get_bm25_index", Mock(side_effect=RuntimeError("missing")))
    assert api._warm_components()["lexical_index"] == "skipped"


def test_prepare_session_context_calls_context_state_once_per_turn(tmp_path, monkeypatch):
    store = SessionStore(path=tmp_path / "sessions.sqlite3")
    monkeypatch.setattr(api, "sessions", store)
    monkeypatch.setattr(cfg, "ENABLE_CONTEXT_OPTIMIZATION", True)
    monkeypatch.setattr(cfg, "ENABLE_CONTEXT_SUMMARY", False)
    monkeypatch.setattr(cfg, "ENABLE_CONTEXT_CANDIDATES", False)

    calls = []
    original = store.context_state

    def tracked(owner, sid):
        calls.append((owner, sid))
        return original(owner, sid)

    monkeypatch.setattr(store, "context_state", tracked)
    monkeypatch.setattr(api, "route", lambda req, memory=None, **kw: AgentResponse(answer="ok"))

    client = TestClient(api.app)
    res = client.post("/chat", json={"query": "查一下项目预算", "session_id": "memo-1"})
    assert res.status_code == 200
    assert len(calls) == 1


# ── 6. SessionStore per-session locking & incremental byte accounting ───────


def test_session_store_allows_concurrent_different_sessions_while_blocking_same_session(tmp_path):
    store = SessionStore(path=tmp_path / "sessions.sqlite3")
    # Pre-seed session A so commit exercises SQLite append_turns under slow I/O.
    with store.turn("owner", "sess-a") as mem:
        mem.append_turn("init", "ok")

    io_entered = threading.Event()
    io_release = threading.Event()
    original_append = store.repository.append_turns

    def slow_append(owner, sid, turns, **kwargs):
        if sid == "sess-a":
            io_entered.set()
            assert io_release.wait(5), "test did not release slow SQLite write"
        return original_append(owner, sid, turns, **kwargs)

    def run_session_a():
        with store.turn("owner", "sess-a") as mem:
            mem.append_turn("q-a", "a-a")

    with patch.object(store.repository, "append_turns", side_effect=slow_append):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(run_session_a)
            try:
                assert io_entered.wait(3)
                # Same session still fails immediately with SessionBusyError (HTTP 409).
                with pytest.raises(SessionBusyError):
                    with store.turn("owner", "sess-a"):
                        pass
                # Different session completes immediately WITHOUT blocking on sess-a's SQLite I/O!
                t0 = time.perf_counter()
                with store.turn("owner", "sess-b") as mem_b:
                    mem_b.append_turn("q-b", "a-b")
                elapsed = time.perf_counter() - t0
                assert elapsed < 1.0
            finally:
                io_release.set()
            fut_a.result(timeout=5)

    assert len(store.history("owner", "sess-a")["turns"]) == 2
    assert len(store.history("owner", "sess-b")["turns"]) == 1
    assert store.cached_bytes == sum(e.cached_bytes for e in store._entries.values())
    live_bytes = sum(e.memory.cache_size() + 256 for e in store._entries.values())
    assert abs(store.cached_bytes - live_bytes) <= 128


# ── 7. Accurate CJK token estimation & persistent MCP client reuse ──────────


def test_cjk_token_estimation_cuts_bloat_while_preserving_upper_bound_contract():
    cjk_text = "请核对第三季度星舟项目预算审批邮件中的各项费用明细与付款周期。" * 40
    messages = [{"role": "user", "content": cjk_text}]
    usage = budget_mod.measure_context(messages)
    raw = json.dumps([messages, []], ensure_ascii=False, default=str)
    raw_utf8_bytes = len(raw.encode("utf-8"))

    assert usage["token_estimation_method"] == "utf8_bytes_upper_bound"
    # Strictly tighter than naive 3-byte/CJK-char UTF-8 length (>2x savings on Chinese text).
    assert usage["estimated_input_tokens"] < raw_utf8_bytes * 0.55
    # Still safely above character count (conservative upper bound for BPE tokenizers).
    assert usage["estimated_input_tokens"] > len(raw)


def test_mcp_backend_singleton_reuses_persistent_loop_and_session_and_reconnects(monkeypatch):
    import mcp
    import mcp.client.streamable_http as http

    state = NS(init_count=0, enter_count=0, exit_count=0, fail_next_list=False, loop_ids=set())

    class PooledSession:
        def __init__(self, *args):
            pass

        async def __aenter__(self):
            state.enter_count += 1
            return self

        async def __aexit__(self, *args):
            state.exit_count += 1

        async def initialize(self):
            state.init_count += 1
            state.loop_ids.add(id(asyncio.get_running_loop()))

        async def list_tools(self):
            state.loop_ids.add(id(asyncio.get_running_loop()))
            if state.fail_next_list:
                state.fail_next_list = False
                raise ConnectionError("simulated broken keep-alive connection")
            return NS(tools=[
                NS(
                    name="email_stats",
                    description="Stats",
                    inputSchema={"type": "object", "properties": {}},
                    meta={REFERENCE_CLOCK_META: 1},
                )
            ])

        async def call_tool(self, name, arguments=None, **kwargs):
            state.loop_ids.add(id(asyncio.get_running_loop()))
            return NS(isError=False, structuredContent={"total_emails": 7})

    @asynccontextmanager
    async def transport(*args, **kwargs):
        yield None, None, None

    monkeypatch.setattr(mcp, "ClientSession", PooledSession)
    monkeypatch.setattr(http, "streamablehttp_client", transport)
    monkeypatch.setattr(cfg, "AGENT_TOOL_BACKEND", "mcp")
    monkeypatch.setattr(cfg, "MCP_SERVER_URL", "http://offline-pooled.invalid/mcp")
    monkeypatch.setattr(cfg, "MCP_TOOL_SCHEMA_CACHE_SECONDS", 60)
    loop_mod.close_mcp_backend()

    try:
        # Cached singleton MCPToolBackend in agent_loop across calls.
        b1 = loop_mod._get_tool_backend()
        b2 = loop_mod._get_tool_backend()
        assert b1 is b2
        assert isinstance(b1, MCPToolBackend)
        assert isinstance(b1.client, StreamableHttpMCPClient)

        # list_tools + 2x call_tool share ONE persistent event loop and ONE initialized ClientSession!
        schemas1 = b1.tool_schemas()
        schemas2 = b2.tool_schemas()  # Served from schema cache (honors MCP_TOOL_SCHEMA_CACHE_SECONDS).
        assert schemas1 == schemas2
        out1 = b1.call_tool("email_stats", {})
        out2 = b2.call_tool("email_stats", {})
        assert out1["status"] == out2["status"] == "success"
        assert out1["data"] == {"total_emails": 7}
        assert state.init_count == 1
        assert state.enter_count == 1
        assert len(state.loop_ids) == 1

        # Simulated transport drop on reused session -> cleanly tears down and reconnects!
        state.fail_next_list = True
        refreshed = b1.refresh_tools()
        assert refreshed == schemas1
        assert state.init_count == 2
        assert state.exit_count == 1
    finally:
        loop_mod.close_mcp_backend()

    # Clean teardown exited the final pooled session cleanly.
    assert state.exit_count == 2
