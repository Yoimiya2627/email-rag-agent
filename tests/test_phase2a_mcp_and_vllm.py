"""Phase 2A regression tests: MCP hardening, vLLM/Qwen3 compatibility, and transient retry."""
from __future__ import annotations

import ast
import asyncio
import contextvars
import copy
import runpy
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import httpx
import pytest
from openai import APIStatusError
from starlette.requests import Request

import agents.agent_loop as agent_loop
import agents.tools as tools
import config.settings as cfg
import core.generator as generator
import core.model_clients as model_clients
import core.pipeline as pipeline
import core.reranker as reranker
import mcp_server
from agents.approvals import ApprovalStore
from agents.execution_scope import ExecutionScope, use_execution_scope
from agents.mcp_adapter import (
    IDEMPOTENCY_KEY_META,
    MCPReferenceClockError,
    MCPToolBackend,
    REFERENCE_CLOCK_META,
    StreamableHttpMCPClient,
    build_mcp_idempotency_key,
)
from agents.runtime import (
    RunCancelled,
    RunContext,
    RunDeadlineExceeded,
    current_run,
    tool_error,
    use_run_context,
)
from core.model_outcomes import (
    ModelOutputError,
    _LeadingThinkFilter,
    outcome_metadata,
    strip_thinking_tags,
    text_from_choice,
)
from core.run_reference import prepare_reference, run_reference
from models.schemas import AgentRequest, SearchResult

ROOT = Path(__file__).resolve().parent.parent


def _sdk_status_error(status: int, message: str = "transient provider failure") -> APIStatusError:
    req = httpx.Request("POST", "http://offline.invalid/v1/chat/completions")
    resp = httpx.Response(status, request=req)
    return APIStatusError(message, response=resp, body={"error": message})


# ── Part 2A-1.1: FastMCP Async Worker-Thread Offload & Sync Compatibility ───


def test_fastmcp_offloads_blocking_tools_and_resources_without_blocking_event_loop(monkeypatch):
    monkeypatch.setattr(cfg, "MCP_HOST", "127.0.0.1")
    monkeypatch.setattr(cfg, "MCP_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "MCP_OWNER_ID", "local")

    from mcp.server.lowlevel.server import request_ctx
    from mcp.shared.context import RequestContext
    from mcp.types import RequestParams

    t0 = datetime(2026, 5, 1, 8, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 5, 2, 8, 0, tzinfo=timezone.utc)
    with pipeline._fixed_reference_time(t0):
        clock0 = prepare_reference()[1]
    with pipeline._fixed_reference_time(t1):
        clock1 = prepare_reference()[1]

    tool_threads: list[int] = []
    resource_threads: list[int] = []
    observed_clocks: dict[str, datetime] = {}

    def slow_call_tool(name: str, arguments: dict):
        tool_threads.append(threading.get_ident())
        tag = arguments.get("query", name)
        observed_clocks[tag] = pipeline._now()
        time.sleep(0.30)
        return {"_tool_result": 1, "status": "success", "data": {"tag": tag}, "error": None, "error_code": None, "side_effect_state": "none", "evidence_refs": []}

    def slow_get_email(email_id: str):
        resource_threads.append(threading.get_ident())
        time.sleep(0.30)
        return {"email_id": email_id, "subject": "Offloaded"}

    def slow_stats():
        resource_threads.append(threading.get_ident())
        time.sleep(0.20)
        return {"total_emails": 42}

    monkeypatch.setattr(tools, "call_tool", slow_call_tool)
    monkeypatch.setattr(mcp_server, "get_email", slow_get_email)
    monkeypatch.setattr(mcp_server, "email_stats", slow_stats)

    server = mcp_server.build_server()

    async def run_concurrent():
        loop_tid = threading.get_ident()
        heartbeat_ticks = 0
        stop_heartbeat = False

        async def heartbeat():
            nonlocal heartbeat_ticks
            while not stop_heartbeat:
                await asyncio.sleep(0.015)
                heartbeat_ticks += 1

        async def invoke_with_clock(query_tag: str, clock_contract: dict):
            token = request_ctx.set(
                RequestContext(
                    request_id=f"req-{query_tag}",
                    session=None,
                    lifespan_context=None,
                    meta=RequestParams.Meta(**{REFERENCE_CLOCK_META: clock_contract}),
                )
            )
            try:
                _, structured = await server.call_tool("search_emails", {"query": query_tag})
                return structured
            finally:
                request_ctx.reset(token)

        hb_task = asyncio.create_task(heartbeat())
        started = time.perf_counter()
        try:
            res_a, res_b, email_res, stats_res = await asyncio.gather(
                invoke_with_clock("q0", clock0),
                invoke_with_clock("q1", clock1),
                server.read_resource("email://e-offload"),
                server.read_resource("email-corpus://stats"),
            )
        finally:
            stop_heartbeat = True
            await hb_task
        elapsed = time.perf_counter() - started
        return loop_tid, heartbeat_ticks, elapsed, res_a, res_b, email_res, stats_res

    loop_tid, ticks, elapsed, res_a, res_b, email_res, stats_res = asyncio.run(run_concurrent())

    # Event loop remained responsive while 3x 300ms + 200ms (1.10s serial) sync calls ran in parallel threads.
    assert ticks >= 3
    assert elapsed < 0.90
    assert tool_threads and all(tid != loop_tid for tid in tool_threads)
    assert resource_threads and all(tid != loop_tid for tid in resource_threads)
    # Per-task ContextVars propagated accurately without cross-thread contamination.
    assert observed_clocks["q0"] == t0
    assert observed_clocks["q1"] == t1
    assert res_a["reference_clock"] == clock0
    assert res_b["reference_clock"] == clock1
    assert "e-offload" in email_res[0].content
    assert "42" in stats_res[0].content

    # Direct synchronous Python helpers remain synchronously callable for existing unit tests.
    sync_tool = mcp_server._trusted_tool("email_stats", tools.email_stats)
    assert sync_tool()["status"] == "success"
    assert '"e-sync"' in mcp_server.read_email_resource("e-sync")
    assert '"total_emails": 42' in mcp_server.read_email_corpus_stats_resource()


# ── Part 2A-1.2: Cross-Retry MCP Approval Idempotency (No run_id Mixing) ────


def test_build_mcp_idempotency_key_deterministic_without_run_id():
    args_1 = {"to": ["a@example.test"], "subject": "S", "body": "B", "rationale": "R"}
    args_1_reordered = {"rationale": "R", "body": "B", "subject": "S", "to": ["a@example.test"]}
    args_2 = {"to": ["b@example.test"], "subject": "S", "body": "B", "rationale": "R"}

    k1 = build_mcp_idempotency_key("op-retry-100", args_1)
    k2 = build_mcp_idempotency_key("op-retry-100", args_1_reordered)
    k_diff_args = build_mcp_idempotency_key("op-retry-100", args_2)
    k_diff_op = build_mcp_idempotency_key("op-retry-200", args_1)

    assert k1 == k2
    assert k1.startswith("mcp:") and len(k1) <= 128
    assert k1 != k_diff_args
    assert k1 != k_diff_op

    for invalid_op in ("", "   ", "bad\nkey", "bad\rkey", "x" * 129):
        with pytest.raises(ValueError):
            build_mcp_idempotency_key(invalid_op, args_1)


def test_mcp_cross_retry_different_run_ids_share_single_approval(monkeypatch, tmp_path):
    import mcp
    import mcp.client.streamable_http as http
    from mcp.server.lowlevel.server import request_ctx
    from mcp.shared.context import RequestContext
    from mcp.types import RequestParams

    approval_path = tmp_path / "mcp_approvals.sqlite3"
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))
    monkeypatch.setattr(cfg, "MCP_HOST", "127.0.0.1")
    monkeypatch.setattr(cfg, "MCP_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "MCP_OWNER_ID", "local")
    monkeypatch.setattr(cfg, "MCP_READ_ONLY_MODE", False)
    monkeypatch.setattr(cfg, "MCP_ALLOWED_TOOLS", [])

    server = mcp_server.build_server()
    wire_metas: list[dict] = []

    class InProcSession:
        def __init__(self, *args):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def initialize(self):
            pass

        async def list_tools(self):
            return NS(tools=await server.list_tools())

        async def call_tool(self, name, arguments=None, **kwargs):
            meta_dict = copy.deepcopy(kwargs.get("meta") or {})
            wire_metas.append(meta_dict)
            meta_obj = RequestParams.Meta(**meta_dict) if meta_dict else None

            async def _invoke_isolated():
                token = request_ctx.set(
                    RequestContext(
                        request_id="wire-req",
                        session=None,
                        lifespan_context=None,
                        meta=meta_obj,
                    )
                )
                try:
                    _, structured = await server.call_tool(name, arguments or {})
                    return NS(isError=False, structuredContent=structured)
                finally:
                    request_ctx.reset(token)

            # Isolated contextvars.Context ensures client ExecutionScope never leaks in-memory;
            # server receives ONLY what travelled over MCP _meta!
            return await contextvars.Context().run(_invoke_isolated)

    @asynccontextmanager
    async def fake_transport(*args, **kwargs):
        yield None, None, None

    monkeypatch.setattr(mcp, "ClientSession", InProcSession)
    monkeypatch.setattr(http, "streamablehttp_client", fake_transport)

    args_primary = {
        "to": ["lead@example.test"],
        "subject": "Q4 Plan",
        "body": "Draft content",
        "rationale": "User asked to submit draft",
    }
    args_secondary = {
        "to": ["finance@example.test"],
        "subject": "Q4 Budget",
        "body": "Budget body",
        "rationale": "Second action in same operation",
    }

    # Attempt 1: run_id = "run-attempt-1"
    backend_1 = MCPToolBackend(StreamableHttpMCPClient("http://offline.invalid/mcp"))
    try:
        with use_execution_scope(ExecutionScope("local", operation_key="logical-op-77")), use_run_context(
            RunContext(owner_id="local", run_id="run-attempt-1")
        ):
            res_1 = backend_1.call_tool("send_email", args_primary)
            res_2_first = backend_1.call_tool("send_email", args_secondary)
    finally:
        backend_1.close()

    # Attempt 2 (retry!): brand-new backend + brand-new RunContext with different run_id!
    backend_2 = MCPToolBackend(StreamableHttpMCPClient("http://offline.invalid/mcp"))
    try:
        with use_execution_scope(ExecutionScope("local", operation_key="logical-op-77")), use_run_context(
            RunContext(owner_id="local", run_id="run-attempt-2")
        ):
            res_1_retry = backend_2.call_tool("send_email", dict(reversed(list(args_primary.items()))))
            res_2_retry = backend_2.call_tool("send_email", args_secondary)

        # Distinct operation_key creates a brand-new approval record.
        with use_execution_scope(ExecutionScope("local", operation_key="logical-op-88")), use_run_context(
            RunContext(owner_id="local", run_id="run-attempt-3")
        ):
            res_new_op = backend_2.call_tool("send_email", args_primary)
    finally:
        backend_2.close()

    assert res_1["status"] == res_1_retry["status"] == "approval_required"
    assert res_1["data"]["approval_id"] == res_1_retry["data"]["approval_id"]
    assert res_2_first["data"]["approval_id"] == res_2_retry["data"]["approval_id"]
    assert res_1["data"]["approval_id"] != res_2_first["data"]["approval_id"]
    assert res_new_op["data"]["approval_id"] != res_1["data"]["approval_id"]

    assert wire_metas[0][IDEMPOTENCY_KEY_META] == wire_metas[2][IDEMPOTENCY_KEY_META]
    assert "run-attempt-1" not in wire_metas[0][IDEMPOTENCY_KEY_META]
    assert len(ApprovalStore(approval_path).list(owner_id="local")) == 3


@pytest.mark.parametrize("bad_idem", [None, "", "   ", 123, "line\nbreak", "x" * 129])
def test_malformed_server_idempotency_key_rejected_before_tool_execution(monkeypatch, bad_idem):
    seen = []
    monkeypatch.setattr(tools, "call_tool", lambda *a, **kw: seen.append(1))
    wrapped = mcp_server._trusted_tool(
        "send_email",
        tools.send_email,
        context_provider=lambda: NS(request_context=NS(meta={IDEMPOTENCY_KEY_META: bad_idem})),
    )
    out = wrapped(to=["a@example.test"], subject="S", body="B", rationale="R")
    assert out["status"] == "error"
    assert out["error_code"] == "mcp_idempotency_key_invalid"
    assert out["side_effect_state"] == "none"
    assert seen == []


# ── Part 2A-1.3: 0.0.0.0 Public URL & DNS Rebinding Protection ──────────────


def test_wildcard_bind_uses_public_url_and_enables_dns_rebinding_protection(monkeypatch):
    from mcp.server.transport_security import TransportSecurityMiddleware

    monkeypatch.setattr(cfg, "MCP_HOST", "0.0.0.0")
    monkeypatch.setattr(cfg, "MCP_PORT", 8001)
    monkeypatch.setattr(cfg, "MCP_AUTH_TOKEN", "container-secret-token")
    monkeypatch.setattr(cfg, "MCP_PUBLIC_URL", "https://mcp.internal.example:8443")

    server = mcp_server.build_server()

    issuer = str(server.settings.auth.issuer_url).rstrip("/")
    resource_url = str(server.settings.auth.resource_server_url)
    assert issuer == "https://mcp.internal.example:8443"
    assert resource_url == "https://mcp.internal.example:8443/mcp"
    assert "0.0.0.0" not in issuer and "0.0.0.0" not in resource_url

    token = asyncio.run(server._token_verifier.verify_token("container-secret-token"))
    assert token is not None
    assert token.resource == "https://mcp.internal.example:8443/mcp"
    assert "0.0.0.0" not in token.resource

    ts = server.settings.transport_security
    assert ts is not None
    assert ts.enable_dns_rebinding_protection is True
    assert "0.0.0.0" not in ts.allowed_hosts

    middleware = TransportSecurityMiddleware(ts)

    def _make_req(host: str, origin: str | None = None) -> Request:
        headers = [(b"host", host.encode("latin-1")), (b"content-type", b"application/json")]
        if origin is not None:
            headers.append((b"origin", origin.encode("latin-1")))
        return Request({"type": "http", "method": "POST", "path": "/mcp", "headers": headers})

    assert asyncio.run(middleware.validate_request(_make_req("mcp.internal.example:8443"), is_post=True)) is None
    assert asyncio.run(middleware.validate_request(_make_req("127.0.0.1:8001"), is_post=True)) is None
    rebind_resp = asyncio.run(middleware.validate_request(_make_req("rebind.attacker.invalid:8001"), is_post=True))
    assert rebind_resp is not None and rebind_resp.status_code == 421
    bad_origin_resp = asyncio.run(
        middleware.validate_request(
            _make_req("mcp.internal.example:8443", origin="http://evil.attacker.invalid"),
            is_post=True,
        )
    )
    assert bad_origin_resp is not None and bad_origin_resp.status_code == 403


def test_wildcard_bind_without_public_url_falls_back_to_loopback_and_rejects_wildcard_public_url(monkeypatch):
    monkeypatch.setattr(cfg, "MCP_HOST", "0.0.0.0")
    monkeypatch.setattr(cfg, "MCP_PORT", 9001)
    monkeypatch.setattr(cfg, "MCP_AUTH_TOKEN", "container-secret-token")
    monkeypatch.setattr(cfg, "MCP_PUBLIC_URL", "")

    server = mcp_server.build_server()
    assert str(server.settings.auth.issuer_url).rstrip("/") == "http://127.0.0.1:9001"
    assert str(server.settings.auth.resource_server_url) == "http://127.0.0.1:9001/mcp"
    assert server.settings.transport_security is not None
    assert server.settings.transport_security.enable_dns_rebinding_protection is True

    for bad_public in ("http://0.0.0.0:8001", "http://[::]:8001", "ftp://mcp.local:8001", "http://u:p@mcp.local:8001"):
        monkeypatch.setattr(cfg, "MCP_PUBLIC_URL", bad_public)
        with pytest.raises(ValueError, match="MCP_PUBLIC_URL"):
            mcp_server.build_server()


# ── Part 2A-1.4: Pre-Execution Errors Stay "error", Never Upgraded to "unknown"


def test_mcp_pre_execution_write_errors_remain_error_while_uncertain_failures_stay_unknown(monkeypatch):
    monkeypatch.setattr(cfg, "MCP_OWNER_ID", "local")
    monkeypatch.setattr(cfg, "MCP_READ_ONLY_MODE", False)
    monkeypatch.setattr(cfg, "MCP_ALLOWED_TOOLS", [])

    valid_args = {"to": ["a@example.test"], "subject": "S", "body": "B", "rationale": "R"}

    # 1. Server-returned structured pre-execution / domain errors keep status="error"
    for code in ("validation_error", "mcp_reference_clock_invalid", "mcp_idempotency_key_invalid", "approval_not_pending"):
        fake_client = NS(call_tool=lambda name, arguments, c=code: tool_error(c, "pre-effect failure"))
        backend = MCPToolBackend(fake_client, audit_logger=NS(record=lambda **e: None))
        with use_run_context(RunContext(owner_id="local")):
            out = backend.call_tool("send_email", valid_args)
        assert out["status"] == "error"
        assert out["error_code"] == code
        assert out["side_effect_state"] == "none"

    # 2. Pre-flight MCPReferenceClockError (before remote submission) stays status="error"
    for preflight_code in ("mcp_reference_clock_unsupported", "mcp_reference_clock_invalid"):
        fake_client = NS(call_tool=Mock(side_effect=MCPReferenceClockError(preflight_code)))
        backend = MCPToolBackend(fake_client, audit_logger=NS(record=lambda **e: None))
        with use_run_context(RunContext(owner_id="local")):
            out = backend.call_tool("send_email", valid_args)
        assert out["status"] == "error"
        assert out["error_code"] == preflight_code
        assert out["side_effect_state"] == "none"
        assert backend._approval_results == {}

    # 3. Unstructured remote MCP isError=True on approval tool still becomes unknown (mcp_write_error)
    crash_client = NS(call_tool=lambda name, arguments: NS(isError=True, content=[NS(text="unhandled remote crash")]))
    crash_backend = MCPToolBackend(crash_client, audit_logger=NS(record=lambda **e: None))
    with use_run_context(RunContext(owner_id="local")):
        out_crash = crash_backend.call_tool("send_email", valid_args)
    assert out_crash["status"] == "unknown"
    assert out_crash["error_code"] == "mcp_write_error"
    assert out_crash["side_effect_state"] == "unknown"


# ── Part 2A-2.5: SDK max_retries=0 + Cancel/Deadline/run=None Safe Backoff ──


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_create_completion_retries_transient_statuses_with_run_none_and_preserves_sdk_max_retries_zero(monkeypatch, status):
    monkeypatch.setattr(cfg, "LLM_MAX_RETRIES", 2, raising=False)
    monkeypatch.setattr(cfg, "LLM_RETRY_BASE_DELAY", 0.005, raising=False)
    monkeypatch.setattr(cfg, "LLM_RETRY_MAX_DELAY", 0.02, raising=False)

    # SDK factory contract remains strictly max_retries=0.
    model_clients.close_model_clients()
    factory = Mock(side_effect=lambda **kw: NS(close=lambda: None))
    monkeypatch.setattr(cfg, "DEEPSEEK_API_KEY", "k")
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://offline.invalid")
    model_clients.get_model_client(factory=factory)
    assert factory.call_args.kwargs["max_retries"] == 0
    model_clients.close_model_clients()

    ok_resp = NS(
        choices=[NS(finish_reason="stop", message=NS(content="recovered"))],
        usage=NS(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    fake = NS(
        chat=NS(
            completions=NS(
                create=Mock(side_effect=[_sdk_status_error(status), _sdk_status_error(status), ok_resp])
            )
        )
    )
    # Explicitly verify run=None (no active RunContext) does not crash on null run/cancel_event.
    assert current_run() is None
    resp = model_clients.create_completion(
        fake,
        stage="generate",
        model="offline-model",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=32,
    )
    assert resp is ok_resp
    assert fake.chat.completions.create.call_count == 3


def test_create_completion_retry_respects_cancel_event_deadline_and_single_budget_settlement(monkeypatch):
    monkeypatch.setattr(cfg, "LLM_MAX_RETRIES", 3, raising=False)
    monkeypatch.setattr(cfg, "LLM_RETRY_BASE_DELAY", 1.5, raising=False)
    monkeypatch.setattr(cfg, "LLM_RETRY_MAX_DELAY", 3.0, raising=False)

    # 1. Cancel event triggered during attempt 1 aborts immediately before attempt 2.
    cancel_ev = threading.Event()

    def fail_and_cancel(**kwargs):
        cancel_ev.set()
        raise _sdk_status_error(503)

    client_cancel = NS(chat=NS(completions=NS(create=Mock(side_effect=fail_and_cancel))))
    run_cancel = RunContext(cancel_event=cancel_ev)
    started = time.perf_counter()
    with use_run_context(run_cancel), pytest.raises(RunCancelled):
        model_clients.create_completion(
            client_cancel,
            stage="generate",
            model="offline-model",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=32,
        )
    assert time.perf_counter() - started < 0.8
    assert client_cancel.chat.completions.create.call_count == 1
    snap_cancel = model_clients.model_metrics_snapshot(run_cancel)
    assert snap_cancel["reserved_tokens"] == 0 and snap_cancel["calls"][0]["status"] == "error"

    # 2. Deadline shorter than backoff delay fails fast with RunDeadlineExceeded without attempt 2.
    client_deadline = NS(chat=NS(completions=NS(create=Mock(side_effect=_sdk_status_error(429)))))
    run_deadline = RunContext(deadline=time.monotonic() + 0.03)
    with use_run_context(run_deadline), pytest.raises(RunDeadlineExceeded):
        model_clients.create_completion(
            client_deadline,
            stage="generate",
            model="offline-model",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=32,
        )
    assert client_deadline.chat.completions.create.call_count == 1
    assert model_clients.model_metrics_snapshot(run_deadline)["reserved_tokens"] == 0

    # 3. RunContext with cancel_event=None settles budget once across transient retry -> success.
    monkeypatch.setattr(cfg, "LLM_RETRY_BASE_DELAY", 0.005, raising=False)
    ok_resp = NS(
        choices=[NS(finish_reason="stop", message=NS(content="ok"))],
        usage=NS(prompt_tokens=12, completion_tokens=4, total_tokens=16),
    )
    client_ok = NS(chat=NS(completions=NS(create=Mock(side_effect=[_sdk_status_error(502), ok_resp]))))
    run_ok = RunContext(cancel_event=None, model_token_limit=200)
    with use_run_context(run_ok):
        out = model_clients.create_completion(
            client_ok,
            stage="generate",
            model="offline-model",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=32,
        )
    assert out is ok_resp
    snap_ok = model_clients.model_metrics_snapshot(run_ok)
    assert snap_ok["call_count"] == 1
    assert snap_ok["actual_total_tokens"] == 16
    assert snap_ok["reserved_tokens"] == 0


# ── Part 2A-2.6: vLLM / Qwen3 Env Aliases, stage_max_tokens, <think> & Stream


def test_llm_generic_env_aliases_and_qwen3_vllm_thinking_controls(monkeypatch):
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.setenv("LLM_API_KEY", "vllm-local-key")
    monkeypatch.setenv("LLM_BASE_URL", "http://10.0.0.9:8000/v1")
    monkeypatch.setenv("LLM_MODEL", "Qwen/Qwen3-32B")
    monkeypatch.setenv("LLM_VLLM_DISABLE_THINKING", "true")
    monkeypatch.delenv("AGENT_PLANNER_MODEL", raising=False)
    loaded = runpy.run_path(cfg.__file__)
    assert loaded["DEEPSEEK_API_KEY"] == "vllm-local-key"
    assert loaded["DEEPSEEK_BASE_URL"] == "http://10.0.0.9:8000/v1"
    assert loaded["DEEPSEEK_MODEL"] == "Qwen/Qwen3-32B"
    assert loaded["AGENT_PLANNER_MODEL"] == "Qwen/Qwen3-32B"
    assert loaded["LLM_VLLM_DISABLE_THINKING"] is True

    # stage_max_tokens: Qwen3 gets thinking_tokens by default, compact_tokens when vLLM thinking disabled
    monkeypatch.setattr(cfg, "LLM_VLLM_DISABLE_THINKING", False, raising=False)
    assert model_clients.stage_max_tokens("filter", model="Qwen/Qwen3-32B") == 1500
    assert model_clients.stage_max_tokens("intent", model="qwen3-8b") == 1500
    assert model_clients.stage_max_tokens("intent", model="Qwen/Qwen2.5-7B-Instruct") == 256

    monkeypatch.setattr(cfg, "LLM_BASE_URL", "http://10.0.0.9:8000/v1", raising=False)
    monkeypatch.setattr(cfg, "LLM_VLLM_DISABLE_THINKING", True, raising=False)
    assert model_clients.stage_max_tokens("filter", model="Qwen/Qwen3-32B") == 256
    # Non-vLLM endpoints do not receive chat_template_kwargs, so stage_max_tokens must keep thinking_tokens.
    assert model_clients.stage_max_tokens("filter", model="Qwen/Qwen3-32B", base_url="https://api.openai.com/v1") == 1500
    assert model_clients.stage_max_tokens("filter", model="Qwen/Qwen3-32B", base_url="") == 1500
    # Dedicated -Thinking checkpoint stays on thinking_tokens even if disable flag is set.
    assert model_clients.stage_max_tokens("filter", model="Qwen/Qwen3-30B-A3B-Thinking-2507") == 1500

    # extra_body chat_template_kwargs injection on vLLM endpoint (without mutating caller dict or leaking to DeepSeek)
    vllm_client = NS(
        base_url="http://127.0.0.1:8000/v1",
        chat=NS(completions=NS(create=Mock(return_value=NS(choices=[])))),
    )
    caller_extra = {"top_k": 20}
    model_clients.create_completion(
        vllm_client,
        model="Qwen/Qwen3-32B",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=32,
        extra_body=caller_extra,
    )
    sent_extra = vllm_client.chat.completions.create.call_args.kwargs["extra_body"]
    assert sent_extra == {"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}
    assert caller_extra == {"top_k": 20}

    # Official DeepSeek endpoint must NOT receive vLLM chat_template_kwargs.
    ds_client = NS(
        base_url="https://api.deepseek.com/v1",
        chat=NS(completions=NS(create=Mock(return_value=NS(choices=[])))),
    )
    model_clients.create_completion(
        ds_client,
        model="deepseek-chat",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=32,
    )
    assert "extra_body" not in ds_client.chat.completions.create.call_args.kwargs


def test_strip_thinking_tags_and_all_six_message_content_sites(monkeypatch):
    assert strip_thinking_tags(None) == ""
    assert strip_thinking_tags("") == ""
    assert strip_thinking_tags("  \n<think>\nstep 1\n</think>\n\nFinal answer") == "Final answer"
    assert strip_thinking_tags("<THINK>a</THINK>\n<think>b</think>\nResult") == "Result"
    assert strip_thinking_tags("<think>unclosed truncated thought without end") == ""
    assert strip_thinking_tags("Answer quoting literal <think>keep</think> tag") == (
        "Answer quoting literal <think>keep</think> tag"
    )
    assert strip_thinking_tags("<thinking>xml node</thinking>") == "<thinking>xml node</thinking>"

    # 1. core/model_outcomes.py: text_from_choice
    choice = NS(
        finish_reason="stop",
        message=NS(content="<think>private chain of thought</think>\n\nClean answer"),
    )
    assert str(text_from_choice(choice)) == "Clean answer"
    unclosed_choice = NS(
        finish_reason="length",
        message=NS(content="<think>truncated before closing"),
    )
    assert outcome_metadata(text_from_choice(unclosed_choice))["status"] == "empty_model_response"

    # 2. agents/agent_loop.py: assistant message with tool_calls strips <think> from history
    recorded_requests: list[dict] = []
    replies = [
        NS(
            choices=[
                NS(
                    finish_reason="tool_calls",
                    message=NS(
                        content="<think>plan secret</think>",
                        tool_calls=[
                            NS(id="tc-1", type="function", function=NS(name="email_stats", arguments="{}"))
                        ],
                    ),
                )
            ]
        ),
        NS(
            choices=[
                NS(
                    finish_reason="stop",
                    message=NS(content="<think>final secret</think>\n\n共有 5 封邮件。", tool_calls=None),
                )
            ]
        ),
    ]

    def fake_create(**kwargs):
        recorded_requests.append(copy.deepcopy(kwargs))
        return replies.pop(0)

    monkeypatch.setattr(agent_loop, "_get_client", lambda: NS(chat=NS(completions=NS(create=fake_create))))
    monkeypatch.setattr(
        agent_loop,
        "_get_tool_backend",
        lambda: NS(
            tool_schemas=lambda: [
                {"type": "function", "function": {"name": "email_stats", "parameters": {"type": "object", "properties": {}}}}
            ],
            validate_reference_clock=lambda c: None,
            call_tool=lambda name, args: {"_tool_result": 1, "status": "success", "data": {"total": 5}, "error": None, "error_code": None, "side_effect_state": "none", "evidence_refs": []},
        ),
    )
    loop_resp = agent_loop.run_agent_loop(AgentRequest(query="统计邮件数量"))
    assert loop_resp.answer == "共有 5 封邮件。"
    assistant_history_msgs = [m for m in recorded_requests[1]["messages"] if m.get("role") == "assistant"]
    assert assistant_history_msgs[0]["content"] == ""
    assert "plan secret" not in str(recorded_requests[1]["messages"])

    # 3 & 4. core/pipeline.py: rewrite_query & extract_filters (with abandoned JSON inside <think>!)
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", True)
    rw_client = NS(
        chat=NS(
            completions=NS(
                create=Mock(
                    return_value=NS(
                        choices=[NS(finish_reason="stop", message=NS(content="<think>draft</think>\n项目A上线排期"))]
                    )
                )
            )
        )
    )
    monkeypatch.setattr(pipeline, "_get_client", lambda: rw_client)
    assert pipeline.rewrite_query("排期") == "项目A上线排期"

    flt_client = NS(
        chat=NS(
            completions=NS(
                create=Mock(
                    return_value=NS(
                        choices=[
                            NS(
                                finish_reason="stop",
                                message=NS(
                                    content=(
                                        '<think>Maybe {"sender": "wrong"}? No!</think>\n'
                                        '{"query": "预算审批", "sender": "", "date_hint": "", "labels": []}'
                                    )
                                ),
                            )
                        ]
                    )
                )
            )
        )
    )
    monkeypatch.setattr(pipeline, "_get_client", lambda: flt_client)
    extracted = pipeline.extract_filters("查一下预算审批")
    assert extracted["query"] == "预算审批" and extracted["sender"] == ""

    # 5. core/reranker.py: _rerank_with_llm (with abandoned scores JSON inside <think>!)
    rr_client = NS(
        chat=NS(
            completions=NS(
                create=Mock(
                    return_value=NS(
                        choices=[
                            NS(
                                finish_reason="stop",
                                message=NS(
                                    content='<think>Candidate {"scores": [1, 10]}</think>\n{"scores": [9, 2]}'
                                ),
                            )
                        ]
                    )
                )
            )
        )
    )
    monkeypatch.setattr(reranker, "_get_client", lambda: rr_client)
    candidates = [
        SearchResult(email_id="e1", chunk_id="c1", content="doc1", score=0.5, metadata={}),
        SearchResult(email_id="e2", chunk_id="c2", content="doc2", score=0.5, metadata={}),
    ]
    ranked = reranker._rerank_with_llm("budget", candidates, top_n=2)
    assert [r.email_id for r in ranked] == ["e1", "e2"]

    # 6. scripts/run_agent_eval.py: judge_success Judge (+ run_ragas_eval.score_response)
    import scripts.run_agent_eval as eval_mod
    import scripts.run_ragas_eval as ragas_mod

    judge_client = NS(
        chat=NS(
            completions=NS(
                create=Mock(
                    return_value=NS(
                        choices=[
                            NS(
                                finish_reason="stop",
                                message=NS(
                                    content='<think>Initial {"success": 0}</think>\n{"success": 1, "reason": "grounded"}'
                                ),
                            )
                        ]
                    )
                )
            )
        )
    )
    scored = eval_mod.judge_success(
        judge_client,
        "统计邮件",
        "共有 5 封邮件。",
        success_criteria="回答邮件数量",
        execution=[{"tool": "email_stats", "status": "success"}],
        sources=[{"total": 5}],
    )
    assert scored["scoring_status"] == "ok" and scored["success"] == 1

    ragas_client = NS(
        chat=NS(
            completions=NS(
                create=Mock(
                    return_value=NS(
                        choices=[
                            NS(
                                finish_reason="stop",
                                message=NS(
                                    content=(
                                        '<think>Draft {"faithfulness": 0.0}</think>\n'
                                        '{"faithfulness": 1.0, "answer_relevancy": 0.9, "context_precision": 1.0}'
                                    )
                                ),
                            )
                        ]
                    )
                )
            )
        )
    )
    ragas_scored = ragas_mod.score_response(ragas_client, "q", "a", ["ctx"])
    assert ragas_scored["scoring_status"] == "success" and ragas_scored["faithfulness"] == 1.0


def test_leading_think_filter_handles_split_tags_char_by_char_and_stream_truncation(monkeypatch):
    # 1. Split opening & closing tags + false close prefixes inside <think>
    chunks = [
        "  ",
        "<thi",
        "nk>",
        "secret 1 < 2 and </ and </thi_false and </",
        "</th",
        "ink>",
        "\n\n",
        "你好",
        "，世界！ <think>literal</think>",
    ]
    flt = _LeadingThinkFilter()
    emitted = [flt.feed(c) for c in chunks]
    emitted.append(flt.flush())
    assert "".join(emitted) == "你好，世界！ <think>literal</think>"
    assert "secret" not in "".join(emitted)

    # 2. Single-character streaming over multiple consecutive leading <think> blocks
    full = " \n<think>first</think>\n<THINK >second</THINK >\nFinal output"
    flt_char = _LeadingThinkFilter()
    out_chars = [flt_char.feed(ch) for ch in full] + [flt_char.flush()]
    assert "".join(out_chars) == "Final output"

    # 3. Non-think leading "<" tags pass through intact
    for non_think in ("<div>hello</div>", "<thinking>keep</thinking>", "  plain text"):
        f = _LeadingThinkFilter()
        assert "".join([f.feed(ch) for ch in non_think] + [f.flush()]) == non_think

    # 4. End-to-end iter_stream_completion with split <think> chunks vs unclosed <think>
    class _RawStream:
        def __init__(self, deltas, finish="stop"):
            self._items = [NS(choices=[NS(delta=NS(content=d), finish_reason=None)]) for d in deltas]
            self._items.append(NS(choices=[NS(delta=NS(content=None), finish_reason=finish)]))
            self.closed = False

        def __iter__(self):
            return iter(self._items)

        def close(self):
            self.closed = True

    src = [SearchResult(email_id="e1", chunk_id="c1", content="evidence", score=1.0, metadata={})]
    split_stream = _RawStream(["<th", "ink>", "hidden reasoning", "</thi", "nk>\n", "Visible ", "answer"])
    monkeypatch.setattr(generator, "_get_client", lambda: NS(chat=NS(completions=NS(create=Mock(return_value=split_stream)))))
    tokens = list(generator.stream_generate("q", src))
    assert "".join(tokens) == "Visible answer"
    assert all("hidden" not in t for t in tokens)
    assert split_stream.closed is True

    unclosed_stream = _RawStream(["<thi", "nk>", "leaked thought cut off by max_tokens"], finish="length")
    monkeypatch.setattr(generator, "_get_client", lambda: NS(chat=NS(completions=NS(create=Mock(return_value=unclosed_stream)))))
    leaked: list[str] = []
    with pytest.raises(ModelOutputError) as caught:
        for tok in generator.stream_generate("q", src):
            leaked.append(tok)
    assert leaked == []
    assert caught.value.partial_text == ""
    assert caught.value.error_code == "empty_model_response"
    assert unclosed_stream.closed is True


def test_streamable_http_asgi_end_to_end_mixed_case_public_url_and_unspecified_ipv6(monkeypatch):
    monkeypatch.setattr(cfg, "MCP_HOST", "0.0.0.0")
    monkeypatch.setattr(cfg, "MCP_PORT", 8001)
    monkeypatch.setattr(cfg, "MCP_AUTH_TOKEN", "asgi-secret")
    monkeypatch.setattr(cfg, "MCP_PUBLIC_URL", "https://MCP.Internal.Example/mcp")

    for bad_ipv6_or_port in ("http://[::0]:8001", "http://[0:0:0:0:0:0:0:0]:8001", "http://mcp.local:99999"):
        monkeypatch.setattr(cfg, "MCP_PUBLIC_URL", bad_ipv6_or_port)
        with pytest.raises(ValueError, match="MCP_PUBLIC_URL"):
            mcp_server.build_server()

    monkeypatch.setattr(cfg, "MCP_PUBLIC_URL", "https://MCP.Internal.Example/mcp")
    monkeypatch.setattr(
        tools,
        "call_tool",
        lambda name, args: {
            "_tool_result": 1,
            "status": "success",
            "data": {"total": 7},
            "error": None,
            "error_code": None,
            "side_effect_state": "none",
            "evidence_refs": [],
        },
    )
    server = mcp_server.build_server()
    app = server.streamable_http_app()

    async def exercise_asgi():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="https://mcp.internal.example") as client:
                meta_resp = await client.get("/.well-known/oauth-protected-resource/mcp")
                assert meta_resp.status_code == 200
                meta_json = meta_resp.json()
                assert meta_json["resource"] == "https://mcp.internal.example/mcp"
                assert "0.0.0.0" not in meta_resp.text

                unauth_resp = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                assert unauth_resp.status_code == 401
                assert "https://mcp.internal.example/.well-known/oauth-protected-resource/mcp" in (
                    unauth_resp.headers.get("www-authenticate", "")
                )

                rebind_resp = await client.post(
                    "/mcp",
                    headers={
                        "Authorization": "Bearer asgi-secret",
                        "Host": "evil.rebind.invalid:8001",
                        "Accept": "application/json, text/event-stream",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "t", "version": "1"},
                        },
                    },
                )
                assert rebind_resp.status_code == 421

                # Default-port lowercase Origin header against mixed-case MCP_PUBLIC_URL must pass (not 403).
                init_resp = await client.post(
                    "/mcp",
                    headers={
                        "Authorization": "Bearer asgi-secret",
                        "Origin": "https://mcp.internal.example",
                        "Accept": "application/json, text/event-stream",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "t", "version": "1"},
                        },
                    },
                )
                assert init_resp.status_code == 200
                sid = init_resp.headers.get("mcp-session-id")
                call_headers = {
                    "Authorization": "Bearer asgi-secret",
                    "Origin": "https://mcp.internal.example",
                    "Accept": "application/json, text/event-stream",
                }
                if sid:
                    call_headers["mcp-session-id"] = sid
                await client.post(
                    "/mcp",
                    headers=call_headers,
                    json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                )
                tool_resp = await client.post(
                    "/mcp",
                    headers=call_headers,
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "email_stats", "arguments": {}}},
                )
                assert tool_resp.status_code == 200
                assert tool_resp.json()["result"]["structuredContent"]["data"] == {"total": 7}

    asyncio.run(exercise_asgi())


def test_mcp_pre_submit_and_clock_active_pre_exec_errors_stay_error(monkeypatch):
    import mcp
    import mcp.client.streamable_http as http

    monkeypatch.setattr(cfg, "MCP_OWNER_ID", "local")
    monkeypatch.setattr(cfg, "MCP_READ_ONLY_MODE", False)
    monkeypatch.setattr(cfg, "MCP_ALLOWED_TOOLS", [])

    t0 = datetime(2026, 5, 3, 9, 0, tzinfo=timezone.utc)
    with pipeline._fixed_reference_time(t0):
        clock = prepare_reference()[1]

    valid_args = {"to": ["a@example.test"], "subject": "S", "body": "B", "rationale": "R"}

    # 1. Pre-RPC connection failure inside StreamableHttpMCPClient._ensure_session_async
    # (before session.call_tool is ever sent) MUST remain status="error", not "unknown".
    @asynccontextmanager
    async def refused_transport(*args, **kwargs):
        raise ConnectionRefusedError("mcp server unreachable before call_tool")
        yield  # pragma: no cover

    monkeypatch.setattr(http, "streamablehttp_client", refused_transport)
    client_refused = StreamableHttpMCPClient("http://offline.invalid/mcp")
    backend_refused = MCPToolBackend(client_refused, audit_logger=NS(record=lambda **e: None))
    try:
        with use_run_context(RunContext(owner_id="local")):
            out_refused = backend_refused.call_tool("send_email", valid_args)
        assert out_refused["status"] == "error"
        assert out_refused["error_code"] == "mcp_transport_error"
        assert out_refused["side_effect_state"] == "none"
        assert backend_refused._approval_results == {}
    finally:
        backend_refused.close()

    # 2. Under active run_reference (as in run_agent_loop), server pre-execution errors
    # (mcp_idempotency_key_invalid / mcp_reference_clock_invalid) MUST NOT mis-escalate to unknown!
    mode = {"idem_override": "bad\nidem", "corrupt_clock": False, "midflight_crash": False}

    class PreExecSession:
        def __init__(self, *args):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def initialize(self):
            pass

        async def list_tools(self):
            return NS(
                tools=[
                    NS(
                        name="send_email",
                        description="send",
                        inputSchema=tools.TOOL_REGISTRY["send_email"].parameters,
                        meta={REFERENCE_CLOCK_META: 1, IDEMPOTENCY_KEY_META: 1},
                    )
                ]
            )

        async def call_tool(self, name, arguments=None, **kwargs):
            if mode["midflight_crash"]:
                raise ConnectionResetError("connection dropped mid-RPC after submission")
            wire_meta = copy.deepcopy(kwargs.get("meta") or {})
            if mode["idem_override"] is not None:
                wire_meta[IDEMPOTENCY_KEY_META] = mode["idem_override"]
            if mode["corrupt_clock"]:
                wire_meta[REFERENCE_CLOCK_META] = {"version": 1, "instant_utc": "invalid", "timezone": {}}
            wrapped = mcp_server._trusted_tool(
                "send_email",
                tools.send_email,
                context_provider=lambda: NS(request_context=NS(meta=wire_meta)),
            )
            res = contextvars.Context().run(lambda: wrapped(**(arguments or {})))
            return NS(isError=False, structuredContent=res)

    @asynccontextmanager
    async def ok_transport(*args, **kwargs):
        yield None, None, None

    monkeypatch.setattr(mcp, "ClientSession", PreExecSession)
    monkeypatch.setattr(http, "streamablehttp_client", ok_transport)

    backend_live = MCPToolBackend(
        StreamableHttpMCPClient("http://offline.invalid/mcp"),
        audit_logger=NS(record=lambda **e: None),
    )
    try:
        with use_run_context(RunContext(owner_id="local", run_id="r-pre-1")), run_reference({"reference_clock": clock}):
            out_bad_idem = backend_live.call_tool("send_email", valid_args)
            assert out_bad_idem["status"] == "error"
            assert out_bad_idem["error_code"] == "mcp_idempotency_key_invalid"
            assert out_bad_idem["side_effect_state"] == "none"
            assert backend_live._approval_results == {}

            mode["idem_override"] = None
            mode["corrupt_clock"] = True
            out_bad_clock = backend_live.call_tool("send_email", valid_args)
            assert out_bad_clock["status"] == "error"
            assert out_bad_clock["error_code"] == "mcp_reference_clock_invalid"
            assert out_bad_clock["side_effect_state"] == "none"
            assert backend_live._approval_results == {}

            # By contrast, an actual mid-RPC disconnect during session.call_tool MUST become unknown & cached.
            mode["corrupt_clock"] = False
            mode["midflight_crash"] = True
            out_inflight = backend_live.call_tool("send_email", valid_args)
            assert out_inflight["status"] == "unknown"
            assert out_inflight["error_code"] == "mcp_transport_error"
            assert out_inflight["side_effect_state"] == "unknown"
            assert len(backend_live._approval_results) == 1
    finally:
        backend_live.close()


def test_llm_boot_aliases_honor_runtime_deepseek_and_llm_overrides_and_endpoint_scoping(monkeypatch):
    from agents.eval_contract import effective_config

    # Simulate an environment that booted with LLM_* aliases configured in .env:
    monkeypatch.setattr(cfg, "_BOOT_LLM_API_KEY", "boot-vllm-key", raising=False)
    monkeypatch.setattr(cfg, "_BOOT_DEEPSEEK_API_KEY", "boot-vllm-key", raising=False)
    monkeypatch.setattr(cfg, "LLM_API_KEY", "boot-vllm-key", raising=False)
    monkeypatch.setattr(cfg, "DEEPSEEK_API_KEY", "boot-vllm-key", raising=False)

    monkeypatch.setattr(cfg, "_BOOT_LLM_BASE_URL", "http://10.0.0.9:8000/v1", raising=False)
    monkeypatch.setattr(cfg, "_BOOT_DEEPSEEK_BASE_URL", "http://10.0.0.9:8000/v1", raising=False)
    monkeypatch.setattr(cfg, "LLM_BASE_URL", "http://10.0.0.9:8000/v1", raising=False)
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "http://10.0.0.9:8000/v1", raising=False)

    monkeypatch.setattr(cfg, "_BOOT_LLM_MODEL", "Qwen/Qwen3-32B", raising=False)
    monkeypatch.setattr(cfg, "_BOOT_DEEPSEEK_MODEL", "Qwen/Qwen3-32B", raising=False)
    monkeypatch.setattr(cfg, "LLM_MODEL", "Qwen/Qwen3-32B", raising=False)
    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "Qwen/Qwen3-32B", raising=False)

    assert model_clients.router_model() == "Qwen/Qwen3-32B"

    # Runtime override of DEEPSEEK_* (used by 58 existing test sites) wins cleanly!
    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    assert model_clients.router_model() == "deepseek-v4-flash"
    assert effective_config(cfg)["DEEPSEEK_MODEL"] == "deepseek-v4-flash"

    # Runtime override of LLM_* also wins cleanly across router, generator, and eval_contract!
    monkeypatch.setattr(cfg, "LLM_MODEL", "Qwen/Qwen3-14B")
    assert model_clients.router_model() == "Qwen/Qwen3-14B"
    assert effective_config(cfg)["DEEPSEEK_MODEL"] == "Qwen/Qwen3-14B"

    # LLM_VLLM_DISABLE_THINKING never leaks chat_template_kwargs to api.openai.com, Azure, or blank base_url.
    monkeypatch.setattr(cfg, "LLM_VLLM_DISABLE_THINKING", True, raising=False)
    for non_vllm_url, mdl in (
        (None, "Qwen/Qwen3-32B"),
        ("", "Qwen/Qwen3-32B"),
        ("https://api.openai.com/v1", "gpt-4o-mini"),
        ("https://corp.openai.azure.com/openai/deployments/x", "gpt-4o"),
        ("http://127.0.0.1:8000/v1", "deepseek-v4-flash"),
    ):
        cli = NS(chat=NS(completions=NS(create=Mock(return_value=NS(choices=[])))))
        if non_vllm_url is not None:
            cli.base_url = non_vllm_url
        model_clients.create_completion(
            cli,
            model=mdl,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
        )
        assert "extra_body" not in cli.chat.completions.create.call_args.kwargs


def test_retry_deadline_fails_fast_without_sleeping_and_stream_handshake_vs_midstream(monkeypatch):
    monkeypatch.setattr(cfg, "LLM_MAX_RETRIES", 2, raising=False)
    monkeypatch.setattr(cfg, "LLM_RETRY_BASE_DELAY", 2.0, raising=False)
    monkeypatch.setattr(cfg, "LLM_RETRY_MAX_DELAY", 4.0, raising=False)

    # 1. Backoff delay (2.0s) >= remaining deadline (1.4s) MUST fail fast (<0.8s), not sleep 1.4s!
    cli_fast = NS(chat=NS(completions=NS(create=Mock(side_effect=_sdk_status_error(503)))))
    run_fast = RunContext(deadline=time.monotonic() + 1.4)
    t_start = time.perf_counter()
    with use_run_context(run_fast), pytest.raises(RunDeadlineExceeded):
        model_clients.create_completion(
            cli_fast,
            stage="generate",
            model="offline-model",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=32,
        )
    assert time.perf_counter() - t_start < 0.8
    assert cli_fast.chat.completions.create.call_count == 1

    # 2. stream=True: 503 on initial connection handshake retries and succeeds cleanly.
    monkeypatch.setattr(cfg, "LLM_RETRY_BASE_DELAY", 0.005, raising=False)

    class _GoodStream:
        def __iter__(self):
            yield NS(
                choices=[NS(delta=NS(content="<think>h</think>Streamed OK"), finish_reason=None)],
                usage=None,
            )
            yield NS(
                choices=[NS(delta=NS(content=None), finish_reason="stop")],
                usage=NS(prompt_tokens=8, completion_tokens=4, total_tokens=12),
            )

        def close(self):
            pass

    src = [SearchResult(email_id="e1", chunk_id="c1", content="evidence", score=1.0, metadata={})]
    cli_stream_ok = NS(
        chat=NS(completions=NS(create=Mock(side_effect=[_sdk_status_error(503), _GoodStream()])))
    )
    monkeypatch.setattr(generator, "_get_client", lambda: cli_stream_ok)
    run_stream = RunContext()
    with use_run_context(run_stream):
        emitted = list(generator.stream_generate("q", src))
    assert "".join(emitted) == "Streamed OK"
    assert cli_stream_ok.chat.completions.create.call_count == 2
    snap_stream = model_clients.model_metrics_snapshot(run_stream)
    assert snap_stream["call_count"] == 1 and snap_stream["actual_total_tokens"] == 12

    # 3. stream=True: mid-stream 503 after yielding partial tokens MUST NOT replay/duplicate tokens.
    class _MidStream503:
        def __init__(self):
            self.step = 0
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            self.step += 1
            if self.step == 1:
                return NS(choices=[NS(delta=NS(content="FirstPart"), finish_reason=None)], usage=None)
            raise _sdk_status_error(503)

        def close(self):
            self.closed = True

    mid_raw = _MidStream503()
    cli_mid = NS(chat=NS(completions=NS(create=Mock(return_value=mid_raw))))
    monkeypatch.setattr(generator, "_get_client", lambda: cli_mid)
    seen_parts: list[str] = []
    with pytest.raises(ModelOutputError) as exc_info:
        for part in generator.stream_generate("q", src):
            seen_parts.append(part)
    assert seen_parts == ["FirstPart"]
    assert cli_mid.chat.completions.create.call_count == 1
    assert exc_info.value.partial_text == "FirstPart"
    assert exc_info.value.error_code == "model_stream_failed"
    assert mid_raw.closed is True


def test_qwen3_think_with_tool_calls_stripped_across_checkpoint_save_and_resume(monkeypatch):
    snapshots: list[dict] = []
    recorded_calls: list[dict] = []

    first_round_replies = [
        NS(
            choices=[
                NS(
                    finish_reason="tool_calls",
                    message=NS(
                        content="<think>checkpoint secret reasoning</think>\n",
                        tool_calls=[
                            NS(id="tc-ckpt-1", type="function", function=NS(name="email_stats", arguments="{}"))
                        ],
                    ),
                )
            ]
        ),
        TimeoutError("interrupted before round 2"),
    ]

    def create_phase1(**kwargs):
        recorded_calls.append(copy.deepcopy(kwargs))
        nxt = first_round_replies.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    fake_backend = NS(
        tool_schemas=lambda: [
            {"type": "function", "function": {"name": "email_stats", "parameters": {"type": "object", "properties": {}}}}
        ],
        validate_reference_clock=lambda c: None,
        call_tool=Mock(
            return_value={
                "_tool_result": 1,
                "status": "success",
                "data": {"total": 9},
                "error": None,
                "error_code": None,
                "side_effect_state": "none",
                "evidence_refs": [],
            }
        ),
    )

    monkeypatch.setattr(agent_loop, "_get_tool_backend", lambda: fake_backend)
    monkeypatch.setattr(agent_loop, "_get_client", lambda: NS(chat=NS(completions=NS(create=create_phase1))))

    req = AgentRequest(query="统计邮箱数量", session_id="ckpt-sess", operation_key="ckpt-op")
    ctx1 = RunContext(session_id="ckpt-sess", checkpoint_callback=lambda val: snapshots.append(copy.deepcopy(val)))
    with use_run_context(ctx1), use_execution_scope(ExecutionScope("local", operation_key="ckpt-op")):
        first_out = agent_loop.run_agent_loop(req, session_id="ckpt-sess")
    assert first_out.metadata["status"] == "timeout"
    saved_ckpt = snapshots[-1]
    assert saved_ckpt["safe"] is True
    assert "checkpoint secret reasoning" not in str(saved_ckpt["messages"])

    def create_phase2(**kwargs):
        recorded_calls.append(copy.deepcopy(kwargs))
        return NS(
            choices=[
                NS(
                    finish_reason="stop",
                    message=NS(content="<think>resume secret</think>\n共 9 封邮件。", tool_calls=None),
                )
            ]
        )

    monkeypatch.setattr(agent_loop, "_get_client", lambda: NS(chat=NS(completions=NS(create=create_phase2))))
    ctx2 = RunContext(session_id="ckpt-sess")
    with use_run_context(ctx2), use_execution_scope(ExecutionScope("local", operation_key="ckpt-op")):
        resumed_out = agent_loop.run_agent_loop(req, session_id="ckpt-sess", checkpoint=saved_ckpt)
    assert resumed_out.metadata["status"] == "success"
    assert resumed_out.answer == "共 9 封邮件。"
    assert fake_backend.call_tool.call_count == 1
    assert "checkpoint secret reasoning" not in str(recorded_calls[-1]["messages"])


def test_phase2a_modified_files_parse_under_python_310_ast():
    targets = (
        "config/settings.py",
        "mcp_server.py",
        "agents/mcp_adapter.py",
        "agents/agent_loop.py",
        "agents/analyzer_agent.py",
        "agents/summarizer_agent.py",
        "agents/writer_agent.py",
        "agents/eval_contract.py",
        "api/main.py",
        "core/context_budget.py",
        "core/model_outcomes.py",
        "core/model_clients.py",
        "core/generator.py",
        "core/pipeline.py",
        "core/reranker.py",
        "scripts/probe_function_calling.py",
        "scripts/run_agent_eval.py",
        "scripts/run_ragas_eval.py",
        "scripts/generate_emails.py",
        "scripts/generate_ragas_data.py",
        "scripts/offline_tests.py",
        "tests/test_phase2a_mcp_and_vllm.py",
    )
    for rel in targets:
        source = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel, feature_version=(3, 10))
        assert isinstance(tree, ast.Module)


def test_runtime_llm_model_and_model_revision_coherence_across_budget_agents_and_api(monkeypatch, capsys):
    import agents.analyzer_agent as analyzer_mod
    import agents.summarizer_agent as summarizer_mod
    import agents.writer_agent as writer_mod
    import api.main as api_mod
    import scripts.probe_function_calling as probe_mod
    from core.context_budget import model_profile, register_token_counter, unregister_token_counter

    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(cfg, "LLM_MODEL", "Qwen/Qwen3-32B")
    monkeypatch.setattr(cfg, "MODEL_REVISION", "rev-qwen3-202612")

    assert model_profile("Qwen/Qwen3-32B", "generate")["revision"] == "rev-qwen3-202612"
    assert model_profile("deepseek-v4-flash", "generate")["revision"] is None

    # Fallback when resolve_llm_setting is absent on a synthetic settings namespace
    saved_resolver = cfg.resolve_llm_setting
    monkeypatch.delattr(cfg, "resolve_llm_setting")
    assert model_profile("deepseek-v4-flash", "generate")["revision"] == "rev-qwen3-202612"
    monkeypatch.setattr(cfg, "resolve_llm_setting", saved_resolver, raising=False)

    stages = ("generate", "analyze", "summarize", "write_reply", "session_summary", "context_candidates")
    adapter_hits: list[str] = []

    def make_counter(stage_name: str):
        def _count(raw: str) -> int:
            adapter_hits.append(stage_name)
            return max(1, len(raw) // 4)

        return _count

    for stg in stages:
        register_token_counter(
            "Qwen/Qwen3-32B",
            "rev-qwen3-202612",
            stg,
            make_counter(stg),
            validation_samples=[("abcd", 1), ("abcdefgh", 2)],
        )
    adapter_hits.clear()

    try:
        seen_models: list[tuple[str, str]] = []

        def fake_sync_create(**kwargs):
            seen_models.append(("sync", kwargs["model"]))
            if kwargs.get("stream"):
                return iter(
                    [
                        NS(choices=[NS(delta=NS(content="<think>qwen3 stream</think>流式回复"), finish_reason=None)]),
                        NS(choices=[NS(delta=NS(content=None), finish_reason="stop")]),
                    ]
                )
            return NS(
                choices=[NS(finish_reason="stop", message=NS(content="<think>qwen3 sync</think>同步回复"))],
                usage=NS(prompt_tokens=12, completion_tokens=6, total_tokens=18),
            )

        fake_client = NS(base_url="http://127.0.0.1:8000/v1", chat=NS(completions=NS(create=fake_sync_create)))
        row = SearchResult(
            email_id="e-coh-1",
            chunk_id="e-coh-1_0",
            content="Q3 预算审批通过",
            score=0.95,
            metadata={"sender": "alice@example.com", "date": "2026-05-01", "subject": "Q3"},
        )

        # 1. generator.generate_answer
        monkeypatch.setattr(generator, "_get_client", lambda: fake_client)
        ctx_gen = RunContext(session_id="coh-gen")
        with use_run_context(ctx_gen):
            ans_gen = generator.generate_answer("预算结果？", [row])
        assert str(ans_gen) == "同步回复"
        assert model_clients.model_metrics_snapshot(ctx_gen)["calls"][-1]["token_estimation_method"] == (
            "validated_model_adapter"
        )

        # 2. AnalyzerAgent (run & stream_run)
        monkeypatch.setattr(analyzer_mod, "compute_email_stats", lambda: {"total_emails": 3})
        analyzer = analyzer_mod.AnalyzerAgent()
        analyzer._client = fake_client
        ctx_an = RunContext(session_id="coh-an")
        with use_run_context(ctx_an):
            res_an = analyzer.run(AgentRequest(query="统计"))
            h_an = analyzer.stream_run(AgentRequest(query="统计流"))
            streamed_an = "".join(h_an.tokens)
        assert res_an.answer == "同步回复" and streamed_an == "流式回复"
        assert all(
            c["token_estimation_method"] == "validated_model_adapter"
            for c in model_clients.model_metrics_snapshot(ctx_an)["calls"]
        )

        # 3. SummarizerAgent (run & stream_run)
        monkeypatch.setattr(summarizer_mod, "retrieve", lambda *a, **kw: [row])
        summarizer = summarizer_mod.SummarizerAgent()
        summarizer._client = fake_client
        ctx_sum = RunContext(session_id="coh-sum")
        with use_run_context(ctx_sum):
            res_sum = summarizer.run(AgentRequest(query="摘要"))
            h_sum = summarizer.stream_run(AgentRequest(query="摘要流"))
            streamed_sum = "".join(h_sum.tokens)
        assert res_sum.answer == "同步回复" and streamed_sum == "流式回复"
        assert all(
            c["token_estimation_method"] == "validated_model_adapter"
            for c in model_clients.model_metrics_snapshot(ctx_sum)["calls"]
        )

        # 4. WriterAgent (draft_reply_for_email, run, & stream_run) — sentinels untouched
        assert writer_mod._REAL_DRAFT_REPLY is writer_mod.draft_reply_for_email
        assert writer_mod.WriterAgent._REAL_DRAFT_REPLY is writer_mod.draft_reply_for_email
        email_doc = {"email_id": "e-coh-1", "sender": "alice@example.com", "subject": "Q3", "body": row.content, "chunks": [row.model_dump()]}
        monkeypatch.setattr(writer_mod, "_get_client", lambda: fake_client)
        monkeypatch.setattr(writer_mod, "retrieve", lambda *a, **kw: [row])
        monkeypatch.setattr(writer_mod, "get_indexed_email", lambda eid: email_doc)
        writer = writer_mod.WriterAgent()
        ctx_wr = RunContext(session_id="coh-wr")
        with use_run_context(ctx_wr):
            res_wr = writer.run(AgentRequest(query="起草回复"))
            h_wr = writer.stream_run(AgentRequest(query="起草流"))
            streamed_wr = "".join(h_wr.tokens)
        assert res_wr.answer == "同步回复" and streamed_wr == "流式回复"
        assert all(
            c["token_estimation_method"] == "validated_model_adapter"
            for c in model_clients.model_metrics_snapshot(ctx_wr)["calls"]
        )

        # 5. api.main (_summary_generate, _candidate_generate, _prepare_session_context, _rebuild_summary)
        monkeypatch.setattr(model_clients, "get_model_client", lambda *a, **kw: fake_client)
        ctx_api = RunContext(owner_id="local", session_id="coh-api")
        with use_run_context(ctx_api):
            assert api_mod._summary_generate(payload={"turns": []}) == "同步回复"
            assert api_mod._candidate_generate(payload={"turns": []}) == "同步回复"
        assert all(
            c["token_estimation_method"] == "validated_model_adapter"
            for c in model_clients.model_metrics_snapshot(ctx_api)["calls"]
        )

        recorded_model_ids: list[tuple[str, str, str]] = []
        fake_sessions = NS(
            repository=object(),
            context_epoch=lambda owner, sid: 1,
            context_state=lambda owner, sid: {"deletion_epoch": 1, "facts": [], "user_events": []},
            record_current_request=lambda owner, sid, text, request_id: None,
            search_history=lambda *a, **kw: [],
            generate_summary=lambda owner, sid, **kw: (
                recorded_model_ids.append(("summary", kw["model_id"], kw["model_revision"])) or {"status": "ok"}
            ),
            extract_candidates=lambda owner, sid, **kw: (
                recorded_model_ids.append(("candidates", kw["model_id"], kw["model_revision"])) or {"status": "ok"}
            ),
        )
        monkeypatch.setattr(api_mod, "sessions", fake_sessions)
        monkeypatch.setattr(cfg, "ENABLE_CONTEXT_OPTIMIZATION", True)
        monkeypatch.setattr(cfg, "ENABLE_CONTEXT_SUMMARY", True)
        monkeypatch.setattr(cfg, "ENABLE_CONTEXT_CANDIDATES", True)
        monkeypatch.setattr(cfg, "CONTEXT_TOOL_RESULTS_ENABLED", False)
        prep_ctx = RunContext(owner_id="local", session_id="coh-api")
        prep_scope = ExecutionScope(owner_id="local", session_id="coh-api")
        api_mod._prepare_session_context("local", "coh-api", "测试查询", None, prep_ctx, prep_scope)
        rebuilt = api_mod._rebuild_summary("local", "coh-api")
        assert rebuilt["status"] == "ok"
        assert recorded_model_ids == [
            ("summary", "Qwen/Qwen3-32B", "rev-qwen3-202612"),
            ("candidates", "Qwen/Qwen3-32B", "rev-qwen3-202612"),
            ("summary", "Qwen/Qwen3-32B", "rev-qwen3-202612"),
        ]
        assert all(model_name == "Qwen/Qwen3-32B" for _, model_name in seen_models)
        assert set(stages).issubset(set(adapter_hits))
    finally:
        for stg in stages:
            unregister_token_counter("Qwen/Qwen3-32B", "rev-qwen3-202612", stg)

    # 6. scripts/probe_function_calling.py: strips leading <think> before measuring content_len
    probe_body = "这封邮件的核心议题是 Q3 预算评审。"
    probe_client = NS(
        chat=NS(
            completions=NS(
                create=Mock(
                    return_value=NS(
                        choices=[
                            NS(
                                finish_reason="stop",
                                message=NS(
                                    content=f"<think>{'x' * 200}</think>{probe_body}",
                                    reasoning_content="",
                                ),
                            )
                        ]
                    )
                )
            )
        )
    )
    monkeypatch.setattr(probe_mod, "_client", lambda: probe_client)
    capsys.readouterr()
    elapsed = probe_mod.probe_latency("Qwen/Qwen3-32B")
    out = capsys.readouterr().out
    assert elapsed is not None
    assert f"content_len={len(probe_body)}" in out


def test_mcp_pre_submit_connect_timeout_stays_error_vs_inflight_timeout_unknown_and_cancel_propagates(monkeypatch):
    import mcp
    import mcp.client.streamable_http as http

    monkeypatch.setattr(cfg, "MCP_OWNER_ID", "local")
    monkeypatch.setattr(cfg, "MCP_READ_ONLY_MODE", False)
    monkeypatch.setattr(cfg, "MCP_ALLOWED_TOOLS", [])

    valid_args = {"to": ["a@example.test"], "subject": "S", "body": "B", "rationale": "R"}

    # 1. Pre-submit connection handshake timeout (before session.call_tool is ever reached)
    # MUST return status="error" without caching, never escalating to unknown.
    @asynccontextmanager
    async def hanging_connect(*args, **kwargs):
        await asyncio.sleep(5.0)
        yield None, None, None  # pragma: no cover

    monkeypatch.setattr(http, "streamablehttp_client", hanging_connect)
    backend_hang = MCPToolBackend(
        StreamableHttpMCPClient("http://offline.invalid/mcp", timeout=0.12),
        audit_logger=NS(record=lambda **e: None),
    )
    try:
        with use_run_context(RunContext(owner_id="local", run_id="r-hang-pre")):
            out_hang = backend_hang.call_tool("send_email", valid_args)
        assert out_hang["status"] == "error"
        assert out_hang["error_code"] == "mcp_transport_error"
        assert out_hang["side_effect_state"] == "none"
        assert backend_hang._approval_results == {}
    finally:
        backend_hang.close()

    # 2. Cooperative RunCancelled MUST propagate out of MCPToolBackend.call_tool (matching LocalToolBackend),
    # never getting swallowed into a fake mcp_transport_error dict.
    cancel_ev = threading.Event()
    cancel_ev.set()
    backend_cancel = MCPToolBackend(
        StreamableHttpMCPClient("http://offline.invalid/mcp", timeout=1.0),
        audit_logger=NS(record=lambda **e: None),
    )
    try:
        with use_run_context(RunContext(owner_id="local", cancel_event=cancel_ev)), pytest.raises(RunCancelled):
            backend_cancel.call_tool("send_email", valid_args)
        assert backend_cancel._approval_results == {}
    finally:
        backend_cancel.close()

    # 3. In-flight session.call_tool timeout (after rpc_sent=True) MUST escalate to unknown & cache.
    class HangingCallSession:
        def __init__(self, *args):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def initialize(self):
            pass

        async def call_tool(self, name, arguments=None, **kwargs):
            await asyncio.sleep(5.0)

    @asynccontextmanager
    async def fast_transport(*args, **kwargs):
        yield None, None, None

    monkeypatch.setattr(mcp, "ClientSession", HangingCallSession)
    monkeypatch.setattr(http, "streamablehttp_client", fast_transport)
    backend_inflight = MCPToolBackend(
        StreamableHttpMCPClient("http://offline.invalid/mcp", timeout=0.12),
        audit_logger=NS(record=lambda **e: None),
    )
    try:
        with use_run_context(RunContext(owner_id="local", run_id="r-hang-post")):
            out_post = backend_inflight.call_tool("send_email", valid_args)
        assert out_post["status"] == "unknown"
        assert out_post["error_code"] == "mcp_transport_error"
        assert out_post["side_effect_state"] == "unknown"
        assert len(backend_inflight._approval_results) == 1
    finally:
        backend_inflight.close()


def test_mid_backoff_threaded_cancel_releases_budget_and_httpx_timeout_with_run_none(monkeypatch):
    monkeypatch.setattr(cfg, "LLM_MAX_RETRIES", 2, raising=False)
    monkeypatch.setattr(cfg, "LLM_RETRY_BASE_DELAY", 2.0, raising=False)
    monkeypatch.setattr(cfg, "LLM_RETRY_MAX_DELAY", 4.0, raising=False)

    # 1. Background thread sets cancel_event 40ms into a 2.0s retry sleep -> wakes immediately & releases budget.
    cancel_ev = threading.Event()

    def trigger_delayed_cancel(**kwargs):
        t = threading.Timer(0.04, cancel_ev.set)
        t.daemon = True
        t.start()
        raise _sdk_status_error(503)

    cli = NS(chat=NS(completions=NS(create=Mock(side_effect=trigger_delayed_cancel))))
    run = RunContext(cancel_event=cancel_ev, model_token_limit=500)
    t0 = time.perf_counter()
    with use_run_context(run), pytest.raises(RunCancelled):
        model_clients.create_completion(
            cli,
            stage="generate",
            model="offline-model",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=32,
        )
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert cli.chat.completions.create.call_count == 1
    snap = model_clients.model_metrics_snapshot(run)
    assert snap["reserved_tokens"] == 0
    assert snap["reserved_cost"] == 0.0
    assert snap["call_count"] == 1 and snap["calls"][0]["status"] == "error"

    # 2. run=None with httpx.Timeout object passes straight through without float() TypeError.
    assert current_run() is None
    timeout_obj = httpx.Timeout(12.0, connect=3.0)
    ok_resp = NS(choices=[NS(finish_reason="stop", message=NS(content="ok"))], usage=None)
    cli_to = NS(chat=NS(completions=NS(create=Mock(return_value=ok_resp))))
    out = model_clients.create_completion(
        cli_to,
        stage="generate",
        model="offline-model",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=16,
        timeout=timeout_obj,
    )
    assert out is ok_resp
    assert cli_to.chat.completions.create.call_args.kwargs["timeout"] is timeout_obj


def test_mixed_case_allowed_hosts_whitespace_auth_guard_and_qwen3_judge_max_tokens(monkeypatch):
    import scripts.run_agent_eval as eval_mod
    from mcp.server.transport_security import TransportSecurityMiddleware

    # 1. Whitespace-only MCP_AUTH_TOKEN must be rejected when binding 0.0.0.0.
    monkeypatch.setattr(cfg, "MCP_HOST", "0.0.0.0")
    monkeypatch.setattr(cfg, "MCP_AUTH_TOKEN", "   ")
    with pytest.raises(ValueError, match="MCP_AUTH_TOKEN"):
        mcp_server.build_server()

    # 2. Mixed-case MCP_ALLOWED_HOSTS / MCP_ALLOWED_ORIGINS match canonical lowercase HTTP headers.
    monkeypatch.setattr(cfg, "MCP_AUTH_TOKEN", "valid-secret")
    monkeypatch.setattr(cfg, "MCP_ALLOWED_HOSTS", ["MyService.Internal.Local:8001"])
    monkeypatch.setattr(cfg, "MCP_ALLOWED_ORIGINS", ["https://Portal.Internal.Local"])
    server = mcp_server.build_server()
    mw = TransportSecurityMiddleware(server.settings.transport_security)
    req = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [
                (b"host", b"myservice.internal.local:8001"),
                (b"origin", b"https://portal.internal.local"),
                (b"content-type", b"application/json"),
            ],
        }
    )
    assert asyncio.run(mw.validate_request(req, is_post=True)) is None

    # 3. scripts/run_agent_eval.py judge_success scales max_tokens for Qwen3 thinking vs compact disabled mode.
    monkeypatch.setattr(cfg, "AGENT_PLANNER_MODEL", "Qwen/Qwen3-32B")
    monkeypatch.setattr(cfg, "LLM_BASE_URL", "http://127.0.0.1:8000/v1", raising=False)
    monkeypatch.setattr(cfg, "LLM_VLLM_DISABLE_THINKING", False, raising=False)
    judge_create = Mock(
        return_value=NS(choices=[NS(finish_reason="stop", message=NS(content='{"success": 1, "reason": "ok"}'))])
    )
    judge_cli = NS(base_url="http://127.0.0.1:8000/v1", chat=NS(completions=NS(create=judge_create)))
    res_think = eval_mod.judge_success(judge_cli, "task", "answer")
    assert res_think["scoring_status"] == "ok"
    assert judge_create.call_args.kwargs["max_tokens"] == 1500

    monkeypatch.setattr(cfg, "LLM_VLLM_DISABLE_THINKING", True, raising=False)
    res_compact = eval_mod.judge_success(judge_cli, "task", "answer")
    assert res_compact["scoring_status"] == "ok"
    assert judge_create.call_args.kwargs["max_tokens"] == 500
    assert judge_create.call_args.kwargs["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
