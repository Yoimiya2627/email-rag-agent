"""Phase 2B tests: persistent LangGraph HITL workflow, SQLite WAL restart recovery, and SSE routes."""
from __future__ import annotations

import ast
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("langgraph")
pytest.importorskip("langgraph.checkpoint.sqlite")

import api.main as api
import config.settings as cfg
from agents.approval_graph import ApprovalGraphDeps, build_approval_graph, resolve_session_id
from agents.approvals import ApprovalStore
from agents.mail_providers import GmailDraftProvider, MailProviderError, SimulatedMailProvider
from api.graph_routes import close_graph_runtime, get_graph_runtime, override_graph_deps
from tests.mail_binding_helpers import write_gmail_token

ROOT = Path(__file__).resolve().parent.parent


def _text_stream(pieces: list[str], *, finish_reason: str = "stop"):
    chunks = [NS(choices=[NS(delta=NS(content=piece, tool_calls=None), finish_reason=None)]) for piece in pieces]
    chunks.append(NS(choices=[NS(delta=NS(content=None, tool_calls=None), finish_reason=finish_reason)]))
    return iter(chunks)


def _tool_stream(calls: list[tuple[str, str, dict]], *, prelude: str = ""):
    chunks = []
    if prelude:
        chunks.append(NS(choices=[NS(delta=NS(content=prelude, tool_calls=None), finish_reason=None)]))
    for idx, (call_id, name, args) in enumerate(calls):
        raw = json.dumps(args, ensure_ascii=False)
        mid = max(1, len(raw) // 2)
        chunks.append(
            NS(
                choices=[
                    NS(
                        delta=NS(
                            content=None,
                            tool_calls=[NS(index=idx, id=call_id, function=NS(name=name, arguments=raw[:mid]))],
                        ),
                        finish_reason=None,
                    )
                ]
            )
        )
        chunks.append(
            NS(
                choices=[
                    NS(
                        delta=NS(
                            content=None,
                            tool_calls=[NS(index=idx, id=None, function=NS(name="", arguments=raw[mid:]))],
                        ),
                        finish_reason=None,
                    )
                ]
            )
        )
    chunks.append(NS(choices=[NS(delta=NS(content=None, tool_calls=None), finish_reason="tool_calls")]))
    return iter(chunks)


class _ScriptedLLM:
    def __init__(self, turns: list):
        self._turns = list(turns)
        self.calls: list[dict] = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        turn = self._turns.pop(0)
        return turn() if callable(turn) else turn


class _CountingProvider:
    def __init__(self, *, fail_with: Exception | None = None):
        self.calls: list[dict] = []
        self.fail_with = fail_with
        self._sim = SimulatedMailProvider()

    def execute_approval(self, approval: dict) -> dict:
        self.calls.append(approval)
        if self.fail_with is not None:
            raise self.fail_with
        return self._sim.execute_approval(approval)


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    current_event = "message"
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = current_event
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def _asgi_stream_until_disconnect(payload: dict, should_disconnect) -> tuple[int, list[str]]:
    """Drive FastAPI's raw ASGI 3.0 interface to trigger genuine mid-stream http.disconnect."""
    import asyncio

    async def _drive() -> tuple[int, list[str]]:
        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_sent = False
        disconnect_ev = asyncio.Event()
        status_code = 0
        frames: list[str] = []

        async def receive():
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": raw_body, "more_body": False}
            await disconnect_ev.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            elif message["type"] == "http.response.body":
                chunk = (message.get("body") or b"").decode("utf-8")
                if chunk:
                    frames.append(chunk)
                    if should_disconnect(chunk, frames):
                        disconnect_ev.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/chat/graph/agent/stream",
            "raw_path": b"/chat/graph/agent/stream",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), (b"host", b"127.0.0.1")],
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 8000),
        }
        await api.app(scope, receive, send)
        return status_code, frames

    return asyncio.run(_drive())


def _send_email_args(**overrides) -> dict:
    base = {
        "to": ["alice@example.test"],
        "subject": "项目进度同步",
        "body": "本周里程碑已按期完成，请审阅。",
        "rationale": "用户明确要求提交发信审批。",
    }
    base.update(overrides)
    return base


# ── 1. AST, Sentinel Hygiene, Interrupt-First Iron Law & WAL Mode ────────────


def test_new_modules_pass_python310_ast_have_zero_sentinels_and_interrupt_first():
    for rel in ("agents/approval_graph.py", "api/graph_routes.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 10))
        assert "_REAL_" not in src and "_ORIG_" not in src

        if rel == "agents/approval_graph.py":
            human_review_fns = [
                node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "node_human_review"
            ]
            assert len(human_review_fns) == 1
            first_stmt = human_review_fns[0].body[0]
            assert isinstance(first_stmt, ast.Assign)
            assert isinstance(first_stmt.value, ast.Call)
            assert isinstance(first_stmt.value.func, ast.Name)
            assert first_stmt.value.func.id == "interrupt"


def test_sqlite_checkpointer_uses_wal_mode_and_releases_windows_handles(tmp_path):
    work_dir = tmp_path / "wal_check"
    cp_path = work_dir / "checkpoints.sqlite3"
    runtime = build_approval_graph(cp_path)
    try:
        mode = runtime.conn.execute("PRAGMA journal_mode;").fetchone()[0]
        busy = runtime.conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(busy) >= 5000
    finally:
        runtime.close()
    # Second close is idempotent and directory must unlink cleanly on Windows.
    runtime.close()
    shutil.rmtree(work_dir)
    assert not work_dir.exists()


# ── 2. Direct Streaming (<think> Stripping, Zero Double Call) & Read-Only Loop


def test_direct_answer_streams_single_llm_call_and_strips_leading_think(tmp_path):
    llm = _ScriptedLLM([lambda: _text_stream(["<th", "ink>内部推理草稿</thi", "nk>\n共找到 ", "3 封相关邮件。"])])
    deps = ApprovalGraphDeps(llm_client_factory=lambda: llm, approval_store_path=tmp_path / "approvals.sqlite3")
    with build_approval_graph(tmp_path / "cp.sqlite3", deps=deps) as runtime:
        streamed = list(runtime.stream_start("查邮件", thread_id="t-direct"))
        snap = runtime.get_state("t-direct")

    tokens = [chunk["delta"] for mode, chunk in streamed if mode == "custom" and chunk.get("type") == "token"]
    assert len(llm.calls) == 1
    assert "".join(tokens) == "共找到 3 封相关邮件。"
    assert "内部推理" not in "".join(tokens)
    assert snap.values["status"] == "completed"
    assert snap.values["final_answer"] == "共找到 3 封相关邮件。"


def test_readonly_multistep_tool_loop_plan_safe_plan_finalize_and_max_steps(tmp_path):
    tool_calls_seen: list[tuple[str, dict]] = []

    def fake_tool(name: str, args: dict):
        tool_calls_seen.append((name, args))
        if name == "search_emails":
            return {"items": [{"email_id": "e1", "chunk_id": "e1_0", "subject": "预算评审", "snippet": "预算已批准"}]}
        if name == "get_email":
            return {"email_id": "e1", "subject": "预算评审", "body": "Q3 预算 50 万已批准。"}
        if name == "email_stats":
            return {"total_emails": 12}
        raise AssertionError(f"unexpected tool {name}")

    llm = _ScriptedLLM(
        [
            lambda: _tool_stream([("tc1", "search_emails", {"query": "预算"}), ("tc2", "email_stats", {})], prelude="<think>先搜索</think>"),
            lambda: _tool_stream([("tc3", "get_email", {"email_id": "e1"})]),
            lambda: _text_stream(["Q3 预算 50 万已批准，共 12 封邮件。"]),
        ]
    )
    deps = ApprovalGraphDeps(
        llm_client_factory=lambda: llm,
        tool_executor=fake_tool,
        approval_store_path=tmp_path / "approvals.sqlite3",
    )
    with build_approval_graph(tmp_path / "cp.sqlite3", deps=deps) as runtime:
        events = list(runtime.stream_start("查预算并统计邮件", thread_id="t-loop"))
        snap = runtime.get_state("t-loop")

    assert [name for name, _ in tool_calls_seen] == ["search_emails", "email_stats", "get_email"]
    assert len(llm.calls) == 3
    custom_types = [(c["type"], c.get("tool")) for m, c in events if m == "custom" and c["type"] in ("tool_start", "tool_end")]
    assert ("tool_start", "search_emails") in custom_types
    assert ("tool_end", "get_email") in custom_types
    assert snap.values["status"] == "completed"
    assert snap.values["final_answer"] == "Q3 预算 50 万已批准，共 12 封邮件。"

    # Bounded max_steps protection stops runaway tool loops cleanly.
    infinite_llm = _ScriptedLLM([lambda: _tool_stream([("tc_a", "email_stats", {})]) for _ in range(4)])
    bounded_deps = ApprovalGraphDeps(
        llm_client_factory=lambda: infinite_llm,
        tool_executor=fake_tool,
        approval_store_path=tmp_path / "approvals.sqlite3",
        max_steps=2,
    )
    with build_approval_graph(tmp_path / "cp_bounded.sqlite3", deps=bounded_deps) as runtime:
        list(runtime.stream_start("反复统计", thread_id="t-bounded"))
        bounded = runtime.get_state("t-bounded")
    assert len(infinite_llm.calls) == 2
    assert bounded.values["status"] == "error"
    assert bounded.values["error_code"] == "max_steps_reached"


# ── 3. Real ApprovalStore + GmailDraftProvider Binding & Cross-Restart Resume


def test_send_email_preserves_gmail_execution_binding_and_resumes_across_reopen(monkeypatch, tmp_path):
    cp_path = tmp_path / "checkpoints.sqlite3"
    approval_path = tmp_path / "approvals.sqlite3"
    token_path = write_gmail_token(tmp_path / "gmail_token.json", account="owner@example.test")

    class _FakeGmailService:
        def __init__(self):
            self.draft_calls = 0
            self.http = NS(http=NS(timeout=30))

        def users(self):
            return self

        def drafts(self):
            return self

        def getProfile(self, **kwargs):
            return NS(execute=lambda: {"emailAddress": "owner@example.test"}, http=self.http)

        def create(self, **kwargs):
            def _exec():
                self.draft_calls += 1
                return {"id": "draft-real-001", "message": {"id": "msg-001"}}

            return NS(execute=_exec, http=self.http)

    gmail_service = _FakeGmailService()
    monkeypatch.setattr(cfg, "MAIL_PROVIDER", "gmail")
    monkeypatch.setattr(cfg, "GMAIL_USER_ID", "me")
    monkeypatch.setattr(cfg, "GMAIL_TOKEN_PATH", str(token_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))
    monkeypatch.setattr(GmailDraftProvider, "_build_service", lambda self, **kw: gmail_service)

    llm = _ScriptedLLM([lambda: _tool_stream([("send-1", "send_email", _send_email_args())])])
    deps1 = ApprovalGraphDeps(llm_client_factory=lambda: llm, approval_store_path=approval_path)

    # Phase 1: run until interrupt() in Runtime 1, then completely close Runtime 1.
    runtime1 = build_approval_graph(cp_path, deps=deps1)
    try:
        events = list(runtime1.stream_start("请帮我给 Alice 发进度同步邮件", thread_id="t-gmail-restart", owner_id="local"))
        snap1 = runtime1.get_state("t-gmail-restart")
        assert snap1.next == ("human_review",)
        interrupt_updates = [c["__interrupt__"] for m, c in events if m == "updates" and "__interrupt__" in c]
        assert len(interrupt_updates) == 1
        approval_id = snap1.values["approval_id"]
        assert approval_id
        assert gmail_service.draft_calls == 0

        # Verify real ApprovalStore persisted GmailDraftProvider execution_binding & payload_hash.
        store = ApprovalStore(approval_path)
        try:
            persisted = store.get(approval_id, owner_id="local")
        finally:
            store.close()
        assert persisted["status"] == "pending"
        assert persisted["payload"]["execution_binding"]["provider"] == "gmail"
        assert persisted["payload"]["execution_binding"]["account_id"] == "owner@example.test"
        assert len(persisted["payload_hash"]) == 64
    finally:
        runtime1.close()

    # Phase 2: brand-new SqliteSaver + compiled graph on SAME WAL file resumes with Command(resume=...).
    deps2 = ApprovalGraphDeps(
        llm_client_factory=lambda: (_ for _ in ()).throw(AssertionError("LLM must not be re-called on resume")),
        approval_store_path=approval_path,
    )
    with build_approval_graph(cp_path, deps=deps2) as runtime2:
        final_values = runtime2.resume("t-gmail-restart", decision="approve", note="核对无误")
        assert final_values["status"] == "completed"
        assert final_values["approval_status"] == "approved"
        assert final_values["approval_result"]["draft_id"] == "draft-real-001"
        assert gmail_service.draft_calls == 1

        # Re-invoking resume on already-completed checkpoint never re-executes Gmail draft creation.
        runtime2.resume("t-gmail-restart", decision="approve", note="duplicate")
        assert gmail_service.draft_calls == 1


def test_real_subprocess_kill_and_restart_resume_executes_exactly_once(tmp_path):
    """Independent OS processes share the same SQLite WAL checkpointer and ApprovalStore."""
    cp_path = tmp_path / "proc_cp.sqlite3"
    approval_path = tmp_path / "proc_approvals.sqlite3"
    exec_log = tmp_path / "exec_count.log"

    worker_script = tmp_path / "hitl_worker.py"
    worker_script.write_text(
        """
import json, sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, sys.argv[1])
mode, cp_path, approval_path, exec_log = sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5])

import config.settings as cfg
from agents.approval_graph import ApprovalGraphDeps, build_approval_graph
from agents.mail_providers import SimulatedMailProvider

cfg.APPROVAL_STORE_PATH = approval_path
cfg.MAIL_PROVIDER = "simulated"

class LoggingProvider:
    def execute_approval(self, approval):
        with exec_log.open("a", encoding="utf-8") as fh:
            fh.write(approval["approval_id"] + "\\n")
        return SimulatedMailProvider().execute_approval(approval)

def fake_tool_stream(**kwargs):
    raw = json.dumps({"to": ["bob@example.test"], "subject": "Crash Test", "body": "Body", "rationale": "Test"})
    return iter([
        NS(choices=[NS(delta=NS(content=None, tool_calls=[NS(index=0, id="c1", function=NS(name="send_email", arguments=raw))]), finish_reason=None)]),
        NS(choices=[NS(delta=NS(content=None, tool_calls=None), finish_reason="tool_calls")]),
    ])

deps = ApprovalGraphDeps(
    llm_client_factory=lambda: NS(chat=NS(completions=NS(create=fake_tool_stream))),
    approval_store_path=approval_path,
    mail_provider_factory=LoggingProvider,
)

with build_approval_graph(cp_path, deps=deps) as rt:
    if mode == "start":
        list(rt.stream_start("发邮件给 Bob", thread_id="proc-thread-1", owner_id="local"))
        snap = rt.get_state("proc-thread-1")
        assert snap.next == ("human_review",), f"expected pause, got {snap.next}"
        print(json.dumps({"approval_id": snap.values["approval_id"]}))
    elif mode == "resume":
        out = rt.resume("proc-thread-1", decision="approve", note="post-restart")
        print(json.dumps({"status": out["status"], "approval_status": out["approval_status"]}))
""".strip(),
        encoding="utf-8",
    )

    p1 = subprocess.run(
        [sys.executable, "-B", str(worker_script), str(ROOT), "start", str(cp_path), str(approval_path), str(exec_log)],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert p1.returncode == 0, p1.stdout + p1.stderr
    approval_id = json.loads(p1.stdout.strip())["approval_id"]
    assert approval_id and not exec_log.exists()

    p2 = subprocess.run(
        [sys.executable, "-B", str(worker_script), str(ROOT), "resume", str(cp_path), str(approval_path), str(exec_log)],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert p2.returncode == 0, p2.stdout + p2.stderr
    res2 = json.loads(p2.stdout.strip())
    assert res2 == {"status": "completed", "approval_status": "approved"}
    assert exec_log.read_text(encoding="utf-8").splitlines() == [approval_id]

    # Third independent process attempting duplicate resume must execute 0 additional times.
    p3 = subprocess.run(
        [sys.executable, "-B", str(worker_script), str(ROOT), "resume", str(cp_path), str(approval_path), str(exec_log)],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert p3.returncode == 0, p3.stdout + p3.stderr
    assert exec_log.read_text(encoding="utf-8").splitlines() == [approval_id]


# ── 4. Rejection, Execution Exception -> Unknown Readback & Crash Windows ────


def test_reject_branch_persists_rejected_and_never_executes_provider(tmp_path):
    provider = _CountingProvider()
    llm = _ScriptedLLM([lambda: _tool_stream([("send-r", "send_email", _send_email_args())])])
    approval_path = tmp_path / "approvals.sqlite3"
    deps = ApprovalGraphDeps(
        llm_client_factory=lambda: llm,
        approval_store_path=approval_path,
        mail_provider_factory=lambda: provider,
    )
    with build_approval_graph(tmp_path / "cp.sqlite3", deps=deps) as runtime:
        list(runtime.stream_start("发邮件", thread_id="t-reject"))
        approval_id = runtime.get_state("t-reject").values["approval_id"]
        out = runtime.resume("t-reject", decision="reject", note="收件人有误")

    assert out["status"] == "rejected"
    assert out["approval_status"] == "rejected"
    assert provider.calls == []
    store = ApprovalStore(approval_path)
    try:
        rec = store.get(approval_id, owner_id="local")
    finally:
        store.close()
    assert rec["status"] == "rejected"
    assert rec["review_note"] == "收件人有误"


def test_execution_exception_reads_back_unknown_from_approval_store_without_hanging(tmp_path):
    failing_provider = _CountingProvider(fail_with=MailProviderError("remote timeout after submit"))
    llm = _ScriptedLLM([lambda: _tool_stream([("send-u", "send_email", _send_email_args())])])
    approval_path = tmp_path / "approvals.sqlite3"
    cp_path = tmp_path / "cp.sqlite3"
    deps = ApprovalGraphDeps(
        llm_client_factory=lambda: llm,
        approval_store_path=approval_path,
        mail_provider_factory=lambda: failing_provider,
    )
    with build_approval_graph(cp_path, deps=deps) as runtime:
        list(runtime.stream_start("发邮件", thread_id="t-unknown"))
        approval_id = runtime.get_state("t-unknown").values["approval_id"]
        out = runtime.resume("t-unknown", decision="approve")
        snap = runtime.get_state("t-unknown")

    assert out["status"] == "approval_unknown"
    assert out["approval_status"] == "unknown"
    assert out["error_code"] == "reconciliation_required"
    assert snap.next == ()
    assert len(failing_provider.calls) == 1

    store = ApprovalStore(approval_path)
    try:
        persisted = store.get(approval_id, owner_id="local")
    finally:
        store.close()
    assert persisted["status"] == "unknown"
    assert persisted["execution_state"] == "unknown"


def test_crash_window_executing_and_already_approved_never_replay_provider(tmp_path):
    approval_path = tmp_path / "approvals.sqlite3"

    # Case A: crash happened after ApprovalStore moved row to 'executing' (before checkpoint finished).
    cp_a = tmp_path / "cp_a.sqlite3"
    provider_a = _CountingProvider()
    llm_a = _ScriptedLLM([lambda: _tool_stream([("s-a", "send_email", _send_email_args())])])
    deps_a = ApprovalGraphDeps(llm_client_factory=lambda: llm_a, approval_store_path=approval_path, mail_provider_factory=lambda: provider_a)
    with build_approval_graph(cp_a, deps=deps_a) as runtime:
        list(runtime.stream_start("发邮件A", thread_id="t-crash-exec"))
        aid_a = runtime.get_state("t-crash-exec").values["approval_id"]
        conn = sqlite3.connect(str(approval_path))
        try:
            conn.execute("UPDATE approvals SET status='executing', execution_state='executing', claim_token='c-lost' WHERE approval_id=?", (aid_a,))
            conn.commit()
        finally:
            conn.close()
        out_a = runtime.resume("t-crash-exec", decision="approve")
        assert out_a["status"] == "approval_unknown"
        assert out_a["approval_status"] == "executing"
        assert provider_a.calls == []

    # Case B: crash happened right after ApprovalStore committed 'approved' (before LangGraph saved post-review checkpoint).
    cp_b = tmp_path / "cp_b.sqlite3"
    provider_b = _CountingProvider()
    llm_b = _ScriptedLLM([lambda: _tool_stream([("s-b", "send_email", _send_email_args(subject="Crash B"))])])
    deps_b = ApprovalGraphDeps(llm_client_factory=lambda: llm_b, approval_store_path=approval_path, mail_provider_factory=lambda: provider_b)
    with build_approval_graph(cp_b, deps=deps_b) as runtime:
        list(runtime.stream_start("发邮件B", thread_id="t-crash-done"))
        aid_b = runtime.get_state("t-crash-done").values["approval_id"]
        store = ApprovalStore(approval_path)
        try:
            store.approve(aid_b, reviewer="local", owner_id="local", executor=SimulatedMailProvider().execute_approval)
        finally:
            store.close()
        out_b = runtime.resume("t-crash-done", decision="approve")
        assert out_b["status"] == "completed"
        assert out_b["approval_status"] == "approved"
        assert provider_b.calls == []


# ── 5. FastAPI SSE Routes: Headers, Auth, Owner Isolation, Duplicate /resume & Lifespan


def test_sse_stream_resume_restart_idempotency_and_headers(monkeypatch, tmp_path):
    work_dir = tmp_path / "api_graph"
    cp_path = work_dir / "graph_checkpoints.sqlite3"
    approval_path = work_dir / "approvals.sqlite3"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))
    monkeypatch.setattr(cfg, "WARMUP_ON_START", False)
    monkeypatch.setattr(cfg, "MAIL_SCHEDULER_ENABLED", False)
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(work_dir / "chroma"))

    provider = _CountingProvider()
    llm = _ScriptedLLM([lambda: _tool_stream([("send-http", "send_email", _send_email_args())])])
    deps = ApprovalGraphDeps(
        llm_client_factory=lambda: llm,
        approval_store_path=approval_path,
        mail_provider_factory=lambda: provider,
    )

    with override_graph_deps(deps), TestClient(api.app) as client:
        res = client.post("/chat/graph/agent/stream", json={"query": "请发送项目同步邮件", "thread_id": "http-t1"})
        assert res.status_code == 200
        headers = {k.lower(): v for k, v in res.headers.items()}
        assert "text/event-stream" in headers.get("content-type", "")
        assert headers.get("cache-control") == "no-cache"
        assert headers.get("x-accel-buffering") == "no"
        assert "connection" not in headers and "keep-alive" not in headers

        events = _parse_sse(res.text)
        ev_names = [name for name, _ in events]
        assert "tool_start" in ev_names and "tool_end" in ev_names
        assert "approval_required" in ev_names and ev_names[-1] == "done"
        approval_ev = dict(events)["approval_required"]
        assert approval_ev["thread_id"] == "http-t1"
        assert approval_ev["approval_id"]
        assert approval_ev["preview"]["to"] == ["alice@example.test"]
        assert provider.calls == []

        # Calling /stream again while paused on human_review must return 409.
        busy = client.post("/chat/graph/agent/stream", json={"query": "重复发起", "thread_id": "http-t1"})
        assert busy.status_code == 409

        # Simulate server restart by closing the SQLite WAL checkpointer completely.
        close_graph_runtime()

        # First /resume executes provider exactly once.
        r1 = client.post("/chat/graph/agent/resume", json={"thread_id": "http-t1", "decision": "approve", "note": "ok"})
        assert r1.status_code == 200, r1.text
        b1 = r1.json()
        assert b1["status"] == "completed"
        assert b1["approval_status"] == "approved"
        assert b1["idempotent_replay"] is False
        assert len(provider.calls) == 1

        # Duplicate /resume is strictly idempotent (0 additional provider executions).
        r2 = client.post("/chat/graph/agent/resume", json={"thread_id": "http-t1", "decision": "approve", "note": "retry"})
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["status"] == "completed"
        assert b2["idempotent_replay"] is True
        assert b2["approval_id"] == b1["approval_id"]
        assert len(provider.calls) == 1

        # Conflicting decision after completion returns 409 and never calls provider.
        r3 = client.post("/chat/graph/agent/resume", json={"thread_id": "http-t1", "decision": "reject"})
        assert r3.status_code == 409
        assert len(provider.calls) == 1

    # Lifespan exit must have closed all SQLite handles cleanly on Windows.
    shutil.rmtree(work_dir)
    assert not work_dir.exists()


def test_sse_and_resume_enforce_auth_owner_isolation_and_404(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(tmp_path / "cp.sqlite3"))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(tmp_path / "approvals.sqlite3"))
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "phase2b-secret")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-a")

    llm = _ScriptedLLM([lambda: _tool_stream([("s-auth", "send_email", _send_email_args())])])
    deps = ApprovalGraphDeps(llm_client_factory=lambda: llm, approval_store_path=tmp_path / "approvals.sqlite3")
    headers_ok = {"Authorization": "Bearer phase2b-secret"}

    with override_graph_deps(deps):
        client = TestClient(api.app)
        assert client.post("/chat/graph/agent/stream", json={"query": "hi"}).status_code == 401
        assert client.post("/chat/graph/agent/stream", json={"query": "hi"}, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.post("/chat/graph/agent/resume", json={"thread_id": "missing", "decision": "approve"}).status_code == 401

        assert client.post("/chat/graph/agent/resume", json={"thread_id": "missing", "decision": "approve"}, headers=headers_ok).status_code == 404

        res = client.post("/chat/graph/agent/stream", json={"query": "发邮件", "thread_id": "t-owner"}, headers=headers_ok)
        assert res.status_code == 200
        assert dict(_parse_sse(res.text))["approval_required"]["thread_id"] == "t-owner"

        # Different owner cannot resume or overwrite owner-a's thread.
        monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-b")
        assert client.post("/chat/graph/agent/resume", json={"thread_id": "t-owner", "decision": "approve"}, headers=headers_ok).status_code == 403
        assert client.post("/chat/graph/agent/stream", json={"query": "hijack", "thread_id": "t-owner"}, headers=headers_ok).status_code == 403


def test_mixed_safe_and_approval_turn_and_operation_key_dedup_and_concurrent_resume(monkeypatch, tmp_path):
    import threading
    import time

    cp_path = tmp_path / "cp_edge.sqlite3"
    approval_path = tmp_path / "approvals_edge.sqlite3"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))

    safe_calls: list[str] = []

    class _SlowCountingProvider:
        def __init__(self):
            self.calls = 0
            self._lock = threading.Lock()

        def execute_approval(self, approval: dict) -> dict:
            time.sleep(0.05)
            with self._lock:
                self.calls += 1
            return SimulatedMailProvider().execute_approval(approval)

    provider = _SlowCountingProvider()
    llm = _ScriptedLLM(
        [
            # Turn 1 (thread-mix): emits BOTH safe tool + send_email in one step
            lambda: _tool_stream([("safe-1", "email_stats", {}), ("send-mix", "send_email", _send_email_args())]),
            # Turn 2 (thread-dedup): same operation_key & payload after approval already completed
            lambda: _tool_stream([("send-dup", "send_email", _send_email_args())]),
        ]
    )
    deps = ApprovalGraphDeps(
        llm_client_factory=lambda: llm,
        tool_executor=lambda name, args: (safe_calls.append(name) or {"total_emails": 7}),
        approval_store_path=approval_path,
        mail_provider_factory=lambda: provider,
    )

    with override_graph_deps(deps):
        client = TestClient(api.app)
        res = client.post(
            "/chat/graph/agent/stream",
            json={"query": "统计并发送邮件", "thread_id": "t-mix", "operation_key": "shared-op-1"},
        )
        assert res.status_code == 200
        assert safe_calls == ["email_stats"]
        assert dict(_parse_sse(res.text))["approval_required"]["thread_id"] == "t-mix"

        # Simultaneous concurrent double-click /resume must execute provider EXACTLY once.
        barrier = threading.Barrier(2)
        results: list[dict] = []
        res_lock = threading.Lock()

        def _hit_resume():
            barrier.wait()
            r = client.post("/chat/graph/agent/resume", json={"thread_id": "t-mix", "decision": "approve"})
            assert r.status_code == 200, r.text
            with res_lock:
                results.append(r.json())

        t1 = threading.Thread(target=_hit_resume)
        t2 = threading.Thread(target=_hit_resume)
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

        assert len(results) == 2
        assert provider.calls == 1
        assert sorted(r["idempotent_replay"] for r in results) == [False, True]
        assert all(r["status"] == "completed" and r["approval_status"] == "approved" for r in results)

        # Different thread_id sharing the same operation_key reuses the approved record without re-sending or interrupting.
        res_dup = client.post(
            "/chat/graph/agent/stream",
            json={"query": "再次发送同一封", "thread_id": "t-mix-retry", "operation_key": "shared-op-1"},
        )
        assert res_dup.status_code == 200
        dup_events = dict(_parse_sse(res_dup.text))
        assert "approval_required" not in dup_events
        assert dup_events["done"]["status"] == "completed"
        assert dup_events["done"]["approval_status"] == "approved"
        assert provider.calls == 1


def test_gmail_token_rotation_before_resume_and_edge_error_paths(monkeypatch, tmp_path):
    cp_path = tmp_path / "cp_err.sqlite3"
    approval_path = tmp_path / "approvals_err.sqlite3"
    token_path = write_gmail_token(tmp_path / "gmail_token.json", account="owner@example.test")
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))
    monkeypatch.setattr(cfg, "MAIL_PROVIDER", "gmail")
    monkeypatch.setattr(cfg, "GMAIL_USER_ID", "me")
    monkeypatch.setattr(cfg, "GMAIL_TOKEN_PATH", str(token_path))

    # 1. Token rotates before resume -> precondition failure transitions cleanly to status='error', approval_status='failed'.
    llm_gmail = _ScriptedLLM([lambda: _tool_stream([("s-g", "send_email", _send_email_args())])])
    deps_gmail = ApprovalGraphDeps(llm_client_factory=lambda: llm_gmail, approval_store_path=approval_path)
    with build_approval_graph(cp_path, deps=deps_gmail) as runtime:
        list(runtime.stream_start("发邮件", thread_id="t-gmail-rot"))
        write_gmail_token(token_path, account="rotated@example.test")
        out = runtime.resume("t-gmail-rot", decision="approve")
        assert out["status"] == "error"
        assert out["approval_status"] == "failed"
        assert out["error_code"] == "precondition_failed"
        assert runtime.get_state("t-gmail-rot").next == ()

    # 2. Unclosed <think>, length-truncated stream, malformed send_email JSON, and sanitized SSE runtime error.
    monkeypatch.setattr(cfg, "MAIL_PROVIDER", "simulated")
    bad_json_stream = iter(
        [
            NS(choices=[NS(delta=NS(content=None, tool_calls=[NS(index=0, id="bad1", function=NS(name="send_email", arguments="{broken"))]), finish_reason=None)]),
            NS(choices=[NS(delta=NS(content=None, tool_calls=None), finish_reason="tool_calls")]),
        ]
    )
    llm_edges = _ScriptedLLM(
        [
            lambda: _text_stream(["<think>未闭合思考被截断"]),
            lambda: _text_stream(["部分回答"], finish_reason="length"),
            lambda: bad_json_stream,
            lambda: _text_stream(["直接回答完成"]),
            lambda: (_ for _ in ()).throw(RuntimeError("internal-secret-boom")),
        ]
    )
    deps_edges = ApprovalGraphDeps(llm_client_factory=lambda: llm_edges, approval_store_path=approval_path)
    with override_graph_deps(deps_edges):
        client = TestClient(api.app)
        e1 = dict(_parse_sse(client.post("/chat/graph/agent/stream", json={"query": "q1", "thread_id": "t-e1"}).text))
        assert e1["done"]["status"] == "error" and e1["done"]["error_code"] == "empty_model_response"

        e2 = dict(_parse_sse(client.post("/chat/graph/agent/stream", json={"query": "q2", "thread_id": "t-e2"}).text))
        assert e2["done"]["status"] == "error" and e2["done"]["error_code"] == "model_output_incomplete"

        e3 = dict(_parse_sse(client.post("/chat/graph/agent/stream", json={"query": "q3", "thread_id": "t-e3"}).text))
        assert e3["done"]["status"] == "error" and e3["done"]["error_code"] == "validation_error"

        e4 = dict(_parse_sse(client.post("/chat/graph/agent/stream", json={"query": "q4", "thread_id": "t-e4"}).text))
        assert e4["done"]["status"] == "completed" and e4["done"]["answer"] == "直接回答完成"
        # Calling /resume on a completed non-approval thread must return 409.
        assert client.post("/chat/graph/agent/resume", json={"thread_id": "t-e4", "decision": "approve"}).status_code == 409

        raw_e5 = client.post("/chat/graph/agent/stream", json={"query": "q5", "thread_id": "t-e5"}).text
        e5 = dict(_parse_sse(raw_e5))
        assert "internal-secret-boom" not in raw_e5
        assert e5["error"]["error_code"] == "RuntimeError"
        assert e5["done"]["status"] == "error"


# ── 6. Adversarial Edge Cases: Delta Shapes, State Guards, Sanitization, Hard Kill & Disconnect


def test_streaming_tool_call_edge_shapes_truncation_and_multi_approval_rejection(tmp_path):
    approval_path = tmp_path / "approvals_shapes.sqlite3"
    raw = json.dumps(_send_email_args(), ensure_ascii=False)
    mid = len(raw) // 2

    # 1. index=None across split chunks must reassemble into one valid send_email call.
    def _stream_index_none(**kwargs):
        return iter(
            [
                NS(choices=[NS(delta=NS(content=None, tool_calls=[NS(index=None, id="c1", function=NS(name="send_email", arguments=raw[:mid]))]), finish_reason=None)]),
                NS(choices=[NS(delta=NS(content=None, tool_calls=[NS(index=None, id=None, function=NS(name="", arguments=raw[mid:]))]), finish_reason=None)]),
                NS(choices=[NS(delta=NS(content=None, tool_calls=None), finish_reason="tool_calls")]),
            ]
        )

    deps1 = ApprovalGraphDeps(llm_client_factory=lambda: NS(chat=NS(completions=NS(create=_stream_index_none))), approval_store_path=approval_path)
    with build_approval_graph(tmp_path / "cp_idx_none.sqlite3", deps=deps1) as rt:
        list(rt.stream_start("发邮件", thread_id="t-idx-none"))
        snap = rt.get_state("t-idx-none")
        assert snap.next == ("human_review",)
        assert snap.values["approval_id"]

    # 2. Repeated function.name on each delta chunk must not concatenate 'send_emailsend_email'.
    def _stream_repeated_name(**kwargs):
        return iter(
            [
                NS(choices=[NS(delta=NS(content=None, tool_calls=[NS(index=0, id="c2", function=NS(name="send_email", arguments=raw[:mid]))]), finish_reason=None)]),
                NS(choices=[NS(delta=NS(content=None, tool_calls=[NS(index=0, id="c2", function=NS(name="send_email", arguments=raw[mid:]))]), finish_reason=None)]),
                NS(choices=[NS(delta=NS(content=None, tool_calls=None), finish_reason="tool_calls")]),
            ]
        )

    deps2 = ApprovalGraphDeps(llm_client_factory=lambda: NS(chat=NS(completions=NS(create=_stream_repeated_name))), approval_store_path=approval_path)
    with build_approval_graph(tmp_path / "cp_rep_name.sqlite3", deps=deps2) as rt:
        list(rt.stream_start("发邮件", thread_id="t-rep-name"))
        snap = rt.get_state("t-rep-name")
        assert snap.next == ("human_review",)
        assert snap.values["approval_id"]

    # 3. finish_reason='length' on a tool-call turn must NOT execute truncated tools.
    executed: list[str] = []

    def _stream_truncated_tool(**kwargs):
        return iter(
            [
                NS(choices=[NS(delta=NS(content=None, tool_calls=[NS(index=0, id="c3", function=NS(name="email_stats", arguments="{}"))]), finish_reason=None)]),
                NS(choices=[NS(delta=NS(content=None, tool_calls=None), finish_reason="length")]),
            ]
        )

    deps3 = ApprovalGraphDeps(
        llm_client_factory=lambda: NS(chat=NS(completions=NS(create=_stream_truncated_tool))),
        tool_executor=lambda n, a: executed.append(n) or {},
        approval_store_path=approval_path,
    )
    with build_approval_graph(tmp_path / "cp_trunc_tool.sqlite3", deps=deps3) as rt:
        list(rt.stream_start("统计", thread_id="t-trunc-tool"))
        snap = rt.get_state("t-trunc-tool")
        assert executed == []
        assert snap.values["status"] == "error"
        assert snap.values["error_code"] == "model_output_incomplete"

    # 4. Multiple send_email calls in a single turn must fail explicitly (never silently drop 2nd email).
    two_sends_llm = _ScriptedLLM(
        [
            lambda: _tool_stream(
                [
                    ("s1", "send_email", _send_email_args(to=["a@example.test"])),
                    ("s2", "send_email", _send_email_args(to=["b@example.test"])),
                ]
            )
        ]
    )
    deps4 = ApprovalGraphDeps(llm_client_factory=lambda: two_sends_llm, approval_store_path=tmp_path / "approvals_multi.sqlite3")
    with build_approval_graph(tmp_path / "cp_multi.sqlite3", deps=deps4) as rt:
        list(rt.stream_start("给两人各发一封", thread_id="t-multi"))
        snap = rt.get_state("t-multi")
        assert snap.next == ()
        assert snap.values["status"] == "error"
        assert snap.values["error_code"] == "multiple_approval_calls_not_supported"
        assert not (tmp_path / "approvals_multi.sqlite3").exists()

    # 5. max_steps=0 is respected (not coerced to default 8).
    deps5 = ApprovalGraphDeps(
        llm_client_factory=lambda: (_ for _ in ()).throw(AssertionError("LLM must not be called when max_steps=0")),
        approval_store_path=approval_path,
        max_steps=0,
    )
    with build_approval_graph(tmp_path / "cp_zero.sqlite3", deps=deps5) as rt:
        list(rt.stream_start("zero", thread_id="t-zero"))
        snap = rt.get_state("t-zero")
        assert snap.values["status"] == "error"
        assert snap.values["error_code"] == "max_steps_reached"


def test_resume_guards_crashed_non_interrupt_external_resolution_and_dedup_conflict(monkeypatch, tmp_path):
    cp_path = tmp_path / "cp_guards.sqlite3"
    approval_path = tmp_path / "approvals_guards.sqlite3"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))

    # 1. Crashed mid-exec_safe_tools checkpoint must NOT be resumed by /resume.
    safe_calls: list[str] = []

    def _crash_once(name: str, args: dict):
        safe_calls.append(name)
        raise RuntimeError("boom-in-safe-tool")

    llm_crash = _ScriptedLLM([lambda: _tool_stream([("c1", "email_stats", {})])])
    deps_crash = ApprovalGraphDeps(
        llm_client_factory=lambda: llm_crash,
        tool_executor=_crash_once,
        approval_store_path=approval_path,
    )
    with override_graph_deps(deps_crash):
        client = TestClient(api.app)
        client.post("/chat/graph/agent/stream", json={"query": "统计", "thread_id": "t-crashed-safe"})
        assert safe_calls == ["email_stats"]
        r_res = client.post("/chat/graph/agent/resume", json={"thread_id": "t-crashed-safe", "decision": "approve"})
        assert r_res.status_code == 409
        assert safe_calls == ["email_stats"]
        r_str = client.post("/chat/graph/agent/stream", json={"query": "重试", "thread_id": "t-crashed-safe"})
        assert r_str.status_code == 409

    # 2. Externally approved/rejected via ApprovalStore -> conflicting /resume returns 409, matching replays 200.
    provider = _CountingProvider()
    llm_ext = _ScriptedLLM(
        [
            lambda: _tool_stream([("s-ext-a", "send_email", _send_email_args(subject="ExtA"))]),
            lambda: _tool_stream([("s-ext-r", "send_email", _send_email_args(subject="ExtR"))]),
            lambda: _tool_stream([("s-dedup", "send_email", _send_email_args(subject="ExtA"))]),
        ]
    )
    deps_ext = ApprovalGraphDeps(
        llm_client_factory=lambda: llm_ext,
        approval_store_path=approval_path,
        mail_provider_factory=lambda: provider,
    )
    with override_graph_deps(deps_ext):
        client = TestClient(api.app)
        ev_a = dict(_parse_sse(client.post("/chat/graph/agent/stream", json={"query": "A", "thread_id": "t-ext-a", "operation_key": "op-ext-a"}).text))
        aid_a = ev_a["approval_required"]["approval_id"]
        store = ApprovalStore(approval_path)
        try:
            store.approve(aid_a, reviewer="local", owner_id="local", executor=SimulatedMailProvider().execute_approval)
        finally:
            store.close()

        # Opposite decision -> 409, checkpoint finalized cleanly as 'approve' with no stale error_code.
        assert client.post("/chat/graph/agent/resume", json={"thread_id": "t-ext-a", "decision": "reject"}).status_code == 409
        snap_a = get_graph_runtime().get_state("t-ext-a").values
        assert snap_a["status"] == "completed"
        assert snap_a["approval_decision"] == "approve"
        assert snap_a["error_code"] is None
        assert snap_a["error_message"] is None
        # Matching decision -> 200 idempotent replay with error_code=None, 0 provider executions.
        ok_a = client.post("/chat/graph/agent/resume", json={"thread_id": "t-ext-a", "decision": "approve"})
        assert ok_a.status_code == 200
        body_a = ok_a.json()
        assert body_a["status"] == "completed"
        assert body_a["idempotent_replay"] is True
        assert body_a["approval_decision"] == "approve"
        assert body_a["approval_status"] == "approved"
        assert body_a["error_code"] is None
        assert provider.calls == []
        # Repeated conflicting decision still returns 409.
        assert client.post("/chat/graph/agent/resume", json={"thread_id": "t-ext-a", "decision": "reject"}).status_code == 409
        # Completed approval thread cannot be overwritten by /stream.
        assert client.post("/chat/graph/agent/stream", json={"query": "overwrite", "thread_id": "t-ext-a"}).status_code == 409

        # External reject -> conflicting approve returns 409, matching reject returns 200 idempotent replay with error_code=None.
        ev_r = dict(_parse_sse(client.post("/chat/graph/agent/stream", json={"query": "R", "thread_id": "t-ext-r"}).text))
        aid_r = ev_r["approval_required"]["approval_id"]
        store = ApprovalStore(approval_path)
        try:
            store.reject(aid_r, reviewer="local", owner_id="local")
        finally:
            store.close()
        assert client.post("/chat/graph/agent/resume", json={"thread_id": "t-ext-r", "decision": "approve"}).status_code == 409
        snap_r = get_graph_runtime().get_state("t-ext-r").values
        assert snap_r["status"] == "rejected"
        assert snap_r["approval_decision"] == "reject"
        assert snap_r["error_code"] is None
        assert snap_r["error_message"] is None
        ok_r = client.post("/chat/graph/agent/resume", json={"thread_id": "t-ext-r", "decision": "reject"})
        assert ok_r.status_code == 200
        body_r = ok_r.json()
        assert body_r["status"] == "rejected"
        assert body_r["idempotent_replay"] is True
        assert body_r["approval_decision"] == "reject"
        assert body_r["approval_status"] == "rejected"
        assert body_r["error_code"] is None
        assert provider.calls == []
        assert client.post("/chat/graph/agent/resume", json={"thread_id": "t-ext-r", "decision": "approve"}).status_code == 409

        # Operation-key dedup approved thread must reject conflicting decision='reject' with 409.
        client.post("/chat/graph/agent/stream", json={"query": "dedup", "thread_id": "t-ext-dedup", "operation_key": "op-ext-a"})
        assert client.post("/chat/graph/agent/resume", json={"thread_id": "t-ext-dedup", "decision": "reject"}).status_code == 409
        ok_d = client.post("/chat/graph/agent/resume", json={"thread_id": "t-ext-dedup", "decision": "approve"})
        assert ok_d.status_code == 200
        assert ok_d.json()["idempotent_replay"] is True
        assert ok_d.json()["error_code"] is None


def test_sanitized_approval_errors_blank_session_id_and_standalone_owner_context(monkeypatch, tmp_path):
    from agents.runtime import current_run

    cp_path = tmp_path / "cp_san.sqlite3"
    approval_path = tmp_path / "approvals_san.sqlite3"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))

    # 1. Raw exception messages from provider factory must NEVER leak into HTTP response or persisted error_message.
    def _secret_boom():
        raise RuntimeError("SECRET_API_KEY_12345")

    llm = _ScriptedLLM([lambda: _tool_stream([("s-sec", "send_email", _send_email_args(subject="Secret"))])])
    deps = ApprovalGraphDeps(llm_client_factory=lambda: llm, approval_store_path=approval_path, mail_provider_factory=_secret_boom)
    with override_graph_deps(deps):
        client = TestClient(api.app)
        # Blank session_id must fail validation with 422.
        assert client.post("/chat/graph/agent/stream", json={"query": "hi", "session_id": "   "}).status_code == 422
        client.post("/chat/graph/agent/stream", json={"query": "hi", "thread_id": "t-sec"})
        res = client.post("/chat/graph/agent/resume", json={"thread_id": "t-sec", "decision": "approve"})
        assert res.status_code == 200
        assert "SECRET_API_KEY_12345" not in res.text
        assert res.json()["status"] == "error"

    # 2. approval_unknown with approval_id=None must not render '/agent/approvals/None/reconcile'.
    deps_u = ApprovalGraphDeps(
        llm_client_factory=lambda: _ScriptedLLM([lambda: _tool_stream([("s-u", "send_email", _send_email_args())])]),
        approval_preparer=lambda n, a: {"_tool_result": 1, "status": "unknown", "data": None, "error": "timeout", "error_code": "tool_timeout"},
        approval_store_path=approval_path,
    )
    with build_approval_graph(tmp_path / "cp_u_none.sqlite3", deps=deps_u) as rt:
        list(rt.stream_start("hi", thread_id="t-u-none"))
        ans = rt.get_state("t-u-none").values["final_answer"]
        assert "None" not in ans
        assert "/reconcile" not in ans

    # 3. Standalone runtime binds RunContext(owner_id=...) inside exec_safe_tools.
    observed_owners: list[str | None] = []
    llm_own = _ScriptedLLM([lambda: _tool_stream([("c1", "email_stats", {})]), lambda: _text_stream(["done"])])
    deps_own = ApprovalGraphDeps(
        llm_client_factory=lambda: llm_own,
        tool_executor=lambda n, a: (observed_owners.append(current_run().owner_id if current_run() else None) or {"ok": True}),
        approval_store_path=approval_path,
    )
    with build_approval_graph(tmp_path / "cp_own.sqlite3", deps=deps_own) as rt:
        list(rt.stream_start("hi", thread_id="t-own", owner_id="owner-isolated"))
    assert observed_owners == ["owner-isolated"]


def test_hard_kill_wal_recovery_and_midstream_client_disconnect(monkeypatch, tmp_path):
    import threading
    import time
    from api.graph_routes import _active_streams

    # 1. Force-kill (TerminateProcess / SIGKILL) process while holding SQLite WAL open (no close()), then resume in new process.
    cp_path = tmp_path / "kill_cp.sqlite3"
    approval_path = tmp_path / "kill_approvals.sqlite3"
    exec_log = tmp_path / "kill_exec.log"
    worker_script = tmp_path / "hard_kill_worker.py"
    worker_script.write_text(
        """
import json, sys, time
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, sys.argv[1])
mode, cp_path, approval_path, exec_log = sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5])

import config.settings as cfg
from agents.approval_graph import ApprovalGraphDeps, build_approval_graph
from agents.mail_providers import SimulatedMailProvider

cfg.APPROVAL_STORE_PATH = approval_path
cfg.MAIL_PROVIDER = "simulated"

class LoggingProvider:
    def execute_approval(self, approval):
        with exec_log.open("a", encoding="utf-8") as fh:
            fh.write(approval["approval_id"] + "\\n")
        return SimulatedMailProvider().execute_approval(approval)

def fake_tool_stream(**kwargs):
    raw = json.dumps({"to": ["carol@example.test"], "subject": "Hard Kill", "body": "Body", "rationale": "Test"})
    return iter([
        NS(choices=[NS(delta=NS(content=None, tool_calls=[NS(index=0, id="c1", function=NS(name="send_email", arguments=raw))]), finish_reason=None)]),
        NS(choices=[NS(delta=NS(content=None, tool_calls=None), finish_reason="tool_calls")]),
    ])

deps = ApprovalGraphDeps(
    llm_client_factory=lambda: NS(chat=NS(completions=NS(create=fake_tool_stream))),
    approval_store_path=approval_path,
    mail_provider_factory=LoggingProvider,
)

if mode == "start_and_hang":
    # Intentionally DO NOT close runtime; stay alive holding WAL handles until parent calls proc.kill().
    rt = build_approval_graph(cp_path, deps=deps)
    list(rt.stream_start("发邮件给 Carol", thread_id="hard-kill-1", owner_id="local"))
    snap = rt.get_state("hard-kill-1")
    assert snap.next == ("human_review",)
    print(json.dumps({"approval_id": snap.values["approval_id"]}), flush=True)
    time.sleep(60)
elif mode == "resume":
    with build_approval_graph(cp_path, deps=deps) as rt:
        out = rt.resume("hard-kill-1", decision="approve", note="after-sigkill")
        print(json.dumps({"status": out["status"], "approval_status": out["approval_status"]}), flush=True)
""".strip(),
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [sys.executable, "-B", str(worker_script), str(ROOT), "start_and_hang", str(cp_path), str(approval_path), str(exec_log)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        line = proc.stdout.readline() if proc.stdout else ""
        assert line, f"worker exited prematurely: {proc.stderr.read() if proc.stderr else ''}"
        approval_id = json.loads(line.strip())["approval_id"]
        assert approval_id and not exec_log.exists()
    finally:
        proc.kill()
        proc.wait(timeout=10)

    res2 = subprocess.run(
        [sys.executable, "-B", str(worker_script), str(ROOT), "resume", str(cp_path), str(approval_path), str(exec_log)],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert res2.returncode == 0, res2.stdout + res2.stderr
    assert json.loads(res2.stdout.strip()) == {"status": "completed", "approval_status": "approved"}
    assert exec_log.read_text(encoding="utf-8").splitlines() == [approval_id]

    # 2. Mid-stream client disconnect closes LLM stream, drains worker/admission, and releases Windows SQLite handles.
    work_dir = tmp_path / "disconnect_dir"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(work_dir / "cp.sqlite3"))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(work_dir / "a.sqlite3"))
    monkeypatch.setattr(cfg, "WARMUP_ON_START", False)
    monkeypatch.setattr(cfg, "MAIL_SCHEDULER_ENABLED", False)
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(work_dir / "chroma"))

    stream_closed = threading.Event()

    class _SlowStream:
        def __init__(self):
            self.i = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.i += 1
            if self.i > 500:
                raise StopIteration
            time.sleep(0.002)
            return NS(choices=[NS(delta=NS(content=f"tok{self.i} ", tool_calls=None), finish_reason=None)])

        def close(self):
            stream_closed.set()

    slow = _SlowStream()
    deps_disc = ApprovalGraphDeps(
        llm_client_factory=lambda: NS(chat=NS(completions=NS(create=lambda **kw: slow))),
        approval_store_path=work_dir / "a.sqlite3",
    )
    with override_graph_deps(deps_disc), TestClient(api.app):
        status_code, frames = _asgi_stream_until_disconnect(
            {"query": "长文本", "thread_id": "t-disc"},
            lambda _chunk, seen_frames: len(seen_frames) >= 3,
        )
        assert status_code == 200
        assert len(frames) >= 3
        assert stream_closed.wait(timeout=3.0)
        assert slow.i < 500
        deadline = time.monotonic() + 3.0
        while (len(_active_streams) > 0 or api.admission.active > 0) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(_active_streams) == 0
        assert api.admission.active == 0

    shutil.rmtree(work_dir)
    assert not work_dir.exists()


def test_standalone_runtime_cross_thread_operation_key_deduplication_and_session_parity(monkeypatch, tmp_path):
    from agents.runtime import RunContext, use_run_context

    cp_path = tmp_path / "cp_standalone_dedup.sqlite3"
    approval_path = tmp_path / "approvals_standalone_dedup.sqlite3"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))

    provider = _CountingProvider()
    llm = _ScriptedLLM(
        [
            lambda: _tool_stream([("s1", "send_email", _send_email_args(subject="Dedup Subject"))]),
            lambda: _tool_stream([("s2", "send_email", _send_email_args(subject="Dedup Subject"))]),
            lambda: _tool_stream([("s3", "send_email", _send_email_args(subject="Dedup Subject"))]),
            lambda: _tool_stream([("s4", "send_email", _send_email_args(subject="Dedup Subject"))]),
            lambda: _tool_stream([("s5", "send_email", _send_email_args(subject="Tampered Subject"))]),
            lambda: _tool_stream([("s6", "send_email", _send_email_args(subject="Dedup Subject"))]),
        ]
    )
    deps = ApprovalGraphDeps(
        llm_client_factory=lambda: llm,
        approval_store_path=approval_path,
        mail_provider_factory=lambda: provider,
    )

    with build_approval_graph(cp_path, deps=deps) as runtime:
        # Session derivation boundaries: explicit session_id preserved; blank falls back cleanly.
        assert runtime.initial_state("q", thread_id="t-plain")["session_id"] == "t-plain"
        assert runtime.initial_state("q", thread_id="t-plain", session_id="   ", operation_key="   ")["session_id"] == "t-plain"
        assert runtime.initial_state("q", thread_id="t-exp", session_id="explicit-s", operation_key="op1")["session_id"] == "explicit-s"
        expected_sess = resolve_session_id("t1", "local", None, "op-standalone-1")
        assert expected_sess != "t1"
        assert runtime.initial_state("q", thread_id="t1", operation_key="op-standalone-1")["session_id"] == expected_sess
        assert runtime.initial_state("q", thread_id="t2", operation_key=" op-standalone-1 ")["session_id"] == expected_sess

        # 1. Two distinct threads sharing operation_key without session_id deduplicate while pending.
        list(runtime.stream_start("发邮件 1", thread_id="t1", operation_key="op-standalone-1"))
        snap1 = runtime.get_state("t1")
        assert snap1.next == ("human_review",)
        aid1 = snap1.values["approval_id"]
        assert aid1 and snap1.values["session_id"] == expected_sess

        list(runtime.stream_start("发邮件 2", thread_id="t2", operation_key="op-standalone-1"))
        snap2 = runtime.get_state("t2")
        assert snap2.next == ("human_review",)
        assert snap2.values["approval_id"] == aid1
        assert snap2.values["session_id"] == expected_sess

        # 2. Approving t1 executes provider once; approving t2 replays cleanly with 0 extra sends.
        out1 = runtime.resume("t1", decision="approve")
        assert out1["status"] == "completed" and out1["approval_status"] == "approved" and out1["error_code"] is None
        assert len(provider.calls) == 1

        out2 = runtime.resume("t2", decision="approve")
        assert out2["status"] == "completed" and out2["approval_status"] == "approved" and out2["error_code"] is None
        assert len(provider.calls) == 1

        # 3. Third thread after approval deduplicates directly to completed without interrupting.
        list(runtime.stream_start("发邮件 3", thread_id="t3", operation_key="op-standalone-1"))
        snap3 = runtime.get_state("t3")
        assert snap3.next == ()
        assert snap3.values["status"] == "completed"
        assert snap3.values["approval_id"] == aid1
        assert snap3.values["approval_status"] == "approved"
        assert snap3.values["error_code"] is None
        assert len(provider.calls) == 1

        # 4. Unrelated outer RunContext with a different session_id must not break standalone dedup.
        with use_run_context(RunContext(owner_id="local", session_id="unrelated-outer-session", run_id="outer")):
            list(runtime.stream_start("发邮件 4", thread_id="t4", operation_key="op-standalone-1"))
        snap4 = runtime.get_state("t4")
        assert snap4.next == ()
        assert snap4.values["status"] == "completed"
        assert snap4.values["approval_id"] == aid1
        assert len(provider.calls) == 1

        # 5. Same operation_key with mutated payload fails closed (never reuses aid1 or sends).
        list(runtime.stream_start("篡改邮件", thread_id="t5", operation_key="op-standalone-1"))
        snap5 = runtime.get_state("t5")
        assert snap5.next == ()
        assert snap5.values["status"] == "approval_unknown"
        assert snap5.values["approval_id"] is None
        assert len(provider.calls) == 1

    # 6. Cross-surface parity: HTTP /stream with same operation_key deduplicates against standalone approval.
    with override_graph_deps(deps):
        client = TestClient(api.app)
        res = client.post(
            "/chat/graph/agent/stream",
            json={"query": "HTTP 重复发送", "thread_id": "t6-http", "operation_key": "op-standalone-1"},
        )
        assert res.status_code == 200
        evs = dict(_parse_sse(res.text))
        assert "approval_required" not in evs
        assert evs["done"]["status"] == "completed"
        assert evs["done"]["approval_id"] == aid1
        assert evs["done"]["approval_status"] == "approved"
        assert evs["done"]["error_code"] is None
        assert len(provider.calls) == 1


def test_non_resolved_terminal_outcomes_and_standalone_runtime_guards(monkeypatch, tmp_path):
    import threading
    import time
    from agents.runtime import RunCancelled, RunContext, use_run_context

    cp_path = tmp_path / "cp_nonres.sqlite3"
    approval_path = tmp_path / "approvals_nonres.sqlite3"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))
    monkeypatch.setattr(cfg, "MAIL_PROVIDER", "simulated")

    # 1. Non-resolved terminal outcomes (expired / unknown / failed) never record a bogus
    #    approval_decision or emit a false 409 "Thread already resolved with decision '...'" on replay.
    provider = _CountingProvider()
    llm_nonres = _ScriptedLLM(
        [
            lambda: _tool_stream([("s-exp", "send_email", _send_email_args(subject="Exp"))]),
            lambda: _tool_stream([("s-unk", "send_email", _send_email_args(subject="Unk"))]),
            lambda: _tool_stream([("s-fail", "send_email", _send_email_args(subject="Fail"))]),
        ]
    )
    deps_nonres = ApprovalGraphDeps(
        llm_client_factory=lambda: llm_nonres,
        approval_store_path=approval_path,
        mail_provider_factory=lambda: provider,
    )
    with override_graph_deps(deps_nonres):
        client = TestClient(api.app)

        # (a) Externally expired -> approve returns error/expired with approval_decision=None;
        #     subsequent reject replays 200 (not false 409 claiming 'approve').
        aid_exp = dict(_parse_sse(client.post("/chat/graph/agent/stream", json={"query": "exp", "thread_id": "t-nr-exp"}).text))["approval_required"]["approval_id"]
        conn = sqlite3.connect(str(approval_path))
        try:
            conn.execute("UPDATE approvals SET expires_at=1.0 WHERE approval_id=?", (aid_exp,))
            conn.commit()
        finally:
            conn.close()
        r_exp_1 = client.post("/chat/graph/agent/resume", json={"thread_id": "t-nr-exp", "decision": "approve"})
        assert r_exp_1.status_code == 200
        b_exp_1 = r_exp_1.json()
        assert b_exp_1["status"] == "error" and b_exp_1["approval_status"] == "expired"
        assert b_exp_1["approval_decision"] is None and b_exp_1["error_code"] == "approval_expired"
        assert b_exp_1["idempotent_replay"] is False
        r_exp_2 = client.post("/chat/graph/agent/resume", json={"thread_id": "t-nr-exp", "decision": "reject"})
        assert r_exp_2.status_code == 200
        b_exp_2 = r_exp_2.json()
        assert b_exp_2["status"] == "error" and b_exp_2["approval_status"] == "expired"
        assert b_exp_2["approval_decision"] is None and b_exp_2["idempotent_replay"] is True

        # (b) Externally unknown -> reject returns approval_unknown with approval_decision=None;
        #     subsequent approve replays 200 (not false 409 claiming 'reject').
        aid_unk = dict(_parse_sse(client.post("/chat/graph/agent/stream", json={"query": "unk", "thread_id": "t-nr-unk"}).text))["approval_required"]["approval_id"]
        conn = sqlite3.connect(str(approval_path))
        try:
            conn.execute(
                "UPDATE approvals SET status='unknown', execution_state='unknown', error_code='reconciliation_required' WHERE approval_id=?",
                (aid_unk,),
            )
            conn.commit()
        finally:
            conn.close()
        r_unk_1 = client.post("/chat/graph/agent/resume", json={"thread_id": "t-nr-unk", "decision": "reject"})
        assert r_unk_1.status_code == 200
        b_unk_1 = r_unk_1.json()
        assert b_unk_1["status"] == "approval_unknown" and b_unk_1["approval_status"] == "unknown"
        assert b_unk_1["approval_decision"] is None and b_unk_1["error_code"] == "reconciliation_required"
        r_unk_2 = client.post("/chat/graph/agent/resume", json={"thread_id": "t-nr-unk", "decision": "approve"})
        assert r_unk_2.status_code == 200
        b_unk_2 = r_unk_2.json()
        assert b_unk_2["status"] == "approval_unknown" and b_unk_2["approval_decision"] is None
        assert b_unk_2["idempotent_replay"] is True

        # (c) Externally failed -> reject returns error/failed with approval_decision=None;
        #     subsequent approve replays 200 (not false 409 claiming 'reject').
        aid_fail = dict(_parse_sse(client.post("/chat/graph/agent/stream", json={"query": "fail", "thread_id": "t-nr-fail"}).text))["approval_required"]["approval_id"]
        conn = sqlite3.connect(str(approval_path))
        try:
            conn.execute(
                "UPDATE approvals SET status='failed', execution_state='not_started', error_code='precondition_failed' WHERE approval_id=?",
                (aid_fail,),
            )
            conn.commit()
        finally:
            conn.close()
        r_fail_1 = client.post("/chat/graph/agent/resume", json={"thread_id": "t-nr-fail", "decision": "reject"})
        assert r_fail_1.status_code == 200
        b_fail_1 = r_fail_1.json()
        assert b_fail_1["status"] == "error" and b_fail_1["approval_status"] == "failed"
        assert b_fail_1["approval_decision"] is None and b_fail_1["error_code"] == "precondition_failed"
        r_fail_2 = client.post("/chat/graph/agent/resume", json={"thread_id": "t-nr-fail", "decision": "approve"})
        assert r_fail_2.status_code == 200
        b_fail_2 = r_fail_2.json()
        assert b_fail_2["status"] == "error" and b_fail_2["approval_status"] == "failed"
        assert b_fail_2["approval_decision"] is None and b_fail_2["idempotent_replay"] is True
        assert provider.calls == []

    # 2. resolve_session_id has no colon-delimiter collision and bounds >256-char thread_id fallbacks.
    assert resolve_session_id("t1", "a:b", None, "c") != resolve_session_id("t2", "a", None, "b:c")
    long_sess = resolve_session_id("x" * 300, "local", None, None)
    assert long_sess.startswith("graph:") and len(long_sess) <= 64

    # 3. Standalone owner_id normalization, fail-fast validation, and resume guards (invalid decision, missing, crashed).
    llm_ws = _ScriptedLLM([lambda: _tool_stream([("s-ws", "send_email", _send_email_args(subject="WS"))])])
    deps_ws = ApprovalGraphDeps(llm_client_factory=lambda: llm_ws, approval_store_path=approval_path, mail_provider_factory=lambda: provider)
    with build_approval_graph(tmp_path / "cp_ws.sqlite3", deps=deps_ws) as rt:
        # Invalid operation_key / owner_id / thread_id fail fast before calling LLM.
        with pytest.raises(ValueError):
            list(rt.stream_start("q", thread_id="t-bad-op", operation_key="x" * 130))
        with pytest.raises(ValueError):
            list(rt.stream_start("q", thread_id="t-bad-nl", operation_key="bad\nkey"))
        with pytest.raises(ValueError):
            list(rt.stream_start("q", thread_id="   "))
        with pytest.raises(ValueError):
            list(rt.stream_start("q", thread_id="t-bad-owner", owner_id="   "))
        assert len(llm_ws.calls) == 0

        # Missing thread raises KeyError instead of entering node_plan.
        with pytest.raises(KeyError):
            rt.resume("nonexistent-thread", decision="approve")
        assert len(llm_ws.calls) == 0

        # Whitespace-padded owner_id normalizes cleanly without PermissionError.
        list(rt.stream_start("send", thread_id=" t-ws ", owner_id=" local ", operation_key="op-ws-clean"))
        snap_ws = rt.get_state("t-ws")
        assert snap_ws.next == ("human_review",)
        assert snap_ws.values["owner_id"] == "local"
        assert snap_ws.values["approval_id"]

        # Invalid decision raises ValueError WITHOUT bricking the pending checkpoint.
        with pytest.raises(ValueError):
            rt.resume("t-ws", decision="maybe")
        assert rt.get_state("t-ws").next == ("human_review",)
        res_ok = rt.resume("t-ws", decision="approve")
        assert res_ok["status"] == "completed" and res_ok["approval_status"] == "approved"
        assert len(provider.calls) == 1

    # 4. Outer RunContext cancel_event propagates across session rebinding in exec_safe_tools.
    cancel_ev = threading.Event()
    safe_ran: list[str] = []

    def _exec_and_cancel(name: str, args: dict):
        safe_ran.append(name)
        cancel_ev.set()
        return {"ok": True}

    llm_cancel = _ScriptedLLM([lambda: _tool_stream([("c1", "email_stats", {}), ("c2", "email_stats", {})])])
    deps_cancel = ApprovalGraphDeps(
        llm_client_factory=lambda: llm_cancel,
        tool_executor=_exec_and_cancel,
        approval_store_path=approval_path,
    )
    with build_approval_graph(tmp_path / "cp_cancel.sqlite3", deps=deps_cancel) as rt:
        with pytest.raises(RunCancelled):
            with use_run_context(
                RunContext(owner_id="local", session_id="outer-different-sess", deadline=time.monotonic() + 30, cancel_event=cancel_ev)
            ):
                list(rt.stream_start("stats", thread_id="t-cancel-prop", owner_id="local", operation_key="op-cancel-prop"))
        assert safe_ran == ["email_stats"]
        # Crashed non-interrupt checkpoint cannot be resumed via standalone runtime.resume().
        with pytest.raises(ValueError):
            rt.resume("t-cancel-prop", decision="approve")
        assert safe_ran == ["email_stats"]


# ── 7. Pre-Phase-3 Hardening: Linux st_ctime_ns / Cold-Start Safety & Approval Handoff Gap


def test_runtime_cache_survives_wal_checkpoint_ctime_mutation_and_concurrent_cold_start(monkeypatch, tmp_path):
    import os
    import threading
    import time
    import api.graph_routes as gr

    work_dir = tmp_path / "wal_ctime_safety"
    cp_path = work_dir / "cp.sqlite3"
    approval_path = work_dir / "approvals.sqlite3"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))
    monkeypatch.setattr(cfg, "WARMUP_ON_START", False)
    monkeypatch.setattr(cfg, "MAIL_SCHEDULER_ENABLED", False)
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(work_dir / "chroma"))

    close_graph_runtime()
    build_count = 0
    build_count_lock = threading.Lock()
    orig_build = gr.build_approval_graph

    def _counting_build(*args, **kwargs):
        nonlocal build_count
        with build_count_lock:
            build_count += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(gr, "build_approval_graph", _counting_build)

    llm = _ScriptedLLM([lambda: _text_stream(["ok"]) for _ in range(16)])
    deps = ApprovalGraphDeps(llm_client_factory=lambda: llm, approval_store_path=approval_path)

    with override_graph_deps(deps):
        build_count = 0
        # 1. Concurrent cold-start before cp.sqlite3 exists: all threads share 1 live runtime, 0 premature closes.
        barrier = threading.Barrier(8)
        cold_runtimes: list = []
        cold_errors: list[BaseException] = []
        cold_lock = threading.Lock()

        def _cold_worker(idx: int):
            try:
                barrier.wait(timeout=5.0)
                with gr._borrow_graph_runtime_ctx() as rt:
                    rt.conn.execute("SELECT 1").fetchone()
                    time.sleep(0.01)
                    assert rt._closed is False
                    with cold_lock:
                        cold_runtimes.append(rt)
            except BaseException as exc:
                with cold_lock:
                    cold_errors.append(exc)

        threads = [threading.Thread(target=_cold_worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        assert cold_errors == []
        assert len(cold_runtimes) == 8
        first_rt = cold_runtimes[0]
        assert all(rt is first_rt for rt in cold_runtimes)
        assert build_count == 1
        assert first_rt._closed is False and first_rt._refs == 0

        # 2. Simulate Linux st_ctime_ns / st_mtime_ns advancing on main DB write(2) & PRAGMA wal_checkpoint(TRUNCATE)
        #    while (st_dev, st_ino) remain identical -> same instance reused, 0 closed-DB errors under concurrency.
        real_os_stat = os.stat
        cp_resolved_norm = os.path.normcase(str(cp_path.resolve()))
        stat_lock = threading.Lock()
        fake_ctime_bump = [0]
        stat_mutated_hits = [0]

        class _CtimeMutatedStat:
            def __init__(self, st, bump: int):
                self._st = st
                self.st_dev = st.st_dev
                self.st_ino = st.st_ino
                self.st_ctime_ns = st.st_ctime_ns + bump
                self.st_mtime_ns = st.st_mtime_ns + bump

            def __getattr__(self, name: str):
                return getattr(self._st, name)

        def _linux_like_stat(target, *a, **kw):
            st = real_os_stat(target, *a, **kw)
            try:
                if os.path.normcase(os.path.abspath(os.fspath(target))) == cp_resolved_norm:
                    with stat_lock:
                        stat_mutated_hits[0] += 1
                        bump = fake_ctime_bump[0]
                    return _CtimeMutatedStat(st, bump)
            except Exception:
                pass
            return st

        monkeypatch.setattr(gr.os, "stat", _linux_like_stat)

        wal_errors: list[BaseException] = []
        seen_rts: list = []
        wal_barrier = threading.Barrier(6)

        def _concurrent_writer_and_getter(idx: int):
            try:
                wal_barrier.wait(timeout=5.0)
                for step in range(5):
                    with stat_lock:
                        fake_ctime_bump[0] += 1_000_000 * (idx + 1)
                    with gr._borrow_graph_runtime_ctx() as rt:
                        seen_rts.append(rt)
                        if idx == 0 and step == 2:
                            list(rt.stream_start("ping", thread_id=f"t-wal-{idx}-{step}"))
                            with rt.checkpointer.lock:
                                rt.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                            os.utime(cp_path, None)
                        else:
                            with rt.checkpointer.lock:
                                rt.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                        assert rt._closed is False
            except BaseException as exc:
                wal_errors.append(exc)

        w_threads = [threading.Thread(target=_concurrent_writer_and_getter, args=(i,)) for i in range(6)]
        for t in w_threads:
            t.start()
        for t in w_threads:
            t.join(timeout=10.0)
            assert not t.is_alive()

        assert wal_errors == []
        assert stat_mutated_hits[0] >= 30
        assert len(seen_rts) == 30
        assert all(rt is first_rt for rt in seen_rts)
        assert first_rt._closed is False
        assert build_count == 1

        # 3. Deferred close while an in-flight borrower holds first_rt: path rotation does NOT close active conn mid-flight.
        monkeypatch.setattr(gr.os, "stat", real_os_stat)
        with first_rt.borrow():
            assert first_rt._refs == 1
            cp_path_2 = work_dir / "cp_rotated.sqlite3"
            monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_path_2))
            second_rt = get_graph_runtime()
            assert second_rt is not first_rt
            # first_rt was evicted while borrowed -> _close_pending=True, but conn is still alive!
            assert first_rt._close_pending is True
            assert first_rt._closed is False
            assert first_rt.conn.execute("SELECT 1").fetchone()[0] == 1
        # Upon exiting borrow(), _refs hits 0 and underlying SQLite connection closes immediately.
        assert first_rt._refs == 0
        assert first_rt._closed is True

        close_graph_runtime()
        assert second_rt._closed is True

    # Windows NTFS handle verification: entire directory removes cleanly with 0 WinError 32.
    shutil.rmtree(work_dir)
    assert not work_dir.exists()


def test_prepare_approval_sse_disconnect_and_sigkill_gap_resume_safely_or_fail_closed_409(monkeypatch, tmp_path):
    import time
    from agents.approval_graph import is_pending_approval_handoff_gap, is_waiting_human_review
    from api.graph_routes import _active_streams
    work_dir = tmp_path / "handoff_gap"
    cp_path = work_dir / "cp.sqlite3"
    approval_path = work_dir / "approvals.sqlite3"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))
    monkeypatch.setattr(cfg, "MAIL_PROVIDER", "simulated")
    monkeypatch.setattr(cfg, "WARMUP_ON_START", False)
    monkeypatch.setattr(cfg, "MAIL_SCHEDULER_ENABLED", False)
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(work_dir / "chroma"))

    provider = _CountingProvider()
    llm = _ScriptedLLM(
        [
            lambda: _tool_stream([("s-disc", "send_email", _send_email_args(subject="Disconnect at tool_end"))]),
            lambda: _tool_stream([("s-kill", "send_email", _send_email_args(subject="SIGKILL gap"))]),
            lambda: _tool_stream([("s-standalone", "send_email", _send_email_args(subject="Standalone gap"))]),
            lambda: _tool_stream([("s-ib", "send_email", _send_email_args(subject="Interrupt before human_review"))]),
        ]
    )
    deps = ApprovalGraphDeps(
        llm_client_factory=lambda: llm,
        approval_store_path=approval_path,
        mail_provider_factory=lambda: provider,
    )

    with override_graph_deps(deps), TestClient(api.app) as client:
        # (a) Client disconnects immediately upon receiving prepare_approval's tool_end SSE frame
        #     (before approval_required / done are sent). Zero-LLM handoff drains to interrupt(), and /resume executes once.
        disc_status, disc_frames = _asgi_stream_until_disconnect(
            {"query": "发送审批邮件", "thread_id": "t-disc-tool-end"},
            lambda chunk, _all: "event: tool_end" in chunk and '"send_email"' in chunk,
        )
        assert disc_status == 200
        assert any("event: tool_end" in f for f in disc_frames)
        assert not any("event: approval_required" in f for f in disc_frames)

        # Wait explicitly for background producer thread to exit and verify it actually reached human_review interrupt().
        deadline = time.monotonic() + 3.0
        while len(_active_streams) > 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(_active_streams) == 0
        assert is_waiting_human_review(get_graph_runtime().get_state("t-disc-tool-end")) is True

        r_disc = client.post("/chat/graph/agent/resume", json={"thread_id": "t-disc-tool-end", "decision": "approve"})
        assert r_disc.status_code == 200, r_disc.text
        body_disc = r_disc.json()
        assert body_disc["status"] == "completed"
        assert body_disc["approval_status"] == "approved"
        assert body_disc["idempotent_replay"] is False
        assert len(provider.calls) == 1

        # Subsequent replay is strictly idempotent (idempotent_replay=True, 0 extra sends).
        r_disc_2 = client.post("/chat/graph/agent/resume", json={"thread_id": "t-disc-tool-end", "decision": "approve"})
        assert r_disc_2.status_code == 200
        assert r_disc_2.json()["idempotent_replay"] is True
        assert len(provider.calls) == 1

        # (b) Simulate SIGKILL / crash right between prepare_approval write and human_review interrupt():
        #     checkpoint sits at snap.next == (), status == 'running', approval_id non-empty, approval_status == 'pending'.
        rt = get_graph_runtime()
        raw_iter = rt.stream_start("发送第二封审批邮件", thread_id="t-sigkill-gap", owner_id="local")
        for mode, chunk in raw_iter:
            if mode == "updates" and isinstance(chunk, dict) and "prepare_approval" in chunk:
                raw_iter.close()
                break
        gap_snap = rt.get_state("t-sigkill-gap")
        assert gap_snap.next == ()
        assert gap_snap.values["status"] == "running"
        assert gap_snap.values["approval_id"]
        assert gap_snap.values["approval_status"] == "pending"
        assert is_pending_approval_handoff_gap(gap_snap) is True

        llm_calls_before = len(llm.calls)
        r_gap = client.post("/chat/graph/agent/resume", json={"thread_id": "t-sigkill-gap", "decision": "approve"})
        assert r_gap.status_code == 200, r_gap.text
        body_gap = r_gap.json()
        assert body_gap["status"] == "completed"
        assert body_gap["approval_status"] == "approved"
        assert body_gap["idempotent_replay"] is False
        assert len(provider.calls) == 2
        assert len(llm.calls) == llm_calls_before  # 0 extra LLM calls during recovery!

        # (b2) Standalone rt.resume() advances both nxt==() (prepare_approval) and nxt==("human_review",) handoff gaps.
        raw_iter_sa = rt.stream_start("发送第三封审批邮件", thread_id="t-standalone-gap", owner_id="local")
        for mode, chunk in raw_iter_sa:
            if mode == "updates" and isinstance(chunk, dict) and "prepare_approval" in chunk:
                raw_iter_sa.close()
                break
        sa_snap = rt.get_state("t-standalone-gap")
        assert is_pending_approval_handoff_gap(sa_snap) is True
        assert is_waiting_human_review(sa_snap) is False
        llm_calls_sa = len(llm.calls)
        out_sa = rt.resume("t-standalone-gap", decision="approve")
        assert out_sa["status"] == "completed"
        assert out_sa["approval_status"] == "approved"
        assert len(provider.calls) == 3
        assert len(llm.calls) == llm_calls_sa

        st_ib = rt.initial_state("发送第四封审批邮件", thread_id="t-ib-gap", owner_id="local")
        list(rt.graph.stream(st_ib, rt.config_for("t-ib-gap"), interrupt_before=["human_review"]))
        ib_snap = rt.get_state("t-ib-gap")
        assert ib_snap.next == ("human_review",)
        assert is_waiting_human_review(ib_snap) is False
        assert is_pending_approval_handoff_gap(ib_snap) is True
        out_ib = rt.resume("t-ib-gap", decision="approve")
        assert out_ib["status"] == "completed"
        assert out_ib["approval_status"] == "approved"
        assert len(provider.calls) == 4

        # (c) Fail-closed 409 on unrecoverable intermediate states (NEVER return false 200):
        #     Case c1: status='running' without pending approval (e.g., interrupted mid-plan).
        cfg_plan_dead = rt.config_for("t-running-no-approval")
        st_plan_dead = rt.initial_state("未完成回答", thread_id="t-running-no-approval", owner_id="local")
        rt.graph.update_state(cfg_plan_dead, st_plan_dead, as_node="finalize")
        assert rt.get_state("t-running-no-approval").next == ()
        assert rt.get_state("t-running-no-approval").values["status"] == "running"
        r_dead_1 = client.post("/chat/graph/agent/resume", json={"thread_id": "t-running-no-approval", "decision": "approve"})
        assert r_dead_1.status_code == 409

        #     Case c2: corrupted dead checkpoint with next==(), status='running', approval_id set, approval_status='pending',
        #     but NO pending prepare_approval writes to advance into human_review -> advance fails closed with 409!
        cfg_corrupt = rt.config_for("t-corrupt-pending")
        st_corrupt = rt.initial_state("损坏状态", thread_id="t-corrupt-pending", owner_id="local")
        st_corrupt.update(status="running", approval_id="aid-corrupt", approval_status="pending")
        rt.graph.update_state(cfg_corrupt, st_corrupt, as_node="finalize")
        assert rt.get_state("t-corrupt-pending").next == ()
        assert is_pending_approval_handoff_gap(rt.get_state("t-corrupt-pending")) is False
        r_dead_2 = client.post("/chat/graph/agent/resume", json={"thread_id": "t-corrupt-pending", "decision": "approve"})
        assert r_dead_2.status_code == 409
        assert len(provider.calls) == 4

    shutil.rmtree(work_dir)
    assert not work_dir.exists()


# ── 8. Pre-Phase-3 Audit Fixes: Error-Task Replay Guard, Refcount/GC & Close/Cache Races


def test_errored_human_review_never_replays_approve_on_reject_and_store_open_failure_fails_closed(monkeypatch, tmp_path):
    import agents.approval_graph as ag

    work_dir = tmp_path / "p0_1_errored_human_review"
    cp_path = work_dir / "cp.sqlite3"
    approval_path = work_dir / "approvals.sqlite3"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))
    monkeypatch.setattr(cfg, "MAIL_PROVIDER", "simulated")
    monkeypatch.setattr(cfg, "WARMUP_ON_START", False)
    monkeypatch.setattr(cfg, "MAIL_SCHEDULER_ENABLED", False)
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(work_dir / "chroma"))

    # Part A: Reproduce an errored human_review checkpoint after receiving Command(resume={"decision": "approve"})
    # that writes (__resume__, ...) and (__error__, ...) to SQLite writes. Subsequent reject via HTTP or rt.resume()
    # MUST NOT treat it as a handoff gap or replay the stale approve (provider 0 executions).
    provider = _CountingProvider()
    provider_should_fail = [True]

    def _flaky_provider_factory():
        if provider_should_fail[0]:
            raise RuntimeError("transient-provider-factory-failure")
        return provider

    llm_a = _ScriptedLLM([lambda: _tool_stream([("s-err", "send_email", _send_email_args(subject="Errored Review"))])])
    deps_a = ApprovalGraphDeps(
        llm_client_factory=lambda: llm_a,
        approval_store_path=approval_path,
        mail_provider_factory=_flaky_provider_factory,
    )
    orig_map = ag._map_persisted_outcome
    with override_graph_deps(deps_a), TestClient(api.app) as client:
        res_start = client.post("/chat/graph/agent/stream", json={"query": "发邮件", "thread_id": "t-hr-err"})
        assert res_start.status_code == 200
        assert "approval_required" in dict(_parse_sse(res_start.text))

        # Force an uncaught exception out of node_human_review during approve so LangGraph records (__error__, ...).
        monkeypatch.setattr(ag, "_map_persisted_outcome", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("uncaught-hr-boom")))
        rt = get_graph_runtime()
        with pytest.raises(RuntimeError, match="uncaught-hr-boom"):
            rt.resume("t-hr-err", decision="approve")
        monkeypatch.setattr(ag, "_map_persisted_outcome", orig_map)
        provider_should_fail[0] = False

        err_snap = rt.get_state("t-hr-err")
        assert any(getattr(t, "name", None) == "human_review" and getattr(t, "error", None) is not None for t in err_snap.tasks)
        channels = [r[0] for r in rt.conn.execute("SELECT channel FROM writes").fetchall()]
        assert "__error__" in channels and "__resume__" in channels
        assert ag.is_waiting_human_review(err_snap) is False
        assert ag.is_pending_approval_handoff_gap(err_snap) is False

        # Direct advance_pending_approval_handoff must refuse without calling graph.invoke(None, cfg).
        with pytest.raises(ValueError):
            rt.advance_pending_approval_handoff("t-hr-err")
        assert provider.calls == []

        # Standalone rt.resume(..., decision="reject") must raise ValueError and execute provider 0 times.
        with pytest.raises(ValueError):
            rt.resume("t-hr-err", decision="reject")
        assert provider.calls == []

        # HTTP /resume(decision="reject") must return 409 and execute provider 0 times.
        r_http_reject = client.post("/chat/graph/agent/resume", json={"thread_id": "t-hr-err", "decision": "reject"})
        assert r_http_reject.status_code == 409
        assert provider.calls == []

    # Part B: Defense-in-depth — ApprovalStore open failure inside _approval_store_ctx fails closed (never 500 or __error__).
    store_should_fail = [False]

    def _flaky_store_factory():
        if store_should_fail[0]:
            raise RuntimeError("sqlite-open-transient-failure")
        return ApprovalStore(path=approval_path)

    llm_b = _ScriptedLLM(
        [
            lambda: _tool_stream([("s-open-a", "send_email", _send_email_args(subject="Store Open Fail Approve"))]),
            lambda: _tool_stream([("s-open-r", "send_email", _send_email_args(subject="Store Open Fail Reject"))]),
        ]
    )
    deps_b = ApprovalGraphDeps(
        llm_client_factory=lambda: llm_b,
        approval_store_factory=_flaky_store_factory,
        approval_store_path=approval_path,
        mail_provider_factory=lambda: provider,
    )
    with override_graph_deps(deps_b), TestClient(api.app) as client:
        res_a = client.post("/chat/graph/agent/stream", json={"query": "发A", "thread_id": "t-store-fail-a"})
        assert res_a.status_code == 200 and "approval_required" in dict(_parse_sse(res_a.text))
        res_r = client.post("/chat/graph/agent/stream", json={"query": "发R", "thread_id": "t-store-fail-r"})
        assert res_r.status_code == 200 and "approval_required" in dict(_parse_sse(res_r.text))

        store_should_fail[0] = True
        r_a = client.post("/chat/graph/agent/resume", json={"thread_id": "t-store-fail-a", "decision": "approve"})
        assert r_a.status_code == 200, r_a.text
        body_a = r_a.json()
        assert body_a["status"] == "approval_unknown"
        assert body_a["approval_status"] == "unknown"
        assert body_a["error_code"] == "reconciliation_required"

        r_r = client.post("/chat/graph/agent/resume", json={"thread_id": "t-store-fail-r", "decision": "reject"})
        assert r_r.status_code == 200, r_r.text
        body_r = r_r.json()
        assert body_r["status"] == "error"
        assert body_r["approval_status"] == "unknown"
        assert body_r["error_code"] == "approval_store_unavailable"
        assert provider.calls == []

        rt_b = get_graph_runtime()
        for tid in ("t-store-fail-a", "t-store-fail-r"):
            snap_b = rt_b.get_state(tid)
            assert snap_b.next == ()
            assert not any(getattr(t, "error", None) is not None for t in snap_b.tasks)
            err_rows = rt_b.conn.execute(
                "SELECT channel FROM writes WHERE thread_id=? AND channel='__error__'", (tid,)
            ).fetchall()
            assert err_rows == []

    shutil.rmtree(work_dir)
    assert not work_dir.exists()


def test_stream_preflight_cancel_bad_timeout_and_gc_disconnect_preserve_refcount_safety(monkeypatch, tmp_path):
    import asyncio
    import gc
    import threading
    import time
    import weakref
    import api.graph_routes as gr
    from agents.approval_graph import is_waiting_human_review

    # Part A: CancelledError during await asyncio.to_thread(_preflight) leaks 0 refs and releases Windows handles.
    dir_cancel = tmp_path / "p0_2_cancel"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(dir_cancel / "cp.sqlite3"))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(dir_cancel / "approvals.sqlite3"))
    monkeypatch.setattr(cfg, "WARMUP_ON_START", False)
    monkeypatch.setattr(cfg, "MAIL_SCHEDULER_ENABLED", False)
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(dir_cancel / "chroma"))

    deps_cancel = ApprovalGraphDeps(
        llm_client_factory=lambda: _ScriptedLLM([lambda: _text_stream(["unused"])]),
        approval_store_path=dir_cancel / "approvals.sqlite3",
    )
    entered = threading.Event()
    release_preflight = threading.Event()
    preflight_completed = threading.Event()
    exited = threading.Event()
    orig_validate = gr._validate_stream_thread

    def _blocking_validate(runtime, thread_id, owner_id, *, check_busy):
        try:
            if check_busy:
                entered.set()
                assert release_preflight.wait(timeout=5.0)
            result = orig_validate(runtime, thread_id, owner_id, check_busy=check_busy)
            if check_busy:
                preflight_completed.set()
            return result
        finally:
            if check_busy:
                exited.set()

    with override_graph_deps(deps_cancel):
        rt_cancel = get_graph_runtime()
        monkeypatch.setattr(gr, "_validate_stream_thread", _blocking_validate)

        async def _cancel_during_preflight():
            body = json.dumps({"query": "hi", "thread_id": "t-cancel-pf"}).encode("utf-8")
            sent_req = False

            async def receive():
                nonlocal sent_req
                if not sent_req:
                    sent_req = True
                    return {"type": "http.request", "body": body, "more_body": False}
                await asyncio.sleep(5)
                return {"type": "http.disconnect"}

            async def send(_msg):
                pass

            scope = {
                "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
                "scheme": "http", "path": "/chat/graph/agent/stream", "raw_path": b"/chat/graph/agent/stream",
                "query_string": b"", "headers": [(b"content-type", b"application/json"), (b"host", b"127.0.0.1")],
                "client": ("127.0.0.1", 50001), "server": ("127.0.0.1", 8000),
            }
            task = asyncio.create_task(api.app(scope, receive, send))
            try:
                assert await asyncio.to_thread(entered.wait, 5.0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                release_preflight.set()
            finally:
                release_preflight.set()

        asyncio.run(_cancel_during_preflight())
        assert exited.wait(timeout=5.0)
        assert preflight_completed.is_set()
        deadline = time.monotonic() + 3.0
        while rt_cancel._refs != 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert rt_cancel._refs == 0
        close_graph_runtime()
        assert rt_cancel._closed is True and rt_cancel._closing_done is True

    monkeypatch.setattr(gr, "_validate_stream_thread", orig_validate)
    shutil.rmtree(dir_cancel)
    assert not dir_cancel.exists()

    # Part B: Invalid AGENT_RUN_TIMEOUT raising after _preflight() returns leaks 0 refs and releases Windows handles.
    dir_bad_to = tmp_path / "p0_2_bad_timeout"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(dir_bad_to / "cp.sqlite3"))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(dir_bad_to / "approvals.sqlite3"))
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(dir_bad_to / "chroma"))
    deps_bad_to = ApprovalGraphDeps(
        llm_client_factory=lambda: _ScriptedLLM([lambda: _text_stream(["unused"])]),
        approval_store_path=dir_bad_to / "approvals.sqlite3",
    )
    with override_graph_deps(deps_bad_to):
        rt_bad_to = get_graph_runtime()
        monkeypatch.setattr(cfg, "AGENT_RUN_TIMEOUT", "not-a-float")
        client_no_raise = TestClient(api.app, raise_server_exceptions=False)
        res_bad = client_no_raise.post("/chat/graph/agent/stream", json={"query": "hi", "thread_id": "t-bad-to"})
        assert res_bad.status_code == 500
        assert rt_bad_to._refs == 0
        close_graph_runtime()
        assert rt_bad_to._closed is True and rt_bad_to._closing_done is True

    monkeypatch.setattr(cfg, "AGENT_RUN_TIMEOUT", 120)
    shutil.rmtree(dir_bad_to)
    assert not dir_bad_to.exists()

    # Part C (P1-1): Client disconnects & GC collects StreamingResponse while producer is still running ->
    # rt._refs >= 1, active_streams == 1, close_graph_runtime(timeout=0) / cache rotation MUST NOT close rt.conn
    # until producer finishes cleanly with 0 ProgrammingError.
    dir_gc = tmp_path / "p1_1_gc_disconnect"
    cp_gc = dir_gc / "cp.sqlite3"
    approval_gc = dir_gc / "approvals.sqlite3"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_gc))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_gc))
    monkeypatch.setattr(cfg, "MAIL_PROVIDER", "simulated")
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(dir_gc / "chroma"))

    in_handoff = threading.Event()
    allow_handoff = threading.Event()

    def _gated_store_factory():
        in_handoff.set()
        assert allow_handoff.wait(timeout=5.0)
        return ApprovalStore(path=approval_gc)

    llm_gc = _ScriptedLLM([lambda: _tool_stream([("s-gc", "send_email", _send_email_args(subject="GC Disconnect"))])])
    deps_gc = ApprovalGraphDeps(
        llm_client_factory=lambda: llm_gc,
        approval_store_factory=_gated_store_factory,
        approval_store_path=approval_gc,
    )

    resp_refs: list[weakref.ref] = []
    orig_streaming_resp = gr.StreamingResponse

    def _tracking_streaming_response(*args, **kwargs):
        resp = orig_streaming_resp(*args, **kwargs)
        resp_refs.append(weakref.ref(resp))
        return resp

    monkeypatch.setattr(gr, "StreamingResponse", _tracking_streaming_response)

    with override_graph_deps(deps_gc):
        try:
            rt_gc = get_graph_runtime()
            status_code, frames = _asgi_stream_until_disconnect(
                {"query": "发邮件", "thread_id": "t-p1-gc"},
                lambda chunk, _all: "event: tool_end" in chunk and '"send_email"' in chunk,
            )
            assert status_code == 200
            assert any("event: tool_end" in f for f in frames)
            assert in_handoff.wait(timeout=5.0)

            # Force GC of StreamingResponse while producer is still blocked inside prepare_approval handoff.
            gc.collect()
            gc.collect()
            assert len(resp_refs) == 1 and resp_refs[0]() is None
            assert rt_gc._refs >= 1
            assert len(gr._active_streams) == 1

            # Concurrent close_graph_runtime(timeout=0) and cache rebuild must NOT close rt_gc.conn before producer exits!
            close_graph_runtime(timeout=0)
            rt_rotated = get_graph_runtime()
            assert rt_rotated is not rt_gc
            assert rt_gc._close_pending is True
            assert rt_gc._closed is False
            assert rt_gc.conn.execute("SELECT 1").fetchone()[0] == 1

            # Release producer: it completes prepare_approval + human_review interrupt writes to SQLite with 0 ProgrammingError.
            allow_handoff.set()
            deadline = time.monotonic() + 5.0
            while (len(gr._active_streams) > 0 or not rt_gc._closing_done) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(gr._active_streams) == 0
            assert rt_gc._refs == 0
            assert rt_gc._closed is True and rt_gc._closing_done is True

            # Verify producer's SQLite writes actually succeeded cleanly with no ProgrammingError!
            snap_gc = rt_rotated.get_state("t-p1-gc")
            assert is_waiting_human_review(snap_gc) is True
            close_graph_runtime()
            assert rt_rotated._closed is True and rt_rotated._closing_done is True
        finally:
            allow_handoff.set()

    monkeypatch.setattr(gr, "StreamingResponse", orig_streaming_resp)
    shutil.rmtree(dir_gc)
    assert not dir_gc.exists()


def test_deferred_close_waits_for_closing_done_and_respects_single_deadline(tmp_path):
    import threading
    import time

    work_dir = tmp_path / "p1_2_closing_done"
    rt = build_approval_graph(work_dir / "cp.sqlite3")
    orig_finalize = rt._finalize_conn_close
    in_finalize = threading.Event()
    allow_finalize = threading.Event()
    close_returned = threading.Event()

    def _gated_finalize():
        in_finalize.set()
        assert allow_finalize.wait(timeout=5.0)
        orig_finalize()

    rt._finalize_conn_close = _gated_finalize

    assert rt.try_borrow() is True
    t_closer = threading.Thread(target=lambda: (rt.close(defer_if_busy=True, wait_timeout=2.0), close_returned.set()))
    t_release: threading.Thread | None = None
    t_closer.start()
    try:
        deadline = time.monotonic() + 3.0
        while not rt._close_pending and time.monotonic() < deadline:
            time.sleep(0.005)
        assert rt._close_pending is True

        t_release = threading.Thread(target=rt.release)
        t_release.start()
        assert in_finalize.wait(timeout=3.0)

        # Last borrower set _closed=True and is mid-way through conn.close(); close(defer_if_busy=True, wait_timeout=2.0)
        # MUST still wait for _closing_done rather than returning prematurely!
        assert rt._closed is True
        assert rt._closing_done is False
        assert close_returned.wait(timeout=0.15) is False
    finally:
        allow_finalize.set()
        if t_release is not None:
            t_release.join(timeout=5.0)
        t_closer.join(timeout=5.0)
    assert close_returned.is_set() is True
    assert rt._closing_done is True

    # Single deadline check for defer_if_busy=False: total wait across _refs + _closing_done must NOT double-wait.
    work_dir2 = tmp_path / "p1_2_single_deadline"
    rt2 = build_approval_graph(work_dir2 / "cp.sqlite3")
    orig_finalize2 = rt2._finalize_conn_close
    in_finalize2 = threading.Event()
    allow_finalize2 = threading.Event()
    rel2_ready = threading.Event()

    def _gated_finalize2():
        in_finalize2.set()
        allow_finalize2.wait(timeout=5.0)
        orig_finalize2()

    rt2._finalize_conn_close = _gated_finalize2
    assert rt2.try_borrow() is True

    def _delayed_release():
        rel2_ready.set()
        wait_end = time.monotonic() + 3.0
        while not rt2._close_pending and time.monotonic() < wait_end:
            time.sleep(0.005)
        if rt2._close_pending:
            time.sleep(0.35)
        rt2.release()

    t_rel2 = threading.Thread(target=_delayed_release)
    t_rel2.start()
    try:
        assert rel2_ready.wait(timeout=3.0)
        t0 = time.monotonic()
        rt2.close(defer_if_busy=False, wait_timeout=0.5)
        elapsed = time.monotonic() - t0
        assert in_finalize2.is_set()
        assert elapsed < 0.70
    finally:
        allow_finalize2.set()
        t_rel2.join(timeout=5.0)
    assert rt2._closing_done is True

    shutil.rmtree(work_dir)
    shutil.rmtree(work_dir2)
    assert not work_dir.exists() and not work_dir2.exists()


@pytest.mark.parametrize("mode", ["close", "set_deps"])
def test_inflight_build_never_backfills_cache_after_close_or_set_graph_deps(monkeypatch, tmp_path, mode):
    import threading
    from fastapi import HTTPException
    import api.graph_routes as gr

    work_dir = tmp_path / f"p1_3_backfill_{mode}"
    cp_path = work_dir / "cp.sqlite3"
    approval_path = work_dir / "approvals.sqlite3"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(cp_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))
    close_graph_runtime()

    in_build = threading.Event()
    allow_finish = threading.Event()
    built_instances: list = []
    orig_build = gr.build_approval_graph

    def _paused_build(*args, **kwargs):
        rt = orig_build(*args, **kwargs)
        built_instances.append(rt)
        in_build.set()
        assert allow_finish.wait(timeout=5.0)
        return rt

    monkeypatch.setattr(gr, "build_approval_graph", _paused_build)
    errors: list[BaseException] = []

    def _caller():
        try:
            get_graph_runtime()
        except BaseException as exc:
            errors.append(exc)

    t_build: threading.Thread | None = None
    try:
        t_build = threading.Thread(target=_caller)
        t_build.start()
        assert in_build.wait(timeout=5.0)

        if mode == "close":
            gr.close_graph_runtime()
        else:
            gr.set_graph_deps(ApprovalGraphDeps(approval_store_path=work_dir / "approvals_new.sqlite3"))

        allow_finish.set()
        t_build.join(timeout=5.0)

        assert len(built_instances) == 1
        assert len(errors) == 1 and isinstance(errors[0], HTTPException) and errors[0].status_code == 503
        assert gr._runtime_cache is None
        assert built_instances[0]._closed is True
        assert built_instances[0]._closing_done is True
    finally:
        allow_finish.set()
        if t_build is not None:
            t_build.join(timeout=5.0)
        monkeypatch.setattr(gr, "build_approval_graph", orig_build)
        gr.set_graph_deps(None)
        gr.close_graph_runtime()

    shutil.rmtree(work_dir)
    assert not work_dir.exists()


def test_stopped_producer_never_resurrects_cache_or_poisons_thread_across_close_set_deps_and_early_disconnect(monkeypatch, tmp_path):
    import asyncio
    import threading
    import time
    import api.graph_routes as gr
    from agents.runtime import RunCancelled

    orig_thread_cls = gr.threading.Thread
    orig_validate = gr._validate_stream_thread
    orig_stop = gr.stop_active_graph_streams
    orig_build = gr.build_approval_graph

    def _make_paused_thread_cls(started_ev: threading.Event, allow_ev: threading.Event):
        class _PausedProducerThread(orig_thread_cls):
            def __init__(self, *args, **kwargs):
                if kwargs.get("name") == "graph-agent-sse" and callable(kwargs.get("target")):
                    real_target = kwargs["target"]

                    def _wrapped_target(*t_args, **t_kwargs):
                        started_ev.set()
                        allow_ev.wait(timeout=5.0)
                        return real_target(*t_args, **t_kwargs)

                    kwargs = {**kwargs, "target": _wrapped_target}
                super().__init__(*args, **kwargs)

        return _PausedProducerThread

    def _run_asgi_stream(payload: dict, disconnect_trigger: threading.Event | None = None) -> tuple[int, list[str]]:
        async def _drive() -> tuple[int, list[str]]:
            raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            request_sent = False
            status_code = 0
            frames: list[str] = []

            async def receive():
                nonlocal request_sent
                if not request_sent:
                    request_sent = True
                    return {"type": "http.request", "body": raw_body, "more_body": False}
                if disconnect_trigger is not None:
                    await asyncio.to_thread(disconnect_trigger.wait, 5.0)
                else:
                    await asyncio.sleep(5.0)
                return {"type": "http.disconnect"}

            async def send(message):
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = int(message["status"])
                elif message["type"] == "http.response.body":
                    chunk = (message.get("body") or b"").decode("utf-8")
                    if chunk:
                        frames.append(chunk)

            scope = {
                "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
                "scheme": "http", "path": "/chat/graph/agent/stream", "raw_path": b"/chat/graph/agent/stream",
                "query_string": b"", "headers": [(b"content-type", b"application/json"), (b"host", b"127.0.0.1")],
                "client": ("127.0.0.1", 50002), "server": ("127.0.0.1", 8000),
            }
            try:
                await api.app(scope, receive, send)
            finally:
                if disconnect_trigger is not None:
                    disconnect_trigger.set()
            return status_code, frames

        return asyncio.run(_drive())

    monkeypatch.setattr(cfg, "MAIL_PROVIDER", "simulated")
    monkeypatch.setattr(cfg, "WARMUP_ON_START", False)
    monkeypatch.setattr(cfg, "MAIL_SCHEDULER_ENABLED", False)

    # (a) override_graph_deps exit / set_graph_deps() triggered after worker.start() before producer enters borrow;
    #     even if producer races into the window before stop_active_graph_streams sets stopped and rebuilds cache,
    #     set_graph_deps() evicts & closes the rebuilt runtime cleanly and producer stops before stream_start().
    dir_a = tmp_path / "p1_prod_set_deps"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(dir_a / "cp.sqlite3"))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(dir_a / "approvals.sqlite3"))
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(dir_a / "chroma"))
    llm_a = _ScriptedLLM([lambda: _text_stream(["never-called-a"])])
    deps_a = ApprovalGraphDeps(llm_client_factory=lambda: llm_a, approval_store_path=dir_a / "approvals.sqlite3")

    worker_started_a = threading.Event()
    allow_producer_a = threading.Event()
    rebuilt_in_window_a = threading.Event()
    allow_validate_a = threading.Event()
    req_errors_a: list[BaseException] = []
    t_req_a: threading.Thread | None = None

    def _hook_validate_a(runtime, thread_id, owner_id, *, check_busy):
        result = orig_validate(runtime, thread_id, owner_id, check_busy=check_busy)
        if not check_busy:
            rebuilt_in_window_a.set()
            allow_validate_a.wait(timeout=5.0)
        return result

    def _hook_stop_a(timeout: float = 5.0):
        if worker_started_a.is_set() and not allow_producer_a.is_set():
            assert gr._runtime_cache is None
            allow_producer_a.set()
            assert rebuilt_in_window_a.wait(timeout=5.0)
            assert gr._runtime_cache is not None
            with gr._active_streams_lock:
                stop_evs = [ev for ev, _ in gr._active_streams]

            def _unblock_after_stop():
                end = time.monotonic() + 5.0
                while not all(ev.is_set() for ev in stop_evs) and time.monotonic() < end:
                    time.sleep(0.005)
                allow_validate_a.set()

            orig_thread_cls(target=_unblock_after_stop, daemon=True).start()
        return orig_stop(timeout=timeout)

    try:
        monkeypatch.setattr(gr.threading, "Thread", _make_paused_thread_cls(worker_started_a, allow_producer_a))
        monkeypatch.setattr(gr, "_validate_stream_thread", _hook_validate_a)
        monkeypatch.setattr(gr, "stop_active_graph_streams", _hook_stop_a)

        with override_graph_deps(deps_a):
            def _run_a():
                try:
                    _run_asgi_stream({"query": "hi-a", "thread_id": "t-race-set-deps"})
                except BaseException as exc:
                    req_errors_a.append(exc)

            t_req_a = orig_thread_cls(target=_run_a, daemon=True)
            t_req_a.start()
            assert worker_started_a.wait(timeout=5.0)

        t_req_a.join(timeout=5.0)
        assert not t_req_a.is_alive()
        assert req_errors_a == []
        assert rebuilt_in_window_a.is_set()
        assert gr._runtime_cache is None
        assert len(gr._active_streams) == 0
        assert llm_a.calls == []
    finally:
        allow_producer_a.set()
        allow_validate_a.set()
        monkeypatch.setattr(gr.threading, "Thread", orig_thread_cls)
        monkeypatch.setattr(gr, "_validate_stream_thread", orig_validate)
        monkeypatch.setattr(gr, "stop_active_graph_streams", orig_stop)
        if t_req_a is not None:
            t_req_a.join(timeout=5.0)
        gr.set_graph_deps(None)
        gr.close_graph_runtime()

    shutil.rmtree(dir_a)
    assert not dir_a.exists()

    # (b) close_graph_runtime(timeout=0) triggered after worker.start() before producer enters borrow,
    #     plus cancel_event firing mid-build with unchanged _deps_version -> _runtime_cache stays None, 0 WinError 32.
    dir_b = tmp_path / "p1_prod_close_zero"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(dir_b / "cp.sqlite3"))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(dir_b / "approvals.sqlite3"))
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(dir_b / "chroma"))
    llm_b = _ScriptedLLM([lambda: _text_stream(["never-called-b"])])
    deps_b = ApprovalGraphDeps(llm_client_factory=lambda: llm_b, approval_store_path=dir_b / "approvals.sqlite3")

    worker_started_b = threading.Event()
    allow_producer_b = threading.Event()
    after_close_b = [False]
    builds_after_close_b = [0]
    req_errors_b: list[BaseException] = []
    t_req_b: threading.Thread | None = None

    def _counting_build_b(*args, **kwargs):
        if after_close_b[0]:
            builds_after_close_b[0] += 1
        return orig_build(*args, **kwargs)

    try:
        monkeypatch.setattr(gr.threading, "Thread", _make_paused_thread_cls(worker_started_b, allow_producer_b))
        monkeypatch.setattr(gr, "build_approval_graph", _counting_build_b)

        with override_graph_deps(deps_b):
            def _run_b():
                try:
                    _run_asgi_stream({"query": "hi-b", "thread_id": "t-race-close-zero"})
                except BaseException as exc:
                    req_errors_b.append(exc)

            t_req_b = orig_thread_cls(target=_run_b, daemon=True)
            t_req_b.start()
            assert worker_started_b.wait(timeout=5.0)

            gr.close_graph_runtime(timeout=0)
            assert gr._runtime_cache is None
            after_close_b[0] = True
            allow_producer_b.set()

            t_req_b.join(timeout=5.0)
            assert not t_req_b.is_alive()
            deadline_b = time.monotonic() + 5.0
            while len(gr._active_streams) > 0 and time.monotonic() < deadline_b:
                time.sleep(0.01)
            assert req_errors_b == []
            assert len(gr._active_streams) == 0
            assert gr._runtime_cache is None
            assert builds_after_close_b[0] == 0
            assert llm_b.calls == []

            # Also verify _borrow_graph_runtime_ctx(cancel_event=...) pre-build and mid-build (unchanged _deps_version).
            pre_cancel = threading.Event()
            pre_cancel.set()
            with pytest.raises(RunCancelled):
                with gr._borrow_graph_runtime_ctx(cancel_event=pre_cancel):
                    pass
            assert gr._runtime_cache is None
            assert builds_after_close_b[0] == 0

            mid_cancel = threading.Event()
            in_mid_build = threading.Event()
            allow_mid_build = threading.Event()
            mid_built: list = []

            def _mid_build_b(*args, **kwargs):
                rt_mid = orig_build(*args, **kwargs)
                mid_built.append(rt_mid)
                in_mid_build.set()
                assert allow_mid_build.wait(timeout=5.0)
                return rt_mid

            monkeypatch.setattr(gr, "build_approval_graph", _mid_build_b)
            mid_errors: list[BaseException] = []

            def _mid_borrower():
                try:
                    with gr._borrow_graph_runtime_ctx(cancel_event=mid_cancel):
                        pass
                except BaseException as exc:
                    mid_errors.append(exc)

            t_mid = orig_thread_cls(target=_mid_borrower, daemon=True)
            t_mid.start()
            try:
                assert in_mid_build.wait(timeout=5.0)
                mid_cancel.set()
                allow_mid_build.set()
                t_mid.join(timeout=5.0)
                assert not t_mid.is_alive()
                assert len(mid_built) == 1
                assert len(mid_errors) == 1 and isinstance(mid_errors[0], RunCancelled)
                assert gr._runtime_cache is None
                assert mid_built[0]._closed is True and mid_built[0]._closing_done is True
            finally:
                allow_mid_build.set()
                t_mid.join(timeout=5.0)
    finally:
        allow_producer_b.set()
        monkeypatch.setattr(gr.threading, "Thread", orig_thread_cls)
        monkeypatch.setattr(gr, "build_approval_graph", orig_build)
        if t_req_b is not None:
            t_req_b.join(timeout=5.0)
        gr.set_graph_deps(None)
        gr.close_graph_runtime()

    shutil.rmtree(dir_b)
    assert not dir_b.exists()

    # (c) Client immediate disconnect after worker.start() (before borrow AND after _validate_stream_thread before
    #     stream_start) never resurrects cache or writes status='running' to poison thread_id; same thread_id retries cleanly.
    dir_c = tmp_path / "p1_prod_early_disc"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(dir_c / "cp.sqlite3"))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(dir_c / "approvals.sqlite3"))
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(dir_c / "chroma"))
    llm_c = _ScriptedLLM([lambda: _text_stream(["retried-ok"])])
    deps_c = ApprovalGraphDeps(llm_client_factory=lambda: llm_c, approval_store_path=dir_c / "approvals.sqlite3")

    worker_started_c1 = threading.Event()
    allow_producer_c1 = threading.Event()
    disconnect_c1 = threading.Event()
    in_validate_c2 = threading.Event()
    allow_validate_c2 = threading.Event()
    disconnect_c2 = threading.Event()
    t_req_c1: threading.Thread | None = None
    t_req_c2: threading.Thread | None = None

    def _hook_validate_c2(runtime, thread_id, owner_id, *, check_busy):
        result = orig_validate(runtime, thread_id, owner_id, check_busy=check_busy)
        if not check_busy:
            in_validate_c2.set()
            allow_validate_c2.wait(timeout=5.0)
        return result

    try:
        with override_graph_deps(deps_c):
            # (c1) Disconnect right after worker.start(), before producer enters _borrow_graph_runtime_ctx.
            monkeypatch.setattr(gr.threading, "Thread", _make_paused_thread_cls(worker_started_c1, allow_producer_c1))
            req_errors_c1: list[BaseException] = []

            def _run_c1():
                try:
                    _run_asgi_stream({"query": "early-1", "thread_id": "t-early-disc"}, disconnect_trigger=disconnect_c1)
                except BaseException as exc:
                    req_errors_c1.append(exc)

            t_req_c1 = orig_thread_cls(target=_run_c1, daemon=True)
            t_req_c1.start()
            assert worker_started_c1.wait(timeout=5.0)
            disconnect_c1.set()
            t_req_c1.join(timeout=5.0)
            assert not t_req_c1.is_alive()
            assert req_errors_c1 == []

            # Evict the preflight cache entry without touching active streams, then wake stopped producer:
            # producer must NOT resurrect _runtime_cache or touch SQLite.
            with gr._runtime_lock:
                preflight_cached = gr._runtime_cache
                gr._runtime_cache = None
            if preflight_cached is not None:
                preflight_cached[1].close(defer_if_busy=True, wait_timeout=2.0)

            allow_producer_c1.set()
            deadline_c1 = time.monotonic() + 5.0
            while len(gr._active_streams) > 0 and time.monotonic() < deadline_c1:
                time.sleep(0.01)
            assert len(gr._active_streams) == 0
            assert gr._runtime_cache is None
            assert llm_c.calls == []
            monkeypatch.setattr(gr.threading, "Thread", orig_thread_cls)

            # (c2) Disconnect after producer borrowed runtime & validated thread, right before runtime.stream_start().
            monkeypatch.setattr(gr, "_validate_stream_thread", _hook_validate_c2)
            req_errors_c2: list[BaseException] = []

            def _run_c2():
                try:
                    _run_asgi_stream({"query": "early-2", "thread_id": "t-early-disc"}, disconnect_trigger=disconnect_c2)
                except BaseException as exc:
                    req_errors_c2.append(exc)

            t_req_c2 = orig_thread_cls(target=_run_c2, daemon=True)
            t_req_c2.start()
            assert in_validate_c2.wait(timeout=5.0)
            disconnect_c2.set()
            t_req_c2.join(timeout=5.0)
            assert not t_req_c2.is_alive()
            assert req_errors_c2 == []

            allow_validate_c2.set()
            deadline_c2 = time.monotonic() + 5.0
            while len(gr._active_streams) > 0 and time.monotonic() < deadline_c2:
                time.sleep(0.01)
            monkeypatch.setattr(gr, "_validate_stream_thread", orig_validate)
            assert len(gr._active_streams) == 0
            assert llm_c.calls == []
            snap_before_retry = get_graph_runtime().get_state("t-early-disc")
            assert not (getattr(snap_before_retry, "values", None) or {})

            # (c3) Retrying the exact same thread_id succeeds cleanly (not poisoned with status='running' -> 409).
            with TestClient(api.app) as client:
                res_retry = client.post("/chat/graph/agent/stream", json={"query": "retry-ok", "thread_id": "t-early-disc"})
                assert res_retry.status_code == 200, res_retry.text
                events_retry = dict(_parse_sse(res_retry.text))
                assert events_retry["done"]["status"] == "completed"
                assert events_retry["done"]["answer"] == "retried-ok"
                assert len(llm_c.calls) == 1

        assert gr._runtime_cache is None
    finally:
        allow_producer_c1.set()
        disconnect_c1.set()
        allow_validate_c2.set()
        disconnect_c2.set()
        monkeypatch.setattr(gr.threading, "Thread", orig_thread_cls)
        monkeypatch.setattr(gr, "_validate_stream_thread", orig_validate)
        if t_req_c1 is not None:
            t_req_c1.join(timeout=5.0)
        if t_req_c2 is not None:
            t_req_c2.join(timeout=5.0)
        gr.set_graph_deps(None)
        gr.close_graph_runtime()

    shutil.rmtree(dir_c)
    assert not dir_c.exists()


def test_sse_external_run_cancelled_emits_terminal_error_and_done_frames(monkeypatch, tmp_path):
    from agents.runtime import RunCancelled

    work_dir = tmp_path / "ext_run_cancelled"
    monkeypatch.setattr(cfg, "GRAPH_CHECKPOINT_PATH", str(work_dir / "cp.sqlite3"))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(work_dir / "approvals.sqlite3"))
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(work_dir / "chroma"))
    monkeypatch.setattr(cfg, "WARMUP_ON_START", False)
    monkeypatch.setattr(cfg, "MAIL_SCHEDULER_ENABLED", False)

    def _raise_external_cancel(**kwargs):
        raise RunCancelled("external-cancel-internal-secret")

    deps = ApprovalGraphDeps(
        llm_client_factory=lambda: NS(chat=NS(completions=NS(create=_raise_external_cancel))),
        approval_store_path=work_dir / "approvals.sqlite3",
    )

    with override_graph_deps(deps), TestClient(api.app) as client:
        res = client.post("/chat/graph/agent/stream", json={"query": "查邮件", "thread_id": "t-ext-cancel"})
        assert res.status_code == 200
        assert "external-cancel-internal-secret" not in res.text
        events = _parse_sse(res.text)
        assert [name for name, _ in events] == ["error", "done"]
        ev_map = dict(events)
        assert ev_map["error"]["thread_id"] == "t-ext-cancel"
        assert ev_map["error"]["error_code"] == "RunCancelled"
        assert ev_map["error"]["error"] == "Task cancelled; inspect completed steps before continuing"
        assert ev_map["done"]["status"] == "error"
        assert ev_map["done"]["interrupted"] is False
        assert ev_map["done"]["error_code"] == "RunCancelled"

    shutil.rmtree(work_dir)
    assert not work_dir.exists()




