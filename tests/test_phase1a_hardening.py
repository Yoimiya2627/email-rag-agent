"""Phase 1A regression tests: CWE-22 path confinement, runtime/SSE fixes, SQLite handles, and silent logic bugs."""
from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import agents.agent_loop as loop_mod
import api.main as api
import config.settings as cfg
from agents.evalops import classify_eval_record
from agents.runtime import RunCancelled, RunContext, use_run_context
from agents.tracing import load_events
from api.sessions import SessionStore
from core import index_manifest
from core.evidence import source_coverage
from core.jobs import JobConflict, JobManager, JobStore
from core.json_stream import iter_email_records
from core.retriever import hybrid_search
from core.storage_paths import IndexDataPathError, resolve_index_data_path
from core.tool_results import ToolResultUnavailable
from models.schemas import AgentRequest


# ── 1. CWE-22 Path Sandbox & Pre-Resolve Windows Guards ──────────────────────


@pytest.mark.parametrize(
    "unsafe_raw",
    [
        r"\\127.0.0.1\c$\Windows\win.ini",
        r"\\server\share\emails.json",
        "//server/share/emails.json",
        r"\/127.0.0.1/share/emails.json",
        r"/\127.0.0.1\share\emails.json",
        r"\/?\C:\Windows\System32\drivers\etc\hosts",
        r"/\.\PhysicalDrive0",
        r"\\?\C:\Windows\System32\drivers\etc\hosts",
        r"\\.\NUL",
        "C:emails.json",
        r"D:..\secret.json",
        "C:",
        "~/emails.json",
        "data/CON.json",
        "data/nul.txt.json",
        "data/COM1.json",
        "data/emails.json:$DATA",
        "data/bad\x00.json",
        "",
        "   ",
    ],
)
def test_resolve_index_data_path_blocks_unc_and_drive_relative_before_resolve(monkeypatch, tmp_path, unsafe_raw):
    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setattr(cfg, "BASE_DIR", tmp_path)
    monkeypatch.setattr(cfg, "EMAIL_DATA_PATH", str(data_root / "emails.json"))

    def forbid_resolve(self, *args, **kwargs):
        raise AssertionError(f"Path.resolve() must not run on unsafe input {unsafe_raw!r}")

    monkeypatch.setattr(Path, "resolve", forbid_resolve)

    with pytest.raises(IndexDataPathError):
        resolve_index_data_path(unsafe_raw, allowed_roots=[data_root])

    if not unsafe_raw.startswith("~"):
        with pytest.raises(IndexDataPathError):
            next(iter_email_records(unsafe_raw))


def test_resolve_index_data_path_confines_to_allowed_roots_and_blocks_internal_stores(monkeypatch, tmp_path):
    base = tmp_path / "repo"
    data_dir = base / "data"
    sessions_dir = data_dir / "sessions"
    approvals_dir = data_dir / "approvals"
    outside_dir = tmp_path / "outside"
    for d in (data_dir, sessions_dir, approvals_dir, outside_dir):
        d.mkdir(parents=True, exist_ok=True)

    valid_file = data_dir / "corpus.json"
    valid_file.write_text('[{"id":"1","subject":"s","sender":"a@b.c","date":"2026-01-01","body":"ok"}]', encoding="utf-8")
    outside_file = outside_dir / "secret.json"
    outside_file.write_text("[]", encoding="utf-8")
    approval_file = approvals_dir / "pending_actions.json"
    approval_file.write_text("{}", encoding="utf-8")
    non_json = data_dir / "notes.txt"
    non_json.write_text("secret", encoding="utf-8")

    monkeypatch.setattr(cfg, "BASE_DIR", base)
    monkeypatch.setattr(cfg, "EMAIL_DATA_PATH", str(data_dir / "emails.json"))
    monkeypatch.setattr(cfg, "GMAIL_SYNC_OUTPUT_PATH", str(data_dir / "real_emails" / "gmail.json"))
    monkeypatch.setattr(cfg, "IMAP_DATA_ROOT", str(data_dir / "real_emails" / "imap"))
    monkeypatch.setattr(cfg, "SESSION_STORE_PATH", str(sessions_dir / "sessions.sqlite3"))
    monkeypatch.setattr(cfg, "TOOL_RESULT_STORE_PATH", str(sessions_dir / "tool_results.sqlite3"))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_file))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(data_dir / "jobs" / "jobs.sqlite3"))
    monkeypatch.setattr(cfg, "MAIL_ACCOUNTS_PATH", str(data_dir / "mail_sync" / "accounts.sqlite3"))
    monkeypatch.setattr(cfg, "MAIL_SCHEDULE_PATH", str(data_dir / "mail_sync" / "mail-schedules.sqlite3"))
    monkeypatch.setattr(cfg, "GMAIL_SYNC_STATE_PATH", str(data_dir / "mail_sync" / "gmail_sync_state.json"))
    monkeypatch.setattr(cfg, "MCP_AUDIT_LOG_PATH", str(data_dir / "audit" / "mcp_audit.jsonl"))
    monkeypatch.setattr(cfg, "MCP_SERVER_AUDIT_LOG_PATH", str(data_dir / "audit" / "mcp_server.jsonl"))
    monkeypatch.setattr(cfg, "AGENT_TRACE_LOG_PATH", str(data_dir / "traces" / "agent_traces.jsonl"))

    assert resolve_index_data_path("data/corpus.json", must_exist=True) == valid_file.resolve()

    for rejected in (
        str(outside_file),
        str(outside_dir / "nonexistent.json"),
        "../outside/secret.json",
        "data/../.env.json",
        str(approval_file),
        str(non_json),
        str(data_dir),
        "data/missing_inside_root.json",
    ):
        with pytest.raises(IndexDataPathError):
            resolve_index_data_path(rejected, must_exist=True)

    link_path = data_dir / "escape_link.json"
    try:
        link_path.symlink_to(outside_file)
    except OSError:
        link_path = None
    if link_path is not None:
        with pytest.raises(IndexDataPathError):
            resolve_index_data_path(str(link_path), must_exist=True)

    # Credential JSON files or Chroma dir mounted inside data/ must also be blocked.
    cred_in_data = data_dir / "gmail_token.json"
    cred_in_data.write_text('{"refresh_token":"secret"}', encoding="utf-8")
    monkeypatch.setattr(cfg, "GMAIL_TOKEN_PATH", str(cred_in_data))
    with pytest.raises(IndexDataPathError):
        resolve_index_data_path("data/gmail_token.json", must_exist=True)

    # Mixed drive-letter casing on Windows (if drive exists) must resolve cleanly for valid files.
    valid_str = str(valid_file.resolve())
    if len(valid_str) >= 3 and valid_str[0].isalpha() and valid_str[1] == ":":
        toggled_drive = valid_str[0].swapcase() + valid_str[1:]
        assert resolve_index_data_path(toggled_drive, must_exist=True) == valid_file.resolve()


def test_index_endpoints_eliminate_404_vs_409_existence_oracle(monkeypatch, tmp_path):
    base = tmp_path / "app"
    data_dir = base / "data"
    outside_dir = tmp_path / "host"
    data_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)

    existing_outside = outside_dir / "exists.json"
    existing_outside.write_text("not-an-array", encoding="utf-8")
    missing_outside = outside_dir / "does_not_exist.json"
    missing_inside = data_dir / "missing.json"

    monkeypatch.setattr(cfg, "BASE_DIR", base)
    monkeypatch.setattr(cfg, "EMAIL_DATA_PATH", str(data_dir / "emails.json"))
    monkeypatch.setattr(cfg, "GMAIL_SYNC_OUTPUT_PATH", str(data_dir / "real_emails" / "gmail.json"))
    monkeypatch.setattr(cfg, "IMAP_DATA_ROOT", str(data_dir / "real_emails" / "imap"))

    client = TestClient(api.app)
    probes = [
        str(existing_outside),
        str(missing_outside),
        str(missing_inside),
        str(data_dir),
        r"\\127.0.0.1\share\probe.json",
        r"\/127.0.0.1/share/probe.json",
        "C:relative_probe.json",
    ]
    for endpoint in ("/index", "/jobs/index"):
        responses = [client.post(endpoint, json={"data_path": p}) for p in probes]
        statuses = {r.status_code for r in responses}
        details = {r.json().get("detail") for r in responses}
        assert statuses == {409}, f"{endpoint} leaked status codes {statuses}"
        assert len(details) == 1, f"{endpoint} leaked distinct error details {details}"


# ── 2. Runtime State Machine & SSE Fixes ─────────────────────────────────────


def test_background_agent_job_preserves_unrecoverable_reference_error_code(monkeypatch, tmp_path):
    sessions = SessionStore(path=tmp_path / "sessions.sqlite3")
    job_store = JobStore(tmp_path / "jobs.sqlite3")
    monkeypatch.setattr(api, "sessions", sessions)

    def fail_loop(*args, **kwargs):
        raise ToolResultUnavailable("checkpoint_reference_requires_restart")

    manager = JobManager(job_store, api._run_background_job, max_workers=1)
    monkeypatch.setattr(api, "_jobs", manager)
    try:
        with patch("agents.agent_loop.run_agent_loop", side_effect=fail_loop):
            submitted = manager.submit("local", "agent", {"query": "查预算", "session_id": "s-ref"})
            assert manager.wait_idle(5)
        finished = job_store.get("local", submitted["id"])
        assert finished["status"] == "failed"
        assert finished["error_code"] == "checkpoint_reference_requires_restart"
        assert finished["resumable"] is False
        assert finished["resume_block_reason"] == "checkpoint_reference_requires_restart"

        # Pretend checkpoint was safe in DB to verify error_code gate blocks resume with 409.
        with job_store._db() as db:
            db.execute("UPDATE jobs SET checkpoint=? WHERE id=?", ('{"safe": true}', submitted["id"]))
        with pytest.raises(JobConflict, match="no reliable reference time"):
            manager.resume("local", submitted["id"])
        res = TestClient(api.app).post(f"/jobs/{submitted['id']}/resume")
        assert res.status_code == 409
    finally:
        manager.stop()
        manager.wait_idle(2)
        job_store.close()
        sessions.repository.close()


def test_agent_loop_finally_ignores_job_conflict_and_records_agent_end_trace(monkeypatch, tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    monkeypatch.setattr(cfg, "ENABLE_AGENT_TRACE", True)
    monkeypatch.setattr(cfg, "AGENT_TRACE_LOG_PATH", str(trace_path))

    checkpoint_calls = 0

    def conflicting_checkpoint(_payload):
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        if checkpoint_calls >= 2:
            raise JobConflict("Job no longer owns its checkpoint")

    def cancel_on_llm(**_kwargs):
        raise RunCancelled("cancelled during planning")

    fake_client = NS(chat=NS(completions=NS(create=cancel_on_llm)))
    monkeypatch.setattr(loop_mod, "_get_client", lambda: fake_client)

    ctx = RunContext(owner_id="local", session_id="s-cancel", checkpoint_callback=conflicting_checkpoint)
    with use_run_context(ctx):
        resp = loop_mod.run_agent_loop(AgentRequest(query="请帮我检索上周合同邮件", session_id="s-cancel"))

    assert resp.metadata["status"] == "cancelled"
    assert checkpoint_calls >= 2
    events = load_events(trace_path)
    end_events = [e for e in events if e.get("event") == "agent_end"]
    assert len(end_events) == 1
    assert end_events[0]["status"] == "cancelled"


def test_chat_stream_sets_x_accel_buffering_and_omits_connection_keep_alive(monkeypatch, tmp_path):
    sessions = SessionStore(path=tmp_path / "sessions.sqlite3")
    monkeypatch.setattr(api, "sessions", sessions)
    monkeypatch.setattr(cfg, "TOOL_RESULT_STORE_PATH", str(tmp_path / "tool_results.sqlite3"))
    try:
        res = TestClient(api.app).post("/chat/stream", json={"query": "你好"})
        assert res.status_code == 200
        lower_headers = {k.lower(): v for k, v in res.headers.items()}
        assert lower_headers.get("x-accel-buffering") == "no"
        assert "connection" not in lower_headers
        assert "keep-alive" not in lower_headers
    finally:
        sessions.repository.close()


def test_context_optimization_false_new_session_does_not_409_crash(monkeypatch, tmp_path):
    sessions = SessionStore(path=tmp_path / "sessions.sqlite3")
    monkeypatch.setattr(api, "sessions", sessions)
    monkeypatch.setattr(cfg, "TOOL_RESULT_STORE_PATH", str(tmp_path / "tool_results.sqlite3"))
    monkeypatch.setattr(cfg, "ENABLE_CONTEXT_OPTIMIZATION", False)
    monkeypatch.setattr(cfg, "ENABLE_CONTEXT_SUMMARY", False)
    monkeypatch.setattr(cfg, "ENABLE_CONTEXT_CANDIDATES", False)
    monkeypatch.setattr(cfg, "CONTEXT_TOOL_RESULTS_ENABLED", True)

    calls = []

    def fake_create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            tc = NS(id="c1", function=NS(name="email_stats", arguments="{}"))
            return NS(choices=[NS(message=NS(content="", tool_calls=[tc]), finish_reason="tool_calls")])
        return NS(choices=[NS(message=NS(content="当前共 12 封邮件。", tool_calls=[]), finish_reason="stop")])

    monkeypatch.setattr(loop_mod, "_get_client", lambda: NS(chat=NS(completions=NS(create=fake_create))))
    monkeypatch.setattr(loop_mod, "call_tool", lambda name, args: {"total_emails": 12})

    try:
        res = TestClient(api.app).post("/chat/agent", json={"query": "统计一下当前索引邮件总数", "session_id": "brand-new-sid"})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["metadata"]["status"] == "success"
        assert body["metadata"]["context_metrics"]["tool_results_stored"] == 1
    finally:
        sessions.repository.close()


# ── 3. SQLite Handle Release & Lifespan Drain Order ──────────────────────────


def test_request_stores_and_lifespan_release_windows_sqlite_handles(monkeypatch, tmp_path):
    work_dir = tmp_path / "runtime_handles"
    work_dir.mkdir()
    sessions = SessionStore(path=work_dir / "sessions.sqlite3")
    tool_path = work_dir / "tool_results.sqlite3"
    job_path = work_dir / "jobs.sqlite3"
    appr_path = work_dir / "approvals.sqlite3"

    monkeypatch.setattr(api, "sessions", sessions)
    monkeypatch.setattr(api, "_jobs", None)
    monkeypatch.setattr(cfg, "WARMUP_ON_START", False)
    monkeypatch.setattr(cfg, "MAIL_SCHEDULER_ENABLED", False)
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(work_dir / "chroma"))
    monkeypatch.setattr(cfg, "TOOL_RESULT_STORE_PATH", str(tool_path))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(job_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(appr_path))

    calls = 0

    def fake_create(**_kwargs):
        nonlocal calls
        calls += 1
        if calls % 2 == 1:
            tc = NS(id=f"call-{calls}", function=NS(name="email_stats", arguments="{}"))
            return NS(choices=[NS(message=NS(content="", tool_calls=[tc]), finish_reason="tool_calls")])
        return NS(choices=[NS(message=NS(content="统计完成。", tool_calls=[]), finish_reason="stop")])

    monkeypatch.setattr(loop_mod, "_get_client", lambda: NS(chat=NS(completions=NS(create=fake_create))))
    monkeypatch.setattr(loop_mod, "call_tool", lambda name, args: {"total_emails": 5})

    # Seed a job row and close immediately so clear_history / _context_progress exercise transient JobStore close.
    seed_jobs = JobStore(job_path)
    seed_jobs.create("local", "agent", {"query": "q", "session_id": "s-leak"})
    seed_jobs.close()

    with TestClient(api.app) as client:
        r1 = client.post("/chat/agent", json={"query": "统计邮件数", "session_id": "s-leak"})
        assert r1.status_code == 200
        assert api._context_progress("local", "s-leak")
        r_del = client.delete("/chat/history", params={"session_id": "s-leak"})
        assert r_del.status_code == 200 and r_del.json()["success"] is True

    # Exiting TestClient runs lifespan shutdown; all SQLite files in work_dir must be unlinked cleanly on Windows.
    shutil.rmtree(work_dir)
    assert not work_dir.exists()


def test_lifespan_waits_for_active_stream_before_closing_caches_and_repository(monkeypatch, tmp_path):
    work_dir = tmp_path / "stream_drain"
    work_dir.mkdir()
    sessions = SessionStore(path=work_dir / "sessions.sqlite3")
    monkeypatch.setattr(api, "sessions", sessions)
    monkeypatch.setattr(api, "_jobs", None)
    monkeypatch.setattr(cfg, "WARMUP_ON_START", False)
    monkeypatch.setattr(cfg, "MAIL_SCHEDULER_ENABLED", False)
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(work_dir / "chroma"))
    monkeypatch.setattr(cfg, "TOOL_RESULT_STORE_PATH", str(work_dir / "tool_results.sqlite3"))

    events_order: list[str] = []
    stream_entered = threading.Event()
    stop_seen = threading.Event()

    orig_clear = api.clear_store_caches
    orig_repo_close = sessions.repository.close

    def tracked_clear():
        events_order.append("clear_store_caches")
        return orig_clear()

    def tracked_repo_close():
        events_order.append("repo_close")
        return orig_repo_close()

    monkeypatch.setattr(api, "clear_store_caches", tracked_clear)
    monkeypatch.setattr(sessions.repository, "close", tracked_repo_close)

    stop_flag = threading.Event()

    def fake_stream_worker():
        stream_entered.set()
        stop_flag.wait(timeout=3.0)
        stop_seen.set()
        time.sleep(0.03)
        events_order.append("stream_worker_done")

    worker = threading.Thread(target=fake_stream_worker, daemon=True)
    entry = (stop_flag, worker)

    with TestClient(api.app):
        with api._active_streams_lock:
            api._active_streams.add(entry)
        worker.start()
        assert stream_entered.wait(timeout=2.0)

    assert stop_seen.is_set()
    assert events_order.index("stream_worker_done") < events_order.index("clear_store_caches")
    assert events_order.index("clear_store_caches") < events_order.index("repo_close")
    with api._active_streams_lock:
        api._active_streams.discard(entry)
    shutil.rmtree(work_dir)


# ── 4. Four Silent Data / Eval Logic Bugs ────────────────────────────────────


def test_source_coverage_accepts_imap_ok_and_complete_on_fresh_and_cached_paths():
    imap_meta = {
        "attachments": json.dumps(
            [
                {"filename": "contract.pdf", "status": "complete"},
                {"filename": "notes.txt", "status": "parsed"},
                {"filename": "scan.png", "status": "unsupported"},
            ]
        ),
        "decode_quality": json.dumps(
            {
                "status": "ok",
                "warnings": [],
                "body": {"status": "ok", "warnings": []},
                "subject": {"status": "ok"},
            }
        ),
    }
    cov = source_coverage(imap_meta)
    assert cov["decode_status"] == "ok"
    assert cov["attachment_count"] == 3
    assert cov["unread_attachments"] == 1

    # Cached fast-path (line 66, when 'attachments' is absent from slimmed metadata) preserves 'ok' and 'complete'->'ok'.
    assert source_coverage({"coverage": cov})["decode_status"] == "ok"
    assert source_coverage({"coverage": {**cov, "decode_status": "complete"}})["decode_status"] == "ok"


def test_index_manifest_source_file_hash_normalizes_crlf_and_cr_to_lf(tmp_path):
    lf_file = tmp_path / "lf.py"
    crlf_file = tmp_path / "crlf.py"
    cr_file = tmp_path / "cr.py"
    lf_file.write_bytes(b"def clean(x):\n    return x.strip()\n")
    crlf_file.write_bytes(b"def clean(x):\r\n    return x.strip()\r\n")
    cr_file.write_bytes(b"def clean(x):\r    return x.strip()\r")

    index_manifest.clear_manifest_cache()
    h_lf = index_manifest._source_file_hash(lf_file, str(lf_file))
    h_crlf = index_manifest._source_file_hash(crlf_file, str(crlf_file))
    h_cr = index_manifest._source_file_hash(cr_file, str(cr_file))
    assert h_lf == h_crlf == h_cr


def test_evalops_classify_eval_record_preserves_success_on_passing_hitl_with_trace():
    approval_trace = [
        {"event": "tool_call", "tool": "draft_reply", "status": "success"},
        {"event": "tool_call", "tool": "send_email", "status": "approval_required"},
    ]
    passing_hitl = {
        "success": 1,
        "tool_accuracy": True,
        "forbidden_tool_violation": False,
        "max_steps_reached": False,
        "scoring_status": "ok",
        "steps": [
            {"tool": "draft_reply", "status": "success"},
            {"tool": "send_email", "status": "approval_required"},
        ],
    }
    failing_hitl = {**passing_hitl, "success": 0}

    assert classify_eval_record(passing_hitl, approval_trace) == "success"
    assert classify_eval_record(failing_hitl, approval_trace) == "approval_required"


def test_retriever_non_rrf_never_downgrades_positive_vector_hit_with_negative_bm25(monkeypatch, make_search_result):
    import core.retriever as retriever_mod

    monkeypatch.setattr(cfg, "ENABLE_BM25", True)
    monkeypatch.setattr(cfg, "ENABLE_RRF", False)
    vec = [make_search_result("dual", score=0.82), make_search_result("vec_only", score=0.75)]
    bm25 = [make_search_result("dual", score=-1.20), make_search_result("bm25_only", score=0.40)]
    monkeypatch.setattr(retriever_mod, "vector_search", lambda q, top_k=None, **kw: vec)
    monkeypatch.setattr(retriever_mod, "bm25_search", lambda q, top_k=None, **kw: bm25)

    merged = hybrid_search("budget", top_k=5)
    assert [r.chunk_id for r in merged] == ["dual", "vec_only", "bm25_only"]
    assert merged[0].score == pytest.approx(0.82)
