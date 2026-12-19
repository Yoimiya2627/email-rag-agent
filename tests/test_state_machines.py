"""Comprehensive verification for core.state_machines across DX, AX, and UX."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import api.main as api
import config.settings as cfg
from agents.approvals import ApprovalStore
from agents.runtime import bounded_json, normalize_tool_result
from agents.tools import send_email
from api.readiness import Readiness
from core.jobs import JobManager, JobStore
from core.memory import ConversationMemory
from core.session_repository import SessionRepository
from core.state_machines import (
    AGENT_RUN_MACHINE,
    APPROVAL_ATTENTION_STATES,
    APPROVAL_MACHINE,
    APPROVAL_STATUS_TO_EXECUTION_STATE,
    APPROVAL_TERMINAL_STATES,
    APPROVAL_UNCERTAIN_STATES,
    CONTEXT_ATTEMPT_MACHINE,
    CONTEXT_EVENT_CHANGE_MACHINE,
    EXPLICIT_STATE_MACHINES,
    JOB_ACTIVE_STATES,
    JOB_ALL_STATES,
    JOB_FINISH_STATES,
    JOB_MACHINE,
    JOB_RECOVERABLE_STATES,
    JOB_TERMINAL_STATES,
    MAIL_AI_INDEX_MACHINE,
    MAIL_SCHEDULE_MACHINE,
    MAIL_SEARCH_INDEX_MACHINE,
    READINESS_MACHINE,
    RERANKER_CIRCUIT_MACHINE,
    SEMANTIC_SUMMARY_MACHINE,
    STATE_MACHINES,
    TASK_FACT_MACHINE,
    InvalidStateTransition,
    catalog_dict,
    describe_agent_run_state,
    describe_approval_state,
    describe_job_state,
    describe_mail_ai_index_state,
    describe_mail_schedule_state,
    describe_mail_search_index_state,
    describe_readiness_state,
    describe_reranker_circuit_state,
    describe_state,
    resolve_state_info,
)

ROOT = Path(__file__).resolve().parents[1]


# ── 1. Declarative Registry & Graph Integrity (DX) ────────────────────────────

def test_all_registered_state_machines_are_internally_consistent_and_backed_by_files():
    valid_categories = {
        "initial", "active", "waiting_human", "terminal_ok",
        "terminal_error", "degraded", "uncertain",
    }
    valid_actors = {"human", "system", "agent", "timer"}

    assert len(STATE_MACHINES) == 18
    assert "context_event_change" in STATE_MACHINES
    assert "context_attempt" in STATE_MACHINES
    assert "mail_search_index" in STATE_MACHINES
    assert "self_rag" in EXPLICIT_STATE_MACHINES
    assert MAIL_AI_INDEX_MACHINE.states["ready"].is_terminal is False
    assert MAIL_SEARCH_INDEX_MACHINE.states["ready"].is_terminal is False
    assert READINESS_MACHINE.states["failed"].is_terminal is False

    for name, machine in STATE_MACHINES.items():
        assert machine.name == name
        assert machine.title and machine.owner_field
        assert machine.states, f"{name} must declare states"
        assert machine.source_modules, f"{name} must declare source_modules"
        for rel_path in machine.source_modules:
            assert (ROOT / rel_path).is_file(), f"Missing source module {rel_path} for {name}"
        for state_name, spec in machine.states.items():
            assert spec.name == state_name
            assert spec.label and spec.label_en and spec.description
            assert spec.category in valid_categories
            assert not (spec.is_active and spec.is_terminal), f"{name}.{state_name} cannot be active and terminal"
        for trans in machine.transitions:
            assert trans.actor in valid_actors
            assert trans.from_states, f"{name}.{trans.action} must have from_states"
            assert trans.from_states <= set(machine.states), f"{name}.{trans.action} references unknown from_state"
            assert trans.to_state in machine.states, f"{name}.{trans.action} references unknown to_state"
        # JSON-serializable catalog output with no NaN/Inf.
        json.dumps(machine.to_dict(), ensure_ascii=False, allow_nan=False)


def test_canonical_sets_partition_job_and_approval_lifecycles_cleanly():
    assert JOB_ACTIVE_STATES == frozenset({"queued", "running"})
    assert JOB_TERMINAL_STATES == frozenset({"succeeded", "failed", "incomplete", "cancelled", "interrupted"})
    assert JOB_ACTIVE_STATES.isdisjoint(JOB_TERMINAL_STATES)
    assert (JOB_ACTIVE_STATES | JOB_TERMINAL_STATES) == JOB_ALL_STATES
    assert JOB_RECOVERABLE_STATES < JOB_TERMINAL_STATES
    assert JOB_FINISH_STATES < JOB_TERMINAL_STATES

    assert set(APPROVAL_STATUS_TO_EXECUTION_STATE) == APPROVAL_MACHINE.state_names()
    assert APPROVAL_UNCERTAIN_STATES == frozenset({"executing", "unknown"})
    assert APPROVAL_TERMINAL_STATES == frozenset({"approved", "rejected", "expired", "failed"})
    assert APPROVAL_ATTENTION_STATES == frozenset({"pending", "executing", "unknown"})
    assert APPROVAL_TERMINAL_STATES.isdisjoint(APPROVAL_ATTENTION_STATES)


def test_validate_transition_enforces_declared_edges():
    JOB_MACHINE.validate_transition("queued", "running", action="claim")
    JOB_MACHINE.validate_transition("interrupted", "queued", action="resume")
    APPROVAL_MACHINE.validate_transition("unknown", "approved", action="reconcile_succeeded")

    with pytest.raises(InvalidStateTransition) as err:
        APPROVAL_MACHINE.validate_transition("unknown", "executing", action="approve")
    assert isinstance(err.value, ValueError)
    assert err.value.machine == "approval"
    assert err.value.from_state == "unknown"

    with pytest.raises(InvalidStateTransition) as unknown_src:
        JOB_MACHINE.validate_transition("nonexistent", "running")
    assert unknown_src.value.reason == "unknown_state"

    with pytest.raises(InvalidStateTransition) as unknown_dst:
        JOB_MACHINE.validate_transition("queued", "nonexistent")
    assert unknown_dst.value.reason == "unknown_target_state"


# ── 2. Runtime Affordance Evaluators & Edge Cases (AX + UX) ───────────────────

def test_describe_job_state_covers_cancelling_resumable_all_block_reasons_and_no_leak():
    queued = describe_job_state({"id": "secret-job-id", "status": "queued", "progress": {"secret": "leak"}})
    assert queued["effective_state"] == "queued"
    assert queued["is_active"] is True
    assert queued["safe_to_retry"] is False
    assert [a["action"] for a in queued["allowed_actions"]] == ["cancel"]
    assert "secret-job-id" not in json.dumps(queued)
    assert "leak" not in json.dumps(queued)

    cancelling = describe_job_state({"status": "running", "cancel_requested": True})
    assert cancelling["state"] == "running"
    assert cancelling["effective_state"] == "cancelling"
    assert cancelling["label"] == "正在停止"
    assert cancelling["allowed_actions"] == []
    assert any(b["reason"] == "cancel_already_requested" for b in cancelling["blocked_actions"])

    late_cancel_done = describe_job_state({"status": "succeeded", "cancel_requested": True})
    assert late_cancel_done["is_terminal"] is True
    assert "已经完成并保存" in late_cancel_done["next_step"]

    resumable = describe_job_state({"status": "interrupted", "resumable": True})
    assert resumable["safe_to_retry"] is True
    assert [a["action"] for a in resumable["allowed_actions"]] == ["resume"]

    for reason, expected_phrase in (
        ("session_invalidated", "会话历史已被删除"),
        ("recovery_budget_exhausted", "恢复次数上限"),
        ("checkpoint_reference_requires_restart", "检索参考时间"),
        ("restored_execution_disabled", "备份恢复已禁用"),
        ("retention_redacted", "脱敏清理"),
        ("unsafe_checkpoint", "安全恢复的检查点"),
    ):
        blocked = describe_job_state({"status": "interrupted", "resumable": False, "resume_block_reason": reason})
        assert blocked["safe_to_retry"] is False
        assert blocked["allowed_actions"] == []
        assert expected_phrase in blocked["next_step"]
        assert blocked["blocked_actions"][0]["reason"] == reason
        assert blocked["requires_human_attention"] is (reason not in {"session_invalidated", "retention_redacted"})

    # Normal user-cancelled job with no checkpoint must NOT permanently raise attention_required.
    user_cancelled = describe_job_state({
        "status": "cancelled",
        "cancel_requested": True,
        "resumable": False,
        "resume_block_reason": "unsafe_checkpoint",
    })
    assert user_cancelled["requires_human_attention"] is False
    assert user_cancelled["safe_to_retry"] is False

    assert describe_job_state(None)["state"] == "unknown"
    assert describe_job_state({"status": "invalid"})["label"] == "任务与当前会话不匹配"


def test_describe_approval_state_enforces_human_actor_and_retry_safety():
    # Minimal mock record (no status key) defaults safely to pending.
    pending = describe_approval_state({"approval_id": "a1"})
    assert pending["state"] == "pending"
    assert pending["safe_to_retry"] is False
    assert pending["requires_human_attention"] is True
    assert {a["action"] for a in pending["allowed_actions"]} == {"approve", "reject"}
    assert all(a["actor"] == "human" for a in pending["allowed_actions"])

    assert describe_approval_state({"status": "pending_approval"})["state"] == "pending"

    for uncertain in ("executing", "unknown"):
        info = describe_approval_state({"status": uncertain, "execution_state": uncertain})
        assert info["safe_to_retry"] is False
        assert info["requires_human_attention"] is True
        assert all(a["action"].startswith("reconcile_") and a["actor"] == "human" for a in info["allowed_actions"])
        assert any(b["reason"] == "approval_uncertain_no_replay" for b in info["blocked_actions"])

    # If a remote draft_id was already observed, reconcile_not_executed is explicitly blocked.
    observed = describe_approval_state({"status": "unknown", "result": {"draft_id": "draft-123"}})
    assert "reconcile_not_executed" not in {a["action"] for a in observed["allowed_actions"]}
    assert any(b["reason"] == "draft_already_observed" for b in observed["blocked_actions"])

    approved = describe_approval_state({"status": "approved", "execution_state": "succeeded"})
    assert approved["is_terminal"] is True
    assert approved["safe_to_retry"] is False
    assert approved["allowed_actions"] == []

    for retryable_terminal in ("rejected", "expired", "failed"):
        info = describe_approval_state({"status": retryable_terminal})
        assert info["is_terminal"] is True
        assert info["safe_to_retry"] is True
        assert info["allowed_actions"] == []

    weird = describe_approval_state({"status": "corrupted"})
    assert weird["safe_to_retry"] is False
    assert weird["effective_state"] == "unknown"


def test_describe_agent_run_schedule_ai_index_readiness_and_circuit():
    unknown_run = describe_agent_run_state({"status": "unknown"})
    assert unknown_run["safe_to_retry"] is False
    assert unknown_run["committable_to_history"] is False
    assert any(b["reason"] == "uncertain_side_effect" for b in unknown_run["blocked_actions"])

    ok_run = describe_agent_run_state({"status": "success", "completion_status": "complete"})
    assert ok_run["committable_to_history"] is True
    assert ok_run["requires_human_attention"] is False

    approval_run = describe_agent_run_state({"status": "approval_required", "pending_approval_ids": ["a1"]})
    # Matches core/memory.py and core/session_repository.py: approval_required is NOT written to model context.
    assert approval_run["committable_to_history"] is False
    assert approval_run["requires_human_attention"] is True
    assert approval_run["safe_to_retry"] is False

    # Verify the invariant directly against ConversationMemory.
    mem = ConversationMemory()
    mem.append_turn("send draft", "created approval", {"status": "approval_required", "completion_status": "complete"}, include_in_context=True)
    assert mem.to_messages() == []

    excluded_run = describe_agent_run_state({"status": "success", "completion_status": "complete", "exclude_from_model_context": True})
    assert excluded_run["committable_to_history"] is False

    incomplete_success = describe_agent_run_state({"status": "success", "completion_status": "incomplete"})
    assert incomplete_success["effective_state"] == "incomplete"
    assert incomplete_success["committable_to_history"] is False
    assert incomplete_success["requires_human_attention"] is True

    # needs_review with pending approvals must preserve BOTH citation warning and approval action.
    review_with_approval = describe_agent_run_state({"status": "needs_review", "pending_approval_ids": ["a1"]})
    assert "引用" in review_with_approval["next_step"]
    assert "审批" in review_with_approval["next_step"]
    assert any(a["action"] == "review_approval" for a in review_with_approval["allowed_actions"])

    worker_off = describe_mail_schedule_state({"enabled": True, "worker_enabled": False, "state": "waiting"})
    assert worker_off["effective_state"] == "worker_disabled"
    assert worker_off["requires_human_attention"] is True
    assert "save_schedule" in {a["action"] for a in worker_off["allowed_actions"]}
    assert {b["action"] for b in worker_off["blocked_actions"]} == {"dispatch_batch"}
    assert "credential" not in json.dumps(worker_off).lower()
    assert "authorization" not in json.dumps(worker_off).lower()

    running_alias = describe_mail_schedule_state({"enabled": True, "worker_enabled": True, "state": "running"})
    assert running_alias["state"] == "active"
    assert running_alias["is_active"] is True

    ai_ready = describe_mail_ai_index_state({"state": "ready", "email_count": 7, "enabled": True})
    assert "7 封正文" in ai_ready["next_step"]
    assert ai_ready["is_terminal"] is False
    ai_drift = describe_mail_ai_index_state({"state": "needs_sync", "enabled": True})
    assert ai_drift["requires_human_attention"] is True

    ready_empty = describe_readiness_state({"status": "ready"}, {"chunk_count": 0, "requires_rebuild": False})
    assert ready_empty["effective_state"] == "index_empty"
    assert any(a["action"] == "submit_index_job" for a in ready_empty["allowed_actions"])

    ready_rebuild = describe_readiness_state({"status": "ready"}, {"chunk_count": 5, "requires_rebuild": True})
    assert ready_rebuild["effective_state"] == "index_rebuild_required"

    open_breaker = describe_reranker_circuit_state({"state": "open", "retry_after_seconds": 12.5})
    assert open_breaker["requires_human_attention"] is True
    assert "12.5" in open_breaker["next_step"]
    expired_open = describe_reranker_circuit_state({"state": "open", "retry_after_seconds": 0.0})
    assert "冷却期已结束" in expired_open["next_step"]

    # resolve_state_info must safely fall back on empty/compact state_info dicts.
    fallback = resolve_state_info({"status": "running", "cancel_requested": True, "state_info": {}}, describe_job_state)
    assert fallback["label"] == "正在停止"
    assert fallback["next_step"]

    # Generic fallback + unknown machine KeyError.
    fact_info = describe_state("task_fact", {"status": "candidate"})
    assert fact_info["machine"] == "task_fact"
    assert any(a["action"] == "confirm" for a in fact_info["allowed_actions"])
    with pytest.raises(KeyError):
        describe_state("does_not_exist", {})
    with pytest.raises(KeyError):
        catalog_dict("does_not_exist")


# ── 3. API Introspection, Runtime Affordances & Security (AX + DX) ────────────

def test_state_machine_api_endpoints_require_auth_and_stay_read_only(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "secret-token")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-a")
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(tmp_path / "absent_approvals.json"))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(tmp_path / "absent_jobs.sqlite3"))
    monkeypatch.setattr(api, "_jobs", None)

    client = TestClient(api.app)
    headers = {"Authorization": "Bearer secret-token"}

    for url in ("/system/state-machines", "/system/state-machines/job", "/system/state-summary"):
        assert client.get(url).status_code == 401

    catalog_resp = client.get("/system/state-machines", headers=headers)
    assert catalog_resp.status_code == 200
    body = catalog_resp.json()
    assert body["count"] == len(STATE_MACHINES)
    assert "approval" in body["machines"]
    assert "self_rag" in body["explicit_workflows"]

    single = client.get("/system/state-machines/approval", headers=headers)
    assert single.status_code == 200
    assert single.json()["name"] == "approval"
    assert client.get("/system/state-machines/not_real", headers=headers).status_code == 404

    # State summary must NOT create absent SQLite files on disk.
    summary_resp = client.get("/system/state-summary", headers=headers)
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["approvals"]["store_initialized"] is False
    assert summary["jobs"]["store_initialized"] is False
    assert not (tmp_path / "absent_approvals.sqlite3").exists()
    assert not (tmp_path / "absent_jobs.sqlite3").exists()


def test_state_summary_isolates_owners_and_never_leaks_private_payloads(tmp_path, monkeypatch):
    approval_path = tmp_path / "approvals.sqlite3"
    job_path = tmp_path / "jobs.sqlite3"
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(job_path))
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-a")
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")

    store = ApprovalStore(approval_path)
    own = store.create("send_email", {"to": ["alice@example.test"], "subject": "SECRET-SUBJECT", "body": "SECRET-BODY"}, owner_id="owner-a")
    other = store.create("send_email", {"to": ["bob@example.test"], "subject": "OTHER-SECRET", "body": "OTHER-BODY"}, owner_id="owner-b")
    assert own["status"] == "pending" and other["status"] == "pending"

    jobs = JobStore(job_path)
    j_own, _ = jobs.create("owner-a", "agent", {"query": "PRIVATE-QUERY"})
    jobs.claim("owner-a", j_own["id"])
    jobs.checkpoint("owner-a", j_own["id"], {"safe": True, "kind": "agent"})
    jobs.recover_interrupted()
    j_other, _ = jobs.create("owner-b", "agent", {"query": "OTHER-QUERY"})
    jobs.recover_interrupted()

    monkeypatch.setattr(api, "_jobs", JobManager(jobs, lambda *a: {}))

    client = TestClient(api.app)
    resp = client.get("/system/state-summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["approvals"]["counts"] == {"pending": 1, "executing": 0, "unknown": 0}
    assert data["jobs"]["counts"]["resumable"] == 1
    assert data["jobs"]["counts"]["attention_required"] == 1
    assert data["attention_required"] is True
    raw_text = resp.text
    for secret in ("SECRET-SUBJECT", "SECRET-BODY", "OTHER-SECRET", "PRIVATE-QUERY", "OTHER-QUERY", "alice@example.test"):
        assert secret not in raw_text


def test_api_jobs_approvals_and_send_email_tool_attach_state_info(tmp_path, monkeypatch):
    approval_path = tmp_path / "approvals.sqlite3"
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(approval_path))
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "local")

    # 1. send_email tool includes structured state_info for agents & MCP.
    out = send_email(
        to=["alice@example.test"],
        subject="Quarterly Report",
        body="Draft body",
        rationale="User requested draft",
    )
    assert out["status"] == "pending_approval"
    assert out["state_info"]["machine"] == "approval"
    assert out["state_info"]["state"] == "pending"
    assert out["state_info"]["safe_to_retry"] is False
    assert set(out["state_info"]["allowed_actions"]) == {"approve", "reject"}
    assert out["state_info"]["allowed_actors"] == ["human"]
    # Fits intact within a modest 500-char tool budget AND degrades cleanly at 250 chars
    # both raw and inside the normalize_tool_result envelope used by agent_loop.py.
    normal_budget = json.loads(bounded_json(out, 500))
    assert normal_budget["status"] == "pending_approval"
    assert normal_budget["state_info"]["safe_to_retry"] is False
    tight_budget = json.loads(bounded_json(out, 250))
    assert tight_budget["status"] == "pending_approval"
    assert tight_budget["approval_id"] == out["approval_id"]
    enveloped = normalize_tool_result(out)
    tight_envelope = json.loads(bounded_json(enveloped, 500))
    assert tight_envelope["status"] == "approval_required"
    assert tight_envelope["data"]["approval_id"] == out["approval_id"]

    # 2. Approval API attaches state_info across list and approve transitions.
    client = TestClient(api.app)
    listed = client.get("/agent/approvals", params={"status": "pending"}).json()
    item = listed["approvals"][0]
    assert item["state_info"]["state"] == "pending"
    assert {a["action"] for a in item["state_info"]["allowed_actions"]} == {"approve", "reject"}

    approved = client.post(f"/agent/approvals/{item['approval_id']}/approve", json={"note": "ok"}).json()
    assert approved["status"] == "approved"
    assert approved["state_info"]["is_terminal"] is True
    assert approved["state_info"]["allowed_actions"] == []

    # 3. Job API attaches state_info on submit, get, and cancel.
    jobs = JobStore(tmp_path / "jobs.sqlite3")
    job, _ = jobs.create("local", "agent", {"query": "hello", "session_id": "s1"})
    monkeypatch.setattr(api, "_jobs", JobManager(jobs, lambda *a: {}))
    fetched = client.get(f"/jobs/{job['id']}").json()
    assert fetched["status"] == "interrupted"
    assert fetched["state_info"]["machine"] == "job"
    assert fetched["state_info"]["state"] == "interrupted"
    assert fetched["state_info"]["safe_to_retry"] is False


# ── 4. Streamlit UI Presentation (UX) ─────────────────────────────────────────

def test_frontend_jobs_and_approvals_render_human_labels_and_session_invalidated_guidance():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    pytest.importorskip("requests")
    app_path = ROOT / "frontend" / "app.py"

    def ok(value):
        return SimpleNamespace(ok=True, status_code=200, json=lambda: value, raise_for_status=lambda: None)

    def fake_get(url, **kwargs):
        if url.endswith("/health"):
            return ok({"status": "ok"})
        if url.endswith("/mailboxes"):
            return ok({"accounts": []})
        if url.endswith("/index/status"):
            return ok({"email_count": 1, "chunk_count": 2})
        if url.endswith("/jobs"):
            return ok({
                "jobs": [
                    {
                        "id": "job-invalidated-1",
                        "kind": "agent",
                        "status": "cancelled",
                        "resumable": False,
                        "resume_block_reason": "session_invalidated",
                        "error_code": "session_invalidated",
                    }
                ],
                "next_offset": None,
            })
        if url.endswith("/agent/approvals"):
            return ok({
                "approvals": [
                    {
                        "approval_id": "appr-ui-1",
                        "status": "pending",
                        "payload_hash": "a" * 64,
                        "payload": {
                            "to": ["alice@example.test"],
                            "subject": "审批主题",
                            "body": "正文内容",
                            "execution_binding": {"provider": "simulated"},
                        },
                    }
                ],
                "next_cursor": None,
            })
        return ok({"sessions": [], "facts": [], "turns": []})

    def fake_post(url, **kwargs):
        if url.endswith("/approve"):
            return ok({
                "approval_id": "appr-ui-1",
                "status": "approved",
                "execution_state": "succeeded",
                "result": {"mode": "simulated_send", "sent": False},
            })
        return ok({})

    with patch("requests.get", side_effect=fake_get), patch("requests.post", side_effect=fake_post):
        app = st_testing.AppTest.from_file(str(app_path), default_timeout=15)
        app.session_state["workspace_page"] = "问答工作台"
        app.session_state["advanced_chat"] = True
        app.session_state["show_jobs_value"] = True
        app.run()
        assert not app.exception

        # Job displays Chinese kind & status label AND specific session_invalidated guidance.
        assert any("Agent 任务" in str(m.value) and "已停止" in str(m.value) for m in app.markdown)
        assert any("会话历史已被删除" in str(w.value) for w in app.warning)

        # Approval panel shows human-readable label and structured confirmation on approve.
        next(box for box in app.checkbox if box.label == "加载审批待办").check().run()
        assert not app.exception
        assert any("待人工审批" in exp.label for exp in app.expander)
        next(btn for btn in app.button if btn.label == "批准创建草稿").click().run()
        assert not app.exception
        assert any("已批准执行" in str(s.value) for s in app.success)


def test_state_summary_scales_beyond_page_limits_stays_readonly_and_handles_legacy_json(tmp_path, monkeypatch):
    import os
    import sqlite3
    import stat

    appr_path = tmp_path / "approvals.sqlite3"
    job_path = tmp_path / "jobs.sqlite3"
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(appr_path))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(job_path))
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-scale")

    astore = ApprovalStore(appr_path)
    for idx in range(205):
        astore.create("send_email", {"to": ["a@example.test"], "subject": f"subj-{idx}", "body": "body"}, owner_id="owner-scale")
    # Expired pending record must NOT be counted as active pending.
    astore.create("send_email", {"to": ["a@example.test"], "subject": "expired", "body": "body"}, owner_id="owner-scale", ttl_seconds=0)
    # Executing record must produce an attention item pointing to status=executing (not unknown).
    exec_rec = astore.create("send_email", {"to": ["a@example.test"], "subject": "inflight", "body": "body"}, owner_id="owner-scale")
    conn = sqlite3.connect(appr_path)
    try:
        conn.execute("UPDATE approvals SET status='executing', execution_state='executing' WHERE approval_id=?", (exec_rec["approval_id"],))
        conn.commit()
    finally:
        conn.close()
    astore._pool.close()

    jstore = JobStore(job_path)
    for idx in range(5):
        j, _ = jstore.create("owner-scale", "agent", {"query": f"old-{idx}"})
        jstore.claim("owner-scale", j["id"])
        jstore.checkpoint("owner-scale", j["id"], {"safe": True, "kind": "agent"})
    jstore.recover_interrupted()
    # User-cancelled job must NOT inflate attention_required.
    jc, _ = jstore.create("owner-scale", "agent", {"query": "cancelled-by-user"})
    jstore.cancel("owner-scale", jc["id"])
    # 105 newer succeeded jobs (e.g. periodic IMAP syncs) must NOT push older interrupted jobs out of summary.
    for idx in range(105):
        j, _ = jstore.create("owner-scale", "imap_sync", {"account_id": "a" * 32, "n": idx})
        jstore.claim("owner-scale", j["id"])
        jstore.finish("owner-scale", j["id"], "succeeded", result={"ok": True})
    jstore.close()
    monkeypatch.setattr(api, "_jobs", None)

    client = TestClient(api.app)
    # Verify read-only files succeed without acquiring write locks or leaking file handles.
    os.chmod(appr_path, stat.S_IREAD)
    os.chmod(job_path, stat.S_IREAD)
    try:
        resp = client.get("/system/state-summary")
        assert resp.status_code == 200
        summary = resp.json()
        assert summary["approvals"]["counts"] == {"pending": 205, "executing": 1, "unknown": 0}
        assert summary["jobs"]["counts"]["resumable"] == 5
        assert summary["jobs"]["counts"]["attention_required"] == 5
        executing_items = [item for item in summary["attention_items"] if item.get("state") == "executing"]
        assert len(executing_items) == 1
        assert executing_items[0]["endpoint"] == "GET /agent/approvals?status=executing"
    finally:
        for base in (appr_path, job_path):
            for sidecar in (base, Path(f"{base}-wal"), Path(f"{base}-shm")):
                if sidecar.exists():
                    os.chmod(sidecar, stat.S_IWRITE | stat.S_IREAD)

    # Following the executing endpoint returns the exact record.
    follow_resp = client.get("/agent/approvals", params={"status": "executing"})
    assert follow_resp.status_code == 200
    follow = follow_resp.json()
    assert len(follow["approvals"]) == 1
    assert follow["approvals"][0]["approval_id"] == exec_rec["approval_id"]

    # Legacy JSON store is counted read-only without migrating or creating .sqlite3.
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    legacy_json = legacy_dir / "approvals.json"
    legacy_json.write_text(json.dumps([
        {"approval_id": "leg-1", "action_type": "send_email", "payload": {"to": ["a@b.c"], "subject": "s", "body": "b"}, "status": "pending", "owner_id": "owner-scale", "expires_at": 4102444800},
        {"approval_id": "leg-2", "action_type": "send_email", "payload": {"to": ["a@b.c"], "subject": "s", "body": "b"}, "status": "pending", "owner_id": "owner-scale", "expires_at": 1000},
        {"approval_id": "leg-3", "action_type": "send_email", "payload": {"to": ["a@b.c"], "subject": "s", "body": "b"}, "status": "executing", "owner_id": "owner-scale"},
        {"approval_id": "leg-4", "action_type": "send_email", "payload": {"to": ["a@b.c"], "subject": "s", "body": "b"}, "status": "pending", "owner_id": "other-owner", "expires_at": 4102444800},
    ]), encoding="utf-8")
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(legacy_json))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(legacy_dir / "absent_jobs.sqlite3"))
    legacy_summary = client.get("/system/state-summary").json()
    assert legacy_summary["approvals"]["counts"] == {"pending": 1, "executing": 0, "unknown": 1}
    assert legacy_summary["approvals"]["store_initialized"] is True
    assert not (legacy_dir / "approvals.sqlite3").exists()


def test_runtime_stores_match_declared_state_machines_without_drift(tmp_path, monkeypatch):
    """Contract drift check: real store transitions emit only registered states and legal edges."""
    # 1. Readiness runtime guard & full lifecycle.
    readiness = Readiness()
    assert readiness.snapshot()["status"] in READINESS_MACHINE.states
    assert readiness.start(lambda: {"ok": "initialized"}) is True
    for _ in range(100):
        if readiness.snapshot()["status"] == "ready":
            break
        import time
        time.sleep(0.01)
    assert readiness.snapshot()["status"] == "ready"
    assert readiness.start(lambda: {}) is False

    failing = Readiness()
    failing.start(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    for _ in range(100):
        if failing.snapshot()["status"] == "failed":
            break
        import time
        time.sleep(0.01)
    assert failing.snapshot()["status"] == "failed"
    # Recovery from failed -> warming -> ready is allowed and validated at runtime.
    assert failing.start(lambda: {"recovered": "ok"}) is True
    for _ in range(100):
        if failing.snapshot()["status"] == "ready":
            break
        import time
        time.sleep(0.01)
    assert failing.snapshot()["status"] == "ready"

    # 2. JobStore transitions match JOB_MACHINE.
    jstore = JobStore(tmp_path / "drift_jobs.sqlite3")
    try:
        j1, _ = jstore.create("owner", "agent", {"query": "q1"})
        assert j1["status"] in JOB_MACHINE.states
        assert jstore.claim("owner", j1["id"]) is True
        JOB_MACHINE.validate_transition(j1["status"], "running", action="claim")
        jstore.checkpoint("owner", j1["id"], {"safe": True, "kind": "agent"})
        jstore.recover_interrupted()
        interrupted = jstore.get("owner", j1["id"])
        assert interrupted["status"] == "interrupted"
        JOB_MACHINE.validate_transition("running", interrupted["status"], action="recover_interrupted")
        resumed = jstore.resume("owner", j1["id"])
        assert resumed["status"] == "queued"
        JOB_MACHINE.validate_transition(interrupted["status"], resumed["status"], action="resume")
        assert jstore.claim("owner", j1["id"]) is True
        jstore.finish("owner", j1["id"], "succeeded", result={"ok": True})
        done = jstore.get("owner", j1["id"])
        assert done["status"] == "succeeded"
        JOB_MACHINE.validate_transition("running", done["status"], action="finish_succeeded")
    finally:
        jstore.close()

    # 3. ApprovalStore transitions match APPROVAL_MACHINE.
    astore = ApprovalStore(tmp_path / "drift_approvals.sqlite3")
    try:
        a1 = astore.create("send_email", {"to": ["a@b.c"], "subject": "s", "body": "b"}, owner_id="owner")
        assert a1["status"] in APPROVAL_MACHINE.states
        rejected = astore.reject(a1["approval_id"], owner_id="owner")
        APPROVAL_MACHINE.validate_transition(a1["status"], rejected["status"], action="reject")

        a2 = astore.create("send_email", {"to": ["a@b.c"], "subject": "s2", "body": "b"}, owner_id="owner")
        with pytest.raises(RuntimeError):
            astore.approve(a2["approval_id"], owner_id="owner", executor=lambda _: (_ for _ in ()).throw(RuntimeError("net")))
        uncertain = astore.get(a2["approval_id"], owner_id="owner")
        assert uncertain["status"] == "unknown"
        APPROVAL_MACHINE.validate_transition("executing", uncertain["status"], action="mark_unknown")
        reconciled = astore.reconcile(
            a2["approval_id"], "succeeded", "found draft", owner_id="owner",
            expected_payload_hash=uncertain["payload_hash"], result={"draft_id": "d-1", "sent": False},
        )
        APPROVAL_MACHINE.validate_transition(uncertain["status"], reconciled["status"], action="reconcile_succeeded")
    finally:
        astore._pool.close()

    # 4. MailScheduleStore + mail_index + reranker circuit emit registered states.
    from core.mail_schedule import MailScheduleStore
    from core.mail_index import status_from_record
    from core import reranker

    sstore = MailScheduleStore(tmp_path / "drift_sched.sqlite3")
    try:
        aid = "a" * 32
        default_sched = sstore.get("owner", aid)
        assert default_sched["state"] in MAIL_SCHEDULE_MACHINE.states
        saved_sched = sstore.upsert("owner", aid, enabled=True, folders=["INBOX"])
        assert saved_sched["state"] in MAIL_SCHEDULE_MACHINE.states
        MAIL_SCHEDULE_MACHINE.validate_transition(default_sched["state"], saved_sched["state"], action="save_schedule")
    finally:
        sstore.close()

    monkeypatch.setattr(cfg, "MAIL_AI_INDEX_ENABLED", False)
    assert status_from_record({"state": "ready"})["state"] in MAIL_AI_INDEX_MACHINE.states
    monkeypatch.setattr(cfg, "MAIL_AI_INDEX_ENABLED", True)
    assert status_from_record({"state": "not_started"})["state"] in MAIL_AI_INDEX_MACHINE.states

    reranker.reset_circuit_breaker()
    assert reranker.get_circuit_breaker_state()["state"] in RERANKER_CIRCUIT_MACHINE.states

    # 5. SessionRepository task_fact, context_event_change, semantic_summary, context_attempt states.
    repo = SessionRepository(tmp_path / "drift_sessions.sqlite3")
    repo.append_turns("owner", "s1", [{"turn_id": "t1", "query": "预算改成5000", "answer": "好的", "include_in_context": True}], expected_revision=0)
    fact = repo.set_task_fact("owner", "s1", "budget", "10000", source_turn_id="t1", expected_version=0, explicit_user=True)
    assert fact["status"] in TASK_FACT_MACHINE.states
    ev = repo.record_current_request("owner", "s1", text="预算改为5000", request_id="r1")
    assert ev["event_type"] == "current_user_correction"
    history = repo.task_facts("owner", "s1", include_history=True)
    assert all(row["status"] in TASK_FACT_MACHINE.states for row in history)
    with repo._connect() as db:
        change_statuses = {row[0] for row in db.execute("SELECT status FROM context_event_changes")}
    assert change_statuses and change_statuses <= CONTEXT_EVENT_CHANGE_MACHINE.state_names()
    revoked = repo.revoke_task_fact("owner", "s1", "budget", source_turn_id="t1", expected_version=1, explicit_user=True)
    assert revoked["status"] == "revoked"
    TASK_FACT_MACHINE.validate_transition("active", revoked["status"], action="revoke")
    with repo._connect() as db:
        change_statuses_after = {row[0] for row in db.execute("SELECT status FROM context_event_changes")}
    assert change_statuses_after <= CONTEXT_EVENT_CHANGE_MACHINE.state_names()
    assert "resolved" in change_statuses_after
    CONTEXT_EVENT_CHANGE_MACHINE.validate_transition("active", "resolved", action="resolve_by_fact_update")

    # Summary & attempt states (both succeeded and stale/superseded lifecycle).
    res = repo.generate_summary(
        "owner", "s1",
        generate=lambda payload, budget: {
            "schema_version": 1,
            "sections": {
                "goals": [{"text": "预算调整", "source_quotes": [{"turn_id": "t1", "field": "query", "start": 0, "end": 4, "text": "预算改成"}]}],
                "constraints": [], "decisions": [], "conflicts": [], "open_questions": [], "coverage": [],
            },
        },
        force=True, min_turns=1,
    )
    assert res["status"] == "generated"
    with repo._connect() as db:
        sum_statuses = {row[0] for row in db.execute("SELECT status FROM semantic_summaries")}
        att_statuses = {row[0] for row in db.execute("SELECT status FROM summary_attempts")}
    assert sum_statuses == {"valid"}
    assert att_statuses == {"succeeded"}
    assert sum_statuses <= SEMANTIC_SUMMARY_MACHINE.state_names()
    assert att_statuses <= CONTEXT_ATTEMPT_MACHINE.state_names()


def test_chat_endpoint_attaches_agent_run_state_info_without_bloating_persisted_turns(tmp_path, monkeypatch):
    from api.sessions import SessionStore
    from models.schemas import AgentResponse

    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-chat")
    temp_sessions = SessionStore(10, 600, path=tmp_path / "chat_sessions.sqlite3")
    monkeypatch.setattr(api, "sessions", temp_sessions)
    monkeypatch.setattr(api, "_direct_chat_reply", lambda *a, **k: None)
    monkeypatch.setattr(api, "_prepare_session_context", lambda *a, **k: None)
    monkeypatch.setattr(
        api,
        "_invoke_route",
        lambda req, memory, **kw: AgentResponse(
            answer="已生成草稿审批。",
            sources=[],
            metadata={"status": "approval_required", "completion_status": "complete", "pending_approval_ids": ["appr-1"]},
        ),
    )

    client = TestClient(api.app)
    resp = client.post("/chat", json={"query": "帮我发邮件", "session_id": "sid-1"})
    assert resp.status_code == 200
    body = resp.json()
    info = body["metadata"]["state_info"]
    assert info["machine"] == "agent_run"
    assert info["state"] == "approval_required"
    assert info["committable_to_history"] is False
    assert info["requires_human_attention"] is True
    assert any(a["action"] == "review_approval" for a in info["allowed_actions"])
    # Persisted SQLite turn must stay lean (no duplicated state_info saved to DB).
    stored = temp_sessions.repository.get_turn("owner-chat", "sid-1", body["metadata"]["turn_id"])
    assert "state_info" not in (stored.get("metadata") or {})
    assert stored["include_in_context"] is False


def test_context_view_renders_human_labels_for_history_hits():
    from frontend.context_view import render_history_hit

    captured = []

    class FakeSt:
        session_state = {}

        def caption(self, text):
            captured.append(text)

        def text(self, text):
            pass

        def selectbox(self, label, options, **kwargs):
            return options[0]

        def button(self, *a, **k):
            return False

    render_history_hit(FakeSt(), lambda *a, **k: {}, "sid-1", {
        "turn_id": "t1",
        "query": "q",
        "answer": "a",
        "metadata": {"status": "needs_review"},
    })
    assert any("需核对引用（needs_review）" in line for line in captured)
    assert AGENT_RUN_MACHINE.label_for("needs_review") == "需核对引用"


# ── 5. Independent Review Fixes & Edge-Case Verification ──────────────────────

def test_state_summary_reflects_readiness_and_index_attention_consistently_without_side_effects(tmp_path, monkeypatch):
    import hashlib
    from core import index_manifest, reranker

    reranker.reset_circuit_breaker()
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-ready")
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(tmp_path / "absent_approvals.sqlite3"))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(tmp_path / "absent_jobs.sqlite3"))
    monkeypatch.setattr(api, "_jobs", None)
    chroma_dir = tmp_path / "chroma_absent"
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(chroma_dir))
    index_manifest.clear_manifest_cache()

    client = TestClient(api.app)

    # 1. Failed readiness MUST appear in attention_items and set top-level attention_required=True.
    failed_readiness = SimpleNamespace(snapshot=lambda: {"status": "failed", "components": {}, "error_code": "RuntimeError"})
    monkeypatch.setattr(api, "readiness", failed_readiness)
    resp = client.get("/system/state-summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["readiness"]["state_info"]["requires_human_attention"] is True
    assert data["attention_required"] is True
    readiness_items = [item for item in data["attention_items"] if item["machine"] == "readiness"]
    assert len(readiness_items) == 1
    assert readiness_items[0]["state"] == "failed"
    assert readiness_items[0]["endpoint"] == "POST /warmup"
    assert readiness_items[0]["safe_to_retry"] is True
    assert not chroma_dir.exists()

    # 2. Ready process with no manifest -> index_empty attention without creating chroma_dir.
    ready_readiness = SimpleNamespace(snapshot=lambda: {"status": "ready", "components": {"embedding": "initialized"}, "error_code": None})
    monkeypatch.setattr(api, "readiness", ready_readiness)
    empty_data = client.get("/system/state-summary").json()
    assert empty_data["readiness"]["state_info"]["effective_state"] == "index_empty"
    assert empty_data["readiness"]["state_info"]["requires_human_attention"] is True
    assert empty_data["attention_required"] is True
    assert any(item["machine"] == "readiness" and item["state"] == "index_empty" and item["endpoint"] == "POST /jobs/index"
               for item in empty_data["attention_items"])
    assert not chroma_dir.exists()

    # Helper to write a real active manifest on disk.
    def write_manifest(gen_id: str, *, chunk_count: int, fingerprint: str):
        gen = {
            "generation": gen_id,
            "collection": "idx_" + gen_id,
            "status": "ready",
            "chunk_count": chunk_count,
            "email_count": chunk_count,
            "config_fingerprint": fingerprint,
            "configuration": {"normalize_embeddings": True},
        }
        index_manifest.write_generation(gen)
        active_file = index_manifest.root_path() / "active.json"
        digest = hashlib.sha256(index_manifest.canonical_bytes(gen)).hexdigest()
        index_manifest.atomic_json(active_file, {"generation": gen_id, "manifest_sha256": digest})
        index_manifest.clear_manifest_cache()

    # 3. Ready process with incompatible manifest -> index_rebuild_required.
    write_manifest("a" * 32, chunk_count=4, fingerprint="stale-fingerprint")
    stale_data = client.get("/system/state-summary").json()
    assert stale_data["readiness"]["state_info"]["effective_state"] == "index_rebuild_required"
    assert stale_data["attention_required"] is True
    assert any(item["machine"] == "readiness" and item["state"] == "index_rebuild_required"
               for item in stale_data["attention_items"])

    # 4. Ready process with compatible non-empty manifest -> no attention required.
    write_manifest("b" * 32, chunk_count=4, fingerprint=index_manifest.configuration_fingerprint())
    ok_data = client.get("/system/state-summary").json()
    assert ok_data["readiness"]["state_info"]["effective_state"] == "ready"
    assert ok_data["readiness"]["state_info"]["requires_human_attention"] is False
    assert ok_data["attention_required"] is False
    assert ok_data["attention_items"] == []

    # 5. Ready process with corrupt active.json -> index_unavailable.
    (index_manifest.root_path() / "active.json").write_text("{corrupt", encoding="utf-8")
    index_manifest.clear_manifest_cache()
    corrupt_data = client.get("/system/state-summary").json()
    assert corrupt_data["readiness"]["state_info"]["effective_state"] == "index_unavailable"
    assert corrupt_data["attention_required"] is True
    assert any(item["machine"] == "readiness" and item["state"] == "index_unavailable"
               for item in corrupt_data["attention_items"])


def test_restored_and_retention_redacted_jobs_surface_exact_block_reasons_end_to_end(tmp_path, monkeypatch):
    import sqlite3
    import time
    from core import reranker
    from scripts.state_maintenance import backup_states, restore_states, retain_private_state

    reranker.reset_circuit_breaker()
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-r")
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(tmp_path / "absent_approvals.sqlite3"))
    monkeypatch.setattr(api, "readiness", SimpleNamespace(snapshot=lambda: {"status": "cold", "components": {}, "error_code": None}))

    # 1. Backup & restore real jobs: one running + one interrupted with safe checkpoints.
    live_jobs = JobStore(tmp_path / "live_jobs.sqlite3")
    try:
        j_run, _ = live_jobs.create("owner-r", "agent", {"query": "live-running"})
        live_jobs.claim("owner-r", j_run["id"])
        live_jobs.checkpoint("owner-r", j_run["id"], {"safe": True, "kind": "agent"})

        j_int, _ = live_jobs.create("owner-r", "agent", {"query": "live-interrupted"})
        live_jobs.claim("owner-r", j_int["id"])
        live_jobs.checkpoint("owner-r", j_int["id"], {"safe": True, "kind": "agent"})
        with sqlite3.connect(live_jobs.path) as db:
            db.execute("UPDATE jobs SET status='interrupted', error_code='process_interrupted' WHERE id=?", (j_int["id"],))

        backup_states({"jobs": live_jobs.path}, tmp_path / "backup", service_stopped=True)
    finally:
        live_jobs.close()

    report = restore_states(tmp_path / "backup", tmp_path / "restored", service_stopped=True)
    assert report["disabled_job_checkpoints"] == 2

    restored_path = tmp_path / "restored" / "jobs.sqlite3"
    restored_store = JobStore(restored_path)
    try:
        row_run = restored_store.get("owner-r", j_run["id"])
        assert row_run["status"] == "cancelled"
        assert row_run["resumable"] is False
        assert row_run["error_code"] == "restored_execution_disabled"
        assert row_run["resume_block_reason"] == "restored_execution_disabled"

        row_int = restored_store.get("owner-r", j_int["id"])
        assert row_int["status"] == "interrupted"
        assert row_int["resumable"] is False
        assert row_int["error_code"] == "restored_execution_disabled"
        assert row_int["resume_block_reason"] == "restored_execution_disabled"

        monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(restored_path))
        monkeypatch.setattr(api, "_jobs", JobManager(restored_store, lambda *a: {}))
        client = TestClient(api.app)

        api_run = client.get(f"/jobs/{j_run['id']}").json()
        assert api_run["resume_block_reason"] == "restored_execution_disabled"
        assert api_run["state_info"]["blocked_actions"][0]["reason"] == "restored_execution_disabled"
        assert "备份恢复已禁用" in api_run["state_info"]["next_step"]
        assert api_run["state_info"]["requires_human_attention"] is False

        api_int = client.get(f"/jobs/{j_int['id']}").json()
        assert api_int["resume_block_reason"] == "restored_execution_disabled"
        assert api_int["state_info"]["blocked_actions"][0]["reason"] == "restored_execution_disabled"
        assert "备份恢复已禁用" in api_int["state_info"]["next_step"]
        assert api_int["state_info"]["requires_human_attention"] is True

        summary = client.get("/system/state-summary").json()
        assert summary["jobs"]["counts"]["resumable"] == 0
        assert summary["jobs"]["counts"]["attention_required"] == 1
        assert summary["attention_required"] is True
    finally:
        restored_store.close()

    # 2. Offline retention redaction: old failed job becomes retention_redacted tombstone without nagging attention.
    retain_path = tmp_path / "retain_jobs.sqlite3"
    retain_store = JobStore(retain_path)
    try:
        j_old, _ = retain_store.create("owner-r", "agent", {"query": "old-failed"})
        retain_store.claim("owner-r", j_old["id"])
        retain_store.finish("owner-r", j_old["id"], "failed", error_code="RuntimeError")
        with sqlite3.connect(retain_path) as db:
            db.execute("UPDATE jobs SET updated=1 WHERE id=?", (j_old["id"],))
    finally:
        retain_store.close()

    res = retain_private_state(retain_path, "jobs", owner_id="owner-r", before=time.time() - 1, apply=True, service_stopped=True)
    assert res["changed"] == 1

    retain_store = JobStore(retain_path)
    try:
        redacted = retain_store.get("owner-r", j_old["id"])
        assert redacted["status"] == "failed"
        assert redacted["resumable"] is False
        assert redacted["error_code"] == "retention_redacted"
        assert redacted["resume_block_reason"] == "retention_redacted"

        monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(retain_path))
        monkeypatch.setattr(api, "_jobs", JobManager(retain_store, lambda *a: {}))
        client = TestClient(api.app)

        api_redacted = client.get(f"/jobs/{j_old['id']}").json()
        assert api_redacted["resume_block_reason"] == "retention_redacted"
        assert api_redacted["state_info"]["blocked_actions"][0]["reason"] == "retention_redacted"
        assert "脱敏清理" in api_redacted["state_info"]["next_step"]
        assert api_redacted["state_info"]["requires_human_attention"] is False

        summary = client.get("/system/state-summary").json()
        assert summary["jobs"]["counts"]["attention_required"] == 0
        assert summary["attention_required"] is False
    finally:
        retain_store.close()


def test_frontend_render_metadata_and_submission_recovery_retry_use_state_info(monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("requests")
    import frontend.app as app_mod

    warnings: list[str] = []
    infos: list[str] = []
    captions: list[str] = []

    class FakeSt:
        session_state: dict = {}

        def warning(self, text):
            warnings.append(str(text))

        def info(self, text):
            infos.append(str(text))

        def caption(self, text):
            captions.append(str(text))

        def error(self, text):
            raise AssertionError(f"Unexpected error: {text}")

        def expander(self, *a, **k):
            class _Ctx:
                def __enter__(self_inner):
                    return self_inner

                def __exit__(self_inner, *exc):
                    return False

            return _Ctx()

        def button(self, label, **k):
            return label == "使用原操作标识重试提交"

    fake_st = FakeSt()
    monkeypatch.setattr(app_mod, "st", fake_st)
    monkeypatch.setattr(app_mod, "render_context_metrics", lambda *a, **k: None)

    # 1. status='success' + completion_status='incomplete' MUST show warning using effective_state.
    app_mod._render_metadata({"status": "success", "completion_status": "incomplete"})
    assert len(warnings) == 1
    assert "回答未完整结束" in warnings[0] and "incomplete" in warnings[0]
    assert not infos

    # 2. status='success' + pending_approval_ids MUST show approval notice.
    warnings.clear()
    app_mod._render_metadata({"status": "success", "completion_status": "complete", "pending_approval_ids": ["appr-7"]})
    assert not warnings
    assert len(infos) == 1
    assert "审批" in infos[0]

    # 3. Clean complete success emits neither warning nor approval info.
    infos.clear()
    app_mod._render_metadata({"status": "success", "completion_status": "complete"})
    assert not warnings and not infos

    # 4. _render_submission_recovery retry path includes job state_info['label'].
    fake_st.session_state["unconfirmed_submission"] = {
        "session_id": "s-retry",
        "operation_key": "op-retry-1",
        "query": "hello",
    }
    monkeypatch.setattr(
        app_mod,
        "_post",
        lambda path, payload, **k: {"id": "job-retry-1", "kind": "agent", "status": "queued"},
    )
    app_mod._render_submission_recovery()
    assert any("排队中" in msg and "上次任务已提交" in msg for msg in infos)
    assert "unconfirmed_submission" not in fake_st.session_state


def test_chat_stream_outer_exception_event_attaches_state_info(monkeypatch):
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-stream")

    def boom_slot():
        raise RuntimeError("admission unavailable")

    monkeypatch.setattr(api.admission, "slot", boom_slot)
    client = TestClient(api.app)
    with client.stream("POST", "/chat/stream", json={"query": "hi", "session_id": "sid-err"}) as resp:
        assert resp.status_code == 200
        lines = [line for line in resp.iter_lines() if line.startswith("data: ")]

    assert lines[-1] == "data: [DONE]"
    payloads = [json.loads(line[6:]) for line in lines if line != "data: [DONE]"]
    assert payloads
    err_event = payloads[-1]
    assert "error" in err_event
    meta = err_event["metadata"]
    assert meta["status"] == "error"
    assert meta["completion_status"] == "error"
    assert meta["state_info"]["machine"] == "agent_run"
    assert meta["state_info"]["state"] == "error"
    assert meta["state_info"]["is_terminal"] is True


def test_mailbox_view_schedule_helpers_consume_resolve_state_info():
    import frontend.mailbox_view as mv

    # 1. _sync_description uses embedded state_info when present and falls back to describe_mail_schedule_state.
    custom = {
        "enabled": True,
        "worker_enabled": True,
        "state": "waiting",
        "state_info": {"label": "自定义标签", "effective_state": "worker_disabled", "next_step": "自定义提示"},
    }
    assert mv._sync_description(custom) == "自定义标签"
    assert mv._sync_description({"enabled": True, "worker_enabled": False, "state": "waiting"}) == "后台同步服务未启用"
    assert "连续失败已暂停" in mv._sync_description({"enabled": True, "worker_enabled": True, "state": "blocked"})
    assert "每 5 分钟检查" in mv._sync_description({"enabled": True, "worker_enabled": True, "state": "waiting", "interval_seconds": 300})
    assert mv._sync_description({"enabled": False, "state": "disabled"}) == "自动同步未开启"

    # 2. _render_sync_progress uses resolve_state_info for both polling decision and warning text.
    recorded_warnings: list[str] = []
    recorded_run_every: list[object] = []

    class FakeSt:
        session_state: dict = {}

        def fragment(self, *, run_every=None):
            recorded_run_every.append(run_every)
            return lambda fn: fn

        def warning(self, text):
            recorded_warnings.append(str(text))

        def caption(self, text):
            pass

        def info(self, text):
            pass

        def button(self, *a, **k):
            return False

        def rerun(self):
            pass

    mv._render_sync_progress(
        FakeSt(),
        lambda *a, **k: None,
        "a" * 32,
        {"enabled": True, "worker_enabled": False, "state": "waiting"},
    )
    assert recorded_run_every == [None]
    assert any("后台自动同步服务未启用" in w for w in recorded_warnings)

    recorded_run_every.clear()
    mv._render_sync_progress(
        FakeSt(),
        lambda *a, **k: None,
        "a" * 32,
        {"enabled": True, "worker_enabled": True, "state": "running"},
    )
    assert recorded_run_every == [2]

    # 3. _render_inbox emits warning driven by schedule state_info effective_state (blocked & worker_disabled).
    for sched, expected_substr in (
        ({"enabled": True, "worker_enabled": False, "state": "waiting"}, "后台同步服务未启用"),
        ({"enabled": True, "worker_enabled": True, "state": "blocked"}, "连续失败已暂停"),
        ({"enabled": True, "worker_enabled": True, "state": "waiting",
          "state_info": {"label": "自定义阻断", "effective_state": "blocked", "next_step": "请检查"}}, "自定义阻断"),
    ):
        inbox_warnings: list[str] = []

        class _Ctx:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class InboxFakeSt:
            session_state: dict = {}

            def container(self, *a, **k):
                return _Ctx()

            def columns(self, spec, **k):
                n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
                return [_Ctx() for _ in range(n)]

            def title(self, *a, **k):
                pass

            def caption(self, *a, **k):
                pass

            def button(self, *a, **k):
                return False

            def warning(self, text):
                inbox_warnings.append(str(text))

            def error(self, text):
                pass

            def form(self, *a, **k):
                return _Ctx()

            def text_input(self, *a, **k):
                return ""

            def form_submit_button(self, *a, **k):
                return False

            def popover(self, *a, **k):
                return _Ctx()

            def multiselect(self, *a, **k):
                return []

            def checkbox(self, *a, **k):
                return False

        mv._render_inbox(
            InboxFakeSt(),
            lambda path, **k: None,
            lambda *a, **k: {},
            {"id": "a" * 32},
            sched,
            {"parsed": 0, "failed": 0, "not_downloaded": 0, "folders": [], "ai_index": {}},
        )
        assert any(expected_substr in w and "同步与设置" in w for w in inbox_warnings)


def test_mail_search_index_lifecycle_and_report_state_info(tmp_path, monkeypatch):
    import sqlite3
    from core import mail_search
    from core.mail_accounts import MailAccountStore, get_data_dir
    from core.mail_sync import MailSyncStore
    from api import mailbox_routes

    # 1. Direct FTS5 lifecycle: not_ready -> ready -> incomplete -> ready.
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            "CREATE TABLE messages (key TEXT PRIMARY KEY, folder TEXT, present INTEGER, status TEXT, flags TEXT, email TEXT)"
        )
        email_doc = {"subject": "Invoice 42", "sender": "alice@example.test", "recipients": [], "body": "Payment due", "body_format": "plain", "date": "2026-01-01"}
        conn.execute(
            "INSERT INTO messages VALUES ('k1', 'INBOX', 1, 'parsed', '[]', ?)",
            (json.dumps(email_doc),),
        )
        s0 = mail_search.status(conn)
        assert s0["status"] == "not_ready"
        assert s0["status"] in MAIL_SEARCH_INDEX_MACHINE.states
        info0 = describe_mail_search_index_state(s0)
        assert info0["requires_human_attention"] is True
        assert info0["allowed_actions"]

        mail_search.ensure(conn)
        s1 = mail_search.status(conn)
        assert s1["status"] == "ready"
        MAIL_SEARCH_INDEX_MACHINE.validate_transition(s0["status"], s1["status"], action="ensure_rebuild")
        info1 = describe_mail_search_index_state(s1)
        assert info1["requires_human_attention"] is False
        assert "1 封邮件" in info1["next_step"]

        # Simulate a present parsed message missing from FTS -> incomplete.
        conn.execute(
            "INSERT INTO messages VALUES ('k2', 'INBOX', 1, 'parsed', '[]', ?)",
            (json.dumps({**email_doc, "subject": "Invoice 43"}),),
        )
        s2 = mail_search.status(conn)
        assert s2["status"] == "incomplete" and s2["missing_count"] == 1
        MAIL_SEARCH_INDEX_MACHINE.validate_transition(s1["status"], s2["status"], action="detect_missing_coverage")
        info2 = describe_mail_search_index_state(s2)
        assert info2["requires_human_attention"] is True
        assert "1 封" in info2["next_step"]

        mail_search.update(conn, "k2", {**email_doc, "subject": "Invoice 43"})
        s3 = mail_search.status(conn)
        assert s3["status"] == "ready"
        MAIL_SEARCH_INDEX_MACHINE.validate_transition(s2["status"], s3["status"], action="upsert_message")
    finally:
        conn.close()

    # 2. /mailboxes/{id}/report attaches local_search.state_info.
    class FakeProtector:
        def protect(self, data, entropy):
            return b"enc:" + data

        def unprotect(self, data, entropy):
            return data[4:]

    accounts_path = tmp_path / "mail_accounts.sqlite3"
    imap_root = tmp_path / "imap"
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-search")
    monkeypatch.setattr(cfg, "MAIL_ACCOUNTS_PATH", str(accounts_path))
    monkeypatch.setattr(cfg, "IMAP_DATA_ROOT", str(imap_root))
    monkeypatch.setattr(cfg, "MAIL_AI_INDEX_ENABLED", False)
    monkeypatch.setattr(mailbox_routes._mail_accounts_mod, "WindowsDPAPIProtector", FakeProtector)
    mailbox_routes.clear_store_caches()
    try:
        acc_store = MailAccountStore(accounts_path, protector=FakeProtector())
        account = acc_store.upsert("owner-search", "tester@163.com", "synthetic-code", "Tester")
        acc_store.close()
        box = MailSyncStore(get_data_dir(imap_root, "owner-search", account["id"]), account["id"])
        box.close()

        client = TestClient(api.app)
        rep = client.get(f"/mailboxes/{account['id']}/report")
        assert rep.status_code == 200
        body = rep.json()
        ls_info = body["local_search"]["state_info"]
        assert ls_info["machine"] == "mail_search_index"
        assert ls_info["state"] == "ready"
        assert ls_info["requires_human_attention"] is False
    finally:
        mailbox_routes.clear_store_caches()


def test_runtime_validate_transition_enforcement_across_stores(tmp_path, monkeypatch):
    import sqlite3
    from agents.approvals import ApprovalPreconditionError
    from core import mail_index, reranker
    from core.mail_accounts import MailAccountStore, get_data_dir
    from core.mail_schedule import MailScheduleStore, MailScheduler
    from core.mail_sync import MailSyncStore

    # 1. ApprovalStore _complete & _record_failure (precondition_failed + mark_unknown).
    astore = ApprovalStore(tmp_path / "enforce_approvals.sqlite3")
    try:
        a_ok = astore.create("send_email", {"to": ["a@b.c"], "subject": "ok", "body": "b"}, owner_id="owner")
        done = astore.approve(a_ok["approval_id"], owner_id="owner")
        assert done["status"] == "approved" and done["execution_state"] == "succeeded"

        a_pre = astore.create("send_email", {"to": ["a@b.c"], "subject": "pre", "body": "b"}, owner_id="owner")
        with pytest.raises(ApprovalPreconditionError):
            astore.approve(
                a_pre["approval_id"],
                owner_id="owner",
                executor=lambda _: (_ for _ in ()).throw(ApprovalPreconditionError("binding changed")),
            )
        failed = astore.get(a_pre["approval_id"], owner_id="owner")
        assert failed["status"] == "failed" and failed["execution_state"] == "not_started"
    finally:
        astore._pool.close()

    # 2. Reranker circuit breaker full cycle: closed -> open -> half_open -> open (abort & fail) -> closed -> reset.
    reranker.reset_circuit_breaker()
    monkeypatch.setattr(cfg, "RERANKER_COOLDOWN_SECONDS", 10.0)
    try:
        for _ in range(3):
            ticket = reranker._claim_attempt()
            assert ticket is not None and ticket[1] is False
            reranker._finish_attempt(ticket, False)
        assert reranker.get_circuit_breaker_state()["state"] == "open"
        assert reranker._claim_attempt() is None

        # Cooldown expires -> enter_half_open -> probe_aborted -> open.
        reranker._open_until = 0.0001
        probe1 = reranker._claim_attempt()
        assert probe1 is not None and probe1[1] is True
        assert reranker.get_circuit_breaker_state()["state"] == "half_open"
        reranker._finish_attempt(probe1, None)
        assert reranker.get_circuit_breaker_state()["state"] == "open"

        # Cooldown expires -> enter_half_open -> trip_open (failure) -> open.
        reranker._open_until = 0.0001
        probe2 = reranker._claim_attempt()
        assert probe2 is not None and probe2[1] is True
        reranker._finish_attempt(probe2, False)
        assert reranker.get_circuit_breaker_state()["state"] == "open"

        # Cooldown expires -> enter_half_open -> probe_succeeded -> closed.
        reranker._open_until = 0.0001
        probe3 = reranker._claim_attempt()
        assert probe3 is not None and probe3[1] is True
        reranker._finish_attempt(probe3, True)
        assert reranker.get_circuit_breaker_state()["state"] == "closed"
    finally:
        reranker.reset_circuit_breaker()

    # 3. mail_index runtime transition enforcement (crash recovery from running, failure -> error, invalid state rejected).
    class FakeProtector:
        def protect(self, data, entropy):
            return b"enc:" + data

        def unprotect(self, data, entropy):
            return data[4:]

    acc_path = tmp_path / "idx_accounts.sqlite3"
    imap_root = tmp_path / "idx_imap"
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-idx")
    monkeypatch.setattr(cfg, "MAIL_ACCOUNTS_PATH", str(acc_path))
    monkeypatch.setattr(cfg, "IMAP_DATA_ROOT", str(imap_root))
    monkeypatch.setattr(cfg, "MAIL_AI_INDEX_ENABLED", True)
    import core.mail_accounts as ma_mod
    monkeypatch.setattr(ma_mod, "WindowsDPAPIProtector", FakeProtector)
    acc_store = MailAccountStore(acc_path, protector=FakeProtector())
    account = acc_store.upsert("owner-idx", "idx@163.com", "synthetic-code", "Idx")
    acc_store.close()
    box = MailSyncStore(get_data_dir(imap_root, "owner-idx", account["id"]), account["id"])
    try:
        # Stuck 'running' from prior crash recovers cleanly under sync_lock -> ready.
        mail_index._save(box, {"state": "running", "updated": 1.0})
        monkeypatch.setattr(
            mail_index,
            "build_index",
            lambda snap, **kw: kw["on_complete"]({"generation": "c" * 32}),
        )
        monkeypatch.setattr(mail_index.index_manifest, "read_active_manifest", lambda: {"generation": "c" * 32})
        res = mail_index.index_mailbox("owner-idx", box)
        assert res["state"] == "ready"

        # Corrupted stored state is rejected by validate_transition before overwriting.
        mail_index._save(box, {"state": "corrupted_state", "updated": 1.0})
        with pytest.raises(InvalidStateTransition):
            mail_index.index_mailbox("owner-idx", box)
    finally:
        box.close()

    # 4. MailScheduler runtime transition enforcement (dispatch -> complete, pre-dispatch failure -> block).
    sched_store = MailScheduleStore(tmp_path / "enforce_sched.sqlite3")
    jstore = JobStore(tmp_path / "enforce_sched_jobs.sqlite3")
    try:
        aid = "b" * 32
        now_box = [1000.0]
        sched_store.upsert("owner-s", aid, enabled=True, folders=["INBOX"], interval_seconds=60, max_messages=10)
        jm = SimpleNamespace(
            store=jstore,
            submit=lambda owner, kind, req, op_key: jstore.create(owner, kind, req, op_key)[0],
        )
        scheduler = MailScheduler(
            sched_store,
            lambda: jm,
            lambda o, a, f, m: {"account_id": a, "credential_version": 1, "folders": f, "max_messages": m, "retry_failed": False},
            clock=lambda: now_box[0],
        )
        # First tick dispatches waiting -> active; mark job succeeded; second tick completes active -> waiting.
        scheduler.tick()
        active_row = sched_store.get("owner-s", aid)
        assert active_row["state"] == "active"
        jstore.claim("owner-s", active_row["last_job_id"])
        jstore.finish("owner-s", active_row["last_job_id"], "succeeded", result={"last_run": {"failed": 0}, "remaining_eligible": 0})
        scheduler.tick()
        assert sched_store.get("owner-s", aid)["state"] == "waiting"

        # Repeated request_factory failures transition waiting -> waiting and finally -> blocked at 8 failures.
        failing_scheduler = MailScheduler(
            sched_store,
            lambda: jm,
            lambda *a: (_ for _ in ()).throw(RuntimeError("auth_err")),
            clock=lambda: now_box[0],
        )
        for _ in range(8):
            now_box[0] += 4000.0
            failing_scheduler.tick()
        assert sched_store.get("owner-s", aid)["state"] == "blocked"
    finally:
        sched_store.close()
        jstore.close()

    # 5. SessionRepository task_fact & context_event_change transition integrity (no terminal overwrites).
    repo = SessionRepository(tmp_path / "enforce_sessions.sqlite3")
    repo.append_turns(
        "owner",
        "s-term",
        [{"turn_id": "t1", "query": "预算改成5000，再改成3000", "answer": "好的", "include_in_context": True}],
        expected_revision=0,
    )
    repo.set_task_fact("owner", "s-term", "budget", "10000", source_turn_id="t1", expected_version=0, explicit_user=True)
    # Correction 1 -> active event change for budget.
    repo.record_current_request("owner", "s-term", text="预算改为5000", request_id="ev-1")
    # Correction 2 -> supersedes ev-1 and creates active ev-2.
    repo.record_current_request("owner", "s-term", text="预算改为3000", request_id="ev-2")
    # Explicit fact save resolves ONLY active ev-2; terminal ev-1 must remain 'superseded'!
    repo.set_task_fact("owner", "s-term", "budget", "3000", source_turn_id="t1", expected_version=1, explicit_user=True)
    with sqlite3.connect(repo.path) as db:
        rows = dict(db.execute("SELECT event_id, status FROM context_event_changes WHERE fact_key='budget'").fetchall())
    assert rows == {"ev-1": "superseded", "ev-2": "resolved"}

    # Subsequent correction 3 must NOT overwrite terminal ev-2 ('resolved') to 'superseded'!
    repo.record_current_request("owner", "s-term", text="预算改为2000", request_id="ev-3")
    with sqlite3.connect(repo.path) as db:
        rows_after = dict(db.execute("SELECT event_id, status FROM context_event_changes WHERE fact_key='budget'").fetchall())
    assert rows_after == {"ev-1": "superseded", "ev-2": "resolved", "ev-3": "active"}

    # Confirming a candidate validates candidate -> active via confirm_task_fact.
    cand = repo.set_task_fact("owner", "s-term", "language", "中文", source_turn_id="t1", expected_version=0, status="candidate")
    assert cand["status"] == "candidate"
    confirmed = repo.confirm_task_fact("owner", "s-term", "language", expected_version=1, source_turn_id="t1", explicit_user=True)
    assert confirmed["status"] == "active"


# ── 6. Adversarial Edge Cases (Stale state_info, Legacy Index, Guards) ────────

def test_stream_accumulator_refreshes_stale_state_info_and_resolve_detects_mismatch():
    from frontend.client import StreamAccumulator

    # 1. Server emits success state_info, then stream drops before [DONE].
    acc = StreamAccumulator()
    acc.feed({"token": "partial answer"})
    acc.feed({
        "metadata": {
            "status": "success",
            "completion_status": "complete",
            "state_info": describe_agent_run_state({"status": "success", "completion_status": "complete"}),
        }
    })
    res = acc.result()
    assert res["metadata"]["status"] == "incomplete"
    assert res["metadata"]["completion_status"] == "incomplete"
    assert res["metadata"]["state_info"]["effective_state"] == "incomplete"
    assert res["metadata"]["state_info"]["requires_human_attention"] is True

    # 2. Direct resolve_state_info guard detects mutated status disagreeing with embedded state_info.
    stale_payload = {
        "status": "incomplete",
        "completion_status": "incomplete",
        "state_info": {
            "machine": "agent_run",
            "state": "success",
            "effective_state": "success",
            "label": "已完成",
            "next_step": "回答已完成。",
        },
    }
    resolved = resolve_state_info(
        stale_payload,
        describe_agent_run_state,
        required_keys=("label", "next_step", "effective_state"),
    )
    assert resolved["effective_state"] == "incomplete"
    assert resolved["label"] == "回答未完整结束"


def test_frontend_render_metadata_warns_on_stream_accumulator_incomplete_state_info(monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("requests")
    import frontend.app as app_mod
    from frontend.client import StreamAccumulator

    acc = StreamAccumulator()
    acc.feed({"token": "partial answer"})
    acc.feed({
        "metadata": {
            "status": "success",
            "completion_status": "complete",
            "state_info": describe_agent_run_state({"status": "success", "completion_status": "complete"}),
        }
    })
    res = acc.result()

    warnings: list[str] = []

    class FakeSt:
        session_state: dict = {}

        def warning(self, text):
            warnings.append(str(text))

        def info(self, text):
            pass

        def caption(self, text):
            pass

    monkeypatch.setattr(app_mod, "st", FakeSt())
    monkeypatch.setattr(app_mod, "render_context_metrics", lambda *a, **k: None)
    app_mod._render_metadata(res["metadata"])
    assert len(warnings) == 1
    assert "incomplete" in warnings[0]


def test_mail_index_handles_disabled_missing_and_malformed_meta_safely(tmp_path, monkeypatch):
    from core import mail_index
    from core.mail_accounts import MailAccountStore, get_data_dir
    from core.mail_sync import MailSyncStore

    class FakeProtector:
        def protect(self, data, entropy):
            return b"enc:" + data

        def unprotect(self, data, entropy):
            return data[4:]

    acc_path = tmp_path / "mi_accounts.sqlite3"
    imap_root = tmp_path / "mi_imap"
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-mi")
    monkeypatch.setattr(cfg, "MAIL_ACCOUNTS_PATH", str(acc_path))
    monkeypatch.setattr(cfg, "IMAP_DATA_ROOT", str(imap_root))
    monkeypatch.setattr(cfg, "MAIL_AI_INDEX_ENABLED", True)
    import core.mail_accounts as ma_mod
    monkeypatch.setattr(ma_mod, "WindowsDPAPIProtector", FakeProtector)

    acc_store = MailAccountStore(acc_path, protector=FakeProtector())
    account = acc_store.upsert("owner-mi", "mi@163.com", "synthetic-code", "MI")
    acc_store.close()

    box = MailSyncStore(get_data_dir(imap_root, "owner-mi", account["id"]), account["id"])
    try:
        monkeypatch.setattr(
            mail_index,
            "build_index",
            lambda snap, **kw: kw["on_complete"]({"generation": "e" * 32}),
        )
        monkeypatch.setattr(mail_index.index_manifest, "read_active_manifest", lambda: {"generation": "e" * 32})

        # 1. Previously stored 'disabled' cleanly enables -> not_started -> running -> ready.
        mail_index._save(box, {"state": "disabled", "updated": 1.0})
        assert mail_index.index_status(box)["state"] == "not_started"
        res_enabled = mail_index.index_mailbox("owner-mi", box)
        assert res_enabled["state"] == "ready"

        # 2. Missing 'state' key defaults to not_started and indexes cleanly.
        mail_index._save(box, {"updated": 2.0})
        assert mail_index.index_status(box)["state"] == "not_started"
        assert mail_index.index_mailbox("owner-mi", box)["state"] == "ready"

        # 3. Malformed or non-dict meta JSON reports unavailable and recovers on next index.
        with box.db() as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", ("ai_index", "{bad-json"))
        assert mail_index.index_status(box)["state"] == "unavailable"
        assert mail_index.index_mailbox("owner-mi", box)["state"] == "ready"

        with box.db() as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", ("ai_index", "[]"))
        assert mail_index.index_status(box)["state"] == "unavailable"
        assert mail_index.index_mailbox("owner-mi", box)["state"] == "ready"
    finally:
        box.close()


def test_state_summary_handles_null_manifest_config_and_legacy_chroma_readonly(tmp_path, monkeypatch):
    import hashlib
    import sqlite3
    from core import index_manifest, reranker

    reranker.reset_circuit_breaker()
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-leg")
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(tmp_path / "absent_approvals.sqlite3"))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(tmp_path / "absent_jobs.sqlite3"))
    monkeypatch.setattr(api, "_jobs", None)
    monkeypatch.setattr(
        api,
        "readiness",
        SimpleNamespace(snapshot=lambda: {"status": "ready", "components": {"embedding": "initialized"}, "error_code": None}),
    )

    client = TestClient(api.app)

    # 1. Manifest with configuration=null must NOT crash with HTTP 500 -> returns index_unavailable.
    null_cfg_dir = tmp_path / "chroma_null_cfg"
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(null_cfg_dir))
    index_manifest.clear_manifest_cache()
    gen = {
        "generation": "d" * 32,
        "collection": "idx_" + "d" * 32,
        "status": "ready",
        "chunk_count": 3,
        "email_count": 2,
        "config_fingerprint": index_manifest.configuration_fingerprint(),
        "configuration": None,
    }
    index_manifest.write_generation(gen)
    digest = hashlib.sha256(index_manifest.canonical_bytes(gen)).hexdigest()
    index_manifest.atomic_json(index_manifest.root_path() / "active.json", {"generation": "d" * 32, "manifest_sha256": digest})
    index_manifest.clear_manifest_cache()

    resp_null = client.get("/system/state-summary")
    assert resp_null.status_code == 200
    data_null = resp_null.json()
    assert data_null["readiness"]["state_info"]["effective_state"] == "index_unavailable"
    assert data_null["attention_required"] is True

    # 2. Legacy pre-manifest ChromaDB without active.json -> detected read-only as index_rebuild_required.
    legacy_dir = tmp_path / "chroma_legacy"
    legacy_dir.mkdir()
    legacy_db = legacy_dir / "chroma.sqlite3"
    conn = sqlite3.connect(legacy_db)
    try:
        conn.execute("CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT)")
        conn.execute("CREATE TABLE segments (id TEXT PRIMARY KEY, collection TEXT)")
        conn.execute("CREATE TABLE embeddings (id INTEGER PRIMARY KEY, segment_id TEXT)")
        conn.execute("INSERT INTO collections VALUES ('col1', ?)", (cfg.CHROMA_COLLECTION,))
        conn.execute("INSERT INTO segments VALUES ('seg1', 'col1')")
        conn.execute("INSERT INTO embeddings VALUES (1, 'seg1')")
        conn.commit()
    finally:
        conn.close()

    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(legacy_dir))
    index_manifest.clear_manifest_cache()
    resp_leg = client.get("/system/state-summary")
    assert resp_leg.status_code == 200
    data_leg = resp_leg.json()
    assert data_leg["readiness"]["index"]["compatibility_status"] == "legacy"
    assert data_leg["readiness"]["index"]["requires_rebuild"] is True
    assert data_leg["readiness"]["index"]["chunk_count"] == 1
    assert data_leg["readiness"]["state_info"]["effective_state"] == "index_rebuild_required"
    assert any(a["endpoint"] == "POST /jobs/index" for a in data_leg["readiness"]["state_info"]["allowed_actions"])
    assert data_leg["attention_required"] is True
    assert any(
        item["machine"] == "readiness" and item["state"] == "index_rebuild_required" and item["endpoint"] == "POST /jobs/index"
        for item in data_leg["attention_items"]
    )
    assert not (legacy_dir / "index_manifests").exists()
    assert not (legacy_dir / "chroma.sqlite3-wal").exists()


def test_job_resume_enforces_block_reason_and_chat_stream_timeout_attaches_state_info(tmp_path, monkeypatch):
    import queue
    import sqlite3
    import threading
    from core.jobs import JobConflict

    # 1. JobStore.resume must reject blocked error codes even if a safe checkpoint exists.
    jstore = JobStore(tmp_path / "resume_guard.sqlite3")
    try:
        for block_code in ("restored_execution_disabled", "retention_redacted", "session_invalidated"):
            j, _ = jstore.create("owner-g", "agent", {"query": f"q-{block_code}"})
            jstore.claim("owner-g", j["id"])
            jstore.checkpoint("owner-g", j["id"], {"safe": True, "kind": "agent"})
            jstore.recover_interrupted()
            with sqlite3.connect(jstore.path) as db:
                db.execute("UPDATE jobs SET error_code=? WHERE id=?", (block_code, j["id"]))
            row = jstore.get("owner-g", j["id"])
            assert row["resumable"] is False
            assert row["resume_block_reason"] == block_code
            with pytest.raises(JobConflict):
                jstore.resume("owner-g", j["id"])

        # Restored & retention-redacted succeeded jobs emit accurate non-cancel next_step.
        restored_done = describe_job_state({"status": "succeeded", "cancel_requested": True, "error_code": "restored_execution_disabled"})
        assert "备份恢复" in restored_done["next_step"]
        redacted_done = describe_job_state({"status": "succeeded", "error_code": "retention_redacted"})
        assert "脱敏清理" in redacted_done["next_step"]
    finally:
        jstore.close()

    # 2. describe_agent_run_state never instructs retry when pending approvals exist.
    for st_name in ("partial", "max_steps_reached", "timeout", "error"):
        info = describe_agent_run_state({"status": st_name, "pending_approval_ids": ["a1"]})
        assert info["safe_to_retry"] is False
        assert "审批待办" in info["next_step"]
        assert "后再重试" not in info["next_step"]

    # 3. /chat/stream event_generator stopped/timeout frame attaches metadata.state_info.
    class FinishedWorker(threading.Thread):
        def __init__(self, **kwargs):
            super().__init__(target=lambda: None, daemon=True)

        def start(self):
            super().start()
            self.join(10)

    class EmptyQueue(queue.Queue):
        def get(self, block=True, timeout=None):
            raise queue.Empty

    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-t")
    monkeypatch.setattr(cfg, "AGENT_RUN_TIMEOUT", 120)
    monkeypatch.setattr(api, "threading", SimpleNamespace(Event=threading.Event, Thread=FinishedWorker))
    monkeypatch.setattr(api, "queue", SimpleNamespace(Queue=EmptyQueue, Empty=queue.Empty, Full=queue.Full))

    resp = TestClient(api.app).post("/chat/stream", json={"session_id": "sid-stop", "query": "hello"})
    assert resp.status_code == 200
    assert "Stream stopped or timed out" in resp.text
    assert "data: [DONE]" not in resp.text
    data_lines = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: {")]
    assert len(data_lines) == 1
    meta = data_lines[0]["metadata"]
    assert meta["state_info"]["machine"] == "agent_run"
    assert meta["state_info"]["state"] in {"timeout", "error"}
    assert meta["state_info"]["requires_human_attention"] is True


def test_mailbox_ai_index_corrupt_state_mail_search_partial_and_task_fact_reactivation(tmp_path):
    import frontend.mailbox_view as mv

    # 1. _render_ai_index surfaces warning on unrecognized state via resolve_state_info.
    warnings: list[str] = []
    captions: list[str] = []

    class FakeSt:
        def warning(self, text):
            warnings.append(str(text))

        def caption(self, text):
            captions.append(str(text))

    mv._render_ai_index(FakeSt(), {"state": "corrupted_value", "enabled": False})
    assert len(warnings) == 1
    assert not captions

    # 2. MAIL_SEARCH_INDEX_MACHINE allows incomplete -> incomplete for single-message updates.
    MAIL_SEARCH_INDEX_MACHINE.validate_transition("incomplete", "incomplete", action="upsert_message")
    MAIL_SEARCH_INDEX_MACHINE.validate_transition("incomplete", "incomplete", action="remove_message")

    # 3. TASK_FACT_MACHINE & SessionRepository allow re-activating/revoking after superseded/revoked
    #    and interleaving active + candidate -> active.
    TASK_FACT_MACHINE.validate_transition("superseded", "active", action="set_fact")
    TASK_FACT_MACHINE.validate_transition("revoked", "active", action="set_fact")
    TASK_FACT_MACHINE.validate_transition("superseded", "revoked", action="revoke")

    repo = SessionRepository(tmp_path / "fact_reactivate.sqlite3")
    try:
        repo.append_turns(
            "owner",
            "s-react",
            [{"turn_id": "t1", "query": "预算1000", "answer": "好的", "include_in_context": True}],
            expected_revision=0,
        )
        repo.set_task_fact("owner", "s-react", "budget", "1000", source_turn_id="t1", expected_version=0, explicit_user=True)
        repo.revoke_task_fact("owner", "s-react", "budget", source_turn_id="t1", expected_version=1, explicit_user=True)
        v3 = repo.set_task_fact("owner", "s-react", "budget", "2000", source_turn_id="t1", expected_version=2, explicit_user=True)
        assert v3["status"] == "active"
        v4 = repo.set_task_fact("owner", "s-react", "budget", "3000", source_turn_id="t1", expected_version=3, status="candidate")
        assert v4["status"] == "candidate"
        v5 = repo.set_task_fact("owner", "s-react", "budget", "4000", source_turn_id="t1", expected_version=4, explicit_user=True)
        assert v5["status"] == "active"
        history = [(r["version"], r["status"]) for r in repo.task_facts("owner", "s-react", include_history=True)]
        assert history == [(1, "superseded"), (2, "revoked"), (3, "superseded"), (4, "superseded"), (5, "active")]
    finally:
        repo.close()


# ── 5. Follow-up Hardening Verification (P1-1 through P2-3) ───────────────────

def test_approval_endpoints_reuse_store_and_release_windows_handles_on_path_switch(tmp_path, monkeypatch):
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    from agents.mail_providers import MailProviderError

    dir_a = tmp_path / "approvals_dir_a"
    dir_b = tmp_path / "approvals_dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    path_a = dir_a / "approvals.sqlite3"
    path_b = dir_b / "approvals.sqlite3"

    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-p11")
    monkeypatch.setattr(cfg, "MAIL_PROVIDER", "simulated")
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(path_a))
    api.clear_approval_store_cache()

    # Seed three approvals and close seed store explicitly.
    seed = ApprovalStore(path_a)
    try:
        a_approve = seed.create("send_email", {"to": ["a@example.test"], "subject": "ok", "body": "b"}, owner_id="owner-p11")
        a_reject = seed.create("send_email", {"to": ["b@example.test"], "subject": "rej", "body": "b"}, owner_id="owner-p11")
        a_reconcile = seed.create("send_email", {"to": ["c@example.test"], "subject": "rec", "body": "b"}, owner_id="owner-p11")
    finally:
        seed.close()

    # Verify _approval_store() reuses the same cached instance across consecutive calls
    # and deterministically closes thread connections on context exit.
    with api._approval_store() as s1:
        s1.list_page(owner_id="owner-p11")
    with api._approval_store() as s2:
        assert s1 is s2
        s2.list_page(owner_id="owner-p11")
    assert len(s1._pool._conns) == 0

    # Exercise all 4 approval endpoints without a TestClient lifespan context manager.
    client = TestClient(api.app)
    listed = client.get("/agent/approvals")
    assert listed.status_code == 200
    assert len(listed.json()["approvals"]) == 3

    approved = client.post(f"/agent/approvals/{a_approve['approval_id']}/approve", json={"note": "ok"})
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"

    rejected = client.post(f"/agent/approvals/{a_reject['approval_id']}/reject", json={"note": "no"})
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"

    class BrokenProvider:
        def execute_approval(self, item):
            raise MailProviderError("simulated remote failure")

    with patch.object(api, "create_mail_provider_from_settings", return_value=BrokenProvider()):
        failed_exec = client.post(f"/agent/approvals/{a_reconcile['approval_id']}/approve", json={"note": "try"})
    assert failed_exec.status_code == 502

    reconciled = client.post(
        f"/agent/approvals/{a_reconcile['approval_id']}/reconcile",
        json={
            "outcome": "succeeded",
            "evidence": "found draft in mailbox",
            "expected_payload_hash": a_reconcile["payload_hash"],
            "result": {"draft_id": "draft-p11", "sent": False},
            "execution_stopped": False,
        },
    )
    assert reconciled.status_code == 200
    assert reconciled.json()["status"] == "approved"

    # Concurrent polling across 8 threads on dir_a must also release all handles cleanly.
    with ThreadPoolExecutor(max_workers=8) as pool:
        statuses = list(pool.map(lambda _: client.get("/agent/approvals").status_code, range(24)))
    assert statuses == [200] * 24

    # Immediately switch APPROVAL_STORE_PATH and remove dir_a BEFORE touching dir_b:
    # must succeed with zero WinError 32 / PermissionError on Windows.
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(path_b))
    shutil.rmtree(dir_a)
    assert not dir_a.exists()

    # Subsequent request hits fresh dir_b cleanly without cross-store bleed.
    fresh_list = client.get("/agent/approvals")
    assert fresh_list.status_code == 200
    assert fresh_list.json()["approvals"] == []
    shutil.rmtree(dir_b)
    assert not dir_b.exists()
    api.clear_approval_store_cache()


def test_frontend_reconcile_form_blocks_not_executed_and_prefills_observed_draft_id():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    pytest.importorskip("requests")
    app_path = ROOT / "frontend" / "app.py"
    posted_reconciles: list[tuple[str, dict]] = []

    def ok(value):
        return SimpleNamespace(ok=True, status_code=200, json=lambda: value, raise_for_status=lambda: None)

    def make_fake_get(approvals_list):
        def fake_get(url, **kwargs):
            if url.endswith("/health"):
                return ok({"status": "ok"})
            if url.endswith("/mailboxes"):
                return ok({"accounts": []})
            if url.endswith("/index/status"):
                return ok({"email_count": 1, "chunk_count": 2})
            if url.endswith("/agent/approvals"):
                return ok({"approvals": approvals_list, "next_cursor": None})
            return ok({"sessions": [], "facts": [], "turns": []})
        return fake_get

    def fake_post(url, **kwargs):
        if url.endswith("/reconcile"):
            body = kwargs.get("json") or {}
            posted_reconciles.append((url, body))
            return ok({
                "approval_id": "appr-obs-1",
                "status": "approved",
                "execution_state": "succeeded",
                "result": body.get("result"),
            })
        return ok({})

    # 1. Unknown approval WITH observed result.draft_id -> blocks '已确认没有执行' & prefills draft_id.
    observed_item = {
        "approval_id": "appr-obs-1",
        "status": "unknown",
        "execution_state": "unknown",
        "payload_hash": "b" * 64,
        "payload": {
            "to": ["alice@example.test"],
            "subject": "草稿核对主题",
            "body": "草稿正文",
            "execution_binding": {"provider": "gmail", "account_id": "acc-1"},
        },
        "result": {"draft_id": "draft-observed-777", "sent": False},
    }
    with patch("requests.get", side_effect=make_fake_get([observed_item])), patch("requests.post", side_effect=fake_post):
        app = st_testing.AppTest.from_file(str(app_path), default_timeout=15)
        app.session_state["workspace_page"] = "问答工作台"
        app.session_state["advanced_chat"] = True
        app.run()
        assert not app.exception

        next(box for box in app.checkbox if box.label == "加载审批待办").check().run()
        assert not app.exception

        outcome_box = next(sb for sb in app.selectbox if sb.label == "核对结论")
        assert "已确认没有执行" not in outcome_box.options
        assert outcome_box.options == ["仍无法确认", "已找到草稿"]
        assert any("已观测到远端草稿 ID" in str(c.value) for c in app.caption)

        draft_input = next(ti for ti in app.text_input if ti.label == "已找到的草稿ID")
        assert draft_input.value == "draft-observed-777"

        outcome_box.select("已找到草稿").run()
        assert not app.exception
        next(ta for ta in app.text_area if ta.label == "核对依据").input("已在草稿箱确认草稿存在").run()
        assert not app.exception
        next(btn for btn in app.button if btn.label == "保存核对结果").click().run()
        assert not app.exception

        assert len(posted_reconciles) == 1
        req_url, req_body = posted_reconciles[0]
        assert req_url.endswith("/agent/approvals/appr-obs-1/reconcile")
        assert req_body["outcome"] == "succeeded"
        assert req_body["result"] == {"draft_id": "draft-observed-777", "sent": False}
        assert any("核对已保存" in str(info.value) and "已批准执行" in str(info.value) for info in app.info)

    # 2. Unknown approval WITHOUT observed draft_id -> still exposes all 3 options & empty draft input.
    unobserved_item = {
        "approval_id": "appr-unobs-2",
        "status": "unknown",
        "execution_state": "unknown",
        "payload_hash": "c" * 64,
        "payload": {
            "to": ["bob@example.test"],
            "subject": "未观测草稿",
            "body": "正文",
            "execution_binding": {"provider": "gmail", "account_id": "acc-1"},
        },
    }
    with patch("requests.get", side_effect=make_fake_get([unobserved_item])), patch("requests.post", side_effect=fake_post):
        app2 = st_testing.AppTest.from_file(str(app_path), default_timeout=15)
        app2.session_state["workspace_page"] = "问答工作台"
        app2.session_state["advanced_chat"] = True
        app2.run()
        next(box for box in app2.checkbox if box.label == "加载审批待办").check().run()
        assert not app2.exception
        outcome_box2 = next(sb for sb in app2.selectbox if sb.label == "核对结论")
        assert outcome_box2.options == ["仍无法确认", "已找到草稿", "已确认没有执行"]
        draft_input2 = next(ti for ti in app2.text_input if ti.label == "已找到的草稿ID")
        assert draft_input2.value == ""


def test_state_summary_fails_closed_when_existing_stores_unreadable_in_readonly_wal(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import contextmanager
    from core import reranker

    reranker.reset_circuit_breaker()
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-ro")
    monkeypatch.setattr(api, "_jobs", None)
    monkeypatch.setattr(api, "readiness", SimpleNamespace(snapshot=lambda: {"status": "cold", "components": {}, "error_code": None}))

    appr_path = tmp_path / "approvals.sqlite3"
    job_path = tmp_path / "jobs.sqlite3"
    astore = ApprovalStore(appr_path)
    astore.create("send_email", {"to": ["a@example.test"], "subject": "s", "body": "b"}, owner_id="owner-ro")
    astore.close()
    jstore = JobStore(job_path)
    jstore.create("owner-ro", "agent", {"query": "q"})
    jstore.close()

    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(appr_path))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(job_path))

    @contextmanager
    def failing_ro_open(path):
        raise sqlite3.OperationalError(f"unable to open database file at {path}")
        yield  # pragma: no cover

    client = TestClient(api.app)
    with patch.object(api, "_open_readonly_sqlite", side_effect=failing_ro_open):
        resp = client.get("/system/state-summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["approvals"]["store_initialized"] is True
    assert body["approvals"]["status"] == "unavailable"
    assert body["approvals"]["error_code"] == "OperationalError"
    assert body["jobs"]["store_initialized"] is True
    assert body["jobs"]["status"] == "unavailable"
    assert body["jobs"]["error_code"] == "OperationalError"
    assert body["attention_required"] is True
    assert any(i["machine"] == "approval" and i["state"] == "unavailable" for i in body["attention_items"])
    assert any(i["machine"] == "job" and i["state"] == "unavailable" for i in body["attention_items"])
    assert "unable to open database file" not in resp.text
    assert str(tmp_path) not in resp.text

    # Corrupted legacy JSON file also fails closed rather than silently reporting store_initialized=False.
    bad_json = tmp_path / "broken_approvals.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(bad_json))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(tmp_path / "absent_jobs.sqlite3"))
    resp_json = client.get("/system/state-summary")
    assert resp_json.status_code == 200
    data_json = resp_json.json()
    assert data_json["approvals"]["store_initialized"] is True
    assert data_json["approvals"]["status"] == "unavailable"
    assert data_json["jobs"]["store_initialized"] is False
    assert data_json["attention_required"] is True

    # Absent files preserve store_initialized=False without creating any file on disk.
    absent_a = tmp_path / "never_created_a.sqlite3"
    absent_j = tmp_path / "never_created_j.sqlite3"
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(absent_a))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(absent_j))
    resp_absent = client.get("/system/state-summary")
    assert resp_absent.status_code == 200
    data_absent = resp_absent.json()
    assert data_absent["approvals"]["store_initialized"] is False
    assert data_absent["jobs"]["store_initialized"] is False
    assert data_absent["attention_required"] is False
    assert not absent_a.exists()
    assert not absent_j.exists()


def test_readonly_legacy_chroma_resilience_against_unknown_schema(tmp_path, monkeypatch):
    import sqlite3
    from core import index_manifest, reranker

    reranker.reset_circuit_breaker()
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-chroma")
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(tmp_path / "absent_a.sqlite3"))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(tmp_path / "absent_j.sqlite3"))
    monkeypatch.setattr(api, "_jobs", None)
    monkeypatch.setattr(
        api,
        "readiness",
        SimpleNamespace(snapshot=lambda: {"status": "ready", "components": {"embedding": "initialized"}, "error_code": None}),
    )
    client = TestClient(api.app)

    # 1. Unknown non-empty schema in chroma.sqlite3 -> fail closed as index_unavailable + attention_required=True.
    unknown_dir = tmp_path / "chroma_unknown_schema"
    unknown_dir.mkdir()
    conn = sqlite3.connect(unknown_dir / "chroma.sqlite3")
    try:
        conn.execute("CREATE TABLE v2_vectors (id INTEGER PRIMARY KEY, payload TEXT)")
        conn.execute("INSERT INTO v2_vectors VALUES (1, 'opaque')")
        conn.commit()
    finally:
        conn.close()
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(unknown_dir))
    index_manifest.clear_manifest_cache()
    resp_unknown = client.get("/system/state-summary")
    assert resp_unknown.status_code == 200
    data_unknown = resp_unknown.json()
    assert data_unknown["readiness"]["index"]["status"] == "unavailable"
    assert data_unknown["readiness"]["index"]["error_code"] == "LegacyIndexUnreadable"
    assert data_unknown["readiness"]["state_info"]["effective_state"] == "index_unavailable"
    assert data_unknown["attention_required"] is True

    # 2. Empty SQLite DB (no tables) or 0-byte chroma.sqlite3 -> index_empty.
    empty_dir = tmp_path / "chroma_empty_db"
    empty_dir.mkdir()
    sqlite3.connect(empty_dir / "chroma.sqlite3").close()
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(empty_dir))
    index_manifest.clear_manifest_cache()
    data_empty = client.get("/system/state-summary").json()
    assert data_empty["readiness"]["state_info"]["effective_state"] == "index_empty"
    assert data_empty["readiness"]["index"]["compatibility_status"] == "empty"

    # 3. Absent chroma.sqlite3 -> index_empty.
    absent_dir = tmp_path / "chroma_no_file"
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(absent_dir))
    index_manifest.clear_manifest_cache()
    data_absent = client.get("/system/state-summary").json()
    assert data_absent["readiness"]["state_info"]["effective_state"] == "index_empty"
    assert not absent_dir.exists()


def test_remaining_five_state_machines_enforce_runtime_transitions(tmp_path, monkeypatch):
    import ast
    import sqlite3
    import core.mail_search as mail_search
    from api.sessions import SessionStore
    from core import gpu_runtime
    from core.mail_sync import MailSyncStore
    from models.schemas import Email
    from scripts.sync_gmail_readonly import sync_gmail_to_json

    # ── 1. imap_message (core/mail_sync.py) ──
    box = MailSyncStore(tmp_path / "imap_guard", "a" * 32)
    try:
        em = Email(
            id="imap_1",
            subject="Hi",
            sender="s@example.test",
            recipients=["r@example.test"],
            date="2026-12-01T00:00:00+00:00",
            body="Body text",
            labels=[],
        )
        k1 = box.save("INBOX", "10", 1, email=em, version="v1")
        # Reparse (parsed -> parsed), fail (parsed -> failed), recover (failed -> parsed).
        box.save("INBOX", "10", 1, email=em, version="v2")
        box.save("INBOX", "10", 1, email=None, error_code="parse_error", version="v2")
        box.save("INBOX", "10", 1, email=em, version="v2")
        # Retire via snapshot (parsed -> archived) and restore (archived -> parsed).
        box.snapshot("INBOX", "10", [])
        box.snapshot("INBOX", "10", [1])
        # Retire via reconcile_folders (parsed -> archived) then restore.
        box.reconcile_folders(set())
        box.snapshot("INBOX", "10", [1])

        # Illegal transition: corrupt DB status must be intercepted by validate_transition().
        with box.db() as db:
            db.execute("UPDATE messages SET status='corrupted_state' WHERE key=?", (k1,))
        with pytest.raises(InvalidStateTransition) as err_save:
            box.save("INBOX", "10", 1, email=em, version="v3")
        assert err_save.value.machine == "imap_message"
        with pytest.raises(InvalidStateTransition) as err_snap:
            box.snapshot("INBOX", "10", [])
        assert err_snap.value.machine == "imap_message"
        with pytest.raises(InvalidStateTransition) as err_rec:
            box.reconcile_folders(set())
        assert err_rec.value.machine == "imap_message"
    finally:
        box.close()

    # ── 2. gpu_slot (core/gpu_runtime.py) + zero top-level torch/numpy AST check ──
    gpu_src = (ROOT / "core" / "gpu_runtime.py").read_text(encoding="utf-8")
    tree = ast.parse(gpu_src)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in {"torch", "numpy"}
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in {"torch", "numpy"}

    coord = gpu_runtime.GPUModelCoordinator()
    fake_model = object()
    coord.register_model("embedder", fake_model, device="cpu", dtype="float32")
    assert coord._slot_state(coord._get_slot("embedder")) == "resident_cpu"
    with coord.lease(
        "embedder",
        configured_device="cpu",
        configured_dtype="float32",
        load_model=lambda dev, dt: fake_model,
    ) as lease:
        assert lease.device == "cpu"
    coord.unregister_model("embedder", fake_model)
    assert coord._slot_state(coord._get_slot("embedder")) == "unloaded"

    # Load failure rolls back transitioning -> unloaded cleanly.
    with pytest.raises(RuntimeError, match="load boom"):
        with coord.lease(
            "embedder",
            configured_device="cpu",
            configured_dtype="float32",
            load_model=lambda dev, dt: (_ for _ in ()).throw(RuntimeError("load boom")),
        ):
            pass
    assert coord._slot_state(coord._get_slot("embedder")) == "unloaded"

    # Illegal transition: double-entering transitioning is intercepted.
    slot = coord._get_slot("embedder")
    coord._begin_transition(slot, "cpu")
    with pytest.raises(InvalidStateTransition) as err_gpu:
        coord._begin_transition(slot, "cpu")
    assert err_gpu.value.machine == "gpu_slot"
    coord._finish_transition(slot)
    # Finishing when not transitioning is also intercepted.
    with pytest.raises(InvalidStateTransition) as err_gpu_fin:
        coord._finish_transition(slot)
    assert err_gpu_fin.value.machine == "gpu_slot"

    # ── 3. session_cache (api/sessions.py) ──
    sstore = SessionStore(10, 600, path=tmp_path / "sess_guard.sqlite3")
    try:
        with sstore.turn("owner", "s1") as mem:
            mem.append_turn("q1", "a1", {"status": "success", "completion_status": "complete"})
        assert sstore._entries[("owner", "s1")].state == "idle"
        with pytest.raises(RuntimeError, match="turn abort"):
            with sstore.turn("owner", "s1"):
                raise RuntimeError("turn abort")
        assert sstore._entries[("owner", "s1")].state == "idle"

        # Active invalidation + idempotent second clear while active.
        from core.session_repository import SessionConflictError
        with pytest.raises(SessionConflictError):
            with sstore.turn("owner", "s1") as mem:
                mem.append_turn("q2", "a2", {"status": "success", "completion_status": "complete"})
                sstore.clear("owner", "s1", invalidate_active=True)
                sstore.clear("owner", "s1", invalidate_active=True)
                assert sstore._entries[("owner", "s1")].state == "invalidated"
        assert ("owner", "s1") not in sstore._entries

        # Illegal transition: reviving an already-invalidated idle entry is rejected.
        with sstore.turn("owner", "s2"):
            pass
        sstore._entries[("owner", "s2")].invalidated = True
        with pytest.raises(InvalidStateTransition) as err_sess:
            with sstore.turn("owner", "s2"):
                pass
        assert err_sess.value.machine == "session_cache"
    finally:
        if sstore.repository is not None:
            sstore.repository.close()

    # ── 4. gmail_sync (scripts/sync_gmail_readonly.py) ──
    class FakeGmailProvider:
        def __init__(self, pages, *, fail_list=False):
            self._pages = pages
            self._fail_list = fail_list

        def list_message_page(self, query, page_token, page_size):
            if self._fail_list:
                raise RuntimeError("network down")
            return self._pages[page_token]

        def get_message(self, mid):
            return {"id": mid, "internalDate": "1700000000000", "payload": {"headers": []}}

        def message_to_email(self, raw):
            return Email(
                id=f"gmail_{raw['id']}",
                subject="Subj",
                sender="a@example.test",
                recipients=["b@example.test"],
                date="2026-12-01T00:00:00+00:00",
                body="hello",
                labels=[],
            )

    out_path = tmp_path / "gmail_corpus.json"
    state_path = tmp_path / "gmail_state.json"
    # Fresh paginated sync -> backfilling -> running -> complete.
    sync_gmail_to_json(
        FakeGmailProvider({None: {"message_ids": ["m1"], "next_page_token": None}}),
        out_path,
        state_path,
        query="in:inbox",
        max_results=10,
    )
    assert json.loads(state_path.read_text(encoding="utf-8"))["status"] == "complete"

    # Subsequent sync failing during listing -> complete -> aborted is allowed.
    with pytest.raises(RuntimeError, match="network down"):
        sync_gmail_to_json(
            FakeGmailProvider({}, fail_list=True),
            out_path,
            state_path,
            query="in:inbox",
            max_results=10,
        )
    assert json.loads(state_path.read_text(encoding="utf-8"))["status"] == "aborted"

    # Crash recovery from persisted status='running' -> backfilling -> running -> complete.
    st_data = json.loads(state_path.read_text(encoding="utf-8"))
    st_data["status"] = "running"
    state_path.write_text(json.dumps(st_data), encoding="utf-8")
    sync_gmail_to_json(
        FakeGmailProvider({None: {"message_ids": ["m1"], "next_page_token": None}}),
        out_path,
        state_path,
        query="in:inbox",
        max_results=10,
    )
    assert json.loads(state_path.read_text(encoding="utf-8"))["status"] == "complete"

    # Illegal transition: corrupted status in state.json is rejected immediately.
    st_data["status"] = "unknown_corrupt"
    state_path.write_text(json.dumps(st_data), encoding="utf-8")
    with pytest.raises(InvalidStateTransition) as err_gmail:
        sync_gmail_to_json(
            FakeGmailProvider({None: {"message_ids": [], "next_page_token": None}}),
            out_path,
            state_path,
            query="in:inbox",
            max_results=10,
        )
    assert err_gmail.value.machine == "gmail_sync"

    # ── 5. mail_search_index (core/mail_search.py) ──
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            "CREATE TABLE messages (key TEXT PRIMARY KEY, folder TEXT NOT NULL, present INTEGER NOT NULL DEFAULT 1, "
            "status TEXT NOT NULL DEFAULT 'parsed', email TEXT, flags TEXT NOT NULL DEFAULT '[]')"
        )
        doc = {
            "subject": "Budget",
            "sender": "a@example.test",
            "recipients": ["b@example.test"],
            "cc": [],
            "date": "2026-12-01T00:00:00+00:00",
            "body": "预算审批",
            "body_format": "plain",
            "attachments": [],
        }
        # Calling update() while index is not_ready MUST raise InvalidStateTransition.
        with pytest.raises(InvalidStateTransition) as err_ms_upsert:
            mail_search.update(conn, "k1", doc)
        assert err_ms_upsert.value.machine == "mail_search_index"
        with pytest.raises(InvalidStateTransition) as err_ms_remove:
            mail_search.update(conn, "k1", None)
        assert err_ms_remove.value.machine == "mail_search_index"

        # ensure -> ready -> upsert/remove succeed; version mismatch blocks update until rebuilt.
        mail_search.ensure(conn)
        conn.execute("INSERT INTO messages VALUES ('k1','INBOX',1,'parsed',?,'[]')", (json.dumps(doc),))
        mail_search.update(conn, "k1", doc)
        assert mail_search.status(conn)["status"] == "ready"
        mail_search.update(conn, "k1", None)
        assert mail_search.status(conn)["status"] == "incomplete"

        monkeypatch.setattr(mail_search, "INDEX_VERSION", "mail-fts-v999-test")
        assert mail_search.status(conn)["status"] == "not_ready"
        with pytest.raises(InvalidStateTransition) as err_ms_ver:
            mail_search.update(conn, "k1", doc)
        assert err_ms_ver.value.machine == "mail_search_index"
        rebuilt = mail_search.ensure(conn)
        assert rebuilt["rebuilt"] is True
        assert mail_search.status(conn)["status"] == "ready"
    finally:
        conn.close()


def test_multithreaded_concurrency_stress_has_zero_spurious_invalid_transitions(monkeypatch):
    import tempfile
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from core import reranker
    from core.jobs import JobConflict
    from core.mail_schedule import MailScheduler, MailScheduleStore

    # ── 1. Reranker circuit breaker concurrent half-open / trip / reset stress ──
    monkeypatch.setattr(cfg, "RERANKER_COOLDOWN_SECONDS", 0.005)
    for _round in range(3):
        reranker.reset_circuit_breaker()
        barrier = threading.Barrier(12, timeout=10)
        errors: list[BaseException] = []

        def breaker_worker(idx: int):
            try:
                barrier.wait()
                for step in range(40):
                    if idx == 0 and step % 7 == 0:
                        reranker.reset_circuit_breaker()
                        continue
                    ticket = reranker._claim_attempt()
                    if ticket is None:
                        time.sleep(0.002)
                        continue
                    mode = (idx + step) % 5
                    if mode == 0:
                        reranker._finish_attempt(ticket, True)
                    elif mode == 1:
                        reranker._finish_attempt(ticket, None)
                    else:
                        reranker._finish_attempt(ticket, False)
            except BaseException as exc:  # pragma: no cover - asserted empty
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(breaker_worker, range(12)))
        assert not errors, f"Unexpected breaker concurrency errors: {errors}"
        assert reranker.get_circuit_breaker_state()["state"] in RERANKER_CIRCUIT_MACHINE.states
    reranker.reset_circuit_breaker()

    # ── 2. ApprovalStore concurrent approve / reject / reconcile stress + Windows cleanup ──
    with tempfile.TemporaryDirectory(prefix="stress-approvals-") as td:
        store = ApprovalStore(Path(td) / "approvals.sqlite3")
        try:
            for trial in range(10):
                item = store.create(
                    "send_email",
                    {"to": ["a@example.test"], "subject": f"subj-{trial}", "body": "body"},
                    owner_id="owner-stress",
                )
                aid = item["approval_id"]
                phash = item["payload_hash"]
                barrier = threading.Barrier(8, timeout=10)
                unexpected: list[BaseException] = []

                def approval_worker(idx: int):
                    try:
                        barrier.wait()
                        if idx % 3 == 0:
                            def exec_fn(_rec):
                                if trial % 2 == 0:
                                    return {"mode": "simulated_send", "sent": False}
                                raise RuntimeError("transient provider failure")
                            store.approve(aid, owner_id="owner-stress", executor=exec_fn)
                        elif idx % 3 == 1:
                            store.reject(aid, owner_id="owner-stress")
                        else:
                            store.reconcile(
                                aid,
                                "unresolved",
                                "checking",
                                owner_id="owner-stress",
                                expected_payload_hash=phash,
                            )
                    except InvalidStateTransition as exc:  # pragma: no cover
                        unexpected.append(exc)
                    except (ValueError, RuntimeError):
                        pass
                    except BaseException as exc:  # pragma: no cover
                        unexpected.append(exc)
                    finally:
                        store.close_thread()

                with ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(approval_worker, range(8)))
                assert not unexpected, f"Spurious approval concurrency errors: {unexpected}"
                final_item = store.get(aid, owner_id="owner-stress")
                assert final_item["status"] in APPROVAL_MACHINE.states
        finally:
            store.close()
    assert not Path(td).exists()

    # ── 3. JobStore concurrent claim / cancel / checkpoint / finish / resume stress ──
    with tempfile.TemporaryDirectory(prefix="stress-jobs-") as td:
        jstore = JobStore(Path(td) / "jobs.sqlite3")
        try:
            for trial in range(12):
                job, _ = jstore.create("owner-j", "agent", {"query": f"q-{trial}"})
                jid = job["id"]
                barrier = threading.Barrier(8, timeout=10)
                unexpected: list[BaseException] = []

                def job_worker(idx: int):
                    try:
                        barrier.wait()
                        if idx in (0, 1):
                            if jstore.claim("owner-j", jid):
                                try:
                                    jstore.checkpoint("owner-j", jid, {"safe": True, "kind": "agent"})
                                except JobConflict:
                                    pass
                                jstore.finish(
                                    "owner-j",
                                    jid,
                                    "failed" if trial % 2 == 0 else "succeeded",
                                    result={"ok": True} if trial % 2 != 0 else None,
                                    error_code="err" if trial % 2 == 0 else None,
                                )
                        elif idx in (2, 3):
                            jstore.cancel("owner-j", jid)
                        else:
                            for _ in range(3):
                                try:
                                    jstore.resume("owner-j", jid)
                                except JobConflict:
                                    pass
                                time.sleep(0.001)
                    except InvalidStateTransition as exc:  # pragma: no cover
                        unexpected.append(exc)
                    except JobConflict:
                        pass
                    except BaseException as exc:  # pragma: no cover
                        unexpected.append(exc)

                with ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(job_worker, range(8)))
                assert not unexpected, f"Spurious job concurrency errors: {unexpected}"
                assert jstore.get("owner-j", jid)["status"] in JOB_MACHINE.states
        finally:
            jstore.close()
    assert not Path(td).exists()

    # ── 4. MailScheduleStore + MailScheduler concurrent upsert / tick stress ──
    with tempfile.TemporaryDirectory(prefix="stress-sched-") as td:
        sstore = MailScheduleStore(Path(td) / "sched.sqlite3")
        jstore = JobStore(Path(td) / "sched_jobs.sqlite3")
        try:
            aid = "b" * 32
            sstore.upsert("owner-s", aid, enabled=True, folders=["INBOX"], interval_seconds=60, max_messages=10)
            now_box = [time.time() + 1000.0]

            class FakeManager:
                def __init__(self):
                    self.store = jstore
                    self.calls = 0

                def submit(self, owner, kind, request, op_key):
                    self.calls += 1
                    if self.calls % 5 == 0:
                        raise RuntimeError("transient submit error")
                    job, created = jstore.create(owner, kind, request, operation_key=op_key)
                    if created and jstore.claim(owner, job["id"]):
                        if self.calls % 4 == 0:
                            jstore.finish(owner, job["id"], "failed", error_code="imap_err")
                        else:
                            jstore.finish(owner, job["id"], "succeeded", result={"last_run": {"failed": 0}})
                    return jstore.get(owner, job["id"])

            manager = FakeManager()
            req_calls = [0]

            def flaky_request_factory(o, a, f, m):
                req_calls[0] += 1
                if req_calls[0] % 7 == 0:
                    raise RuntimeError("transient request factory error")
                return {
                    "account_id": a,
                    "credential_version": 1,
                    "folders": f,
                    "max_messages": m,
                    "retry_failed": False,
                }

            scheduler = MailScheduler(
                sstore,
                lambda: manager,
                flaky_request_factory,
                clock=lambda: now_box[0],
            )
            barrier = threading.Barrier(6, timeout=10)
            unexpected: list[BaseException] = []

            def sched_worker(idx: int):
                try:
                    barrier.wait()
                    for step in range(25):
                        now_box[0] += 65.0
                        if idx % 2 == 0:
                            scheduler.tick()
                        else:
                            sstore.upsert(
                                "owner-s",
                                aid,
                                enabled=(step % 3 != 0),
                                folders=["INBOX"],
                                interval_seconds=60,
                                max_messages=10,
                            )
                except InvalidStateTransition as exc:  # pragma: no cover
                    unexpected.append(exc)
                except BaseException as exc:  # pragma: no cover
                    unexpected.append(exc)

            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(sched_worker, range(6)))
            assert not unexpected, f"Spurious schedule concurrency errors: {unexpected}"
            assert sstore.get("owner-s", aid)["state"] in MAIL_SCHEDULE_MACHINE.states
        finally:
            sstore.close()
            jstore.close()
    assert not Path(td).exists()

    # ── 5. SessionStore concurrent turn / abort / invalidate_active stress ──
    from api.sessions import SessionBusyError, SessionStore
    from core.session_repository import SessionConflictError
    with tempfile.TemporaryDirectory(prefix="stress-sessions-") as td:
        sstore = SessionStore(16, 600, path=Path(td) / "sessions.sqlite3")
        try:
            barrier = threading.Barrier(6, timeout=10)
            unexpected: list[BaseException] = []

            def sess_worker(idx: int):
                try:
                    barrier.wait()
                    for step in range(20):
                        if idx == 0 and step % 4 == 0:
                            sstore.clear("owner-sess", "shared", invalidate_active=True)
                            continue
                        try:
                            with sstore.turn("owner-sess", "shared") as mem:
                                mem.append_turn(f"q-{idx}-{step}", "ok", {"status": "success", "completion_status": "complete"})
                                if (idx + step) % 5 == 0:
                                    raise RuntimeError("simulated turn error")
                        except (SessionBusyError, SessionConflictError, RuntimeError):
                            pass
                except InvalidStateTransition as exc:  # pragma: no cover
                    unexpected.append(exc)
                except BaseException as exc:  # pragma: no cover
                    unexpected.append(exc)

            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(sess_worker, range(6)))
            assert not unexpected, f"Spurious session_cache concurrency errors: {unexpected}"
        finally:
            if sstore.repository is not None:
                sstore.repository.close()
    assert not Path(td).exists()

    # ── 6. GPUModelCoordinator simulated 4GB CUDA eviction / draining / fallback stress ──
    from core import gpu_runtime

    class _FakeTorchModel:
        def __init__(self, name: str, dev: str = "cuda:0", dt: str = "float16"):
            self.name = name
            self.dev = dev
            self.dt = dt

    coord = gpu_runtime.GPUModelCoordinator()
    fake_models = {
        "embedder": _FakeTorchModel("embedder"),
        "reranker": _FakeTorchModel("reranker"),
    }

    def _fake_resolve(dev, dt, **_kw):
        return ("cuda:0", "float16") if str(dev).startswith("cuda") else ("cpu", "float32")

    def _fake_inspect(model):
        return (model.dev, model.dt) if isinstance(model, _FakeTorchModel) else (None, None)

    def _fake_move(model, dev, dtype=None):
        time.sleep(0.001)
        model.dev = dev
        if dtype:
            model.dt = dtype
        return True

    def _make_loader(slot_name: str):
        def _load(dev, dt):
            time.sleep(0.001)
            model = fake_models[slot_name]
            model.dev = dev
            model.dt = dt
            return model
        return _load

    gpu_errors: list[BaseException] = []
    with (
        patch.object(gpu_runtime, "resolve_device_and_dtype", _fake_resolve),
        patch.object(gpu_runtime, "is_torch_model", lambda m: isinstance(m, _FakeTorchModel)),
        patch.object(gpu_runtime, "inspect_model_device_dtype", _fake_inspect),
        patch.object(gpu_runtime, "move_model", _fake_move),
        patch.object(gpu_runtime, "available_vram_mb", lambda _d: 2048.0),
        patch.object(gpu_runtime, "total_vram_mb", lambda _d: 4096.0),
        patch.object(gpu_runtime, "clear_cuda_cache", lambda: None),
    ):
        barrier = threading.Barrier(10, timeout=10)

        def gpu_worker(idx: int):
            try:
                barrier.wait()
                for step in range(25):
                    slot_name = "embedder" if (idx + step) % 2 == 0 else "reranker"
                    if idx == 8 and step % 5 == 0:
                        coord.release_all()
                        continue
                    if idx == 9 and step % 7 == 0:
                        coord.unregister_model(slot_name)
                        continue
                    if idx == 9 and step % 7 == 3:
                        coord.register_model(slot_name, fake_models[slot_name], device="cuda:0", dtype="float16")
                        continue
                    with coord.lease(
                        slot_name,
                        configured_device="cuda",
                        configured_dtype="float16",
                        load_model=_make_loader(slot_name),
                        release_to_cpu_on_exit=(step % 6 == 0),
                        wait_timeout=0.01,
                    ) as lease:
                        time.sleep(0.002)
                        if (idx + step) % 11 == 0 and lease.device != "cpu":
                            lease.fallback_to_cpu()
            except BaseException as exc:  # pragma: no cover
                gpu_errors.append(exc)

        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(gpu_worker, range(10)))
    assert not gpu_errors, f"Spurious gpu_slot concurrency errors: {gpu_errors}"


def test_review_hardening_sessions_readonly_approval_race_and_edge_guards(tmp_path, monkeypatch):
    import os
    import shutil
    import sqlite3
    import stat
    import threading
    from api.sessions import SessionStore
    from core import gpu_runtime, mail_search, reranker
    from core.mail_schedule import MailScheduleStore, MailScheduler
    from core.mail_sync import MailSyncStore

    reranker.reset_circuit_breaker()
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-rev")
    monkeypatch.setattr(api, "_jobs", None)
    monkeypatch.setattr(api, "readiness", SimpleNamespace(snapshot=lambda: {"status": "cold", "components": {}, "error_code": None}))

    # 1. P1-3: _job_attention_summary reads session_epochs strictly read-only, fails closed on
    #    corrupt/unreadable sessions.sqlite3, and never creates an absent sessions.sqlite3.
    job_path = tmp_path / "rev_jobs.sqlite3"
    sess_path = tmp_path / "rev_sessions.sqlite3"
    jstore = JobStore(job_path)
    try:
        j1, _ = jstore.create("owner-rev", "agent", {"query": "hi", "session_id": "sess-1", "_session_epoch": 0})
        jstore.claim("owner-rev", j1["id"])
        jstore.checkpoint("owner-rev", j1["id"], {"safe": True, "kind": "agent", "context_epoch": 0})
        jstore.recover_interrupted()
    finally:
        jstore.close()

    sstore = SessionStore(10, 600, path=sess_path)
    sstore.repository.append_turns(
        "owner-rev",
        "sess-1",
        [{"turn_id": "t1", "query": "hi", "answer": "ok", "include_in_context": True}],
        expected_revision=0,
    )
    sstore.clear("owner-rev", "sess-1")
    sstore.repository.close()

    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(job_path))
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(tmp_path / "absent_appr.sqlite3"))
    monkeypatch.setattr(api, "sessions", sstore)
    client = TestClient(api.app)

    try:
        # 1a. 0444 read-only sessions.sqlite3 -> detects epoch=1 invalidation cleanly (HTTP 200).
        os.chmod(sess_path, stat.S_IREAD)
        resp_ro = client.get("/system/state-summary")
        assert resp_ro.status_code == 200
        body_ro = resp_ro.json()
        assert body_ro["jobs"]["counts"]["resumable"] == 0
        assert body_ro["jobs"]["counts"]["attention_required"] == 0

        # 1b. Corrupt sessions.sqlite3 -> fails closed with HTTP 200 & jobs.status='unavailable'.
        for sidecar in (sess_path, Path(f"{sess_path}-wal"), Path(f"{sess_path}-shm")):
            if sidecar.exists():
                os.chmod(sidecar, stat.S_IWRITE | stat.S_IREAD)
        sess_path.write_bytes(b"corrupted-not-sqlite")
        resp_bad = client.get("/system/state-summary")
        assert resp_bad.status_code == 200
        body_bad = resp_bad.json()
        assert body_bad["jobs"]["store_initialized"] is True
        assert body_bad["jobs"]["status"] == "unavailable"
        assert body_bad["attention_required"] is True
        assert str(tmp_path) not in resp_bad.text

        # 1c. Monkeypatched context_epoch OperationalError also fails closed (no HTTP 500).
        with patch.object(sstore.repository, "context_epoch", side_effect=sqlite3.OperationalError("readonly db")):
            resp_err = client.get("/system/state-summary")
        assert resp_err.status_code == 200
        assert resp_err.json()["jobs"]["status"] == "unavailable"
        assert resp_err.json()["attention_required"] is True

        # 1d. Absent sessions.sqlite3 -> HTTP 200 and MUST NOT create sessions.sqlite3 on disk.
        for p in list(tmp_path.glob("rev_sessions.sqlite3*")):
            p.unlink()
        assert not sess_path.exists()
        resp_abs = client.get("/system/state-summary")
        assert resp_abs.status_code == 200
        assert resp_abs.json()["jobs"]["counts"]["resumable"] == 1
        assert not sess_path.exists()
    finally:
        for sidecar in (sess_path, Path(f"{sess_path}-wal"), Path(f"{sess_path}-shm")):
            if sidecar.exists():
                os.chmod(sidecar, stat.S_IWRITE | stat.S_IREAD)
        sstore.repository.close()

    # 2. P1-3: Legacy approvals.json with non-dict list entries fails closed as InvalidLegacyStore.
    bad_legacy = tmp_path / "non_dict_approvals.json"
    bad_legacy.write_text('[123, "corrupt"]', encoding="utf-8")
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(bad_legacy))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(tmp_path / "absent_jobs.sqlite3"))
    resp_leg = client.get("/system/state-summary")
    assert resp_leg.status_code == 200
    data_leg = resp_leg.json()
    assert data_leg["approvals"]["store_initialized"] is True
    assert data_leg["approvals"]["status"] == "unavailable"
    assert data_leg["approvals"]["error_code"] == "InvalidLegacyStore"
    assert data_leg["attention_required"] is True

    # 3. P1-1: Concurrent APPROVAL_STORE_PATH switch during ApprovalStore.__init__ never overwrites
    #    the newer cache entry with a stale store and cleanly releases handles on Windows.
    dir_a = tmp_path / "race_a"
    dir_b = tmp_path / "race_b"
    dir_a.mkdir()
    dir_b.mkdir()
    path_a = dir_a / "approvals.sqlite3"
    path_b = dir_b / "approvals.sqlite3"
    api.clear_approval_store_cache()
    real_cls = api._REAL_APPROVAL_STORE
    orig_init = real_cls.__init__
    started_a = threading.Event()
    proceed_a = threading.Event()

    def slow_init(self, path=None, **kw):
        orig_init(self, path, **kw)
        if path is not None and Path(path).resolve() == path_a.resolve():
            started_a.set()
            proceed_a.wait(timeout=5)

    try:
        with patch.object(real_cls, "__init__", slow_init):
            monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(path_a))
            worker_exc: list[BaseException] = []

            def worker_a():
                try:
                    with api._approval_store() as sa:
                        sa.list_page(owner_id="owner-rev")
                except BaseException as exc:  # pragma: no cover
                    worker_exc.append(exc)

            t = threading.Thread(target=worker_a)
            t.start()
            assert started_a.wait(timeout=5)
            monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(path_b))
            with api._approval_store() as sb:
                sb.list_page(owner_id="owner-rev")
            proceed_a.set()
            t.join(timeout=5)
            assert not worker_exc
            assert api._approval_store_cache is not None
            assert api._approval_store_cache[0][0] == str(path_b.resolve())
        shutil.rmtree(dir_a)
        assert not dir_a.exists()
    finally:
        api.clear_approval_store_cache()

    # 5. P2-1: MailSyncStore.snapshot tolerates non-int UID strings & int uidvalidity.
    box = MailSyncStore(tmp_path / "imap_nonint", "d" * 32)
    try:
        assert box.snapshot("INBOX", 10, ["bad-uid"]) == {}
    finally:
        box.close()

    # 6. P2-1: mail_search.update surfaces locked SQLite OperationalError as MailSearchError,
    #    NOT spurious InvalidStateTransition.
    class _LockedDB:
        def execute(self, *a, **k):
            raise sqlite3.OperationalError("database is locked")

    with pytest.raises(mail_search.MailSearchError) as err_lock:
        mail_search.update(_LockedDB(), "k1", None)
    assert err_lock.value.code == "index_write_failed"

    # 7. P2-1: GPUModelCoordinator register_model(None) validates unregister & draining GPU transitions.
    coord_edge = gpu_runtime.GPUModelCoordinator()
    fake_gpu = object()
    with patch.object(gpu_runtime, "inspect_model_device_dtype", return_value=("cuda:0", "float16")):
        coord_edge.register_model("embedder", fake_gpu, device="cuda:0", dtype="float16")
        slot_e = coord_edge._get_slot("embedder")
        slot_e.draining_waiters = 1
        assert coord_edge._slot_state(slot_e) == "draining"
        coord_edge.register_model("embedder", None)
        assert coord_edge._slot_state(slot_e) == "unloaded"
        coord_edge.register_model("embedder", fake_gpu, device="cuda:0", dtype="float16")
        assert coord_edge._slot_state(slot_e) == "draining"
        coord_edge._begin_transition(slot_e, "cuda:0")
        assert coord_edge._slot_state(slot_e) == "transitioning"
        coord_edge._finish_transition(slot_e)
        assert coord_edge._slot_state(slot_e) == "draining"

    # 8. P2-3: MailScheduleStore.upsert enforces transitions even after 8 submit failures (blocked -> active).
    sched_store = MailScheduleStore(tmp_path / "rev_sched.sqlite3")
    sched_jobs = JobStore(tmp_path / "rev_sched_jobs.sqlite3")
    try:
        aid = "e" * 32
        now_box = [1000.0]
        sched_store.upsert("owner-rev", aid, enabled=True, folders=["INBOX"], interval_seconds=60, max_messages=10)
        boom_mgr = SimpleNamespace(
            store=sched_jobs,
            submit=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("submit boom")),
        )
        sched = MailScheduler(
            sched_store,
            lambda: boom_mgr,
            lambda o, a, f, m: {"account_id": a, "credential_version": 1, "folders": f, "max_messages": m, "retry_failed": False},
            clock=lambda: now_box[0],
        )
        for _ in range(9):
            now_box[0] += 4000.0
            sched.tick()
        assert sched_store.get("owner-rev", aid)["state"] == "blocked"
        resaved = sched_store.upsert("owner-rev", aid, enabled=True, folders=["INBOX"], interval_seconds=60, max_messages=10)
        assert resaved["state"] == "active"
        paused = sched_store.upsert("owner-rev", aid, enabled=False, folders=["INBOX"], interval_seconds=60, max_messages=10)
        assert paused["state"] == "disabled"
        reenabled = sched_store.upsert("owner-rev", aid, enabled=True, folders=["INBOX"], interval_seconds=60, max_messages=10)
        assert reenabled["state"] == "active"
    finally:
        sched_store.close()
        sched_jobs.close()


def test_review_hardening_render_approvals_respects_compact_allowed_actions():
    pytest.importorskip("streamlit")
    pytest.importorskip("requests")
    import frontend.app as app_mod

    # P1-2: _render_approvals respects string-valued allowed_actions (compact state_info).
    captured_options: list[list[str]] = []

    class _DummyCtx:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _CompactFakeSt:
        session_state: dict = {}

        def checkbox(self, label, **kw):
            return label == "加载审批待办"

        def selectbox(self, label, options, **kw):
            if label == "核对结论":
                captured_options.append(list(options))
            return options[0]

        def expander(self, *a, **kw):
            return _DummyCtx()

        def write(self, *a, **kw):
            pass

        def text(self, *a, **kw):
            pass

        def caption(self, *a, **kw):
            pass

        def warning(self, *a, **kw):
            pass

        def error(self, *a, **kw):
            pass

        def info(self, *a, **kw):
            pass

        def text_area(self, *a, **kw):
            return ""

        def text_input(self, *a, **kw):
            return kw.get("value", "")

        def button(self, *a, **kw):
            return False

        def rerun(self):
            pass

    compact_item = {
        "approval_id": "appr-compact-1",
        "status": "executing",
        "execution_state": "executing",
        "payload_hash": "a" * 64,
        "payload": {"to": ["a@b.c"], "subject": "S", "body": "B", "execution_binding": {"provider": "gmail", "account_id": "1"}},
        "state_info": {
            "label": "执行中（待核对）",
            "next_step": "请核对",
            "state": "executing",
            "machine": "approval",
            "allowed_actions": ["reconcile_succeeded", "reconcile_unresolved"],
            "blocked_actions": [],
        },
    }
    with (
        patch.object(app_mod, "st", _CompactFakeSt()),
        patch.object(app_mod, "_get", return_value={"approvals": [compact_item], "next_cursor": None}),
    ):
        app_mod._render_approvals()
    assert captured_options == [["仍无法确认", "已找到草稿"]]


def test_state_summary_legacy_chroma_oserror_fails_closed_without_500(tmp_path, monkeypatch):
    import os
    import stat as stat_mod
    from core import index_manifest, reranker

    reranker.reset_circuit_breaker()
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-chroma-err")
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(tmp_path / "absent_a.sqlite3"))
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(tmp_path / "absent_j.sqlite3"))
    monkeypatch.setattr(api, "_jobs", None)
    monkeypatch.setattr(
        api,
        "readiness",
        SimpleNamespace(snapshot=lambda: {"status": "ready", "components": {"embedding": "initialized"}, "error_code": None}),
    )

    chroma_dir = tmp_path / "unreadable_chroma"
    chroma_dir.mkdir()
    target_db = chroma_dir / "chroma.sqlite3"
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(chroma_dir))
    index_manifest.clear_manifest_cache()

    client = TestClient(api.app)

    # 1. chroma_db.is_file() raising OSError must fail closed (HTTP 200, index_unavailable, attention_required=True).
    orig_is_file = Path.is_file

    def flaky_is_file(self):
        if self == target_db:
            raise PermissionError(f"permission denied probing {self}")
        return orig_is_file(self)

    with patch.object(Path, "is_file", flaky_is_file):
        resp = client.get("/system/state-summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["readiness"]["index"]["status"] == "unavailable"
    assert body["readiness"]["index"]["error_code"] == "LegacyIndexUnreadable"
    assert body["readiness"]["state_info"]["effective_state"] == "index_unavailable"
    assert body["attention_required"] is True
    assert any(i["machine"] == "readiness" and i["state"] == "index_unavailable" for i in body["attention_items"])
    assert "permission denied probing" not in resp.text
    assert str(tmp_path) not in resp.text

    # 2. Invalid path values, non-directory CHROMA_PERSIST_DIR, directory-shaped chroma.sqlite3,
    #    and broken symlinks all fail closed instead of returning 0 (index_empty) or HTTP 500.
    regular_file = tmp_path / "not_a_chroma_dir"
    regular_file.write_text("not a directory", encoding="utf-8")
    dir_shaped_db_root = tmp_path / "chroma_with_dir_db"
    (dir_shaped_db_root / "chroma.sqlite3").mkdir(parents=True)

    bad_chroma_values: list[object] = [
        "bad\x00path",
        "",
        "   ",
        None,
        str(regular_file),
        str(dir_shaped_db_root),
    ]
    if os.name == "nt":
        bad_chroma_values.append(r"C:\bad<>dir")

    for bad_dir in bad_chroma_values:
        monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", bad_dir)
        index_manifest.clear_manifest_cache()
        assert api._readonly_legacy_chroma_count() is None
        bad_resp = client.get("/system/state-summary")
        assert bad_resp.status_code == 200
        bad_body = bad_resp.json()
        assert bad_body["readiness"]["index"]["status"] == "unavailable"
        assert bad_body["readiness"]["state_info"]["effective_state"] == "index_unavailable"
        assert bad_body["attention_required"] is True
        assert str(tmp_path) not in bad_resp.text

    # Broken symlink at chroma.sqlite3 (cross-platform via lstat returning S_IFLNK while is_file() is False).
    symlink_dir = tmp_path / "chroma_broken_symlink"
    symlink_dir.mkdir()
    symlink_db = symlink_dir / "chroma.sqlite3"
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(symlink_dir))
    index_manifest.clear_manifest_cache()
    orig_lstat = Path.lstat

    def broken_symlink_lstat(self):
        if self == symlink_db:
            return SimpleNamespace(st_mode=stat_mod.S_IFLNK | 0o777)
        return orig_lstat(self)

    with patch.object(Path, "lstat", broken_symlink_lstat):
        assert api._readonly_legacy_chroma_count() is None
        sym_resp = client.get("/system/state-summary")
    assert sym_resp.status_code == 200
    assert sym_resp.json()["readiness"]["state_info"]["effective_state"] == "index_unavailable"
    assert sym_resp.json()["attention_required"] is True

    # 3. Defense-in-depth: even if _readonly_legacy_chroma_count() raises unexpectedly,
    #    _readonly_index_summary() catches it and fails closed instead of returning HTTP 500.
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", str(chroma_dir))
    index_manifest.clear_manifest_cache()
    with patch.object(api, "_readonly_legacy_chroma_count", side_effect=PermissionError("secret mount error")):
        resp_inner = client.get("/system/state-summary")
    assert resp_inner.status_code == 200
    body_inner = resp_inner.json()
    assert body_inner["readiness"]["index"]["status"] == "unavailable"
    assert body_inner["readiness"]["index"]["error_code"] == "PermissionError"
    assert body_inner["readiness"]["state_info"]["effective_state"] == "index_unavailable"
    assert body_inner["attention_required"] is True
    assert "secret mount error" not in resp_inner.text

    # 4. Invalid / non-file APPROVAL_STORE_PATH and JOB_STORE_PATH fail closed (HTTP 200,
    #    status='unavailable', attention_required=True) instead of crashing 500 or failing open.
    monkeypatch.setattr(
        api,
        "readiness",
        SimpleNamespace(snapshot=lambda: {"status": "cold", "components": {}, "error_code": None}),
    )
    bad_store_paths: list[object] = [
        None,
        "",
        "bad\x00path",
        str(chroma_dir),
        str(regular_file / "store.sqlite3"),
    ]
    if os.name == "nt":
        bad_store_paths.append(r"C:\bad<>dir\store.sqlite3")

    for bad_path in bad_store_paths:
        monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", bad_path)
        monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(tmp_path / "absent_j.sqlite3"))
        a_resp = client.get("/system/state-summary")
        assert a_resp.status_code == 200
        a_body = a_resp.json()
        assert a_body["approvals"]["store_initialized"] is True
        assert a_body["approvals"]["status"] == "unavailable"
        assert a_body["attention_required"] is True
        assert str(tmp_path) not in a_resp.text

        monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(tmp_path / "absent_a.sqlite3"))
        monkeypatch.setattr(cfg, "JOB_STORE_PATH", bad_path)
        j_resp = client.get("/system/state-summary")
        assert j_resp.status_code == 200
        j_body = j_resp.json()
        assert j_body["jobs"]["store_initialized"] is True
        assert j_body["jobs"]["status"] == "unavailable"
        assert j_body["attention_required"] is True
        assert str(tmp_path) not in j_resp.text


def test_readonly_session_epochs_respects_class_patch_subclass_and_memory_paths(tmp_path, monkeypatch):
    import os
    import sqlite3
    from contextlib import contextmanager
    from api.sessions import SessionStore
    from core import reranker
    from core.jobs import SQLiteConnectionPool
    from core.session_state import ContextRepositoryMixin

    reranker.reset_circuit_breaker()
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "owner-sess-edge")
    monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", str(tmp_path / "absent_a.sqlite3"))
    monkeypatch.setattr(api, "_jobs", None)
    monkeypatch.setattr(api, "readiness", SimpleNamespace(snapshot=lambda: {"status": "cold", "components": {}, "error_code": None}))

    job_path = tmp_path / "edge_jobs.sqlite3"
    jstore = JobStore(job_path)
    try:
        j1, _ = jstore.create("owner-sess-edge", "agent", {"query": "q", "session_id": "sess-edge", "_session_epoch": 0})
        jstore.claim("owner-sess-edge", j1["id"])
        jstore.checkpoint("owner-sess-edge", j1["id"], {"safe": True, "kind": "agent", "context_epoch": 0})
        jstore.recover_interrupted()
    finally:
        jstore.close()
    monkeypatch.setattr(cfg, "JOB_STORE_PATH", str(job_path))

    sess_path = tmp_path / "edge_sessions.sqlite3"
    sstore = SessionStore(10, 600, path=sess_path)
    sstore.repository.append_turns(
        "owner-sess-edge",
        "sess-edge",
        [{"turn_id": "t1", "query": "hello", "answer": "world", "include_in_context": True}],
        expected_revision=0,
    )
    monkeypatch.setattr(api, "sessions", sstore)
    client = TestClient(api.app)

    def assert_session_invalidated_cleanly(resp):
        assert resp.status_code == 200
        body = resp.json()
        assert "status" not in body["jobs"]
        assert body["jobs"]["store_initialized"] is True
        assert body["jobs"]["counts"]["resumable"] == 0
        assert body["jobs"]["counts"]["attention_required"] == 0
        assert body["attention_required"] is False

    try:
        # Baseline: unmodified SessionRepository reads epoch=0 strictly read-only -> job is resumable.
        base = client.get("/system/state-summary").json()
        assert "status" not in base["jobs"]
        assert base["jobs"]["counts"]["resumable"] == 1
        assert base["jobs"]["counts"]["attention_required"] == 1

        # 1. Class-level monkeypatch on SessionRepository.context_epoch -> must be honored.
        with patch.object(SessionRepository, "context_epoch", lambda self, owner_id, sid: 2):
            assert_session_invalidated_cleanly(client.get("/system/state-summary"))

        # Class-level monkeypatch raising sqlite3.OperationalError fails closed (HTTP 200, unavailable).
        with patch.object(
            SessionRepository,
            "context_epoch",
            side_effect=sqlite3.OperationalError("class patched readonly error"),
        ):
            cls_err = client.get("/system/state-summary")
        assert cls_err.status_code == 200
        assert cls_err.json()["jobs"]["status"] == "unavailable"
        assert cls_err.json()["attention_required"] is True
        assert "class patched readonly error" not in cls_err.text

        # 2. Mixin-level monkeypatch on ContextRepositoryMixin.context_epoch -> must be honored.
        with patch.object(ContextRepositoryMixin, "context_epoch", lambda self, owner_id, sid: 3):
            assert_session_invalidated_cleanly(client.get("/system/state-summary"))

        # 3. Subclass overriding SessionRepository.context_epoch -> must be honored even with on-disk DB.
        class _OverrideEpochRepo(SessionRepository):
            def context_epoch(self, owner_id, session_id):
                return 5

        sub_repo = _OverrideEpochRepo(sess_path)
        try:
            monkeypatch.setattr(api, "sessions", SimpleNamespace(repository=sub_repo))
            assert_session_invalidated_cleanly(client.get("/system/state-summary"))
        finally:
            sub_repo.close()

        # 4. In-memory SQLite paths & swapped _pool delegate to repo.context_epoch instead of probing disk.
        #    check_same_thread=False ensures cross-thread TestClient worker calls actually succeed
        #    rather than masking a ProgrammingError as resumable==0!
        mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
        mem_conn.row_factory = sqlite3.Row
        try:
            mem_conn.execute(
                "CREATE TABLE session_epochs(owner_id TEXT NOT NULL, session_id TEXT NOT NULL, "
                "epoch INTEGER NOT NULL DEFAULT 0, revision INTEGER NOT NULL DEFAULT 0, "
                "PRIMARY KEY(owner_id, session_id))"
            )
            mem_conn.execute(
                "INSERT INTO session_epochs VALUES ('owner-sess-edge', 'sess-edge', 4, 1)"
            )
            mem_conn.commit()

            class _InMemorySessionRepo(SessionRepository):
                def __init__(self, mem_path):
                    self.path = mem_path

                @contextmanager
                def _connect(self):
                    yield mem_conn

            for mem_path in (
                ":memory:",
                Path(":memory:"),
                "file::memory:?cache=shared",
                "file:memdb?mode=memory&cache=shared",
            ):
                assert api._is_memory_sqlite_path(mem_path) is True
                monkeypatch.setattr(api, "sessions", SimpleNamespace(repository=_InMemorySessionRepo(mem_path)))
                assert_session_invalidated_cleanly(client.get("/system/state-summary"))

            for non_mem_path in ("", "   ", None, 123, "file:memdb?mode=memory_fake"):
                assert api._is_memory_sqlite_path(non_mem_path) is False

            # Swapped _pool on a real on-disk SessionRepository MUST delegate instead of bypassing _pool.
            class _MemPool:
                @contextmanager
                def connection(self):
                    yield mem_conn

            orig_pool = sstore.repository._pool
            try:
                sstore.repository._pool = _MemPool()
                monkeypatch.setattr(api, "sessions", sstore)
                assert api._uses_default_session_context_epoch(sstore.repository) is False
                assert api._readonly_session_epochs("owner-sess-edge", {"sess-edge"}) == {"sess-edge": 4}
                assert_session_invalidated_cleanly(client.get("/system/state-summary"))
            finally:
                sstore.repository._pool = orig_pool

            # Monkeypatched _pool.connection on a real on-disk SessionRepository MUST delegate.
            with patch.object(sstore.repository._pool, "connection", side_effect=lambda: _MemPool().connection()):
                assert api._uses_default_session_context_epoch(sstore.repository) is False
                assert_session_invalidated_cleanly(client.get("/system/state-summary"))

            # Swapped SQLiteConnectionPool pointing to a different DB file MUST delegate.
            alt_sess_path = tmp_path / "alt_sessions.sqlite3"
            alt_repo = SessionRepository(alt_sess_path)
            alt_repo.delete("owner-sess-edge", "sess-edge")
            alt_repo.close()
            alt_pool = SQLiteConnectionPool(alt_sess_path, timeout=5.0, foreign_keys=True)
            try:
                sstore.repository._pool = alt_pool
                assert api._uses_default_session_context_epoch(sstore.repository) is False
                assert_session_invalidated_cleanly(client.get("/system/state-summary"))
            finally:
                sstore.repository._pool = orig_pool
                alt_pool.close()

            # Unmodified SessionRepository with path=':memory:' short-circuits before disk probing.
            mem_only_stub = object.__new__(SessionRepository)
            mem_only_stub.path = ":memory:"
            assert api._uses_default_session_context_epoch(mem_only_stub) is True
            monkeypatch.setattr(api, "sessions", SimpleNamespace(repository=mem_only_stub))
            with patch.object(api, "_open_readonly_sqlite", side_effect=AssertionError("must not probe disk")):
                with pytest.raises(AttributeError):
                    api._readonly_session_epochs("owner-sess-edge", {"sess-edge"})
        finally:
            mem_conn.close()

        # 5. Unmodified SessionRepository subclass without override still stays strictly read-only
        #    and does not create an absent SQLite file.
        class _PlainSubclassRepo(SessionRepository):
            pass

        absent_path = tmp_path / "never_created_sub_sessions.sqlite3"
        plain_sub = object.__new__(_PlainSubclassRepo)
        plain_sub.path = absent_path
        monkeypatch.setattr(api, "sessions", SimpleNamespace(repository=plain_sub))
        assert api._uses_default_session_context_epoch(plain_sub) is True
        plain_resp = client.get("/system/state-summary")
        assert plain_resp.status_code == 200
        assert "status" not in plain_resp.json()["jobs"]
        assert plain_resp.json()["jobs"]["counts"]["resumable"] == 1
        assert not absent_path.exists()

        # 6. Invalid / directory / permission-denied sessions.repository.path fails closed (HTTP 200,
        #    jobs.status='unavailable', attention_required=True) instead of failing open or HTTP 500.
        dir_as_sess = tmp_path / "dir_as_sessions"
        dir_as_sess.mkdir()
        bad_sess_paths: list[object] = ["", "bad\x00path", 123, dir_as_sess]
        if os.name == "nt":
            bad_sess_paths.append(r"C:\bad<>dir\sessions.sqlite3")
        for bad_sp in bad_sess_paths:
            bad_stub = object.__new__(SessionRepository)
            bad_stub.path = bad_sp
            monkeypatch.setattr(api, "sessions", SimpleNamespace(repository=bad_stub))
            bad_resp = client.get("/system/state-summary")
            assert bad_resp.status_code == 200
            bad_body = bad_resp.json()
            assert bad_body["jobs"]["store_initialized"] is True
            assert bad_body["jobs"]["status"] == "unavailable"
            assert bad_body["attention_required"] is True
            assert str(tmp_path) not in bad_resp.text

        # Existing sessions.sqlite3 whose Path.is_file() raises PermissionError fails closed cleanly.
        monkeypatch.setattr(api, "sessions", sstore)
        orig_is_file = Path.is_file

        def deny_sess_is_file(self):
            if self == sess_path:
                raise PermissionError(f"denied reading {self}")
            return orig_is_file(self)

        with patch.object(Path, "is_file", deny_sess_is_file):
            perm_resp = client.get("/system/state-summary")
        assert perm_resp.status_code == 200
        perm_body = perm_resp.json()
        assert perm_body["jobs"]["store_initialized"] is True
        assert perm_body["jobs"]["status"] == "unavailable"
        assert perm_body["jobs"]["error_code"] == "PermissionError"
        assert perm_body["attention_required"] is True
        assert "denied reading" not in perm_resp.text
        assert str(tmp_path) not in perm_resp.text
    finally:
        sstore.repository.close()
