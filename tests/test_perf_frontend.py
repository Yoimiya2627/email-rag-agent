"""Focused tests for Phase 1 Streamlit frontend performance & responsiveness optimizations."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

st = pytest.importorskip("streamlit")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
requests = pytest.importorskip("requests")
HTTPAdapter = pytest.importorskip("requests.adapters").HTTPAdapter

APP = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
ACCOUNT = {
    "id": "a" * 32,
    "address": "perf@163.com",
    "display_name": "性能测试邮箱",
    "provider": "163",
    "credential_version": 1,
}


def _ok(value):
    return SimpleNamespace(
        ok=True,
        status_code=200,
        json=lambda: value,
        raise_for_status=lambda: None,
    )


# ── 1. Shared Pooled HTTP Client ─────────────────────────────────────────────

def test_http_session_reused_with_keep_alive_pool_outside_streamlit(monkeypatch):
    import frontend.app as app_mod

    # Importing frontend.app outside Streamlit must not crash or touch network.
    s1 = app_mod.get_http_session()
    s2 = app_mod.get_http_session()
    assert isinstance(s1, requests.Session)
    assert s1 is s2

    for scheme in ("http://", "https://"):
        adapter = s1.get_adapter(scheme + "127.0.0.1:8000")
        assert isinstance(adapter, HTTPAdapter)
        assert adapter._pool_connections == 10
        assert adapter._pool_maxsize == 20

    # When requests.get/post/delete are NOT monkeypatched, helpers must dispatch via Session.
    calls = []
    monkeypatch.setattr(s1, "get", lambda url, **kw: (calls.append(("get", url, kw)), _ok({"status": "ok"}))[1])
    monkeypatch.setattr(s1, "post", lambda url, **kw: (calls.append(("post", url, kw)), _ok({"ok": True}))[1])
    monkeypatch.setattr(s1, "delete", lambda url, **kw: (calls.append(("delete", url, kw)), _ok({"deleted": True}))[1])

    assert app_mod._get("/health", bypass_cache=True) == {"status": "ok"}
    assert app_mod._post("/warmup", {}) == {"ok": True}
    resp = app_mod._delete("/chat/history", params={"session_id": "s1"})
    assert resp.ok
    assert [c[0] for c in calls] == ["get", "post", "delete"]


def test_http_session_reused_across_streamlit_reruns():
    script = """
import streamlit as st
from requests.adapters import HTTPAdapter
import frontend.app as app_mod

session = app_mod.get_http_session()
adapter = session.get_adapter("http://127.0.0.1:8000")
st.session_state["session_id_obj"] = id(session)
st.session_state["is_http_adapter"] = isinstance(adapter, HTTPAdapter)
st.session_state["pool_cfg"] = (adapter._pool_connections, adapter._pool_maxsize)
"""
    app = AppTest.from_string(script, default_timeout=10).run()
    assert not app.exception
    first_id = app.session_state["session_id_obj"]
    assert app.session_state["is_http_adapter"] is True
    assert app.session_state["pool_cfg"] == (10, 20)
    app.run()
    assert not app.exception
    assert app.session_state["session_id_obj"] == first_id


def test_sse_stream_uses_pooled_session_when_requests_unpatched(monkeypatch):
    import frontend.app as app_mod

    session = app_mod.get_http_session()
    seen = []

    def fake_session_post(url, **kwargs):
        seen.append((url, kwargs))
        return nullcontext(_ok({"ok": True}))

    monkeypatch.setattr(session, "post", fake_session_post)
    with app_mod._http_request("post", "http://127.0.0.1:8000/chat/stream", stream=True, json={"query": "hi"}) as resp:
        assert resp.ok
    assert len(seen) == 1
    assert seen[0][0].endswith("/chat/stream")
    assert seen[0][1]["stream"] is True


# ── 2. Waterfall Deduplication, Short-TTL Cache & Mutation Invalidation ──────

def test_advanced_chat_deduplicates_health_and_caches_reads_across_reruns():
    gets = []

    def fake_get(url, **kwargs):
        gets.append(url)
        if url.endswith("/health"):
            return _ok({"status": "ok"})
        if url.endswith("/mailboxes"):
            return _ok({"accounts": []})
        if url.endswith("/index/status"):
            return _ok({"email_count": 3, "chunk_count": 9})
        return _ok({"jobs": [], "sessions": [], "turns": [], "approvals": []})

    with patch("requests.get", side_effect=fake_get):
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["workspace_page"] = "问答工作台"
        app.session_state["advanced_chat"] = True
        app.run()
        assert not app.exception
        # Deduplicated: /health called ONCE (not twice for sidebar + advanced chat).
        assert sum(u.endswith("/health") for u in gets) == 1
        assert sum(u.endswith("/mailboxes") for u in gets) == 1
        assert sum(u.endswith("/index/status") for u in gets) == 1

        # Subsequent reruns within TTL hit session cache -> zero redundant HTTP fetches.
        app.run()
        app.run()
        assert not app.exception
        assert sum(u.endswith("/health") for u in gets) == 1
        assert sum(u.endswith("/mailboxes") for u in gets) == 1
        assert sum(u.endswith("/index/status") for u in gets) == 1


def test_advanced_chat_offline_health_called_once_per_rerun_and_not_cached():
    health_calls = []

    def fake_get(url, **kwargs):
        if url.endswith("/health"):
            health_calls.append(url)
            raise requests.exceptions.ConnectionError("offline")
        if url.endswith("/mailboxes"):
            return _ok({"accounts": []})
        return _ok({})

    with patch("requests.get", side_effect=fake_get):
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["workspace_page"] = "问答工作台"
        app.session_state["advanced_chat"] = True
        app.run()
        assert not app.exception
        # Even when /health fails (not cached), sidebar result is reused in advanced chat.
        assert len(health_calls) == 1
        # Failure is NOT cached: next rerun retries once.
        app.run()
        assert len(health_calls) == 2


class _CachingMailboxBackend:
    def __init__(self, *, location_count=1):
        self.accounts = [ACCOUNT]
        self.parsed_count = 5
        self.schedule = {
            "enabled": False,
            "folders": ["INBOX"],
            "interval_seconds": 300,
            "max_messages": 100,
            "revision": 1,
            "last_job_id": None,
            "worker_enabled": True,
            "state": "disabled",
        }
        self.job_status = "running"
        self.gets = []
        self.posts = []
        self.location_count = location_count

    def get(self, url, **kwargs):
        self.gets.append((url, dict(kwargs.get("params") or {})))
        if url.endswith("/mailboxes"):
            return _ok({"accounts": list(self.accounts), "local_only": True})
        if url.endswith("/health"):
            return _ok({"status": "ok"})
        if url.endswith("/index/status"):
            return _ok({"email_count": self.parsed_count, "chunk_count": self.parsed_count * 2})
        if url.endswith("/report"):
            return _ok({
                "folders": [{"name": "INBOX", "remote_count": self.parsed_count}],
                "remote_snapshot_count": self.parsed_count,
                "parsed": self.parsed_count,
                "failed": 0,
                "not_downloaded": 0,
                "body_empty": 0,
                "decode_suspect": 0,
                "attachments": {},
                "issues": {},
            })
        if url.endswith("/schedule"):
            return _ok(dict(self.schedule))
        if url.endswith("/messages"):
            return _ok({
                "items": [{"key": "msg-1", "subject": "测试邮件", "folder": "INBOX", "uid": 1}],
                "total": 1,
                "next_offset": None,
            })
        if "/messages/" in url:
            locations = [{"page": i + 1, "offset": i * 10} for i in range(self.location_count)]
            return _ok({
                "email": {
                    "subject": "测试邮件",
                    "sender": "sender@example.test",
                    "date": "2026-09-12",
                    "body": "正文内容",
                    "source": {"provider": "163"},
                    "decode_quality": {"status": "ok"},
                    "attachments": [
                        {
                            "filename": "report.pdf",
                            "status": "complete",
                            "text": "附件摘要",
                            "locations": locations,
                        }
                    ],
                },
                "flags": ["\\Seen"],
                "folder": "INBOX",
            })
        if "/jobs/" in url:
            return _ok({"id": "sync-job-1", "kind": "imap_sync", "status": self.job_status, "progress": {"attempted": 5, "parsed": 5, "failed": 0}})
        if url.endswith("/agent/approvals"):
            return _ok({
                "approvals": [
                    {
                        "approval_id": "appr-1",
                        "status": "pending",
                        "payload_hash": "abc",
                        "payload": {"to": ["a@b.test"], "subject": "S", "body": "B", "execution_binding": {"provider": "simulated"}},
                    }
                ]
            })
        return _ok({"jobs": [], "sessions": [], "turns": [], "approvals": []})

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs.get("json")))
        if url.endswith("/mailboxes"):
            second = {**ACCOUNT, "id": "b" * 32, "address": "new@163.com", "display_name": "新邮箱"}
            self.accounts.append(second)
            return _ok(second)
        if url.endswith("/connect"):
            return _ok({"folders": [{"name": "INBOX", "display_name": "收件箱", "selectable": True}]})
        if url.endswith("/sync"):
            self.parsed_count += 3
            return _ok({"id": "sync-job-1", "kind": "imap_sync", "status": "queued"})
        if url.endswith("/schedule"):
            self.schedule.update(kwargs["json"], revision=self.schedule["revision"] + 1)
            self.schedule["state"] = "waiting" if self.schedule["enabled"] else "disabled"
            return _ok(dict(self.schedule))
        if url.endswith("/index/clear"):
            self.parsed_count = 0
            return _ok({"success": True})
        if "/agent/approvals/" in url:
            return _ok({"status": "approved", "result": {"sent": False}})
        return _ok({"ok": True})


def _btn(app, label):
    return next(b for b in app.button if b.label == label)


def test_mailbox_cache_hits_on_reruns_and_invalidates_on_mutations():
    backend = _CachingMailboxBackend()
    fake_now = [100.0]

    with patch("requests.get", side_effect=backend.get), \
         patch("requests.post", side_effect=backend.post), \
         patch("time.monotonic", side_effect=lambda: fake_now[0]):
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["workspace_page"] = "我的邮箱"
        app.run()
        assert not app.exception
        initial_report_gets = sum(u.endswith("/report") for u, _ in backend.gets)
        initial_sched_gets = sum(u.endswith("/schedule") for u, _ in backend.gets)
        initial_msg_gets = sum(u.endswith("/messages") for u, _ in backend.gets)
        assert initial_report_gets == 1
        assert initial_sched_gets == 1
        assert initial_msg_gets == 1

        # Clicking reruns within 5s TTL must hit cache without re-fetching report/schedule/messages.
        fake_now[0] += 1.0
        app.run()
        assert sum(u.endswith("/report") for u, _ in backend.gets) == 1
        assert sum(u.endswith("/schedule") for u, _ in backend.gets) == 1
        assert sum(u.endswith("/messages") for u, _ in backend.gets) == 1

        # Advancing clock past 5s TTL expires cache and fetches fresh data.
        fake_now[0] += 6.0
        app.run()
        assert sum(u.endswith("/report") for u, _ in backend.gets) == 2

        # 1) Sync trigger immediately invalidates cache (even within TTL).
        before_sync_report = sum(u.endswith("/report") for u, _ in backend.gets)
        _btn(app, "立即同步").click().run()
        assert not app.exception
        # Next rerun within TTL must refetch /report because sync invalidated the cache!
        app.run()
        assert sum(u.endswith("/report") for u, _ in backend.gets) > before_sync_report
        assert any("已同步 8 封" in c.value for c in app.caption)

        # 2) Manual refresh button in settings immediately invalidates cache within TTL.
        next(r for r in app.radio if r.label == "工作区").set_value("同步与设置").run()
        backend.parsed_count = 42
        before_manual_refresh = sum(u.endswith("/report") for u, _ in backend.gets)
        _btn(app, "刷新同步与解析报告").click().run()
        assert not app.exception
        assert sum(u.endswith("/report") for u, _ in backend.gets) > before_manual_refresh
        assert any(m.label == "解析成功" and m.value == "42" for m in app.metric)

        # 3) Schedule save immediately invalidates /schedule cache within TTL.
        _btn(app, "测试连接并读取文件夹").click().run()
        before_sched_save = sum(u.endswith("/schedule") for u, _ in backend.gets)
        next(c for c in app.checkbox if c.label == "启用后台自动同步").check()
        _btn(app, "保存自动同步设置").click().run()
        app.run()
        assert sum(u.endswith("/schedule") for u, _ in backend.gets) > before_sched_save

        # 4) Account add immediately invalidates /mailboxes cache within TTL.
        before_acct_save = sum(u.endswith("/mailboxes") for u, _ in backend.gets)
        next(t for t in app.text_input if t.label == "163 邮箱地址").set_value("new@163.com")
        next(t for t in app.text_input if t.label == "客户端授权码").set_value("secret")
        _btn(app, "加密保存账号").click().run()
        assert not app.exception
        assert sum(u.endswith("/mailboxes") for u, _ in backend.gets) > before_acct_save
        assert len(next(s for s in app.selectbox if s.label == "当前邮箱").options) == 2

        # 5) Approval action & index clear immediately invalidate cache within TTL.
        app.session_state["workspace_page"] = "问答工作台"
        app.session_state["advanced_chat"] = True
        app.run()
        before_approval_health = sum(u.endswith("/health") for u, _ in backend.gets)
        next(c for c in app.checkbox if c.label == "加载审批待办").check().run()
        _btn(app, "批准创建草稿").click().run()
        app.run()
        assert sum(u.endswith("/health") for u, _ in backend.gets) > before_approval_health

        before_clear_idx = sum(u.endswith("/index/status") for u, _ in backend.gets)
        _btn(app, "🗑️ 清除索引").click().run()
        app.run()
        assert sum(u.endswith("/index/status") for u, _ in backend.gets) > before_clear_idx


# ── 3. Idle Polling Suppression vs Active Polling ────────────────────────────

def test_jobs_panel_suppresses_idle_polling_and_polls_only_when_active():
    jobs_state = {"jobs": []}
    job_gets = []

    def fake_get(url, **kwargs):
        if url.endswith("/jobs"):
            job_gets.append(url)
            return _ok({"jobs": list(jobs_state["jobs"]), "next_offset": None})
        if url.endswith("/health"):
            return _ok({"status": "ok"})
        if url.endswith("/index/status"):
            return _ok({"email_count": 1, "chunk_count": 1})
        return _ok({"accounts": [], "sessions": [], "turns": [], "approvals": []})

    def fake_post(url, **kwargs):
        if url.endswith("/resume"):
            jobs_state["jobs"] = [{"id": "job-1", "kind": "agent", "status": "running"}]
            return _ok({"id": "job-1", "status": "running"})
        return _ok({"ok": True})

    with patch("requests.get", side_effect=fake_get), \
         patch("requests.post", side_effect=fake_post), \
         patch("streamlit.fragment", wraps=st.fragment) as fragment:
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["workspace_page"] = "问答工作台"
        app.session_state["advanced_chat"] = True

        # Hidden jobs panel: zero /jobs requests, zero polling fragments.
        app.run()
        assert not app.exception
        assert job_gets == []
        assert fragment.call_count == 0

        # Shown with empty jobs -> NO polling fragment!
        next(c for c in app.checkbox if c.label == "显示后台任务").check().run()
        assert not app.exception
        assert len(job_gets) == 1
        assert fragment.call_count == 0

        # Shown with only terminal jobs -> STILL NO polling fragment!
        jobs_state["jobs"] = [{"id": "job-1", "kind": "agent", "status": "succeeded"}]
        app.run()
        assert not app.exception
        assert fragment.call_count == 0
        assert any(b.label == "刷新任务列表" for b in app.button)

        # Active running job -> polling fragment enabled with run_every=2!
        jobs_state["jobs"] = [{"id": "job-1", "kind": "agent", "status": "running"}]
        app.run()
        assert not app.exception
        assert fragment.call_count == 1
        assert fragment.call_args.kwargs["run_every"] == 2

        # Transitions back to succeeded -> polling stops (no new run_every=2 call)!
        fragment.reset_mock()
        jobs_state["jobs"] = [{"id": "job-1", "kind": "agent", "status": "succeeded"}]
        app.run()
        assert not app.exception
        assert fragment.call_count == 0

        # Resuming an interrupted resumable job restarts polling immediately!
        jobs_state["jobs"] = [{"id": "job-1", "kind": "agent", "status": "interrupted", "resumable": True}]
        app.run()
        assert fragment.call_count == 0
        _btn(app, "从保存的检查点继续").click().run()
        assert not app.exception
        assert fragment.call_count >= 1
        assert fragment.call_args.kwargs["run_every"] == 2


@pytest.mark.parametrize("state,expected_run_every", [
    ("waiting", None),
    ("blocked", None),
    ("active", 2),
    ("running", 2),
    ("queued", 2),
])
def test_mailbox_sync_progress_polls_only_when_sync_active(state, expected_run_every):
    backend = _CachingMailboxBackend()
    backend.schedule.update(enabled=True, worker_enabled=True, revision=2, state=state, next_due=9999999999)

    with patch("requests.get", side_effect=backend.get), \
         patch("requests.post", side_effect=backend.post), \
         patch("streamlit.fragment", wraps=st.fragment) as fragment:
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["workspace_page"] = "我的邮箱"
        app.run()
        assert not app.exception
        assert fragment.call_count >= 1
        assert fragment.call_args.kwargs["run_every"] == expected_run_every


def test_mailbox_active_schedule_poll_tick_bypasses_read_cache():
    import frontend.app as app_mod
    from frontend.mailbox_view import _get_fresh, _render_sync_progress

    # Verify _get_fresh falls back cleanly for 1-arg test stubs without bypass_cache.
    assert _get_fresh(lambda path: {"path": path}, "/mailboxes/a/schedule") == {"path": "/mailboxes/a/schedule"}

    # Simulate an active scheduled sync ('active' from core/mail_schedule.py) whose
    # /schedule response is ALREADY cached in the 5s read cache, then changes to 'waiting'
    # before the 2s poll tick fires. The poll tick must bypass the 5s cache and call st.rerun().
    state_dict = {}
    captured_fragment = {}
    reruns = []
    schedule_payload = {
        "enabled": True,
        "worker_enabled": True,
        "revision": 2,
        "state": "active",
        "last_job_id": None,
        "next_due": 9999999999,
    }
    http_gets = []

    def fake_get(url, **kwargs):
        http_gets.append(url)
        return _ok(dict(schedule_payload))

    def fake_fragment(*, run_every=None):
        def decorator(fn):
            captured_fragment["run_every"] = run_every
            captured_fragment["fn"] = fn
            return fn
        return decorator

    stub_st = SimpleNamespace(
        session_state=state_dict,
        fragment=fake_fragment,
        caption=Mock(),
        warning=Mock(),
        info=Mock(),
        button=lambda *a, **k: False,
        rerun=lambda *a, **k: reruns.append(True),
    )

    with patch.object(app_mod, "st", stub_st), patch("requests.get", side_effect=fake_get):
        # Prime the 5s TTL read cache with state='active'.
        cached_initial = app_mod._get("/mailboxes/" + ACCOUNT["id"] + "/schedule")
        assert cached_initial["state"] == "active"
        assert len(http_gets) == 1

        # Initial render uses passed schedule (no duplicate GET) and registers 2s poll timer.
        _render_sync_progress(stub_st, app_mod._get, ACCOUNT["id"], cached_initial)
        assert captured_fragment["run_every"] == 2
        assert len(http_gets) == 1
        assert reruns == []

        # Backend transitions schedule to 'waiting' BEFORE 5s TTL expires; 2s poll tick fires.
        schedule_payload["state"] = "waiting"
        captured_fragment["fn"]()

        # Poll tick MUST have bypassed the 5s cache, fetched live 'waiting', invalidated cache, and rerun.
        assert len(http_gets) == 2
        assert len(reruns) == 1
        assert state_dict.get("_http_read_cache_rev", 0) >= 1


def test_mailbox_sync_does_not_refetch_succeeded_job_on_idle_clicks():
    backend = _CachingMailboxBackend()
    backend.job_status = "succeeded"
    backend.schedule.update(enabled=False, last_job_id="sync-job-1", revision=1)

    with patch("requests.get", side_effect=backend.get), \
         patch("requests.post", side_effect=backend.post), \
         patch("streamlit.fragment", wraps=st.fragment) as fragment:
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["workspace_page"] = "我的邮箱"
        app.run()
        assert not app.exception
        assert fragment.call_args.kwargs["run_every"] is None
        job_get_count = sum("/jobs/sync-job-1" in u for u, _ in backend.gets)

        # Idle reruns (e.g. clicking emails) must NOT keep polling /jobs/sync-job-1.
        app.run()
        app.run()
        assert sum("/jobs/sync-job-1" in u for u, _ in backend.gets) == job_get_count

        # Manual refresh clears cached job snapshot and refetches.
        _btn(app, "刷新同步状态").click().run()
        assert sum("/jobs/sync-job-1" in u for u, _ in backend.gets) > job_get_count


def test_agent_activity_stops_refetching_after_delivery():
    import sys
    from types import ModuleType

    script = """
import streamlit as st
from frontend.agent_activity import render_agent_activity
from perf_agent_activity_svc import get, post
st.session_state["busy"] = render_agent_activity(st, get, post)
"""
    svc = ModuleType("perf_agent_activity_svc")
    svc.gets = []
    svc.job = {
        "id": "job-done",
        "kind": "agent",
        "status": "succeeded",
        "result": {"answer": "已完成", "intent": "general", "sources": [], "metadata": {"session_id": "s1"}},
    }
    svc.get = lambda path: (svc.gets.append(path), svc.job)[1]
    svc.post = lambda path: {"ok": True}

    with patch.dict(sys.modules, {"perf_agent_activity_svc": svc}), \
         patch("streamlit.fragment", wraps=st.fragment) as fragment:
        app = AppTest.from_string(script, default_timeout=10)
        app.session_state["session_id"] = "s1"
        app.session_state["messages"] = []
        app.session_state["agent_job_by_session"] = {"s1": "job-done"}
        app.run()
        assert not app.exception
        assert not app.session_state["busy"]
        assert fragment.call_args.kwargs["run_every"] is None
        calls_after_delivery = len(svc.gets)

        # Further reruns must neither poll nor re-fetch the delivered job.
        app.run()
        app.run()
        assert len(svc.gets) == calls_after_delivery


# ── 4. SSE Flush Throttling & Default Streaming Env Override ─────────────────

def test_sse_throttler_guarantees_first_final_and_bounded_intermediate_flushes():
    import frontend.app as app_mod

    renders = []
    now = [0.0]
    throttler = app_mod._StreamMarkdownThrottler(
        renders.append,
        interval=0.06,
        clock=lambda: now[0],
    )

    # 200 tokens arriving 1 ms apart (total 200 ms): expect immediate first flush + ~3 timed flushes + 1 final flush.
    for i in range(200):
        now[0] = i * 0.001
        throttler.push(f"t{i} ")

    # First token must have flushed immediately with cursor.
    assert renders[0] == "t0 ▌"
    # Intermediate flushes must be strictly bounded (4 flushes at 0, 60, 120, 180 ms — 50x fewer than 200).
    assert len(renders) <= 5

    # Final flush must deliver ALL 200 tokens without cursor.
    final = throttler.finish()
    expected = "".join(f"t{i} " for i in range(200))
    assert final == expected
    assert renders[-1] == expected
    assert not renders[-1].endswith("▌")


def test_sse_throttler_handles_empty_tokens_and_error_fallback():
    import frontend.app as app_mod

    renders = []
    throttler = app_mod._StreamMarkdownThrottler(renders.append, interval=0.06, clock=lambda: 1.0)
    assert throttler.push("") is False
    assert renders == []
    assert throttler.push("partial") is True
    assert renders == ["partial▌"]
    throttler.finish("partial")
    assert renders == ["partial▌", "partial"]


def test_sse_streaming_app_burst_renders_complete_answer_and_env_default(monkeypatch):
    tokens = [f"词{i}" for i in range(120)]
    expected_answer = "".join(tokens)
    placeholder_markdowns = []
    real_empty = st.empty

    class _CountingPlaceholder:
        def __init__(self, inner):
            self._inner = inner

        def markdown(self, body, *args, **kwargs):
            placeholder_markdowns.append(body)
            return self._inner.markdown(body, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def fake_get(url, **kwargs):
        if url.endswith("/mailboxes"):
            return _ok({"accounts": []})
        if url.endswith("/health"):
            return _ok({"status": "ok"})
        return _ok({})

    def fake_post(url, **kwargs):
        assert url.endswith("/chat/stream")
        return nullcontext(_ok({"ok": True}))

    def fake_sse(_resp):
        events = [{"intent": "general"}] + [{"token": tok} for tok in tokens]
        return SimpleNamespace(
            events=lambda: iter([
                *(SimpleNamespace(data=json.dumps(e)) for e in events),
                SimpleNamespace(data="[DONE]"),
            ])
        )

    # Verify FRONTEND_DEFAULT_STREAM=true defaults toggle ON, while default remains False.
    monkeypatch.setenv("FRONTEND_DEFAULT_STREAM", "true")
    with patch("requests.get", side_effect=fake_get), \
         patch("requests.post", side_effect=fake_post), \
         patch("sseclient.SSEClient", side_effect=fake_sse), \
         patch("streamlit.empty", side_effect=lambda: _CountingPlaceholder(real_empty())):
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        assert not app.exception
        assert next(t for t in app.toggle if t.label == "流式输出").value is True
        app.chat_input[0].set_value("测试流式节流").run()
        assert not app.exception
        assert app.session_state["messages"][-1]["content"] == expected_answer
        # Immediate first-token flush, bounded intermediate flushes (far fewer than 120), complete final flush.
        assert placeholder_markdowns[0] == "词0▌"
        assert placeholder_markdowns[-1] == expected_answer
        assert len(placeholder_markdowns) <= 10


# ── 5. Bounded Attachment Locations & Chat / Evidence Re-Render Cost ─────────

def test_attachment_locations_bounded_preview_and_explicit_show_all_unit():
    from frontend.mailbox_view import ATTACHMENT_LOCATIONS_PREVIEW_LIMIT, _render_message

    locations = [{"page": i, "line": i * 2} for i in range(5000)]
    email = {
        "subject": "大附件邮件",
        "sender": "sender@example.test",
        "body": "正文",
        "attachments": [{"filename": "big.pdf", "status": "complete", "text": "摘要", "locations": locations}],
    }

    # Case 1: Default (checkbox returns False) -> bounded preview of 50 dicts only.
    json_calls = []
    captions = []
    checkbox_calls = []
    stub_st = SimpleNamespace(
        html=Mock(),
        caption=captions.append,
        divider=Mock(),
        text_area=Mock(),
        json=json_calls.append,
        checkbox=lambda label, value=False, key=None: (checkbox_calls.append((label, value, key)), False)[1],
        container=lambda **k: nullcontext(),
        expander=lambda *a, **k: nullcontext(),
    )
    _render_message(stub_st, lambda _ep: {"email": email, "flags": [], "folder": "INBOX"}, "/m", "k1")
    loc_payloads = [p for p in json_calls if isinstance(p, list)]
    assert len(loc_payloads) == 1
    assert len(loc_payloads[0]) == ATTACHMENT_LOCATIONS_PREVIEW_LIMIT == 50
    assert any("5000" in c for c in captions)
    assert len(checkbox_calls) == 1 and "5000" in checkbox_calls[0][0]

    # Case 2: Explicit opt-in (checkbox returns True) -> full 5,000 dicts rendered.
    json_calls.clear()
    stub_st.checkbox = lambda label, value=False, key=None: True
    _render_message(stub_st, lambda _ep: {"email": email, "flags": [], "folder": "INBOX"}, "/m", "k1")
    loc_payloads = [p for p in json_calls if isinstance(p, list)]
    assert len(loc_payloads) == 1 and len(loc_payloads[0]) == 5000

    # Case 3: Minimal st stub without checkbox still stays bounded to 50.
    json_calls.clear()
    minimal_st = SimpleNamespace(
        html=Mock(),
        caption=Mock(),
        divider=Mock(),
        text_area=Mock(),
        json=json_calls.append,
        container=lambda **k: nullcontext(),
        expander=lambda *a, **k: nullcontext(),
    )
    _render_message(minimal_st, lambda _ep: {"email": email, "flags": [], "folder": "INBOX"}, "/m", "k1")
    loc_payloads = [p for p in json_calls if isinstance(p, list)]
    assert len(loc_payloads) == 1 and len(loc_payloads[0]) == 50


def test_attachment_locations_bounded_preview_in_streamlit_app():
    backend = _CachingMailboxBackend(location_count=5000)

    with patch("requests.get", side_effect=backend.get), patch("requests.post", side_effect=backend.post):
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["workspace_page"] = "我的邮箱"
        app.run()
        _btn(app, "测试邮件").click().run()
        assert not app.exception

        # Default render dumps only 50 location entries, NOT 5,000.
        list_jsons = [json.loads(item.value) for item in app.json if json.loads(item.value).__class__ is list]
        assert len(list_jsons) == 1
        assert len(list_jsons[0]) == 50
        show_all = next(c for c in app.checkbox if "显示全部 5000 条位置记录" in c.label)
        assert show_all.value is False

        # Toggling checkbox explicitly loads all 5,000 entries (and message payload is served from cache!).
        msg_detail_gets = sum("/messages/msg-1" in u for u, _ in backend.gets)
        show_all.check().run()
        assert not app.exception
        list_jsons_all = [json.loads(item.value) for item in app.json if json.loads(item.value).__class__ is list]
        assert len(list_jsons_all) == 1
        assert len(list_jsons_all[0]) == 5000
        assert sum("/messages/msg-1" in u for u, _ in backend.gets) == msg_detail_gets


def test_evidence_ref_digest_matches_sha256_and_caches():
    from frontend.evidence_view import _ref_digest, _ref_digest_from_items

    _ref_digest_from_items.cache_clear()
    ref = {
        "email_id": "e1",
        "chunk_id": "e1_c0",
        "source_version": "gen-1",
        "visible_start": 0,
        "visible_end": 120,
        "visible_hash": "abc123",
    }
    expected = hashlib.sha256(json.dumps(ref, sort_keys=True).encode()).hexdigest()[:16]
    assert _ref_digest(ref) == expected
    assert _ref_digest(ref) == expected
    info = _ref_digest_from_items.cache_info()
    assert info.hits >= 1 and info.misses == 1


def test_chat_history_window_caps_initial_render_and_expands_on_click():
    def fake_get(url, **kwargs):
        if url.endswith("/mailboxes"):
            return _ok({"accounts": []})
        if url.endswith("/health"):
            return _ok({"status": "ok"})
        return _ok({})

    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"历史消息-{i}"}
        for i in range(50)
    ]
    with patch("requests.get", side_effect=fake_get):
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["session_id"] = "long-session"
        app.session_state["messages"] = messages
        app.run()
        assert not app.exception
        rendered = [m.value for m in app.markdown]
        assert "历史消息-49" in rendered
        assert "历史消息-10" in rendered
        assert "历史消息-0" not in rendered
        _btn(app, "显示更早的 10 条消息").click().run()
        assert not app.exception
        rendered_all = [m.value for m in app.markdown]
        assert "历史消息-0" in rendered_all
        assert "历史消息-49" in rendered_all
