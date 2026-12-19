"""Tests for /chat/sessions title previews and ChatGPT/DeepSeek-style sidebar history."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

import api.main as api
from api.sessions import SessionStore
from core.session_repository import (
    SESSION_TITLE_MAX_CHARS,
    SessionRepository,
    format_session_title,
)

APP = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


def _require_frontend_deps():
    st_mod = pytest.importorskip("streamlit")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    requests_mod = pytest.importorskip("requests")
    return st_mod, app_test, requests_mod


def _ok(value, status_code=200):
    return SimpleNamespace(
        ok=200 <= status_code < 300,
        status_code=status_code,
        json=lambda: value,
        raise_for_status=lambda: None,
    )


def _append(repo: SessionRepository, owner: str, sid: str, query: str, answer: str = "ok", *, turn_id: str):
    rev = repo.revision(owner, sid)
    return repo.append_turns(
        owner,
        sid,
        [{"turn_id": turn_id, "query": query, "answer": answer, "include_in_context": True}],
        expected_revision=rev,
    )


# ── 1. Backend: SessionRepository title extraction & single-query contract ───


def test_format_session_title_collapses_whitespace_and_truncates_cleanly():
    assert format_session_title(None) == ""
    assert format_session_title("") == ""
    assert format_session_title("   \n\t  ") == ""
    assert format_session_title("  帮我查一下\n  昨天的\t发票邮件  ") == "帮我查一下 昨天的 发票邮件"

    exact = "a" * SESSION_TITLE_MAX_CHARS
    assert format_session_title(exact) == exact

    too_long = "a" * (SESSION_TITLE_MAX_CHARS + 5)
    formatted = format_session_title(too_long)
    assert len(formatted) == SESSION_TITLE_MAX_CHARS
    assert formatted.endswith("…")
    assert formatted[:-1] == "a" * (SESSION_TITLE_MAX_CHARS - 1)

    # Trailing space right before truncation boundary is stripped before ellipsis.
    spaced = ("word " * 12).strip()
    truncated = format_session_title(spaced, max_chars=11)
    assert truncated == "word word…"
    assert len(truncated) <= 11
    assert not truncated.endswith(" …")


def test_list_sessions_page_returns_first_user_query_title_and_preserves_contract(tmp_path):
    repo = SessionRepository(tmp_path / "sessions.sqlite3")
    try:
        _append(repo, "owner", "s-alpha", "  第一轮问题：\n查一下\tQ1 报销邮件  ", "回复1", turn_id="t1")
        _append(repo, "owner", "s-alpha", "第二轮追问不应该覆盖标题", "回复2", turn_id="t2")

        long_query = (
            "请帮我详细总结过去三个月来自财务部关于年度预算审批、季度费用报销与增值税发票核对的所有往来邮件内容及待办事项"
        )
        assert len(long_query) > SESSION_TITLE_MAX_CHARS
        _append(repo, "owner", "s-long", long_query, "长回复", turn_id="t3")

        # Empty-turn session row (e.g. created before any persisted turn)
        with repo._connect() as db:
            db.execute(
                "INSERT INTO sessions(owner_id, session_id, revision, updated_at) VALUES (?,?,?,?)",
                ("owner", "s-empty", 0, "2020-01-01T00:00:00+00:00"),
            )

        # Other owner with same session_id must never leak into title or turn_count
        _append(repo, "other", "s-alpha", "机密问题", "机密回复", turn_id="t-other")

        page = repo.list_sessions_page("owner", limit=10, offset=0)
        assert set(page.keys()) == {"sessions", "next_offset"}
        assert page["next_offset"] is None

        by_id = {row["session_id"]: row for row in page["sessions"]}
        assert set(by_id.keys()) == {"s-alpha", "s-long", "s-empty"}

        expected_keys = {"session_id", "updated_at", "revision", "turn_count", "title"}
        for row in page["sessions"]:
            assert set(row.keys()) == expected_keys

        assert by_id["s-alpha"]["turn_count"] == 2
        assert by_id["s-alpha"]["title"] == "第一轮问题： 查一下 Q1 报销邮件"

        assert by_id["s-long"]["turn_count"] == 1
        assert len(by_id["s-long"]["title"]) <= SESSION_TITLE_MAX_CHARS
        assert by_id["s-long"]["title"].endswith("…")
        assert by_id["s-long"]["title"].startswith("请帮我详细总结")

        assert by_id["s-empty"]["turn_count"] == 0
        assert by_id["s-empty"]["title"] == ""

        # Appending another turn to s-alpha bumps updated_at but keeps earliest query title.
        _append(repo, "owner", "s-alpha", "第三轮后续问题", "回复3", turn_id="t4")
        reordered = repo.list_sessions_page("owner", limit=10, offset=0)["sessions"]
        assert reordered[0]["session_id"] == "s-alpha"
        assert reordered[0]["turn_count"] == 3
        assert reordered[0]["title"] == "第一轮问题： 查一下 Q1 报销邮件"
    finally:
        repo.close()


def test_list_sessions_page_pagination_and_single_batched_sql_query(tmp_path):
    repo = SessionRepository(tmp_path / "sessions.sqlite3")
    try:
        for i in range(25):
            _append(repo, "owner", f"sess-{i:02d}", f"会话标题 {i:02d}", "ok", turn_id=f"a-{i}")
            _append(repo, "owner", f"sess-{i:02d}", f"后续问题 {i:02d}", "ok", turn_id=f"b-{i}")

        executed_sql: list[str] = []
        with repo._connect() as db:
            db.set_trace_callback(executed_sql.append)
        try:
            page1 = repo.list_sessions_page("owner", limit=10, offset=0)
            queries_for_10 = [q for q in executed_sql if q.lstrip().upper().startswith("SELECT")]
            executed_sql.clear()

            page2 = repo.list_sessions_page("owner", limit=25, offset=0)
            queries_for_25 = [q for q in executed_sql if q.lstrip().upper().startswith("SELECT")]
        finally:
            with repo._connect() as db:
                db.set_trace_callback(None)

        # Strictly constant 2 SQL statements (1 page + 1 batched turns query for counts & titles, ZERO N+1!).
        assert len(queries_for_10) == 2
        assert len(queries_for_25) == 2

        assert len(page1["sessions"]) == 10
        assert page1["next_offset"] == 10
        assert len(page2["sessions"]) == 25
        assert page2["next_offset"] is None
        for row in page2["sessions"]:
            idx = row["session_id"].split("-")[1]
            assert row["title"] == f"会话标题 {idx}"
            assert row["turn_count"] == 2
    finally:
        repo.close()


# ── 2. Backend: FastAPI /chat/sessions & DELETE /chat/history ────────────────


def test_chat_sessions_endpoint_returns_titles_and_reflects_delete(tmp_path):
    store = SessionStore(path=tmp_path / "sessions.sqlite3")
    try:
        store.record_result("local", "s-one", "  帮我找一下合同附件  ", "找到了")
        store.record_result("local", "s-one", "再看看签名日期", "日期是5月1日")
        store.record_result("local", "s-two", "谁给我发邮件最多？", "统计结果")
        store.record_result("other", "s-secret", "他人隐私对话", "不可见")

        client = TestClient(api.app)
        with patch.object(api, "sessions", store):
            resp = client.get("/chat/sessions", params={"limit": 10, "offset": 0})
            assert resp.status_code == 200
            body = resp.json()
            assert body["next_offset"] is None
            by_id = {row["session_id"]: row for row in body["sessions"]}
            assert set(by_id.keys()) == {"s-one", "s-two"}
            assert by_id["s-one"]["title"] == "帮我找一下合同附件"
            assert by_id["s-one"]["turn_count"] == 2
            assert by_id["s-two"]["title"] == "谁给我发邮件最多？"
            assert by_id["s-two"]["turn_count"] == 1

            del_resp = client.delete("/chat/history", params={"session_id": "s-one"})
            assert del_resp.status_code == 200

            after = client.get("/chat/sessions", params={"limit": 10, "offset": 0}).json()
            assert [row["session_id"] for row in after["sessions"]] == ["s-two"]
    finally:
        store.repository.close()


def test_chat_sessions_endpoint_pagination_preserves_titles_and_keys(tmp_path):
    store = SessionStore(path=tmp_path / "sessions.sqlite3")
    try:
        for i in range(5):
            store.record_result("local", f"p-{i}", f"分页会话 {i} 首轮提问", "回答")
        client = TestClient(api.app)
        with patch.object(api, "sessions", store):
            page1 = client.get("/chat/sessions", params={"limit": 3, "offset": 0})
            assert page1.status_code == 200
            body1 = page1.json()
            assert len(body1["sessions"]) == 3
            assert body1["next_offset"] == 3
            page2 = client.get("/chat/sessions", params={"limit": 3, "offset": body1["next_offset"]})
            assert page2.status_code == 200
            body2 = page2.json()
            assert len(body2["sessions"]) == 2
            assert body2["next_offset"] is None
            all_rows = body1["sessions"] + body2["sessions"]
            assert len({r["session_id"] for r in all_rows}) == 5
            for row in all_rows:
                idx = row["session_id"].split("-")[1]
                assert row["title"] == f"分页会话 {idx} 首轮提问"
                assert {"session_id", "updated_at", "revision", "turn_count", "title"} <= set(row.keys())
    finally:
        store.repository.close()


def test_in_memory_session_store_list_sessions_title_parity():
    store = SessionStore()
    store.record_result("local", "mem-1", "  内存首轮\n提问  ", "回答1")
    store.record_result("local", "mem-1", "第二轮追问不覆盖标题", "回答2")
    long_q = "a" * (SESSION_TITLE_MAX_CHARS + 10)
    store.record_result("local", "mem-long", long_q, "长回答")
    store.record_result("other", "mem-secret", "其他用户问题", "保密")
    # Empty turn session in memory
    with store.turn("local", "mem-empty"):
        pass

    page = store.list_sessions_page("local", limit=10, offset=0)
    assert set(page.keys()) == {"sessions", "next_offset"}
    assert page["next_offset"] is None
    by_id = {row["session_id"]: row for row in page["sessions"]}
    assert set(by_id.keys()) == {"mem-1", "mem-long", "mem-empty"}
    assert by_id["mem-1"]["title"] == "内存首轮 提问"
    assert by_id["mem-1"]["turn_count"] == 2
    assert by_id["mem-long"]["title"] == format_session_title(long_q)
    assert by_id["mem-long"]["title"].endswith("…")
    assert by_id["mem-empty"]["title"] == ""
    assert by_id["mem-empty"]["turn_count"] == 0

    client = TestClient(api.app)
    with patch.object(api, "sessions", store):
        resp = client.get("/chat/sessions", params={"limit": 10, "offset": 0})
        assert resp.status_code == 200
        api_by_id = {row["session_id"]: row for row in resp.json()["sessions"]}
        assert api_by_id["mem-1"]["title"] == "内存首轮 提问"
        assert api_by_id["mem-empty"]["title"] == ""
        assert "mem-secret" not in api_by_id


# ── 3. Frontend: Unit helpers for formatting & cache invalidation ────────────


def test_sidebar_label_formatting_fallback_and_markdown_safety():
    _require_frontend_deps()
    import frontend.app as app_mod

    label, tooltip = app_mod._format_sidebar_session_label(
        {"session_id": "abcdef1234567890", "title": "  昨天的 发票  ", "turn_count": 3}
    )
    assert label == "昨天的 发票"
    assert tooltip == "昨天的 发票（3 轮）"

    # Blank / missing title falls back to short ID (12 chars)
    fallback_label, fallback_tip = app_mod._format_sidebar_session_label(
        {"session_id": "550e8400-e29b-41d4-a716-446655440000", "title": "   ", "turn_count": 1}
    )
    assert fallback_label == "550e8400-e29"
    assert "550e8400-e29" in fallback_tip

    # Markdown links / images / formatting in user query cannot inject active markdown
    # in either the button label OR the markdown-rendered hover tooltip.
    unsafe = "![pixel](https://evil.invalid/p) *bold* `code` <script> $x$"
    safe_label, safe_tooltip = app_mod._format_sidebar_session_label(
        {"session_id": "s1", "title": unsafe, "turn_count": 2}
    )
    for rendered in (safe_label, safe_tooltip):
        assert r"\!\[pixel\]\(https://evil.invalid/p\)" in rendered
        assert r"\*bold\*" in rendered
        assert r"\`code\`" in rendered
        assert r"\<script\>" in rendered
        assert r"\$x\$" in rendered
    assert safe_tooltip.endswith("（2 轮）")


def test_sidebar_theme_css_enforces_left_aligned_titles_without_shifting_delete_icon():
    from frontend.theme import _CSS

    title_btn_selector = '.st-key-sidebar_sessions_list :is([data-testid="stBaseButton-primary"],[data-testid="stBaseButton-secondary"])'
    assert f"{title_btn_selector} {{display:flex!important;width:100%!important;justify-content:flex-start!important;text-align:left!important}}" in _CSS
    assert f"{title_btn_selector} > div,{title_btn_selector} > div > span {{display:flex!important;width:100%!important;min-width:0!important;justify-content:flex-start!important;text-align:left!important}}" in _CSS
    assert f'{title_btn_selector} [data-testid="stMarkdownContainer"] {{width:100%!important;min-width:0!important;overflow:hidden;text-align:left!important}}' in _CSS
    assert f"{title_btn_selector} p {{font-size:13px;line-height:1.45;width:100%!important;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;text-align:left!important;margin:0}}" in _CSS

    # Delete icon button (tertiary) keeps centered icon geometry and is not left-aligned.
    tertiary_line = next(
        line for line in _CSS.splitlines()
        if '.st-key-sidebar_sessions_list [data-testid="stBaseButton-tertiary"] {' in line
    )
    assert "justify-content:flex-start" not in tertiary_line
    assert "text-align:left" not in tertiary_line


def test_invalidate_sessions_cache_evicts_only_chat_sessions_entries():
    _require_frontend_deps()
    import frontend.app as app_mod

    fake_state = {
        app_mod._HTTP_CACHE_REV_KEY: 0,
        app_mod._HTTP_CACHE_KEY: {
            (0, app_mod.API_URL, "/chat/sessions", (("limit", 15), ("offset", 0))): (9999.0, {"sessions": []}),
            (0, app_mod.API_URL, "/chat/sessions", (("limit", 50), ("offset", 0))): (9999.0, {"sessions": []}),
            (0, app_mod.API_URL, "/mailboxes", ()): (9999.0, {"accounts": []}),
            (0, app_mod.API_URL, "/health", ()): (9999.0, {"status": "ok"}),
        },
    }
    evicted = app_mod.invalidate_sessions_cache(fake_state)
    assert evicted == 2
    remaining_endpoints = {k[2] for k in fake_state[app_mod._HTTP_CACHE_KEY]}
    assert remaining_endpoints == {"/mailboxes", "/health"}


# ── 4. Frontend: End-to-End Streamlit AppTest Sidebar Workflows ──────────────


class _SidebarBackend:
    """Stateful in-memory backend stub for exercising real Streamlit sidebar workflows."""

    def __init__(self, sessions=None, histories=None, *, offline_sessions=False, fail_delete_ids=None, fail_history_ids=None):
        self._requests = pytest.importorskip("requests")
        self.sessions = list(sessions or [])
        self.histories = {k: list(v) for k, v in (histories or {}).items()}
        self.offline_sessions = offline_sessions
        self.fail_delete_ids = set(fail_delete_ids or ())
        self.fail_history_ids = set(fail_history_ids or ())
        self.gets = []
        self.posts = []
        self.deletes = []

    def get(self, url, **kwargs):
        params = dict(kwargs.get("params") or {})
        self.gets.append((url, params))
        if url.endswith("/mailboxes"):
            return _ok({"accounts": []})
        if url.endswith("/health"):
            return _ok({"status": "ok"})
        if url.endswith("/index/status"):
            return _ok({"email_count": 0, "chunk_count": 0})
        if url.endswith("/chat/sessions"):
            if self.offline_sessions:
                raise self._requests.exceptions.ConnectionError("offline")
            offset = int(params.get("offset", 0))
            limit = int(params.get("limit", 50))
            chunk = self.sessions[offset: offset + limit]
            next_offset = offset + limit if offset + limit < len(self.sessions) else None
            return _ok({"sessions": chunk, "next_offset": next_offset})
        if url.endswith("/chat/history"):
            sid = params.get("session_id")
            if sid in self.fail_history_ids:
                raise self._requests.exceptions.ConnectionError("history offline")
            turns = self.histories.get(sid, [])
            next_after = turns[-1]["seq"] if turns else 0
            return _ok({"session_id": sid, "turns": turns, "has_more": False, "next_after": next_after})
        return _ok({"jobs": [], "sessions": [], "turns": [], "facts": [], "approvals": []})

    def post(self, url, **kwargs):
        payload = dict(kwargs.get("json") or {})
        self.posts.append((url, payload))
        sid = payload.get("session_id", "generated-sid")
        query = payload.get("query", "")
        answer = f"回复：{query}"
        turns = self.histories.setdefault(sid, [])
        seq = len(turns) + 1
        turns.append({
            "seq": seq,
            "turn_id": f"turn-{sid}-{seq}",
            "query": query,
            "answer": answer,
            "metadata": {"status": "success", "session_id": sid},
        })
        existing = next((s for s in self.sessions if s["session_id"] == sid), None)
        if existing is None:
            self.sessions.insert(0, {
                "session_id": sid,
                "title": format_session_title(query),
                "turn_count": 1,
                "updated_at": "2026-12-05T00:00:00+00:00",
                "revision": 1,
            })
        else:
            existing["turn_count"] = len(turns)
            self.sessions.remove(existing)
            self.sessions.insert(0, existing)

        if url.endswith("/chat/stream"):
            resp = _ok({"ok": True})
            resp._stream_answer = answer
            resp._stream_sid = sid
            return nullcontext(resp)
        return _ok({
            "answer": answer,
            "intent": "general",
            "sources": [],
            "metadata": {"status": "success", "session_id": sid},
        })

    def delete(self, url, **kwargs):
        params = dict(kwargs.get("params") or {})
        self.deletes.append((url, params))
        sid = params.get("session_id")
        if sid in self.fail_delete_ids:
            raise self._requests.exceptions.HTTPError("409 conflict")
        self.sessions = [s for s in self.sessions if s["session_id"] != sid]
        self.histories.pop(sid, None)
        return _ok({"success": True, "session_id": sid, "history_inaccessible": True, "cleanup_pending": []})


def _sidebar_btn(app, key_prefix: str, session_id: str):
    import frontend.app as app_mod

    target_key = f"{key_prefix}{app_mod._sidebar_session_key_suffix(session_id)}"
    return next(b for b in app.sidebar.button if b.key == target_key)


def test_sidebar_lists_sessions_highlights_active_and_switches_workspace():
    _, AppTest, _ = _require_frontend_deps()
    backend = _SidebarBackend(
        sessions=[
            {"session_id": "sid-1", "title": "查找 Q3 发票邮件", "turn_count": 2},
            {"session_id": "sid-2", "title": "", "turn_count": 1},
        ],
        histories={
            "sid-1": [
                {"seq": 1, "turn_id": "t1", "query": "查找 Q3 发票邮件", "answer": "找到 3 封发票邮件。", "metadata": {"status": "success"}},
                {"seq": 2, "turn_id": "t2", "query": "合计金额多少？", "answer": "合计 12,800 元。", "metadata": {"status": "success"}},
            ],
            "sid-2": [
                {"seq": 1, "turn_id": "t3", "query": "你好", "answer": "你好！", "metadata": {"status": "success"}},
            ],
        },
    )

    with patch("requests.get", side_effect=backend.get), \
         patch("requests.post", side_effect=backend.post), \
         patch("requests.delete", side_effect=backend.delete):
        app = AppTest.from_file(str(APP), default_timeout=15)
        # Start on a non-chat tab with stale transient state.
        app.session_state["workspace_page"] = "我的邮箱"
        app.session_state["advanced_chat"] = True
        app.session_state["session_id"] = "sid-2"
        app.session_state["pending_query"] = "旧的快捷问题"
        app.session_state["show_all_history_sid-1"] = True
        app.run()
        assert not app.exception

        btn_1 = _sidebar_btn(app, "sidebar_session_open_", "sid-1")
        btn_2 = _sidebar_btn(app, "sidebar_session_open_", "sid-2")
        assert btn_1.label == "查找 Q3 发票邮件"
        assert btn_1.proto.type == "secondary"
        # Blank title falls back to short session ID and is highlighted as active.
        assert btn_2.label == "sid-2"
        assert btn_2.proto.type == "primary"

        # Clicking sid-1 loads its history, switches to 助手对话, clears stale transient state, and highlights sid-1.
        btn_1.click().run()
        assert not app.exception
        assert app.session_state["session_id"] == "sid-1"
        assert app.session_state["workspace_page"] == "问答工作台"
        assert app.session_state["advanced_chat"] is False
        assert "pending_query" not in app.session_state
        assert "show_all_history_sid-1" not in app.session_state
        assert [m["content"] for m in app.session_state["messages"]] == [
            "查找 Q3 发票邮件",
            "找到 3 封发票邮件。",
            "合计金额多少？",
            "合计 12,800 元。",
        ]
        assert _sidebar_btn(app, "sidebar_session_open_", "sid-1").proto.type == "primary"
        assert _sidebar_btn(app, "sidebar_session_open_", "sid-2").proto.type == "secondary"


def test_sidebar_delete_inactive_and_active_sessions():
    _, AppTest, _ = _require_frontend_deps()
    backend = _SidebarBackend(
        sessions=[
            {"session_id": "sid-active", "title": "当前活跃对话", "turn_count": 1},
            {"session_id": "sid-other", "title": "另一个历史对话", "turn_count": 1},
        ],
        histories={
            "sid-active": [
                {"seq": 1, "turn_id": "t1", "query": "当前活跃对话", "answer": "当前回答", "metadata": {"status": "success"}},
            ],
            "sid-other": [
                {"seq": 1, "turn_id": "t2", "query": "另一个历史对话", "answer": "旧回答", "metadata": {"status": "success"}},
            ],
        },
    )

    with patch("requests.get", side_effect=backend.get), \
         patch("requests.post", side_effect=backend.post), \
         patch("requests.delete", side_effect=backend.delete):
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["workspace_page"] = "问答工作台"
        app.session_state["session_id"] = "sid-active"
        app.session_state["messages"] = [
            {"role": "user", "content": "当前活跃对话"},
            {"role": "assistant", "content": "当前回答"},
        ]
        app.session_state["agent_job_by_session"] = {"sid-active": "job-a", "sid-other": "job-b"}
        app.session_state["unconfirmed_submission"] = {"session_id": "sid-active", "query": "pending"}
        app.session_state["history-search-sid-other"] = [{"turn_id": "t2"}]
        app.run()
        assert not app.exception

        # 1) Delete inactive session -> keeps current active session and messages untouched.
        _sidebar_btn(app, "sidebar_session_del_", "sid-other").click().run()
        assert not app.exception
        assert backend.deletes[-1][0].endswith("/chat/history")
        assert backend.deletes[-1][1] == {"session_id": "sid-other"}
        assert app.session_state["session_id"] == "sid-active"
        assert len(app.session_state["messages"]) == 2
        assert "sid-other" not in app.session_state["agent_job_by_session"]
        assert "history-search-sid-other" not in app.session_state
        assert all(b.label != "另一个历史对话" for b in app.sidebar.button)
        assert any(b.label == "当前活跃对话" for b in app.sidebar.button)

        # 2) Delete currently active session -> starts fresh empty session without reviving deleted ID.
        _sidebar_btn(app, "sidebar_session_del_", "sid-active").click().run()
        assert not app.exception
        assert backend.deletes[-1][1] == {"session_id": "sid-active"}
        assert app.session_state["session_id"] != "sid-active"
        assert app.session_state["messages"] == []
        assert app.session_state["history_after"] == 0
        assert app.session_state["history_more"] is False
        assert "sid-active" not in app.session_state["agent_job_by_session"]
        assert "unconfirmed_submission" not in app.session_state
        assert any(c.value == "暂无历史对话" for c in app.sidebar.caption)
        assert any(s.value == "想聊些什么？" for s in app.subheader)


def test_sidebar_sessions_cache_hits_on_idle_reruns_and_invalidates_after_chat_turn():
    st, AppTest, _ = _require_frontend_deps()
    backend = _SidebarBackend(sessions=[], histories={})
    fake_now = [200.0]

    with patch("requests.get", side_effect=backend.get), \
         patch("requests.post", side_effect=backend.post), \
         patch("requests.delete", side_effect=backend.delete), \
         patch("time.monotonic", side_effect=lambda: fake_now[0]), \
         patch("streamlit.fragment", wraps=st.fragment) as fragment:
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["workspace_page"] = "问答工作台"
        app.run()
        assert not app.exception
        assert fragment.call_count == 0
        assert sum(u.endswith("/chat/sessions") for u, _ in backend.gets) == 1
        assert sum(u.endswith("/mailboxes") for u, _ in backend.gets) == 1
        assert any(c.value == "暂无历史对话" for c in app.sidebar.caption)

        # Idle reruns within 5s TTL must hit cache with zero redundant /chat/sessions GETs.
        fake_now[0] += 1.0
        app.run()
        fake_now[0] += 1.0
        app.run()
        assert sum(u.endswith("/chat/sessions") for u, _ in backend.gets) == 1
        assert sum(u.endswith("/mailboxes") for u, _ in backend.gets) == 1

        # Sending a brand-new conversation's first turn invalidates /chat/sessions immediately
        # (while keeping /mailboxes cached) and renders the new session on the VERY SAME turn!
        new_sid = app.session_state["session_id"]
        app.chat_input[0].set_value("帮我总结今天的项目邮件").run()
        assert not app.exception
        assert sum(u.endswith("/chat/sessions") for u, _ in backend.gets) == 2
        assert sum(u.endswith("/mailboxes") for u, _ in backend.gets) == 1

        new_btn = _sidebar_btn(app, "sidebar_session_open_", new_sid)
        assert new_btn.label == "帮我总结今天的项目邮件"
        assert new_btn.proto.type == "primary"


def test_sidebar_sessions_invalidates_after_streaming_turn():
    _, AppTest, _ = _require_frontend_deps()
    pytest.importorskip("sseclient")
    backend = _SidebarBackend(sessions=[], histories={})

    def fake_sse(resp):
        events = [
            {"intent": "general"},
            {"token": resp._stream_answer},
            {"sources": [], "metadata": {"status": "success", "session_id": resp._stream_sid}},
        ]
        return SimpleNamespace(
            events=lambda: iter([
                *(SimpleNamespace(data=json.dumps(e)) for e in events),
                SimpleNamespace(data="[DONE]"),
            ])
        )

    with patch("requests.get", side_effect=backend.get), \
         patch("requests.post", side_effect=backend.post), \
         patch("sseclient.SSEClient", side_effect=fake_sse):
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["workspace_page"] = "问答工作台"
        app.session_state["chat_stream_value"] = True
        app.run()
        assert not app.exception
        assert sum(u.endswith("/chat/sessions") for u, _ in backend.gets) == 1

        sid = app.session_state["session_id"]
        app.chat_input[0].set_value("流式首轮新对话").run()
        assert not app.exception
        assert sum(u.endswith("/chat/sessions") for u, _ in backend.gets) == 2
        btn = _sidebar_btn(app, "sidebar_session_open_", sid)
        assert btn.label == "流式首轮新对话"
        assert btn.proto.type == "primary"


def test_sidebar_handles_offline_backend_bounded_list_and_action_errors_gracefully():
    _, AppTest, _ = _require_frontend_deps()
    import frontend.app as app_mod

    # 1) Offline /chat/sessions shows explicit offline caption without crashing.
    offline_backend = _SidebarBackend(offline_sessions=True)
    with patch("requests.get", side_effect=offline_backend.get):
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        assert not app.exception
        assert any(c.value == "暂时无法读取历史对话" for c in app.sidebar.caption)
        assert not any(c.value == "暂无历史对话" for c in app.sidebar.caption)

    # 2) Bounded rendering: even if backend returns 30 sessions, sidebar renders at most SIDEBAR_SESSIONS_LIMIT.
    many_sessions = [{"session_id": f"s-{i:02d}", "title": f"历史 {i:02d}", "turn_count": 1} for i in range(30)]
    many_backend = _SidebarBackend(sessions=many_sessions)
    with patch("requests.get", side_effect=many_backend.get):
        app = AppTest.from_file(str(APP), default_timeout=15).run()
        assert not app.exception
        open_buttons = [b for b in app.sidebar.button if (b.key or "").startswith("sidebar_session_open_")]
        del_buttons = [b for b in app.sidebar.button if (b.key or "").startswith("sidebar_session_del_")]
        assert len(open_buttons) == app_mod.SIDEBAR_SESSIONS_LIMIT
        assert len(del_buttons) == app_mod.SIDEBAR_SESSIONS_LIMIT

    # 3) Failed delete & failed history load keep current session intact and surface a non-fatal notice.
    flaky_backend = _SidebarBackend(
        sessions=[{"session_id": "s-locked", "title": "正在执行的会话", "turn_count": 1}],
        fail_delete_ids={"s-locked"},
        fail_history_ids={"s-locked"},
    )
    with patch("requests.get", side_effect=flaky_backend.get), \
         patch("requests.delete", side_effect=flaky_backend.delete):
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["session_id"] = "s-locked"
        app.session_state["messages"] = [{"role": "user", "content": "保留消息"}]
        app.run()

        _sidebar_btn(app, "sidebar_session_del_", "s-locked").click().run()
        assert not app.exception
        assert app.session_state["session_id"] == "s-locked"
        assert app.session_state["messages"] == [{"role": "user", "content": "保留消息"}]
        assert any("删除失败" in c.value for c in app.sidebar.caption)

        _sidebar_btn(app, "sidebar_session_open_", "s-locked").click().run()
        assert not app.exception
        assert app.session_state["session_id"] == "s-locked"
        assert app.session_state["messages"] == [{"role": "user", "content": "保留消息"}]
        assert any("无法加载" in c.value for c in app.sidebar.caption)


def test_new_conversation_and_popover_controls_coexist_with_sidebar():
    _, AppTest, _ = _require_frontend_deps()
    backend = _SidebarBackend(
        sessions=[{"session_id": "sid-saved", "title": "已保存的历史会话", "turn_count": 2}],
        histories={
            "sid-saved": [
                {"seq": 1, "turn_id": "t1", "query": "已保存的历史会话", "answer": "历史答案", "metadata": {"status": "success"}},
            ]
        },
    )
    with patch("requests.get", side_effect=backend.get), \
         patch("requests.post", side_effect=backend.post):
        app = AppTest.from_file(str(APP), default_timeout=15)
        app.session_state["workspace_page"] = "问答工作台"
        app.run()
        assert not app.exception

        # Switch into saved session from sidebar
        _sidebar_btn(app, "sidebar_session_open_", "sid-saved").click().run()
        assert app.session_state["session_id"] == "sid-saved"
        assert len(app.session_state["messages"]) == 2

        # Popover "查看已保存会话" still works and shows the title preview
        next(box for box in app.checkbox if box.label == "查看已保存会话").check().run()
        assert not app.exception
        select = next(box for box in app.selectbox if box.label == "选择会话")
        assert select.options == ["已保存的历史会话 · 2 轮"]

        # Clicking "+ 新对话" starts a brand-new empty session cleanly
        next(b for b in app.sidebar.button if b.label == "新对话").click().run()
        assert not app.exception
        assert app.session_state["session_id"] != "sid-saved"
        assert app.session_state["messages"] == []
        assert _sidebar_btn(app, "sidebar_session_open_", "sid-saved").proto.type == "secondary"
