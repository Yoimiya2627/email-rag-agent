"""Focused tests for Phase 1 SQLite WAL+pooling, ingestion, mailbox indexing, and N+1 fixes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from unittest.mock import patch

import pytest

import config.settings as cfg
from agents.approvals import ApprovalStore
from agents.runtime import RunContext, use_run_context
from core import ingestion, json_stream
from core.imap_mime import parse_imap_message
from core.jobs import JobStore
from core.mail_accounts import MailAccountStore, WindowsDPAPIProtector
from core.mail_schedule import MailScheduleStore
from core.mail_sync import MailSyncStore, sync_mailbox
from core.session_repository import SessionRepository
from core.tool_results import ToolResultStore, ToolResultUnavailable


class _TestProtector:
    def protect(self, data: bytes, entropy: bytes) -> bytes:
        body = bytes(b ^ 0x5A for b in data)
        return hashlib.sha256(entropy + body).digest() + body

    def unprotect(self, data: bytes, entropy: bytes) -> bytes:
        body = data[32:]
        if data[:32] != hashlib.sha256(entropy + body).digest():
            raise ValueError("bad_entropy")
        return bytes(b ^ 0x5A for b in body)


def _trace_statements(conn: sqlite3.Connection) -> list[str]:
    seen: list[str] = []
    def _record(sql: str):
        if not sql.lstrip().startswith("--"):
            seen.append(sql)
    conn.set_trace_callback(_record)
    return seen


def _make_email_record(idx: int, body: str = "Synthetic body content for perf check.") -> dict:
    return {
        "id": f"mail-{idx:05d}",
        "subject": f"Subject {idx}",
        "sender": f"sender{idx % 10}@example.test",
        "recipients": ["reader@example.test"],
        "date": f"2026-09-{(idx % 28) + 1:02d}T10:{idx % 60:02d}:00+08:00",
        "body": body,
    }


def test_wal_and_pooled_connection_reuse_across_all_stores(tmp_path):
    stores = [
        JobStore(tmp_path / "jobs.sqlite3"),
        MailSyncStore(tmp_path / "mail", "a" * 32),
        MailAccountStore(tmp_path / "accounts.sqlite3", protector=_TestProtector()),
        MailScheduleStore(tmp_path / "schedules.sqlite3"),
        ApprovalStore(tmp_path / "approvals.sqlite3"),
        ToolResultStore(tmp_path / "tool_results.sqlite3"),
        SessionRepository(tmp_path / "sessions.sqlite3"),
    ]
    try:
        for store in stores:
            pool = store._pool
            with pool.connection(write=False) as first:
                mode = first.execute("PRAGMA journal_mode").fetchone()[0]
                assert str(mode).lower() == "wal", f"{type(store).__name__} not in WAL mode: {mode}"
                first_id = id(first)
            with pool.connection(write=False) as second:
                assert id(second) == first_id, f"{type(store).__name__} failed to reuse pooled connection"
    finally:
        for store in stores:
            store.close()


def test_windows_tempdir_teardown_zero_permission_error_after_multithreaded_use():
    with tempfile.TemporaryDirectory(prefix="sqlite-pool-gc-") as td:
        root = Path(td)
        jobs = JobStore(root / "jobs.sqlite3")
        mail = MailSyncStore(root / "mail", "b" * 32)
        accts = MailAccountStore(root / "accounts.sqlite3", protector=_TestProtector())
        sched = MailScheduleStore(root / "schedules.sqlite3")
        approvals = ApprovalStore(root / "approvals.sqlite3")
        tools = ToolResultStore(root / "tools.sqlite3")
        repo = SessionRepository(root / "sessions.sqlite3")

        def worker(i: int):
            jobs.create("owner", "agent", {"session_id": f"s-{i}", "q": i})
            accts.upsert("owner", f"u{i}@163.com", f"code-{i}")
            sched.upsert("owner", f"{i:032x}", enabled=True, folders=["INBOX"])
            approvals.create("send_email", {"to": [f"a{i}@example.test"]}, owner_id="owner")
            tools.put(owner="owner", session="s", run=f"r-{i}", call_id="c1", epoch=0,
                      tool="search_emails", argument_hash="a" * 64, value={"ok": i})
            repo.append_turns("owner", f"s-{i}", [{"turn_id": "t1", "query": "hello", "answer": "world"}], expected_revision=0)
            mail.report()

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, range(4)))

        # Drop references without explicit close() to prove weakref.finalize closes
        # cross-thread SQLite handles cleanly before TemporaryDirectory.cleanup().
        del jobs, mail, accts, sched, approvals, tools, repo
        gc.collect()
    assert not root.exists()


def test_windows_tempdir_teardown_with_explicit_close_and_file_replacement():
    with tempfile.TemporaryDirectory(prefix="sqlite-pool-replace-") as td:
        db_path = Path(td) / "jobs.sqlite3"
        store = JobStore(db_path)
        j1, _ = store.create("owner", "agent", {"q": "v1"})
        assert store.get("owner", j1["id"])["status"] == "queued"
        store.close()

        # Replace DB file on disk and ensure pool transparently detects new inode/file.
        for suffix in ("", "-wal", "-shm"):
            Path(str(db_path) + suffix).unlink(missing_ok=True)
        store2 = JobStore(db_path)
        j2, _ = store2.create("owner", "agent", {"q": "v2"})
        assert store2.get("owner", j2["id"])["status"] == "queued"
        with pytest.raises(KeyError):
            store2.get("owner", j1["id"])
        store2.close()
        store.close()
    assert not Path(td).exists()


def test_job_store_progress_throttling_flush_guarantees_and_batched_list(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite3", progress_min_interval=60.0, progress_max_deferred=100)
    try:
        job, _ = store.create("owner", "index", {"session_id": "sess-1", "account_id": "acc-1"})
        assert store.claim("owner", job["id"])

        with store._db() as conn:
            sql_log = _trace_statements(conn)
            for i in range(1, 501):
                store.progress("owner", job["id"], "preparing_index", completed_emails=i, total_emails=None)
            conn.set_trace_callback(None)

        progress_updates = [s for s in sql_log if "UPDATE jobs SET progress=" in s]
        # 500 calls throttled to first call + 1 per 100 items = 5 writes (100x reduction).
        assert len(progress_updates) <= 6, f"Expected <=6 DB writes, got {len(progress_updates)}"

        # Unflushed intermediate update is still visible via store.get() for running jobs.
        store.progress("owner", job["id"], "preparing_index", completed_emails=505, total_emails=None)
        assert store.get("owner", job["id"])["progress"] == {
            "stage": "preparing_index", "completed_emails": 505, "total_emails": None
        }

        # Stage transition flushes immediately to SQLite (visible to an independent reader).
        store.progress("owner", job["id"], "index_embed", completed_chunks=1, total_chunks=10)
        external = JobStore(tmp_path / "jobs.sqlite3")
        try:
            assert external.get("owner", job["id"])["progress"]["stage"] == "index_embed"

            # Deferred update before finish() is atomically persisted on finish().
            store.progress("owner", job["id"], "index_embed", completed_chunks=9, total_chunks=10)
            store.finish("owner", job["id"], "succeeded", result={"ok": True})
            final_ext = external.get("owner", job["id"])
            assert final_ext["status"] == "succeeded"
            assert final_ext["progress"]["completed_chunks"] == 9
        finally:
            external.close()

        # Verify GET /jobs list() and session_jobs() use single batched query (no 2N+1).
        for idx in range(25):
            store.create("owner", "agent", {"session_id": "sess-batch", "idx": idx})
        with store._db() as conn:
            list_log = _trace_statements(conn)
            page = store.list("owner", limit=25)
            sess_jobs = store.session_jobs("owner", "sess-batch", limit=25)
            conn.set_trace_callback(None)
        assert len(page["jobs"]) == 25
        assert len(sess_jobs) == 25
        assert all("session_id" not in j and "account_id" not in j for j in page["jobs"])
        select_count = sum(1 for s in list_log if s.lstrip().upper().startswith("SELECT"))
        assert select_count == 2, f"Expected 1 SELECT for list() + 1 for session_jobs(), got {select_count}: {list_log}"
    finally:
        store.close()


def test_json_stream_limits_escapes_and_single_pass_ingestion(tmp_path, monkeypatch):
    # Test chunk boundary spanning escaped quotes and multi-byte UTF-8.
    records = [
        _make_email_record(0, body='boundary \\"中文\\" ' * 5000 + 'tail\\'),
        _make_email_record(1, body="plain second record"),
        _make_email_record(2, body='nested quotes \\\\\\" and braces {} []'),
    ]
    data_path = tmp_path / "emails.json"
    data_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    parsed = list(json_stream.iter_email_records(data_path))
    assert len(parsed) == 3
    assert parsed[0]["body"] == records[0]["body"]
    assert parsed[2]["body"] == records[2]["body"]

    # Verify strict byte-limit and depth-limit enforcement without leaking payload text.
    monkeypatch.setattr(cfg, "MAX_EMAIL_RECORD_BYTES", 120, raising=False)
    with pytest.raises(ValueError, match="MAX_EMAIL_RECORD_BYTES") as exc:
        list(json_stream.iter_email_records(data_path))
    assert "boundary" not in str(exc.value)
    monkeypatch.setattr(cfg, "MAX_EMAIL_RECORD_BYTES", 16_000_000, raising=False)

    deep_path = tmp_path / "deep.json"
    deep_path.write_text('[{"a":' + "[" * 70 + "1" + "]" * 70 + "}]", encoding="utf-8")
    with pytest.raises(ValueError, match="MAX_EMAIL_JSON_DEPTH"):
        list(json_stream.iter_email_records(deep_path))

    # Verify single-pass chunking: chunk_email() is invoked ONCE per email even when
    # ChunkPlan is iterated multiple times, and progress callback is throttled + flushed.
    small_path = tmp_path / "batch.json"
    small_records = [_make_email_record(i) for i in range(250)]
    small_path.write_text(json.dumps(small_records, ensure_ascii=False), encoding="utf-8")

    chunk_calls = 0
    real_chunk_email = ingestion.chunk_email

    def counting_chunk(email, **kwargs):
        nonlocal chunk_calls
        chunk_calls += 1
        return real_chunk_email(email, **kwargs)

    progress_events: list[tuple[str, dict]] = []
    with patch.object(ingestion, "chunk_email", side_effect=counting_chunk), \
         use_run_context(RunContext(progress_callback=lambda stage, **m: progress_events.append((stage, m)))):
        emails, chunks = ingestion.prepare_email_chunks(small_path)
        try:
            first_pass = list(chunks)
            second_pass = list(chunks)
            assert len(first_pass) == len(chunks) == len(second_pass) == 250
            assert first_pass[0].model_dump() == second_pass[0].model_dump()
            # Computed ONCE per email during preflight, NOT recomputed on ChunkPlan iterations!
            assert chunk_calls == 250
            # Throttled progress: far fewer than 250 callbacks, and final count == 250.
            assert 2 <= len(progress_events) <= 10
            assert progress_events[0] == ("preparing_index", {"completed_emails": 1, "total_emails": None})
            assert progress_events[-1] == ("preparing_index", {"completed_emails": 250, "total_emails": None})
        finally:
            emails.close()


def test_mail_sync_indexed_report_messages_parity_migration_and_zero_raw_reread(tmp_path):
    store = MailSyncStore(tmp_path / "mb", "c" * 32)
    try:
        raw_templates = [
            b"Subject: First\r\nFrom: a@example.test\r\nDate: Fri, 11 Sep 2026 08:00:00 +0000\r\nContent-Type: text/plain; charset=utf-8\r\n\r\nHello world",
            b"Subject: Second Empty\r\nFrom: b@example.test\r\nDate: Sat, 12 Sep 2026 09:00:00 +0000\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n   ",
            b"Subject: Third With Att\r\nFrom: c@example.test\r\nDate: Sun, 13 Sep 2026 10:00:00 +0000\r\nContent-Type: text/plain; charset=utf-8\r\n\r\nBody with attachment",
        ]
        for uid, raw in enumerate(raw_templates, 1):
            email = parse_imap_message(raw, account_id=store.account_id, folder="INBOX", uidvalidity="1", uid=uid,
                                       flags=["\\Seen"] if uid == 1 else (["\\Flagged"] if uid == 3 else []))
            if uid == 3:
                email.decode_quality = {"status": "suspect"}
                email.source["warnings"] = ["truncated_header"]
                email.attachments = [
                    {"status": "complete", "reason": "ok"},
                    {"status": "partial", "reason": "pdf_limit"},
                ]
            store.save("INBOX", "1", uid, raw=raw, email=email, version="v1")
        store.save("INBOX", "1", 4, error_code="incomplete_message", version="v1", flags=[])

        report = store.report()
        assert report["parsed"] == 3
        assert report["failed"] == 1
        assert report["body_nonempty"] == 2
        assert report["body_empty"] == 1
        assert report["decode_suspect"] == 1
        assert report["attachments"] == {"complete": 1, "partial": 1}
        assert report["issues"] == {
            "incomplete_message": 1,
            "parse:truncated_header": 1,
            "attachment:pdf_limit": 1,
        }

        page = store.messages(limit=10)
        assert page["total"] == 4
        # Ordered by date DESC (3, 2, 1), then failed (date NULL) last.
        assert [item["uid"] for item in page["items"]] == [3, 2, 1, 4]
        assert page["items"][0]["attachment_count"] == 2
        assert page["items"][0]["is_starred"] is True and page["items"][0]["is_read"] is False
        assert page["items"][2]["is_read"] is True and page["items"][2]["is_starred"] is False
        # Exact original schema keys preserved (no leaked internal promoted column names).
        expected_keys = {
            "key", "folder", "uidvalidity", "uid", "present", "status", "raw_sha256",
            "error_code", "parser_version", "attempts", "updated", "flags",
            "is_read", "is_starred", "id", "subject", "sender", "date", "attachment_count",
        }
        assert set(page["items"][0].keys()) == expected_keys
        msg_detail = store.message(page["items"][0]["key"])
        assert "date_jd" not in msg_detail and "report_meta" not in msg_detail and "email" in msg_detail

        # Verify sync_mailbox passes raw_written=True and skips Path.read_bytes() in save().
        raw_payload = b"Subject: Sync Fast\r\nFrom: s@example.test\r\nDate: Mon, 14 Sep 2026 08:00:00 +0000\r\nContent-Type: text/plain; charset=utf-8\r\n\r\nFast sync body"

        class _SingleProvider:
            def list_folders(self): return [{"name": "INBOX", "selectable": True}]
            def select_folder(self, name): return {"uidvalidity": "2", "exists": 1}
            def list_uids(self): return [10]
            def fetch_flags(self, uids): return {10: []}
            def fetch_message(self, uid):
                return {"uid": uid, "raw": raw_payload, "size": len(raw_payload), "flags": [], "internal_date": ""}

        raw_read_calls = 0
        orig_read_bytes = Path.read_bytes

        def spy_read_bytes(self):
            nonlocal raw_read_calls
            if self.suffix == ".eml":
                raw_read_calls += 1
            return orig_read_bytes(self)

        with patch.object(Path, "read_bytes", spy_read_bytes):
            sync_result = sync_mailbox(_SingleProvider(), store, ["INBOX"], parser=parse_imap_message)
        assert sync_result["parsed"] == 1
        assert raw_read_calls == 0, f"Expected 0 .eml read-backs during save(), got {raw_read_calls}"
    finally:
        store.close()

    # Verify legacy DB migration/backfill from old schema without promoted columns.
    legacy_root = tmp_path / "legacy_mb"
    legacy_root.mkdir()
    legacy_db = legacy_root / "mail.sqlite3"
    sample_email = parse_imap_message(
        b"Subject: Legacy\r\nFrom: old@example.test\r\nDate: Fri, 11 Sep 2026 08:00:00 +0000\r\nContent-Type: text/plain; charset=utf-8\r\n\r\nLegacy body",
        account_id="d" * 32, folder="INBOX", uidvalidity="1", uid=1, flags=["\\Seen"],
    )
    with sqlite3.connect(legacy_db) as conn:
        conn.execute("CREATE TABLE binding (account_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO binding VALUES (?)", ("d" * 32,))
        conn.execute("CREATE TABLE folders (name TEXT PRIMARY KEY, uidvalidity TEXT NOT NULL, remote_count INTEGER NOT NULL, scanned REAL NOT NULL)")
        conn.execute("INSERT INTO folders VALUES ('INBOX', '1', 1, 1000.0)")
        conn.execute("""CREATE TABLE messages (
            key TEXT PRIMARY KEY, folder TEXT NOT NULL, uidvalidity TEXT NOT NULL, uid INTEGER NOT NULL,
            present INTEGER NOT NULL DEFAULT 1, status TEXT NOT NULL, raw_sha256 TEXT,
            email TEXT, error_code TEXT, parser_version TEXT, attempts INTEGER NOT NULL DEFAULT 1,
            updated REAL NOT NULL, flags TEXT NOT NULL DEFAULT '[]')""")
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute(
            "INSERT INTO messages VALUES ('k1','INBOX','1',1,1,'parsed',NULL,?,NULL,'v1',1,1000.0,?)",
            (json.dumps(sample_email.model_dump(), ensure_ascii=False), json.dumps(["\\Seen"])),
        )
        conn.commit()
    migrated = MailSyncStore(legacy_root, "d" * 32)
    try:
        assert migrated.report()["parsed"] == 1
        assert migrated.report()["body_nonempty"] == 1
        items = migrated.messages()["items"]
        assert len(items) == 1 and items[0]["subject"] == "Legacy" and items[0]["is_read"] is True
    finally:
        migrated.close()


def test_read_path_lock_free_approvals_and_mail_schedule(tmp_path):
    approvals = ApprovalStore(tmp_path / "approvals.sqlite3")
    schedules = MailScheduleStore(tmp_path / "schedules.sqlite3")
    try:
        active = approvals.create("send_email", {"to": ["a@example.test"]}, owner_id="alice", ttl_seconds=3600)
        expired = approvals.create("send_email", {"to": ["b@example.test"]}, owner_id="alice", ttl_seconds=0)
        schedules.upsert("alice", "a" * 32, enabled=True, folders=["INBOX"])

        # Hold a write lock on another connection; lock-free WAL reads MUST still succeed
        # immediately without issuing BEGIN IMMEDIATE or UPDATE.
        writer_a = sqlite3.connect(approvals.db_path, timeout=0.5, isolation_level=None)
        writer_s = sqlite3.connect(schedules.path, timeout=0.5, isolation_level=None)
        try:
            writer_a.execute("BEGIN IMMEDIATE")
            writer_s.execute("BEGIN IMMEDIATE")

            with approvals._read() as conn_a:
                log_a = _trace_statements(conn_a)
                got_exp = approvals.get(expired["approval_id"], owner_id="alice")
                pending = approvals.list(status="pending", owner_id="alice")
                expired_list = approvals.list(status="expired", owner_id="alice")
                page = approvals.list_page(status="pending", owner_id="alice", limit=10)
                conn_a.set_trace_callback(None)

            assert got_exp["status"] == "expired"
            assert [x["approval_id"] for x in pending] == [active["approval_id"]]
            assert [x["approval_id"] for x in expired_list] == [expired["approval_id"]]
            assert [x["approval_id"] for x in page["items"]] == [active["approval_id"]]
            assert not any("BEGIN IMMEDIATE" in s.upper() or "UPDATE " in s.upper() for s in log_a)

            with schedules._read() as conn_s:
                log_s = _trace_statements(conn_s)
                sched_row = schedules.get("alice", "a" * 32)
                due = schedules.all_due(time.time() + 10)
                conn_s.set_trace_callback(None)

            assert sched_row["enabled"] is True
            assert due == [("alice", "a" * 32)]
            assert not any("BEGIN IMMEDIATE" in s.upper() or "UPDATE " in s.upper() for s in log_s)
        finally:
            writer_a.rollback()
            writer_a.close()
            writer_s.rollback()
            writer_s.close()
    finally:
        approvals.close()
        schedules.close()


def test_tool_results_incremental_totals_and_expires_index(tmp_path):
    store = ToolResultStore(tmp_path / "tools.sqlite3", max_total_bytes=10_000, max_objects=50)
    try:
        refs = []
        for i in range(10):
            refs.append(store.put(
                owner="o", session="s", run="r1", call_id=f"c-{i}", epoch=0,
                tool="search_emails", argument_hash="a" * 64, value={"idx": i, "text": "x" * 100},
            ))
        with store._db() as db:
            plan = " ".join(str(tuple(row)) for row in db.execute(
                "EXPLAIN QUERY PLAN DELETE FROM tool_results WHERE expires<=?", (0.0,)
            ).fetchall())
            assert "tool_results_expires" in plan
            total_bytes, total_objects = db.execute(
                "SELECT total_bytes, total_objects FROM tool_results_stats WHERE id=1"
            ).fetchone()
            actual_bytes, actual_objects = db.execute(
                "SELECT COALESCE(SUM(bytes),0), COUNT(*) FROM tool_results"
            ).fetchone()
            assert (total_bytes, total_objects) == (actual_bytes, actual_objects) == (sum(r["bytes"] for r in refs), 10)

        # Verify external deletion updates stats automatically via trigger.
        with sqlite3.connect(store.path) as ext:
            ext.execute("DELETE FROM tool_results WHERE id=?", (refs[0]["result_id"],))
            ext.commit()
        with store._db() as db:
            total_bytes, total_objects = db.execute(
                "SELECT total_bytes, total_objects FROM tool_results_stats WHERE id=1"
            ).fetchone()
            assert total_objects == 9 and total_bytes == sum(r["bytes"] for r in refs[1:])
    finally:
        store.close()


def test_history_index_context_state_summary_and_session_list_eliminate_n_plus_1(tmp_path):
    repo = SessionRepository(tmp_path / "sessions.sqlite3")
    try:
        # Populate 80 turns and 30 correction/ordinary events.
        for i in range(80):
            repo.append_turns(
                "o", "s1",
                [{"turn_id": f"t-{i}", "query": f"订单讨论 第{i}轮 退款编号 ORD-{i:04d}",
                  "answer": f"答复内容 {i}", "include_in_context": True}],
                expected_revision=repo.revision("o", "s1"),
            )
        for i in range(15):
            repo.set_task_fact("o", "s1", f"field_{i}", f"v{i}", source_turn_id="t-0",
                               expected_version=0, explicit_user=True)
            repo.record_current_request("o", "s1", text=f"field_{i}改为new_{i}", request_id=f"ev-{i}")
        for i in range(10):
            repo.append_turns("o", f"extra-{i}", [{"turn_id": "t0", "query": "hi", "answer": "ok"}], expected_revision=0)

        # 1. search_history skips 1,000-row fallback scan when FTS5 is complete & healthy,
        # and batches row fetches with IN (...) instead of N+1 queries.
        with repo._connect() as db:
            search_log = _trace_statements(db)
            hits = repo.search_history("o", "s1", "退款编号", limit=30)
            db.set_trace_callback(None)
        assert len(hits) == 30
        assert hits[0]["retrieval"]["index_incomplete"] is False
        per_seq_queries = [s for s in search_log if "FROM session_turns WHERE seq=" in s]
        assert not per_seq_queries, f"N+1 per-seq queries remained: {per_seq_queries}"
        assert len(search_log) <= 10, f"Expected batched FTS search (<=10 SQL statements), got {len(search_log)}"
        assert not any(s.strip().upper() == "COMMIT" for s in search_log), "Pure read must not COMMIT"

        # 2. context_state batches context_events & context_event_changes in O(1) queries.
        with repo._connect() as db:
            ctx_log = _trace_statements(db)
            state = repo.context_state("o", "s1")
            db.set_trace_callback(None)
        assert len(state["user_events"]) == 15
        assert len(ctx_log) <= 15, f"Expected batched context_state (<=15 SQL statements), got {len(ctx_log)}"
        assert not any(s.strip().upper() == "COMMIT" for s in ctx_log), "Pure read context_state must not COMMIT"

        # 3. list_sessions_page uses sessions_owner_updated index and avoids correlated COUNT(*).
        with repo._connect() as db:
            list_log = _trace_statements(db)
            page = repo.list_sessions_page("o", limit=20)
            db.set_trace_callback(None)
        assert len(page["sessions"]) == 11
        by_sid = {row["session_id"]: row["turn_count"] for row in page["sessions"]}
        assert by_sid["s1"] == 80 and by_sid["extra-0"] == 1
        assert len(list_log) == 2, f"Expected 2 batched queries for list_sessions_page, got {len(list_log)}"

        # 4. generate_summary + get_semantic_summary batch turn lookups (no N+1).
        def fake_gen(*, payload, budget):
            t0 = payload["turns"][0]
            return {
                "schema_version": 1,
                "sections": {
                    "goals": [{
                        "text": "处理退款",
                        "source_quotes": [{"turn_id": t0["turn_id"], "field": "query",
                                           "start": 0, "end": 4, "text": t0["query"][:4]}],
                    }]
                },
            }

        gen_res = repo.generate_summary("o", "s1", generate=fake_gen, min_turns=20)
        assert gen_res["status"] == "generated"
        with repo._connect() as db:
            sum_log = _trace_statements(db)
            cached = repo.get_semantic_summary("o", "s1")
            db.set_trace_callback(None)
        assert cached is not None
        assert len(sum_log) <= 5, f"Expected batched summary verification (<=5 queries), got {len(sum_log)}"
    finally:
        repo.close()


def test_mailbox_routes_store_cache_and_dpapi_handle_reuse(tmp_path, monkeypatch):
    import api.mailbox_routes as routes

    monkeypatch.setattr(cfg, "MAIL_ACCOUNTS_PATH", str(tmp_path / "accts.sqlite3"))
    monkeypatch.setattr(cfg, "MAIL_SCHEDULE_PATH", str(tmp_path / "sched.sqlite3"))
    monkeypatch.setattr(cfg, "IMAP_DATA_ROOT", str(tmp_path / "imap"))
    monkeypatch.setattr("core.mail_accounts.WindowsDPAPIProtector", _TestProtector)
    routes.clear_store_caches()
    try:
        a1 = routes.accounts()
        a2 = routes.accounts()
        assert a1 is a2

        acct = a1.upsert("owner-cache", "cache@163.com", "secret-code")
        s1 = routes.schedules()
        s2 = routes.schedules()
        assert s1 is s2

        m1 = routes.mailbox("owner-cache", acct["id"])
        m2 = routes.mailbox("owner-cache", acct["id"])
        assert m1 is m2
    finally:
        routes.clear_store_caches()


def test_concurrent_fresh_wal_initialization_never_deadlocks():
    for trial in range(5):
        with tempfile.TemporaryDirectory(prefix=f"wal-race-{trial}-") as td:
            p = Path(td) / "approvals.json"
            barrier = threading.Barrier(8, timeout=10)

            def open_and_create(i: int):
                store = ApprovalStore(p)
                barrier.wait()
                return store.create("send_email", {"to": ["a@example.test"]}, request_id="shared")["approval_id"]

            with ThreadPoolExecutor(max_workers=8) as pool:
                ids = list(pool.map(open_and_create, range(8)))
            assert len(set(ids)) == 1
            gc.collect()


def test_json_stream_py310_fallback_path_parity_and_limits(tmp_path, monkeypatch):
    records = [
        _make_email_record(0, body='py310-boundary \\"中文\\" ' * 5000 + 'trailing\\'),
        _make_email_record(1, body='nested braces {} [] and escaped \\\\\\" quote'),
        _make_email_record(2, body='simple record'),
    ]
    data_path = tmp_path / "emails_py310.json"
    data_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    fast_out = list(json_stream.iter_email_records(data_path))
    monkeypatch.setattr(json_stream, "_FAST_STRUCT_RE", None)
    fallback_out = list(json_stream.iter_email_records(data_path))
    assert fallback_out == fast_out
    assert fallback_out[0]["body"] == records[0]["body"]
    assert fallback_out[1]["body"] == records[1]["body"]

    monkeypatch.setattr(cfg, "MAX_EMAIL_RECORD_BYTES", 120, raising=False)
    with pytest.raises(ValueError, match="MAX_EMAIL_RECORD_BYTES") as exc:
        list(json_stream.iter_email_records(data_path))
    assert "py310-boundary" not in str(exc.value)
    monkeypatch.setattr(cfg, "MAX_EMAIL_RECORD_BYTES", 16_000_000, raising=False)

    deep_path = tmp_path / "deep_py310.json"
    deep_path.write_text('[{"a":' + "[" * 70 + "1" + "]" * 70 + "}]", encoding="utf-8")
    with pytest.raises(ValueError, match="MAX_EMAIL_JSON_DEPTH"):
        list(json_stream.iter_email_records(deep_path))

    for bad in ('[{},]', '[{}] trailing', '[{"body":"broken}', '[1]'):
        bad_path = tmp_path / "bad.json"
        bad_path.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            list(json_stream.iter_email_records(bad_path))


