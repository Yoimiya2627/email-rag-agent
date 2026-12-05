"""Transactional approvals. A legacy .json path uses an adjacent .sqlite3 store.

Legacy JSON is imported once and never rewritten. Executing/unknown actions are
never automatically replayed: SQLite cannot atomically commit a Gmail request.
"""
from __future__ import annotations

import hashlib
import base64
import json
import math
import os
import sqlite3
import threading
import time
import uuid
import weakref
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

import config.settings as cfg
from core.state_machines import (
    APPROVAL_MACHINE,
    APPROVAL_STATUS_TO_EXECUTION_STATE,
    APPROVAL_UNCERTAIN_STATES,
)


_APPROVAL_SCHEMA_LOCK = threading.Lock()
_APPROVAL_SCHEMA_CACHE: set[tuple] = set()
_MAX_APPROVAL_SCHEMA_CACHE = 2048
_APPROVAL_WAL_LOCK = threading.Lock()


def _approval_enable_wal(conn: sqlite3.Connection, timeout: float) -> None:
    deadline = time.monotonic() + max(1.0, float(timeout))
    delay = 0.005
    while True:
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()
            if mode and str(mode[0]).lower() == "wal":
                return
            with _APPROVAL_WAL_LOCK:
                mode = conn.execute("PRAGMA journal_mode").fetchone()
                if mode and str(mode[0]).lower() == "wal":
                    return
                conn.execute("PRAGMA journal_mode=WAL")
                return
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "locked" not in msg and "busy" not in msg:
                raise
            if time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 1.5, 0.05)


def _approval_file_identity(path: Path):
    try:
        st = os.stat(path)
        return (st.st_dev, st.st_ino, st.st_ctime_ns)
    except OSError:
        return None


def _close_approval_conns(lock: threading.Lock, conns: dict) -> None:
    with lock:
        entries = list(conns.values())
        conns.clear()
    for entry in entries:
        try:
            entry[0].close()
        except Exception:
            pass


class _ApprovalSQLitePool:
    """Self-contained per-instance WAL connection pool (standalone-import safe)."""

    def __init__(self, path: Path, *, timeout: float = 30.0, owner=None):
        self.path = Path(path).expanduser().resolve()
        self.timeout = float(timeout)
        self._lock = threading.Lock()
        self._conns: dict[int, list] = {}
        self._finalizer = (weakref.finalize(owner, _close_approval_conns, self._lock, self._conns)
                           if owner is not None else None)

    def _open(self):
        conn = sqlite3.connect(str(self.path), timeout=self.timeout, isolation_level=None, check_same_thread=False)
        try:
            conn.row_factory = sqlite3.Row
            busy_ms = max(5000, int(self.timeout * 1000))
            conn.execute(f"PRAGMA busy_timeout={busy_ms}")
            _approval_enable_wal(conn, self.timeout)
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA temp_store=MEMORY")
        except BaseException:
            try:
                conn.close()
            except Exception:
                pass
            raise
        return conn, _approval_file_identity(self.path)

    def _prune_dead_locked(self, current_tid: int) -> list:
        if len(self._conns) <= 1:
            return []
        alive = {t.ident for t in threading.enumerate()}
        stale = []
        for tid in list(self._conns):
            if tid != current_tid and tid not in alive:
                entry = self._conns.get(tid)
                if entry is not None and entry[2] == 0:
                    self._conns.pop(tid, None)
                    stale.append(entry[0])
        return stale

    def _acquire(self):
        tid = threading.get_ident()
        stale = []
        result = None
        with self._lock:
            stale.extend(self._prune_dead_locked(tid))
            entry = self._conns.get(tid)
            if entry is not None:
                if entry[2] > 0:
                    entry[2] += 1
                    result = (entry[0], False)
                else:
                    ident = _approval_file_identity(self.path)
                    if ident is None or ident != entry[1]:
                        self._conns.pop(tid, None)
                        stale.append(entry[0])
                    else:
                        entry[2] = 1
                        result = (entry[0], True)
        for old in stale:
            try:
                old.close()
            except Exception:
                pass
        if result is not None:
            return result
        conn, ident = self._open()
        with self._lock:
            self._conns[tid] = [conn, ident, 1]
        return conn, True

    def _release(self, conn, is_outer: bool, failed: bool, *, write: bool) -> None:
        tid = threading.get_ident()
        drop = False
        try:
            if is_outer and failed:
                drop = True
                try:
                    if conn.in_transaction:
                        conn.rollback()
                except Exception:
                    pass
            elif is_outer and write:
                try:
                    if conn.in_transaction:
                        conn.commit()
                except BaseException:
                    drop = True
                    try:
                        if conn.in_transaction:
                            conn.rollback()
                    except Exception:
                        pass
                    raise
        finally:
            with self._lock:
                entry = self._conns.get(tid)
                if entry is not None and entry[0] is conn:
                    entry[2] = max(0, entry[2] - 1)
                    if drop:
                        self._conns.pop(tid, None)
                    elif is_outer and entry[1] is None:
                        entry[1] = _approval_file_identity(self.path)
            if drop:
                try:
                    conn.close()
                except Exception:
                    pass

    @contextmanager
    def connection(self, *, write: bool) -> Iterator[sqlite3.Connection]:
        conn, is_outer = self._acquire()
        failed = False
        try:
            if write and is_outer and not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
        except BaseException:
            failed = True
            raise
        finally:
            self._release(conn, is_outer, failed, write=write)

    def close_thread(self) -> None:
        tid = threading.get_ident()
        conn = None
        with self._lock:
            entry = self._conns.get(tid)
            if entry is not None and entry[2] == 0:
                self._conns.pop(tid, None)
                conn = entry[0]
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def close_idle(self) -> None:
        stale = []
        with self._lock:
            for tid in list(self._conns):
                entry = self._conns.get(tid)
                if entry is not None and entry[2] == 0:
                    self._conns.pop(tid, None)
                    stale.append(entry[0])
        for conn in stale:
            try:
                conn.close()
            except Exception:
                pass

    def close(self) -> None:
        _close_approval_conns(self._lock, self._conns)


class ApprovalPreconditionError(ValueError):
    """A provider rejected the action before any external mutation was submitted."""


class ApprovalStore:
    """Claim each logical request once, across instances and processes.

    Success preserves status=approved and adds execution_state=succeeded.
    request_id is unique per owner and must be reused for logical-action retries.
    """

    def __init__(self, path: str | Path | None = None, *, ttl_seconds: float | None = None):
        self.path = Path(path or cfg.APPROVAL_STORE_PATH)
        self.db_path = self.path.with_suffix(".sqlite3") if self.path.suffix.lower() == ".json" else self.path
        self.ttl_seconds = _valid_ttl(getattr(cfg, "APPROVAL_TTL_SECONDS", 86400) if ttl_seconds is None else ttl_seconds)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._pool = _ApprovalSQLitePool(self.db_path, timeout=30.0, owner=self)
        try:
            self._initialize()
        except BaseException:
            self._pool.close()
            raise

    def close_thread(self) -> None:
        self._pool.close_thread()

    def close_idle(self) -> None:
        self._pool.close_idle()

    def close(self) -> None:
        self._pool.close()

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        with self._pool.connection(write=False) as connection:
            yield connection

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._pool.connection(write=True) as connection:
            yield connection

    def _schema_cache_key(self):
        db_ident = _approval_file_identity(self._pool.path)
        if db_ident is None:
            return None
        legacy_key = None
        if self.path.suffix.lower() == ".json" and self.path.exists():
            legacy_key = (str(self.path.resolve()), _approval_file_identity(self.path))
        return (str(self._pool.path), db_ident, legacy_key)

    def _initialize(self) -> None:
        key = self._schema_cache_key()
        if key is not None:
            with _APPROVAL_SCHEMA_LOCK:
                if key in _APPROVAL_SCHEMA_CACHE:
                    return
        with self._transaction() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL,
                    session_id TEXT, request_id TEXT NOT NULL,
                    action_type TEXT NOT NULL, risk_level TEXT NOT NULL,
                    payload_json TEXT NOT NULL, payload_hash TEXT NOT NULL,
                    status TEXT NOT NULL, execution_state TEXT NOT NULL,
                    requested_by TEXT NOT NULL, created_at REAL NOT NULL,
                    updated_at REAL NOT NULL, expires_at REAL NOT NULL,
                    reviewer TEXT, review_note TEXT, result_json TEXT,
                    error_code TEXT, claim_token TEXT,
                    UNIQUE(owner_id, request_id)
                )
            """)
            connection.execute("CREATE INDEX IF NOT EXISTS approval_owner_status ON approvals(owner_id,status,created_at)")
            connection.execute("CREATE INDEX IF NOT EXISTS approval_owner_created ON approvals(owner_id,created_at,approval_id)")
            connection.execute("CREATE INDEX IF NOT EXISTS approval_owner_pending_exp ON approvals(owner_id,status,expires_at)")
            if 'redacted_at' not in {row[1] for row in connection.execute('PRAGMA table_info(approvals)')}:
                connection.execute('ALTER TABLE approvals ADD COLUMN redacted_at REAL')
            connection.execute("CREATE TABLE IF NOT EXISTS approval_metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL)")
            connection.execute("""CREATE TABLE IF NOT EXISTS approval_reconciliations (
                id INTEGER PRIMARY KEY AUTOINCREMENT, approval_id TEXT NOT NULL, owner_id TEXT NOT NULL,
                outcome TEXT NOT NULL, evidence TEXT NOT NULL, reviewer TEXT NOT NULL,
                execution_stopped INTEGER NOT NULL, created_at REAL NOT NULL, result_json TEXT
            )""")
            self._import_legacy(connection)
        key = self._schema_cache_key()
        if key is not None:
            with _APPROVAL_SCHEMA_LOCK:
                if len(_APPROVAL_SCHEMA_CACHE) >= _MAX_APPROVAL_SCHEMA_CACHE:
                    _APPROVAL_SCHEMA_CACHE.clear()
                _APPROVAL_SCHEMA_CACHE.add(key)

    def _import_legacy(self, connection: sqlite3.Connection) -> None:
        if self.path.suffix.lower() != ".json" or not self.path.exists():
            return
        key = "legacy_json_v1:" + str(self.path.resolve())
        if connection.execute("SELECT 1 FROM approval_metadata WHERE key=?", (key,)).fetchone():
            return
        with self.path.open("r", encoding="utf-8-sig") as source:
            items = json.load(source)
        if not isinstance(items, list):
            raise ValueError("legacy approval store must contain a JSON list")
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("legacy approval record must be an object")
            approval_id = _identity(item.get("approval_id"), "approval_id")
            owner_id = _identity(item.get("owner_id", "local"), "owner_id")
            payload_json, payload_hash = _payload(item.get("action_type", ""), item.get("payload"))
            created = _parse_timestamp(item.get("created_at"), time.time())
            updated = _parse_timestamp(item.get("updated_at"), created)
            status = item.get("status", "pending")
            states = APPROVAL_STATUS_TO_EXECUTION_STATE
            if status not in states or status == "executing":
                status = "unknown"
            result = item.get("result")
            if isinstance(result, dict) and (result.get("provider") == "simulated" or result.get("mode") == "simulated_send"):
                result = {**result, "sent": False}
            values = {
                "approval_id": approval_id, "owner_id": owner_id, "session_id": _session(item.get("session_id")),
                "request_id": _identity(item.get("request_id") or "legacy:" + approval_id, "request_id"),
                "action_type": item.get("action_type", ""), "risk_level": item.get("risk_level", "high"),
                "payload_json": payload_json, "payload_hash": payload_hash, "status": status, "execution_state": states[status],
                "requested_by": item.get("requested_by", "agent"), "created_at": created, "updated_at": updated,
                "expires_at": _parse_timestamp(item.get("expires_at"), created + self.ttl_seconds),
                "reviewer": item.get("reviewer"), "review_note": item.get("review_note"),
                "result_json": _json(result) if result is not None else None,
                "error_code": "reconciliation_required" if status == "unknown" else None,
            }
            existing = connection.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
            if existing is not None:
                if any(existing[field] != values[field] for field in ("owner_id", "payload_hash", "request_id", "session_id")):
                    raise ValueError("legacy approval identity conflicts with SQLite record")
                continue
            self._insert(connection, values)
        connection.execute("INSERT INTO approval_metadata(key,value) VALUES (?,?)", (key, _utc_now()))

    @staticmethod
    def _insert(connection: sqlite3.Connection, values: dict[str, Any]) -> None:
        # Column names come only from the fixed internal dictionaries above/below.
        columns = ",".join(values)
        connection.execute(f"INSERT INTO approvals ({columns}) VALUES ({','.join('?' for _ in values)})", tuple(values.values()))

    @staticmethod
    def _find(connection: sqlite3.Connection, approval_id: str, owner_id: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
        if row is None:
            raise KeyError(f"approval_id {approval_id!r} not found")
        if row["owner_id"] != owner_id:
            raise PermissionError("approval does not belong to the current owner")
        return row

    @staticmethod
    def _expire(connection: sqlite3.Connection, owner_id: str) -> None:
        now = time.time()
        connection.execute("UPDATE approvals SET status='expired',execution_state='not_started',updated_at=? "
                           "WHERE owner_id=? AND status='pending' AND expires_at<=?", (now, owner_id, now))

    def create(self, action_type: str, payload: dict[str, Any], requested_by: str = "agent", risk_level: str = "high", *,
               owner_id: str = "local", session_id: str | None = None, request_id: str | None = None,
               ttl_seconds: float | None = None) -> dict[str, Any]:
        owner_id = _identity(owner_id, "owner_id")
        request_id = _identity(str(uuid.uuid4()) if request_id is None else request_id, "request_id")
        session_id = _session(session_id)
        payload_json, payload_hash = _payload(action_type, payload)
        now = time.time()
        with self._transaction() as connection:
            self._expire(connection, owner_id)
            existing = connection.execute("SELECT * FROM approvals WHERE owner_id=? AND request_id=?", (owner_id, request_id)).fetchone()
            if existing is not None:
                if existing["payload_hash"] != payload_hash or existing["session_id"] != session_id:
                    raise ValueError("request_id already belongs to different approval content or session")
                return _item(existing)
            values = {
                "approval_id": str(uuid.uuid4()), "owner_id": owner_id, "session_id": session_id,
                "request_id": request_id, "action_type": action_type, "risk_level": risk_level,
                "payload_json": payload_json, "payload_hash": payload_hash, "status": "pending",
                "execution_state": "not_started", "requested_by": requested_by, "created_at": now, "updated_at": now,
                "expires_at": now + (self.ttl_seconds if ttl_seconds is None else _valid_ttl(ttl_seconds)),
            }
            self._insert(connection, values)
            return _item(self._find(connection, values["approval_id"], owner_id))

    def list(self, status: str | None = None, *, owner_id: str = "local", session_id: str | None = None) -> list[dict[str, Any]]:
        owner_id = _identity(owner_id, "owner_id")
        now = time.time()
        query, params = "SELECT * FROM approvals WHERE owner_id=?", [owner_id]
        if status == "pending":
            query += " AND status='pending' AND expires_at>?"
            params.append(now)
        elif status == "expired":
            query += " AND (status='expired' OR (status='pending' AND expires_at<=?))"
            params.append(now)
        elif status:
            query += " AND status=?"
            params.append(status)
        if session_id is not None:
            query += " AND session_id IS ?"
            params.append(_session(session_id))
        with self._read() as connection:
            rows = connection.execute(query + " ORDER BY created_at,approval_id", params).fetchall()
        return [_item(row, now=now) for row in rows]

    def get(self, approval_id: str, *, owner_id: str = "local") -> dict[str, Any]:
        owner_id = _identity(owner_id, "owner_id")
        now = time.time()
        with self._read() as connection:
            return _item(self._find(connection, approval_id, owner_id), now=now)

    def list_page(self, status: str | None = None, *, owner_id: str = 'local',
                  session_id: str | None = None, limit: int = 50, cursor: str | None = None,
                  include_payload: bool = False) -> dict[str, Any]:
        """Bounded keyset pages. Bodies require explicit detail opt-in."""
        owner_id = _identity(owner_id, 'owner_id')
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError('limit must be an integer between 1 and 200')
        if type(include_payload) is not bool:
            raise ValueError('include_payload must be a boolean')
        now = time.time()
        binding = hashlib.sha256(_json([owner_id, status, session_id]).encode()).hexdigest()
        query, params = ' FROM approvals WHERE owner_id=?', [owner_id]
        if status == 'pending':
            query += " AND status='pending' AND expires_at>?"
            params.append(now)
        elif status == 'expired':
            query += " AND (status='expired' OR (status='pending' AND expires_at<=?))"
            params.append(now)
        elif status:
            query += ' AND status=?'
            params.append(status)
        if session_id is not None:
            query += ' AND session_id IS ?'
            params.append(_session(session_id))
        if cursor:
            try:
                if len(cursor) > 1024:
                    raise ValueError()
                stamp, identifier, saved_binding = json.loads(base64.urlsafe_b64decode(cursor.encode()))
                if saved_binding != binding or type(stamp) not in (int, float) or not math.isfinite(stamp):
                    raise ValueError()
                identifier = _identity(identifier, 'cursor id')
            except Exception as exc:
                raise ValueError('invalid approval page cursor') from exc
            query += ' AND (created_at>? OR (created_at=? AND approval_id>?))'
            params.extend([stamp, stamp, identifier])
        columns = '*' if include_payload else ('approval_id,owner_id,session_id,request_id,action_type,risk_level,'
                 'payload_hash,status,execution_state,created_at,updated_at,expires_at,error_code,redacted_at')
        with self._read() as connection:
            rows = connection.execute('SELECT ' + columns + query + ' ORDER BY created_at,approval_id LIMIT ?',
                                      [*params, limit + 1]).fetchall()
        next_cursor = None
        if len(rows) > limit:
            last = rows[limit - 1]
            next_cursor = base64.urlsafe_b64encode(_json([last['created_at'], last['approval_id'], binding]).encode()).decode()
        return {'items': [_item(row, now=now) if include_payload else _summary(row, now=now) for row in rows[:limit]],
                'next_cursor': next_cursor, 'limit': limit}

    def retain(self, *, owner_id: str = 'local', before: float, apply: bool = False) -> dict[str, Any]:
        """Redact terminal private content, preserving permanent dedup tombstones.

        Executing/unknown records retain evidence until manual reconciliation.
        Dry-run performs no writes. Backups/legacy JSON have separate retention.
        """
        owner_id = _identity(owner_id, 'owner_id')
        if type(before) not in (int, float) or not math.isfinite(before) or before < 0 or before > time.time():
            raise ValueError('before must be a finite past Unix timestamp')
        if type(apply) is not bool:
            raise ValueError('apply must be boolean')
        ctx = self._transaction() if apply else self._read()
        with ctx as connection:
            predicate = "owner_id=? AND status IN ('approved','rejected','failed','expired') AND updated_at<? AND redacted_at IS NULL"
            params = (owner_id, before)
            count = connection.execute('SELECT COUNT(*) FROM approvals WHERE ' + predicate, params).fetchone()[0]
            excluded = connection.execute("SELECT COUNT(*) FROM approvals WHERE owner_id=? AND status IN ('executing','unknown') AND updated_at<?", params).fetchone()[0]
            if apply and count:
                connection.execute("UPDATE approval_reconciliations SET evidence='[redacted]',reviewer='[redacted]',result_json=NULL WHERE approval_id IN (SELECT approval_id FROM approvals WHERE " + predicate + ')', params)
                connection.execute("UPDATE approvals SET payload_json='{}',result_json=NULL,review_note=NULL,reviewer=NULL,requested_by='[redacted]',redacted_at=? WHERE " + predicate, (time.time(), *params))
        return {'dry_run': not apply, 'eligible': count, 'redacted': count if apply else 0,
                'uncertain_preserved': excluded, 'tombstones_deleted': 0}

    def approve(self, approval_id: str, reviewer: str = "human", note: str = "",
                executor: Callable[[dict[str, Any]], dict[str, Any]] | None = None, *, owner_id: str = "local") -> dict[str, Any]:
        owner_id = _identity(owner_id, "owner_id")
        claim_token, conflict = str(uuid.uuid4()), None
        with self._transaction() as connection:
            self._expire(connection, owner_id)
            row = self._find(connection, approval_id, owner_id)
            if row["status"] == "approved":
                return _item(row)
            if row["status"] != "pending":
                # Commit expiry before raising. In-flight/unknown records never replay.
                conflict = f"approval is {row['status']}; no action was executed"
            else:
                _, actual_hash = _payload(row["action_type"], json.loads(row["payload_json"]))
                if actual_hash != row["payload_hash"]:
                    APPROVAL_MACHINE.validate_transition(row["status"], "failed", action="payload_integrity_failed")
                    connection.execute("UPDATE approvals SET status='failed',error_code='payload_integrity',updated_at=? WHERE approval_id=?", (time.time(), approval_id))
                    conflict = "approval payload integrity check failed"
                else:
                    APPROVAL_MACHINE.validate_transition(row["status"], "executing", action="approve")
                    connection.execute("UPDATE approvals SET status='executing',execution_state='executing',claim_token=?, "
                                       "reviewer=?,review_note=?,updated_at=? WHERE approval_id=? AND status='pending'",
                                       (claim_token, reviewer, note, time.time(), approval_id))
                    claimed = _item(self._find(connection, approval_id, owner_id))
        if conflict is not None:
            self._pool.close_thread()
            raise ValueError(conflict)
        # Do not hold a database transaction while calling an external provider.
        try:
            result = executor(claimed) if executor else {"mode": "simulated_send", "provider": "simulated", "sent": False}
            if not isinstance(result, dict):
                raise TypeError("approval executor must return a result object")
            _json(result)
        except BaseException as error:
            self._record_failure(approval_id, claim_token, error)
            self._pool.close_thread()
            raise
        try:
            return self._complete(approval_id, owner_id, claim_token, result)
        except BaseException as error:
            self._record_failure(approval_id, claim_token, error, observed_result=result)
            self._pool.close_thread()
            raise

    def _complete(self, approval_id: str, owner_id: str, claim_token: str, result: dict[str, Any]) -> dict[str, Any]:
        APPROVAL_MACHINE.validate_transition("executing", "approved", action="complete")
        with self._transaction() as connection:
            updated = connection.execute("UPDATE approvals SET status='approved',execution_state='succeeded',result_json=?, "
                                         "updated_at=?,claim_token=NULL WHERE approval_id=? AND status='executing' AND claim_token=?",
                                         (_json(result), time.time(), approval_id, claim_token)).rowcount
            if updated != 1:
                raise ValueError("approval execution claim is no longer active")
            return _item(self._find(connection, approval_id, owner_id))

    def _record_failure(self, approval_id: str, claim_token: str, error: BaseException,
                        observed_result: dict[str, Any] | None = None) -> None:
        precondition = isinstance(error, ApprovalPreconditionError)
        target_status = "failed" if precondition else "unknown"
        action = "precondition_failed" if precondition else "mark_unknown"
        APPROVAL_MACHINE.validate_transition("executing", target_status, action=action)
        try:
            with self._transaction() as connection:
                connection.execute("UPDATE approvals SET status=?,execution_state=?,error_code=?,updated_at=?,claim_token=NULL, "
                                   "result_json=COALESCE(?,result_json) "
                                   "WHERE approval_id=? AND status='executing' AND claim_token=?",
                                   (target_status, APPROVAL_STATUS_TO_EXECUTION_STATE[target_status],
                                    "precondition_failed" if precondition else "reconciliation_required", time.time(),
                                    _json(observed_result) if observed_result is not None else None, approval_id, claim_token))
        except Exception:
            # A storage outage may prevent even unknown from persisting. The prior
            # executing claim remains durable and still prevents automatic replay.
            pass

    def reject(self, approval_id: str, reviewer: str = "human", note: str = "", *, owner_id: str = "local") -> dict[str, Any]:
        owner_id = _identity(owner_id, "owner_id")
        conflict = None
        with self._transaction() as connection:
            self._expire(connection, owner_id)
            row = self._find(connection, approval_id, owner_id)
            if row["status"] == "rejected":
                return _item(row)
            if row["status"] != "pending":
                conflict = f"approval is {row['status']}; cannot reject"
            else:
                APPROVAL_MACHINE.validate_transition(row["status"], "rejected", action="reject")
                connection.execute("UPDATE approvals SET status='rejected',execution_state='not_started',reviewer=?,review_note=?, "
                                   "result_json=?,updated_at=? WHERE approval_id=? AND status='pending'",
                                   (reviewer, note, _json({"mode": "blocked_by_human", "sent": False}), time.time(), approval_id))
                result = _item(self._find(connection, approval_id, owner_id))
        if conflict is not None:
            self._pool.close_thread()
            raise ValueError(conflict)
        return result

    def reconcile(self, approval_id: str, outcome: str, evidence: str, reviewer: str = 'human', *,
                  owner_id: str = 'local', expected_payload_hash: str,
                  result: dict[str, Any] | None = None, execution_stopped: bool = False) -> dict[str, Any]:
        """Persist an owner's manual conclusion; never execute or reopen an action.

        not_executed requires explicit confirmation that no request is still in
        flight. An absent draft alone is not proof of that. An unresolved action
        stays unknown. The payload hash binds review to the displayed content.
        """
        owner_id, reviewer = _identity(owner_id, 'owner_id'), _identity(reviewer, 'reviewer')
        if outcome not in {'succeeded', 'not_executed', 'unresolved'}:
            raise ValueError('outcome must be succeeded, not_executed or unresolved')
        if not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 4000:
            raise ValueError('reconciliation requires 1 to 4000 characters of evidence')
        if type(execution_stopped) is not bool:
            raise ValueError('execution_stopped must be a boolean')
        if outcome == 'not_executed' and not execution_stopped:
            raise ValueError('confirm that execution has stopped before recording not_executed')
        if result is not None and not isinstance(result, dict):
            raise ValueError('reconciliation result must be an object')
        if result is not None and result.get('sent') is True:
            raise ValueError('current providers only create drafts; a sent result is invalid')
        if outcome == 'succeeded' and (not result or not result.get('draft_id')):
            raise ValueError('confirmed success requires the observed remote draft_id')
        if outcome == 'succeeded':
            result = {**result, 'sent': False, 'reconciled': True}
        result_json = _json(result) if result is not None else None
        with self._transaction() as connection:
            row = self._find(connection, approval_id, owner_id)
            if not expected_payload_hash or row['payload_hash'] != expected_payload_hash:
                raise ValueError('approval payload does not match the reviewed content')
            if row['status'] not in APPROVAL_UNCERTAIN_STATES:
                raise ValueError(f"approval is {row['status']}; only uncertain outcomes can be reconciled")
            observed = json.loads(row['result_json']) if row['result_json'] else {}
            if outcome == 'not_executed' and isinstance(observed, dict) and observed.get('draft_id'):
                raise ValueError('a remote draft was already observed; reconcile its success instead')
            status, execution_state, error_code, action_name = {
                'succeeded': ('approved', 'succeeded', None, 'reconcile_succeeded'),
                'not_executed': ('failed', 'not_started', 'manually_confirmed_not_executed', 'reconcile_not_executed'),
                'unresolved': ('unknown', 'unknown', 'reconciliation_required', 'reconcile_unresolved'),
            }[outcome]
            APPROVAL_MACHINE.validate_transition(row['status'], status, action=action_name)
            now = time.time()
            connection.execute("""INSERT INTO approval_reconciliations
                (approval_id,owner_id,outcome,evidence,reviewer,execution_stopped,created_at,result_json)
                VALUES (?,?,?,?,?,?,?,?)""", (approval_id,owner_id,outcome,evidence.strip(),reviewer,
                                              int(execution_stopped),now,result_json))
            connection.execute("""UPDATE approvals SET status=?,execution_state=?,error_code=?,updated_at=?,
                claim_token=NULL,reviewer=?,review_note=?,result_json=COALESCE(?,result_json) WHERE approval_id=?""",
                (status,execution_state,error_code,now,reviewer,evidence.strip(),result_json,approval_id))
            return _item(self._find(connection, approval_id, owner_id))

    def reconciliation_history(self, approval_id: str, *, owner_id: str = 'local') -> list[dict[str, Any]]:
        owner_id = _identity(owner_id, 'owner_id')
        with self._read() as connection:
            self._find(connection, approval_id, owner_id)
            rows = connection.execute('SELECT * FROM approval_reconciliations WHERE approval_id=? AND owner_id=? ORDER BY id',
                                      (approval_id, owner_id)).fetchall()
            return [{**{key: row[key] for key in row.keys() if key != 'result_json'},
                     'created_at': _utc_now(row['created_at']),
                     'result': json.loads(row['result_json']) if row['result_json'] else None} for row in rows]


def _identity(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError(f"{name} must be a nonempty string of at most 256 characters")
    return value.strip()


def _session(value: Any) -> str | None:
    return None if value is None or value == "" else _identity(value, "session_id")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _payload(action_type: str, payload: Any) -> tuple[str, str]:
    _identity(action_type, "action_type")
    if not isinstance(payload, dict):
        raise ValueError("approval payload must be an object")
    text = _json(payload)
    return text, hashlib.sha256(_json({"action_type": action_type, "payload": payload}).encode("utf-8")).hexdigest()


def _valid_ttl(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise ValueError("approval TTL must be a finite nonnegative number")
    return float(value)


def _parse_timestamp(value: Any, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def _item(row: sqlite3.Row, *, now: float | None = None) -> dict[str, Any]:
    item = {key: row[key] for key in row.keys() if key not in ("payload_json", "result_json", "claim_token") and row[key] is not None}
    item["payload"] = json.loads(row["payload_json"])
    if row["result_json"] is not None:
        item["result"] = json.loads(row["result_json"])
    expired_pending = now is not None and row["status"] == "pending" and row["expires_at"] <= now
    if expired_pending:
        item["status"] = "expired"
        item["execution_state"] = "not_started"
    for name in ("created_at", "updated_at", "expires_at"):
        stamp = max(row["updated_at"], row["expires_at"]) if (expired_pending and name == "updated_at") else row[name]
        item[name] = _utc_now(stamp)
    return item


def _summary(row: sqlite3.Row, *, now: float | None = None) -> dict[str, Any]:
    item = {key: row[key] for key in row.keys() if row[key] is not None}
    expired_pending = now is not None and row["status"] == "pending" and row["expires_at"] <= now
    if expired_pending:
        item["status"] = "expired"
        item["execution_state"] = "not_started"
        item["updated_at"] = max(row["updated_at"], row["expires_at"])
    for key in ('created_at', 'updated_at', 'expires_at', 'redacted_at'):
        if key in item:
            item[key] = _utc_now(item[key])
    return item


def _utc_now(timestamp: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if timestamp is None else timestamp))
