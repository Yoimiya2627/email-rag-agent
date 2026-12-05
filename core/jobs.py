"""Durable local jobs with explicit recovery and bounded, in-process workers.

The database stores private requests/checkpoints; progress contains counters only.
An interrupted job is never automatically replayed. This is a single-instance
service, not a distributed queue.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
import weakref
from contextlib import contextmanager
from pathlib import Path

from core.state_machines import (
    AGENT_RUN_COMMITTABLE_STATES,
    JOB_ACTIVE_STATES,
    JOB_FINISH_STATES,
    JOB_MACHINE,
    JOB_RECOVERABLE_STATES,
    job_resume_block_reason,
)


_SCHEMA_CACHE_LOCK = threading.Lock()
_SCHEMA_CACHE: set[tuple] = set()
_MAX_SCHEMA_CACHE = 2048
_WAL_INIT_LOCK = threading.Lock()


def _enable_wal(conn: sqlite3.Connection, timeout: float) -> None:
    deadline = time.monotonic() + max(1.0, float(timeout))
    delay = 0.005
    while True:
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()
            if mode and str(mode[0]).lower() == "wal":
                return
            with _WAL_INIT_LOCK:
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


def _file_identity(path: Path):
    try:
        st = os.stat(path)
        return (st.st_dev, st.st_ino, st.st_ctime_ns)
    except OSError:
        return None


def _schema_initialized(key: tuple) -> bool:
    with _SCHEMA_CACHE_LOCK:
        return key in _SCHEMA_CACHE


def _mark_schema_initialized(key: tuple) -> None:
    with _SCHEMA_CACHE_LOCK:
        if len(_SCHEMA_CACHE) >= _MAX_SCHEMA_CACHE:
            _SCHEMA_CACHE.clear()
        _SCHEMA_CACHE.add(key)


def _close_pool_entries(lock: threading.Lock, conns: dict) -> None:
    with lock:
        entries = list(conns.values())
        conns.clear()
    for entry in entries:
        try:
            entry[0].close()
        except Exception:
            pass


class SQLiteConnectionPool:
    """Per-instance, per-thread persistent SQLite WAL connection pool.

    Uses check_same_thread=False strictly so cross-thread close()/GC teardown
    releases Windows NTFS handles cleanly without WinError 32; at runtime each
    connection is exclusively mapped to a single thread identifier.
    """

    def __init__(self, path: str | Path, *, timeout: float = 5.0,
                 isolation_level: str | None = "",
                 foreign_keys: bool = False,
                 connect_fn=None,
                 owner=None):
        self.path = Path(path).expanduser().resolve()
        self.timeout = float(timeout)
        self.isolation_level = isolation_level
        self.foreign_keys = foreign_keys
        self._connect_fn = connect_fn
        self._lock = threading.Lock()
        # tid -> [conn, file_identity, reentrancy_depth]
        self._conns: dict[int, list] = {}
        self._finalizer = (weakref.finalize(owner, _close_pool_entries, self._lock, self._conns)
                           if owner is not None else None)

    def _open(self):
        connect = self._connect_fn if self._connect_fn is not None else sqlite3.connect
        kwargs = {"timeout": self.timeout, "check_same_thread": False}
        if self.isolation_level != "":
            kwargs["isolation_level"] = self.isolation_level
        conn = connect(str(self.path), **kwargs)
        try:
            conn.row_factory = sqlite3.Row
            busy_ms = max(5000, int(self.timeout * 1000))
            conn.execute(f"PRAGMA busy_timeout={busy_ms}")
            _enable_wal(conn, self.timeout)
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA temp_store=MEMORY")
            if self.foreign_keys:
                conn.execute("PRAGMA foreign_keys=ON")
        except BaseException:
            try:
                conn.close()
            except Exception:
                pass
            raise
        return conn, _file_identity(self.path)

    def _prune_dead_threads_locked(self, current_tid: int) -> list:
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
        stale_to_close = []
        result = None
        with self._lock:
            stale_to_close.extend(self._prune_dead_threads_locked(tid))
            entry = self._conns.get(tid)
            if entry is not None:
                if entry[2] > 0:
                    entry[2] += 1
                    result = (entry[0], False)
                else:
                    current_id = _file_identity(self.path)
                    if current_id is None or current_id != entry[1]:
                        self._conns.pop(tid, None)
                        stale_to_close.append(entry[0])
                    else:
                        entry[2] = 1
                        result = (entry[0], True)
        for old in stale_to_close:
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

    def _release(self, conn, is_outer: bool, failed: bool) -> None:
        tid = threading.get_ident()
        drop = False
        try:
            if is_outer:
                if failed:
                    drop = True
                    try:
                        if conn.in_transaction:
                            conn.rollback()
                    except Exception:
                        pass
                else:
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
                        entry[1] = _file_identity(self.path)
            if drop:
                try:
                    conn.close()
                except Exception:
                    pass

    @contextmanager
    def connection(self, *, write: bool = False):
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
            self._release(conn, is_outer, failed)

    def close(self) -> None:
        _close_pool_entries(self._lock, self._conns)


class CapacityExceeded(RuntimeError):
    pass


class JobConflict(ValueError):
    pass


class AdmissionGate:
    def __init__(self, limit=4):
        self.limit = max(1, int(limit))
        self._slots = threading.BoundedSemaphore(self.limit)
        self._lock = threading.Lock()
        self.active = 0

    def acquire(self):
        if not self._slots.acquire(blocking=False):
            raise CapacityExceeded('All execution slots are busy; retry after an active task finishes')
        with self._lock:
            self.active += 1

    def release(self):
        with self._lock:
            self.active -= 1
        self._slots.release()

    @contextmanager
    def slot(self):
        self.acquire()
        try:
            yield
        finally:
            self.release()


def _encode(value, limit=2_000_000):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if len(text.encode('utf-8')) > limit:
        raise ValueError('Persisted job data exceeds its byte budget')
    return text


def _is_terminal_progress(stage: str, metrics: dict) -> bool:
    lower = stage.lower()
    if lower.endswith(('complete', 'completed', 'unchanged', 'done', 'finished', 'failed', 'cancelled')):
        return True
    for total_key, completed_key in (
        ('total_chunks', 'completed_chunks'),
        ('total_emails', 'completed_emails'),
        ('total', 'completed'),
    ):
        total = metrics.get(total_key)
        completed = metrics.get(completed_key)
        if (isinstance(total, (int, float)) and not isinstance(total, bool) and total > 0
                and isinstance(completed, (int, float)) and not isinstance(completed, bool)
                and completed >= total):
            return True
    return False


class JobStore:
    def __init__(self, path, *, progress_min_interval: float = 0.2, progress_max_deferred: int = 100):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._pool = SQLiteConnectionPool(self.path, timeout=5.0, owner=self)
        self._progress_min_interval = max(0.0, float(progress_min_interval))
        self._progress_max_deferred = max(1, int(progress_max_deferred))
        self._progress_lock = threading.Lock()
        self._progress_state: dict[tuple[str, str], dict] = {}
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        ident = _file_identity(self._pool.path)
        cache_key = ('jobs_v2', str(self._pool.path), ident)
        if ident is not None and _schema_initialized(cache_key):
            return
        with self._db() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, operation_key TEXT NOT NULL,
                kind TEXT NOT NULL, request TEXT NOT NULL, request_hash TEXT NOT NULL,
                status TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL,
                progress TEXT NOT NULL DEFAULT '{}', checkpoint TEXT,
                result TEXT, error_code TEXT, cancel_requested INTEGER NOT NULL DEFAULT 0,
                attempt INTEGER NOT NULL DEFAULT 1, session_id TEXT, account_id TEXT,
                UNIQUE(owner, operation_key))''')
            cols = {row[1] for row in db.execute('PRAGMA table_info(jobs)')}
            added_promoted = False
            if 'session_id' not in cols:
                db.execute('ALTER TABLE jobs ADD COLUMN session_id TEXT')
                added_promoted = True
            if 'account_id' not in cols:
                db.execute('ALTER TABLE jobs ADD COLUMN account_id TEXT')
                added_promoted = True
            if added_promoted:
                db.execute("""UPDATE jobs
                    SET session_id=CASE WHEN json_type(request,'$.session_id')='text'
                                        THEN json_extract(request,'$.session_id') ELSE NULL END,
                        account_id=CASE WHEN json_type(request,'$.account_id')='text'
                                        THEN json_extract(request,'$.account_id') ELSE NULL END
                    WHERE session_id IS NULL AND account_id IS NULL""")
            db.execute('CREATE INDEX IF NOT EXISTS jobs_owner_updated ON jobs(owner, updated DESC, id)')
            db.execute('CREATE INDEX IF NOT EXISTS jobs_owner_session ON jobs(owner, session_id, updated DESC, id)')
            db.execute('CREATE INDEX IF NOT EXISTS jobs_owner_account ON jobs(owner, kind, account_id, updated DESC, created DESC, id)')
        ident = _file_identity(self._pool.path)
        if ident is not None:
            _mark_schema_initialized(('jobs_v2', str(self._pool.path), ident))

    def close(self) -> None:
        self._pool.close()

    @contextmanager
    def _db(self):
        with self._pool.connection() as db:
            yield db

    def _format_row(self, row, *, private: bool = False) -> dict:
        result = dict(row)
        result.pop('session_id', None)
        result.pop('account_id', None)
        if result['status'] == 'running':
            with self._progress_lock:
                state = self._progress_state.get((result['owner'], result['id']))
                if state is not None and state.get('pending') is not None:
                    result['progress'] = state['pending']
                    if state.get('pending_updated') is not None:
                        result['updated'] = max(result['updated'], state['pending_updated'])
        for key in ('request', 'progress', 'checkpoint', 'result'):
            result[key] = json.loads(result[key]) if result[key] is not None else None
        result['cancel_requested'] = bool(result['cancel_requested'])
        recoverable = result['status'] in JOB_RECOVERABLE_STATES
        reason = job_resume_block_reason(
            error_code=result.get('error_code'),
            attempt=result['attempt'],
            checkpoint_safe=bool((result['checkpoint'] or {}).get('safe')),
        )
        result['resumable'] = recoverable and reason is None
        result['resume_block_reason'] = reason if recoverable else None
        if not private:
            for key in ('request', 'checkpoint', 'request_hash', 'owner'):
                result.pop(key, None)
        return result

    def create(self, owner, kind, request, operation_key=None):
        if kind not in {'agent', 'index', 'imap_sync'} or not owner or len(owner) > 256:
            raise ValueError('Invalid job owner or kind')
        encoded = _encode(request, 100_000)
        digest = hashlib.sha256((kind + ':' + encoded).encode()).hexdigest()
        key = operation_key or str(uuid.uuid4())
        if not isinstance(key, str) or not 1 <= len(key) <= 128:
            raise ValueError('Invalid operation key')
        session_id = request.get('session_id') if isinstance(request, dict) and isinstance(request.get('session_id'), str) else None
        account_id = request.get('account_id') if isinstance(request, dict) and isinstance(request.get('account_id'), str) else None
        now, job_id = time.time(), str(uuid.uuid4())
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute('SELECT * FROM jobs WHERE owner=? AND operation_key=?', (owner, key)).fetchone()
            if old:
                if old['request_hash'] != digest:
                    raise JobConflict('The operation key is already bound to a different request')
                return self._format_row(old), False
            db.execute('''INSERT INTO jobs(id,owner,operation_key,kind,request,request_hash,status,created,updated,session_id,account_id)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)''',
                (job_id, owner, key, kind, encoded, digest, 'queued', now, now, session_id, account_id))
            row = db.execute('SELECT * FROM jobs WHERE owner=? AND id=?', (owner, job_id)).fetchone()
        return self._format_row(row), True

    def get(self, owner, job_id, *, private=False):
        with self._db() as db:
            row = db.execute('SELECT * FROM jobs WHERE owner=? AND id=?', (owner, job_id)).fetchone()
        if row is None:
            raise KeyError('Job not found')
        return self._format_row(row, private=private)

    def find_operation(self, owner, operation_key):
        with self._db() as db:
            row = db.execute('SELECT * FROM jobs WHERE owner=? AND operation_key=?', (owner, operation_key)).fetchone()
        if row is None:
            raise KeyError('Operation not found')
        return self._format_row(row)

    def list(self, owner, *, limit=25, offset=0):
        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError('Invalid page')
        with self._db() as db:
            rows = db.execute('SELECT * FROM jobs WHERE owner=? ORDER BY updated DESC,id LIMIT ? OFFSET ?', (owner, limit + 1, offset)).fetchall()
        return {'jobs': [self._format_row(row) for row in rows[:limit]],
                'next_offset': offset + limit if len(rows) > limit else None}

    def session_jobs(self, owner, session_id, *, limit=20):
        if type(limit) is not int or not 1 <= limit <= 100 or not isinstance(session_id, str) or not session_id:
            raise ValueError('Invalid session jobs page')
        with self._db() as db:
            rows = db.execute('SELECT * FROM jobs WHERE owner=? AND session_id=? ORDER BY updated DESC,id LIMIT ?',
                              (owner, session_id, limit)).fetchall()
        return [self._format_row(row) for row in rows]

    def claim(self, owner, job_id):
        JOB_MACHINE.validate_transition('queued', 'running', action='claim')
        with self._db() as db:
            changed = db.execute("UPDATE jobs SET status='running',updated=? WHERE id=? AND owner=? AND status='queued' AND cancel_requested=0", (time.time(), job_id, owner)).rowcount
        if changed:
            with self._progress_lock:
                self._progress_state.pop((owner, job_id), None)
        return bool(changed)

    def flush_progress(self, owner, job_id) -> bool:
        """Persist any deferred progress update for a running job immediately."""
        key = (owner, job_id)
        with self._progress_lock:
            state = self._progress_state.get(key)
            if state is None or state.get('pending') is None:
                return False
            payload = state['pending']
            stamp = state.get('pending_updated') or time.time()
            state['pending'] = None
            state['pending_updated'] = None
            state['deferred'] = 0
            state['last_flush'] = time.monotonic()
        with self._db() as db:
            changed = db.execute("UPDATE jobs SET progress=?,updated=? WHERE id=? AND owner=? AND status='running'",
                                 (payload, stamp, job_id, owner)).rowcount
        return bool(changed)

    def progress(self, owner, job_id, stage, **metrics):
        # Metrics are bounded primitive counters, never arbitrary documents.
        if not isinstance(stage, str) or len(stage) > 60 or len(metrics) > 20:
            raise ValueError('Invalid progress')
        if any(not isinstance(k, str) or len(k) > 50 or not isinstance(v, (int, float, bool, type(None))) for k, v in metrics.items()):
            raise ValueError('Progress metrics must be numeric')
        encoded = _encode({'stage': stage, **metrics}, 4000)
        now = time.time()
        mono = time.monotonic()
        key = (owner, job_id)
        terminal = _is_terminal_progress(stage, metrics)
        should_flush = False
        with self._progress_lock:
            state = self._progress_state.get(key)
            if (state is None or state['stage'] != stage or terminal
                    or (mono - state['last_flush']) >= self._progress_min_interval
                    or (state['deferred'] + 1) >= self._progress_max_deferred):
                self._progress_state[key] = {
                    'stage': stage,
                    'last_flush': mono,
                    'deferred': 0,
                    'pending': None,
                    'pending_updated': None,
                }
                should_flush = True
            else:
                state['deferred'] += 1
                state['pending'] = encoded
                state['pending_updated'] = now
        if should_flush:
            with self._db() as db:
                db.execute("UPDATE jobs SET progress=?,updated=? WHERE id=? AND owner=? AND status='running'",
                           (encoded, now, job_id, owner))

    def checkpoint(self, owner, job_id, value):
        if not isinstance(value, dict) or type(value.get('safe')) is not bool:
            raise ValueError('Checkpoint needs an explicit safety state')
        pending = None
        key = (owner, job_id)
        with self._progress_lock:
            state = self._progress_state.get(key)
            if state is not None and state.get('pending') is not None:
                pending = state['pending']
                state['pending'] = None
                state['pending_updated'] = None
                state['deferred'] = 0
                state['last_flush'] = time.monotonic()
        with self._db() as db:
            if db.execute("UPDATE jobs SET checkpoint=?,progress=COALESCE(?,progress),updated=? WHERE id=? AND owner=? AND status='running'",
                          (_encode(value), pending, time.time(), job_id, owner)).rowcount != 1:
                raise JobConflict('Job no longer owns its checkpoint')

    def finish(self, owner, job_id, status, *, result=None, error_code=None):
        if status not in JOB_FINISH_STATES:
            raise ValueError('Invalid terminal status')
        JOB_MACHINE.validate_transition('running', status)
        encoded = _encode(result) if result is not None else None
        completed_checkpoint = (_encode({'safe': True, 'kind': 'completed_result', 'result': result})
                                if status == 'succeeded' else None)
        with self._progress_lock:
            state = self._progress_state.pop((owner, job_id), None)
            pending = state.get('pending') if state is not None else None
        with self._db() as db:
            # Publish the completed result and its recovery boundary together.
            # A separate checkpoint write could fail after the runner committed
            # its transcript and leave an older planning checkpoint replayable.
            db.execute("UPDATE jobs SET status=?,result=?,checkpoint=COALESCE(?,checkpoint),progress=COALESCE(?,progress),error_code=?,updated=? WHERE id=? AND owner=? AND status='running'",
                       (status, encoded, completed_checkpoint, pending, error_code, time.time(), job_id, owner))

    def cancel(self, owner, job_id):
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT status FROM jobs WHERE owner=? AND id=?', (owner, job_id)).fetchone()
            if row is None:
                raise KeyError('Job not found')
            if row['status'] in JOB_ACTIVE_STATES:
                target = 'cancelled' if row['status'] == 'queued' else 'running'
                JOB_MACHINE.validate_transition(row['status'], target, action='cancel')
            db.execute("UPDATE jobs SET cancel_requested=1,status=CASE WHEN status='queued' THEN 'cancelled' ELSE status END,updated=? WHERE id=? AND owner=? AND status IN ('queued','running')", (time.time(), job_id, owner))
            updated = db.execute('SELECT * FROM jobs WHERE owner=? AND id=?', (owner, job_id)).fetchone()
        if updated['status'] == 'cancelled':
            with self._progress_lock:
                self._progress_state.pop((owner, job_id), None)
        return self._format_row(updated)

    def resume(self, owner, job_id):
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT status,checkpoint,attempt,error_code FROM jobs WHERE id=? AND owner=?', (job_id, owner)).fetchone()
            if row is None:
                raise KeyError('Job not found')
            checkpoint = json.loads(row['checkpoint'] or '{}')
            block_reason = job_resume_block_reason(
                error_code=row['error_code'],
                attempt=row['attempt'],
                checkpoint_safe=bool(checkpoint.get('safe')),
            )
            if block_reason == 'checkpoint_reference_requires_restart':
                raise JobConflict('This checkpoint has no reliable reference time; inspect completed work and start a new task')
            if row['status'] not in JOB_RECOVERABLE_STATES or block_reason is not None:
                raise JobConflict('No safe checkpoint is available, or the recovery budget is exhausted')
            JOB_MACHINE.validate_transition(row['status'], 'queued', action='resume')
            db.execute("UPDATE jobs SET status='queued',cancel_requested=0,error_code=NULL,result=NULL,attempt=attempt+1,updated=? WHERE id=? AND owner=?", (time.time(), job_id, owner))
            updated = db.execute('SELECT * FROM jobs WHERE owner=? AND id=?', (owner, job_id)).fetchone()
        with self._progress_lock:
            self._progress_state.pop((owner, job_id), None)
        return self._format_row(updated)

    def recover_interrupted(self):
        for src in JOB_ACTIVE_STATES:
            JOB_MACHINE.validate_transition(src, 'interrupted', action='recover_interrupted')
        with self._progress_lock:
            self._progress_state.clear()
        with self._db() as db:
            # Only call once while assembling a single application instance.
            db.execute("UPDATE jobs SET status='interrupted',error_code='process_interrupted',updated=? WHERE status IN ('running','queued')", (time.time(),))

    def invalidate_session(self, owner, session_id):
        """Redact derived private data, retaining only identity/operation tombstones.

        Session repository invalidation must happen first. A running worker's
        late checkpoint/finish cannot match status='running' after this commits.
        """
        if not isinstance(session_id, str) or not session_id:
            raise ValueError('Invalid session identity')
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            rows = db.execute("SELECT id FROM jobs WHERE owner=? AND session_id=?", (owner, session_id)).fetchall()
            ids = [row['id'] for row in rows]
            db.execute("""UPDATE jobs SET status='cancelled',cancel_requested=1,
                request=?,checkpoint=NULL,result=NULL,progress='{}',error_code='session_invalidated',updated=?
                WHERE owner=? AND session_id=?""",
                (_encode({'session_id': session_id}), time.time(), owner, session_id))
        with self._progress_lock:
            for job_id in ids:
                self._progress_state.pop((owner, job_id), None)
        return ids


class JobManager:
    def __init__(self, store, runner, *, gate=None, max_workers=2):
        self.store, self.runner = store, runner
        self.gate = gate or AdmissionGate()
        self.workers = AdmissionGate(max_workers)
        self._lock = threading.Lock()
        self._events = {}
        self.store.recover_interrupted()

    def submit(self, owner, kind, request, operation_key=None):
        with self._lock:
            if operation_key is not None:
                try:
                    previous = self.store.find_operation(owner,operation_key)
                except KeyError:
                    previous = None
                if previous is not None:
                    # create checks the immutable request hash without a new row.
                    return self.store.create(owner,kind,request,operation_key)[0]
            with self._reserve():
                job, created = self.store.create(owner,kind,request,operation_key)
                if not created:
                    return job
                self._start(owner,job['id'])
        return self.store.get(owner,job['id'])

    @contextmanager
    def _reserve(self):
        self.workers.acquire()
        try:
            self.gate.acquire()
        except BaseException:
            self.workers.release()
            raise
        self._reservation_transferred = False
        try:
            yield
        finally:
            if not self._reservation_transferred:
                self.gate.release()
                self.workers.release()

    def _start(self,owner,job_id):
        event = threading.Event()
        self._events[job_id] = event
        worker = threading.Thread(target=self._run,args=(owner,job_id,event),daemon=True,name='email-agent-job')
        try:
            worker.start()
        except BaseException:
            self._events.pop(job_id,None)
            with self.store._db() as db:
                db.execute("UPDATE jobs SET status='failed',error_code='worker_start_failed',updated=? WHERE id=? AND owner=? AND status='queued'",(time.time(),job_id,owner))
            raise
        self._reservation_transferred = True

    def _run(self,owner,job_id,event):
        try:
            if not self.store.claim(owner,job_id):
                return
            job = self.store.get(owner,job_id,private=True)
            if (job['checkpoint'] or {}).get('kind')=='completed_result':
                result = job['checkpoint']['result']
            else:
                result = self.runner(job,event,
                    lambda stage, **metrics:self.store.progress(owner,job_id,stage,**metrics),
                    lambda data:self.store.checkpoint(owner,job_id,data))
            metadata = (result or {}).get('metadata') or {}
            # Once a complete result is returned, its transcript/side effects
            # have already been committed by the runner. A late cancellation
            # cannot move that completed work back to a replayable checkpoint.
            complete = metadata.get('status') in AGENT_RUN_COMMITTABLE_STATES and metadata.get('completion_status','complete')=='complete'
            status = ('succeeded' if complete else 'cancelled' if event.is_set() else
                      'succeeded' if metadata.get('status','success') in AGENT_RUN_COMMITTABLE_STATES else 'incomplete')
            self.store.finish(owner,job_id,status,result=result)
        except Exception as exc:
            # Only known recovery codes may cross this boundary; never store arbitrary error text.
            from core.run_reference import reference_error_code
            code = reference_error_code(exc) or type(exc).__name__
            self.store.finish(owner,job_id,'cancelled' if event.is_set() else 'failed',error_code=code)
        finally:
            with self._lock:
                self._events.pop(job_id,None)
            self.gate.release()
            self.workers.release()

    def cancel(self,owner,job_id):
        with self._lock:
            result = self.store.cancel(owner,job_id)
            event = self._events.get(job_id)
            if event:
                event.set()
        return result

    def invalidate_session(self, owner, session_id):
        with self._lock:
            ids = self.store.invalidate_session(owner, session_id)
            for job_id in ids:
                event = self._events.get(job_id)
                if event is not None:
                    event.set()
        return ids

    def resume(self,owner,job_id):
        with self._lock:
            with self._reserve():
                self.store.resume(owner,job_id)
                self._start(owner,job_id)
        return self.store.get(owner,job_id)

    def stop(self):
        with self._lock:
            for event in self._events.values():
                event.set()

    def wait_idle(self,timeout=5):
        deadline = time.monotonic()+timeout
        while time.monotonic()<deadline:
            with self._lock:
                if not self._events:
                    return True
            time.sleep(.02)
        return False
