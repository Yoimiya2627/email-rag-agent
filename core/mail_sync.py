"""Account-scoped, read-only IMAP capture and local parsing.

Raw content is durably saved before a per-message SQLite commit. UID lists are
snapshots, not a high-water cursor: failed or interrupted work cannot skip mail.
No corpus/index/model API is imported or called by this module.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import time
from itertools import zip_longest
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from agents.runtime import current_run, remaining_timeout
from core.jobs import (
    SQLiteConnectionPool,
    _file_identity,
    _mark_schema_initialized,
    _schema_initialized,
)
from core.state_machines import IMAP_MESSAGE_MACHINE

_FLAG_SEEN = 1
_FLAG_FLAGGED = 2
_FLAG_DELETED = 4
_PROMOTED_MESSAGE_COLS = (
    ('email_id', 'TEXT'),
    ('subject', 'TEXT'),
    ('sender', 'TEXT'),
    ('date_str', 'TEXT'),
    ('date_jd', 'REAL'),
    ('attachment_count', 'INTEGER NOT NULL DEFAULT 0'),
    ('body_empty', 'INTEGER'),
    ('decode_suspect', 'INTEGER NOT NULL DEFAULT 0'),
    ('report_meta', 'TEXT'),
    ('flags_mask', 'INTEGER NOT NULL DEFAULT 0'),
)


def _flags_mask(flag_values) -> int:
    mask = 0
    for value in flag_values or ():
        if value == '\\Seen':
            mask |= _FLAG_SEEN
        elif value == '\\Flagged':
            mask |= _FLAG_FLAGGED
        elif value == '\\Deleted':
            mask |= _FLAG_DELETED
    return mask


def _extract_summary_fields(email_dict):
    if not email_dict:
        return None, None, None, None, 0, None, 0, None
    email_id = email_dict.get('id')
    subject = email_dict.get('subject')
    sender = email_dict.get('sender')
    date_str = email_dict.get('date')
    attachments = email_dict.get('attachments') or []
    attachment_count = len(attachments)
    body_empty = 0 if (email_dict.get('body') or '').strip() else 1
    quality = email_dict.get('decode_quality') or {}
    decode_suspect = 1 if (
        quality.get('status') == 'suspect'
        or any(isinstance(v, dict) and v.get('status') == 'suspect' for v in quality.values())
    ) else 0
    warnings = [str(w) for w in ((email_dict.get('source') or {}).get('warnings') or [])]
    att_meta = [
        [part.get('status', 'not_read'), part.get('reason') if part.get('status') != 'complete' else None]
        for part in attachments
    ]
    report_meta = (
        json.dumps({'w': warnings, 'a': att_meta}, ensure_ascii=False, separators=(',', ':'))
        if (warnings or att_meta) else None
    )
    return email_id, subject, sender, date_str, attachment_count, body_empty, decode_suspect, report_meta


class ImapSyncError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, prefix='.pending-') as out:
            pending = Path(out.name)
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def message_key(account_id, folder, validity, uid):
    return hashlib.sha256(json.dumps([account_id, folder, str(validity), int(uid)],
                                    ensure_ascii=False).encode()).hexdigest()


def normalized_flags(values):
    system = {value.casefold():value for value in ('\\Seen','\\Flagged','\\Deleted','\\Answered','\\Draft','\\Recent')}
    return sorted({system.get(value.casefold(),value) for value in values})


def isolated_parse(raw_path, locator, timeout=30):
    """A fresh, bounded child process keeps malformed parsers out of the API."""
    from core.parse_process import parser_process, ParserProcessError
    raw_path = Path(raw_path)
    with tempfile.TemporaryDirectory(dir=raw_path.parent, prefix='.parse-') as temp:
        folder = Path(temp)
        target, location = folder/'result.json', folder/'locator.json'
        location.write_text(json.dumps(locator), encoding='utf-8')
        try:
            with parser_process([sys.executable, '-m', 'core.mail_parse_worker', str(raw_path),
                                 str(target), str(location)], cwd=Path(__file__).resolve().parent.parent) as child:
                end = time.monotonic() + timeout
                while child.poll() is None:
                    remaining_timeout(1)
                    if time.monotonic() >= end:
                        raise ImapSyncError('parse_timeout')
                    time.sleep(.05)
                if child.returncode or not target.is_file():
                    raise ImapSyncError('parser_process_failed')
                if target.stat().st_size > 12_000_000:
                    raise ImapSyncError('parse_output_limit')
                result = json.loads(target.read_text(encoding='utf-8'))
                if result.get('error_code'):
                    raise ImapSyncError(result['error_code'])
                from models.schemas import Email
                return Email.model_validate(result['email'])
        except ParserProcessError:
            raise ImapSyncError('parser_process_failed') from None


class MailSyncStore:
    def __init__(self, root, account_id):
        self.root, self.account_id = Path(root), account_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'mail.sqlite3'
        self._pool = SQLiteConnectionPool(self.path, timeout=10.0, owner=self)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        ident = _file_identity(self._pool.path)
        cache_key = ('mail_sync_v2', str(self._pool.path), ident, self.account_id)
        if ident is not None and _schema_initialized(cache_key):
            return
        with self.db() as db:
            db.execute('CREATE TABLE IF NOT EXISTS binding (account_id TEXT PRIMARY KEY)')
            old = db.execute('SELECT account_id FROM binding').fetchall()
            if old and [r[0] for r in old] != [self.account_id]:
                raise ImapSyncError('account_binding_mismatch')
            db.execute('INSERT OR IGNORE INTO binding VALUES (?)', (self.account_id,))
            db.execute('''CREATE TABLE IF NOT EXISTS folders (
                name TEXT PRIMARY KEY, uidvalidity TEXT NOT NULL, remote_count INTEGER NOT NULL,
                scanned REAL NOT NULL)''')
            db.execute('''CREATE TABLE IF NOT EXISTS messages (
                key TEXT PRIMARY KEY, folder TEXT NOT NULL, uidvalidity TEXT NOT NULL, uid INTEGER NOT NULL,
                present INTEGER NOT NULL DEFAULT 1, status TEXT NOT NULL, raw_sha256 TEXT,
                email TEXT, error_code TEXT, parser_version TEXT, attempts INTEGER NOT NULL DEFAULT 1,
                updated REAL NOT NULL, flags TEXT NOT NULL DEFAULT '[]',
                email_id TEXT, subject TEXT, sender TEXT, date_str TEXT, date_jd REAL,
                attachment_count INTEGER NOT NULL DEFAULT 0, body_empty INTEGER,
                decode_suspect INTEGER NOT NULL DEFAULT 0, report_meta TEXT,
                flags_mask INTEGER NOT NULL DEFAULT 0)''')
            db.execute('CREATE INDEX IF NOT EXISTS message_folder ON messages(folder,uidvalidity,present,uid)')
            db.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            existing_cols = {row[1] for row in db.execute('PRAGMA table_info(messages)')}
            if 'flags' not in existing_cols:
                db.execute("ALTER TABLE messages ADD COLUMN flags TEXT NOT NULL DEFAULT '[]'")
                db.execute("UPDATE messages SET flags=COALESCE(json_extract(email,'$.labels'),'[]')")
                existing_cols.add('flags')
            added_promoted = False
            added_flags_mask = False
            for col_name, col_def in _PROMOTED_MESSAGE_COLS:
                if col_name not in existing_cols:
                    db.execute(f'ALTER TABLE messages ADD COLUMN {col_name} {col_def}')
                    added_promoted = True
                    if col_name == 'flags_mask':
                        added_flags_mask = True
            if added_promoted:
                backfill = []
                for row in db.execute('SELECT key, email, flags FROM messages WHERE email IS NOT NULL AND body_empty IS NULL'):
                    try:
                        email_dict = json.loads(row['email'])
                    except (TypeError, ValueError):
                        continue
                    summary = _extract_summary_fields(email_dict)
                    try:
                        flag_vals = json.loads(row['flags'] or '[]')
                    except (TypeError, ValueError):
                        flag_vals = []
                    backfill.append((*summary[:4], summary[3], *summary[4:], _flags_mask(flag_vals), row['key']))
                if backfill:
                    db.executemany(
                        '''UPDATE messages SET email_id=?, subject=?, sender=?, date_str=?,
                           date_jd=julianday(?), attachment_count=?, body_empty=?,
                           decode_suspect=?, report_meta=?, flags_mask=? WHERE key=?''',
                        backfill,
                    )
                if added_flags_mask:
                    mask_updates = []
                    for row in db.execute("SELECT key, flags FROM messages WHERE email IS NULL AND flags != '[]'"):
                        try:
                            flag_vals = json.loads(row['flags'] or '[]')
                        except (TypeError, ValueError):
                            flag_vals = []
                        mask_updates.append((_flags_mask(flag_vals), row['key']))
                    if mask_updates:
                        db.executemany('UPDATE messages SET flags_mask=? WHERE key=?', mask_updates)
            db.execute('CREATE INDEX IF NOT EXISTS message_browse ON messages(present, date_jd DESC, uid DESC, key)')
            db.execute('CREATE INDEX IF NOT EXISTS message_failures_browse ON messages(present, status, date_jd DESC, uid DESC, key)')
            db.execute('CREATE INDEX IF NOT EXISTS message_report_cover ON messages(present, status, body_empty, decode_suspect, flags, key)')
            db.execute('CREATE INDEX IF NOT EXISTS message_errors ON messages(present, error_code) WHERE error_code IS NOT NULL')
            db.execute('CREATE INDEX IF NOT EXISTS message_report_meta ON messages(present) WHERE report_meta IS NOT NULL')
            db.execute('CREATE INDEX IF NOT EXISTS message_unindexed_summary ON messages(present) WHERE email IS NOT NULL AND body_empty IS NULL')
            from core.mail_search import ensure
            ensure(db)
        ident = _file_identity(self._pool.path)
        if ident is not None:
            _mark_schema_initialized(('mail_sync_v2', str(self._pool.path), ident, self.account_id))

    def close(self) -> None:
        self._pool.close()

    @contextmanager
    def db(self):
        with self._pool.connection() as db:
            yield db

    @contextmanager
    def sync_lock(self):
        # Separate database: readers can browse mail while the sync lock is held.
        db = sqlite3.connect(self.root/'sync-lock.sqlite3', timeout=.1)
        try:
            try:
                db.execute('BEGIN IMMEDIATE')
            except sqlite3.OperationalError:
                raise ImapSyncError('account_sync_busy') from None
            yield
        finally:
            db.close()

    def snapshot(self, folder, validity, uids):
        from core.mail_search import update
        uid_set = set()
        for uid in uids:
            try:
                uid_set.add(int(uid))
            except (TypeError, ValueError):
                uid_set.add(uid)
        validity_str = str(validity)
        with self.db() as db:
            retiring_statuses: set[str] = set()
            restoring_statuses: set[str] = set()
            for row in db.execute('SELECT uidvalidity, uid, present, status FROM messages WHERE folder=?', (folder,)):
                in_snapshot = (str(row['uidvalidity']) == validity_str and row['uid'] in uid_set)
                if row['present'] and not in_snapshot:
                    retiring_statuses.add(row['status'])
                elif not row['present'] and in_snapshot:
                    restoring_statuses.add(row['status'])
            for prev_status in retiring_statuses:
                IMAP_MESSAGE_MACHINE.validate_transition(prev_status, 'archived', action='retire_missing')
            for target_status in restoring_statuses:
                IMAP_MESSAGE_MACHINE.validate_transition('archived', target_status, action='restore_present')
            previously_absent = {row['key']:json.loads(row['email']) for row in db.execute(
                "SELECT key,email FROM messages WHERE folder=? AND present=0 AND status='parsed'", (folder,))}
            db.execute('UPDATE messages SET present=0 WHERE folder=?', (folder,))
            db.executemany('UPDATE messages SET present=1 WHERE folder=? AND uidvalidity=? AND uid=?',
                           ((folder, validity, uid) for uid in uids))
            db.execute('INSERT OR REPLACE INTO folders VALUES (?,?,?,?)', (folder, validity, len(uids), time.time()))
            for row in db.execute('SELECT key FROM messages WHERE folder=? AND present=0', (folder,)):
                update(db, row['key'], None)
            for row in db.execute("SELECT key FROM messages WHERE folder=? AND present=1 AND status='parsed'", (folder,)):
                if row['key'] in previously_absent:
                    update(db, row['key'], previously_absent[row['key']])
            return {row['uid']: dict(row) for row in db.execute(
                'SELECT key,uid,status,parser_version,attempts,raw_sha256 FROM messages WHERE folder=? AND uidvalidity=? AND present=1',
                (folder, validity))}

    def reconcile_folders(self, available):
        """A successful LIST can retire a folder which no longer exists."""
        from core.mail_search import update
        with self.db() as db:
            missing = [row[0] for row in db.execute('SELECT name FROM folders') if row[0] not in available]
            for folder in missing:
                for row in db.execute('SELECT DISTINCT status FROM messages WHERE folder=? AND present=1', (folder,)):
                    IMAP_MESSAGE_MACHINE.validate_transition(row['status'], 'archived', action='retire_missing')
                for row in db.execute('SELECT key FROM messages WHERE folder=?', (folder,)):
                    update(db, row['key'], None)
                db.execute('UPDATE messages SET present=0 WHERE folder=?', (folder,))
                db.execute('UPDATE folders SET remote_count=0,scanned=? WHERE name=?', (time.time(),folder))

    def update_flags(self, folder, validity, flags):
        """Refresh local status without downloading or reparsing known bodies."""
        from core.mail_search import update
        changed = 0
        with self.db() as db:
            rows = db.execute('SELECT key,uid,flags,email FROM messages WHERE folder=? AND uidvalidity=?',
                              (folder,validity)).fetchall()
            for row in rows:
                if row['uid'] not in flags:
                    continue
                current = normalized_flags(flags[row['uid']])
                if current == sorted(set(json.loads(row['flags']))):
                    continue
                email = json.loads(row['email']) if row['email'] else None
                if email is not None:
                    email['labels'] = email['label_names'] = current
                db.execute('UPDATE messages SET flags=?,flags_mask=?,email=? WHERE key=?',
                           (json.dumps(current), _flags_mask(current), json.dumps(email, ensure_ascii=False) if email else None, row['key']))
                if email is not None and ('\\Deleted' in current) != ('\\Deleted' in json.loads(row['flags'])):
                    update(db, row['key'], None if '\\Deleted' in current else email)
                changed += 1
        return changed

    def remaining_eligible(self, folders, version, retry_failed=False):
        """Pending bodies within this run's scope, including limited retries."""
        total = 0
        with self.db() as db:
            for folder in folders:
                snapshot = db.execute('SELECT remote_count FROM folders WHERE name=?',(folder,)).fetchone()
                if snapshot is None:
                    continue
                known = db.execute('SELECT COUNT(*) FROM messages WHERE folder=? AND present=1',(folder,)).fetchone()[0]
                retry = db.execute("SELECT COUNT(*) FROM messages WHERE folder=? AND present=1 AND "
                                   "(parser_version!=? OR (status!='parsed' AND (attempts<3 OR ?)))",
                                   (folder,version,retry_failed)).fetchone()[0]
                total += max(0,snapshot['remote_count']-known) + retry
        return total

    def save(self, folder, validity, uid, *, raw=None, email=None, error_code=None, version='', flags=None,
             raw_sha256=None, raw_written=False):
        from core.mail_search import update
        if raw is not None:
            digest = raw_sha256 if (raw_written and isinstance(raw_sha256, str)) else (raw_sha256 or hashlib.sha256(raw).hexdigest())
            if not raw_written:
                location = self.raw_path(digest)
                if not location.exists() or location.stat().st_size != len(raw) or hashlib.sha256(location.read_bytes()).hexdigest() != digest:
                    atomic_write(location, raw)
        else:
            digest = None
        key = message_key(self.account_id, folder, validity, uid)
        email_dict = email.model_dump() if email is not None else None
        encoded = json.dumps(email_dict, ensure_ascii=False) if email_dict is not None else None
        flag_list = sorted(set(email.labels if email is not None else (flags or [])))
        encoded_flags = json.dumps(flag_list)
        flags_mask = _flags_mask(flag_list)
        email_id, subject, sender, date_str, attachment_count, body_empty, decode_suspect, report_meta = _extract_summary_fields(email_dict)
        target_status = 'parsed' if email is not None else 'failed'
        with self.db() as db:
            existing_row = db.execute('SELECT present, status FROM messages WHERE key=?', (key,)).fetchone()
            if existing_row is None:
                from_state = 'not_downloaded'
            elif not existing_row['present']:
                from_state = 'archived'
            else:
                from_state = existing_row['status']
            if target_status == 'parsed':
                action = 'reparse_new_version' if from_state == 'parsed' else 'fetch_and_parse_ok'
            else:
                action = 'fetch_or_parse_failed'
            IMAP_MESSAGE_MACHINE.validate_transition(from_state, target_status, action=action)
            db.execute('''INSERT INTO messages (
                    key,folder,uidvalidity,uid,present,status,raw_sha256,email,error_code,parser_version,updated,
                    flags,email_id,subject,sender,date_str,date_jd,attachment_count,body_empty,decode_suspect,report_meta,flags_mask)
                VALUES (?,?,?,?,1,?,?,?,?,?,?,?,?,?,?,?,julianday(?),?,?,?,?,?)
                ON CONFLICT(key) DO UPDATE SET present=1,status=excluded.status,
                raw_sha256=COALESCE(excluded.raw_sha256,messages.raw_sha256),email=excluded.email,
                error_code=excluded.error_code,parser_version=excluded.parser_version,
                attempts=messages.attempts+1,updated=excluded.updated,flags=excluded.flags,
                email_id=excluded.email_id,subject=excluded.subject,sender=excluded.sender,
                date_str=excluded.date_str,date_jd=excluded.date_jd,
                attachment_count=excluded.attachment_count,body_empty=excluded.body_empty,
                decode_suspect=excluded.decode_suspect,report_meta=excluded.report_meta,
                flags_mask=excluded.flags_mask''',
                (key, folder, validity, uid, target_status, digest,
                 encoded, error_code, version, time.time(), encoded_flags,
                 email_id, subject, sender, date_str, date_str,
                 attachment_count, body_empty, decode_suspect, report_meta, flags_mask))
            update(db, key, email)
        return key

    def raw_path(self, digest):
        import re
        if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
            raise KeyError('Raw source not found')
        return self.root/'raw'/f'{digest}.eml'

    def report(self):
        issues, attachments = Counter(), Counter()
        with self.db() as db:
            folders = [dict(row) for row in db.execute('SELECT * FROM folders ORDER BY name')]
            agg = db.execute('''SELECT
                COALESCE(SUM(CASE WHEN present=0 THEN 1 ELSE 0 END), 0) AS archived,
                COALESCE(SUM(CASE WHEN present=1 AND status='parsed' THEN 1 ELSE 0 END), 0) AS parsed,
                COALESCE(SUM(CASE WHEN present=1 AND status='failed' THEN 1 ELSE 0 END), 0) AS failed,
                COALESCE(SUM(CASE WHEN present=1 AND body_empty=0 THEN 1 ELSE 0 END), 0) AS body_nonempty,
                COALESCE(SUM(CASE WHEN present=1 AND body_empty=1 THEN 1 ELSE 0 END), 0) AS body_empty,
                COALESCE(SUM(CASE WHEN present=1 AND decode_suspect=1 THEN 1 ELSE 0 END), 0) AS decode_suspect
                FROM messages''').fetchone()
            archived = agg['archived']
            parsed_count = agg['parsed']
            failed_count = agg['failed']
            body_nonempty = agg['body_nonempty']
            body_empty = agg['body_empty']
            decode_suspect = agg['decode_suspect']
            for err_code, cnt in db.execute('SELECT error_code, COUNT(*) FROM messages WHERE present=1 AND error_code IS NOT NULL GROUP BY error_code'):
                issues[err_code] += cnt
            for (raw_meta,) in db.execute('SELECT report_meta FROM messages WHERE present=1 AND report_meta IS NOT NULL'):
                meta = json.loads(raw_meta)
                for warning in meta.get('w', ()):
                    issues['parse:' + warning] += 1
                for att_status, att_reason in meta.get('a', ()):
                    attachments[att_status] += 1
                    if att_status != 'complete' and att_reason:
                        issues['attachment:' + att_reason] += 1
            # Fallback only for rows inserted directly via SQL without promoted columns.
            for (raw_email,) in db.execute('SELECT email FROM messages WHERE present=1 AND email IS NOT NULL AND body_empty IS NULL'):
                email = json.loads(raw_email)
                if (email.get('body') or '').strip():
                    body_nonempty += 1
                else:
                    body_empty += 1
                quality = email.get('decode_quality') or {}
                if quality.get('status') == 'suspect' or any(isinstance(v, dict) and v.get('status') == 'suspect' for v in quality.values()):
                    decode_suspect += 1
                for warning in (email.get('source') or {}).get('warnings', []):
                    issues['parse:' + str(warning)] += 1
                for part in email.get('attachments', []):
                    attachments[part.get('status', 'not_read')] += 1
                    if part.get('status') != 'complete' and part.get('reason'):
                        issues['attachment:' + part['reason']] += 1
            row = db.execute("SELECT value FROM meta WHERE key='last_run'").fetchone()
            from core.mail_search import status
            search_status = status(db)
        remote = sum(row['remote_count'] for row in folders)
        return {'account_id': self.account_id, 'folders': folders, 'remote_snapshot_count': remote,
                'parsed': parsed_count, 'failed': failed_count,
                'not_downloaded': max(0, remote - parsed_count - failed_count),
                'body_nonempty': body_nonempty, 'body_empty': body_empty,
                'decode_suspect': decode_suspect, 'attachments': dict(attachments),
                'issues': dict(issues), 'historical_records': archived,
                'last_run': json.loads(row['value']) if row else None,
                'scope': 'selected_folder_snapshots', 'local_only': True, 'model_calls': 0,
                'local_search': search_status}

    def messages(self, *, offset=0, limit=25, failures_only=False):
        condition = "present=1" + (" AND status!='parsed'" if failures_only else '')
        with self.db() as db:
            total = db.execute(f'SELECT COUNT(*) FROM messages WHERE {condition}').fetchone()[0]
            has_unindexed = db.execute(
                f'SELECT 1 FROM messages WHERE {condition} AND email IS NOT NULL AND body_empty IS NULL LIMIT 1'
            ).fetchone() is not None
            if not has_unindexed:
                rows = db.execute(
                    f'''SELECT key,folder,uidvalidity,uid,present,status,raw_sha256,
                           error_code,parser_version,attempts,updated,flags,
                           email_id,subject,sender,date_str,attachment_count
                        FROM messages WHERE {condition}
                        ORDER BY date_jd DESC,uid DESC,key LIMIT ? OFFSET ?''',
                    (limit, offset),
                ).fetchall()
                items = []
                for row in rows:
                    flag_list = json.loads(row['flags'] or '[]')
                    items.append({
                        'key': row['key'],
                        'folder': row['folder'],
                        'uidvalidity': row['uidvalidity'],
                        'uid': row['uid'],
                        'present': row['present'],
                        'status': row['status'],
                        'raw_sha256': row['raw_sha256'],
                        'error_code': row['error_code'],
                        'parser_version': row['parser_version'],
                        'attempts': row['attempts'],
                        'updated': row['updated'],
                        'flags': flag_list,
                        'is_read': '\\Seen' in flag_list,
                        'is_starred': '\\Flagged' in flag_list,
                        'id': row['email_id'],
                        'subject': row['subject'],
                        'sender': row['sender'],
                        'date': row['date_str'],
                        'attachment_count': row['attachment_count'],
                    })
                return {'items': items, 'total': total, 'next_offset': offset + limit if offset + limit < total else None}
            rows = db.execute(
                f'''SELECT key,folder,uidvalidity,uid,present,status,raw_sha256,email,
                       error_code,parser_version,attempts,updated,flags
                    FROM messages WHERE {condition}
                    ORDER BY julianday(json_extract(email,'$.date')) DESC,uid DESC,key LIMIT ? OFFSET ?''',
                (limit, offset),
            ).fetchall()
        items = []
        for row in rows:
            value = dict(row)
            value['flags'] = json.loads(value.get('flags') or '[]')
            value['is_read'] = '\\Seen' in value['flags']
            value['is_starred'] = '\\Flagged' in value['flags']
            email = json.loads(value.pop('email') or '{}')
            value.update({k: email.get(k) for k in ('id', 'subject', 'sender', 'date')})
            value['attachment_count'] = len(email.get('attachments', []))
            items.append(value)
        return {'items': items, 'total': total, 'next_offset': offset + limit if offset + limit < total else None}

    def message(self, key):
        with self.db() as db:
            row = db.execute(
                '''SELECT key,folder,uidvalidity,uid,present,status,raw_sha256,email,
                          error_code,parser_version,attempts,updated,flags
                   FROM messages WHERE key=?''',
                (key,),
            ).fetchone()
        if row is None:
            raise KeyError('Message not found')
        result = dict(row)
        result['flags'] = json.loads(result.get('flags') or '[]')
        result['email'] = json.loads(result['email']) if result['email'] else None
        return result

    def search(self, query, **options):
        from core.mail_search import search
        with self.db() as db:
            return search(db,query,**options)


def sync_mailbox(provider, store, folders, *, max_messages=100, parser=None, parse_timeout=30, check_binding=None, retry_failed=False):
    from agents.imap_readonly import ImapReadError, ImapMessageMissing, ImapMessageTooLarge
    from core.imap_mime import MailParseError, parser_version
    if not folders or len(folders)>30 or len(set(folders)) != len(folders) or not 1 <= max_messages <= 2000:
        raise ValueError('invalid_sync_scope')
    version = parser_version()
    run = current_run()
    started, attempted, fetched, parsed, failures = time.time(), 0, 0, 0, 0
    flags_updated, excluded_deleted = 0, 0
    with store.sync_lock():
        if check_binding:
            check_binding()
        listed = provider.list_folders()
        available = {r['name'] for r in listed if r['selectable']}
        store.reconcile_folders({r['name'] for r in listed})
        if any(folder not in available for folder in folders):
            raise ImapSyncError('folder_not_available')
        with store.db() as db:
            cursor = db.execute("SELECT value FROM meta WHERE key='next_folder'").fetchone()
        start = folders.index(cursor['value']) if cursor and cursor['value'] in folders else 0
        ordered = folders[start:] + folders[:start]
        plans = {}
        for folder in ordered:
            remaining_timeout(30)
            selected = provider.select_folder(folder)
            validity = str(selected['uidvalidity'])
            uids = sorted(set(provider.list_uids()), reverse=True)
            flags = {uid:normalized_flags(value) for uid,value in provider.fetch_flags(uids).items()}
            missing = set(uids)-flags.keys()
            # Missing FETCH rows are valid only for UIDs actually expunged
            # during the scan; a partial server response cannot hide live mail.
            if missing and missing.intersection(provider.list_uids()):
                raise ImapReadError('incomplete_flags_snapshot')
            remaining_timeout(30)
            uids = [uid for uid in uids if uid in flags and '\\Deleted' not in flags[uid]]
            excluded_deleted += sum('\\Deleted' in value for value in flags.values())
            existing = store.snapshot(folder, validity, uids)
            flags_updated += store.update_flags(folder, validity, flags)
            candidates = [uid for uid in uids if uid not in existing]
            candidates += [uid for uid in uids if uid in existing and existing[uid]['parser_version']!=version]
            candidates += [uid for uid in uids if uid in existing and existing[uid]['parser_version']==version
                           and existing[uid]['status']!='parsed' and (retry_failed or existing[uid]['attempts']<3)]
            plans[folder] = (validity,candidates,flags)
        # Select the batch fairly, then group network reads to avoid selecting
        # another folder for every single message. Persist rotation across jobs.
        selected_work = {}
        work_count = 0
        next_folder = ordered[0]
        for row in zip_longest(*(plans[folder][1] for folder in ordered)):
            for index,uid in enumerate(row):
                if uid is None:
                    continue
                folder = ordered[index]
                selected_work.setdefault(folder,[]).append(uid)
                next_folder = ordered[(index+1)%len(ordered)]
                work_count += 1
                if work_count >= max_messages:
                    break
            if work_count >= max_messages:
                break
        for folder, candidates in selected_work.items():
            validity, _, flags = plans[folder]
            if str(provider.select_folder(folder)['uidvalidity']) != validity:
                raise ImapSyncError('mailbox_changed_during_sync')
            for uid in candidates:
                remaining_timeout(30)
                if check_binding:
                    check_binding()
                if run:
                    run.progress('imap_sync', attempted=attempted, parsed=parsed, failed=failures)
                attempted += 1
                raw = None
                digest = None
                raw_written = False
                try:
                    # Fetch again when retrying: metadata/raw version is bound to
                    # this selected UIDVALIDITY, never just a recycled UID.
                    value = provider.fetch_message(uid)
                    raw = value['raw']
                    digest = hashlib.sha256(raw).hexdigest()
                    location = store.raw_path(digest)
                    atomic_write(location, raw)
                    raw_written = True
                    fetched += 1
                    locator = dict(account_id=store.account_id, folder=folder, uidvalidity=validity,
                                   uid=uid, internal_date=value.get('internal_date',''), flags=normalized_flags(value.get('flags',[])))
                    email = parser(raw, **locator) if parser else isolated_parse(location, locator, parse_timeout)
                    email.source['transport'] = {
                        'reported_size':value.get('reported_size',value.get('size',len(raw))),
                        'received_size':len(raw),
                        'size_mismatch_verified':bool(value.get('size_mismatch',False)),
                    }
                    store.save(folder, validity, uid, raw=raw, email=email, version=version,
                               raw_sha256=digest, raw_written=raw_written)
                    parsed += 1
                except (ImapMessageMissing, ImapMessageTooLarge, MailParseError, ImapSyncError) as exc:
                    store.save(folder, validity, uid, raw=raw, error_code=exc.code, version=version,
                               flags=flags[uid], raw_sha256=digest, raw_written=raw_written)
                    failures += 1
                except ImapReadError as exc:
                    # A fully received but invalid message response is isolated.
                    # Socket/auth/session failures still stop this connection.
                    if exc.code not in {'unexpected_literal','invalid_fetch_response','unexpected_uid',
                                        'incomplete_fetch_metadata','invalid_message_size','invalid_fetch_metadata',
                                        'incomplete_message','message_changed_during_fetch'}:
                        raise
                    store.save(folder, validity, uid, error_code=exc.code, version=version,flags=flags[uid])
                    failures += 1
                if run:
                    run.checkpoint({'safe':True, 'kind':'imap_sync', 'account_id':store.account_id})
                    if run.progress_callback:
                        # Publish committed work even if cancellation arrived
                        # during it; the next operation still checks the context.
                        run.progress_callback('imap_sync', attempted=attempted, parsed=parsed, failed=failures)
        summary = {'started':started, 'finished':time.time(), 'folders':folders,
                   'attempted':attempted, 'fetched':fetched, 'parsed':parsed, 'failed':failures,
                   'flags_updated':flags_updated,'excluded_deleted':excluded_deleted}
        with store.db() as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES ('last_run',?)", (json.dumps(summary),))
            db.execute("INSERT OR REPLACE INTO meta VALUES ('next_folder',?)", (next_folder,))
        remaining = store.remaining_eligible(folders,version,retry_failed)
    report = store.report()
    if run and run.progress_callback:
        run.progress_callback('imap_complete', attempted=attempted, parsed=parsed, failed=failures)
    report['metadata'] = {'status':'success', 'completion_status':'complete', 'model_calls':0}
    report['remaining_eligible'] = remaining
    return report
