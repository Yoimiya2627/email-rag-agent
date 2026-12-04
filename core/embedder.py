from __future__ import annotations

import copy
import hashlib
import inspect
import json
import logging
import os
import re
import sqlite3
import tempfile
import threading
import uuid
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    import chromadb
    from sentence_transformers import SentenceTransformer

from core.filters import FilterSpec, FilterCoverageError
from core import gpu_runtime
from core import index_manifest as manifests
from core.index_metrics import measure_stage, index_operation, set_outcome, add_count
from core.storage_paths import validate_chroma_path
import config.settings as cfg

logger = logging.getLogger(__name__)

_model: Optional[SentenceTransformer] = None
_client: Optional[chromadb.PersistentClient] = None
_collection = None
_model_key = None
_model_identity = None
_resolved_commit_hash: Optional[str] = None
_resolved_commit_identity = None
_client_key = None
_collection_key = None
_model_lock = threading.Lock()
_client_lock = threading.Lock()
_collection_lock = threading.Lock()
_snapshot = ContextVar("email_index_snapshot", default=None)

_SIDECAR_SCHEMA_VERSION = "1"
_SIDECAR_TOKENIZER_VERSION = "unigram-v1"
_LEXICAL_TOKEN_RE = re.compile(r"[一-鿿]|[a-zA-Z0-9]+")
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)

_query_embed_lock = threading.Lock()
_query_embed_cache: OrderedDict[tuple, list[float]] = OrderedDict()

_sidecar_build_lock = threading.Lock()
_sidecar_meta_lock = threading.Lock()
_verified_sidecars: OrderedDict[tuple[str, int, int], tuple[str, int, int]] = OrderedDict()
_metadata_rows_cache: OrderedDict[tuple[str, int, int, int], tuple[dict, ...]] = OrderedDict()
_DST_DAY_CACHE: dict[tuple[str, str], bool] = {}


def tokenize_lexical(text: str) -> List[str]:
    """Unigram CJK + ASCII word/number tokenizer shared by FTS5 and BM25."""
    return _LEXICAL_TOKEN_RE.findall(text.lower())


def clear_query_embedding_cache() -> None:
    """Clear bounded LRU query-embedding cache."""
    with _query_embed_lock:
        _query_embed_cache.clear()


def invalidate_sidecar_caches() -> None:
    """Invalidate in-process sidecar verification, metadata, and stats caches."""
    with _sidecar_meta_lock:
        _verified_sidecars.clear()
        _metadata_rows_cache.clear()
    try:
        from core.evidence_pages import clear_scoped_stats_cache
        clear_scoped_stats_cache()
    except ImportError:
        pass


class _SidecarMetadataRows(list):
    """Real Python list of metadata rows tagged with immutable sidecar provenance."""

    def __init__(self, items, *, sidecar_info: tuple):
        super().__init__(items)
        self._sidecar_info = sidecar_info
        self._expected_len = len(self)

    def _is_unmodified(self) -> bool:
        return len(self) == self._expected_len


def _dt_to_utc_us(dt: datetime) -> int:
    delta = dt.astimezone(timezone.utc) - _EPOCH_UTC
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def _parse_sidecar_date(raw_date) -> tuple[str, int, int, int | None, int | None, str | None]:
    """Parse metadata['date'] without flattening naive dates to static UTC epochs."""
    if not isinstance(raw_date, str) or not raw_date:
        return ("", 0, 0, None, None, None)
    try:
        dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return (raw_date, 1, 0, None, None, dt.isoformat(timespec="microseconds"))
        utc_us = _dt_to_utc_us(dt)
        return (raw_date, 1, 1, utc_us // 1000, utc_us, None)
    except (ValueError, TypeError, AttributeError, OverflowError):
        return (raw_date, 0, 0, None, None, None)


def _parse_sidecar_labels(meta: dict) -> list[str]:
    """Extract normalized labels with exact FilterSpec.matches() parity."""
    actual = meta.get("labels", [])
    try:
        actual = json.loads(actual) if isinstance(actual, str) else actual
        names = meta.get("label_names", [])
        names = json.loads(names) if isinstance(names, str) else names
        if isinstance(actual, list) and isinstance(names, list):
            actual = actual + names
    except (ValueError, TypeError):
        return []
    if not isinstance(actual, list):
        return []
    return sorted({item.strip().lower() for item in actual if isinstance(item, str)})


def _sidecar_sender_lower(meta: dict) -> str:
    return " ".join(
        value for value in (meta.get("sender", ""), meta.get("sender_name", ""))
        if isinstance(value, str)
    ).lower()


def _zoneinfo_day_has_transition(tz: ZoneInfo, day_str: str) -> bool:
    key = (tz.key, day_str)
    cached = _DST_DAY_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        day_start = datetime.fromisoformat(day_str)
        probes = (
            day_start - timedelta(hours=2),
            day_start + timedelta(hours=12),
            day_start + timedelta(hours=26),
        )
        offsets = {
            point.replace(tzinfo=tz, fold=fold).utcoffset()
            for point in probes
            for fold in (0, 1)
        }
        has_transition = len(offsets) > 1
    except (ValueError, OverflowError):
        has_transition = True
    if len(_DST_DAY_CACHE) < 8192:
        _DST_DAY_CACHE[key] = has_transition
    return has_transition


def _verify_naive_local_datetime(naive_iso: str, tz) -> datetime:
    dt = datetime.fromisoformat(naive_iso)
    first = dt.replace(tzinfo=tz, fold=0)
    second = dt.replace(tzinfo=tz, fold=1)
    if (first.utcoffset() != second.utcoffset() or
            first.astimezone(timezone.utc).astimezone(tz).replace(tzinfo=None) != dt):
        raise FilterCoverageError(
            "Index contains an ambiguous or nonexistent local date; normalize its timezone before filtering"
        )
    return dt.replace(tzinfo=tz)


class SidecarBuilder:
    """Atomic streaming SQLite metadata + unigram-OR FTS5 sidecar builder."""

    def __init__(self, target_path: Path, generation: str, collection_name: str):
        self.target_path = Path(target_path)
        self.generation = generation
        self.collection_name = collection_name
        self.target_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=self.target_path.parent,
            prefix=f".sidecar-{generation[:12]}-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            self.temp_path = Path(handle.name)
        self.conn: sqlite3.Connection | None = sqlite3.connect(str(self.temp_path), timeout=60)
        self.chunk_count = 0
        self.character_count = 0
        self._email_ids: set[str] = set()
        self._next_rowid = 1
        self._closed = False
        try:
            self.conn.execute("PRAGMA journal_mode=DELETE")
            self.conn.execute("PRAGMA synchronous=OFF")
            self.conn.execute("PRAGMA temp_store=MEMORY")
            self.conn.execute("PRAGMA cache_size=-16384")
            self.conn.execute(
                "CREATE TABLE sidecar_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            self.conn.execute(
                """CREATE TABLE chunks (
                    rowid INTEGER PRIMARY KEY,
                    chunk_id TEXT UNIQUE NOT NULL,
                    email_id TEXT NOT NULL,
                    chunk_index INTEGER,
                    thread_id TEXT NOT NULL DEFAULT '',
                    sender_lower TEXT NOT NULL DEFAULT '',
                    date_raw TEXT NOT NULL DEFAULT '',
                    date_valid INTEGER NOT NULL DEFAULT 0,
                    date_has_tz INTEGER NOT NULL DEFAULT 0,
                    date_utc_ms INTEGER,
                    date_utc_us INTEGER,
                    date_naive_iso TEXT,
                    source_start INTEGER,
                    source_end INTEGER,
                    source_sha256 TEXT,
                    content_len INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL,
                    content TEXT NOT NULL
                )"""
            )
            self.conn.execute(
                """CREATE TABLE chunk_labels (
                    chunk_rowid INTEGER NOT NULL,
                    chunk_id TEXT NOT NULL,
                    label_lower TEXT NOT NULL,
                    PRIMARY KEY (label_lower, chunk_rowid)
                ) WITHOUT ROWID"""
            )
            self.conn.execute(
                """CREATE VIRTUAL TABLE chunks_fts USING fts5(
                    tokens,
                    content='',
                    tokenize='unicode61 remove_diacritics 0'
                )"""
            )
        except BaseException:
            self.abort()
            raise

    def add_batch(self, ids, docs, metas) -> None:
        if self.conn is None:
            raise RuntimeError("SidecarBuilder is already closed")
        chunk_rows = []
        label_rows = []
        fts_rows = []
        for cid, doc, meta in zip(ids, docs, metas):
            meta = meta if isinstance(meta, dict) else {}
            doc_str = doc if isinstance(doc, str) else ""
            rowid = self._next_rowid
            self._next_rowid += 1
            raw_eid = meta.get("email_id")
            email_id = raw_eid if isinstance(raw_eid, str) else ""
            if email_id:
                self._email_ids.add(email_id)
            raw_cidx = meta.get("chunk_index")
            chunk_index = raw_cidx if type(raw_cidx) is int else None
            raw_thread = meta.get("thread_id")
            thread_id = raw_thread if isinstance(raw_thread, str) else ""
            sender_lower = _sidecar_sender_lower(meta)
            date_raw, date_valid, date_has_tz, date_utc_ms, date_utc_us, date_naive_iso = _parse_sidecar_date(
                meta.get("date", "")
            )
            raw_start = meta.get("source_start")
            raw_end = meta.get("source_end")
            source_start = raw_start if type(raw_start) is int else None
            source_end = raw_end if type(raw_end) is int else None
            raw_sha = meta.get("source_sha256")
            source_sha256 = raw_sha if isinstance(raw_sha, str) else None
            meta_json = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
            chunk_rows.append((
                rowid,
                cid,
                email_id,
                chunk_index,
                thread_id,
                sender_lower,
                date_raw,
                date_valid,
                date_has_tz,
                date_utc_ms,
                date_utc_us,
                date_naive_iso,
                source_start,
                source_end,
                source_sha256,
                len(doc_str),
                meta_json,
                doc_str,
            ))
            for lbl in _parse_sidecar_labels(meta):
                label_rows.append((rowid, cid, lbl))
            tokens = " ".join(tokenize_lexical(doc_str))
            if tokens:
                fts_rows.append((rowid, tokens))
            self.chunk_count += 1
            self.character_count += len(doc_str)
        if chunk_rows:
            self.conn.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                chunk_rows,
            )
        if label_rows:
            self.conn.executemany("INSERT INTO chunk_labels VALUES (?,?,?)", label_rows)
        if fts_rows:
            self.conn.executemany("INSERT INTO chunks_fts(rowid, tokens) VALUES (?,?)", fts_rows)

    def finalize(self) -> Path:
        if self.conn is None:
            return self.target_path
        try:
            self.conn.execute("CREATE INDEX idx_chunks_email_chunk ON chunks(email_id, chunk_index)")
            self.conn.execute("CREATE INDEX idx_chunks_thread_id ON chunks(thread_id)")
            self.conn.execute("CREATE INDEX idx_chunks_date_tz_utc ON chunks(date_valid, date_has_tz, date_utc_us)")
            self.conn.execute("CREATE INDEX idx_chunks_date_naive ON chunks(date_valid, date_has_tz, date_naive_iso)")
            self.conn.execute("CREATE INDEX idx_chunk_labels_chunk_id ON chunk_labels(chunk_id)")
            self.conn.executemany(
                "INSERT INTO sidecar_meta VALUES (?,?)",
                [
                    ("schema_version", _SIDECAR_SCHEMA_VERSION),
                    ("tokenizer_version", _SIDECAR_TOKENIZER_VERSION),
                    ("generation", self.generation),
                    ("collection", self.collection_name),
                    ("chunk_count", str(self.chunk_count)),
                    ("email_count", str(len(self._email_ids))),
                    ("character_count", str(self.character_count)),
                ],
            )
            self.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
            self.conn.commit()
            self.conn.close()
            self.conn = None
            self._closed = True
            with self.temp_path.open("r+b") as fh:
                os.fsync(fh.fileno())
            try:
                os.replace(self.temp_path, self.target_path)
            except OSError:
                if self.target_path.exists() and _validate_sidecar_file(
                    self.target_path, self.generation, expected_count=self.chunk_count
                ):
                    self.temp_path.unlink(missing_ok=True)
                    return self.target_path
                raise
            return self.target_path
        except BaseException:
            self.abort()
            raise

    def abort(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except sqlite3.Error:
                pass
            self.conn = None
        self._closed = True
        self.temp_path.unlink(missing_ok=True)


@contextmanager
def _open_sidecar(path: Path):
    """Open an immutable read-only sidecar connection and close immediately on exit."""
    uri = Path(os.path.abspath(path)).as_uri() + "?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True, timeout=30)
    try:
        yield conn
    finally:
        conn.close()


def _validate_sidecar_file(path: Path, generation: str, expected_count: int | None = None) -> tuple[str, int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    cache_key = (str(path), st.st_mtime_ns, st.st_size)
    with _sidecar_meta_lock:
        cached = _verified_sidecars.get(cache_key)
        if cached is not None:
            _verified_sidecars.move_to_end(cache_key)
            if cached[0] == generation and (expected_count is None or cached[1] == expected_count):
                return cached
            return None
    try:
        with _open_sidecar(path) as conn:
            meta = dict(conn.execute("SELECT key, value FROM sidecar_meta").fetchall())
    except sqlite3.Error:
        return None
    if (meta.get("schema_version") != _SIDECAR_SCHEMA_VERSION
            or meta.get("tokenizer_version") != _SIDECAR_TOKENIZER_VERSION
            or meta.get("generation") != generation):
        return None
    try:
        chunk_count = int(meta["chunk_count"])
        char_count = int(meta.get("character_count", "0"))
    except (KeyError, ValueError):
        return None
    info = (generation, chunk_count, char_count)
    with _sidecar_meta_lock:
        _verified_sidecars[cache_key] = info
        _verified_sidecars.move_to_end(cache_key)
        while len(_verified_sidecars) > 32:
            _verified_sidecars.popitem(last=False)
    if expected_count is not None and chunk_count != expected_count:
        return None
    return info


def _ensure_sidecar(manifest: dict | None, collection, expected_count: int | None = None) -> Path | None:
    """Return the validated sidecar path for a published generation, lazy-building if missing."""
    if manifest is None:
        return None
    generation = manifest.get("generation")
    collection_name = manifest.get("collection")
    if not isinstance(generation, str) or not isinstance(collection_name, str):
        return None
    try:
        target = manifests.sidecar_path(generation)
    except ValueError:
        return None
    if expected_count is None:
        expected_count = collection.count()
    manifest_count = manifest.get("chunk_count")
    if manifest_count is not None and expected_count != manifest_count:
        return None
    if _validate_sidecar_file(target, generation, expected_count=expected_count) is not None:
        return target
    with _sidecar_build_lock:
        if _validate_sidecar_file(target, generation, expected_count=expected_count) is not None:
            return target
        builder = SidecarBuilder(target, generation, collection_name)
        try:
            offset = 0
            while offset < expected_count:
                from agents.runtime import remaining_timeout
                remaining_timeout(getattr(cfg, "LLM_TIMEOUT", 60))
                page = collection.get(
                    include=["documents", "metadatas"],
                    limit=min(512, expected_count - offset),
                    offset=offset,
                )
                ids = page.get("ids") or []
                docs = page.get("documents") or []
                metas = page.get("metadatas") or []
                if not ids or len(ids) != len(docs) or len(ids) != len(metas):
                    builder.abort()
                    return None
                builder.add_batch(ids, docs, metas)
                offset += len(ids)
            if builder.chunk_count != expected_count:
                builder.abort()
                return None
            builder.finalize()
        except BaseException:
            builder.abort()
            raise
    if _validate_sidecar_file(target, generation, expected_count=expected_count) is not None:
        return target
    return None


def _check_sidecar_naive_dst(conn: sqlite3.Connection, base_clauses: list[str], base_params: list, tz) -> None:
    """Enforce exact FilterSpec.matches() fail-closed DST semantics for naive dates."""
    if isinstance(tz, timezone):
        return
    where_parts = [*base_clauses, "c.date_valid = 1", "c.date_has_tz = 0"]
    where_sql = " AND ".join(where_parts)
    if isinstance(tz, ZoneInfo):
        day_rows = conn.execute(
            f"SELECT DISTINCT substr(c.date_naive_iso, 1, 10) FROM chunks c WHERE {where_sql}",
            base_params,
        ).fetchall()
        for (day_str,) in day_rows:
            if not day_str or not _zoneinfo_day_has_transition(tz, day_str):
                continue
            day_start = day_str + "T00:00:00.000000"
            next_day = (datetime.fromisoformat(day_str) + timedelta(days=1)).date().isoformat() + "T00:00:00.000000"
            naive_rows = conn.execute(
                f"SELECT DISTINCT c.date_naive_iso FROM chunks c WHERE {where_sql} AND c.date_naive_iso >= ? AND c.date_naive_iso < ?",
                [*base_params, day_start, next_day],
            ).fetchall()
            for (naive_iso,) in naive_rows:
                _verify_naive_local_datetime(naive_iso, tz)
    else:
        naive_rows = conn.execute(
            f"SELECT DISTINCT c.date_naive_iso FROM chunks c WHERE {where_sql}",
            base_params,
        ).fetchall()
        for (naive_iso,) in naive_rows:
            _verify_naive_local_datetime(naive_iso, tz)


def _build_sidecar_filter_sql(
    scope: FilterSpec,
    *,
    email_ids: list[str] | None = None,
) -> tuple[list[str], list, list[str], list, bool]:
    base_clauses: list[str] = []
    base_params: list = []
    if email_ids is not None:
        unique_eids = sorted(set(email_ids))
        placeholders = ",".join("?" for _ in unique_eids)
        base_clauses.append(f"c.email_id IN ({placeholders})")
        base_params.extend(unique_eids)
    if scope.sender:
        terms = scope.sender_terms
        if len(terms) == 1:
            base_clauses.append("INSTR(c.sender_lower, ?) > 0")
            base_params.append(terms[0])
        else:
            or_clause = " OR ".join("INSTR(c.sender_lower, ?) > 0" for _ in terms)
            base_clauses.append(f"({or_clause})")
            base_params.extend(terms)
    for lbl in sorted(scope.labels):
        base_clauses.append(
            "EXISTS (SELECT 1 FROM chunk_labels cl WHERE cl.chunk_rowid = c.rowid AND cl.label_lower = ?)"
        )
        base_params.append(lbl)
    full_clauses = list(base_clauses)
    full_params = list(base_params)
    needs_boundary_verify = False
    if scope.start is not None:
        tz = scope.start.tzinfo
        start_us = _dt_to_utc_us(scope.start)
        end_us = _dt_to_utc_us(scope.end)
        start_local = scope.start.astimezone(tz).replace(tzinfo=None)
        end_local = scope.end.astimezone(tz).replace(tzinfo=None)
        if not isinstance(tz, timezone):
            if (not isinstance(tz, ZoneInfo)
                    or _zoneinfo_day_has_transition(tz, start_local.date().isoformat())
                    or _zoneinfo_day_has_transition(tz, end_local.date().isoformat())):
                needs_boundary_verify = True
        if needs_boundary_verify:
            sql_start_iso = (start_local - timedelta(days=1)).isoformat(timespec="microseconds")
            sql_end_iso = (end_local + timedelta(days=1)).isoformat(timespec="microseconds")
        else:
            sql_start_iso = start_local.isoformat(timespec="microseconds")
            sql_end_iso = end_local.isoformat(timespec="microseconds")
        full_clauses.append(
            "c.date_valid = 1 AND ("
            "(c.date_has_tz = 1 AND c.date_utc_us >= ? AND c.date_utc_us < ?) OR "
            "(c.date_has_tz = 0 AND c.date_naive_iso >= ? AND c.date_naive_iso < ?)"
            ")"
        )
        full_params.extend([start_us, end_us, sql_start_iso, sql_end_iso])
    return base_clauses, base_params, full_clauses, full_params, needs_boundary_verify


def _naive_row_in_scope(scope: FilterSpec, naive_iso: str) -> bool:
    dt = datetime.fromisoformat(naive_iso).replace(tzinfo=scope.start.tzinfo)
    return scope.start <= dt < scope.end


def _sidecar_matching_ids(
    sidecar_path: Path,
    scope: FilterSpec,
    *,
    total_count: int,
    max_chunks: int | None = None,
    max_characters: int | None = None,
) -> list[str]:
    limit = int(getattr(cfg, "FILTER_METADATA_SCAN_LIMIT", 100_000))
    page_size = int(getattr(cfg, "FILTER_METADATA_PAGE_SIZE", 500))
    if limit < 1 or page_size < 1:
        raise ValueError("filter metadata budgets must be positive")
    if total_count > limit:
        raise FilterCoverageError(
            "Filter scope exceeds the metadata scan budget; narrow the indexed corpus or increase FILTER_METADATA_SCAN_LIMIT"
        )
    base_clauses, base_params, full_clauses, full_params, needs_boundary_verify = _build_sidecar_filter_sql(scope)
    where_sql = " AND ".join(full_clauses) if full_clauses else "1=1"
    matching_ids: list[str] = []
    characters = 0
    with _open_sidecar(sidecar_path) as conn:
        if scope.start is not None:
            _check_sidecar_naive_dst(conn, base_clauses, base_params, scope.start.tzinfo)
        cursor = conn.execute(
            f"SELECT c.chunk_id, c.email_id, c.chunk_index, c.source_start, c.source_end, c.date_has_tz, c.date_naive_iso "
            f"FROM chunks c WHERE {where_sql} ORDER BY c.rowid ASC",
            full_params,
        )
        for cid, email_id, chunk_index, source_start, source_end, date_has_tz, date_naive_iso in cursor:
            if needs_boundary_verify and date_has_tz == 0:
                if not _naive_row_in_scope(scope, date_naive_iso):
                    continue
            if not email_id or chunk_index is None:
                raise FilterCoverageError("Matching index metadata lacks stable chunk keys; reindex before filtered search")
            if max_chunks is not None and len(matching_ids) >= max_chunks:
                raise FilterCoverageError(
                    "Filtered lexical scope exceeds its chunk budget; narrow the filter or increase FILTER_LEXICAL_MAX_CHUNKS"
                )
            if max_characters is not None:
                if source_start is None or source_end is None or not 0 <= source_start < source_end:
                    raise FilterCoverageError("Matching index lacks chunk length metadata; reindex before bounded lexical search")
                characters += source_end - source_start
                if characters > max_characters:
                    raise FilterCoverageError(
                        "Filtered lexical scope exceeds its character budget; narrow the filter or increase FILTER_LEXICAL_CHAR_LIMIT"
                    )
            matching_ids.append(cid)
    return matching_ids


def _balanced_or_fts_query(tokens: list[str]) -> str:
    """Build a balanced binary OR expression so arbitrarily long queries never overflow SQLite depth."""
    if len(tokens) == 1:
        return f'"{tokens[0]}"'
    mid = len(tokens) // 2
    left = _balanced_or_fts_query(tokens[:mid])
    right = _balanced_or_fts_query(tokens[mid:])
    return f"({left} OR {right})"


def _method_supports_param(obj, method_name: str, param: str) -> bool:
    fn = getattr(obj, method_name, None)
    if fn is None:
        return False
    wrapped = getattr(fn, "_mock_wraps", None)
    if wrapped is not None:
        fn = wrapped
    try:
        if param in inspect.signature(fn).parameters:
            return True
    except (TypeError, ValueError):
        pass
    cls_fn = getattr(type(obj), method_name, None)
    if cls_fn is not None and cls_fn is not fn:
        try:
            return param in inspect.signature(cls_fn).parameters
        except (TypeError, ValueError):
            return False
    return False


def _collection_supports_query_ids(collection) -> bool:
    return _method_supports_param(collection, "query", "ids")


def _collection_supports_get_ids(collection) -> bool:
    return _method_supports_param(collection, "get", "ids")


def _sidecar_scoped_stats_query(
    sidecar_path: Path,
    spec: FilterSpec,
    *,
    email_ids: list[str] | None = None,
) -> tuple[int, list[str], dict[str, dict]]:
    """Query indexed sidecar for scoped email statistics with exact FilterSpec parity."""
    base_clauses, base_params, full_clauses, full_params, needs_boundary_verify = _build_sidecar_filter_sql(
        spec, email_ids=email_ids
    )
    where_sql = " AND ".join(["c.email_id != ''", *full_clauses])
    with _open_sidecar(sidecar_path) as conn:
        indexed_email_total = conn.execute(
            "SELECT COUNT(DISTINCT email_id) FROM chunks WHERE email_id != ''"
        ).fetchone()[0]
        missing: list[str] = []
        if email_ids is not None:
            unique_eids = sorted(set(email_ids))
            placeholders = ",".join("?" for _ in unique_eids)
            present = {
                row[0]
                for row in conn.execute(
                    f"SELECT DISTINCT email_id FROM chunks WHERE email_id IN ({placeholders})",
                    unique_eids,
                ).fetchall()
            }
            missing = sorted(set(unique_eids) - present)
        if spec.start is not None:
            dst_base = ["c.email_id != ''", *base_clauses]
            _check_sidecar_naive_dst(conn, dst_base, base_params, spec.start.tzinfo)
        selected: dict[str, dict] = {}
        if not needs_boundary_verify:
            rows = conn.execute(
                f"SELECT c.email_id, c.metadata_json FROM chunks c "
                f"WHERE c.rowid IN (SELECT MIN(c.rowid) FROM chunks c WHERE {where_sql} GROUP BY c.email_id) "
                f"ORDER BY c.rowid ASC",
                full_params,
            ).fetchall()
            for eid, meta_json in rows:
                selected[eid] = json.loads(meta_json)
        else:
            cursor = conn.execute(
                f"SELECT c.email_id, c.metadata_json, c.date_has_tz, c.date_naive_iso "
                f"FROM chunks c WHERE {where_sql} ORDER BY c.rowid ASC",
                full_params,
            )
            for eid, meta_json, date_has_tz, date_naive_iso in cursor:
                if eid in selected:
                    continue
                if date_has_tz == 0 and not _naive_row_in_scope(spec, date_naive_iso):
                    continue
                selected[eid] = json.loads(meta_json)
    return indexed_email_total, missing, selected


def _encoding_options() -> tuple[int, int]:
    batch_size = getattr(cfg, "EMBEDDING_BATCH_SIZE", 32)
    cpu_threads = getattr(cfg, "EMBEDDING_CPU_THREADS", 0)
    if type(batch_size) is not int or not 1 <= batch_size <= 512:
        raise ValueError("EMBEDDING_BATCH_SIZE must be an integer between 1 and 512")
    if type(cpu_threads) is not int or cpu_threads < 0:
        raise ValueError("EMBEDDING_CPU_THREADS must be a nonnegative integer (0 uses runtime defaults)")
    return batch_size, cpu_threads


def _extract_commit_hash(model) -> Optional[str]:
    if model is None:
        return None
    try:
        first = model[0]
        for attr in ("auto_model", "model"):
            inner = getattr(first, attr, None)
            config = getattr(inner, "config", None)
            value = getattr(config, "_commit_hash", None)
            if isinstance(value, str) and value:
                return value
    except (AttributeError, IndexError, KeyError, TypeError):
        pass
    return None


def _construct_sentence_transformer(
    st_cls,
    model_name: str,
    *,
    device: str,
    revision: str | None,
    model_kwargs: dict | None = None,
):
    options = {"revision": revision} if revision else {}
    if model_kwargs:
        options["model_kwargs"] = model_kwargs
    try:
        supports_local = "local_files_only" in inspect.signature(st_cls).parameters
    except (TypeError, ValueError):
        supports_local = False

    def _instantiate(local_only: bool | None):
        call_opts = dict(options)
        if local_only is not None:
            call_opts["local_files_only"] = local_only
        try:
            return st_cls(model_name, device=device, **call_opts)
        except TypeError:
            if "model_kwargs" not in call_opts:
                raise
            call_opts.pop("model_kwargs", None)
            return st_cls(model_name, device=device, **call_opts)

    if supports_local:
        try:
            return _instantiate(True)
        except OSError:
            if os.getenv("HF_HUB_OFFLINE") == "1" or os.getenv("TRANSFORMERS_OFFLINE") == "1":
                raise
            logger.info("Embedding model missing from local cache; retrying online load")
            return _instantiate(None)
    return _instantiate(None)


def _default_embed_device_and_dtype() -> tuple[str, str]:
    raw_device = str(getattr(cfg, "EMBEDDING_DEVICE", "cpu") or "cpu").strip().lower()
    raw_dtype = getattr(cfg, "EMBEDDING_DTYPE", "auto")
    if raw_device == "auto":
        reranker_enabled = bool(getattr(cfg, "ENABLE_RERANKER", False))
        ce_device = str(getattr(cfg, "CROSS_ENCODER_DEVICE", raw_device) or "cpu").strip().lower()
        if reranker_enabled and ce_device != "cpu":
            return ("cpu", "float32")
    req_vram = (
        None
        if gpu_runtime.gpu_coordinator.is_resident_on_gpu("embedder")
        else gpu_runtime.required_vram_mb("embedder")
    )
    return gpu_runtime.resolve_device_and_dtype(
        raw_device,
        raw_dtype,
        role="embedder",
        require_vram_mb=req_vram,
    )


def _get_model(*, target_device: str | None = None, target_dtype: str | None = None) -> SentenceTransformer:
    global _model, _model_key, _model_identity, _resolved_commit_hash, _resolved_commit_identity
    _, cpu_threads = _encoding_options()
    revision = getattr(cfg, "EMBEDDING_MODEL_REVISION", None) or None
    if target_device is None:
        resolved_device, resolved_dtype = _default_embed_device_and_dtype()
    else:
        resolved_device, resolved_dtype = gpu_runtime.resolve_device_and_dtype(
            target_device,
            target_dtype if target_dtype is not None else getattr(cfg, "EMBEDDING_DTYPE", "auto"),
            role="embedder",
            require_vram_mb=None,
        )
    identity = (cfg.EMBEDDING_MODEL, revision, cpu_threads)
    key = (cfg.EMBEDDING_MODEL, resolved_device, revision, cpu_threads, resolved_dtype)
    with _model_lock:
        reuse_in_memory = (
            _model is not None
            and _model_identity == identity
            and gpu_runtime.is_torch_model(_model)
        )
        need_load = (
            _model is None
            or (
                _model_key is not None
                and _model_key != key
                and not reuse_in_memory
            )
        )
        if need_load:
            with measure_stage("model_load"):
                if cpu_threads:
                    # PyTorch's intra-op setting is process-wide. Set it only
                    # during initialization, never on every embedding request.
                    import torch
                    torch.set_num_threads(cpu_threads)
                from sentence_transformers import SentenceTransformer
                logger.info(
                    "Loading embedding model (device=%s, dtype=%s)",
                    resolved_device,
                    resolved_dtype,
                )
                model_kwargs = None
                if resolved_device != "cpu" and resolved_dtype != "float32":
                    torch_dtype = gpu_runtime.resolve_torch_dtype(resolved_dtype)
                    if torch_dtype is not None:
                        model_kwargs = {"torch_dtype": torch_dtype}
                _model = _construct_sentence_transformer(
                    SentenceTransformer,
                    cfg.EMBEDDING_MODEL,
                    device=resolved_device,
                    revision=revision,
                    model_kwargs=model_kwargs,
                )
            _model_identity = identity
            commit = _extract_commit_hash(_model)
            _resolved_commit_hash = commit
            _resolved_commit_identity = (cfg.EMBEDDING_MODEL, revision)
            gpu_runtime.gpu_coordinator.register_model(
                "embedder",
                _model,
                device=resolved_device,
                dtype=resolved_dtype,
            )
        else:
            if _model_identity is None:
                _model_identity = identity
            commit = _extract_commit_hash(_model)
            if commit:
                _resolved_commit_hash = commit
                _resolved_commit_identity = (cfg.EMBEDDING_MODEL, revision)
        _model_key = key
        return _model


_REAL_GET_MODEL = _get_model


def resolved_model_revision():
    global _resolved_commit_hash, _resolved_commit_identity
    revision = getattr(cfg, "EMBEDDING_MODEL_REVISION", None) or None
    current_id = (cfg.EMBEDDING_MODEL, revision)
    if _model is not None:
        value = _extract_commit_hash(_model)
        if value:
            _resolved_commit_hash = value
            _resolved_commit_identity = current_id
            return value
        if _resolved_commit_hash and _resolved_commit_identity == current_id:
            return _resolved_commit_hash
    return revision


def _get_client():
    global _client, _client_key
    key = str(validate_chroma_path(cfg.CHROMA_PERSIST_DIR))
    with _client_lock:
        if _client is None or (_client_key is not None and _client_key != key):
            import chromadb
            from chromadb.config import Settings
            _client = chromadb.PersistentClient(path=key, settings=Settings(anonymized_telemetry=False))
        _client_key = key
        return _client


def _descriptor():
    pinned = _snapshot.get()
    key = (str(Path(cfg.CHROMA_PERSIST_DIR).resolve()), cfg.CHROMA_COLLECTION)
    if pinned is not None:
        if pinned[0] != key:
            raise manifests.IndexCompatibilityError("Index configuration changed during this read operation")
        return pinned
    return key, manifests.read_active_manifest()


@contextmanager
def index_snapshot():
    """Pin one immutable generation across all retrieval branches in a request."""
    token = _snapshot.set(_descriptor())
    try:
        yield
    finally:
        _snapshot.reset(token)


def current_index_manifest():
    """Return an isolated manifest copy from the current retrieval snapshot."""
    return copy.deepcopy(_descriptor()[1])


def _legacy_collection():
    return _get_client().get_or_create_collection(name=cfg.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"}, embedding_function=None)


def _get_collection():
    global _collection, _collection_key
    key, manifest = _descriptor()
    name = manifest["collection"] if manifest else cfg.CHROMA_COLLECTION
    full_key = (*key, name)
    with _collection_lock:
        if _collection is None or _collection_key != full_key:
            _collection = (_get_client().get_collection(name=name, embedding_function=None)
                           if manifest else _legacy_collection())
            _collection_key = full_key
        collection = _collection
    if manifest is None and collection.count():
        raise manifests.IndexCompatibilityError("Legacy index has no compatibility manifest; rebuild with --clear (the original collection will be retained)")
    return collection


def _revision_path() -> Path:
    return Path(cfg.CHROMA_PERSIST_DIR) / "corpus_revision.sqlite3"


def _write_marker_path() -> Path:
    name = hashlib.sha256(cfg.CHROMA_COLLECTION.encode("utf-8")).hexdigest()[:16]
    return _revision_path().parent / f".corpus-{name}.writing"


def get_corpus_revision() -> str:
    """Persisted revision catches same-count updates made by other processes."""
    _, manifest = _descriptor()
    if manifest is not None:
        return manifest["generation"]
    marker_base = _write_marker_path()
    if any(marker_base.parent.glob(marker_base.name + "*")):
        # Also covers an abrupt writer crash. Never reuse a BM25 snapshot until
        # another completed indexing operation clears the persisted marker.
        return "unstable-" + uuid.uuid4().hex
    path = _revision_path()
    if not path.exists():
        return "unversioned"
    # Read-only connection: checking cache freshness never creates a database.
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
    try:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'corpus_revision'").fetchone():
            return "unversioned"
        row = connection.execute("SELECT revision FROM corpus_revision WHERE collection = ?",
                                 (cfg.CHROMA_COLLECTION,)).fetchone()
        return row[0] if row else "unversioned"
    finally:
        connection.close()


@contextmanager
def _corpus_write():
    """Serialize this app's index writers and invalidate caches even on failure.

    Chroma changes are not rolled back by this SQLite transaction. A failed
    write may leave partial data, but readers will never retain its old revision.
    """
    path = _revision_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=60)
    try:
        connection.execute("CREATE TABLE IF NOT EXISTS corpus_revision "
                           "(collection TEXT PRIMARY KEY, revision TEXT NOT NULL)")
        connection.commit()
        connection.execute("BEGIN IMMEDIATE")
        marker_base = _write_marker_path()
        marker = marker_base.with_name(marker_base.name + "." + uuid.uuid4().hex)
        marker.write_text(uuid.uuid4().hex, encoding="ascii")
        # The SQLite writer lock proves previous markers are no longer active.
        for old_marker in marker_base.parent.glob(marker_base.name + "*"):
            if old_marker != marker:
                old_marker.unlink(missing_ok=True)
        try:
            yield
        finally:
            connection.execute("INSERT OR REPLACE INTO corpus_revision VALUES (?, ?)",
                               (cfg.CHROMA_COLLECTION, uuid.uuid4().hex))
            connection.commit()
            marker.unlink(missing_ok=True)
    finally:
        connection.close()


def _embed_lease_policy(text_count: int) -> tuple[str, str, int, bool]:
    """Return (configured_device, configured_dtype, priority, release_to_cpu_on_exit)."""
    raw_device = str(getattr(cfg, "EMBEDDING_DEVICE", "cpu") or "cpu").strip().lower()
    raw_dtype = str(getattr(cfg, "EMBEDDING_DTYPE", "auto") or "auto").strip().lower()
    if raw_device == "cpu":
        return ("cpu", "float32", 1, False)
    bulk_threshold = max(1, int(getattr(cfg, "GPU_BULK_EMBED_THRESHOLD", 16)))
    is_bulk = text_count >= bulk_threshold
    reranker_enabled = bool(getattr(cfg, "ENABLE_RERANKER", False))
    ce_device = str(getattr(cfg, "CROSS_ENCODER_DEVICE", raw_device) or "cpu").strip().lower()
    if raw_device == "auto":
        if not is_bulk and reranker_enabled and ce_device != "cpu":
            # Keep single-query serving embeddings on CPU FP32 (0 MiB VRAM) so
            # interactive queries never evict or block the GPU reranker.
            return ("cpu", "float32", 1, False)
        if is_bulk:
            return (raw_device, raw_dtype, 3, reranker_enabled)
        return (raw_device, raw_dtype, 1, False)
    if is_bulk:
        return (raw_device, raw_dtype, 3, reranker_enabled)
    return (raw_device, raw_dtype, 1, False)


def _current_embed_model_for(target_device: str, target_dtype: str):
    _, cpu_threads = _encoding_options()
    revision = getattr(cfg, "EMBEDDING_MODEL_REVISION", None) or None
    identity = (cfg.EMBEDDING_MODEL, revision, cpu_threads)
    key = (cfg.EMBEDDING_MODEL, target_device, revision, cpu_threads, target_dtype)
    if _model is None:
        return None
    if gpu_runtime.is_torch_model(_model) and _model_identity == identity:
        return _model
    if _model_key is None or _model_key == key:
        return _model
    return None


def _sync_embed_model_key(model, active_device: str, active_dtype: str) -> None:
    global _model_key
    _, cpu_threads = _encoding_options()
    revision = getattr(cfg, "EMBEDDING_MODEL_REVISION", None) or None
    with _model_lock:
        if _model is model:
            _model_key = (cfg.EMBEDDING_MODEL, active_device, revision, cpu_threads, active_dtype)


def _encode_with_oom_recovery(
    model,
    texts: List[str],
    *,
    cpu_batch_size: int,
    active_device: str,
    active_dtype: str,
    lease=None,
) -> List[List[float]]:
    if gpu_runtime.is_gpu_device(active_device):
        gpu_bs = max(1, int(getattr(cfg, "GPU_EMBEDDING_BATCH_SIZE", 16)))
        cur_batch_size = min(cpu_batch_size, gpu_bs)
    else:
        cur_batch_size = cpu_batch_size

    cur_device = active_device
    cur_dtype = active_dtype
    while True:
        try:
            vectors = model.encode(
                texts,
                batch_size=cur_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            break
        except Exception as exc:
            if not gpu_runtime.is_oom_error(exc) or cur_device == "cpu":
                raise
            gpu_runtime.clear_cuda_cache()
            if cur_batch_size > 1:
                next_bs = max(1, cur_batch_size // 2)
                logger.warning(
                    "Embedding CUDA OOM at batch_size=%d; retrying with batch_size=%d",
                    cur_batch_size,
                    next_bs,
                )
                cur_batch_size = next_bs
            else:
                logger.warning(
                    "Embedding CUDA OOM at batch_size=1; falling back to CPU float32"
                )
                if lease is not None:
                    cur_device, cur_dtype = lease.fallback_to_cpu()
                else:
                    gpu_runtime.move_model(model, "cpu", dtype="float32")
                    gpu_runtime.clear_cuda_cache()
                    cur_device, cur_dtype = "cpu", "float32"
                _sync_embed_model_key(model, cur_device, cur_dtype)
                cur_batch_size = cpu_batch_size

    if cur_dtype != "float32" or gpu_runtime.is_half_precision_array(vectors):
        vectors = gpu_runtime.normalize_float32_embeddings(vectors, normalize=True)
    return vectors.tolist()


def embed_texts(texts: List[str]) -> List[List[float]]:
    cpu_batch_size, _ = _encoding_options()
    if _get_model is not _REAL_GET_MODEL:
        model = _get_model()
        resolved_device, resolved_dtype = gpu_runtime.resolve_device_and_dtype(
            getattr(cfg, "EMBEDDING_DEVICE", "cpu"),
            getattr(cfg, "EMBEDDING_DTYPE", "auto"),
            role="embedder",
        )
        with measure_stage("embedding"):
            return _encode_with_oom_recovery(
                model,
                texts,
                cpu_batch_size=cpu_batch_size,
                active_device=resolved_device,
                active_dtype=resolved_dtype,
                lease=None,
            )

    lease_device, lease_dtype, priority, release_on_exit = _embed_lease_policy(len(texts))
    with gpu_runtime.gpu_coordinator.lease(
        "embedder",
        configured_device=lease_device,
        configured_dtype=lease_dtype,
        load_model=lambda dev, dt: _get_model(target_device=dev, target_dtype=dt),
        current_model_fn=_current_embed_model_for,
        on_model_ready=_sync_embed_model_key,
        priority=priority,
        release_to_cpu_on_exit=release_on_exit,
    ) as lease:
        with measure_stage("embedding"):
            return _encode_with_oom_recovery(
                lease.model,
                texts,
                cpu_batch_size=cpu_batch_size,
                active_device=lease.device,
                active_dtype=lease.dtype,
                lease=lease,
            )


def _embed_query(query: str) -> List[float]:
    """Embed a single query with a bounded LRU cache keyed by model identity and text."""
    max_entries = int(getattr(cfg, "QUERY_EMBEDDING_CACHE_SIZE", 256))
    cfg_revision = getattr(cfg, "EMBEDDING_MODEL_REVISION", None) or None
    pre_revision = resolved_model_revision()
    embed_fn = embed_texts
    key = (cfg.EMBEDDING_MODEL, cfg.EMBEDDING_DEVICE, cfg_revision, pre_revision, embed_fn, query)
    if max_entries > 0:
        with _query_embed_lock:
            cached = _query_embed_cache.get(key)
            if cached is not None:
                _query_embed_cache.move_to_end(key)
                return list(cached)
    vector = embed_fn([query])[0]
    if max_entries > 0:
        post_revision = resolved_model_revision()
        store_key = (cfg.EMBEDDING_MODEL, cfg.EMBEDDING_DEVICE, cfg_revision, post_revision, embed_fn, query)
        copied = list(vector)
        with _query_embed_lock:
            _query_embed_cache[store_key] = copied
            _query_embed_cache.move_to_end(store_key)
            while len(_query_embed_cache) > max_entries:
                _query_embed_cache.popitem(last=False)
    return vector


def index_chunks(chunks, batch_size: int = 512, *, replace: bool = False, force_reembed: bool = False) -> int:
    """Build and verify an isolated generation, then atomically publish it."""
    from core.index_generation import build_index
    return build_index(chunks, batch_size=batch_size, replace=replace, force_reembed=force_reembed)


def resume_index_generation(generation: str) -> int:
    from core.index_generation import resume_index_generation as resume
    return resume(generation)


def rollback_generation(generation: str) -> dict:
    from core.index_generation import rollback_generation as rollback
    return rollback(generation)


def _filter_selectors(collection, scope: FilterSpec, *, max_chunks=None, max_characters=None) -> list[dict]:
    """Resolve legacy string metadata without loading any message documents.

    Chroma versions supported by the app do not share substring/JSON-label
    predicates. Enumerate bounded metadata pages, then query exact chunk keys.
    Exceeding the budget raises a coverage error, never a false empty result.
    """
    limit = int(getattr(cfg, "FILTER_METADATA_SCAN_LIMIT", 100_000))
    page_size = int(getattr(cfg, "FILTER_METADATA_PAGE_SIZE", 500))
    if limit < 1 or page_size < 1:
        raise ValueError("filter metadata budgets must be positive")
    count = collection.count()
    if count > limit:
        raise FilterCoverageError("Filter scope exceeds the metadata scan budget; narrow the indexed corpus or increase FILTER_METADATA_SCAN_LIMIT")
    selectors = []
    characters = 0
    offset = 0
    while offset < count:
        from agents.runtime import remaining_timeout
        remaining_timeout(getattr(cfg, "LLM_TIMEOUT", 60))
        page = collection.get(include=["metadatas"], limit=min(page_size, count - offset), offset=offset)
        ids, metadata = page.get("ids", []), page.get("metadatas", [])
        if not ids or len(ids) != len(metadata) or len(ids) > min(page_size, count - offset):
            raise FilterCoverageError("Index metadata changed or could not be completely enumerated; retry the search")
        for meta in metadata:
            if not scope.matches(meta):
                continue
            email_id, index = meta.get("email_id"), meta.get("chunk_index")
            if not isinstance(email_id, str) or not email_id or type(index) is not int:
                raise FilterCoverageError("Matching index metadata lacks stable chunk keys; reindex before filtered search")
            if max_chunks is not None and len(selectors) >= max_chunks:
                raise FilterCoverageError("Filtered lexical scope exceeds its chunk budget; narrow the filter or increase FILTER_LEXICAL_MAX_CHUNKS")
            if max_characters is not None:
                start, end = meta.get("source_start"), meta.get("source_end")
                if type(start) is not int or type(end) is not int or not 0 <= start < end:
                    raise FilterCoverageError("Matching index lacks chunk length metadata; reindex before bounded lexical search")
                characters += end - start
                if characters > max_characters:
                    raise FilterCoverageError("Filtered lexical scope exceeds its character budget; narrow the filter or increase FILTER_LEXICAL_CHAR_LIMIT")
            selectors.append({"$and": [{"email_id": {"$eq": email_id}}, {"chunk_index": {"$eq": index}}]})
        offset += len(ids)
    return selectors


@index_snapshot()
def get_filtered_chunks(scope: FilterSpec) -> List[dict]:
    """Load only the complete matching lexical scope within explicit budgets."""
    collection = _get_collection()
    revision = get_corpus_revision()
    if revision.startswith("unstable-"):
        raise FilterCoverageError("Index update is in progress; retry filtered search after it completes")
    max_chunks = int(getattr(cfg, "FILTER_LEXICAL_MAX_CHUNKS", 10_000))
    max_chars = int(getattr(cfg, "FILTER_LEXICAL_CHAR_LIMIT", 10_000_000))
    if max_chunks < 1 or max_chars < 1:
        raise ValueError("filtered lexical budgets must be positive")
    count = collection.count()
    _, manifest = _descriptor()
    sidecar_path = _ensure_sidecar(manifest, collection, expected_count=count) if manifest is not None else None
    if sidecar_path is not None:
        limit = int(getattr(cfg, "FILTER_METADATA_SCAN_LIMIT", 100_000))
        page_size = int(getattr(cfg, "FILTER_METADATA_PAGE_SIZE", 500))
        if limit < 1 or page_size < 1:
            raise ValueError("filter metadata budgets must be positive")
        if count > limit:
            raise FilterCoverageError(
                "Filter scope exceeds the metadata scan budget; narrow the indexed corpus or increase FILTER_METADATA_SCAN_LIMIT"
            )
        base_clauses, base_params, full_clauses, full_params, needs_boundary_verify = _build_sidecar_filter_sql(scope)
        where_sql = " AND ".join(full_clauses) if full_clauses else "1=1"
        chunks = []
        characters = 0
        with _open_sidecar(sidecar_path) as conn:
            if scope.start is not None:
                _check_sidecar_naive_dst(conn, base_clauses, base_params, scope.start.tzinfo)
            cursor = conn.execute(
                f"SELECT c.chunk_id, c.email_id, c.chunk_index, c.source_start, c.source_end, "
                f"c.content, c.metadata_json, c.date_has_tz, c.date_naive_iso "
                f"FROM chunks c WHERE {where_sql} ORDER BY c.rowid ASC",
                full_params,
            )
            for cid, email_id, chunk_index, start, end, content, meta_json, date_has_tz, date_naive_iso in cursor:
                if needs_boundary_verify and date_has_tz == 0:
                    if not _naive_row_in_scope(scope, date_naive_iso):
                        continue
                if not email_id or chunk_index is None:
                    raise FilterCoverageError("Matching index metadata lacks stable chunk keys; reindex before filtered search")
                if len(chunks) >= max_chunks:
                    raise FilterCoverageError(
                        "Filtered lexical scope exceeds its chunk budget; narrow the filter or increase FILTER_LEXICAL_MAX_CHUNKS"
                    )
                if start is None or end is None or not 0 <= start < end:
                    raise FilterCoverageError("Matching index lacks chunk length metadata; reindex before bounded lexical search")
                if not isinstance(content, str) or len(content) != end - start:
                    raise FilterCoverageError("Filtered index content differs from its metadata; reindex before searching")
                meta = json.loads(meta_json)
                if not scope.matches(meta):
                    raise FilterCoverageError("Filtered index content differs from its metadata; reindex before searching")
                characters += len(content)
                if characters > max_chars:
                    raise FilterCoverageError(
                        "Filtered lexical scope exceeds its character budget; narrow the filter or increase FILTER_LEXICAL_CHAR_LIMIT"
                    )
                chunks.append({"chunk_id": cid, "content": content, "metadata": meta})
        if get_corpus_revision() != revision:
            raise FilterCoverageError("Index changed during lexical scope loading; retry the search")
        return chunks
    selectors = _filter_selectors(collection, scope, max_chunks=max_chunks, max_characters=max_chars)
    chunks = []
    characters = 0
    for offset in range(0, len(selectors), 100):
        from agents.runtime import remaining_timeout
        remaining_timeout(getattr(cfg, "LLM_TIMEOUT", 60))
        batch = selectors[offset:offset + 100]
        predicate = batch[0] if len(batch) == 1 else {"$or": batch}
        result = collection.get(where=predicate, include=["documents", "metadatas"], limit=len(batch) + 1)
        ids, docs, metas = result["ids"], result["documents"], result["metadatas"]
        if len(ids) != len(batch) or len(docs) != len(ids) or len(metas) != len(ids):
            raise FilterCoverageError("Filtered index keys changed or are ambiguous; retry or reindex")
        for cid, content, meta in zip(ids, docs, metas):
            start, end = (meta or {}).get("source_start"), (meta or {}).get("source_end")
            if (not scope.matches(meta) or not isinstance(content, str) or type(start) is not int
                    or type(end) is not int or len(content) != end - start):
                raise FilterCoverageError("Filtered index content differs from its metadata; reindex before searching")
            characters += len(content)
            if characters > max_chars:
                raise FilterCoverageError("Filtered lexical content exceeded its declared budget")
            chunks.append({"chunk_id": cid, "content": content, "metadata": meta})
    if get_corpus_revision() != revision:
        raise FilterCoverageError("Index changed during lexical scope loading; retry the search")
    return chunks


@index_snapshot()
def search_similar(query: str, top_k: int = None, *, filters: FilterSpec | None = None,
                   where: dict | None = None) -> List[dict]:
    top_k = top_k or cfg.TOP_K
    collection = _get_collection()
    count = collection.count()
    if count == 0:
        return []
    if filters is not None and where is not None:
        raise ValueError("provide either a filter scope or a native where predicate")
    active_filter = bool(filters and filters.active)
    revision = get_corpus_revision() if active_filter else None
    if revision and revision.startswith("unstable-"):
        raise FilterCoverageError("Index update is in progress; retry filtered search after it completes")
    _, manifest = _descriptor()
    matching_ids: list[str] | None = None
    selectors = None
    use_ids_path = False
    if active_filter:
        sidecar_path = _ensure_sidecar(manifest, collection, expected_count=count) if manifest is not None else None
        if sidecar_path is not None and _collection_supports_query_ids(collection):
            matching_ids = _sidecar_matching_ids(sidecar_path, filters, total_count=count)
            use_ids_path = True
            if not matching_ids:
                if get_corpus_revision() != revision:
                    raise FilterCoverageError("Index changed during filter selection; retry the search")
                return []
        else:
            selectors = _filter_selectors(collection, filters)
            if selectors == []:
                if get_corpus_revision() != revision:
                    raise FilterCoverageError("Index changed during filter selection; retry the search")
                return []
    query_vec = _embed_query(query)
    if manifest is not None:
        if len(query_vec) != manifest["embedding_dimension"]:
            raise manifests.IndexCompatibilityError("Query embedding dimension differs from the active index; rebuild with the intended model")
        resolved = resolved_model_revision()
        if not resolved or resolved != manifest.get("resolved_model_revision"):
            raise manifests.IndexCompatibilityError("Embedding model revision is unknown or differs from the index; pin EMBEDDING_MODEL_REVISION and rebuild")
    items = []
    if use_ids_path:
        if len(matching_ids) == count:
            from agents.runtime import remaining_timeout
            remaining_timeout(getattr(cfg, "LLM_TIMEOUT", 60))
            results = collection.query(
                query_embeddings=[query_vec],
                n_results=min(top_k, count),
                include=["documents", "metadatas", "distances"],
            )
            for chunk_id, doc, meta, dist in zip(results["ids"][0], results["documents"][0],
                                                results["metadatas"][0], results["distances"][0]):
                if not filters.matches(meta):
                    raise FilterCoverageError("Index filter snapshot changed; retry the search")
                items.append({"chunk_id": chunk_id, "email_id": meta.get("email_id", ""),
                              "content": doc, "score": float(1.0 - dist), "metadata": meta})
            items = sorted({item["chunk_id"]: item for item in items}.values(),
                           key=lambda item: (-item["score"], item["chunk_id"]))[:top_k]
        else:
            id_batch_size = int(getattr(cfg, "FILTER_VECTOR_ID_BATCH_SIZE", 10_000))
            if id_batch_size < 1:
                raise ValueError("FILTER_VECTOR_ID_BATCH_SIZE must be positive")
            for offset in range(0, len(matching_ids), id_batch_size):
                from agents.runtime import remaining_timeout
                remaining_timeout(getattr(cfg, "LLM_TIMEOUT", 60))
                id_batch = matching_ids[offset:offset + id_batch_size]
                results = collection.query(
                    query_embeddings=[query_vec],
                    ids=id_batch,
                    n_results=min(top_k, len(id_batch)),
                    include=["documents", "metadatas", "distances"],
                )
                for chunk_id, doc, meta, dist in zip(results["ids"][0], results["documents"][0],
                                                    results["metadatas"][0], results["distances"][0]):
                    if not filters.matches(meta):
                        raise FilterCoverageError("Index filter snapshot changed; retry the search")
                    items.append({"chunk_id": chunk_id, "email_id": meta.get("email_id", ""),
                                  "content": doc, "score": float(1.0 - dist), "metadata": meta})
                items = sorted({item["chunk_id"]: item for item in items}.values(),
                               key=lambda item: (-item["score"], item["chunk_id"]))[:top_k]
    else:
        batches = [None]
        if selectors is not None:
            batch_size = int(getattr(cfg, "FILTER_VECTOR_BATCH_SIZE", 100))
            if batch_size < 1:
                raise ValueError("FILTER_VECTOR_BATCH_SIZE must be positive")
            batches = [selectors[i:i + batch_size] for i in range(0, len(selectors), batch_size)]
        for batch in batches:
            from agents.runtime import remaining_timeout
            remaining_timeout(getattr(cfg, "LLM_TIMEOUT", 60))
            predicate = (batch[0] if len(batch) == 1 else {"$or": batch}) if batch else where
            options = {"where": predicate} if predicate else {}
            results = collection.query(query_embeddings=[query_vec],
                n_results=min(top_k, len(batch) if batch else count),
                include=["documents", "metadatas", "distances"], **options)
            for chunk_id, doc, meta, dist in zip(results["ids"][0], results["documents"][0],
                                                results["metadatas"][0], results["distances"][0]):
                if filters is not None and not filters.matches(meta):
                    raise FilterCoverageError("Index filter snapshot changed; retry the search")
                items.append({"chunk_id": chunk_id, "email_id": meta.get("email_id", ""),
                              "content": doc, "score": float(1.0 - dist), "metadata": meta})
            # Keep memory bounded by top-k plus one query batch.
            items = sorted({item["chunk_id"]: item for item in items}.values(),
                           key=lambda item: (-item["score"], item["chunk_id"]))[:top_k]
    if revision is not None and get_corpus_revision() != revision:
        raise FilterCoverageError("Index changed during filtered search; retry the search")
    return items


@index_snapshot()
def search_sidecar_fts(query: str, top_k: int = None, *, filters: FilterSpec | None = None) -> list[dict] | None:
    """Persistent unigram-OR FTS5 lexical search via generation sidecar.

    Returns None when no immutable generation sidecar is active (caller falls back to BM25Okapi).
    """
    top_k = top_k or cfg.TOP_K
    collection = _get_collection()
    count = collection.count()
    _, manifest = _descriptor()
    if manifest is None:
        return None
    active_filter = bool(filters and filters.active)
    revision = get_corpus_revision() if active_filter else None
    if revision and revision.startswith("unstable-"):
        raise FilterCoverageError("Index update is in progress; retry filtered search after it completes")
    if count == 0:
        return []
    sidecar_path = _ensure_sidecar(manifest, collection, expected_count=count)
    if sidecar_path is None:
        return None
    if active_filter:
        limit = int(getattr(cfg, "FILTER_METADATA_SCAN_LIMIT", 100_000))
        page_size = int(getattr(cfg, "FILTER_METADATA_PAGE_SIZE", 500))
        max_chunks = int(getattr(cfg, "FILTER_LEXICAL_MAX_CHUNKS", 10_000))
        max_chars = int(getattr(cfg, "FILTER_LEXICAL_CHAR_LIMIT", 10_000_000))
        if limit < 1 or page_size < 1:
            raise ValueError("filter metadata budgets must be positive")
        if max_chunks < 1 or max_chars < 1:
            raise ValueError("filtered lexical budgets must be positive")
        if count > limit:
            raise FilterCoverageError(
                "Filter scope exceeds the metadata scan budget; narrow the indexed corpus or increase FILTER_METADATA_SCAN_LIMIT"
            )
    tokens = list(dict.fromkeys(tokenize_lexical(query)))
    with _open_sidecar(sidecar_path) as conn:
        if active_filter:
            base_clauses, base_params, full_clauses, full_params, needs_boundary_verify = _build_sidecar_filter_sql(filters)
            if filters.start is not None:
                _check_sidecar_naive_dst(conn, base_clauses, base_params, filters.start.tzinfo)
            if not tokens:
                if get_corpus_revision() != revision:
                    raise FilterCoverageError("Index changed during filtered lexical search; retry the search")
                return []
            fts_expr = _balanced_or_fts_query(tokens)
            where_sql = " AND ".join(["chunks_fts MATCH ?", *full_clauses])
            params = [fts_expr, *full_params]
            # CROSS JOIN forces SQLite to evaluate chunks_fts MATCH once as the
            # outer scan and probe chunks by INTEGER PRIMARY KEY rowid.
            sql = (
                "SELECT c.chunk_id, c.email_id, c.content, c.metadata_json, "
                "c.date_has_tz, c.date_naive_iso, bm25(chunks_fts) AS rank_score "
                f"FROM chunks_fts CROSS JOIN chunks c ON c.rowid = chunks_fts.rowid WHERE {where_sql} "
                "ORDER BY rank_score ASC, c.chunk_id ASC"
            )
            if not needs_boundary_verify:
                sql += " LIMIT ?"
                params.append(top_k)
            rows = conn.execute(sql, params).fetchall()
            results = []
            for cid, email_id, content, meta_json, date_has_tz, date_naive_iso, rank_score in rows:
                if needs_boundary_verify and date_has_tz == 0:
                    if not _naive_row_in_scope(filters, date_naive_iso):
                        continue
                meta = json.loads(meta_json)
                if not filters.matches(meta):
                    raise FilterCoverageError("Index filter snapshot changed; retry the search")
                results.append({
                    "chunk_id": cid,
                    "email_id": email_id or meta.get("email_id", ""),
                    "content": content,
                    "score": float(-rank_score),
                    "metadata": meta,
                })
                if len(results) >= top_k:
                    break
            if get_corpus_revision() != revision:
                raise FilterCoverageError("Index changed during filtered lexical search; retry the search")
            return results
        if not tokens:
            return []
        fts_expr = _balanced_or_fts_query(tokens)
        rows = conn.execute(
            "SELECT c.chunk_id, c.email_id, c.content, c.metadata_json, bm25(chunks_fts) AS rank_score "
            "FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid "
            "WHERE chunks_fts MATCH ? ORDER BY rank_score ASC, c.chunk_id ASC LIMIT ?",
            (fts_expr, top_k),
        ).fetchall()
        results = []
        for cid, email_id, content, meta_json, rank_score in rows:
            meta = json.loads(meta_json)
            results.append({
                "chunk_id": cid,
                "email_id": email_id or meta.get("email_id", ""),
                "content": content,
                "score": float(-rank_score),
                "metadata": meta,
            })
        return results


_TABLE_HEADER_RE = re.compile(r"\[Table [^\]]*\]")
_TABLE_CELL_META_RE = re.compile(
    r"(?:^|\|\s*|\s+)[A-Za-z0-9_-]+:r\d+:c\d+(?:\s+\d+x\d+)?(?:\s+carried)?(?:\s+\"(?:column \d+|header)\"\s*=)?"
)
_NESTED_TABLE_PLACEHOLDER_RE = re.compile(r"\[nested table\]", re.IGNORECASE)
_NON_SUBSTANTIVE_PUNCT_RE = re.compile(r"[\s\"'|:,;.\-–—·•/\\()\[\]{}=]+")
_MAX_RECENT_EMAIL_CHUNKS_SCAN = 256


def _is_substantive_recent_chunk(content: str, meta: dict) -> bool:
    """Return True when a chunk carries readable body text beyond boilerplate.

    Skips whitespace-only separators, subject-only headers, and pure HTML
    ``[Table ...]`` / ``[nested table]`` wrapper rows with zero readable text.
    """
    if not isinstance(content, str):
        return False
    stripped = content.strip()
    if not stripped:
        return False
    subject = meta.get("subject", "") if isinstance(meta, dict) else ""
    if isinstance(subject, str) and stripped == f"Subject: {subject}".strip():
        return False
    if (
        stripped.startswith("[Table ")
        or "[nested table]" in stripped.lower()
        or (isinstance(meta, dict) and meta.get("table_context"))
    ):
        text = _TABLE_HEADER_RE.sub(" ", stripped)
        text = _TABLE_CELL_META_RE.sub(" ", text)
        text = _NESTED_TABLE_PLACEHOLDER_RE.sub(" ", text)
        text = _NON_SUBSTANTIVE_PUNCT_RE.sub("", text)
        return bool(text)
    return True


def _chunk_date_sort_key(meta: dict, tz) -> tuple[int, int]:
    """Return (date_valid, utc_us) for deterministic chronological sorting."""
    raw = meta.get("date", "") if isinstance(meta, dict) else ""
    _, valid, has_tz, _, utc_us, naive_iso = _parse_sidecar_date(raw)
    if not valid:
        return (0, 0)
    if has_tz and utc_us is not None:
        return (1, utc_us)
    if naive_iso:
        try:
            dt = datetime.fromisoformat(naive_iso).replace(tzinfo=tz)
            return (1, _dt_to_utc_us(dt))
        except (ValueError, OverflowError):
            return (0, 0)
    return (0, 0)


@index_snapshot()
def get_recent_chunks(
    limit_emails: int = None,
    *,
    chunks_per_email: int = 1,
    filters: FilterSpec | None = None,
    tz=None,
) -> List[dict]:
    """Return substantive leading chunks of the chronologically newest matching emails.

    Orders strictly by parsed UTC timestamp DESC with deterministic tie-breakers
    (``email_id DESC``, then ``chunk_index ASC, chunk_id ASC``), deduplicating per
    ``email_id``, skipping blank/subject-only/pure ``[nested table]`` boilerplate
    chunks when readable body chunks exist, and respecting active ``FilterSpec``
    scope & DST fail-closed rules.
    """
    limit_emails = cfg.RERANK_TOP_N if limit_emails is None else limit_emails
    if isinstance(limit_emails, bool) or not isinstance(limit_emails, int) or limit_emails < 1:
        raise ValueError("limit_emails must be a positive integer")
    if isinstance(chunks_per_email, bool) or not isinstance(chunks_per_email, int) or chunks_per_email < 1:
        raise ValueError("chunks_per_email must be a positive integer")
    effective_tz = tz or (filters.start.tzinfo if filters and filters.start is not None else timezone.utc)
    collection = _get_collection()
    count = collection.count()
    if count == 0:
        return []
    active_filter = bool(filters and filters.active)
    revision = get_corpus_revision() if active_filter else None
    if revision and revision.startswith("unstable-"):
        raise FilterCoverageError("Index update is in progress; retry chronological search after it completes")
    scan_limit = int(getattr(cfg, "FILTER_METADATA_SCAN_LIMIT", 100_000))
    if scan_limit < 1:
        raise ValueError("filter metadata budgets must be positive")
    if count > scan_limit:
        raise FilterCoverageError(
            "Filter scope exceeds the metadata scan budget; narrow the indexed corpus or increase FILTER_METADATA_SCAN_LIMIT"
        )
    _, manifest = _descriptor()
    sidecar_path = _ensure_sidecar(manifest, collection, expected_count=count) if manifest is not None else None
    if sidecar_path is not None:
        if active_filter:
            base_clauses, base_params, full_clauses, full_params, needs_boundary_verify = _build_sidecar_filter_sql(filters)
        else:
            base_clauses, base_params, full_clauses, full_params, needs_boundary_verify = [], [], [], [], False
        where_clauses = ["c.email_id != ''", *full_clauses]
        where_sql = " AND ".join(where_clauses)
        results: List[dict] = []
        with _open_sidecar(sidecar_path) as conn:
            if active_filter and filters.start is not None:
                _check_sidecar_naive_dst(conn, ["c.email_id != ''", *base_clauses], base_params, filters.start.tzinfo)
            has_naive = conn.execute(
                f"SELECT EXISTS(SELECT 1 FROM chunks c WHERE {where_sql} AND c.date_valid = 1 AND c.date_has_tz = 0)",
                full_params,
            ).fetchone()[0]
            if not has_naive:
                ordered_email_ids = [
                    row[0]
                    for row in conn.execute(
                        f"SELECT c.email_id FROM chunks c WHERE {where_sql} "
                        f"GROUP BY c.email_id "
                        f"ORDER BY MAX(c.date_valid) DESC, MAX(c.date_utc_us) DESC, c.email_id DESC "
                        f"LIMIT ?",
                        [*full_params, limit_emails],
                    ).fetchall()
                ]
            else:
                best_per_email: dict[str, tuple[int, int]] = {}
                cursor = conn.execute(
                    f"SELECT c.email_id, c.date_valid, c.date_has_tz, c.date_utc_us, c.date_naive_iso "
                    f"FROM chunks c WHERE {where_sql}",
                    full_params,
                )
                for eid, date_valid, date_has_tz, date_utc_us, date_naive_iso in cursor:
                    if needs_boundary_verify and date_has_tz == 0:
                        if not _naive_row_in_scope(filters, date_naive_iso):
                            continue
                    if not date_valid:
                        sort_key = (0, 0)
                    elif date_has_tz and date_utc_us is not None:
                        sort_key = (1, date_utc_us)
                    elif date_naive_iso:
                        try:
                            dt = datetime.fromisoformat(date_naive_iso).replace(tzinfo=effective_tz)
                            sort_key = (1, _dt_to_utc_us(dt))
                        except (ValueError, OverflowError):
                            sort_key = (0, 0)
                    else:
                        sort_key = (0, 0)
                    prev = best_per_email.get(eid)
                    if prev is None or sort_key > prev:
                        best_per_email[eid] = sort_key
                ordered_email_ids = [
                    eid
                    for eid, _ in sorted(
                        best_per_email.items(),
                        key=lambda item: (item[1][0], item[1][1], item[0]),
                        reverse=True,
                    )[:limit_emails]
                ]
            scan_cap = max(chunks_per_email, _MAX_RECENT_EMAIL_CHUNKS_SCAN)
            for eid in ordered_email_ids:
                chunk_where = ["c.email_id = ?", *full_clauses] if active_filter else ["c.email_id = ?"]
                chunk_params = [eid, *full_params] if active_filter else [eid]
                rows = conn.execute(
                    f"SELECT c.chunk_id, c.email_id, c.content, c.metadata_json, "
                    f"c.date_has_tz, c.date_naive_iso "
                    f"FROM chunks c WHERE {' AND '.join(chunk_where)} "
                    f"ORDER BY (c.chunk_index IS NULL) ASC, COALESCE(c.chunk_index, 0) ASC, c.chunk_id ASC "
                    f"LIMIT ?",
                    [*chunk_params, scan_cap],
                ).fetchall()
                substantive: List[dict] = []
                fallback: List[dict] = []
                for cid, row_eid, content, meta_json, date_has_tz, date_naive_iso in rows:
                    if needs_boundary_verify and date_has_tz == 0:
                        if not _naive_row_in_scope(filters, date_naive_iso):
                            continue
                    meta = json.loads(meta_json)
                    if active_filter and not filters.matches(meta):
                        raise FilterCoverageError("Index filter snapshot changed; retry the search")
                    if not isinstance(content, str) or not content.strip():
                        continue
                    item = {
                        "chunk_id": cid,
                        "email_id": row_eid or meta.get("email_id", ""),
                        "content": content,
                        "metadata": meta,
                    }
                    if len(fallback) < chunks_per_email:
                        fallback.append(item)
                    if _is_substantive_recent_chunk(content, meta):
                        substantive.append(item)
                        if len(substantive) >= chunks_per_email:
                            break
                chosen = substantive if substantive else fallback
                for item in chosen:
                    item["score"] = 1.0 / (len(results) + 1)
                    results.append(item)
        if revision is not None and get_corpus_revision() != revision:
            raise FilterCoverageError("Index changed during chronological search; retry the search")
        return results

    # Fallback when no generation sidecar is active (legacy or mocked collections).
    raw_chunks = get_filtered_chunks(filters) if active_filter else get_all_chunks()
    grouped: dict[str, list[dict]] = defaultdict(list)
    best_keys: dict[str, tuple[int, int]] = {}
    for chunk in raw_chunks:
        meta = chunk.get("metadata") or {}
        if active_filter and not filters.matches(meta):
            continue
        eid = meta.get("email_id") or chunk.get("email_id") or ""
        if not isinstance(eid, str) or not eid:
            continue
        grouped[eid].append(chunk)
        key = _chunk_date_sort_key(meta, effective_tz)
        prev = best_keys.get(eid)
        if prev is None or key > prev:
            best_keys[eid] = key
    ordered_eids = [
        eid
        for eid, _ in sorted(
            best_keys.items(),
            key=lambda item: (item[1][0], item[1][1], item[0]),
            reverse=True,
        )[:limit_emails]
    ]
    results = []
    scan_cap = max(chunks_per_email, _MAX_RECENT_EMAIL_CHUNKS_SCAN)
    for eid in ordered_eids:
        chunks_for_email = sorted(
            grouped[eid],
            key=lambda row: (
                (row.get("metadata") or {}).get("chunk_index") is None,
                (row.get("metadata") or {}).get("chunk_index") or 0,
                row.get("chunk_id", ""),
            ),
        )[:scan_cap]
        substantive = []
        fallback = []
        for row in chunks_for_email:
            content = row.get("content", "")
            meta = row.get("metadata") or {}
            if not isinstance(content, str) or not content.strip():
                continue
            item = {
                "chunk_id": row["chunk_id"],
                "email_id": eid,
                "content": content,
                "metadata": meta,
            }
            if len(fallback) < chunks_per_email:
                fallback.append(item)
            if _is_substantive_recent_chunk(content, meta):
                substantive.append(item)
                if len(substantive) >= chunks_per_email:
                    break
        chosen = substantive if substantive else fallback
        for item in chosen:
            item["score"] = 1.0 / (len(results) + 1)
            results.append(item)
    return results


@index_snapshot()
def get_thread_metadata(thread_id: str) -> List[dict] | None:
    """Indexed thread lookup from the generation sidecar; returns None when sidecar unavailable."""
    collection = _get_collection()
    count = collection.count()
    limit = int(getattr(cfg, "STATS_METADATA_SCAN_LIMIT", 100_000))
    if count > limit:
        raise FilterCoverageError("Statistics exceed the metadata scan budget; increase STATS_METADATA_SCAN_LIMIT")
    _, manifest = _descriptor()
    sidecar_path = _ensure_sidecar(manifest, collection, expected_count=count)
    if sidecar_path is None:
        return None
    with _open_sidecar(sidecar_path) as conn:
        rows = conn.execute(
            "SELECT chunk_id, metadata_json FROM chunks WHERE thread_id = ? ORDER BY rowid ASC",
            (thread_id,),
        ).fetchall()
    return [{"chunk_id": cid, "metadata": json.loads(meta_json)} for cid, meta_json in rows]


def get_collection_count() -> int:
    """Cheap count probe — does not fetch any documents."""
    return _get_collection().count()


@index_snapshot()
def get_all_chunks() -> List[dict]:
    collection = _get_collection()
    count = collection.count()
    if count == 0:
        return []
    limit = int(getattr(cfg, "BM25_MAX_CHUNKS", 100_000))
    char_limit = int(getattr(cfg, "BM25_CHAR_LIMIT", 10_000_000))
    _, manifest = _descriptor()
    if count > limit or (manifest and manifest.get("character_count", 0) > char_limit):
        raise FilterCoverageError("Lexical corpus exceeds its memory budget; use narrower filters or increase BM25 budgets")
    items = []
    characters = 0
    for offset in range(0, count, 500):
        from agents.runtime import remaining_timeout
        remaining_timeout(60)
        result = collection.get(include=["documents", "metadatas"], limit=min(500, count - offset), offset=offset)
        if not result["ids"]:
            raise FilterCoverageError("Lexical corpus enumeration stopped before all chunks were read")
        for chunk_id, doc, meta in zip(result["ids"], result["documents"], result["metadatas"]):
            characters += len(doc)
            if characters > char_limit:
                raise FilterCoverageError("Lexical corpus exceeded its character budget")
            items.append({"chunk_id": chunk_id, "content": doc, "metadata": meta})
    return items


@index_snapshot()
def get_all_metadata() -> List[dict]:
    """Bounded metadata-only rows for deterministic corpus statistics."""
    collection = _get_collection()
    count = collection.count()
    limit = int(getattr(cfg, "STATS_METADATA_SCAN_LIMIT", 100_000))
    if count > limit:
        raise FilterCoverageError("Statistics exceed the metadata scan budget; increase STATS_METADATA_SCAN_LIMIT")
    _, manifest = _descriptor()
    sidecar_path = _ensure_sidecar(manifest, collection, expected_count=count) if manifest is not None else None
    if sidecar_path is not None:
        st = sidecar_path.stat()
        cache_key = (str(sidecar_path), st.st_mtime_ns, st.st_size, count)
        with _sidecar_meta_lock:
            cached = _metadata_rows_cache.get(cache_key)
            if cached is not None:
                _metadata_rows_cache.move_to_end(cache_key)
        if cached is None:
            with _open_sidecar(sidecar_path) as conn:
                db_rows = conn.execute(
                    "SELECT chunk_id, metadata_json FROM chunks ORDER BY rowid ASC"
                ).fetchall()
            if len(db_rows) != count:
                raise FilterCoverageError("Statistics could not enumerate complete metadata")
            cached = tuple({"chunk_id": cid, "metadata": json.loads(meta_json)} for cid, meta_json in db_rows)
            with _sidecar_meta_lock:
                _metadata_rows_cache[cache_key] = cached
                _metadata_rows_cache.move_to_end(cache_key)
                while len(_metadata_rows_cache) > 4:
                    _metadata_rows_cache.popitem(last=False)
        return _SidecarMetadataRows(
            cached,
            sidecar_info=(sidecar_path, manifest["generation"], cache_key, count),
        )
    rows = []
    for offset in range(0, count, 500):
        from agents.runtime import remaining_timeout
        remaining_timeout(60)
        result = collection.get(include=["metadatas"], limit=min(500, count - offset), offset=offset)
        rows.extend({"chunk_id": cid, "metadata": meta} for cid, meta in zip(result["ids"], result["metadatas"]))
    if len(rows) != count:
        raise FilterCoverageError("Statistics could not enumerate complete metadata")
    return rows


@index_snapshot()
def get_email_chunk(email_id: str, chunk_index: int) -> dict | None:
    """Read one exact chunk without loading the rest of a potentially large mail."""
    if not isinstance(email_id, str) or not email_id.strip():
        raise ValueError("email_id must be a non-empty string")
    if type(chunk_index) is not int or chunk_index < 0:
        raise ValueError("chunk_index must be a non-negative integer")
    collection = _get_collection()
    supports_ids = _collection_supports_get_ids(collection)
    if supports_ids:
        direct_id = f"{email_id}_chunk_{chunk_index}"
        direct = collection.get(ids=[direct_id], include=["documents", "metadatas"])
        if len(direct.get("ids") or []) == 1:
            meta = direct["metadatas"][0]
            if (len(direct["documents"]) == 1 and len(direct["metadatas"]) == 1
                    and isinstance(meta, dict)
                    and meta.get("email_id") == email_id
                    and meta.get("chunk_index") == chunk_index):
                return {"chunk_id": direct["ids"][0], "email_id": email_id,
                        "content": direct["documents"][0], "metadata": meta}
    _, manifest = _descriptor()
    if manifest is not None:
        sidecar_path = _ensure_sidecar(manifest, collection)
        if sidecar_path is not None:
            with _open_sidecar(sidecar_path) as conn:
                matches = conn.execute(
                    "SELECT chunk_id, content, metadata_json FROM chunks WHERE email_id = ? AND chunk_index = ? LIMIT 2",
                    (email_id, chunk_index),
                ).fetchall()
            if not matches:
                return None
            if len(matches) != 1:
                raise ValueError("Indexed email chunk identity is ambiguous")
            cid, sc_content, sc_meta_json = matches[0]
            if supports_ids:
                result = collection.get(ids=[cid], include=["documents", "metadatas"])
                if not result["ids"]:
                    return None
                if not len(result["ids"]) == len(result["documents"]) == len(result["metadatas"]) == 1:
                    raise ValueError("Indexed email chunk identity is ambiguous")
                meta = result["metadatas"][0]
                if meta.get("email_id") != email_id or meta.get("chunk_index") != chunk_index:
                    raise ValueError("Indexed email chunk identity mismatch")
                return {"chunk_id": result["ids"][0], "email_id": email_id,
                        "content": result["documents"][0], "metadata": meta}
            meta = json.loads(sc_meta_json)
            if meta.get("email_id") != email_id or meta.get("chunk_index") != chunk_index:
                raise ValueError("Indexed email chunk identity mismatch")
            return {"chunk_id": cid, "email_id": email_id, "content": sc_content, "metadata": meta}
    result = collection.get(
        where={"$and": [{"email_id": email_id}, {"chunk_index": chunk_index}]},
        include=["documents", "metadatas"], limit=2)
    if not result["ids"]:
        return None
    if not len(result["ids"]) == len(result["documents"]) == len(result["metadatas"]) == 1:
        raise ValueError("Indexed email chunk identity is ambiguous")
    meta = result["metadatas"][0]
    if meta.get("email_id") != email_id or meta.get("chunk_index") != chunk_index:
        raise ValueError("Indexed email chunk identity mismatch")
    return {"chunk_id": result["ids"][0], "email_id": email_id,
            "content": result["documents"][0], "metadata": meta}


def get_email_chunks(email_id: str) -> List[dict]:
    """Lookup by indexed email_id; never scan documents belonging to other mail."""
    if not isinstance(email_id, str) or not email_id.strip():
        raise ValueError("email_id must be a non-empty string")
    result = _get_collection().get(where={"email_id": email_id}, include=["documents", "metadatas"])
    chunks = [
        {"chunk_id": cid, "email_id": email_id, "content": doc,
         "score": 0.0, "metadata": meta or {}}
        for cid, doc, meta in zip(result["ids"], result["documents"], result["metadatas"])
    ]
    return sorted(chunks, key=lambda chunk: chunk["metadata"].get("chunk_index", 0))


def get_indexed_email(email_id: str) -> dict:
    """Return cleaned indexed text, not the original MIME email.

    Source offsets remove only proven overlap. Historical chunks without offsets
    remain readable, but their reconstruction is explicitly marked approximate.
    """
    chunks = get_email_chunks(email_id)
    if not chunks:
        return {"error": "email_id not found"}
    metadata = chunks[0]["metadata"]
    body = ""
    exact = True
    for chunk in chunks:
        meta, part = chunk["metadata"], chunk["content"]
        start, end = meta.get("source_start"), meta.get("source_end")
        if (type(start) is not int or type(end) is not int
                or not 0 <= start <= len(body) < end or end - start != len(part)
                or meta.get("source_sha256") != metadata.get("source_sha256")
                or meta.get("source_length") != metadata.get("source_length")
                or body[start:] != part[:len(body) - start]):
            exact = False
            break
        body += part[len(body) - start:]
    exact = (exact and len(body) == metadata.get("source_length")
             and hashlib.sha256(body.encode("utf-8")).hexdigest() == metadata.get("source_sha256"))
    if not exact:
        # There is no safe way to infer whether matching text was original or
        # synthetic overlap in an old index. Preserve all evidence for reindexing.
        body = "\n\n".join(chunk["content"] for chunk in chunks)
    return {"email_id": email_id, "subject": metadata.get("subject", ""),
            "sender": metadata.get("sender", ""), "date": metadata.get("date", ""),
            "body": body, "body_source": "indexed_chunks", "chunks": chunks,
            "body_format": metadata.get("body_format", "plain"),
            "reconstruction_exact": exact, "reindex_required": not exact}


def verify_collection_readiness() -> dict:
    """Read the published native collection; a manifest alone is not readiness."""
    validate_chroma_path(cfg.CHROMA_PERSIST_DIR)
    with index_snapshot():
        _, manifest = _descriptor()
        if manifest is None:
            raise manifests.IndexCompatibilityError('No published index generation is available')
        count = _get_collection().count()
        if type(count) is not int or count != manifest['chunk_count'] or count <= 0:
            raise manifests.IndexCompatibilityError('Published collection count does not match a nonempty manifest')
        return {'chunk_count':count, 'email_count':manifest['email_count'],
                'collection':cfg.CHROMA_COLLECTION, 'generation':manifest['generation'],
                'requires_rebuild':False, 'compatibility_status':'compatible', 'storage_verified':True}


def get_collection_stats() -> dict:
    manifest = manifests.read_active_manifest(validate_compatibility=False)
    if manifest is not None:
        compatible = manifest["config_fingerprint"] == manifests.configuration_fingerprint()
        return {"chunk_count": manifest["chunk_count"], "email_count": manifest["email_count"],
                "collection": cfg.CHROMA_COLLECTION, "generation": manifest["generation"],
                "requires_rebuild": not compatible, "compatibility_status": "compatible" if compatible else "incompatible"}
    count = _legacy_collection().count()
    return {"chunk_count": count, "email_count": None if count else 0,
            "collection": cfg.CHROMA_COLLECTION, "generation": None,
            "requires_rebuild": bool(count), "compatibility_status": "legacy" if count else "empty"}


@index_operation
def clear_collection():
    global _collection, _collection_key
    with _corpus_write():
        # Publish an empty, compatible generation; retain old data for readers
        # and explicit rollback rather than deleting a collection they may hold.
        active = manifests.read_active_manifest(validate_compatibility=False)
        if active and active.get("chunk_count") == 0 and active.get("config_fingerprint") == manifests.configuration_fingerprint():
            from core.index_generation import verify_generation
            metrics = verify_generation(active)
            if any(active.get(key) != value for key, value in metrics.items()):
                raise ValueError("Empty generation verification failed")
            set_outcome("unchanged")
            return
        generation = uuid.uuid4().hex
        _get_client().create_collection(name="idx_" + generation,
            metadata={"hnsw:space": "cosine"}, embedding_function=None)
        configuration = manifests.configuration()
        empty_hash = hashlib.sha256(manifests.canonical_bytes([0, "0" * 64])).hexdigest()
        state = {"generation": generation, "collection": "idx_" + generation, "status": "ready",
                 "created_at": manifests.utc_now(), "configuration": configuration,
                 "config_fingerprint": manifests.configuration_fingerprint(configuration),
                 "chunk_count": 0, "email_count": 0, "character_count": 0,
                 "corpus_sha256": empty_hash, "embedding_dimension": None,
                 "resolved_model_revision": resolved_model_revision()}
        empty_sidecar = SidecarBuilder(manifests.sidecar_path(generation), generation, "idx_" + generation)
        empty_sidecar.finalize()
        with measure_stage("publish"):
            manifests.activate(state, expected_generation=(active or {}).get("generation"))
        add_count("deleted_emails", (active or {}).get("email_count", 0) or 0)
        set_outcome("published")
        _collection = None
        _collection_key = None
        invalidate_sidecar_caches()
    logger.info("Published empty index generation")


def _get_embedding_fn():
    """Return a LangChain-compatible embedding function wrapping our local model."""
    class _EmbeddingFn:
        def embed_documents(self, texts):
            return embed_texts(texts)

        def embed_query(self, text):
            return _embed_query(text)

    return _EmbeddingFn()
