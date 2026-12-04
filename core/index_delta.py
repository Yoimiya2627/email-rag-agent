"""Ephemeral, disk-backed lookup scoped to one verified base generation.

Only vectors from the same email and exact encoded text are reused. Source
metadata is always taken from the new input, never from the cached vector row.
"""
from contextlib import contextmanager
import hashlib
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

from agents.runtime import remaining_timeout
from core import index_manifest as manifests
from core.index_metrics import add_count, measure_stage
from models.schemas import EmailChunk


def text_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_metadata(chunk):
    return {**chunk.metadata, "email_id": chunk.email_id, "chunk_index": chunk.chunk_index}


def _encode_vector_blob(vector) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def _decode_vector_blob(blob: bytes | memoryview) -> list[float]:
    return np.frombuffer(blob, dtype=np.float32).tolist()


class ReuseLookup:
    def __init__(self, connection):
        self.connection = connection

    def vector(self, chunk):
        row = self.connection.execute(
            "SELECT document, vector FROM previous WHERE email=? AND text_hash=? LIMIT 1",
            (chunk.email_id, text_key(chunk.content))).fetchone()
        if row is None or row[0] != chunk.content:
            return None
        return _decode_vector_blob(row[1])

    def classify(self, source_path, replace):
        from core.index_generation import _record_digest
        db = self.connection
        pending = []
        with Path(source_path).open("rb") as source:
            for line in source:
                remaining_timeout(60)
                chunk = EmailChunk.model_validate_json(line)
                pending.append((
                    chunk.chunk_id,
                    chunk.email_id,
                    text_key(chunk.content),
                    _record_digest(chunk.chunk_id, chunk.content, chunk_metadata(chunk)).hex(),
                ))
                if len(pending) >= 1000:
                    db.executemany("INSERT INTO incoming VALUES(?,?,?,?)", pending)
                    pending.clear()
        if pending:
            db.executemany("INSERT INTO incoming VALUES(?,?,?,?)", pending)
            pending.clear()
        db.commit()
        remaining_timeout(60)
        # Set-based classification over incoming vs previous emails.
        # Full joins count stale tails as changes, even if all incoming chunks
        # individually equal old rows. In upsert mode omitted emails stay intact.
        new, unchanged, metadata_only, changed = db.execute("""
            WITH
            prev_counts AS (
                SELECT email, COUNT(*) AS old_count
                FROM previous
                GROUP BY email
            ),
            inc_stats AS (
                SELECT
                    i.email AS email,
                    COUNT(*) AS new_count,
                    COALESCE(SUM(CASE WHEN p.email = i.email AND p.text_hash = i.text_hash THEN 1 ELSE 0 END), 0) AS same_text,
                    COALESCE(SUM(CASE WHEN p.email = i.email AND p.record_hash = i.record_hash THEN 1 ELSE 0 END), 0) AS same_record
                FROM incoming i
                LEFT JOIN previous p ON p.cid = i.cid
                GROUP BY i.email
            )
            SELECT
                COALESCE(SUM(CASE WHEN pc.old_count IS NULL THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN pc.old_count IS NOT NULL AND pc.old_count = inc.new_count AND inc.new_count = inc.same_record THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN pc.old_count IS NOT NULL AND NOT (pc.old_count = inc.new_count AND inc.new_count = inc.same_record) AND pc.old_count = inc.new_count AND inc.new_count = inc.same_text THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN pc.old_count IS NOT NULL AND NOT (pc.old_count = inc.new_count AND inc.new_count = inc.same_record) AND NOT (pc.old_count = inc.new_count AND inc.new_count = inc.same_text) THEN 1 ELSE 0 END), 0)
            FROM inc_stats inc
            LEFT JOIN prev_counts pc ON pc.email = inc.email
        """).fetchone()
        deleted = (
            db.execute("""
                SELECT COUNT(*) FROM (
                    SELECT DISTINCT email FROM previous
                    EXCEPT
                    SELECT DISTINCT email FROM incoming
                )
            """).fetchone()[0]
            if replace else 0
        )
        for name, value in (("new_emails", new), ("changed_emails", changed),
                            ("metadata_only_emails", metadata_only), ("unchanged_emails", unchanged),
                            ("deleted_emails", deleted)):
            add_count(name, value)
        return new == changed == metadata_only == deleted == 0


@contextmanager
def verified_reuse_lookup(state, collection):
    """Scan and verify the base once, keeping large documents/vectors on disk."""
    from core.index_generation import _record_digest, _validate_vectors_numpy
    with tempfile.TemporaryDirectory(prefix="email-index-reuse-") as directory:
        db = sqlite3.connect(str(Path(directory) / "lookup.sqlite3"))
        try:
            # Ephemeral temp lookup DB destroyed on exit — safe to skip fsyncs.
            db.execute("PRAGMA journal_mode=MEMORY")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("PRAGMA cache_size=-16384")
            db.execute("CREATE TABLE previous(cid TEXT PRIMARY KEY,email TEXT NOT NULL,text_hash TEXT NOT NULL,record_hash TEXT NOT NULL,document TEXT NOT NULL,vector BLOB NOT NULL)")
            db.execute("CREATE TABLE incoming(cid TEXT PRIMARY KEY,email TEXT NOT NULL,text_hash TEXT NOT NULL,record_hash TEXT NOT NULL)")
            with measure_stage("compare"):
                offset, digest_sum, characters = 0, 0, 0
                total = collection.count()
                if total != state["chunk_count"]:
                    raise ValueError("Base generation coverage changed; reuse refused")
                while offset < total:
                    remaining_timeout(60)
                    page = collection.get(include=["documents", "metadatas", "embeddings"], limit=min(512, total - offset), offset=offset)
                    ids, docs, metas = page["ids"], page["documents"], page["metadatas"]
                    if not ids or len(ids) != len(docs) or len(ids) != len(metas):
                        raise ValueError("Base generation enumeration is incomplete")
                    vec_arr, _ = _validate_vectors_numpy(page["embeddings"], len(ids), state["embedding_dimension"])
                    vec_f32 = np.asarray(vec_arr, dtype=np.float32)
                    rows_to_insert = []
                    for idx, (cid, doc, meta) in enumerate(zip(ids, docs, metas)):
                        if meta.get("index_generation") != state["generation"]:
                            raise ValueError("Base generation identity changed; reuse refused")
                        digest = _record_digest(cid, doc, meta)
                        digest_sum = (digest_sum + int.from_bytes(digest, "big")) % (1 << 256)
                        characters += len(doc)
                        rows_to_insert.append((cid, meta["email_id"], text_key(doc), digest.hex(), doc, vec_f32[idx].tobytes()))
                    db.executemany("INSERT INTO previous VALUES(?,?,?,?,?,?)", rows_to_insert)
                    offset += len(ids)
                db.execute("CREATE INDEX previous_email_text ON previous(email,text_hash)")
                db.execute("CREATE INDEX incoming_email ON incoming(email)")
                actual = hashlib.sha256(manifests.canonical_bytes([total, f"{digest_sum:064x}"])).hexdigest()
                emails = db.execute("SELECT count(DISTINCT email) FROM previous").fetchone()[0]
                if actual != state["corpus_sha256"] or characters != state["character_count"] or emails != state["email_count"]:
                    raise ValueError("Base generation content verification failed; reuse refused")
                db.commit()
            yield ReuseLookup(db)
        finally:
            db.close()
