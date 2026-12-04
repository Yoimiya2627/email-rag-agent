"""Strict streaming preflight into a private spool; no active-index mutation."""
from pathlib import Path
import json
import os
import tempfile
import time
import weakref
from models.schemas import Email, EmailChunk
from core.json_stream import iter_email_records

from core.loader import validate_email_record
from core.cleaner import clean_email
from core.chunker import chunk_email
from agents.runtime import remaining_timeout, current_run
import config.settings as cfg
from core.index_manifest import configuration_fingerprint
from core.index_metrics import timed_stage

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover
    _orjson = None


def _dumps_chunk(chunk: EmailChunk) -> bytes:
    payload = {
        "chunk_id": chunk.chunk_id,
        "email_id": chunk.email_id,
        "content": chunk.content,
        "chunk_index": chunk.chunk_index,
        "metadata": chunk.metadata,
    }
    if _orjson is not None:
        return _orjson.dumps(payload) + b"\n"
    return (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _loads_chunk(line: bytes) -> EmailChunk:
    data = _orjson.loads(line) if _orjson is not None else json.loads(line.decode("utf-8"))
    return EmailChunk.model_construct(
        chunk_id=data["chunk_id"],
        email_id=data["email_id"],
        content=data["content"],
        chunk_index=data["chunk_index"],
        metadata=data["metadata"],
    )


class EmailPlan:
    """Repeatable normalized records, disk-backed rather than corpus-sized RAM."""
    def __init__(self, directory, path, count):
        self.path, self.count = path, count
        self._cleanup = weakref.finalize(self, directory.cleanup)

    def __len__(self):
        return self.count

    def __iter__(self):
        with self.path.open("r", encoding="utf-8") as source:
            for line in source:
                remaining_timeout(60)
                yield Email.model_validate_json(line)

    def __getitem__(self, position):
        if not isinstance(position, int) or position < 0:
            raise IndexError("EmailPlan supports nonnegative record positions")
        for index, email in enumerate(self):
            if index == position:
                return email
        raise IndexError(position)

    def close(self):
        self._cleanup()


class ChunkPlan:
    """Hold a preflight spool and emit chunks without recomputing chunk_email()."""
    def __init__(self, emails, count, options, fingerprint, *, chunks_path: Path | None = None):
        self.emails, self.count = emails, count
        self.config_fingerprint, self.options = fingerprint, options
        self.chunks_path = chunks_path

    def __len__(self):
        return self.count

    def __iter__(self):
        if self.chunks_path is not None:
            with self.chunks_path.open("rb") as source:
                for line in source:
                    remaining_timeout(60)
                    yield _loads_chunk(line)
            return
        for email in self.emails:
            remaining_timeout(60)
            yield from chunk_email(email, **self.options)


@timed_stage("preprocessing")
def prepare_email_chunks(data_path: str | Path | None = None):
    directory = tempfile.TemporaryDirectory(prefix="email-index-prepare-")
    spool = Path(directory.name) / "normalized.jsonl"
    chunk_spool = Path(directory.name) / "chunks.jsonl"
    count, email_count, identifiers = 0, 0, set()
    options = {"chunk_size": cfg.CHUNK_SIZE, "chunk_overlap": cfg.CHUNK_OVERLAP,
               "min_chunk_size": cfg.MIN_CHUNK_SIZE}
    fingerprint = configuration_fingerprint()
    max_emails = int(getattr(cfg, "MAX_INDEX_INPUT_EMAILS", 100000))
    max_chunks = int(getattr(cfg, "MAX_INDEX_INPUT_CHUNKS", 250000))
    per_email_limit = int(getattr(cfg, "MAX_EMAIL_CHUNKS", 10000))
    step = options["chunk_size"] - options["chunk_overlap"]
    last_progress_pos = 0
    last_progress_ts = 0.0
    try:
        with spool.open("x", encoding="utf-8", newline="\n") as output, \
             chunk_spool.open("xb") as chunk_output:
            for target in (spool, chunk_spool):
                try:
                    os.chmod(target, 0o600)
                except OSError:
                    pass  # Windows temp directory inherits the user's ACL.
            for position, record in enumerate(iter_email_records(data_path or cfg.EMAIL_DATA_PATH), 1):
                remaining_timeout(60)
                if position > max_emails:
                    raise ValueError("Index input exceeds MAX_INDEX_INPUT_EMAILS")
                email = validate_email_record(record, position)
                if email.id in identifiers:
                    raise ValueError(f"Invalid or duplicate email ID at record {position}")
                identifiers.add(email.id)
                try:
                    cleaned = clean_email(email)
                    # Bound one-email splitting before constructing its spans.
                    if step <= 0 or (len(cleaned.body) + len(cleaned.subject) + 10) // step > per_email_limit:
                        raise ValueError("Email exceeds MAX_EMAIL_CHUNKS")
                    produced_chunks = chunk_email(cleaned, **options)
                    produced = len(produced_chunks)
                    if produced > per_email_limit:
                        raise ValueError("Email exceeds MAX_EMAIL_CHUNKS")
                    count += produced
                except (ValueError, TypeError, KeyError, AttributeError, UnicodeError):
                    raise ValueError(f"Invalid email content or per-email chunk budget at record {position}") from None
                if count > max_chunks:
                    raise ValueError("Index input exceeds MAX_INDEX_INPUT_CHUNKS")
                output.write(cleaned.model_dump_json() + "\n")
                for chunk in produced_chunks:
                    chunk_output.write(_dumps_chunk(chunk))
                email_count = position
                run = current_run()
                if run:
                    now_mono = time.monotonic()
                    if (position == 1
                            or (position - last_progress_pos) >= 100
                            or (now_mono - last_progress_ts) >= 0.2):
                        run.progress("preparing_index", completed_emails=position, total_emails=None)
                        last_progress_pos = position
                        last_progress_ts = now_mono
            if email_count and email_count != last_progress_pos:
                run = current_run()
                if run:
                    run.progress("preparing_index", completed_emails=email_count, total_emails=None)
            output.flush()
            os.fsync(output.fileno())
            chunk_output.flush()
            os.fsync(chunk_output.fileno())
        if not email_count:
            raise ValueError("Invalid email input: expected a nonempty JSON array")
        if not count:
            raise ValueError("Invalid email input: no indexable chunks were produced")
        if configuration_fingerprint() != fingerprint:
            raise ValueError("Index configuration changed during preparation; prepare again")
        emails = EmailPlan(directory, spool, email_count)
        return emails, ChunkPlan(emails, count, options, fingerprint, chunks_path=chunk_spool)
    except BaseException:
        directory.cleanup()
        raise
