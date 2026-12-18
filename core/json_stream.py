"""Strict JSON-array streaming with a byte/depth gate before parser allocation."""
from __future__ import annotations

import json
from pathlib import Path
import re

import config.settings as cfg
from agents.runtime import remaining_timeout
from core.storage_paths import IndexDataPathError, validate_safe_local_path

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover - stdlib fallback when orjson is absent
    _orjson = None

_IN_STR_RE = re.compile(rb'[\\"]')
_OUT_STR_RE = re.compile(rb'["{}\[\]]')
try:
    _FAST_STRUCT_RE = re.compile(rb'(?:[^"{}\[\]]++|"(?>[^"\\]++|\\.)*")*+([{}\[\]"])', re.DOTALL)
except re.error:  # pragma: no cover - Python 3.10 lacks atomic/possessive quantifiers
    _FAST_STRUCT_RE = None
_WS_SKIP_RE = re.compile(rb'[ \t\r\n]*')
_READ_CHUNK_BYTES = 65536


def _reject_constant(_value: str):
    raise ValueError("Invalid JSON constant")


def _loads_record(raw: bytes):
    try:
        if _orjson is not None:
            return _orjson.loads(raw)
        return json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except Exception:
        raise ValueError("Invalid email input: expected UTF-8 JSON") from None


class _BoundedReader:
    """Streaming byte/depth validator kept backward compatible for direct callers."""

    def __init__(self, stream):
        self.stream = stream
        self.depth, self.record_bytes, self.total = 0, 0, 0
        self.quoted, self.escaped, self.started = False, False, False

    def read(self, size=-1):
        if size == 0:
            return b""
        remaining_timeout(60)
        data = self.stream.read(min(size, _READ_CHUNK_BYTES) if size > 0 else _READ_CHUNK_BYTES)
        if not data:
            return data
        max_input = int(getattr(cfg, "MAX_INDEX_INPUT_BYTES", 2000000000))
        max_record = int(getattr(cfg, "MAX_EMAIL_RECORD_BYTES", 16000000))
        max_depth = int(getattr(cfg, "MAX_EMAIL_JSON_DEPTH", 64))
        self.total += len(data)
        if self.total > max_input:
            raise ValueError("Index input exceeds MAX_INDEX_INPUT_BYTES")

        pos = 0
        length = len(data)
        while pos < length:
            if not self.started:
                pos = _WS_SKIP_RE.match(data, pos).end()
                if pos >= length:
                    break
                if data[pos] != 91:  # '['
                    raise ValueError("Invalid email input: expected a nonempty JSON array")
                self.started, self.depth = True, 1
                pos += 1
                continue
            if self.depth == 1:
                pos = _WS_SKIP_RE.match(data, pos).end()
                if pos >= length:
                    break
                byte = data[pos]
                if byte == 44:  # ','
                    pos += 1
                    continue
                if byte == 93:  # ']'
                    self.depth = 0
                    pos += 1
                    continue
                if byte == 123:  # '{'
                    self.record_bytes = 1
                    self.depth = 2
                    if self.depth > max_depth:
                        raise ValueError("Email record exceeds MAX_EMAIL_JSON_DEPTH")
                    if self.record_bytes > max_record:
                        raise ValueError("Email record exceeds MAX_EMAIL_RECORD_BYTES")
                    pos += 1
                    continue
                raise ValueError("Invalid email input: every array item must be an object")
            if self.depth >= 2:
                start_pos = pos
                if self.quoted:
                    if self.escaped:
                        self.escaped = False
                        pos += 1
                    else:
                        match = _IN_STR_RE.search(data, pos)
                        if match is None:
                            pos = length
                        else:
                            byte = data[match.start()]
                            pos = match.end()
                            if byte == 92:
                                self.escaped = True
                            else:
                                self.quoted = False
                    self.record_bytes += pos - start_pos
                    if self.record_bytes > max_record:
                        raise ValueError("Email record exceeds MAX_EMAIL_RECORD_BYTES")
                else:
                    match = _OUT_STR_RE.search(data, pos)
                    if match is None:
                        self.record_bytes += length - start_pos
                        if self.record_bytes > max_record:
                            raise ValueError("Email record exceeds MAX_EMAIL_RECORD_BYTES")
                        pos = length
                    else:
                        byte = data[match.start()]
                        pos = match.end()
                        self.record_bytes += pos - start_pos
                        if self.record_bytes > max_record:
                            raise ValueError("Email record exceeds MAX_EMAIL_RECORD_BYTES")
                        if byte == 34:
                            self.quoted = True
                        elif byte in (123, 91):
                            self.depth += 1
                            if self.depth > max_depth:
                                raise ValueError("Email record exceeds MAX_EMAIL_JSON_DEPTH")
                        else:
                            self.depth -= 1
            else:
                # depth == 0 after closing array
                pos += 1
        return data


def iter_email_records(path):
    raw_str = validate_safe_local_path(path, allow_tilde=True)
    if raw_str.startswith("~"):
        expanded = Path(raw_str).expanduser()
        validate_safe_local_path(expanded, allow_tilde=False)
        path = expanded
    else:
        path = Path(raw_str)
    if not path.exists():
        raise FileNotFoundError(f"Email data file not found: {path}")
    if not path.is_file():
        raise IndexDataPathError("Invalid index data path")

    max_input = int(getattr(cfg, "MAX_INDEX_INPUT_BYTES", 2000000000))
    max_record = int(getattr(cfg, "MAX_EMAIL_RECORD_BYTES", 16000000))
    max_depth = int(getattr(cfg, "MAX_EMAIL_JSON_DEPTH", 64))
    fast_struct_re = _FAST_STRUCT_RE

    total = 0
    started = False
    finished = False
    expect_comma_or_end = False
    expect_object = False
    depth = 0
    in_string = False
    escaped = False
    record_parts: list[bytes] = []
    record_bytes = 0

    with path.open("rb") as source:
        while True:
            remaining_timeout(60)
            buf = source.read(_READ_CHUNK_BYTES)
            if not buf:
                break
            total += len(buf)
            if total > max_input:
                raise ValueError("Index input exceeds MAX_INDEX_INPUT_BYTES")

            pos = 0
            length = len(buf)
            rec_start = 0

            while pos < length:
                if finished:
                    pos = _WS_SKIP_RE.match(buf, pos).end()
                    if pos < length:
                        raise ValueError("Invalid email input: expected UTF-8 JSON")
                    break
                if not started:
                    pos = _WS_SKIP_RE.match(buf, pos).end()
                    if pos >= length:
                        break
                    if buf[pos] != 91:  # '['
                        raise ValueError("Invalid email input: expected a nonempty JSON array")
                    started = True
                    depth = 1
                    pos += 1
                    continue
                if depth == 1:
                    pos = _WS_SKIP_RE.match(buf, pos).end()
                    if pos >= length:
                        break
                    byte = buf[pos]
                    if expect_comma_or_end:
                        if byte == 44:  # ','
                            expect_comma_or_end = False
                            expect_object = True
                            pos += 1
                            continue
                        if byte == 93:  # ']'
                            depth = 0
                            finished = True
                            pos += 1
                            continue
                        raise ValueError("Invalid email input: expected UTF-8 JSON")
                    if byte == 123:  # '{'
                        expect_object = False
                        depth = 2
                        if depth > max_depth:
                            raise ValueError("Email record exceeds MAX_EMAIL_JSON_DEPTH")
                        if 1 > max_record:
                            raise ValueError("Email record exceeds MAX_EMAIL_RECORD_BYTES")
                        rec_start = pos
                        record_bytes = 0
                        record_parts.clear()
                        pos += 1
                    elif byte == 93:  # ']'
                        if expect_object:
                            raise ValueError("Invalid email input: expected UTF-8 JSON")
                        depth = 0
                        finished = True
                        pos += 1
                        continue
                    else:
                        raise ValueError("Invalid email input: every array item must be an object")

                while pos < length and depth >= 2:
                    if in_string:
                        if escaped:
                            escaped = False
                            pos += 1
                            continue
                        match = _IN_STR_RE.search(buf, pos)
                        if match is None:
                            pos = length
                            break
                        byte = buf[match.start()]
                        pos = match.end()
                        if byte == 92:  # '\\'
                            escaped = True
                        else:  # '"'
                            in_string = False
                    else:
                        if fast_struct_re is not None:
                            match = fast_struct_re.match(buf, pos)
                            if match is None:
                                pos = length
                                break
                            byte = buf[match.start(1)]
                            pos = match.end(1)
                        else:
                            match = _OUT_STR_RE.search(buf, pos)
                            if match is None:
                                pos = length
                                break
                            byte = buf[match.start()]
                            pos = match.end()
                        if byte == 34:  # '"' (unclosed string spanning chunk boundary)
                            in_string = True
                        elif byte == 123 or byte == 91:  # '{' or '['
                            depth += 1
                            if depth > max_depth:
                                raise ValueError("Email record exceeds MAX_EMAIL_JSON_DEPTH")
                        else:  # '}' or ']'
                            depth -= 1
                            if depth == 1:
                                chunk_slice = buf[rec_start:pos]
                                if record_bytes + len(chunk_slice) > max_record:
                                    raise ValueError("Email record exceeds MAX_EMAIL_RECORD_BYTES")
                                if record_parts:
                                    record_parts.append(chunk_slice)
                                    raw_rec = b"".join(record_parts)
                                    record_parts.clear()
                                else:
                                    raw_rec = chunk_slice
                                record_bytes = 0
                                obj = _loads_record(raw_rec)
                                if not isinstance(obj, dict):
                                    raise ValueError("Invalid email input: every array item must be an object")
                                expect_comma_or_end = True
                                yield obj

                if depth >= 2 and pos >= length:
                    chunk_slice = buf[rec_start:length]
                    record_bytes += len(chunk_slice)
                    if record_bytes > max_record:
                        raise ValueError("Email record exceeds MAX_EMAIL_RECORD_BYTES")
                    record_parts.append(chunk_slice)

    if not started:
        raise ValueError("Invalid email input: expected a nonempty JSON array")
    if not finished or depth != 0 or in_string or expect_object:
        raise ValueError("Invalid email input: expected UTF-8 JSON")
