"""Durable index generations and compatibility metadata; no model/storage SDK."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import config.settings as cfg

_CACHE_LOCK = threading.Lock()
_SOURCE_HASH_CACHE: dict[str, tuple[int, int, int, object, str]] = {}
_FINGERPRINT_CACHE: OrderedDict[tuple, str] = OrderedDict()
_ACTIVE_MANIFEST_CACHE: OrderedDict[str, tuple[int, int, int, str, int, int, int, dict]] = OrderedDict()
_MAX_FINGERPRINT_CACHE = 64
_MAX_ACTIVE_CACHE = 32
_SOURCE_FILES = ("core/cleaner.py", "core/html_tables.py", "core/chunker.py")
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SOURCE_FILE_PATHS = tuple((name, _PROJECT_ROOT / name, str(_PROJECT_ROOT / name)) for name in _SOURCE_FILES)


class IndexCompatibilityError(ValueError):
    pass


class IndexBuildConflict(ValueError):
    pass


def clear_manifest_cache() -> None:
    """Clear in-process manifest and source-version caches."""
    with _CACHE_LOCK:
        _SOURCE_HASH_CACHE.clear()
        _FINGERPRINT_CACHE.clear()
        _ACTIVE_MANIFEST_CACHE.clear()


def canonical_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def root_path() -> Path:
    key = hashlib.sha256(cfg.CHROMA_COLLECTION.encode("utf-8")).hexdigest()[:16]
    return Path(cfg.CHROMA_PERSIST_DIR) / "index_manifests" / key


def generation_path(generation: str) -> Path:
    if not isinstance(generation, str) or not re.fullmatch(r"[a-f0-9]{32}", generation):
        raise ValueError("Invalid index generation identifier")
    return root_path() / "generations" / (generation + ".json")


def source_path(generation: str) -> Path:
    generation_path(generation)  # validate before constructing any path
    return root_path() / "sources" / (generation + ".chunks.jsonl")


def sidecar_path(generation: str) -> Path:
    generation_path(generation)  # validate before constructing any path
    return root_path() / "sidecars" / (generation + ".sqlite3")


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".index-", suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            output.write(canonical_bytes(value))
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        temporary = None
        if os.name != "nt":
            descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _source_file_hash(file_path: Path, path_str: str) -> str:
    st = os.stat(path_str)
    reader = Path.read_bytes
    with _CACHE_LOCK:
        cached = _SOURCE_HASH_CACHE.get(path_str)
        if (cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size
                and cached[2] == st.st_ino and cached[3] is reader):
            return cached[4]
    normalized = file_path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    digest = hashlib.sha256(normalized).hexdigest()
    with _CACHE_LOCK:
        _SOURCE_HASH_CACHE[path_str] = (st.st_mtime_ns, st.st_size, st.st_ino, reader, digest)
    return digest


def _source_versions() -> dict[str, str]:
    return {name: _source_file_hash(file_path, path_str) for name, file_path, path_str in _SOURCE_FILE_PATHS}


def configuration() -> dict:
    return {"schema_version": 1, "embedding_model": cfg.EMBEDDING_MODEL,
            "embedding_revision": getattr(cfg, "EMBEDDING_MODEL_REVISION", None) or None,
            "embedding_dimension": getattr(cfg, "EMBEDDING_DIMENSION", None) or None,
            "normalize_embeddings": True,
            "chunk_size": cfg.CHUNK_SIZE, "chunk_overlap": cfg.CHUNK_OVERLAP,
            "min_chunk_size": cfg.MIN_CHUNK_SIZE,
            "source_versions": _source_versions()}


def configuration_fingerprint(configuration_value=None) -> str:
    if configuration_value is not None:
        return hashlib.sha256(canonical_bytes(configuration_value)).hexdigest()
    sources = _source_versions()
    cache_key = (
        cfg.EMBEDDING_MODEL,
        getattr(cfg, "EMBEDDING_MODEL_REVISION", None) or None,
        getattr(cfg, "EMBEDDING_DIMENSION", None) or None,
        cfg.CHUNK_SIZE,
        cfg.CHUNK_OVERLAP,
        cfg.MIN_CHUNK_SIZE,
        tuple(sources.items()),
    )
    with _CACHE_LOCK:
        cached = _FINGERPRINT_CACHE.get(cache_key)
        if cached is not None:
            _FINGERPRINT_CACHE.move_to_end(cache_key)
            return cached
    config_dict = {
        "schema_version": 1,
        "embedding_model": cache_key[0],
        "embedding_revision": cache_key[1],
        "embedding_dimension": cache_key[2],
        "normalize_embeddings": True,
        "chunk_size": cache_key[3],
        "chunk_overlap": cache_key[4],
        "min_chunk_size": cache_key[5],
        "source_versions": sources,
    }
    digest = hashlib.sha256(canonical_bytes(config_dict)).hexdigest()
    with _CACHE_LOCK:
        _FINGERPRINT_CACHE[cache_key] = digest
        _FINGERPRINT_CACHE.move_to_end(cache_key)
        while len(_FINGERPRINT_CACHE) > _MAX_FINGERPRINT_CACHE:
            _FINGERPRINT_CACHE.popitem(last=False)
    return digest


def check_compatibility(manifest: dict) -> None:
    if manifest.get("config_fingerprint") != configuration_fingerprint():
        raise IndexCompatibilityError("Index configuration/model or cleaner/chunker version changed; rebuild a new generation before searching")
    if manifest.get("configuration", {}).get("normalize_embeddings") is not True:
        raise IndexCompatibilityError("Index normalization is incompatible; rebuild before searching")


def read_generation(generation: str) -> dict:
    try:
        value = json.loads(generation_path(generation).read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        raise IndexCompatibilityError("Index generation manifest is invalid") from None
    if not isinstance(value, dict) or value.get("generation") != generation:
        raise IndexCompatibilityError("Index generation manifest identity is invalid")
    return value


def write_generation(manifest: dict) -> None:
    atomic_json(generation_path(manifest["generation"]), manifest)
    active_key = str(root_path() / "active.json")
    with _CACHE_LOCK:
        _ACTIVE_MANIFEST_CACHE.pop(active_key, None)


def read_active_manifest(validate_compatibility: bool = True) -> dict | None:
    path = root_path() / "active.json"
    cache_key = str(path)
    try:
        st = path.stat()
    except FileNotFoundError:
        with _CACHE_LOCK:
            _ACTIVE_MANIFEST_CACHE.pop(cache_key, None)
        return None
    cached_value = None
    with _CACHE_LOCK:
        entry = _ACTIVE_MANIFEST_CACHE.get(cache_key)
        if entry is not None and entry[0] == st.st_mtime_ns and entry[1] == st.st_size and entry[2] == st.st_ino:
            gen_path_str, gen_mtime_ns, gen_size, gen_ino, stored_value = entry[3], entry[4], entry[5], entry[6], entry[7]
            try:
                gst = os.stat(gen_path_str)
                if gst.st_mtime_ns == gen_mtime_ns and gst.st_size == gen_size and gst.st_ino == gen_ino:
                    _ACTIVE_MANIFEST_CACHE.move_to_end(cache_key)
                    cached_value = stored_value
            except OSError:
                _ACTIVE_MANIFEST_CACHE.pop(cache_key, None)
    if cached_value is not None:
        if validate_compatibility:
            check_compatibility(cached_value)
        return copy.deepcopy(cached_value)
    try:
        pointer = json.loads(path.read_text(encoding="utf-8"))
        gen_id = pointer["generation"]
        gen_file = generation_path(gen_id)
        gst = gen_file.stat()
        value = read_generation(gen_id)
        expected = hashlib.sha256(canonical_bytes(value)).hexdigest()
        if value.get("status") != "ready" or pointer.get("manifest_sha256") != expected:
            raise IndexCompatibilityError("Active index manifest integrity check failed")
    except (ValueError, TypeError, KeyError, UnicodeError, FileNotFoundError):
        with _CACHE_LOCK:
            _ACTIVE_MANIFEST_CACHE.pop(cache_key, None)
        raise IndexCompatibilityError("Active index manifest is invalid; inspect generations before recovery") from None
    with _CACHE_LOCK:
        _ACTIVE_MANIFEST_CACHE[cache_key] = (
            st.st_mtime_ns,
            st.st_size,
            st.st_ino,
            str(gen_file),
            gst.st_mtime_ns,
            gst.st_size,
            gst.st_ino,
            copy.deepcopy(value),
        )
        _ACTIVE_MANIFEST_CACHE.move_to_end(cache_key)
        while len(_ACTIVE_MANIFEST_CACHE) > _MAX_ACTIVE_CACHE:
            _ACTIVE_MANIFEST_CACHE.popitem(last=False)
    if validate_compatibility:
        check_compatibility(value)
    return value


def activate(manifest: dict, *, expected_generation: str | None) -> None:
    """Compare then atomically publish. Caller must hold the index writer lock."""
    current = read_active_manifest(validate_compatibility=False)
    if (current or {}).get("generation") != expected_generation:
        raise IndexBuildConflict("Active index changed since this build started; rebuild against the current generation")
    if manifest.get("status") != "ready":
        raise ValueError("Only complete index generations can be activated")
    check_compatibility(manifest)
    # Ready manifests are immutable. Failed pointer replacement leaves the old
    # pointer plus a complete, inspectable generation available for recovery.
    write_generation(manifest)
    active_file = root_path() / "active.json"
    atomic_json(active_file, {"generation": manifest["generation"],
                "manifest_sha256": hashlib.sha256(canonical_bytes(manifest)).hexdigest()})
    with _CACHE_LOCK:
        _ACTIVE_MANIFEST_CACHE.pop(str(active_file), None)


def list_generations() -> list[dict]:
    active = read_active_manifest(validate_compatibility=False)
    result = []
    for path in sorted((root_path() / "generations").glob("*.json")):
        value = read_generation(path.stem)
        result.append({key: value.get(key) for key in ("generation", "collection", "status", "created_at",
                       "chunk_count", "email_count", "config_fingerprint", "corpus_sha256", "indexed_chunks")}
                      | {"active": value["generation"] == (active or {}).get("generation")})
    return sorted(result, key=lambda item: item.get("created_at") or "", reverse=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
