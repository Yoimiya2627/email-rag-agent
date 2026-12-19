"""Filesystem constraints checked before opening native index storage."""
from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath

import config.settings as cfg

_WINDOWS_RESERVED_NAMES = frozenset({
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
    "COM\u00b9",
    "COM\u00b2",
    "COM\u00b3",
    "LPT\u00b9",
    "LPT\u00b2",
    "LPT\u00b3",
})


class IndexDataPathError(ValueError):
    """Raised when an index data_path violates sandbox or platform path safety."""


def validate_safe_local_path(raw_path: str | Path, *, allow_tilde: bool = True) -> str:
    """Validate path syntax strictly before Path.resolve() or filesystem stat().

    Blocks Windows UNC/device paths (``\\\\server\\share``, ``//server/share``,
    ``\\\\?\\...``, ``\\\\.\\...``), Windows drive-relative paths (``C:foo``),
    NTFS alternate data streams, reserved device names, and control characters.
    """
    if isinstance(raw_path, bool) or not isinstance(raw_path, (str, Path)):
        raise IndexDataPathError("Invalid index data path")
    raw_str = os.fspath(raw_path) if isinstance(raw_path, Path) else raw_path
    if not isinstance(raw_str, str) or not raw_str.strip():
        raise IndexDataPathError("Invalid index data path")
    if "\x00" in raw_str or any(ord(ch) < 32 for ch in raw_str):
        raise IndexDataPathError("Invalid index data path")
    if raw_str != raw_str.strip():
        raise IndexDataPathError("Invalid index data path")
    if not allow_tilde and raw_str.startswith("~"):
        raise IndexDataPathError("Invalid index data path")
    # Intercept UNC / network / Win32 device namespaces BEFORE Path.resolve() or stat(),
    # including mixed-separator forms (e.g. "\\/server/share", "/\\server\\share", "\\/?\\C:\\...").
    if len(raw_str) >= 2 and raw_str[0] in ("/", "\\") and raw_str[1] in ("/", "\\"):
        raise IndexDataPathError("Invalid index data path")
    win_path = PureWindowsPath(raw_str)
    if win_path.drive.startswith("\\\\"):
        raise IndexDataPathError("Invalid index data path")
    # Intercept Windows drive-relative paths (e.g. "C:foo", "C:") BEFORE Path.resolve().
    if (
        len(raw_str) >= 2
        and raw_str[0].isalpha()
        and raw_str[1] == ":"
        and (len(raw_str) == 2 or raw_str[2] not in ("/", "\\"))
    ):
        raise IndexDataPathError("Invalid index data path")

    win_parts = win_path.parts
    for idx, part in enumerate(win_parts):
        if idx == 0 and len(part) >= 2 and part[0].isalpha() and part[1] == ":":
            continue
        if ":" in part:
            raise IndexDataPathError("Invalid index data path")
        stem = part.rstrip(" .").split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise IndexDataPathError("Invalid index data path")
    return raw_str


def _default_index_roots_and_exclusions() -> tuple[list[Path], set[Path], set[Path]]:
    base_dir = Path(getattr(cfg, "BASE_DIR", Path(__file__).resolve().parent.parent)).expanduser().resolve(strict=False)
    candidate_roots = [base_dir / "data"]
    for attr, use_parent in (
        ("EMAIL_DATA_PATH", True),
        ("GMAIL_SYNC_OUTPUT_PATH", True),
        ("IMAP_DATA_ROOT", False),
    ):
        raw_val = getattr(cfg, attr, None)
        if isinstance(raw_val, (str, Path)) and str(raw_val).strip():
            try:
                validate_safe_local_path(raw_val, allow_tilde=True)
                p = Path(raw_val).expanduser()
                if not p.is_absolute():
                    p = base_dir / p
                resolved_p = p.resolve(strict=False)
                candidate_roots.append(resolved_p.parent if use_parent else resolved_p)
            except ValueError:
                continue
    extra_roots = getattr(cfg, "INDEX_ALLOWED_DATA_ROOTS", None) or ()
    for item in extra_roots:
        if isinstance(item, (str, Path)) and str(item).strip():
            p = Path(item).expanduser()
            if not p.is_absolute():
                p = base_dir / p
            candidate_roots.append(p.resolve(strict=False))

    roots: list[Path] = []
    for root in candidate_roots:
        if root != root.parent and root not in roots:
            roots.append(root)

    denied_files: set[Path] = set()
    denied_dirs: set[Path] = set()
    for attr in (
        "SESSION_STORE_PATH",
        "TOOL_RESULT_STORE_PATH",
        "GRAPH_CHECKPOINT_PATH",
        "JOB_STORE_PATH",
        "APPROVAL_STORE_PATH",
        "MAIL_ACCOUNTS_PATH",
        "MAIL_SCHEDULE_PATH",
        "GMAIL_SYNC_STATE_PATH",
        "MCP_AUDIT_LOG_PATH",
        "MCP_SERVER_AUDIT_LOG_PATH",
        "AGENT_TRACE_LOG_PATH",
        "GMAIL_CREDENTIALS_PATH",
        "GMAIL_TOKEN_PATH",
        "GMAIL_READONLY_TOKEN_PATH",
    ):
        raw_val = getattr(cfg, attr, None)
        if isinstance(raw_val, (str, Path)) and str(raw_val).strip():
            try:
                p = Path(raw_val).expanduser()
                if not p.is_absolute():
                    p = base_dir / p
                resolved_file = p.resolve(strict=False)
            except (OSError, RuntimeError):
                continue
            denied_files.add(resolved_file)
            if resolved_file.suffix.lower() == ".json":
                denied_files.add(resolved_file.with_suffix(".sqlite3"))
            parent = resolved_file.parent
            if parent not in roots and any(parent.is_relative_to(r) for r in roots):
                denied_dirs.add(parent)
    raw_chroma = getattr(cfg, "CHROMA_PERSIST_DIR", None)
    if isinstance(raw_chroma, (str, Path)) and str(raw_chroma).strip():
        try:
            chroma_p = Path(raw_chroma).expanduser()
            if not chroma_p.is_absolute():
                chroma_p = base_dir / chroma_p
            resolved_chroma = chroma_p.resolve(strict=False)
            if resolved_chroma not in roots and any(resolved_chroma.is_relative_to(r) for r in roots):
                denied_dirs.add(resolved_chroma)
        except (OSError, RuntimeError):
            pass
    return roots, denied_dirs, denied_files


def resolve_index_data_path(
    raw_path: str | Path | None = None,
    *,
    allowed_roots=None,
    must_exist: bool = False,
) -> Path:
    """Resolve and confine an index data_path strictly within allowed data roots."""
    if raw_path is None:
        configured = getattr(cfg, "EMAIL_DATA_PATH", None)
        raw_str = validate_safe_local_path(configured, allow_tilde=True)
        candidate = Path(raw_str).expanduser()
    else:
        raw_str = validate_safe_local_path(raw_path, allow_tilde=False)
        candidate = Path(raw_str)

    raw_base = getattr(cfg, "BASE_DIR", Path(__file__).parent.parent)
    base_dir = Path(raw_base).expanduser().resolve(strict=False)

    if not candidate.is_absolute():
        candidate = base_dir / candidate

    if allowed_roots is not None:
        roots = []
        for item in allowed_roots:
            safe_root = validate_safe_local_path(item, allow_tilde=True)
            r = Path(safe_root).expanduser()
            if not r.is_absolute():
                r = base_dir / r
            try:
                resolved_r = r.resolve(strict=False)
            except (OSError, RuntimeError):
                raise IndexDataPathError("Invalid index data path") from None
            if resolved_r != resolved_r.parent and resolved_r not in roots:
                roots.append(resolved_r)
        denied_dirs: set[Path] = set()
        denied_files: set[Path] = set()
    else:
        roots, denied_dirs, denied_files = _default_index_roots_and_exclusions()

    if not roots:
        raise IndexDataPathError("Invalid index data path")

    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError):
        raise IndexDataPathError("Invalid index data path") from None
    if not any(resolved != root and resolved.is_relative_to(root) for root in roots):
        raise IndexDataPathError("Invalid index data path")
    if resolved in denied_files or any(resolved.is_relative_to(d) for d in denied_dirs):
        raise IndexDataPathError("Invalid index data path")
    if resolved.suffix.lower() != ".json":
        raise IndexDataPathError("Invalid index data path")
    if must_exist:
        try:
            is_regular = resolved.is_file()
        except OSError:
            is_regular = False
        if not is_regular:
            raise IndexDataPathError("Invalid index data path")
    return resolved


def validate_chroma_path(path, *, platform_name=None):
    resolved = Path(path).expanduser().resolve()
    if (os.name if platform_name is None else platform_name) == 'nt' and not str(resolved).isascii():
        raise ValueError('Windows Chroma storage requires an ASCII-only resolved path; '
                         'set CHROMA_PERSIST_DIR to a directory such as E:/email-agent-runtime/chroma_db')
    return resolved

