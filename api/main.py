import asyncio
import inspect
import json
import logging
import os
import queue
import sqlite3
import stat
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager, closing, contextmanager
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import Body, Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.responses import JSONResponse
from models.schemas import AgentRequest, AgentResponse, IndexRequest, IndexResponse, QueryRequest, QueryResponse
from core.embedder import index_chunks, clear_collection, get_collection_stats, verify_collection_readiness
from core.storage_paths import IndexDataPathError, resolve_index_data_path, validate_chroma_path
from agents.coordinator import (
    route,
    classify_intent,
    plan_query,
    _REAL_CLASSIFY_INTENT,
    _REAL_PLAN_QUERY,
    _RETRIEVAL_INTENTS,
)
from agents.general_agent import direct_general_response
from agents.approvals import ApprovalStore
from agents.mail_providers import MailProviderError, create_mail_provider_from_settings
from agents.mcp_adapter import MCPAuditLogger, MCPReferenceClockError
from api.security import Identity, require_identity
from api.sessions import SessionStore, SessionBusyError
from api.evidence_routes import evidence_router
from api.graph_routes import close_graph_runtime, graph_router, stop_active_graph_streams
from api.mailbox_routes import mailbox_router
from api.context_routes import context_router
from agents.runtime import RunContext, RunCancelled, ContextBudgetExceeded, use_run_context, remaining_timeout
from core.model_outcomes import ModelOutputError, display_text, outcome_metadata
from api.contracts import can_commit_answer, finalize_response
from agents.execution_scope import ExecutionScope, use_execution_scope
from typing import Literal
import config.settings as cfg
from core.jobs import AdmissionGate, CapacityExceeded, JobStore, JobManager, SQLiteConnectionPool
from api.readiness import Readiness
from core.model_clients import ModelBudgetExceeded, _configured_model, model_metrics_snapshot
from core.run_reference import reference_error_code
from core.session_repository import SessionRepository
from core.session_state import ContextRepositoryMixin
from core.state_machines import (
    APPROVAL_STATUS_TO_EXECUTION_STATE,
    JOB_ACTIVE_STATES,
    JOB_RECOVERABLE_STATES,
    catalog_dict,
    describe_agent_run_state,
    describe_approval_state,
    describe_job_state,
    describe_readiness_state,
    describe_reranker_circuit_state,
    job_resume_block_reason,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s - %(message)s')
logger = logging.getLogger(__name__)
sessions = SessionStore(cfg.MAX_SESSIONS, cfg.SESSION_TTL_SECONDS,
                        path=cfg.SESSION_STORE_PATH, max_history_turns=cfg.SESSION_CONTEXT_TURNS,
                        max_cached_bytes=cfg.SESSION_CACHE_BYTES)
admission = AdmissionGate(cfg.MAX_ACTIVE_REQUESTS)
_jobs = None
_jobs_lock = threading.Lock()
_approval_store_lock = threading.Lock()
_approval_store_cache = None
_active_streams_lock = threading.Lock()
_active_streams: set = set()
readiness = Readiness()
_REAL_ROUTE = route
_REAL_APPROVAL_STORE = ApprovalStore
_REAL_SESSION_CONTEXT_EPOCH = ContextRepositoryMixin.context_epoch
_REAL_SESSION_CONNECT = SessionRepository._connect
_REAL_SQLITE_POOL_CONNECTION = SQLiteConnectionPool.connection
_REAL_SQLITE_POOL_ACQUIRE = SQLiteConnectionPool._acquire
_REAL_SQLITE_POOL_OPEN = SQLiteConnectionPool._open
_MISSING = object()


def clear_approval_store_cache() -> None:
    """Evict and close idle connections on the cached ApprovalStore."""
    global _approval_store_cache
    with _approval_store_lock:
        entry = _approval_store_cache
        _approval_store_cache = None
    if entry is not None:
        store = entry[1]
        close_idle = getattr(store, 'close_idle', None)
        if callable(close_idle):
            close_idle()


def clear_store_caches() -> None:
    """Close and evict all cached API and mailbox SQLite store handles."""
    clear_approval_store_cache()
    close_graph_runtime()
    from api.mailbox_routes import clear_store_caches as clear_mailbox_store_caches
    clear_mailbox_store_caches()


def _stop_and_drain_active_streams(timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + max(0.0, float(timeout))
    with _active_streams_lock:
        entries = list(_active_streams)
    for stop_ev, _ in entries:
        stop_ev.set()
    stop_active_graph_streams(timeout=max(0.0, deadline - time.monotonic()))
    for _, worker in entries:
        if worker is not None and worker.is_alive():
            remaining = max(0.0, deadline - time.monotonic())
            worker.join(timeout=remaining)
    while admission.active > 0 and time.monotonic() < deadline:
        time.sleep(0.02)
    return admission.active == 0


def _close_owned_tool_result_store(context) -> None:
    if context is None or not getattr(context, '_owns_tool_result_store', False):
        return
    store = getattr(context, 'tool_result_store', None)
    setattr(context, '_owns_tool_result_store', False)
    if store is not None:
        close = getattr(store, 'close', None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


def _approval_store_key():
    from core.jobs import _file_identity
    raw_path = Path(cfg.APPROVAL_STORE_PATH).expanduser().resolve()
    db_path = raw_path.with_suffix('.sqlite3') if raw_path.suffix.lower() == '.json' else raw_path
    ttl = getattr(cfg, 'APPROVAL_TTL_SECONDS', 86400)
    legacy_ident = _file_identity(raw_path) if raw_path.suffix.lower() == '.json' else None
    key = (str(raw_path), str(db_path), ttl, legacy_ident)
    return raw_path, db_path, ttl, key, _file_identity(db_path)


@contextmanager
def _approval_store():
    """Reuse an ApprovalStore per resolved path + identity, releasing thread handles on exit."""
    if ApprovalStore is not _REAL_APPROVAL_STORE:
        store = ApprovalStore()
        try:
            yield store
        finally:
            close = getattr(store, 'close', None)
            if callable(close):
                close()
        return

    from core.jobs import _file_identity
    raw_path, db_path, ttl, key, ident = _approval_store_key()

    global _approval_store_cache
    store = None
    stale_store = None
    cached = False
    with _approval_store_lock:
        if _approval_store_cache is not None:
            cached_key, cached_store, cached_ident = _approval_store_cache
            if cached_key == key and ident is not None and cached_ident == ident:
                store = cached_store
                cached = True
            else:
                stale_store = cached_store
                _approval_store_cache = None
    if stale_store is not None:
        close_idle = getattr(stale_store, 'close_idle', None)
        if callable(close_idle):
            close_idle()

    if store is None:
        created = ApprovalStore(raw_path, ttl_seconds=ttl)
        duplicate = None
        evicted = None
        try:
            with _approval_store_lock:
                _, _, _, current_key, _ = _approval_store_key()
                new_ident = _file_identity(db_path)
                if current_key != key:
                    # Config switched concurrently while initializing; keep the newer
                    # cache intact and close this uncached instance when the request exits.
                    store = created
                    cached = False
                elif _approval_store_cache is not None:
                    cached_key, cached_store, cached_ident = _approval_store_cache
                    if cached_key == key and new_ident is not None and cached_ident == new_ident:
                        store = cached_store
                        duplicate = created
                        cached = True
                    else:
                        evicted = cached_store
                        _approval_store_cache = (key, created, new_ident)
                        store = created
                        cached = True
                else:
                    _approval_store_cache = (key, created, new_ident)
                    store = created
                    cached = True
        except BaseException:
            created.close()
            raise
        if duplicate is not None:
            duplicate.close()
        if evicted is not None:
            close_idle = getattr(evicted, 'close_idle', None)
            if callable(close_idle):
                close_idle()

    try:
        yield store
    finally:
        if cached:
            close_thread = getattr(store, 'close_thread', None)
            if callable(close_thread):
                close_thread()
        else:
            close = getattr(store, 'close', None)
            if callable(close):
                close()


@asynccontextmanager
async def lifespan(app):
    validate_chroma_path(cfg.CHROMA_PERSIST_DIR)
    logger.info('Email RAG API starting up')
    if cfg.WARMUP_ON_START:
        readiness.start(_warm_components)
    scheduler = None
    if cfg.MAIL_SCHEDULER_ENABLED:
        from core.mail_schedule import MailScheduler
        from api.mailbox_routes import schedules, scheduled_request
        scheduler = MailScheduler(schedules(),_job_manager,scheduled_request)
        scheduler.start()
    try:
        yield
    finally:
        if scheduler is not None:
            await asyncio.to_thread(scheduler.stop)
        logger.info('Email RAG API shut down')
        if _jobs is not None:
            stop_jobs = getattr(_jobs, 'stop', None)
            if callable(stop_jobs):
                stop_jobs()
            wait_jobs = getattr(_jobs, 'wait_idle', None)
            if callable(wait_jobs):
                await asyncio.to_thread(wait_jobs, 5)
        drained = await asyncio.to_thread(_stop_and_drain_active_streams, 5.0)
        clear_store_caches()
        if _jobs is not None and drained:
            close_job_store = getattr(getattr(_jobs, 'store', None), 'close', None)
            if callable(close_job_store):
                close_job_store()
        if sessions.repository is not None:
            sessions.repository.close()
        if admission.active == 0:
            from core.model_clients import close_model_clients
            from agents.agent_loop import close_mcp_backend
            close_model_clients()
            close_mcp_backend()
            _release_gpu_runtime()


app = FastAPI(title='Email RAG API', version='1.1.0', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=cfg.API_CORS_ORIGINS,
                   allow_methods=['GET', 'POST', 'DELETE'], allow_headers=['Authorization', 'Content-Type'])


def _safe_error(exc):
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, MCPReferenceClockError):
        return HTTPException(409, str(exc))
    clock_error = reference_error_code(exc)
    if clock_error == 'checkpoint_reference_requires_restart':
        return HTTPException(409, 'This checkpoint has no reliable reference time; inspect completed work and start a new task')
    if clock_error:
        return HTTPException(409, 'Saved reference time is invalid or conflicts with this run; inspect completed work and reference settings')
    if isinstance(exc, PermissionError):
        return HTTPException(403, 'Resource access denied')
    if isinstance(exc, KeyError):
        return HTTPException(404, 'Resource not found')
    if isinstance(exc, SessionBusyError):
        return HTTPException(409, str(exc))
    if isinstance(exc, CapacityExceeded):
        return HTTPException(429, 'All execution slots are busy; wait for an active task to finish', headers={'Retry-After':'2'})
    if isinstance(exc, RunCancelled):
        return HTTPException(409, 'Task cancelled; inspect completed steps before continuing')
    if isinstance(exc, ModelOutputError):
        return HTTPException(502, str(exc))
    if isinstance(exc, ContextBudgetExceeded):
        return HTTPException(413, 'Current input or evidence exceeds the context budget; reduce the request size')
    if isinstance(exc, ModelBudgetExceeded):
        return HTTPException(413, 'Model token or cost budget exhausted; inspect completed work before continuing')
    if isinstance(exc, ValueError):
        return HTTPException(409, 'Invalid input or operation conflicts with current state')
    if isinstance(exc, TimeoutError):
        return HTTPException(504, 'Operation timed out; check action status before retrying')
    if isinstance(exc, MailProviderError):
        return HTTPException(502, 'Mail provider failed; inspect approval state before retrying')
    logger.error('API operation failed error_type=%s', type(exc).__name__)
    return HTTPException(500, 'Operation failed; inspect its run or approval status')


@app.get('/health')
def health():
    """Liveness only; does not certify model, mailbox or index readiness."""
    return {'status': 'ok'}


def _gpu_runtime_module():
    import importlib
    try:
        return importlib.import_module('core.gpu_runtime')
    except ImportError:
        return None


def _release_gpu_runtime():
    gpu_runtime = _gpu_runtime_module()
    release = getattr(gpu_runtime, 'release_all', None)
    if callable(release):
        try:
            release()
        except Exception as exc:
            logger.warning('GPU runtime release failed error_type=%s', type(exc).__name__)


def _normalize_device_label(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        label = value.strip().lower()
    elif type(value).__name__ == 'device' or isinstance(getattr(value, 'type', None), str):
        label = str(value).strip().lower()
    else:
        return None
    if label.startswith(('cpu', 'cuda', 'mps', 'xpu', 'rocm')):
        return label
    return None


def _extract_model_device(model) -> Optional[str]:
    if model is None:
        return None
    label = _normalize_device_label(getattr(model, 'device', None))
    if label is not None:
        return label
    inner = getattr(model, 'model', None)
    if inner is not None:
        label = _normalize_device_label(getattr(inner, 'device', None))
        if label is not None:
            return label
    return _normalize_device_label(getattr(model, '_target_device', None))


def _reranker_target_device(ce) -> str:
    label = _extract_model_device(ce)
    if label is not None:
        return label
    gpu_runtime = _gpu_runtime_module()
    get_status = getattr(gpu_runtime, 'get_runtime_status', None)
    if callable(get_status):
        try:
            status = get_status()
            if isinstance(status, dict):
                slots = status.get('slots') if isinstance(status.get('slots'), dict) else status
                reranker_slot = slots.get('reranker') if isinstance(slots, dict) else None
                if isinstance(reranker_slot, dict):
                    for key in ('resident_device', 'device', 'resolved_device'):
                        label = _normalize_device_label(reranker_slot.get(key))
                        if label is not None:
                            return label
        except Exception:
            pass
    configured = str(getattr(cfg, 'CROSS_ENCODER_DEVICE', 'cpu') or 'cpu').strip().lower()
    if configured in ('', 'cpu', 'auto') or configured.startswith('cpu:'):
        return 'cpu'
    return configured


def _run_warmup_predict(ce) -> bool:
    predict = getattr(ce, 'predict', None)
    if ce is None or not callable(predict):
        return False
    pairs = [('warmup', 'warmup')]
    kwargs = {}
    try:
        import inspect
        params = inspect.signature(predict).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_var_kw or 'batch_size' in params:
            kwargs['batch_size'] = 1
        if has_var_kw or 'show_progress_bar' in params:
            kwargs['show_progress_bar'] = False
    except (TypeError, ValueError):
        kwargs = {}
    if kwargs:
        try:
            predict(pairs, **kwargs)
            return True
        except TypeError:
            pass
    predict(pairs)
    return True


def _warm_cross_encoder_kernel(ce) -> bool:
    """Run a tiny 1-pair kernel warmup only for non-CPU cross-encoders."""
    predict = getattr(ce, 'predict', None)
    if ce is None or not callable(predict):
        return False
    gpu_runtime = _gpu_runtime_module()
    coordinator = getattr(gpu_runtime, 'gpu_coordinator', None)
    lease_fn = getattr(coordinator, 'lease', None)
    is_torch_fn = getattr(gpu_runtime, 'is_torch_model', None)
    if callable(lease_fn) and callable(is_torch_fn) and is_torch_fn(ce):
        try:
            with lease_fn(
                'reranker',
                configured_device=getattr(cfg, 'CROSS_ENCODER_DEVICE', 'cpu'),
                configured_dtype=getattr(cfg, 'CROSS_ENCODER_DTYPE', 'auto'),
                load_model=lambda dev, dt: ce,
                current_model_fn=lambda dev, dt: ce,
                priority=2,
                release_to_cpu_on_exit=False,
            ) as lease:
                lease_device = _normalize_device_label(getattr(lease, 'device', None)) or 'cpu'
                if lease_device == 'cpu' or lease_device.startswith('cpu:'):
                    return False
                return _run_warmup_predict(getattr(lease, 'model', ce))
        except Exception as exc:
            logger.warning('Warmup reranker kernel skipped error_type=%s', type(exc).__name__)
            return False
    device = _reranker_target_device(ce)
    if not device or device == 'cpu' or device.startswith('cpu:'):
        return False
    try:
        return _run_warmup_predict(ce)
    except Exception as exc:
        logger.warning('Warmup reranker kernel skipped error_type=%s', type(exc).__name__)
        return False


def _warm_reranker_component() -> None:
    import core.reranker as reranker_mod

    get_ce = reranker_mod._get_cross_encoder
    real_get_ce = getattr(reranker_mod, '_REAL_GET_CROSS_ENCODER', None)
    gpu_runtime = _gpu_runtime_module()
    coordinator = getattr(gpu_runtime, 'gpu_coordinator', None)
    lease_fn = getattr(coordinator, 'lease', None)
    if real_get_ce is not None and get_ce is real_get_ce and callable(lease_fn):
        with lease_fn(
            'reranker',
            configured_device=getattr(cfg, 'CROSS_ENCODER_DEVICE', 'cpu'),
            configured_dtype=getattr(cfg, 'CROSS_ENCODER_DTYPE', 'auto'),
            load_model=lambda dev, dt: get_ce(target_device=dev, target_dtype=dt),
            current_model_fn=getattr(reranker_mod, '_current_cross_encoder_for', None),
            on_model_ready=getattr(reranker_mod, '_sync_cross_encoder_ready', None),
            priority=2,
            release_to_cpu_on_exit=False,
        ) as lease:
            lease_device = _normalize_device_label(getattr(lease, 'device', None)) or 'cpu'
            if lease_device != 'cpu' and not lease_device.startswith('cpu:'):
                try:
                    _run_warmup_predict(getattr(lease, 'model', None))
                except Exception as exc:
                    logger.warning('Warmup reranker kernel skipped error_type=%s', type(exc).__name__)
        return
    ce = get_ce()
    _warm_cross_encoder_kernel(ce)


def _warm_components():
    # Explicit warmup may load local/downloaded embedding/reranker weights; it does not
    # send prompts to the model provider or open an OAuth authorization flow.
    from core.embedder import embed_texts
    from core.generator import _get_client
    components = {'embedding': 'initialized', 'model_client': 'initialized', 'index': 'verified'}
    with admission.slot():
        verify_collection_readiness()
        embed_texts(['warmup'])
        _get_client()
        if (getattr(cfg, 'ENABLE_RERANKER', False)
                and str(getattr(cfg, 'RERANKER_BACKEND', 'cross_encoder')).lower() == 'cross_encoder'):
            _warm_reranker_component()
            components['reranker'] = 'initialized'
        if getattr(cfg, 'ENABLE_BM25', False):
            import core.retriever as retriever_mod
            loader = getattr(retriever_mod, '_get_bm25_index', None)
            if callable(loader):
                try:
                    bm25 = loader()
                    components['lexical_index'] = 'initialized' if bm25 is not None else 'empty'
                except Exception as exc:
                    logger.warning('Warmup lexical index skipped error_type=%s', type(exc).__name__)
                    components['lexical_index'] = 'skipped'
    return components


@app.get('/ready')
def ready(identity: Identity = Depends(require_identity)):
    state = readiness.snapshot()
    try:
        index = verify_collection_readiness()
        state['index'] = index
        usable = bool(index.get('chunk_count',0)) and not index.get('requires_rebuild',False)
    except Exception as exc:
        state['index'] = {'status':'unavailable','error_code':type(exc).__name__}
        usable = False
    state['ready'] = state['status']=='ready' and usable
    state['active_requests'] = admission.active
    state['state_info'] = describe_readiness_state(state, state['index'])
    return JSONResponse(state,status_code=200 if state['ready'] else 503)


@app.post('/warmup',status_code=202)
def warmup(identity: Identity = Depends(require_identity)):
    try:
        readiness.start(_warm_components)
        state = readiness.snapshot()
        state['state_info'] = describe_readiness_state(state)
        return state
    except Exception as exc:
        raise _safe_error(exc) from None


@app.get('/system/state-machines')
def list_state_machines(identity: Identity = Depends(require_identity)):
    """Machine-readable catalog of application state machines, transitions, and invariants."""
    return catalog_dict()


@app.get('/system/state-machines/{machine_name}')
def get_state_machine(machine_name: str, identity: Identity = Depends(require_identity)):
    try:
        return catalog_dict(machine_name)
    except Exception as exc:
        raise _safe_error(exc) from None


@contextmanager
def _open_readonly_sqlite(path):
    """Open an existing SQLite DB strictly read-only without creating WAL/SHM locks."""
    uri = Path(path).resolve().as_uri() + '?mode=ro'
    conn = sqlite3.connect(uri, uri=True, timeout=2.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute('PRAGMA query_only=ON')
        yield conn
    finally:
        conn.close()


def _coerce_fs_path(raw_value) -> Path:
    """Validate and coerce a filesystem path setting, rejecting blank/NUL/non-str values."""
    raw_fs = os.fspath(raw_value)
    if not isinstance(raw_fs, str) or not raw_fs.strip() or '\x00' in raw_fs:
        raise ValueError('invalid filesystem path')
    return Path(raw_fs)


def _probe_regular_file(path: Path) -> bool:
    """Return True if path is a regular file, False if cleanly absent, else raise.

    Guards against Python 3.11's Path.is_file() silently swallowing invalid-path
    errors (e.g. Windows WinError 123) and ensures directories, broken symlinks,
    and files under a non-directory ancestor fail closed instead of looking absent.
    """
    if path.is_file():
        return True
    try:
        path.lstat()
    except FileNotFoundError:
        anc = path.parent
        while True:
            try:
                anc_st = anc.stat()
            except FileNotFoundError:
                if anc.is_symlink():
                    raise OSError('parent path is a broken symlink') from None
                parent = anc.parent
                if parent == anc:
                    return False
                anc = parent
                continue
            if not stat.S_ISDIR(anc_st.st_mode):
                raise NotADirectoryError('parent path is not a directory')
            return False
    raise OSError('target path exists but is not a readable regular file')


def _approval_attention_summary(owner_id: str) -> dict:
    from agents.approvals import _parse_timestamp
    counts = {'pending': 0, 'executing': 0, 'unknown': 0}
    now = time.time()
    try:
        raw_path = _coerce_fs_path(cfg.APPROVAL_STORE_PATH)
        db_path = raw_path.with_suffix('.sqlite3') if raw_path.suffix.lower() == '.json' else raw_path
        has_db = _probe_regular_file(db_path)
        has_legacy = (not has_db) and raw_path.suffix.lower() == '.json' and _probe_regular_file(raw_path)
    except (OSError, ValueError, TypeError) as exc:
        return {
            'counts': counts,
            'attention_total': 0,
            'store_initialized': True,
            'status': 'unavailable',
            'error_code': type(exc).__name__,
        }
    if has_db:
        try:
            with _open_readonly_sqlite(db_path) as conn:
                row = conn.execute(
                    """SELECT
                        COALESCE(SUM(CASE WHEN status = 'pending' AND expires_at > ? THEN 1 ELSE 0 END), 0) AS pending,
                        COALESCE(SUM(CASE WHEN status = 'executing' THEN 1 ELSE 0 END), 0) AS executing,
                        COALESCE(SUM(CASE WHEN status = 'unknown' THEN 1 ELSE 0 END), 0) AS unknown
                    FROM approvals
                    WHERE owner_id = ?""",
                    (now, owner_id),
                ).fetchone()
        except (OSError, sqlite3.Error) as exc:
            return {
                'counts': counts,
                'attention_total': 0,
                'store_initialized': True,
                'status': 'unavailable',
                'error_code': type(exc).__name__,
            }
        if row is not None:
            counts['pending'] = int(row['pending'] or 0)
            counts['executing'] = int(row['executing'] or 0)
            counts['unknown'] = int(row['unknown'] or 0)
        return {'counts': counts, 'attention_total': sum(counts.values()), 'store_initialized': True}
    if has_legacy:
        try:
            with raw_path.open('r', encoding='utf-8-sig') as source:
                items = json.load(source)
        except (OSError, ValueError, TypeError) as exc:
            return {
                'counts': counts,
                'attention_total': 0,
                'store_initialized': True,
                'status': 'unavailable',
                'error_code': type(exc).__name__,
            }
        if not isinstance(items, list):
            return {
                'counts': counts,
                'attention_total': 0,
                'store_initialized': True,
                'status': 'unavailable',
                'error_code': 'InvalidLegacyStore',
            }
        ttl = float(getattr(cfg, 'APPROVAL_TTL_SECONDS', 86400))
        for item in items:
            if not isinstance(item, dict):
                return {
                    'counts': {'pending': 0, 'executing': 0, 'unknown': 0},
                    'attention_total': 0,
                    'store_initialized': True,
                    'status': 'unavailable',
                    'error_code': 'InvalidLegacyStore',
                }
            item_owner = str(item.get('owner_id') or 'local').strip()
            if item_owner != owner_id:
                continue
            status = item.get('status', 'pending')
            if status not in APPROVAL_STATUS_TO_EXECUTION_STATE or status == 'executing':
                status = 'unknown'
            if status == 'pending':
                try:
                    created = _parse_timestamp(item.get('created_at'), now)
                    expires = _parse_timestamp(item.get('expires_at'), created + ttl)
                except (ValueError, TypeError):
                    expires = now + ttl
                if expires <= now:
                    continue
                counts['pending'] += 1
            elif status == 'unknown':
                counts['unknown'] += 1
        return {'counts': counts, 'attention_total': sum(counts.values()), 'store_initialized': True}
    return {'counts': counts, 'attention_total': 0, 'store_initialized': False}


def _is_memory_sqlite_path(repo_path) -> bool:
    if not isinstance(repo_path, (str, os.PathLike)):
        return False
    raw = os.fspath(repo_path)
    if not isinstance(raw, str):
        return False
    lowered = raw.strip().lower()
    if not lowered:
        return False
    if lowered == ':memory:' or lowered.startswith('file::memory:'):
        return True
    if lowered.startswith('file:') and '?' in lowered:
        query = lowered.split('?', 1)[1].split('#', 1)[0]
        return 'mode=memory' in query.split('&')
    return False


def _uses_default_session_context_epoch(repo, repo_path=None) -> bool:
    if not isinstance(repo, SessionRepository):
        return False
    if (
        inspect.getattr_static(repo, 'context_epoch', None) is not _REAL_SESSION_CONTEXT_EPOCH
        or inspect.getattr_static(repo, '_connect', None) is not _REAL_SESSION_CONNECT
    ):
        return False
    pool = inspect.getattr_static(repo, '_pool', _MISSING)
    if pool is not _MISSING:
        if (
            type(pool) is not SQLiteConnectionPool
            or inspect.getattr_static(pool, 'connection', None) is not _REAL_SQLITE_POOL_CONNECTION
            or inspect.getattr_static(pool, '_acquire', None) is not _REAL_SQLITE_POOL_ACQUIRE
            or inspect.getattr_static(pool, '_open', None) is not _REAL_SQLITE_POOL_OPEN
        ):
            return False
        effective_path = getattr(repo, 'path', None) if repo_path is None else repo_path
        if effective_path is not None:
            pool_path = inspect.getattr_static(pool, 'path', _MISSING)
            if pool_path is not _MISSING:
                try:
                    expected = _coerce_fs_path(effective_path).expanduser().resolve()
                    actual = _coerce_fs_path(pool_path).expanduser().resolve()
                except (OSError, ValueError, TypeError):
                    return True
                if actual != expected:
                    return False
    return True


def _readonly_session_epochs(owner_id: str, session_ids: set[str]) -> dict[str, int]:
    """Read session deletion epochs strictly read-only without creating files or WAL."""
    repo = sessions.repository
    if not session_ids or repo is None:
        return {}
    repo_path = getattr(repo, 'path', None)
    if (
        repo_path is None
        or _is_memory_sqlite_path(repo_path)
        or not _uses_default_session_context_epoch(repo, repo_path)
    ):
        return {sid: int(repo.context_epoch(owner_id, sid)) for sid in session_ids}
    sess_path = _coerce_fs_path(repo_path)
    if not _probe_regular_file(sess_path):
        return {sid: 0 for sid in session_ids}
    epochs = {sid: 0 for sid in session_ids}
    ordered = sorted(session_ids)
    with _open_readonly_sqlite(sess_path) as sconn:
        for start in range(0, len(ordered), 500):
            batch = ordered[start:start + 500]
            placeholders = ','.join('?' for _ in batch)
            query = (
                f'SELECT session_id, epoch FROM session_epochs '
                f'WHERE owner_id = ? AND session_id IN ({placeholders})'
            )
            for row in sconn.execute(query, (owner_id, *batch)):
                epochs[row['session_id']] = int(row['epoch'] or 0)
    return epochs


def _job_attention_summary(owner_id: str) -> dict:
    counts = {'active': 0, 'resumable': 0, 'attention_required': 0}
    try:
        raw_job_path = (
            getattr(getattr(_jobs, 'store', None), 'path', cfg.JOB_STORE_PATH)
            if _jobs is not None
            else cfg.JOB_STORE_PATH
        )
        job_path = _coerce_fs_path(raw_job_path)
        has_job_db = _probe_regular_file(job_path)
    except (OSError, ValueError, TypeError) as exc:
        return {
            'counts': counts,
            'store_initialized': True,
            'status': 'unavailable',
            'error_code': type(exc).__name__,
        }
    if not has_job_db:
        return {'counts': counts, 'store_initialized': False}
    try:
        with _open_readonly_sqlite(job_path) as conn:
            rows = conn.execute(
                """SELECT status, cancel_requested, attempt, error_code, session_id,
                          json_extract(request, '$.session_id') AS req_session_id,
                          json_extract(request, '$._session_epoch') AS req_epoch,
                          json_type(checkpoint, '$.safe') AS checkpoint_safe_type,
                          json_extract(checkpoint, '$.context_epoch') AS checkpoint_epoch
                   FROM jobs
                   WHERE owner = ? AND status != 'succeeded'""",
                (owner_id,),
            ).fetchall()
        session_ids = {
            sid
            for row in rows
            for sid in (row['req_session_id'] or row['session_id'],)
            if isinstance(sid, str) and sid
        }
        epoch_cache = _readonly_session_epochs(owner_id, session_ids)
    except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
        return {
            'counts': counts,
            'store_initialized': True,
            'status': 'unavailable',
            'error_code': type(exc).__name__,
        }

    for row in rows:
        status = row['status']
        cancel_requested = bool(row['cancel_requested'])
        error_code = row['error_code']
        sid = row['req_session_id'] or row['session_id']
        session_invalidated = False
        if isinstance(sid, str) and sid and sessions.repository is not None:
            req_epoch = row['req_epoch']
            ckpt_epoch = row['checkpoint_epoch']
            original = req_epoch if req_epoch is not None else (ckpt_epoch if ckpt_epoch is not None else 0)
            if original != epoch_cache.get(sid, 0):
                session_invalidated = True
        if session_invalidated:
            status = 'cancelled'
            resumable = False
            block_reason = 'session_invalidated'
            error_code = 'session_invalidated'
        else:
            recoverable = status in JOB_RECOVERABLE_STATES
            if recoverable:
                block_reason = job_resume_block_reason(
                    error_code=error_code,
                    attempt=row['attempt'] or 0,
                    checkpoint_safe=row['checkpoint_safe_type'] == 'true',
                )
                resumable = block_reason is None
            else:
                resumable = False
                block_reason = None
        info = describe_job_state({
            'status': status,
            'cancel_requested': cancel_requested,
            'resumable': resumable,
            'resume_block_reason': block_reason,
            'error_code': error_code,
        })
        if status in JOB_ACTIVE_STATES:
            counts['active'] += 1
        if resumable:
            counts['resumable'] += 1
        if info.get('requires_human_attention'):
            counts['attention_required'] += 1
    return {'counts': counts, 'store_initialized': True}


def _readonly_legacy_chroma_count() -> int | None:
    """Count rows in a legacy pre-manifest Chroma collection strictly read-only.

    Returns None if chroma.sqlite3 cannot be probed/read safely or contains
    data in an unrecognized table layout.
    """
    try:
        base_dir = _coerce_fs_path(cfg.CHROMA_PERSIST_DIR)
        chroma_db = base_dir / 'chroma.sqlite3'
        if not _probe_regular_file(chroma_db):
            return 0
        if chroma_db.stat().st_size == 0:
            return 0
    except (OSError, ValueError, TypeError):
        return None
    try:
        with _open_readonly_sqlite(chroma_db) as conn:
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if not {'collections', 'segments', 'embeddings'}.issubset(tables):
                user_tables = [name for name in sorted(tables) if not name.startswith('sqlite_')]
                for table in user_tables:
                    quoted = '"' + table.replace('"', '""') + '"'
                    if conn.execute(f'SELECT 1 FROM {quoted} LIMIT 1').fetchone() is not None:
                        return None
                return 0
            row = conn.execute(
                """SELECT COUNT(*)
                   FROM embeddings e
                   JOIN segments s ON s.id = e.segment_id
                   JOIN collections c ON c.id = s.collection
                   WHERE c.name = ?""",
                (cfg.CHROMA_COLLECTION,),
            ).fetchone()
            return int(row[0] or 0) if row is not None else 0
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return None


def _readonly_index_summary() -> dict:
    """Inspect active index manifest (or legacy Chroma SQLite) strictly read-only."""
    from core import index_manifest
    try:
        _coerce_fs_path(cfg.CHROMA_PERSIST_DIR)
        manifest = index_manifest.read_active_manifest(validate_compatibility=False)
    except Exception as exc:
        return {'status': 'unavailable', 'error_code': type(exc).__name__}
    if manifest is None:
        try:
            legacy_count = _readonly_legacy_chroma_count()
        except Exception as exc:
            return {'status': 'unavailable', 'error_code': type(exc).__name__}
        if legacy_count is None:
            return {'status': 'unavailable', 'error_code': 'LegacyIndexUnreadable'}
        if legacy_count > 0:
            return {
                'chunk_count': legacy_count,
                'email_count': None,
                'generation': None,
                'requires_rebuild': True,
                'compatibility_status': 'legacy',
            }
        return {
            'chunk_count': 0,
            'email_count': 0,
            'generation': None,
            'requires_rebuild': False,
            'compatibility_status': 'empty',
        }
    try:
        if not isinstance(manifest, dict):
            return {'status': 'unavailable', 'error_code': 'InvalidManifest'}
        config = manifest.get('configuration')
        if not isinstance(config, dict):
            return {'status': 'unavailable', 'error_code': 'InvalidManifest'}
        chunk_count = int(manifest.get('chunk_count') or 0)
        compatible = (
            manifest.get('config_fingerprint') == index_manifest.configuration_fingerprint()
            and config.get('normalize_embeddings') is True
        )
    except Exception as exc:
        return {'status': 'unavailable', 'error_code': type(exc).__name__}
    return {
        'chunk_count': chunk_count,
        'email_count': manifest.get('email_count'),
        'generation': manifest.get('generation'),
        'requires_rebuild': not compatible,
        'compatibility_status': 'compatible' if compatible else 'incompatible',
    }


@app.get('/system/state-summary')
def system_state_summary(identity: Identity = Depends(require_identity)):
    """Secret-free operational state overview across readiness, reranker, approvals, and jobs."""
    try:
        from core.reranker import get_circuit_breaker_state
        ready_state = readiness.snapshot()
        index_summary = _readonly_index_summary() if ready_state.get('status') == 'ready' else None
        ready_info = describe_readiness_state(ready_state, index_summary)
        breaker = get_circuit_breaker_state()
        breaker_info = describe_reranker_circuit_state(breaker)
        approvals_summary = _approval_attention_summary(identity.owner_id)
        jobs_summary = _job_attention_summary(identity.owner_id)
        attention_items = []
        if ready_info['requires_human_attention']:
            first_action = (ready_info.get('allowed_actions') or [{}])[0]
            attention_items.append({
                'machine': 'readiness',
                'state': ready_info['effective_state'],
                'category': ready_info['category'],
                'safe_to_retry': ready_info['safe_to_retry'],
                'next_step': ready_info['next_step'],
                'endpoint': first_action.get('endpoint') or 'GET /ready',
            })
        if approvals_summary.get('status') == 'unavailable':
            attention_items.append({
                'machine': 'approval',
                'state': 'unavailable',
                'category': 'degraded',
                'safe_to_retry': False,
                'error_code': approvals_summary.get('error_code') or 'StoreUnavailable',
                'next_step': '审批存储文件存在但当前只读不可访问（如只读目录 WAL 缺失或文件损坏），无法确认是否存在待审批或待核对项；请检查存储目录权限与数据库完整性。',
                'endpoint': 'GET /agent/approvals',
            })
        if approvals_summary['counts']['unknown']:
            attention_items.append({
                'machine': 'approval',
                'state': 'unknown',
                'category': 'uncertain',
                'count': approvals_summary['counts']['unknown'],
                'safe_to_retry': False,
                'next_step': '存在结果未知的审批，禁止自动重试；请先人工核对草稿并结案。',
                'endpoint': 'GET /agent/approvals?status=unknown',
            })
        if approvals_summary['counts']['executing']:
            attention_items.append({
                'machine': 'approval',
                'state': 'executing',
                'category': 'uncertain',
                'count': approvals_summary['counts']['executing'],
                'safe_to_retry': False,
                'next_step': '存在执行中待核对的审批，禁止自动重试；请确认执行状态并人工核对结案。',
                'endpoint': 'GET /agent/approvals?status=executing',
            })
        if approvals_summary['counts']['pending']:
            attention_items.append({
                'machine': 'approval',
                'state': 'pending',
                'category': 'waiting_human',
                'count': approvals_summary['counts']['pending'],
                'safe_to_retry': False,
                'next_step': '存在待人工审批的高风险草稿请求，请核对后批准或拒绝。',
                'endpoint': 'GET /agent/approvals?status=pending',
            })
        if jobs_summary.get('status') == 'unavailable':
            attention_items.append({
                'machine': 'job',
                'state': 'unavailable',
                'category': 'degraded',
                'safe_to_retry': False,
                'error_code': jobs_summary.get('error_code') or 'StoreUnavailable',
                'next_step': '后台任务存储文件存在但当前只读不可访问（如只读目录 WAL 缺失或文件损坏），无法确认是否存在中断或待恢复任务；请检查存储目录权限与数据库完整性。',
                'endpoint': 'GET /jobs',
            })
        if jobs_summary['counts']['attention_required']:
            attention_items.append({
                'machine': 'job',
                'category': 'degraded',
                'count': jobs_summary['counts']['attention_required'],
                'resumable': jobs_summary['counts']['resumable'],
                'next_step': '存在中断或未完成的后台任务，请核对检查点状态后再决定是否恢复。',
                'endpoint': 'GET /jobs',
            })
        if breaker_info['requires_human_attention']:
            attention_items.append({
                'machine': 'reranker_circuit',
                'category': breaker_info['category'],
                'safe_to_retry': breaker_info['safe_to_retry'],
                'next_step': breaker_info['next_step'],
            })
        readiness_payload = {**ready_state, 'state_info': ready_info}
        if index_summary is not None:
            readiness_payload['index'] = index_summary
        return {
            'readiness': readiness_payload,
            'reranker_circuit': {**breaker, 'state_info': breaker_info},
            'approvals': approvals_summary,
            'jobs': jobs_summary,
            'attention_required': bool(attention_items),
            'attention_items': attention_items,
            'active_requests': admission.active,
            'state_machines_catalog_url': '/system/state-machines',
        }
    except Exception as exc:
        raise _safe_error(exc) from None


def _session_material(owner, sid, query, *, memory=None, context=None, state=None):
    from core.session_context import assemble_session_context
    from core.context_contracts import TrustedScope
    started = time.perf_counter()
    if state is None:
        state = sessions.context_state(owner, sid) if sessions.repository else {}
    # The user request is kept verbatim in the model call. Derived history is
    # supplied only from this backend-bound session; request.context cannot
    # select an owner, history repository or remembered execution permission.
    if not cfg.ENABLE_CONTEXT_OPTIMIZATION:
        import re
        terms = list(dict.fromkeys(re.findall(r'[A-Za-z0-9_-]{3,}|[\u4e00-\u9fff]{2,8}',query)))[:3]
        matches = {}
        for term in terms:
            for row in sessions.search_history(owner,sid,term,limit=5):
                matches[row['turn_id']] = row
        return assemble_session_context(state.get('facts', []), list(matches.values()))
    matches = sessions.search_history(owner, sid, query[:500], limit=cfg.CONTEXT_HISTORY_LIMIT,
                                      task_id=state.get('task_id') if sessions.repository else None)
    recent_ids = getattr(memory.to_messages(), 'turn_ids', []) if memory is not None else []
    material = assemble_session_context(state.get('facts', []), matches,
        scope=TrustedScope(owner, sid, context.run_id if context else None),
        task_state=state.get('task_state'), summary=state.get('summary'),
        recent_turn_ids=recent_ids, user_events=state.get('user_events', []), current_request=query,
        char_limit=cfg.CONTEXT_MATERIAL_CHAR_LIMIT, token_limit=cfg.CONTEXT_MATERIAL_TOKEN_LIMIT)
    material.update(session_revision=state.get('revision', 0), deletion_epoch=state.get('deletion_epoch', 0),
                    task_id=state.get('task_id'), history_search_ms=round((time.perf_counter()-started)*1000, 3))
    if state.get('required_omissions'):
        material['external_required_omissions']=list(state['required_omissions'])
        material['required_omissions']=[*material.get('required_omissions',[]),*state['required_omissions']]
        material['omissions']=[*material.get('omissions',[]),*state['required_omissions']]
        material['omitted_count']=len(material['omissions'])
    if sessions.repository:
        material['history_retrieval']=dict(getattr(sessions.repository,'last_history_diagnostics',{}))
    return material


def _summary_generate(*, payload, budget=None):
    """Optional semantic call shares the active request deadline and usage cap."""
    from core.model_clients import create_completion, get_model_client
    from core.session_summary import SUMMARY_PROMPT
    response = create_completion(get_model_client(), stage='session_summary',
        model=_configured_model(), temperature=0,
        max_tokens=cfg.CONTEXT_SUMMARY_MAX_OUTPUT_TOKENS, timeout=cfg.LLM_TIMEOUT,
        messages=[{'role':'system', 'content':SUMMARY_PROMPT},
                  {'role':'user', 'content':json.dumps(payload, ensure_ascii=False)}])
    return _complete_derived_text(response)


def _prepare_session_context(owner, sid, query, memory, context, scope):
    state = None
    created_tool_store = None
    try:
        if sessions.repository:
            context.session_repository = scope.session_repository = sessions.repository
            scope.session_id = sid
            resuming = getattr(context, 'resuming', False)
            mutating = (not resuming) and (
                cfg.ENABLE_CONTEXT_OPTIMIZATION or cfg.ENABLE_CONTEXT_SUMMARY or cfg.ENABLE_CONTEXT_CANDIDATES
            )
            if mutating:
                context.context_epoch = scope.context_epoch = sessions.context_epoch(owner, sid)
            else:
                state = sessions.context_state(owner, sid)
                context.context_epoch = scope.context_epoch = state['deletion_epoch']
            if cfg.ENABLE_CONTEXT_OPTIMIZATION and not resuming:
                sessions.record_current_request(owner, sid, text=query, request_id=context.run_id)
            elif not resuming:
                ensure_session = getattr(sessions, 'ensure_session', None)
                if callable(ensure_session):
                    ensure_session(owner, sid)
            if cfg.ENABLE_CONTEXT_SUMMARY and not resuming:
                outcome = sessions.generate_summary(owner, sid, generate=_summary_generate, budget=context,
                    min_turns=cfg.CONTEXT_SUMMARY_MIN_TURNS, max_attempts=cfg.CONTEXT_SUMMARY_MAX_ATTEMPTS,
                    model_id=_configured_model(),model_revision=cfg.MODEL_REVISION or 'unknown')
                context.context_metrics['summary'] = {key:outcome.get(key) for key in
                    ('status','reason','reused','attempts') if key in outcome}
            if cfg.ENABLE_CONTEXT_CANDIDATES and not resuming:
                outcome=sessions.extract_candidates(owner,sid,generate=_candidate_generate,budget=context,
                    model_id=_configured_model(),model_revision=cfg.MODEL_REVISION or 'unknown')
                context.context_metrics['memory_candidates']={key:outcome.get(key) for key in ('status','reason') if key in outcome}
            if cfg.CONTEXT_TOOL_RESULTS_ENABLED and context.tool_result_store is None:
                from core.tool_results import ToolResultStore
                try:
                    created_tool_store = ToolResultStore(cfg.TOOL_RESULT_STORE_PATH)
                    context.tool_result_store = scope.tool_result_store = created_tool_store
                    setattr(context, '_owns_tool_result_store', True)
                except (OSError, ValueError, sqlite3.Error) as exc:
                    context.context_metrics['result_storage_degraded'] = type(exc).__name__
            if state is None:
                state = sessions.context_state(owner, sid)
        context.task_context = _session_material(owner, sid, query, memory=memory, context=context, state=state)
    except BaseException:
        if created_tool_store is not None:
            created_tool_store.close()
            if context.tool_result_store is created_tool_store:
                context.tool_result_store = None
            if scope.tool_result_store is created_tool_store:
                scope.tool_result_store = None
            setattr(context, '_owns_tool_result_store', False)
        raise


def _candidate_generate(*, payload, budget=None):
    from core.model_clients import create_completion,get_model_client
    from core.session_candidates import CANDIDATE_PROMPT
    response=create_completion(get_model_client(),stage='context_candidates',model=_configured_model(),
        temperature=0,max_tokens=cfg.CONTEXT_CANDIDATE_MAX_OUTPUT_TOKENS,timeout=cfg.LLM_TIMEOUT,
        messages=[{'role':'system','content':CANDIDATE_PROMPT},
                  {'role':'user','content':json.dumps(payload,ensure_ascii=False)}])
    return _complete_derived_text(response)


def _complete_derived_text(response):
    from core.model_outcomes import text_from_choice
    value=text_from_choice(response.choices[0] if response.choices else None)
    if outcome_metadata(value)['completion_status']!='complete':
        raise ModelOutputError(str(value),finish_reason=getattr(value,'finish_reason',None))
    return str(value)


def _bounded_endpoint(function):
    from functools import wraps
    @wraps(function)
    def bounded(*args,**kwargs):
        try:
            with admission.slot():
                return function(*args,**kwargs)
        except Exception as exc:
            raise _safe_error(exc) from None
    return bounded


@app.post('/index', response_model=IndexResponse)
@_bounded_endpoint
def index_emails(request: Optional[IndexRequest] = Body(None), identity: Identity = Depends(require_identity)):
    try:
        from core.ingestion import prepare_email_chunks
        from core.index_metrics import collect_index_metrics
        raw_data_path = request.data_path if request else None
        resolved_path = resolve_index_data_path(raw_data_path, must_exist=raw_data_path is not None)
        with collect_index_metrics() as report:
            emails, chunks = prepare_email_chunks(resolved_path if raw_data_path is not None else None)
            try:
                email_count = len(emails)
                count = index_chunks(chunks)
            finally:
                close = getattr(emails,'close',None)
                if close:
                    close()
        if report.outcome != 'unchanged':
            from core.retriever import invalidate_bm25_cache
            invalidate_bm25_cache()
        message = ('Index unchanged' if report.outcome == 'unchanged'
                   else f'Indexed {email_count} emails into {count} chunks')
        return IndexResponse(success=True, message=message, count=count, index_metrics=report.to_dict())
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        raise HTTPException(409, 'Invalid input or operation conflicts with current state') from None
    except Exception as exc:
        raise _safe_error(exc) from None


@app.post('/index/clear')
@_bounded_endpoint
def clear_index(identity: Identity = Depends(require_identity)):
    try:
        from core.index_metrics import collect_index_metrics
        with collect_index_metrics() as report:
            clear_collection()
        if report.outcome != 'unchanged':
            from core.retriever import invalidate_bm25_cache
            invalidate_bm25_cache()
        return {'success':True,'message':'Index already empty' if report.outcome=='unchanged' else 'Index cleared',
                'index_metrics':report.to_dict()}
    except Exception as exc:
        raise _safe_error(exc) from None


@app.get('/index/status')
def index_status(identity: Identity = Depends(require_identity)):
    try:
        return get_collection_stats()
    except Exception as exc:
        raise _safe_error(exc) from None


def _recorded_evidence(metadata, context, answer):
    """Keep actual prompt ranges distinct from retrieved candidate documents."""
    refs=[]
    for ref in [*(metadata.get('model_visible_evidence') or []),*context.generation_evidence_refs]:
        if ref not in refs:
            refs.append(ref)
    metadata['model_visible_evidence']=refs
    metadata.setdefault('sources_kind','retrieved_candidates')
    metadata.setdefault('cited_evidence',[ref for ref in refs
        if f"[{ref['email_id']}#{ref['chunk_id']}]" in answer])
    return refs


def _direct_chat_reply(request, owner, *, classified_out: dict | None = None):
    direct = direct_general_response(request.query)
    if direct is not None:
        return direct
    from agents.mailbox_status_agent import direct_mailbox_status_response
    if classified_out is None:
        return direct_mailbox_status_response(request, owner)
    return direct_mailbox_status_response(request, owner, classified_out=classified_out)


def _coerce_intent(value):
    from models.schemas import IntentType
    if isinstance(value, IntentType):
        return value
    if isinstance(value, str):
        return IntentType(value)
    return value


def _accepts_kwarg(fn, name: str) -> bool:
    import inspect
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _active_route():
    import agents.coordinator as coordinator_mod
    if route is not _REAL_ROUTE:
        return route
    return coordinator_mod.route


def _active_classify_intent():
    import agents.coordinator as coordinator_mod
    if classify_intent is not _REAL_CLASSIFY_INTENT:
        return classify_intent
    return coordinator_mod.classify_intent


def _active_plan_query():
    import agents.coordinator as coordinator_mod
    if plan_query is not _REAL_PLAN_QUERY:
        return plan_query
    return coordinator_mod.plan_query


def _call_classify_intent(fn, query, history):
    raw = fn(query, history=history) if _accepts_kwarg(fn, 'history') else fn(query)
    return _coerce_intent(raw)


def _call_plan_query(fn, query, history, *, allow_filters: bool = True):
    kwargs = {}
    if _accepts_kwarg(fn, 'history'):
        kwargs['history'] = history
    if not allow_filters and _accepts_kwarg(fn, 'allow_filters'):
        kwargs['allow_filters'] = False
    return fn(query, **kwargs)


def _resolve_cached_classification(classified, history, task_context):
    """Apply context-consistency guard to pre-context classification from _direct_chat_reply().

    Reuse full pre-context QueryPlan ONLY when neither conversation ``history``
    nor ``task_context`` carries session material (``text`` or
    ``required_omissions``). Otherwise keep only ``intent`` so downstream
    retrieval extracts filters with the full session context.
    """
    if not isinstance(classified, dict):
        return None, None
    plan = classified.get('plan')
    intent = classified.get('intent')
    if plan is not None:
        if intent is None:
            intent = getattr(plan, 'intent', None)
        has_context = bool(
            history
            or (
                isinstance(task_context, dict)
                and (task_context.get('text') or task_context.get('required_omissions'))
            )
        )
        if has_context:
            return intent, None
        return intent, plan
    return intent, None


def _can_forward_plan_filters(pipeline_mod) -> bool:
    return (
        pipeline_mod.extract_filters is pipeline_mod._REAL_EXTRACT_FILTERS
        and pipeline_mod.rewrite_query is pipeline_mod._REAL_REWRITE_QUERY
        and pipeline_mod.retrieve is pipeline_mod._REAL_RETRIEVE
    )


def _specialist_plan_kwargs(plan, pipeline_mod, underlying_retrieve) -> dict:
    if plan is None or not _can_forward_plan_filters(pipeline_mod):
        return {}
    kwargs = {}
    if plan.filters is not None:
        kwargs['filters'] = plan.filters
    if plan.rewritten_query is not None and _accepts_kwarg(underlying_retrieve, 'rewritten_query'):
        kwargs['rewritten_query'] = plan.rewritten_query
    if plan.reference_time is not None and _accepts_kwarg(underlying_retrieve, 'reference_time'):
        kwargs['reference_time'] = plan.reference_time
    return kwargs


def _start_specialist_stream(intent, request, memory, plan, pipeline_mod):
    """Return an AgentStreamHandle for ANALYZE/SUMMARIZE/WRITE_REPLY when unpatched, else None."""
    from models.schemas import IntentType
    if _active_route() is not _REAL_ROUTE:
        return None
    if intent == IntentType.ANALYZE:
        import agents.analyzer_agent as analyzer_mod
        if getattr(analyzer_mod.AnalyzerAgent, 'run', None) is not analyzer_mod._REAL_RUN:
            return None
        return analyzer_mod.AnalyzerAgent().stream_run(request, memory=memory)
    if intent == IntentType.SUMMARIZE:
        import agents.summarizer_agent as summarizer_mod
        if getattr(summarizer_mod.SummarizerAgent, 'run', None) is not summarizer_mod._REAL_RUN:
            return None
        kwargs = _specialist_plan_kwargs(plan, pipeline_mod, summarizer_mod.retrieve)
        return summarizer_mod.SummarizerAgent().stream_run(request, memory=memory, **kwargs)
    if intent == IntentType.WRITE_REPLY:
        import agents.writer_agent as writer_mod
        if (
            getattr(writer_mod.WriterAgent, 'run', None) is not writer_mod._REAL_RUN
            or writer_mod.draft_reply_for_email is not writer_mod._REAL_DRAFT_REPLY
        ):
            return None
        kwargs = _specialist_plan_kwargs(plan, pipeline_mod, writer_mod.retrieve)
        return writer_mod.WriterAgent().stream_run(request, memory=memory, **kwargs)
    return None


def _close_stream_iterator(stream_iter) -> None:
    close = getattr(stream_iter, 'close', None)
    if not close:
        return
    active_error = sys.exc_info()[0] is not None
    try:
        close()
    except Exception as exc:
        if not active_error:
            raise
        logger.warning('Stream iterator cleanup failed error_type=%s', type(exc).__name__)


def _invoke_route(req, memory, cached_intent=None, cached_plan=None):
    target = _active_route()
    kwargs = {}
    if cached_intent is not None and _accepts_kwarg(target, 'intent'):
        kwargs['intent'] = cached_intent
    if cached_plan is not None and _accepts_kwarg(target, 'plan'):
        kwargs['plan'] = cached_plan
    return target(req, memory=memory, **kwargs)


def _chat_turn(request, identity, runner, *, context=None, admitted=False, classified_out=None, wrap_errors=True):
    session_id = request.session_id or (str(uuid.uuid5(uuid.NAMESPACE_URL,identity.owner_id+':'+request.operation_key))
        if request.operation_key else str(uuid.uuid4()))
    request = request.model_copy(update={'session_id': session_id})
    try:
        context = context or RunContext(owner_id=identity.owner_id, session_id=session_id,
                             deadline=time.monotonic()+cfg.AGENT_RUN_TIMEOUT,
                             context_char_limit=cfg.AGENT_CONTEXT_CHAR_LIMIT)
        scope = ExecutionScope(owner_id=identity.owner_id, operation_key=request.operation_key)
        from contextlib import nullcontext
        failure = None
        try:
            with (nullcontext() if admitted else admission.slot()), use_execution_scope(scope), use_run_context(context), sessions.turn(identity.owner_id, session_id) as memory:
                try:
                    remaining_timeout(cfg.LLM_TIMEOUT)
                    direct = None if context.resuming else _direct_chat_reply(
                        request, identity.owner_id, classified_out=classified_out
                    )
                    if direct is None:
                        _prepare_session_context(identity.owner_id,session_id,request.query,memory,context,scope)
                        remaining_timeout(cfg.LLM_TIMEOUT)
                    response = finalize_response(direct if direct is not None else runner(request, memory))
                    if context.cancel_event is not None and context.cancel_event.is_set():
                        response.metadata.update(status='cancelled', completion_status='incomplete')
                except Exception as exc:
                    failure = exc
                    response = AgentResponse(answer=str(getattr(exc,'partial_text','')),
                        metadata=getattr(exc,'metadata',None) or {'status':'cancelled' if isinstance(exc,RunCancelled) else 'error','completion_status':'error'})
                response.metadata = {**(response.metadata or {}), 'session_id':session_id,'run_id':response.metadata.get('run_id',context.run_id)}
                response.metadata['session_context'] = {key:value for key,value in (context.task_context or {}).items() if key!='text'}
                response.metadata.setdefault('context_metrics',dict(context.context_metrics))
                response.metadata['model_usage'] = model_metrics_snapshot(context)
                refs = _recorded_evidence(response.metadata,context,response.answer)
                turn_id = memory.append_turn(request.query,response.answer,response.metadata,
                    include_in_context=(can_commit_answer(response.answer,response.metadata)
                                        and not response.metadata.get('exclude_from_model_context')),evidence_refs=refs)
                response.metadata['turn_id'] = turn_id
                response.metadata['state_info'] = describe_agent_run_state(response.metadata)
        finally:
            _close_owned_tool_result_store(context)
        if failure is not None:
            raise failure
        return response
    except Exception as exc:
        if not wrap_errors:
            raise
        raise _safe_error(exc) from None


@app.post('/chat', response_model=AgentResponse)
def chat(request: AgentRequest, identity: Identity = Depends(require_identity)):
    classified = {}

    def _run_chat(req, memory):
        import core.pipeline as pipeline_mod
        from agents.runtime import current_run
        run = current_run()
        history = memory.to_messages() if memory is not None else None
        task_context = getattr(run, 'task_context', None) if run is not None else None
        cached_intent, cached_plan = _resolve_cached_classification(classified, history, task_context)
        if cached_plan is not None and not _can_forward_plan_filters(pipeline_mod):
            cached_plan = None
        return _invoke_route(req, memory, cached_intent=cached_intent, cached_plan=cached_plan)

    return _chat_turn(
        request,
        identity,
        _run_chat,
        classified_out=classified,
    )


@app.post('/chat/agent', response_model=AgentResponse)
def chat_agent(request: AgentRequest, identity: Identity = Depends(require_identity)):
    from agents.agent_loop import run_agent_loop
    return _chat_turn(request, identity, lambda req, memory: run_agent_loop(
        req, memory=memory, owner_id=identity.owner_id, session_id=req.session_id))


@app.post('/chat/graph', response_model=AgentResponse)
def chat_graph(request: AgentRequest, identity: Identity = Depends(require_identity)):
    def invoke(req, memory):
        try:
            from agents.graph_workflow import run_graph
            return run_graph(req, memory=memory)
        except ImportError:
            raise HTTPException(503, 'Graph mode requires the optional graph dependencies') from None
    return _chat_turn(request, identity, invoke)


@app.post('/chat/stream')
async def chat_stream(request: AgentRequest, identity: Identity = Depends(require_identity)):
    """Bounded SSE chat stream; a provider already running may finish after disconnect."""
    import core.pipeline as pipeline_mod
    import agents.retriever_agent as retriever_mod
    from core.generator import stream_generate
    from models.schemas import IntentType
    session_id = request.session_id or (str(uuid.uuid5(uuid.NAMESPACE_URL,identity.owner_id+':'+request.operation_key))
        if request.operation_key else str(uuid.uuid4()))
    request = request.model_copy(update={'session_id': session_id})
    stopped = threading.Event()
    events = queue.Queue(maxsize=128)
    deadline = time.monotonic() + cfg.AGENT_RUN_TIMEOUT

    def emit(event):
        while not stopped.is_set() and time.monotonic() < deadline:
            try:
                events.put(event, timeout=.1)
                return True
            except queue.Full:
                pass
        stopped.set()
        return False

    stream_entry = [stopped, None]

    def producer():
        context = None
        try:
            context = RunContext(owner_id=identity.owner_id, session_id=session_id, deadline=deadline,
                                 context_char_limit=cfg.AGENT_CONTEXT_CHAR_LIMIT,cancel_event=stopped)
            scope = ExecutionScope(owner_id=identity.owner_id, operation_key=request.operation_key)
            with admission.slot(), use_execution_scope(scope), use_run_context(context), sessions.turn(identity.owner_id, session_id) as memory:
                answer, sources, error = '', [], None
                metadata = {'status':'incomplete','completion_status':'incomplete'}
                active_base_metadata = {}
                specialist_handle = None
                specialist_completed = False
                try:
                    remaining_timeout(cfg.LLM_TIMEOUT)
                    classified = {}
                    direct = _direct_chat_reply(request, identity.owner_id, classified_out=classified)
                    plan = None
                    history = None
                    if direct is None:
                        _prepare_session_context(identity.owner_id,session_id,request.query,memory,context,scope)
                        history = memory.to_messages()
                        remaining_timeout(cfg.LLM_TIMEOUT)
                        intent, plan = _resolve_cached_classification(classified, history, context.task_context)
                        if plan is not None and not _can_forward_plan_filters(pipeline_mod):
                            plan = None
                        if intent is None:
                            active_classify = _active_classify_intent()
                            active_plan_query = _active_plan_query()
                            use_planner = (
                                bool(getattr(cfg, 'ENABLE_UNIFIED_QUERY_PLANNER', True))
                                and active_classify is _REAL_CLASSIFY_INTENT
                            )
                            if use_planner:
                                plan = _call_plan_query(
                                    active_plan_query,
                                    request.query,
                                    history,
                                    allow_filters=_can_forward_plan_filters(pipeline_mod),
                                )
                                intent = _coerce_intent(plan.intent)
                            else:
                                intent = _call_classify_intent(active_classify, request.query, history)
                        else:
                            intent = _coerce_intent(intent)
                    else:
                        intent = _coerce_intent(direct.intent)
                    if not emit({'intent': intent.value, 'session_id': session_id}):
                        return
                    if (
                        direct is None
                        and plan is not None
                        and plan.filter_error
                        and intent in _RETRIEVAL_INTENTS
                        and _can_forward_plan_filters(pipeline_mod)
                    ):
                        raise ValueError(plan.filter_error)
                    if intent == IntentType.RETRIEVE:
                        use_retriever_prepare = (
                            plan is not None
                            and (
                                plan.filters is not None
                                or plan.rewritten_query is not None
                                or plan.reference_time is not None
                            )
                            and _can_forward_plan_filters(pipeline_mod)
                            and retriever_mod.retrieve is pipeline_mod._REAL_RETRIEVE
                            and getattr(retriever_mod.RetrieverAgent, 'run', None) is retriever_mod._REAL_RUN
                        )
                        if use_retriever_prepare:
                            contexts = retriever_mod.RetrieverAgent().prepare_contexts(
                                request.query,
                                filters=plan.filters,
                                history=history,
                                rewritten_query=plan.rewritten_query,
                                reference_time=plan.reference_time,
                            )
                        else:
                            contexts = pipeline_mod.retrieve(request.query, history=history)
                        sources = [item.model_dump() for item in contexts]
                        remaining_timeout(cfg.LLM_TIMEOUT)
                        stream = stream_generate(request.query, contexts, history=history)
                        try:
                            for token in stream:
                                answer += token
                                if not emit({'token': token}):
                                    return
                        finally:
                            _close_stream_iterator(stream)
                        metadata = outcome_metadata(answer)
                    elif direct is None and intent in (IntentType.ANALYZE, IntentType.SUMMARIZE, IntentType.WRITE_REPLY):
                        remaining_timeout(cfg.LLM_TIMEOUT)
                        specialist_handle = _start_specialist_stream(intent, request, memory, plan, pipeline_mod)
                        if specialist_handle is not None:
                            active_base_metadata = dict(specialist_handle.base_metadata or {})
                            metadata = {**active_base_metadata, 'status': 'incomplete', 'completion_status': 'incomplete'}
                            sources = [item.model_dump() for item in (specialist_handle.sources or [])]
                            try:
                                remaining_timeout(cfg.LLM_TIMEOUT)
                                for token in specialist_handle.tokens:
                                    answer += token
                                    if not emit({'token': token}):
                                        return
                            finally:
                                _close_stream_iterator(specialist_handle.tokens)
                            response = finalize_response(specialist_handle.finish(answer))
                            answer, metadata = response.answer, response.metadata
                            sources = [item.model_dump() for item in response.sources]
                            specialist_completed = True
                        else:
                            route_plan = plan if _can_forward_plan_filters(pipeline_mod) else None
                            response = finalize_response(
                                _invoke_route(request, memory, cached_intent=intent, cached_plan=route_plan)
                            )
                            answer, metadata = response.answer, response.metadata
                            sources = [item.model_dump() for item in response.sources]
                            if not emit({'token': answer}):
                                return
                    else:
                        remaining_timeout(cfg.LLM_TIMEOUT)
                        if direct is not None:
                            response = finalize_response(direct)
                        else:
                            route_plan = plan if _can_forward_plan_filters(pipeline_mod) else None
                            response = finalize_response(
                                _invoke_route(request, memory, cached_intent=intent, cached_plan=route_plan)
                            )
                        answer, metadata = response.answer, response.metadata
                        sources = [item.model_dump() for item in response.sources]
                        if not emit({'token': answer}):
                            return
                except ModelOutputError as exc:
                    answer = str(exc.partial_text) or answer
                    metadata = {**active_base_metadata, **exc.metadata}
                    error = str(exc)
                except Exception as exc:
                    metadata = {
                        **active_base_metadata,
                        'status': 'cancelled' if isinstance(exc, RunCancelled) else 'error',
                        'completion_status': 'error',
                    }
                    error = _safe_error(exc).detail
                finally:
                    if stopped.is_set() or time.monotonic() >= deadline:
                        metadata.update(status='incomplete',completion_status='incomplete',error_code='stream_interrupted')
                    if specialist_handle is not None and not specialist_completed:
                        metadata.pop('model_visible_evidence', None)
                        refs = []
                    else:
                        refs = _recorded_evidence(metadata,context,answer)
                    metadata.update(session_id=session_id,run_id=context.run_id)
                    metadata.update(context_metrics=dict(context.context_metrics),model_usage=model_metrics_snapshot(context))
                    metadata['session_context'] = {key:value for key,value in (context.task_context or {}).items() if key!='text'}
                    turn_id = memory.append_turn(request.query,answer,metadata,
                        include_in_context=(can_commit_answer(answer,metadata)
                                            and not metadata.get('exclude_from_model_context')),evidence_refs=refs)
                    metadata['turn_id'] = turn_id
                    metadata['state_info'] = describe_agent_run_state(metadata)
            event = {'sources':sources,'session_id':session_id,'metadata':metadata}
            if error:
                event['error'] = error
            emit(event)
            emit('[DONE]')
        except Exception as exc:
            error_metadata = {'status': 'error', 'completion_status': 'error'}
            error_metadata['state_info'] = describe_agent_run_state(error_metadata)
            emit({'error': _safe_error(exc).detail,
                  'metadata': error_metadata, 'session_id': session_id})
            emit('[DONE]')
        finally:
            _close_owned_tool_result_store(context)
            with _active_streams_lock:
                _active_streams.discard(tuple(stream_entry))

    async def event_generator():
        worker = threading.Thread(target=producer, daemon=True, name='email-rag-stream')
        stream_entry[1] = worker
        registered = tuple(stream_entry)
        with _active_streams_lock:
            _active_streams.add(registered)
        try:
            worker.start()
        except BaseException:
            with _active_streams_lock:
                _active_streams.discard(registered)
            raise
        try:
            while time.monotonic() < deadline:
                try:
                    item = await asyncio.to_thread(events.get, True, .2)
                except queue.Empty:
                    if worker.is_alive():
                        continue
                    # The producer may have queued its final events and exited
                    # after get() timed out but before this coroutine resumed.
                    try:
                        item = events.get_nowait()
                    except queue.Empty:
                        break
                if item == '[DONE]':
                    yield 'data: [DONE]\n\n'
                    return
                yield f'data: {json.dumps(item, ensure_ascii=False)}\n\n'
            timeout_metadata = {
                'status': 'timeout' if time.monotonic() >= deadline else 'error',
                'completion_status': 'incomplete',
            }
            timeout_metadata['state_info'] = describe_agent_run_state(timeout_metadata)
            timeout_event = {
                'error': 'Stream stopped or timed out',
                'metadata': timeout_metadata,
                'session_id': session_id,
            }
            yield f'data: {json.dumps(timeout_event, ensure_ascii=False)}\n\n'
        finally:
            stopped.set()
    return StreamingResponse(
        event_generator(),
        media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


@app.delete('/chat/history')
def clear_history(session_id: str = Query(..., min_length=1, max_length=128), identity: Identity = Depends(require_identity)):
    try:
        # Tombstone first. Cross-database cleanup is deliberately idempotent;
        # a partial cleanup cannot grant access to an old epoch or restart it.
        sessions.clear(identity.owner_id, session_id, invalidate_active=True)
        cleanup=[]
        try:
            if _jobs is not None:
                _jobs.invalidate_session(identity.owner_id,session_id)
            elif os.path.isfile(cfg.JOB_STORE_PATH):
                with closing(JobStore(cfg.JOB_STORE_PATH)) as job_store:
                    job_store.invalidate_session(identity.owner_id,session_id)
        except Exception as exc:
            cleanup.append({'component':'jobs','error_code':type(exc).__name__})
        try:
            if os.path.isfile(cfg.TOOL_RESULT_STORE_PATH):
                from core.tool_results import ToolResultStore
                with closing(ToolResultStore(cfg.TOOL_RESULT_STORE_PATH)) as result_store:
                    result_store.delete_session(identity.owner_id,session_id)
        except Exception as exc:
            cleanup.append({'component':'tool_results','error_code':type(exc).__name__})
        return {'success': not cleanup, 'session_id': session_id, 'history_inaccessible':True,
                'cleanup_pending':cleanup}
    except Exception as exc:
        raise _safe_error(exc) from None


@app.get('/chat/sessions')
def list_sessions(limit: int = Query(50,ge=1,le=100), offset: int = Query(0,ge=0),
                  identity: Identity = Depends(require_identity)):
    return sessions.list_sessions_page(identity.owner_id,limit=limit,offset=offset)


@app.get('/chat/history')
def get_history(session_id: str = Query(...,min_length=1,max_length=128),
                after: int = Query(0,ge=0), limit: int = Query(50,ge=1,le=100),
                identity: Identity = Depends(require_identity)):
    return sessions.history(identity.owner_id,session_id,after=after,limit=limit)


@app.get('/chat/history/search')
def search_history(session_id: str = Query(...,min_length=1,max_length=128),
                   query: str = Query(...,min_length=1,max_length=200),
                   limit: int = Query(20,ge=1,le=100), identity: Identity = Depends(require_identity)):
    return {'turns':sessions.search_history(identity.owner_id,session_id,query,limit=limit)}


@app.get('/chat/history/summary')
def history_summary(session_id: str = Query(...,min_length=1,max_length=128),
                    after: int = Query(0,ge=0), limit: int = Query(20,ge=1,le=100),
                    identity: Identity = Depends(require_identity)):
    return sessions.summary(identity.owner_id,session_id,after=after,limit=limit)


@app.get('/chat/facts')
def get_task_facts(session_id: str = Query(...,min_length=1,max_length=128),
                   include_history: bool = Query(False),
                   identity: Identity = Depends(require_identity)):
    return {'facts':sessions.task_facts(identity.owner_id,session_id,include_history=include_history)}


@app.post('/chat/facts')
def set_task_fact(session_id: str = Body(...,min_length=1,max_length=128),
                  key: str = Body(...,min_length=1,max_length=100),
                  value: str = Body(...,max_length=2000),
                  source_turn_id: str = Body(...,min_length=1,max_length=128),
                  expected_version: int = Body(0,ge=0),
                  scope: Literal['task','session'] = Body('task'),
                  task_id: Optional[str] = Body(None,max_length=128), identity: Identity = Depends(require_identity)):
    try:
        return sessions.set_task_fact(identity.owner_id,session_id,key,value,
                    source_turn_id=source_turn_id,expected_version=expected_version,explicit_user=True,
                    scope=scope,task_id=task_id)
    except Exception as exc:
        raise _safe_error(exc) from None


@app.get('/chat/evidence')
def history_evidence(session_id: str = Query(...,min_length=1,max_length=128),
                     turn_id: Optional[str] = Query(None,max_length=128),
                     identity: Identity = Depends(require_identity)):
    return {'evidence':sessions.evidence_refs(identity.owner_id,session_id,turn_id=turn_id)}


# Read-only evidence endpoints share admission limits with model/index work.
app.include_router(evidence_router(admission, _safe_error))
app.include_router(graph_router(admission, _safe_error))


def _run_background_job(job, cancel_event, progress, checkpoint_callback):
    request = job['request']
    sid = request.get('session_id')
    if job['kind']=='agent' and sessions.repository is not None:
        epoch=sessions.repository.context_epoch(job['owner'],sid)
        stored_epoch=request.get('_session_epoch',(job.get('checkpoint') or {}).get('context_epoch',0))
        if stored_epoch!=epoch:
            raise ValueError('Session was deleted after this task was submitted')
    context = RunContext(owner_id=job['owner'],session_id=sid,run_id=job['id'],
        deadline=time.monotonic()+cfg.AGENT_RUN_TIMEOUT if job['kind']=='agent' else None,
        context_char_limit=cfg.AGENT_CONTEXT_CHAR_LIMIT,cancel_event=cancel_event,
        progress_callback=progress,checkpoint_callback=checkpoint_callback)
    context.resuming = bool(job.get('checkpoint'))
    if job['kind'] == 'imap_sync':
        from api.mailbox_routes import run_mail_sync
        with use_run_context(context):
            return run_mail_sync(job)
    if job['kind'] == 'agent':
        from agents.agent_loop import run_agent_loop
        req = AgentRequest(**request)
        return _chat_turn(req,Identity(job['owner']),lambda r,m:run_agent_loop(r,m,
            owner_id=job['owner'],session_id=sid,checkpoint=job['checkpoint']),
            context=context,admitted=True,wrap_errors=False).model_dump()
    from core.ingestion import prepare_email_chunks
    from core.index_metrics import collect_index_metrics
    with use_run_context(context):
        with collect_index_metrics() as report:
            if job['checkpoint'] and job['checkpoint'].get('generation_id'):
                from core.embedder import resume_index_generation
                count = resume_index_generation(job['checkpoint']['generation_id'])
                result = {'chunk_count':count,'metadata':{'status':'success'}}
            else:
                context.progress('validating')
                raw_data_path = request.get('data_path')
                resolved_path = resolve_index_data_path(raw_data_path, must_exist=raw_data_path is not None)
                try:
                    emails,chunks = prepare_email_chunks(resolved_path if raw_data_path is not None else None)
                except (FileNotFoundError, IsADirectoryError, PermissionError):
                    raise IndexDataPathError('Invalid index data path') from None
                try:
                    email_count = len(emails)
                    count = index_chunks(chunks)
                finally:
                    close = getattr(emails,'close',None)
                    if close:
                        close()
                result = {'email_count':email_count,'chunk_count':count,'metadata':{'status':'success'}}
        if report.outcome != 'unchanged':
            from core.retriever import invalidate_bm25_cache
            invalidate_bm25_cache()
        result['index_metrics'] = report.to_dict()
        return result


def _job_manager():
    global _jobs
    with _jobs_lock:
        if _jobs is None:
            _jobs = JobManager(JobStore(cfg.JOB_STORE_PATH),_run_background_job,
                gate=admission,max_workers=cfg.MAX_BACKGROUND_JOBS)
    return _jobs


app.include_router(mailbox_router(admission, _job_manager))


def _with_job_state(job: dict) -> dict:
    return {**job, 'state_info': describe_job_state(job)}


def _with_approval_state(item: dict) -> dict:
    return {**item, 'state_info': describe_approval_state(item)}


@app.post('/jobs/agent', status_code=202)
def submit_agent_job(request: AgentRequest, identity: Identity = Depends(require_identity)):
    try:
        # Persist identity and logical operation before any model/tool execution.
        operation_key = request.operation_key or str(uuid.uuid4())
        req = request.model_copy(update={'session_id':request.session_id or str(uuid.uuid5(uuid.NAMESPACE_URL,identity.owner_id+':'+operation_key)),
                                         'operation_key':operation_key})
        payload=req.model_dump()
        if sessions.repository is not None:
            payload['_session_epoch']=sessions.repository.context_epoch(identity.owner_id,req.session_id)
        return _with_job_state(_job_manager().submit(identity.owner_id,'agent',payload,req.operation_key))
    except Exception as exc:
        raise _safe_error(exc) from None


@app.post('/jobs/index',status_code=202)
def submit_index_job(request: Optional[IndexRequest] = Body(None), identity: Identity = Depends(require_identity)):
    try:
        raw_data_path = request.data_path if request else None
        resolved_path = resolve_index_data_path(raw_data_path, must_exist=raw_data_path is not None)
        payload = {'data_path': str(resolved_path)} if raw_data_path is not None else {}
        return _with_job_state(_job_manager().submit(identity.owner_id,'index',payload))
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        raise HTTPException(409, 'Invalid input or operation conflicts with current state') from None
    except Exception as exc:
        raise _safe_error(exc) from None


@app.get('/jobs')
def list_jobs(limit: int = Query(25,ge=1,le=100), offset: int = Query(0,ge=0), identity: Identity = Depends(require_identity)):
    page=_job_manager().store.list(identity.owner_id,limit=limit,offset=offset)
    page['jobs']=[_visible_job(identity.owner_id,job['id']) for job in page['jobs']]
    return page


@app.get('/jobs/{job_id}')
def get_job(job_id: str, identity: Identity = Depends(require_identity)):
    try:
        return _visible_job(identity.owner_id,job_id)
    except Exception as exc:
        raise _safe_error(exc) from None


@app.get('/jobs/operations/{operation_key}')
def find_job_operation(operation_key: str, identity: Identity = Depends(require_identity)):
    try:
        job=_job_manager().store.find_operation(identity.owner_id,operation_key)
        return _visible_job(identity.owner_id,job['id'])
    except Exception as exc:
        raise _safe_error(exc) from None


@app.post('/jobs/{job_id}/cancel')
def cancel_job(job_id: str, identity: Identity = Depends(require_identity)):
    try:
        return _with_job_state(_job_manager().cancel(identity.owner_id,job_id))
    except Exception as exc:
        raise _safe_error(exc) from None


@app.post('/jobs/{job_id}/resume',status_code=202)
def resume_job(job_id: str, identity: Identity = Depends(require_identity)):
    try:
        if _visible_job(identity.owner_id,job_id).get('error_code')=='session_invalidated':
            raise ValueError('Session memory was deleted; this job cannot resume')
        return _with_job_state(_job_manager().resume(identity.owner_id,job_id))
    except Exception as exc:
        raise _safe_error(exc) from None


@app.get('/agent/approvals')
def list_agent_approvals(status: Optional[str] = None, limit: int = Query(50,ge=1,le=200),
                        cursor: Optional[str] = Query(None,max_length=1024),
                        include_payload: bool = Query(True), identity: Identity = Depends(require_identity)):
    try:
        with _approval_store() as store:
            page = store.list_page(status=status,owner_id=identity.owner_id,limit=limit,
                                   cursor=cursor,include_payload=include_payload)
        return {'approvals':[_with_approval_state(item) for item in page['items']],
                'next_cursor':page['next_cursor'],'limit':page['limit']}
    except Exception as exc:
        raise _safe_error(exc) from None


@app.post('/agent/approvals/{approval_id}/approve')
@_bounded_endpoint
def approve_agent_action(approval_id: str, reviewer: str = Body('human'), note: str = Body('', max_length=2000),
                         identity: Identity = Depends(require_identity)):
    """Reviewer is accepted for compatibility; the trusted identity is persisted."""
    try:
        provider = create_mail_provider_from_settings()
        with _approval_store() as store:
            result = store.approve(approval_id, reviewer=identity.owner_id, note=note,
                                   owner_id=identity.owner_id, executor=provider.execute_approval)
        return _with_approval_state(result)
    except Exception as exc:
        raise _safe_error(exc) from None


@app.post('/agent/approvals/{approval_id}/reject')
def reject_agent_action(approval_id: str, reviewer: str = Body('human'), note: str = Body('', max_length=2000),
                        identity: Identity = Depends(require_identity)):
    try:
        with _approval_store() as store:
            result = store.reject(approval_id, reviewer=identity.owner_id, note=note, owner_id=identity.owner_id)
        return _with_approval_state(result)
    except Exception as exc:
        raise _safe_error(exc) from None


@app.post('/agent/approvals/{approval_id}/reconcile')
def reconcile_agent_action(approval_id: str,
        outcome: Literal['succeeded', 'not_executed', 'unresolved'] = Body(...),
        evidence: str = Body(..., min_length=1, max_length=2000),
        expected_payload_hash: str = Body(..., pattern=r'^[a-f0-9]{64}$'),
        result: Optional[dict] = Body(None), execution_stopped: bool = Body(False),
        identity: Identity = Depends(require_identity)):
    try:
        with _approval_store() as store:
            reconciled = store.reconcile(approval_id, outcome, evidence,
                reviewer=identity.owner_id, owner_id=identity.owner_id,
                expected_payload_hash=expected_payload_hash, result=result,
                execution_stopped=execution_stopped)
        return _with_approval_state(reconciled)
    except Exception as exc:
        raise _safe_error(exc) from None


@app.get('/agent/mcp-audit')
def list_mcp_audit_events(tool: Optional[str] = None, status: Optional[str] = None,
                          limit: int = Query(100, ge=1, le=500), identity: Identity = Depends(require_identity)):
    events = MCPAuditLogger.load_events(tool=tool, status=status, limit=limit)
    return {'count': len(events), 'events': events}


@app.post('/query', response_model=QueryResponse)
@_bounded_endpoint
def query(request: QueryRequest, identity: Identity = Depends(require_identity)):
    from core.pipeline import retrieve
    from core.generator import generate_answer
    try:
        context = RunContext(owner_id=identity.owner_id, deadline=time.monotonic()+cfg.AGENT_RUN_TIMEOUT,
                             context_char_limit=cfg.AGENT_CONTEXT_CHAR_LIMIT)
        with use_run_context(context):
            results = retrieve(request.query, top_n=request.top_k)
            answer = generate_answer(request.query, results)
            metadata={**outcome_metadata(answer),'run_id':context.run_id,
                'context_metrics':dict(context.context_metrics),'model_usage':model_metrics_snapshot(context)}
            _recorded_evidence(metadata,context,display_text(answer))
            metadata['state_info'] = describe_agent_run_state(metadata)
            return QueryResponse(answer=display_text(answer), sources=results, metadata=metadata)
    except Exception as exc:
        raise _safe_error(exc) from None


def _visible_job(owner,job_id,*,store=None):
    """Tombstones prevent stale private results leaking after partial cleanup."""
    private=(store if store is not None else _job_manager().store).get(owner,job_id,private=True)
    public={key:value for key,value in private.items() if key not in ('request','checkpoint','request_hash','owner')}
    sid=(private.get('request') or {}).get('session_id')
    if sid and sessions.repository is not None:
        epoch=sessions.repository.context_epoch(owner,sid)
        original=(private.get('request') or {}).get('_session_epoch',
                    (private.get('checkpoint') or {}).get('context_epoch',0))
        if original!=epoch:
            public.update(status='cancelled',result=None,progress={},resumable=False,
                          error_code='session_invalidated',resume_block_reason='session_invalidated')
    public['state_info'] = describe_job_state(public)
    return public


def _context_progress(owner, sid):
    if _jobs is not None:
        store = _jobs.store
        owns_store = False
    elif os.path.isfile(cfg.JOB_STORE_PATH):
        store = JobStore(cfg.JOB_STORE_PATH)
        owns_store = True
    else:
        return []
    try:
        return [{key:row.get(key) for key in ('id','kind','status','progress','error_code')}
                for row in (_visible_job(owner,item['id'],store=store) for item in store.session_jobs(owner,sid))]
    finally:
        if owns_store:
            store.close()


def _rebuild_summary(owner, sid):
    if not cfg.ENABLE_CONTEXT_SUMMARY:
        raise HTTPException(409, 'Semantic summary experiment is disabled; deterministic history remains available')
    context=RunContext(owner_id=owner,session_id=sid,deadline=time.monotonic()+cfg.AGENT_RUN_TIMEOUT,
                       context_char_limit=cfg.AGENT_CONTEXT_CHAR_LIMIT)
    with admission.slot(), use_run_context(context):
        result=sessions.generate_summary(owner,sid,generate=_summary_generate,budget=context,force=True,
            min_turns=1,max_attempts=cfg.CONTEXT_SUMMARY_MAX_ATTEMPTS,
            model_id=_configured_model(),model_revision=cfg.MODEL_REVISION or 'unknown')
        return {**result,'model_usage':model_metrics_snapshot(context)}


def _read_stored_result(owner,sid,run_id,result_id,*,start,limit):
    from core.tool_results import ToolResultStore
    if sessions.repository is None or not os.path.isfile(cfg.TOOL_RESULT_STORE_PATH):
        raise KeyError('tool result store unavailable')
    epoch=sessions.repository.context_epoch(owner,sid)
    with closing(ToolResultStore(cfg.TOOL_RESULT_STORE_PATH)) as store:
        page=store.page(result_id,owner=owner,session=sid,run=run_id,
                        epoch=epoch,start=start,limit=limit)
    sessions.repository.validate_context_epoch(owner,sid,epoch)
    return page


app.include_router(context_router(lambda:sessions,_safe_error,progress_provider=_context_progress,
                                  summary_rebuild=_rebuild_summary,result_reader=_read_stored_result))


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('api.main:app', host=cfg.API_HOST, port=cfg.API_PORT)
