import asyncio
import json
import logging
import os
import queue
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import Body, Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.responses import JSONResponse
from models.schemas import AgentRequest, AgentResponse, IndexRequest, IndexResponse, QueryRequest, QueryResponse
from core.loader import load_emails
from core.cleaner import clean_email
from core.chunker import chunk_email
from core.embedder import index_chunks, clear_collection, get_collection_stats, verify_collection_readiness
from core.storage_paths import validate_chroma_path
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
from agents.runtime import RunContext, RunCancelled, ContextBudgetExceeded, use_run_context, remaining_timeout
from core.model_outcomes import ModelOutputError, display_text, outcome_metadata
from api.contracts import can_commit_answer, finalize_response
from agents.execution_scope import ExecutionScope, use_execution_scope
from typing import Literal
import config.settings as cfg
from core.jobs import AdmissionGate, CapacityExceeded, JobStore, JobManager
from api.readiness import Readiness
from core.model_clients import ModelBudgetExceeded,model_metrics_snapshot
from core.run_reference import reference_error_code

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s - %(message)s')
logger = logging.getLogger(__name__)
sessions = SessionStore(cfg.MAX_SESSIONS, cfg.SESSION_TTL_SECONDS,
                        path=cfg.SESSION_STORE_PATH, max_history_turns=cfg.SESSION_CONTEXT_TURNS,
                        max_cached_bytes=cfg.SESSION_CACHE_BYTES)
admission = AdmissionGate(cfg.MAX_ACTIVE_REQUESTS)
_jobs = None
_jobs_lock = threading.Lock()
readiness = Readiness()
_REAL_ROUTE = route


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
            _jobs.stop()
            await asyncio.to_thread(_jobs.wait_idle,5)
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
    return JSONResponse(state,status_code=200 if state['ready'] else 503)


@app.post('/warmup',status_code=202)
def warmup(identity: Identity = Depends(require_identity)):
    try:
        readiness.start(_warm_components)
        return readiness.snapshot()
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
    from core.model_outcomes import text_from_choice
    from core.session_summary import SUMMARY_PROMPT
    response = create_completion(get_model_client(), stage='session_summary',
        model=cfg.DEEPSEEK_MODEL, temperature=0,
        max_tokens=cfg.CONTEXT_SUMMARY_MAX_OUTPUT_TOKENS, timeout=cfg.LLM_TIMEOUT,
        messages=[{'role':'system', 'content':SUMMARY_PROMPT},
                  {'role':'user', 'content':json.dumps(payload, ensure_ascii=False)}])
    return _complete_derived_text(response)


def _prepare_session_context(owner, sid, query, memory, context, scope):
    state = None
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
        if cfg.ENABLE_CONTEXT_SUMMARY and not resuming:
            outcome = sessions.generate_summary(owner, sid, generate=_summary_generate, budget=context,
                min_turns=cfg.CONTEXT_SUMMARY_MIN_TURNS, max_attempts=cfg.CONTEXT_SUMMARY_MAX_ATTEMPTS,
                model_id=cfg.DEEPSEEK_MODEL,model_revision=cfg.MODEL_REVISION or 'unknown')
            context.context_metrics['summary'] = {key:outcome.get(key) for key in
                ('status','reason','reused','attempts') if key in outcome}
        if cfg.ENABLE_CONTEXT_CANDIDATES and not resuming:
            outcome=sessions.extract_candidates(owner,sid,generate=_candidate_generate,budget=context,
                model_id=cfg.DEEPSEEK_MODEL,model_revision=cfg.MODEL_REVISION or 'unknown')
            context.context_metrics['memory_candidates']={key:outcome.get(key) for key in ('status','reason') if key in outcome}
        if cfg.CONTEXT_TOOL_RESULTS_ENABLED:
            from core.tool_results import ToolResultStore
            import sqlite3
            try:
                store = ToolResultStore(cfg.TOOL_RESULT_STORE_PATH)
                context.tool_result_store = scope.tool_result_store = store
            except (OSError, ValueError, sqlite3.Error) as exc:
                context.context_metrics['result_storage_degraded'] = type(exc).__name__
        if state is None:
            state = sessions.context_state(owner, sid)
    context.task_context = _session_material(owner, sid, query, memory=memory, context=context, state=state)


def _candidate_generate(*, payload, budget=None):
    from core.model_clients import create_completion,get_model_client
    from core.model_outcomes import text_from_choice
    from core.session_candidates import CANDIDATE_PROMPT
    response=create_completion(get_model_client(),stage='context_candidates',model=cfg.DEEPSEEK_MODEL,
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
        with collect_index_metrics() as report:
            emails, chunks = prepare_email_chunks(request.data_path if request else None)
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
    except FileNotFoundError:
        raise HTTPException(404, 'Email data file not found')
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


def _chat_turn(request, identity, runner, *, context=None, admitted=False, classified_out=None):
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
        if failure is not None:
            raise failure
        return response
    except Exception as exc:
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

    def producer():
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
            event = {'sources':sources,'session_id':session_id,'metadata':metadata}
            if error:
                event['error'] = error
            emit(event)
            emit('[DONE]')
        except Exception as exc:
            emit({'error': _safe_error(exc).detail,
                  'metadata': {'status': 'error', 'completion_status': 'error'}, 'session_id': session_id})
            emit('[DONE]')

    async def event_generator():
        worker = threading.Thread(target=producer, daemon=True, name='email-rag-stream')
        worker.start()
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
            yield 'data: {"error":"Stream stopped or timed out"}\n\n'
        finally:
            stopped.set()
    return StreamingResponse(event_generator(), media_type='text/event-stream')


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
                JobStore(cfg.JOB_STORE_PATH).invalidate_session(identity.owner_id,session_id)
        except Exception as exc:
            cleanup.append({'component':'jobs','error_code':type(exc).__name__})
        try:
            if os.path.isfile(cfg.TOOL_RESULT_STORE_PATH):
                from core.tool_results import ToolResultStore
                ToolResultStore(cfg.TOOL_RESULT_STORE_PATH).delete_session(identity.owner_id,session_id)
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
from api.evidence_routes import evidence_router
app.include_router(evidence_router(admission, _safe_error))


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
            context=context,admitted=True).model_dump()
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
                emails,chunks = prepare_email_chunks(request.get('data_path'))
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


from api.mailbox_routes import mailbox_router
app.include_router(mailbox_router(admission, _job_manager))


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
        return _job_manager().submit(identity.owner_id,'agent',payload,req.operation_key)
    except Exception as exc:
        raise _safe_error(exc) from None


@app.post('/jobs/index',status_code=202)
def submit_index_job(request: Optional[IndexRequest] = Body(None), identity: Identity = Depends(require_identity)):
    try:
        return _job_manager().submit(identity.owner_id,'index',request.model_dump() if request else {})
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
        return _job_manager().cancel(identity.owner_id,job_id)
    except Exception as exc:
        raise _safe_error(exc) from None


@app.post('/jobs/{job_id}/resume',status_code=202)
def resume_job(job_id: str, identity: Identity = Depends(require_identity)):
    try:
        if _visible_job(identity.owner_id,job_id).get('error_code')=='session_invalidated':
            raise ValueError('Session memory was deleted; this job cannot resume')
        return _job_manager().resume(identity.owner_id,job_id)
    except Exception as exc:
        raise _safe_error(exc) from None


@app.get('/agent/approvals')
def list_agent_approvals(status: Optional[str] = None, limit: int = Query(50,ge=1,le=200),
                        cursor: Optional[str] = Query(None,max_length=1024),
                        include_payload: bool = Query(True), identity: Identity = Depends(require_identity)):
    try:
        page = ApprovalStore().list_page(status=status,owner_id=identity.owner_id,limit=limit,
                                        cursor=cursor,include_payload=include_payload)
        return {'approvals':page['items'],'next_cursor':page['next_cursor'],'limit':page['limit']}
    except Exception as exc:
        raise _safe_error(exc) from None


@app.post('/agent/approvals/{approval_id}/approve')
@_bounded_endpoint
def approve_agent_action(approval_id: str, reviewer: str = Body('human'), note: str = Body('', max_length=2000),
                         identity: Identity = Depends(require_identity)):
    """Reviewer is accepted for compatibility; the trusted identity is persisted."""
    try:
        provider = create_mail_provider_from_settings()
        return ApprovalStore().approve(approval_id, reviewer=identity.owner_id, note=note,
                                       owner_id=identity.owner_id, executor=provider.execute_approval)
    except Exception as exc:
        raise _safe_error(exc) from None


@app.post('/agent/approvals/{approval_id}/reject')
def reject_agent_action(approval_id: str, reviewer: str = Body('human'), note: str = Body('', max_length=2000),
                        identity: Identity = Depends(require_identity)):
    try:
        return ApprovalStore().reject(approval_id, reviewer=identity.owner_id, note=note, owner_id=identity.owner_id)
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
        return ApprovalStore().reconcile(approval_id, outcome, evidence,
            reviewer=identity.owner_id, owner_id=identity.owner_id,
            expected_payload_hash=expected_payload_hash, result=result,
            execution_stopped=execution_stopped)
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
    return public


def _context_progress(owner, sid):
    store=_jobs.store if _jobs is not None else (JobStore(cfg.JOB_STORE_PATH) if os.path.isfile(cfg.JOB_STORE_PATH) else None)
    if store is None:return []
    return [{key:row.get(key) for key in ('id','kind','status','progress','error_code')}
            for row in (_visible_job(owner,item['id'],store=store) for item in store.session_jobs(owner,sid))]


def _rebuild_summary(owner, sid):
    if not cfg.ENABLE_CONTEXT_SUMMARY:
        raise HTTPException(409, 'Semantic summary experiment is disabled; deterministic history remains available')
    context=RunContext(owner_id=owner,session_id=sid,deadline=time.monotonic()+cfg.AGENT_RUN_TIMEOUT,
                       context_char_limit=cfg.AGENT_CONTEXT_CHAR_LIMIT)
    with admission.slot(), use_run_context(context):
        result=sessions.generate_summary(owner,sid,generate=_summary_generate,budget=context,force=True,
            min_turns=1,max_attempts=cfg.CONTEXT_SUMMARY_MAX_ATTEMPTS,
            model_id=cfg.DEEPSEEK_MODEL,model_revision=cfg.MODEL_REVISION or 'unknown')
        return {**result,'model_usage':model_metrics_snapshot(context)}


def _read_stored_result(owner,sid,run_id,result_id,*,start,limit):
    from core.tool_results import ToolResultStore
    if sessions.repository is None or not os.path.isfile(cfg.TOOL_RESULT_STORE_PATH):
        raise KeyError('tool result store unavailable')
    epoch=sessions.repository.context_epoch(owner,sid)
    page=ToolResultStore(cfg.TOOL_RESULT_STORE_PATH).page(result_id,owner=owner,session=sid,run=run_id,
                                                       epoch=epoch,start=start,limit=limit)
    sessions.repository.validate_context_epoch(owner,sid,epoch)
    return page


from api.context_routes import context_router
app.include_router(context_router(lambda:sessions,_safe_error,progress_provider=_context_progress,
                                  summary_rebuild=_rebuild_summary,result_reader=_read_stored_result))


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('api.main:app', host=cfg.API_HOST, port=cfg.API_PORT)
