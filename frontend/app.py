import hashlib
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
import requests.api as _requests_api
from requests.adapters import HTTPAdapter
import streamlit as st

import config.settings as cfg
from frontend.client import StreamAccumulator, http_error
from frontend.evidence_view import render_evidence
from frontend.context_view import render_context_metrics, render_task_context, render_history_hit
from core.mail_capabilities import CHAT_SCOPE_LABEL
from core.state_machines import (
    AGENT_RUN_COMMITTABLE_STATES,
    APPROVAL_ATTENTION_STATES,
    APPROVAL_MACHINE,
    JOB_ACTIVE_STATES,
    JOB_KIND_LABELS,
    JOB_RECOVERABLE_STATES,
    TOOL_STEP_LABELS,
    describe_agent_run_state,
    describe_approval_state,
    describe_job_state,
    describe_readiness_state,
    resolve_state_info,
)

API_URL = cfg.API_URL

HTTP_POOL_CONNECTIONS = 10
HTTP_POOL_MAXSIZE = 20
READ_CACHE_TTL_SECONDS = 5.0
READ_CACHE_MAX_ENTRIES = 64
SSE_FLUSH_INTERVAL_SECONDS = 0.06
CHAT_HISTORY_RENDER_WINDOW = 40
SIDEBAR_SESSIONS_LIMIT = 15
SIDEBAR_SESSION_HISTORY_LIMIT = 100

_HTTP_CACHE_KEY = "_http_read_cache"
_HTTP_CACHE_REV_KEY = "_http_read_cache_rev"
_CACHEABLE_EXACT_ENDPOINTS = frozenset({"/mailboxes", "/health", "/index/status", "/chat/sessions"})
_CACHEABLE_MAILBOX_SUFFIXES = frozenset({"/report", "/schedule", "/messages"})
_NON_MUTATING_POST_ENDPOINTS = frozenset({"/chat", "/chat/graph", "/chat/stream"})
_ACTIVE_JOB_STATUSES = JOB_ACTIVE_STATES
_SIDEBAR_MD_ESCAPE_RE = re.compile(r"([\\`*_[\]()!<>~$])")
_UNSET = object()

_FALLBACK_HTTP_SESSION: requests.Session | None = None
mail_accounts: list = []
selected_account = None


def _headers():
    return {"Authorization": f"Bearer {cfg.API_AUTH_TOKEN}"} if cfg.API_AUTH_TOKEN else {}


def _default_stream_enabled() -> bool:
    return os.getenv("FRONTEND_DEFAULT_STREAM", "false").strip().lower() in {"1", "true", "yes", "on"}


def _in_streamlit_runtime() -> bool:
    try:
        return bool(st.runtime.exists())
    except Exception:
        return False


def _build_http_session() -> requests.Session:
    session = requests.Session()
    adapter = HTTPAdapter(
        pool_connections=HTTP_POOL_CONNECTIONS,
        pool_maxsize=HTTP_POOL_MAXSIZE,
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


@st.cache_resource
def _cached_http_session() -> requests.Session:
    return _build_http_session()


def get_http_session() -> requests.Session:
    """Return a shared pooled requests.Session (Streamlit resource or module fallback)."""
    global _FALLBACK_HTTP_SESSION
    if _in_streamlit_runtime():
        return _cached_http_session()
    if _FALLBACK_HTTP_SESSION is None:
        _FALLBACK_HTTP_SESSION = _build_http_session()
    return _FALLBACK_HTTP_SESSION


def _http_request(method: str, url: str, **kwargs):
    """Use the shared pooled Session unless requests.<method> is monkeypatched in tests."""
    current = getattr(requests, method)
    original = getattr(_requests_api, method)
    if current is not original:
        return current(url, **kwargs)
    return getattr(get_http_session(), method)(url, **kwargs)


def _is_cacheable_get(endpoint: str) -> bool:
    if endpoint in _CACHEABLE_EXACT_ENDPOINTS:
        return True
    if endpoint.startswith("/mailboxes/"):
        rest = endpoint[len("/mailboxes/"):]
        if "/" in rest:
            _, sub = rest.split("/", 1)
            sub = "/" + sub
            if sub in _CACHEABLE_MAILBOX_SUFFIXES or sub.startswith("/messages/"):
                return True
    return False


def _post_mutates_cached_state(endpoint: str) -> bool:
    if endpoint in _NON_MUTATING_POST_ENDPOINTS or endpoint.startswith("/evidence/reread"):
        return False
    return True


def _freeze_params(params):
    if not params:
        return ()
    items = []
    for k in sorted(params):
        v = params[k]
        if isinstance(v, list):
            v = tuple(v)
        elif isinstance(v, dict):
            v = tuple(sorted(v.items()))
        items.append((k, v))
    return tuple(items)


def _get_cache_store(session_state=None):
    state = st.session_state if session_state is None else session_state
    if state is None:
        return None, 0
    try:
        rev = int(state.get(_HTTP_CACHE_REV_KEY, 0))
        store = state.get(_HTTP_CACHE_KEY)
        if not isinstance(store, dict):
            store = {}
            state[_HTTP_CACHE_KEY] = store
        return store, rev
    except Exception:
        return None, 0


def invalidate_http_cache(session_state=None) -> int:
    """Immediately invalidate all short-TTL read-only GET caches for this session."""
    state = st.session_state if session_state is None else session_state
    if state is None:
        return 0
    try:
        new_rev = int(state.get(_HTTP_CACHE_REV_KEY, 0)) + 1
        state[_HTTP_CACHE_REV_KEY] = new_rev
        state[_HTTP_CACHE_KEY] = {}
        return new_rev
    except Exception:
        return 0


def invalidate_sessions_cache(session_state=None) -> int:
    """Immediately evict cached /chat/sessions responses without clearing unrelated reads."""
    state = st.session_state if session_state is None else session_state
    if state is None:
        return 0
    try:
        store = state.get(_HTTP_CACHE_KEY)
        if not isinstance(store, dict):
            return 0
        stale_keys = [
            key for key in store
            if isinstance(key, tuple) and len(key) >= 3 and key[2] == "/chat/sessions"
        ]
        for key in stale_keys:
            store.pop(key, None)
        return len(stale_keys)
    except Exception:
        return 0


class _StreamMarkdownThrottler:
    """Throttle SSE Markdown flushes (~60 ms) with guaranteed first-token and final flushes."""

    def __init__(self, render_fn, *, interval: float = SSE_FLUSH_INTERVAL_SECONDS, clock=None):
        self._render = render_fn
        self._interval = max(0.0, float(interval))
        self._clock = clock or time.monotonic
        self._chunks: list[str] = []
        self._last_flush: float | None = None
        self._dirty: bool = False

    @property
    def text(self) -> str:
        return "".join(self._chunks)

    def push(self, token: str) -> bool:
        if not token:
            return False
        self._chunks.append(token)
        self._dirty = True
        now = self._clock()
        if self._last_flush is None or (now - self._last_flush) >= self._interval:
            self._render(self.text + "▌")
            self._last_flush = now
            self._dirty = False
            return True
        return False

    def finish(self, fallback_text: str | None = None) -> str:
        final_text = self.text if fallback_text is None else fallback_text
        self._render(final_text)
        self._dirty = False
        return final_text


# ── helpers ──────────────────────────────────────────────────────────────────

def _post(endpoint: str, payload: dict = None, timeout: float | None = None) -> dict:
    timeout = cfg.AGENT_RUN_TIMEOUT + 15 if timeout is None else timeout
    mutates = _post_mutates_cached_state(endpoint)
    try:
        r = _http_request("post", f"{API_URL}{endpoint}", json=payload or {}, timeout=timeout, headers=_headers())
        if mutates:
            invalidate_http_cache()
        if not r.ok:
            return http_error(r)
        return r.json()
    except requests.exceptions.ConnectionError:
        return {"error": "无法连接到后端服务，请先启动 API 服务器"}
    except requests.exceptions.Timeout:
        if mutates:
            invalidate_http_cache()
        return {"error": "请求超时，请先检查任务或审批状态，避免重复执行。", "status_code": 504}
    except (requests.exceptions.RequestException, ValueError):
        if mutates:
            invalidate_http_cache()
        return {"error": "请求失败或响应无效，请检查服务状态。"}


def _delete(endpoint: str, timeout: int = 5, params=None):
    response = _http_request("delete", f"{API_URL}{endpoint}", params=params, timeout=timeout, headers=_headers())
    response.raise_for_status()
    invalidate_http_cache()
    return response


def _get(endpoint: str, timeout: int = 5, params=None, *, bypass_cache: bool = False) -> dict | None:
    cacheable = (not bypass_cache) and _is_cacheable_get(endpoint)
    store = None
    cache_key = None
    now = None
    if cacheable:
        store, rev = _get_cache_store()
        if store is not None:
            cache_key = (rev, API_URL, endpoint, _freeze_params(params))
            now = time.monotonic()
            cached = store.get(cache_key)
            if cached is not None:
                expires_at, value = cached
                if now < expires_at:
                    return value
                store.pop(cache_key, None)
    try:
        r = _http_request("get", f"{API_URL}{endpoint}", timeout=timeout, headers=_headers(), params=params)
        r.raise_for_status()
        data = r.json()
    except Exception:
        return None
    if cacheable and store is not None and cache_key is not None and data is not None:
        if not (isinstance(data, dict) and data.get("error")):
            if len(store) >= READ_CACHE_MAX_ENTRIES:
                cur = time.monotonic()
                for expired_key in [k for k, (exp, _) in store.items() if cur >= exp]:
                    store.pop(expired_key, None)
                while len(store) >= READ_CACHE_MAX_ENTRIES:
                    store.pop(next(iter(store)))
            store[cache_key] = ((now if now is not None else time.monotonic()) + READ_CACHE_TTL_SECONDS, data)
    return data


def _restore_turns(rows, *, append=False):
    messages = list(st.session_state.get('messages',[])) if append else []
    for row in rows:
        messages.append({'role':'user','content':row['query'],'turn_id':row['turn_id']})
        messages.append({'role':'assistant','content':row['answer'],
                        'extra_metadata':row.get('metadata',{}),'turn_id':row['turn_id']})
    st.session_state['messages'] = messages


def _sidebar_session_key_suffix(session_id: str) -> str:
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]


def _format_sidebar_session_label(row: dict) -> tuple[str, str]:
    """Return (markdown-safe button label, markdown-safe tooltip) for a saved session row."""
    sid = str(row.get("session_id") or "")
    raw_title = row.get("title")
    title = " ".join(raw_title.split()) if isinstance(raw_title, str) else ""
    display = title or sid[:12] or "未命名对话"
    safe_label = _SIDEBAR_MD_ESCAPE_RE.sub(r"\\\1", display)
    turn_count = row.get("turn_count")
    if isinstance(turn_count, int) and turn_count >= 0:
        tooltip = f"{safe_label}（{turn_count} 轮）"
    else:
        tooltip = safe_label
    return safe_label, tooltip


def _format_session_option(rows: list[dict], sid: str) -> str:
    row = next((r for r in rows if r.get("session_id") == sid), None)
    if not row:
        return sid[:12]
    raw_title = row.get("title")
    title = " ".join(raw_title.split()) if isinstance(raw_title, str) else ""
    preview = title or row["session_id"][:12]
    return f"{preview} · {row.get('turn_count', 0)} 轮"


def _clear_session_transient_state(session_state=None, *, deleted_sid: str | None = None) -> None:
    state = st.session_state if session_state is None else session_state
    if state is None:
        return
    state.pop("pending_query", None)
    state.pop("_sidebar_session_error", None)
    if deleted_sid:
        pending = state.get("unconfirmed_submission")
        if isinstance(pending, dict) and pending.get("session_id") == deleted_sid:
            state.pop("unconfirmed_submission", None)
        agent_jobs = state.get("agent_job_by_session")
        if isinstance(agent_jobs, dict) and deleted_sid in agent_jobs:
            updated_jobs = dict(agent_jobs)
            updated_jobs.pop(deleted_sid, None)
            state["agent_job_by_session"] = updated_jobs
        state.pop("history-search-" + deleted_sid, None)
        state.pop("fact_source_after_" + deleted_sid, None)
        state.pop("show_all_history_" + deleted_sid, None)


def _start_fresh_session(*, old_sid: str | None = None, open_chat: bool = False) -> str:
    import uuid
    new_sid = str(uuid.uuid4())
    st.session_state.update(session_id=new_sid, messages=[], history_after=0, history_more=False)
    _clear_session_transient_state(deleted_sid=old_sid)
    if open_chat:
        _open_chat_workspace()
    return new_sid


def _select_sidebar_session(session_id: str) -> bool:
    if not isinstance(session_id, str) or not session_id.strip():
        return False
    page = _get("/chat/history", params={"session_id": session_id, "limit": SIDEBAR_SESSION_HISTORY_LIMIT})
    if page is None or not isinstance(page, dict):
        st.session_state["_sidebar_session_error"] = "无法加载该对话的历史记录，请稍后重试。"
        return False
    _clear_session_transient_state()
    st.session_state.pop("show_all_history_" + session_id, None)
    st.session_state.update(
        session_id=session_id,
        history_after=page.get("next_after", 0),
        history_more=bool(page.get("has_more", False)),
    )
    _restore_turns(page.get("turns") or [])
    _open_chat_workspace()
    return True


def _delete_sidebar_session(session_id: str) -> bool:
    if not isinstance(session_id, str) or not session_id.strip():
        return False
    try:
        _delete("/chat/history", params={"session_id": session_id}, timeout=5)
    except Exception:
        st.session_state["_sidebar_session_error"] = "删除失败，该对话可能仍有任务在执行或服务暂不可用。"
        return False
    invalidate_sessions_cache()
    if st.session_state.get("session_id") == session_id:
        _start_fresh_session(old_sid=session_id, open_chat=False)
    else:
        _clear_session_transient_state(deleted_sid=session_id)
    return True


def _render_sidebar_sessions() -> None:
    st.caption("最近对话")
    sidebar_error = st.session_state.pop("_sidebar_session_error", None)
    if sidebar_error:
        st.caption(f"⚠️ {sidebar_error}")
    data = _get("/chat/sessions", params={"limit": SIDEBAR_SESSIONS_LIMIT, "offset": 0})
    if data is None:
        st.caption("暂时无法读取历史对话")
        return
    raw_rows = data.get("sessions") if isinstance(data, dict) else None
    rows = []
    seen_sids: set[str] = set()
    for row in raw_rows or []:
        if not isinstance(row, dict):
            continue
        sid = row.get("session_id")
        if not isinstance(sid, str) or not sid.strip() or sid in seen_sids:
            continue
        seen_sids.add(sid)
        rows.append(row)
        if len(rows) >= SIDEBAR_SESSIONS_LIMIT:
            break
    if not rows:
        st.caption("暂无历史对话")
        return
    active_sid = st.session_state.get("session_id")
    with st.container(key="sidebar_sessions_list"):
        for row in rows:
            sid = row["session_id"]
            suffix = _sidebar_session_key_suffix(sid)
            label, tooltip = _format_sidebar_session_label(row)
            is_active = bool(active_sid and sid == active_sid)
            title_col, del_col = st.columns([0.82, 0.18], gap="small", vertical_alignment="center")
            title_col.button(
                label,
                key=f"sidebar_session_open_{suffix}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
                help=tooltip,
                on_click=_select_sidebar_session,
                args=(sid,),
            )
            del_col.button(
                "",
                key=f"sidebar_session_del_{suffix}",
                icon=":material/delete:",
                type="tertiary",
                help="删除对话",
                on_click=_delete_sidebar_session,
                args=(sid,),
            )


def _render_session_controls():
    st.subheader('会话记录')
    if st.button('新会话',use_container_width=True):
        _start_fresh_session(open_chat=False)
    if st.checkbox('查看已保存会话',key='show_saved_sessions'):
        offset = st.session_state.get('session_list_offset',0)
        data = _get('/chat/sessions',params={'limit':50,'offset':offset}) or {}
        rows = data.get('sessions',[])
        if offset and st.button('上一页会话'):
            st.session_state['session_list_offset'] = max(0,offset-50)
            st.rerun()
        if data.get('next_offset') is not None and st.button('下一页会话'):
            st.session_state['session_list_offset'] = data['next_offset']
            st.rerun()
        if rows:
            chosen = st.selectbox('选择会话',[row['session_id'] for row in rows],
                format_func=lambda sid: _format_session_option(rows, sid))
            if st.button('恢复会话'):
                page = _get('/chat/history',params={'session_id':chosen,'limit':50})
                if page is not None:
                    _clear_session_transient_state()
                    st.session_state.update(session_id=chosen,history_after=page['next_after'],history_more=page['has_more'])
                    _restore_turns(page['turns'])
            if st.session_state.get('history_more') and st.button('加载后续记录'):
                page = _get('/chat/history',params={'session_id':st.session_state['session_id'],
                    'after':st.session_state.get('history_after',0),'limit':50})
                if page is not None:
                    st.session_state.update(history_after=page['next_after'],history_more=page['has_more'])
                    _restore_turns(page['turns'],append=True)
        else:
            st.caption('暂无可恢复的会话。')


def _render_index_metrics(progress=None, metrics=None):
    """Show only bounded numeric diagnostics and known stage labels."""
    import math
    from core.state_machines import INDEX_OUTCOME_LABELS, INDEX_STAGE_LABELS
    progress = progress if isinstance(progress, dict) else {}
    metrics = metrics if isinstance(metrics, dict) else {}
    counts = metrics.get('counts') if isinstance(metrics.get('counts'),dict) else {}
    def number(values, *names):
        for name in names:
            value = values.get(name)
            if type(value) in (int,float) and 0 <= value <= 1e15 and math.isfinite(value):
                return value
        return None
    completed = number(progress,'completed_chunks')
    total = number(progress,'total_chunks')
    if total is None:
        total = number(counts,'input_chunks')
    if completed is None and metrics.get('outcome') in ('published','unchanged'):
        completed = total
    if completed is not None and total is not None and total > 0:
        st.progress(min(1.0,completed/total),text=f'已处理 {completed:g} / {total:g} 个片段')
    values = []
    if isinstance(progress.get('stage'),str) and progress['stage'] in INDEX_STAGE_LABELS:
        values.append(INDEX_STAGE_LABELS[progress['stage']])
    for key,label in (('reused_chunks','复用'),('embedded_chunks','新编码'),('copied_chunks','复制')):
        value = number(progress,key)
        if value is None:
            value = number(counts,key)
        if value is not None:
            values.append(f'{label} {value:g} 个片段')
    rate = number(progress,'chunks_per_second','rate_chunks_per_second')
    remaining = number(progress,'remaining_seconds','eta_seconds')
    if rate is not None:
        values.append(f'{rate:.1f} 片段/秒')
    if remaining is not None:
        values.append(f'预计剩余 {remaining:.1f} 秒')
    if isinstance(metrics.get('outcome'),str) and metrics['outcome'] in INDEX_OUTCOME_LABELS:
        values.append(INDEX_OUTCOME_LABELS[metrics['outcome']])
    elapsed = number(metrics,'total_seconds')
    if elapsed is None:
        elapsed = number(progress,'elapsed_seconds')
    if elapsed is not None:
        values.append(f'总耗时 {elapsed:.2f} 秒')
    if values:
        st.caption(' · '.join(values))
    deltas = []
    for key,label in (('new_emails','新增'),('changed_emails','正文变化'),('metadata_only_emails','仅元数据变化'),
                      ('unchanged_emails','未变化'),('deleted_emails','删除')):
        value = number(counts,key)
        if value is not None:
            deltas.append(f'{label} {value:g} 封')
    if deltas:
        st.caption(' · '.join(deltas))


def _jobs_have_active(jobs) -> bool:
    return any(
        isinstance(job, dict) and job.get('status') in _ACTIVE_JOB_STATUSES
        for job in (jobs or ())
    )


def _render_jobs_content(data, *, polling: bool):
    if data is None:
        st.warning('任务状态暂时不可用，请稍后刷新。')
        return
    jobs = data.get('jobs', [])
    has_active = _jobs_have_active(jobs)
    was_active = bool(st.session_state.get('_jobs_polling_active', False))
    st.session_state['_jobs_polling_active'] = has_active
    if polling and not has_active:
        invalidate_http_cache()
        st.rerun(scope='app')
    elif was_active and not has_active:
        invalidate_http_cache()
    offset = st.session_state.get('job_list_offset', 0)
    with st.expander('任务进度与恢复', expanded=True):
        if not has_active and st.button('刷新任务列表', key='refresh_jobs_list'):
            invalidate_http_cache()
            st.rerun()
        if offset and st.button('上一页任务'):
            st.session_state['job_list_offset'] = max(0, offset - 10)
            st.rerun()
        if data.get('next_offset') is not None and st.button('下一页任务'):
            st.session_state['job_list_offset'] = data['next_offset']
            st.rerun()
        for job in jobs:
            job_info = resolve_state_info(job, describe_job_state)
            kind_label = JOB_KIND_LABELS.get(job['kind'], job['kind'])
            st.write(f"{kind_label} · {job_info['label']}（{job['status']}） · {job['id'][:12]}")
            if job['status']=='succeeded' and job.get('cancel_requested'):
                st.caption(job_info['next_step'])
            progress = job.get('progress') or {}
            if job.get('kind') == 'index':
                _render_index_metrics(progress,(job.get('result') or {}).get('index_metrics'))
            elif progress:
                st.caption(' · '.join(f'{key}: {value}' for key,value in progress.items()))
            if job['status'] in _ACTIVE_JOB_STATUSES:
                if job.get('cancel_requested'):
                    st.info(job_info['next_step'])
                elif st.button('停止后续执行',key=f"cancel-{job['id']}"):
                    result = _post(f"/jobs/{job['id']}/cancel")
                    if result.get('error'):
                        st.error(result['error'])
            elif job.get('resumable'):
                if st.button('从保存的检查点继续',key=f"resume-{job['id']}"):
                    result = _post(f"/jobs/{job['id']}/resume")
                    if result.get('error'):
                        st.error(result['error'])
                    else:
                        st.session_state['_jobs_polling_active'] = True
                        st.rerun()
            elif job['status'] in JOB_RECOVERABLE_STATES:
                st.warning(job_info['next_step'])
            result = job.get('result') or {}
            if result.get('answer'):
                st.markdown(result['answer'])
                _render_metadata(result.get('metadata'))
                render_evidence(st,result.get('sources',[]),result.get('metadata') or {},
                                _get,_post,'job-'+job['id'])
                if st.button('载入这次会话记录',key=f"load-job-{job['id']}"):
                    sid = result.get('metadata',{}).get('session_id')
                    page = _get('/chat/history',params={'session_id':sid,'limit':100}) if sid else None
                    if page is not None:
                        st.session_state.update(session_id=sid,history_after=page['next_after'],history_more=page['has_more'])
                        _restore_turns(page['turns'])
                        st.rerun()
            elif job.get('error_code'):
                st.caption(f"错误类型：{job['error_code']} · 任务ID：{job['id']}")


def _render_jobs():
    if not (st.session_state.get('show_jobs') or st.session_state.get('job_submitted')):
        st.session_state['_jobs_polling_active'] = False
        return
    offset = st.session_state.get('job_list_offset', 0)
    initial_data = _get('/jobs', params={'limit': 10, 'offset': offset})
    if initial_data is None:
        st.session_state['_jobs_polling_active'] = False
        st.warning('任务状态暂时不可用，请稍后刷新。')
        return
    if not _jobs_have_active(initial_data.get('jobs', [])):
        _render_jobs_content(initial_data, polling=False)
        return
    first_tick = [True]

    @st.fragment(run_every=2)
    def _poll_jobs():
        if first_tick[0]:
            first_tick[0] = False
            current = initial_data
        else:
            current_offset = st.session_state.get('job_list_offset', 0)
            current = _get('/jobs', params={'limit': 10, 'offset': current_offset})
        _render_jobs_content(current, polling=True)

    _poll_jobs()


def _render_history_tools():
    sid = st.session_state.get('session_id')
    if not sid:
        return
    with st.expander('回查历史与记录任务约束',expanded=False):
        render_task_context(st,_get,_post,sid)
        term = st.text_input('历史关键词',max_chars=200)
        if st.button('搜索这段会话') and term.strip():
            result = _get('/chat/history/search',params={'session_id':sid,'query':term})
            st.session_state['history-search-'+sid]=(result or {}).get('turns',[])
        for row in st.session_state.get('history-search-'+sid,[]):
            render_history_hit(st,_get,sid,row)
        if st.checkbox('管理显式任务约束',key='manage_facts'):
            source_after = st.session_state.get('fact_source_after_'+sid,0)
            page = _get('/chat/history',params={'session_id':sid,'limit':100,'after':source_after}) or {}
            rows = page.get('turns',[])
            if source_after and st.button('约束来源回到第一页'):
                st.session_state['fact_source_after_'+sid] = 0
                st.rerun()
            if page.get('has_more') and st.button('下一页约束来源'):
                st.session_state['fact_source_after_'+sid] = page['next_after']
                st.rerun()
            fact_history = (_get('/chat/facts',params={'session_id':sid,'include_history':True}) or {}).get('facts',[])
            facts = [fact for fact in fact_history if fact.get('status','active')=='active']
            for fact in facts:
                st.write(f"{fact['key']}（版本 {fact['version']}）：{fact['value']}")
                st.caption(f"来源：{fact['source_turn_id']}。任务资料不替代审批。")
                if st.button('撤销约束',key=f"revoke-{sid}-{fact.get('scope','task')}-{fact['key']}-{fact['version']}"):
                    result=_post('/chat/facts/revoke',{'session_id':sid,'key':fact['key'],
                        'source_turn_id':fact['source_turn_id'],'expected_version':max(
                            item['version'] for item in fact_history if item['key']==fact['key']
                            and item.get('scope','task')==fact.get('scope','task')
                            and item.get('task_id')==fact.get('task_id')),
                        'scope':fact.get('scope','task'),'task_id':fact.get('task_id')})
                    if result.get('error'):
                        st.error(result['error'])
                    else:
                        st.rerun()
            if rows:
                source = st.selectbox('约束来自哪次用户要求',[row['turn_id'] for row in rows],
                    format_func=lambda tid:next(row['query'][:80] for row in rows if row['turn_id']==tid))
                key = st.text_input('约束名称',max_chars=100)
                value = st.text_area('约束内容',max_chars=2000)
                if st.button('保存约束') and key.strip():
                    version = max((fact['version'] for fact in fact_history
                                   if fact['key']==key and fact.get('scope','task')=='task'),default=0)
                    result = _post('/chat/facts',{'session_id':sid,'key':key,'value':value,
                        'source_turn_id':source,'expected_version':version})
                    if result.get('error'):
                        st.error(result['error'])
                    else:
                        st.success('约束已保存，将随相关会话提供给模型。')


def _render_submission_recovery():
    pending = st.session_state.get('unconfirmed_submission')
    if not pending:
        return
    with st.expander('上次任务提交未确认',expanded=True):
        st.caption('先检查是否已经建立任务。同一次提交会复用操作标识，已建立的任务不会再次执行。')
        if st.button('检查上次任务状态'):
            job = _get('/jobs/operations/'+pending['operation_key'])
            if job:
                st.session_state['job_submitted'] = True
                st.session_state.setdefault('agent_job_by_session', {})[pending['session_id']] = job['id']
                st.session_state.pop('unconfirmed_submission',None)
                recovered_info = resolve_state_info(job, describe_job_state)
                st.info(f"已找到上次任务（{recovered_info['label']}），可在原会话或高级工具中查看结果。")
            else:
                st.warning('暂未查到或服务不可用；不会自动重新提交。')
        if st.button('使用原操作标识重试提交'):
            job = _post('/jobs/agent',pending,timeout=10)
            if job.get('error'):
                st.error(job['error'])
            else:
                st.session_state['job_submitted'] = True
                st.session_state.setdefault('agent_job_by_session', {})[pending['session_id']] = job['id']
                st.session_state.pop('unconfirmed_submission',None)
                retried_info = resolve_state_info(job, describe_job_state)
                st.info(f"上次任务已提交（{retried_info['label']}），可在原会话或高级工具中查看结果。")


def _render_approvals():
    with st.expander('草稿审批与结果核对', expanded=False):
        st.caption('批准按审批绑定的执行方式和邮箱账号执行；账号或授权变化后需重新创建审批。现有功能不会直接发送邮件。')
        if not st.checkbox('加载审批待办', key='load_approvals'):
            return
        status_filter = st.selectbox(
            '审批状态',
            ['pending', 'unknown', 'executing'],
            format_func=lambda s: f"{APPROVAL_MACHINE.label_for(s)}（{s}）",
        )
        page_key = 'approval_cursor_'+status_filter
        data = _get('/agent/approvals',params={'status':status_filter,'limit':50,
                                              'cursor':st.session_state.get(page_key)})
        if data is None:
            st.warning('审批列表加载失败。')
            return
        pending = [row for row in data.get('approvals', [])
                   if row.get('status') in APPROVAL_ATTENTION_STATES]
        if not pending:
            st.caption('没有待审批或待核对的动作。')
        if st.session_state.get(page_key) and st.button('返回第一页'):
            st.session_state[page_key] = None
            st.rerun()
        if data.get('next_cursor') and st.button('下一页审批'):
            st.session_state[page_key] = data['next_cursor']
            st.rerun()
        for item in pending[:50]:
            identifier = item['approval_id']
            payload = item.get('payload') or {}
            info = resolve_state_info(item, describe_approval_state)
            with st.expander(f"{info['label']}（{item.get('status')}） · {payload.get('subject', '无主题')}"):
                binding = payload.get('execution_binding') or {}
                if binding.get('provider') == 'gmail':
                    st.write('草稿所属邮箱：' + str(binding.get('account_id', '未知')))
                elif binding.get('provider') == 'simulated':
                    st.caption('执行方式：本地模拟，不会创建远端草稿。')
                else:
                    st.caption('旧审批没有账号绑定，不能用于创建 Gmail 草稿；请重新创建审批。')
                st.write('收件人：' + ', '.join(payload.get('to', [])))
                st.text(payload.get('body', ''))
                st.caption(f"审批：{identifier} · 内容校验：{item.get('payload_hash', '')}")
                if item.get('expires_at'):
                    st.caption(f"有效期（UTC）：{item['expires_at']}")
                if item['status'] == 'pending':
                    st.caption(info['next_step'])
                    note = st.text_input('备注', key=f'note-{identifier}', max_chars=2000)
                    approve, reject = st.columns(2)
                    action = None
                    if approve.button('批准创建草稿', key=f'approve-{identifier}'):
                        action = 'approve'
                    if reject.button('拒绝', key=f'reject-{identifier}'):
                        action = 'reject'
                    if action:
                        response = _post(f'/agent/approvals/{identifier}/{action}', {'note':note})
                        if response.get('error'):
                            st.error(response['error'])
                        else:
                            res_info = resolve_state_info(response, describe_approval_state)
                            st.success(f"审批状态：{res_info['label']}（{response.get('status')}）。{res_info['next_step']}")
                            res_detail = response.get('result')
                            if isinstance(res_detail, dict) and res_detail.get('draft_id'):
                                st.caption(f"草稿 ID：{res_detail['draft_id']}")
                else:
                    st.warning(info['next_step'])
                    reconcile_info = (
                        info
                        if ('allowed_actions' in info and 'blocked_actions' in info)
                        else describe_approval_state(item)
                    )
                    allowed_actions = {
                        a.get('action') if isinstance(a, dict) else a
                        for a in (reconcile_info.get('allowed_actions') or [])
                        if (isinstance(a, dict) and a.get('action')) or (isinstance(a, str) and a)
                    }
                    blocked_actions = {}
                    for b in (reconcile_info.get('blocked_actions') or []):
                        if isinstance(b, dict) and b.get('action'):
                            blocked_actions[b['action']] = b
                        elif isinstance(b, str) and b:
                            blocked_actions[b] = {'action': b}
                    observed_result = item.get('result')
                    observed_draft_id = (
                        str(observed_result.get('draft_id')).strip()
                        if isinstance(observed_result, dict) and observed_result.get('draft_id')
                        else ''
                    )
                    option_specs = [
                        ('仍无法确认', 'unresolved', 'reconcile_unresolved'),
                        ('已找到草稿', 'succeeded', 'reconcile_succeeded'),
                        ('已确认没有执行', 'not_executed', 'reconcile_not_executed'),
                    ]
                    options = []
                    for label_text, outcome_val, action_name in option_specs:
                        if action_name in blocked_actions:
                            continue
                        if allowed_actions and action_name not in allowed_actions:
                            continue
                        if outcome_val == 'not_executed' and observed_draft_id:
                            continue
                        options.append((label_text, outcome_val))
                    if not options:
                        options = [('仍无法确认', 'unresolved')]
                    blocked_not_exec = blocked_actions.get('reconcile_not_executed')
                    if blocked_not_exec and blocked_not_exec.get('message'):
                        st.caption(blocked_not_exec['message'])
                    elif observed_draft_id:
                        st.caption('已观测到远端草稿 ID，不能核对为未执行；请核对为已找到草稿或仍无法确认。')
                    option_labels = [label_text for label_text, _ in options]
                    outcome_by_label = dict(options)
                    choice = st.selectbox('核对结论', option_labels, key=f'outcome-{identifier}')
                    evidence = st.text_area('核对依据', key=f'evidence-{identifier}', max_chars=2000)
                    draft_id = st.text_input('已找到的草稿ID', value=observed_draft_id, key=f'draft-{identifier}')
                    stopped = st.checkbox('已确认原执行进程停止，不会继续创建草稿', key=f'stopped-{identifier}')
                    if st.button('保存核对结果', key=f'reconcile-{identifier}'):
                        outcome = outcome_by_label[choice]
                        clean_draft_id = draft_id.strip()
                        response = _post(f'/agent/approvals/{identifier}/reconcile',
                            {'outcome':outcome,'evidence':evidence,'expected_payload_hash':item.get('payload_hash'),
                             'execution_stopped':stopped,'result':{'draft_id':clean_draft_id,'sent':False} if clean_draft_id else None})
                        if response.get('error'):
                            st.error(response['error'])
                        else:
                            res_info = resolve_state_info(response, describe_approval_state)
                            st.info(f"核对已保存：{res_info['label']}（{response.get('status')} / {response.get('execution_state')}）。{res_info['next_step']}")


def _render_metadata(metadata: dict | None, *, compact=False):
    """Render assistant-message metadata — agent tool-call steps, or stats."""
    if not metadata:
        return
    if metadata.get('mailbox_status'):
        st.caption('邮箱状态 · 根据本地记录查询')
    if not compact:
        render_context_metrics(st,metadata)
    run_info = resolve_state_info(
        metadata,
        describe_agent_run_state,
        required_keys=('label', 'next_step', 'effective_state'),
    )
    effective_state = run_info['effective_state']
    pending_approvals = metadata.get('pending_approval_ids') or []
    if effective_state not in AGENT_RUN_COMMITTABLE_STATES:
        st.warning(f"任务状态：{run_info['label']}（{effective_state}）。{run_info['next_step']}")
    elif effective_state == 'approval_required' or pending_approvals:
        st.info(run_info['next_step'])
    if metadata.get('run_id') and not compact:
        st.caption(f"任务编号：{metadata['run_id']}")
    if metadata.get('finish_reason') == 'length' or metadata.get('output_truncated'):
        st.caption('内容受到输出预算限制。')
    if metadata.get('error_code'):
        st.caption(f"错误代码：{metadata['error_code']}")
    steps = metadata.get("steps")
    if steps:
        with st.expander(f"🛠️ Agent 工具调用（{len(steps)} 步）", expanded=False):
            for i, s in enumerate(steps, 1):
                blocked = "  ⚠️ 调用被拦截" if s.get("blocked") else ""
                step_status = s.get('status', 'unknown')
                step_label = TOOL_STEP_LABELS.get(step_status, step_status)
                st.markdown(f"**{i}. `{s.get('tool', '?')}`** · {step_label}（{step_status}）{blocked}")
                if s.get("error_code"):
                    st.caption(s['error_code'])
            if metadata.get("max_steps_reached"):
                st.caption("⚠️ 已达到最大步数上限")
            for approval_id in metadata.get('pending_approval_ids', []):
                st.caption(f'待人工确认的审批编号：{approval_id}')
        return
    if not (metadata.get("top5_senders") or metadata.get("label_distribution")
            or metadata.get("daily_counts")):
        return
    with st.expander("📊 统计数据", expanded=False):
        top5 = metadata.get("top5_senders", [])
        if top5:
            st.subheader("发件人 Top 5")
            max_count = max((i.get("count", 1) if isinstance(i, dict) else i[1]) for i in top5)
            for item in top5:
                sender = item.get("sender", "?") if isinstance(item, dict) else item[0]
                count = item.get("count", 0) if isinstance(item, dict) else item[1]
                st.progress(count / max_count, text=f"{sender}：{count} 封")
        label_dist = metadata.get("label_distribution", {})
        if label_dist:
            st.subheader("标签分布")
            st.bar_chart(label_dist)
        daily = metadata.get("daily_counts", [])
        if daily:
            st.subheader("每日邮件量")
            chart_data = {
                (d["date"] if isinstance(d, dict) else d[0]):
                (d["count"] if isinstance(d, dict) else d[1])
                for d in daily
            }
            st.bar_chart(chart_data)


INTENT_LABELS = {
    "retrieve": "🔍 检索",
    "summarize": "📝 摘要",
    "write_reply": "✉️ 回复草稿",
    "analyze": "📊 统计分析",
    "general": "💬 对话 / 需求澄清",
}

QUICK_QUESTIONS = [
    "最近有哪些重要邮件？",
    "帮我总结一下所有邮件",
    "谁给我发邮件最多？",
    "有什么待回复的邮件吗？",
    "请分析最近的邮件标签分布",
    "帮我回复关于项目进度的邮件",
]


def _open_chat_workspace():
    st.session_state['workspace_page'] = '问答工作台'
    st.session_state['advanced_chat'] = False


def _open_advanced_chat():
    st.session_state['workspace_page'] = '问答工作台'
    st.session_state['advanced_chat'] = True


def _open_workspace(page):
    st.session_state['workspace_page'] = page


def _new_conversation():
    _start_fresh_session(open_chat=True)


def _render_job_toggle():
    st.session_state['show_jobs_value'] = st.checkbox(
        '显示后台任务', value=st.session_state.get('show_jobs_value', False), key='show_jobs')


def _save_chat_option(name, widget):
    # Preserve the choice even when Streamlit removes widgets on the settings page.
    st.session_state[name] = st.session_state[widget]


def _render_chat_options():
    mode = st.radio(
        '问答模式', ['普通（多 Agent 路由）', 'Self-RAG（反思工作流）', 'Agent（自主工具调用）'],
        index=['普通（多 Agent 路由）', 'Self-RAG（反思工作流）', 'Agent（自主工具调用）'].index(
            st.session_state.get('chat_mode_value', '普通（多 Agent 路由）')),
        key='chat_mode_picker', on_change=_save_chat_option,
        args=('chat_mode_value', 'chat_mode_picker'),
        help='普通模式按需求选择助手；Self-RAG 复核检索结果；Agent 自主规划并调用工具。',
    )
    use_stream = st.toggle(
        '流式输出', value=st.session_state.get('chat_stream_value', _default_stream_enabled()), key='chat_stream_picker',
        on_change=_save_chat_option, args=('chat_stream_value', 'chat_stream_picker'),
        help='仅普通模式支持逐字输出。',
    )
    return mode, use_stream


def _render_agent_panel():
    with st.container(key='assistant_header'):
        heading, controls = st.columns([5, 1.2], vertical_alignment='center')
        with heading:
            st.title('助手对话')
        with controls, st.popover('会话', use_container_width=True):
            _render_session_controls()
            with st.expander('高级选项'):
                mode, use_stream = _render_chat_options()
                st.button('打开高级工具', on_click=_open_advanced_chat, use_container_width=True)
        st.caption(CHAT_SCOPE_LABEL)
    _render_conversation(mode, use_stream, embedded=True)


def _render_chat_workspace(health=_UNSET):
    st.title('问答工作台')
    st.caption('针对导入的问答资料，检索、总结或起草回复。')
    st.info('此处尚未连接你的真实邮箱。查看和搜索已同步邮件，请切换到「我的邮箱」。')
    with st.expander("问答资料与高级设置", expanded=False):

        # API status (reuse sidebar /health result to avoid duplicate GETs per rerun)
        if health is _UNSET:
            health = _get("/health")
        if health:
            st.success("✅ API 已连接")
            if st.button('在 API 中预热模型',help='首次预热可能下载嵌入模型；不会读取邮箱或调用远端生成模型。'):
                result = _post('/warmup',timeout=10)
                if result.get('error'):
                    st.error(result['error'])
                else:
                    warm_info = resolve_state_info(result, describe_readiness_state)
                    st.info(f"预热状态：{warm_info['label']}（{result.get('status')}）。{warm_info['next_step']}")
            status = _get("/index/status")
            if status:
                ec = status.get("email_count", 0)
                cc = status.get("chunk_count", 0)
                if status.get('requires_rebuild'):
                    st.warning('已有旧索引需要显式重建。请先备份，再使用项目的索引重建命令。')
                elif cc:
                    st.caption(f"问答资料：{ec} 封邮件 / {cc} 个片段（独立于已连接邮箱）")
                else:
                    st.warning("⚠️ 索引为空，请先点击下方 “索引邮件”")
        else:
            st.error("❌ 后端未连接，请运行：\n`uvicorn api.main:app --reload`")

        st.divider()
        st.subheader("📂 数据管理")
        data_path = st.text_input(
            "邮件数据路径",
            value="./data/emails.json",
            help="JSON 文件路径，相对于项目根目录",
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗂️ 索引邮件", use_container_width=True):
                result = _post("/jobs/index", {"data_path": data_path}, timeout=10)
                if result.get("error"):
                    st.error(result["error"])
                else:
                    st.session_state['job_submitted'] = True
                    st.info('索引任务已建立，可在任务进度中查看或停止。')
        with col2:
            if st.button("🗑️ 清除索引", use_container_width=True):
                result = _post("/index/clear")
                if result.get("error"):
                    st.error(result["error"])
                elif result.get("success"):
                    st.success("索引已清除")

        st.divider()
        _render_session_controls()
        _render_job_toggle()
        st.divider()
        st.subheader("⚡ 快捷问题")
        for q in QUICK_QUESTIONS:
            if st.button(q, use_container_width=True, key=f"qk_{q}"):
                st.session_state["pending_query"] = q

        st.divider()
        st.subheader("⚙️ 模式")
        mode, use_stream = _render_chat_options()

        st.divider()
        if st.button("🗑️ 清空对话", use_container_width=True):
            sid = st.session_state.get("session_id")
            try:
                if sid:
                    _delete("/chat/history", params={"session_id": sid}, timeout=5)
                invalidate_sessions_cache()
                _start_fresh_session(old_sid=sid, open_chat=False)
            except Exception:
                st.error('清空失败，可能仍有任务在执行；保留当前对话，请稍后重试。')

    _render_conversation(mode, use_stream)


def _render_conversation(mode, use_stream, *, embedded=False):
    if not embedded:
        _render_approvals()
        _render_jobs()
    _render_submission_recovery()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "session_id" not in st.session_state:
        import uuid
        st.session_state["session_id"] = str(uuid.uuid4())

    busy = False
    if embedded:
        from frontend.agent_activity import render_agent_activity
        busy = render_agent_activity(st, _get, _post)

    if not embedded:
        _render_history_tools()

    history = st.container(key='assistant_history') if embedded else st.container()

    # Render history (cap initial DOM work for very long threads while preserving stable widget keys)
    all_messages = st.session_state["messages"]
    show_all_key = "show_all_history_" + str(st.session_state["session_id"])
    start_index = 0
    if len(all_messages) > CHAT_HISTORY_RENDER_WINDOW and not st.session_state.get(show_all_key):
        hidden_count = len(all_messages) - CHAT_HISTORY_RENDER_WINDOW
        with history:
            if st.button(f"显示更早的 {hidden_count} 条消息", key="expand_" + show_all_key):
                st.session_state[show_all_key] = True
                st.rerun()
        start_index = hidden_count

    for message_index in range(start_index, len(all_messages)):
        msg = all_messages[message_index]
        with history, st.chat_message(msg["role"], avatar=':material/person:' if msg['role'] == 'user' else ':material/auto_awesome:'):
            if msg.get("intent") and not embedded:
                st.caption(f"意图识别：{INTENT_LABELS.get(msg['intent'], msg['intent'])}")
            st.markdown(msg["content"])

            msg_sources = msg.get('sources') or []
            msg_meta = msg.get('extra_metadata')
            if msg_sources or msg_meta:
                render_evidence(st, msg_sources, msg_meta or {},
                                _get, _post, 'history-' + str(message_index))

            if msg.get('local_status'):
                st.caption('本机状态说明 · 未调用模型')
            if msg_meta:
                _render_metadata(msg_meta, compact=embedded)

    # Handle pending quick query
    pending = st.session_state.pop("pending_query", None)
    # The empty conversation keeps the invitation and composer together. The
    # submitted widget value is available before rendering, so its first reply
    # already uses the bottom composer without an extra API call or rerun.
    starting = (embedded and not st.session_state['messages'] and not pending
                and not st.session_state.get('agent_chat_input') and not busy)
    if starting:
        with history, st.container(key='assistant_welcome'):
            st.subheader('想聊些什么？')
            st.write('直接输入问题，或打开邮箱查看邮件。')
        with st.container(key='assistant_start'):
            user_input = st.chat_input('输入你想问的问题…', key='agent_chat_input', disabled=busy)
            st.button('查看我的邮件' if mail_accounts else '连接我的邮箱',
                      on_click=_open_workspace, args=('我的邮箱' if mail_accounts else '同步与设置',))
    else:
        user_input = st.chat_input("输入你想问的问题…" if embedded else
                                   "针对问答资料提问，例如：总结项目进展", key='agent_chat_input', disabled=busy) or pending

    if user_input:
        session_id = st.session_state["session_id"]
        # Show user bubble
        with history, st.chat_message("user", avatar=':material/person:'):
            st.markdown(user_input)
        st.session_state["messages"].append({"role": "user", "content": user_input})

        # Call API and show assistant bubble
        import uuid
        payload = {"query": user_input, "session_id": session_id, "operation_key":str(uuid.uuid4())}
        if selected_account:
            payload['mailbox_account_id'] = selected_account
        if mode.startswith("Agent"):
            endpoint = "/chat/agent"
        elif mode.startswith("Self-RAG"):
            endpoint = "/chat/graph"
        else:
            endpoint = "/chat"

        with history, st.chat_message("assistant", avatar=':material/auto_awesome:'):
            if use_stream and mode.startswith("普通"):
                # SSE streaming with ~60 ms Markdown flush throttling (immediate first + complete final flush)
                import sseclient
                intent_caption = st.empty()
                answer_placeholder = st.empty()
                intent_value = ""
                accumulator = StreamAccumulator()
                throttler = _StreamMarkdownThrottler(
                    answer_placeholder.markdown,
                    interval=SSE_FLUSH_INTERVAL_SECONDS,
                )
                try:
                    with _http_request(
                        "post",
                        f"{API_URL}/chat/stream",
                        headers=_headers(),
                        json=payload,
                        stream=True,
                        timeout=cfg.AGENT_RUN_TIMEOUT + 15,
                    ) as resp:
                        resp.raise_for_status()
                        client_sse = sseclient.SSEClient(resp)
                        for event in client_sse.events():
                            if event.data == "[DONE]":
                                accumulator.feed('[DONE]')
                                break
                            token_data = json.loads(event.data)
                            accumulator.feed(token_data)
                            if "intent" in token_data:
                                intent_value = token_data["intent"]
                                label = INTENT_LABELS.get(intent_value, intent_value)
                                if not embedded:
                                    intent_caption.caption(f"意图识别：{label}")
                            elif "token" in token_data:
                                throttler.push(token_data["token"])
                    throttler.finish()
                    # 标记 _streamed，让下方通用渲染分支跳过重复渲染
                    result = accumulator.result()
                except Exception:
                    accumulator.error = '流式请求失败，请先检查会话状态。'
                    result = accumulator.result()
                    throttler.finish(accumulator.answer)
                finally:
                    invalidate_sessions_cache()
            else:
                with st.spinner("思考中…"):
                    if mode.startswith('Agent'):
                        st.session_state['unconfirmed_submission'] = dict(payload)
                        result = _post('/jobs/agent',payload,timeout=10)
                        if not result.get('error'):
                            st.session_state.pop('unconfirmed_submission',None)
                            st.session_state['job_submitted'] = True
                            st.session_state.setdefault('agent_job_by_session', {})[session_id] = result['id']
                            st.info('助手正在处理，完成后会在对话中显示结果。' if embedded else
                                    f"任务已建立：{result['id']}。可在任务进度中停止或查看结果。")
                            result = {'_queued':True}
                    else:
                        result = _post(endpoint, payload)
                        invalidate_sessions_cache()

            if result.get('warning'):
                st.warning(result['warning'])
            if result.get('_queued'):
                st.rerun()
            elif result.get("error"):
                st.error(result["error"])
                st.session_state["messages"].append(
                    {"role": "assistant", "content": result["error"]}
                )
            else:
                intent = result.get("intent", "")
                answer = result.get("answer", "抱歉，未能生成回答。")

                # 流式模式：placeholder 已渲染答案 + intent caption，跳过下面的重复渲染；
                # 非流式模式：在这里渲染 caption 和答案。
                if not result.get("_streamed"):
                    if intent and not embedded:
                        st.caption(f"意图识别：{INTENT_LABELS.get(intent, intent)}")
                    st.markdown(answer)

                sources = result.get("sources", [])
                # Keep widget IDs stable when this answer becomes a history
                # message on the next rerun (including the first read click).
                render_evidence(st,sources,result.get('metadata') or {},_get,_post,
                                'history-'+str(len(st.session_state['messages'])))

                _render_metadata(result.get("metadata"), compact=embedded)

                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "intent": intent,
                        "sources": sources,
                        "extra_metadata": result.get("metadata"),
                    }
                )


# Navigation describes the user's work; provider details belong to accounts.
def _run_app():
    global mail_accounts, selected_account
    st.set_page_config(
        page_title="邮件智能助手",
        page_icon="📧",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    from frontend.theme import apply_theme, render_brand
    from frontend.mailbox_view import render_mailboxes
    apply_theme(st)
    accounts_response = _get('/mailboxes')
    mail_accounts = (accounts_response or {}).get('accounts', [])
    with st.sidebar:
        render_brand(st)
        st.button('新对话', icon=':material/add:', on_click=_new_conversation, use_container_width=True)
        with st.container(key='mail_nav'):
            workspace_page = st.radio('工作区',['问答工作台','我的邮箱','同步与设置'],
                format_func={'问答工作台':'助手对话','我的邮箱':'查看邮件','同步与设置':'邮箱设置'}.get,
                key='workspace_page',label_visibility='collapsed')
        sidebar_sessions_slot = st.container(key='sidebar_sessions')
        with st.container(key='sidebar_account'):
            st.caption('我的邮箱')
            if mail_accounts:
                account_ids = [row['id'] for row in mail_accounts]
                saved_account = st.session_state.get('mail_account_id')
                if saved_account not in account_ids:
                    saved_account = account_ids[0]
                if st.session_state.get('mail_account_picker') != saved_account:
                    st.session_state['mail_account_picker'] = saved_account
                def choose_mail_account():
                    st.session_state['mail_account_id'] = st.session_state['mail_account_picker']
                selected_account = st.selectbox('当前邮箱',account_ids,
                    format_func=lambda aid:next((row.get('display_name') or row['address']) for row in mail_accounts if row['id']==aid),
                    key='mail_account_picker',on_change=choose_mail_account,label_visibility='collapsed')
                st.session_state['mail_account_id'] = selected_account
                with st.popover('账号详情', use_container_width=True):
                    current_account = next(row for row in mail_accounts if row['id']==selected_account)
                    st.text(current_account.get('address',''))
                    st.caption('账号已保存；连接和同步状态请在邮箱设置中查看。')
                    st.button('添加 / 管理邮箱', on_click=_open_workspace, args=('同步与设置',), use_container_width=True)
            else:
                selected_account = None
                st.caption('还没有连接账号' if accounts_response is not None else '暂时无法读取账号')
            sidebar_health = _get('/health')
            if not sidebar_health:
                st.caption('服务未连接，请先启动服务')

    def _render_mail_page():
        if accounts_response is None:
            st.title(workspace_page)
            st.error('邮箱账号暂时无法读取，请确认本地服务正在运行后刷新。')
        else:
            with st.container(key='mail_settings' if workspace_page=='同步与设置' else 'mail_inbox'):
                render_mailboxes(st,_get,_post,view='settings' if workspace_page=='同步与设置' else 'inbox',
                                 accounts=mail_accounts,account_id=selected_account)

    if workspace_page == '问答工作台':
        if st.session_state.get('advanced_chat'):
            st.button('返回助手对话', on_click=_open_chat_workspace)
            _render_chat_workspace(health=sidebar_health)
        else:
            _render_agent_panel()
    elif workspace_page == '我的邮箱':
        _render_mail_page()
    else:
        _render_mail_page()
        if workspace_page == '同步与设置':
            with st.container(key='settings_tools'), st.expander('后台任务与高级工具', expanded=False):
                _render_job_toggle()
                _render_jobs()
                st.button('打开高级工具', on_click=_open_advanced_chat)

    # Render recent conversations after main content so newly completed turns
    # appear immediately in the left sidebar without an extra rerun.
    with sidebar_sessions_slot:
        _render_sidebar_sessions()


if __name__ == "__main__" or _in_streamlit_runtime():
    _run_app()
