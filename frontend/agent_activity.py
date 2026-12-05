"""Display only the Agent job explicitly bound to the current conversation."""

from core.state_machines import (
    JOB_ACTIVE_STATES,
    JOB_TERMINAL_STATES,
    describe_job_state,
    resolve_state_info,
)

_TERMINAL = JOB_TERMINAL_STATES | {'invalid'}


def _invalidate_http_cache(st):
    state = getattr(st, 'session_state', None)
    if state is None:
        return
    state['_http_read_cache_rev'] = int(state.get('_http_read_cache_rev', 0)) + 1
    state['_http_read_cache'] = {}


def render_agent_activity(st, get, post) -> bool:
    sid = st.session_state.get('session_id')
    job_id = (st.session_state.get('agent_job_by_session') or {}).get(sid)
    if not sid or not job_id:
        return False
    states = dict(st.session_state.get('agent_activity_states') or {})
    previous = states.get(job_id)
    delivered_ids = set(st.session_state.get('agent_activity_delivered') or [])
    already_delivered = previous == 'succeeded' and job_id in delivered_ids

    def still_current():
        return (st.session_state.get('session_id') == sid and
                (st.session_state.get('agent_job_by_session') or {}).get(sid) == job_id)

    @st.fragment(run_every=None if previous in _TERMINAL else 2)
    def activity():
        if not still_current():
            return
        # Completed and delivered jobs are immutable; skip redundant /jobs/{id} GETs on subsequent reruns.
        if already_delivered:
            return
        job = get('/jobs/' + job_id)
        # A fragment may finish after a navigation or session replacement.
        if not still_current():
            return
        if not isinstance(job, dict) or job.get('error'):
            st.warning('暂时无法读取任务状态，已保留当前任务。请稍后重试。')
            return
        result = job.get('result') or {}
        metadata = result.get('metadata') or {}
        if (job.get('id') != job_id or job.get('kind') != 'agent' or
                (metadata.get('session_id') and metadata['session_id'] != sid)):
            status = 'invalid'
        else:
            status = job.get('status')
        if status == 'succeeded' and isinstance(result.get('answer'), str) and result['answer'].strip():
            delivered = set(st.session_state.get('agent_activity_delivered') or [])
            messages = list(st.session_state.get('messages') or [])
            if job_id not in delivered:
                if not any(message.get('agent_job_id') == job_id for message in messages):
                    messages.append({'role': 'assistant', 'content': result['answer'],
                                     'intent': result.get('intent', ''), 'sources': result.get('sources') or [],
                                     'extra_metadata': metadata, 'agent_job_id': job_id})
                    st.session_state['messages'] = messages
                delivered.add(job_id)
                st.session_state['agent_activity_delivered'] = sorted(delivered)
                updated = dict(st.session_state.get('agent_activity_states') or {})
                updated[job_id] = status
                st.session_state['agent_activity_states'] = updated
                _invalidate_http_cache(st)
                st.rerun(scope='app')
        updated = dict(st.session_state.get('agent_activity_states') or {})
        old_status = updated.get(job_id)
        updated[job_id] = status
        st.session_state['agent_activity_states'] = updated
        # Refresh both the timer and the outer composer's busy state.
        if (old_status in _TERMINAL) != (status in _TERMINAL):
            _invalidate_http_cache(st)
            st.rerun(scope='app')
        job_info = (
            resolve_state_info(job, describe_job_state, required_keys=('label', 'effective_state'))
            if status != 'invalid'
            else describe_job_state({'status': status, 'cancel_requested': job.get('cancel_requested'),
                                     'resumable': job.get('resumable'),
                                     'resume_block_reason': job.get('resume_block_reason'),
                                     'error_code': job.get('error_code')})
        )
        if status in JOB_ACTIVE_STATES:
            caption = ('正在等待助手开始处理…' if status == 'queued'
                       else '正在停止本次任务…' if job_info.get('effective_state') == 'cancelling'
                       else '助手正在处理你的请求…')
            st.caption(caption)
            if job.get('cancel_requested'):
                st.info('停止请求已送达，正在等待当前步骤结束。')
            elif st.button('停止本次任务', key='agent_activity_cancel_' + job_id):
                response = post('/jobs/' + job_id + '/cancel')
                if not response or response.get('error'):
                    st.warning('停止请求未确认，请稍后核对任务状态。')
                else:
                    st.info('停止请求已送达，正在等待当前步骤结束。')
        elif status != 'succeeded' or not isinstance(result.get('answer'), str) or not result['answer'].strip():
            headline = '任务结束，但没有返回回答' if status == 'succeeded' else job_info['label']
            st.warning(headline + '。请到高级工具查看详情或恢复任务。')

    activity()
    if not still_current():
        return False
    return (st.session_state.get('agent_activity_states') or {}).get(job_id) not in _TERMINAL
