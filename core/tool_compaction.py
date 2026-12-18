"""Deterministic reference replacement at closed, read-only tool boundaries."""
from __future__ import annotations

import copy
import hashlib
import json

from core.tool_results import ToolResultUnavailable, trusted_result_scope

POLICY_VERSION = 'closed-tool-refs-v1'


def task_memory_guard(context, *, summary_refs=None):
    """Fingerprint task semantics without invalidating on transcript appends.

    Only summaries actually supplied to this run are pinned. A freshly generated
    unused summary must not prevent safe recovery of an otherwise unchanged run.
    """
    trusted_result_scope(context)
    state = context.session_repository.context_state(context.owner_id, context.session_id)
    projection = {'task_id':state.get('task_id'), 'task_state':state.get('task_state'),
        'facts': [{key:fact.get(key) for key in ('key','version','status','source_turn_id','value','kind','task_id','scope')}
                  for fact in state.get('facts', [])],
        'corrections':[{key:event.get(key) for key in ('event_id','event_type','text','revision','task_id','status')}
                       for event in state.get('user_events', []) if event.get('event_type') == 'current_user_correction'
                       and event.get('status') not in ('resolved','superseded','revoked')]}
    def digest(value):
        return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',', ':')).encode()).hexdigest()
    if summary_refs is None:
        try:
            material = json.loads((context.task_context or {}).get('text') or '{}')
        except (ValueError, TypeError):
            raise ToolResultUnavailable('task_material_invalid') from None
        summaries = [row.get('summary', {}) for row in material.get('derived_summaries', [])]
        summary_refs = []
        for summary in summaries:
            summary_id = summary.get('summary_id')
            current = state.get('summary')
            if not summary_id or not current or current.get('summary_id') != summary_id:
                raise ToolResultUnavailable('checkpoint_summary_invalidated')
            summary_refs.append({'summary_id':summary_id,'source_hash':digest({key:current.get(key)
                for key in ('summary_id','sources','input_sha256','epoch','source_revision','schema_version','prompt_version')})})
    if not isinstance(summary_refs,list) or len(summary_refs)>10:
        raise ToolResultUnavailable('checkpoint_summary_refs_invalid')
    for ref in summary_refs:
        current = state.get('summary')
        if not current or current.get('summary_id') != ref.get('summary_id') or ref.get('source_hash') != digest({key:current.get(key)
                for key in ('summary_id','sources','input_sha256','epoch','source_revision','schema_version','prompt_version')}):
            raise ToolResultUnavailable('checkpoint_summary_invalidated')
    trusted_result_scope(context)
    return {'state_hash':digest(projection), 'summary_refs':summary_refs}


def validate_task_memory_guard(guard, context):
    if not isinstance(guard,dict) or task_memory_guard(context,summary_refs=guard.get('summary_refs', [])) != guard:
        raise ToolResultUnavailable('checkpoint_task_memory_changed')


def revalidate_restored_evidence(context, *, loader=None):
    """Keep recovered citation ranges only if current indexed text still matches.

    This verifies existing visibility, never adds an unread range to evidence.
    Missing indexes/version changes remove citation authority, not tool counters.
    """
    if not context.visible_evidence:
        return
    from core.evidence import evidence_reference, text_hash
    if loader is None:
        from core.embedder import get_indexed_email
        loader = get_indexed_email
    cache, invalid = {}, []
    for pair, source in list(context.visible_evidence.items()):
        try:
            if pair[0] not in cache:
                cache[pair[0]] = loader(pair[0])
            row = next(item for item in cache[pair[0]].get('chunks', []) if item.get('chunk_id') == pair[1])
            current = evidence_reference(row)
            for ref in source.get('visible_ranges', [evidence_reference(source)]):
                if any(current.get(key) != ref.get(key) for key in ('source_version','source_sha256','chunk_sha256')):
                    raise ValueError('source version changed')
                start, end = ref['visible_start'], ref['visible_end']
                if type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(row['content']) or text_hash(row['content'][start:end]) != ref['visible_hash']:
                    raise ValueError('source range changed')
        except Exception:
            invalid.append(pair)
    for pair in invalid:
        context.visible_evidence.pop(pair, None)
    context.context_metrics['restored_evidence_invalidated'] = context.context_metrics.get('restored_evidence_invalidated', 0) + len(invalid)


def _dedup_coverage_rows(rows):
    deduped = []
    seen = set()
    for row in rows:
        key = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str)
        if key not in seen:
            seen.add(key)
            deduped.append(row)
    return deduped


def _collapse_ws(text: str) -> str:
    return ' '.join(text.split())


def _extract_body_digest(raw_text: str, subject: str = '', *, max_chars: int = 55) -> str:
    """Extract a 45-60 char body/snippet digest while stripping redundant Subject headers."""
    if not isinstance(raw_text, str) or max_chars <= 0:
        return ''
    text = raw_text.strip()
    if not text:
        return ''
    subj_clean = _collapse_ws(str(subject)) if subject else ''
    if text.lower().startswith('subject:'):
        first_line, sep, remainder = text.partition('\n')
        header_val = _collapse_ws(first_line[len('subject:'):])
        if sep:
            if remainder.strip() and (not subj_clean or header_val == subj_clean or subj_clean in header_val):
                text = remainder.strip()
            elif not remainder.strip() and (not subj_clean or header_val == subj_clean):
                return ''
        elif not subj_clean or header_val == subj_clean:
            return ''
        elif subj_clean and header_val.startswith(subj_clean):
            tail = header_val[len(subj_clean):].strip()
            if tail:
                text = tail
    return _collapse_ws(text)[:max_chars]


def _format_item_previews(items: list, *, max_chars: int, body_excerpt_chars: int = 55) -> str:
    parts = []
    used = 0
    for row in items:
        if not isinstance(row, dict):
            continue
        email_id = row.get('email_id')
        turn_id = row.get('turn_id')
        header = ''
        digest = ''
        if isinstance(email_id, str) and email_id:
            meta = row.get('metadata') if isinstance(row.get('metadata'), dict) else {}
            subject = row.get('subject') or meta.get('subject') or ''
            subject_clean = _collapse_ws(str(subject))[:30] if subject else ''
            header = f'{email_id}:{subject_clean}' if subject_clean else email_id
            if body_excerpt_chars > 0:
                raw_body = row.get('snippet') or row.get('content') or row.get('body') or ''
                if isinstance(raw_body, str) and raw_body.strip():
                    digest = _extract_body_digest(raw_body, str(subject), max_chars=body_excerpt_chars)
            entry = f'{header} | {digest}' if digest else header
        elif isinstance(turn_id, str) and turn_id:
            entry = f'turn:{turn_id}'
        else:
            continue
        sep = 2 if parts else 0
        if used + sep + len(entry) > max_chars:
            if not parts:
                parts.append(entry[:max_chars])
            elif header and used + sep + len(header) <= max_chars:
                avail = max_chars - used - sep - len(header) - 3
                partial = f'{header} | {digest[:avail]}' if (digest and avail >= 20) else header
                parts.append(partial)
                used += sep + len(partial)
            break
        parts.append(entry)
        used += sep + len(entry)
    return '; '.join(parts)


def _build_compact_preview(result: dict, *, max_chars: int = 280) -> str:
    """Build a short non-authoritative index hint so the model remembers compacted calls."""
    if not isinstance(result, dict):
        return ''
    data = result.get('data')
    if isinstance(data, str):
        text = _collapse_ws(data)[:200]
        candidates = result.get('candidate_sources')
        if isinstance(candidates, list) and candidates:
            ids = []
            seen = set()
            for row in candidates:
                eid = row.get('email_id') if isinstance(row, dict) else None
                if isinstance(eid, str) and eid and eid not in seen:
                    seen.add(eid)
                    ids.append(eid)
            if ids:
                suffix = ' | sources:' + ','.join(ids)
                if len(text) + len(suffix) <= max_chars:
                    return text + suffix
                if max_chars - len(text) > len(' | sources:') + 4:
                    return (text + suffix)[:max_chars]
        return text[:max_chars]
    if isinstance(data, list):
        return _format_item_previews(data, max_chars=max_chars)[:max_chars]
    if isinstance(data, dict):
        page_kind = data.get('page_kind')
        if page_kind == 'search_candidates' and isinstance(data.get('items'), list):
            items_preview = _format_item_previews(data['items'], max_chars=max_chars - 8)
            if items_preview:
                return ('search: ' + items_preview)[:max_chars]
        if page_kind == 'thread_metadata' and isinstance(data.get('items'), list):
            tid = str(data.get('thread_id') or '')[:40]
            prefix = f'thread {tid}: ' if tid else 'thread: '
            items_preview = _format_item_previews(
                data['items'], max_chars=max(20, max_chars - len(prefix)), body_excerpt_chars=0
            )
            if items_preview:
                return (prefix + items_preview)[:max_chars]
        if page_kind == 'email_text' or (isinstance(data.get('email_id'), str) and data.get('email_id')):
            eid = str(data.get('email_id') or '')
            raw_subject = str(data.get('subject') or '')
            subject = _collapse_ws(raw_subject)[:30]
            chunks = data.get('chunks')
            body = ''
            if isinstance(chunks, list) and chunks and isinstance(chunks[0], dict):
                body = str(chunks[0].get('content') or '')
            elif isinstance(data.get('body'), str):
                body = data['body']
            body_head = _extract_body_digest(body, raw_subject, max_chars=180)
            header = f'{eid}:{subject}' if subject else eid
            if header and body_head:
                return f'{header} | {body_head}'[:max_chars]
            return (header or body_head)[:max_chars]
        if 'total_emails' in data:
            parts = [f"total_emails={data.get('total_emails')}"]
            top = data.get('top5_senders')
            if isinstance(top, list) and top:
                senders = [
                    f"{row.get('sender')}({row.get('count')})"
                    for row in top[:3]
                    if isinstance(row, dict) and row.get('sender') is not None
                ]
                if senders:
                    parts.append('top=' + ','.join(senders))
            return '; '.join(parts)[:max_chars]
        if isinstance(data.get('items'), list):
            items_preview = _format_item_previews(data['items'], max_chars=max_chars)
            if items_preview:
                return items_preview[:max_chars]
        if isinstance(data.get('text'), str) and data['text'].strip():
            return _collapse_ws(data['text'])[:min(200, max_chars)]
    return ''


def select_compaction_keep_groups(
    messages,
    context,
    *,
    schemas=None,
    model=None,
    model_revision=None,
    stage: str = 'agent_plan',
    max_output_tokens: int | None = None,
    pressure_threshold: float | None = None,
) -> int | None:
    """Return keep_groups=1 only when real context pressure exceeds threshold (default >60%).

    Returns None below threshold so multi-step tool results are retained verbatim
    without premature amnesia or unnecessary KV-cache prefix invalidation.
    """
    import config.settings as cfg
    from core.context_budget import measure_context, model_profile, within_budget

    char_limit = int(getattr(context, 'context_char_limit', 0) or getattr(cfg, 'AGENT_CONTEXT_CHAR_LIMIT', 60000))
    token_limit = getattr(context, 'context_token_limit', None)
    if token_limit is None:
        token_limit = int(getattr(cfg, 'MODEL_CONTEXT_TOKENS', 0))
    profile = model_profile(model, stage)
    model_revision = profile['revision'] or model_revision
    if profile['context_tokens']:
        token_limit = min(token_limit, profile['context_tokens']) if token_limit else profile['context_tokens']
    if max_output_tokens is not None:
        safety = int(getattr(cfg, 'MODEL_CONTEXT_SAFETY_TOKENS', 128))
        output_reserve = max_output_tokens + safety
    else:
        output_reserve = getattr(context, 'output_token_reserve', None)
        if output_reserve is None:
            output_reserve = int(getattr(cfg, 'MODEL_OUTPUT_RESERVE_TOKENS', 0))

    usage = measure_context(
        messages,
        schemas,
        token_counter=getattr(context, 'token_counter', None),
        model=model,
        model_revision=model_revision,
        stage=stage,
    )
    char_pressure = (usage['context_chars'] / char_limit) if char_limit > 0 else 0.0
    if token_limit and token_limit > 0:
        usable_tokens = max(1, token_limit - output_reserve)
        if usage.get('token_estimation_method') == 'utf8_bytes_upper_bound':
            # utf8_bytes_upper_bound inflates CJK by 1.25x (~1.9x real BPE) as a hard ceiling;
            # use 1.0 token/char for soft pressure so 23-33K CJK trajectories stay <=60%.
            soft_tokens = usage['context_chars'] + 8 * len(messages) + 16
        else:
            soft_tokens = usage['estimated_input_tokens']
        token_pressure = soft_tokens / usable_tokens
    else:
        token_pressure = 0.0
    pressure = max(char_pressure, token_pressure)

    raw_threshold = (
        getattr(cfg, 'CONTEXT_TOOL_COMPACTION_PRESSURE', 0.60)
        if pressure_threshold is None
        else pressure_threshold
    )
    threshold = float(raw_threshold)
    if not 0.0 < threshold <= 1.0:
        threshold = 0.60

    hard_budget_exceeded = (
        char_limit > 0
        and not within_budget(
            usage,
            char_limit=char_limit,
            token_limit=max(0, int(token_limit or 0)),
            output_reserve=max(0, int(output_reserve or 0)),
        )
    )
    metrics = getattr(context, 'context_metrics', None)
    if isinstance(metrics, dict):
        metrics['compaction_pressure'] = round(pressure, 4)
        metrics['compaction_pressure_threshold'] = round(threshold, 4)
    if hard_budget_exceeded or pressure > threshold:
        return 1
    return None


def _encode_compacted_stub(value: dict, preview: str, original_len: int) -> str | None:
    if preview:
        preview = preview[:280]
        encoded = json.dumps({**value, 'compact_preview': preview}, ensure_ascii=False, separators=(',', ':'))
        if len(encoded) < original_len:
            return encoded
        base_encoded = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
        if len(base_encoded) >= original_len:
            return None
        budget = original_len - len(base_encoded) - len(',"compact_preview":""') - 1
        if budget >= 20:
            shrunk = preview[:budget]
            while shrunk:
                encoded = json.dumps({**value, 'compact_preview': shrunk}, ensure_ascii=False, separators=(',', ':'))
                if len(encoded) < original_len:
                    return encoded
                step = max(1, len(encoded) - original_len + 1)
                shrunk = shrunk[:-step] if step < len(shrunk) else ''
        return base_encoded
    base_encoded = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return base_encoded if len(base_encoded) < original_len else None


def compact_tool_messages(messages, context, *, history_message_count=0, keep_groups=1):
    """Never remove calls, user text, pending actions, or backend execution state.

    Only old closed groups of successful read-only results can replace payloads.
    Stored pages are historical text, not a new source of citation authority.
    """
    if not context.tool_result_store or not context.tool_result_refs:
        return messages
    from agents.tool_registry import TOOL_REGISTRY
    groups = []
    index = 2 + history_message_count
    while index < len(messages):
        message = messages[index]
        calls = message.get('tool_calls') if message.get('role') == 'assistant' else None
        if not calls:
            index += 1
            continue
        ids = [str(call.get('id', '')) for call in calls]
        end = index + 1
        results = []
        while end < len(messages) and messages[end].get('role') == 'tool':
            results.append(messages[end])
            end += 1
        if not ids or len(set(ids)) != len(ids) or [str(row.get('tool_call_id', '')) for row in results] != ids:
            # No compaction crosses an unresolved protocol boundary.
            break
        decoded = []
        try:
            decoded = [json.loads(row.get('content', '{}')) for row in results]
        except (ValueError, TypeError):
            break
        if any(not isinstance(row, dict) for row in decoded):
            break
        # Risk classification comes from the trusted local registry, not result text.
        if any(call.get('function', {}).get('name') not in TOOL_REGISTRY or
               TOOL_REGISTRY[call['function']['name']].risk_level != 'low' for call in calls):
            break
        if any(row.get('side_effect_state', 'none') != 'none' for row in decoded):
            break
        if any(row.get('status') not in {'success', 'error'} for row in decoded):
            break
        if any(row.get('status') == 'error' for row in decoded):
            # Low-risk read-only errors have no side effects; keep them verbatim
            # without preventing compaction of subsequent successful read-only groups.
            index = end
            continue
        groups.append((index, end, ids, decoded))
        index = end
    selected = groups[:-keep_groups] if keep_groups > 0 else groups
    if not selected:
        return messages
    scope = trusted_result_scope(context)
    output = copy.deepcopy(messages)
    replaced = 0
    for begin, end, ids, decoded in selected:
        if any(call_id not in context.tool_result_refs for call_id in ids):
            continue
        for call_id in ids:
            ref = context.tool_result_refs[call_id]
            context.tool_result_store.load(ref['result_id'], content_hash=ref['content_hash'], **scope)
        for offset, (call_id, result) in enumerate(zip(ids, decoded), begin + 1):
            ref = context.tool_result_refs[call_id]
            if result.get('compaction_policy') == POLICY_VERSION:
                continue
            value = {'_tool_result': 1, 'status': result['status'], 'side_effect_state': result.get('side_effect_state', 'none'),
                     'error_code': result.get('error_code'), 'result_ref': ref, 'compaction_policy': POLICY_VERSION,
                     'material_type': 'historical_tool_result', 'evidence_refs': [],
                     'coverage': 'Original output omitted; use get_tool_result to read snapshot; reread get_email for current citations.'}
            # Preserve the original coverage and attachment uncertainty at every nesting level.
            def coverage_rows(item):
                rows = []
                if isinstance(item, dict):
                    if 'coverage' in item:
                        rows.append(item['coverage'])
                    for key, child in item.items():
                        if key != 'coverage':
                            rows.extend(coverage_rows(child))
                elif isinstance(item, list):
                    for child in item:
                        rows.extend(coverage_rows(child))
                return rows
            value['source_coverage'] = _dedup_coverage_rows(coverage_rows(result))
            encoded = _encode_compacted_stub(
                value, _build_compact_preview(result), len(output[offset]['content'])
            )
            if encoded is not None:
                output[offset]['content'] = encoded
                replaced += 1
    context.context_metrics['compacted_tool_results'] = context.context_metrics.get('compacted_tool_results', 0) + replaced
    return output


def validate_checkpoint_references(checkpoint, context):
    version = checkpoint.get('version', 1)
    if version == 1:
        if context.session_repository is not None:
            raise ToolResultUnavailable('legacy_context_checkpoint_requires_restart')
        if checkpoint.get('compaction_policy') or checkpoint.get('tool_result_refs'):
            raise ToolResultUnavailable('checkpoint_version_downgrade')
        return
    if version != 2 or checkpoint.get('compaction_policy') != POLICY_VERSION:
        raise ToolResultUnavailable('checkpoint_policy_mismatch')
    if (checkpoint.get('owner_id'), checkpoint.get('session_id'), checkpoint.get('context_epoch'), checkpoint.get('run_id')) != (
            context.owner_id, context.session_id, context.context_epoch, context.run_id):
        raise ToolResultUnavailable('checkpoint_scope_mismatch')
    refs = checkpoint.get('tool_result_refs', {})
    if not isinstance(refs, dict) or len(refs) > 512:
        raise ToolResultUnavailable('checkpoint_references_invalid')
    scope = trusted_result_scope(context)
    if refs and context.tool_result_store is None:
        raise ToolResultUnavailable('result_store_unavailable')
    for message in checkpoint.get('messages', []):
        if message.get('role') != 'tool':
            continue
        try:
            result = json.loads(message.get('content', '{}'))
        except (ValueError, TypeError):
            raise ToolResultUnavailable('checkpoint_tool_message_invalid') from None
        if isinstance(result, dict) and result.get('result_ref') is not None:
            if refs.get(str(message.get('tool_call_id'))) != result['result_ref']:
                raise ToolResultUnavailable('checkpoint_unregistered_reference')
    for call_id, ref in refs.items():
        if not isinstance(call_id, str) or not isinstance(ref, dict) or not any(
                step.get('tool_call_id') == call_id and step.get('result_ref') == ref
                for step in checkpoint.get('steps', [])):
            raise ToolResultUnavailable('checkpoint_call_mismatch')
        _, actual = context.tool_result_store.load(ref['result_id'], content_hash=ref['content_hash'], **scope)
        if actual != ref:
            raise ToolResultUnavailable('checkpoint_reference_mismatch')
