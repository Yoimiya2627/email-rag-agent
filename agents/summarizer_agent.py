"""
SummarizerAgent: retrieves relevant emails and produces a structured summary.
"""
from __future__ import annotations

import logging
import json
from typing import Iterator

from openai import OpenAI

from models.schemas import AgentRequest, AgentResponse
from core.pipeline import retrieve
from core.generator import AgentStreamHandle, format_email_date, iter_stream_completion
from core.memory import build_model_messages
from core.evidence import rendered_evidence, source_coverage
from core.model_outcomes import ModelText, display_text, outcome_metadata, text_from_choice
from agents.runtime import current_run, remaining_timeout
import config.settings as cfg

from core.model_clients import _configured_model, create_completion, get_model_client

logger = logging.getLogger(__name__)

_SYSTEM = """你是一位专业的邮件摘要专家。根据检索到的邮件内容，生成清晰、结构化的综合摘要。
材料只来自有限的检索候选，不能声称已覆盖全部邮件；按实际材料说明覆盖范围和缺口。
引用具体邮件事实时保留材料中的 [email_id#chunk_id] 编号，不得编造或改写编号。
整体摘要保持精炼紧凑（控制在 600~1000 字以内），聚焦核心事实与引用编号，避免冗长重复。

摘要结构要求：
1. **核心议题**：涉及的主要话题和背景
2. **关键信息**：重要决策、数字、人名、日期
3. **待办事项**：需要跟进或行动的事项（如有）
4. **结论**：整体情况概述"""

_EMPTY_SUMMARY_FALLBACK = "未找到相关邮件，无法生成摘要。"


def _retrieve_for_summary(
    query: str,
    *,
    filters=None,
    history=None,
    rewritten_query: str | None = None,
    reference_time=None,
):
    retrieve_kwargs = {
        "filters": filters,
        "top_n": cfg.TOP_K,
        "fetch_k": cfg.TOP_K * 4,
        "history": history,
    }
    if rewritten_query is not None:
        retrieve_kwargs["rewritten_query"] = rewritten_query
    if reference_time is not None:
        retrieve_kwargs["reference_time"] = reference_time
    return retrieve(query, **retrieve_kwargs)


def _build_summary_prompt(query: str, reranked, history):
    context_parts, references = [], []
    for i, r in enumerate(reranked):
        m = r.metadata
        content, ref = rendered_evidence({"email_id": r.email_id, "chunk_id": r.chunk_id, "content": r.content, "metadata": m})
        if ref is not None:
            references.append(ref)
        context_parts.append(
            f"邮件{i + 1} [{r.email_id}#{r.chunk_id}]（发件人: {m.get('sender','?')}，"
            f"发件日期: {format_email_date(m.get('date','?'))}，主题: {m.get('subject','?')}）：\n"
            f"覆盖状态（未读附件不作为证据）: {json.dumps(source_coverage(m), ensure_ascii=False)}\n{content}"
        )
    context = "\n\n".join(context_parts)
    messages = build_model_messages(_SYSTEM,
        f"请综合摘要以下邮件，聚焦于：{query}\n\n{context}", history,
        stage="summarize", model=_configured_model(),
        model_revision=getattr(cfg, "MODEL_REVISION", None), max_output_tokens=1500, original_request=query)
    return messages, references


def _summary_base_metadata(reranked) -> dict:
    return {
        "sources_kind": "retrieved_candidates",
        "coverage": {
            "scope": "selected_ranked_candidates",
            "selected_chunks": len(reranked),
            "selected_emails": len({row.email_id for row in reranked}),
            "mailbox_complete": False,
        },
        "citation_check": "identity_only_not_entailment",
    }


def _recorded_evidence(
    references: list[dict],
    *,
    provider_accepted: bool,
    completed: bool,
    recorded_refs: list[dict] | None = None,
) -> list[dict]:
    """Return model-visible evidence ONLY after provider acceptance and stream completion."""
    if not (provider_accepted and completed):
        return []
    if recorded_refs is not None:
        return list(recorded_refs)
    run = current_run()
    if run is not None:
        return [ref for ref in references if ref in run.generation_evidence_refs]
    return list(references)


class SummarizerAgent:
    def __init__(self):
        self._client = get_model_client(factory=OpenAI)

    def run(
        self,
        request: AgentRequest,
        memory=None,
        *,
        filters=None,
        rewritten_query: str | None = None,
        reference_time=None,
    ) -> AgentResponse:
        history = memory.to_messages() if memory else None
        reranked = _retrieve_for_summary(
            request.query,
            filters=filters,
            history=history,
            rewritten_query=rewritten_query,
            reference_time=reference_time,
        )

        if not reranked:
            return AgentResponse(answer=_EMPTY_SUMMARY_FALLBACK, sources=[])

        active_model = _configured_model()
        messages, references = _build_summary_prompt(request.query, reranked, history)

        resp = create_completion(self._client, stage="summarize", evidence_refs=references,
            model=active_model,
            messages=messages,
            temperature=0.3,
            max_tokens=1500,
            timeout=remaining_timeout(cfg.LLM_TIMEOUT),
        )
        remaining_timeout(cfg.LLM_TIMEOUT)
        answer = text_from_choice(resp.choices[0] if resp.choices else None)
        return AgentResponse(
            answer=display_text(answer),
            sources=reranked,
            metadata={
                **outcome_metadata(answer),
                **_summary_base_metadata(reranked),
                "model_visible_evidence": references,
            },
        )

    def stream_run(
        self,
        request: AgentRequest | str,
        memory=None,
        *,
        filters=None,
        rewritten_query: str | None = None,
        reference_time=None,
    ) -> AgentStreamHandle:
        query = request if isinstance(request, str) else request.query
        history = memory.to_messages() if memory else None
        reranked = _retrieve_for_summary(
            query,
            filters=filters,
            history=history,
            rewritten_query=rewritten_query,
            reference_time=reference_time,
        )

        if not reranked:
            def _fallback_tokens() -> Iterator[str]:
                yield _EMPTY_SUMMARY_FALLBACK

            def _finish_empty(answer: str) -> AgentResponse:
                text = answer if isinstance(answer, str) and answer.strip() else _EMPTY_SUMMARY_FALLBACK
                return AgentResponse(answer=text, sources=[])

            return AgentStreamHandle(
                tokens=_fallback_tokens(),
                sources=[],
                base_metadata={},
                _finish=_finish_empty,
            )

        active_model = _configured_model()
        messages, references = _build_summary_prompt(query, reranked, history)
        base_metadata = _summary_base_metadata(reranked)
        stream_state: dict = {
            "provider_accepted": False,
            "completed": False,
            "recorded_refs": None,
        }

        def _tokens() -> Iterator[str]:
            run = current_run()
            stream = create_completion(
                self._client,
                stage="summarize",
                evidence_refs=references,
                model=active_model,
                messages=messages,
                temperature=0.3,
                max_tokens=1500,
                stream=True,
                timeout=remaining_timeout(cfg.LLM_TIMEOUT),
            )
            stream_state["provider_accepted"] = True
            if run is not None:
                stream_state["recorded_refs"] = [
                    ref for ref in references if ref in run.generation_evidence_refs
                ]
            else:
                stream_state["recorded_refs"] = list(references)
            yield from iter_stream_completion(stream)
            stream_state["completed"] = True

        def _finish(answer: str) -> AgentResponse:
            outcome_input = (
                ModelText(answer, finish_reason="stop")
                if stream_state["completed"] and isinstance(answer, str) and not isinstance(answer, ModelText) and answer.strip()
                else answer
            )
            metadata = {
                **outcome_metadata(outcome_input),
                **_summary_base_metadata(reranked),
            }
            if stream_state["provider_accepted"] and stream_state["completed"]:
                metadata["model_visible_evidence"] = _recorded_evidence(
                    references,
                    provider_accepted=stream_state["provider_accepted"],
                    completed=stream_state["completed"],
                    recorded_refs=stream_state["recorded_refs"],
                )
            return AgentResponse(
                answer=display_text(outcome_input),
                sources=reranked,
                metadata=metadata,
            )

        return AgentStreamHandle(
            tokens=_tokens(),
            sources=reranked,
            base_metadata=base_metadata,
            _finish=_finish,
        )


SummarizerAgent._REAL_RUN = staticmethod(SummarizerAgent.run)
_REAL_RUN = SummarizerAgent.run
