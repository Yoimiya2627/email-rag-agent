"""
RetrieverAgent: thin wrapper over the shared retrieval pipeline
(core.pipeline.retrieve) plus grounded answer generation.

The rewrite / filter-extraction / hybrid-search / post-filter / rerank logic
now lives in core/pipeline.py so the agent, the streaming endpoint and the
evaluation scripts all exercise the exact same pipeline.
"""
from __future__ import annotations

import inspect
import logging

from models.schemas import AgentRequest, AgentResponse
from core.pipeline import retrieve
from core.generator import generate_answer
from core.model_outcomes import display_text, outcome_metadata

logger = logging.getLogger(__name__)


def _accepts_kwarg(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _call_retrieve(
    query: str,
    *,
    filters=None,
    history=None,
    rewritten_query: str | None = None,
    reference_time=None,
    always_pass_filters: bool = False,
):
    kwargs = {"history": history}
    if always_pass_filters or (filters is not None and _accepts_kwarg(retrieve, "filters")):
        kwargs["filters"] = filters
    if rewritten_query is not None and _accepts_kwarg(retrieve, "rewritten_query"):
        kwargs["rewritten_query"] = rewritten_query
    if reference_time is not None and _accepts_kwarg(retrieve, "reference_time"):
        kwargs["reference_time"] = reference_time
    return retrieve(query, **kwargs)


class RetrieverAgent:
    def prepare_contexts(
        self,
        query: str,
        *,
        filters=None,
        history=None,
        rewritten_query: str | None = None,
        reference_time=None,
    ):
        """Public: run the full retrieval pipeline and return the reranked
        SearchResult list.

        Kept as a public method so callers (e.g. the streaming endpoint) can
        plug the contexts into a streaming generator without going through
        run().
        """
        return _call_retrieve(
            query,
            filters=filters,
            history=history,
            rewritten_query=rewritten_query,
            reference_time=reference_time,
            always_pass_filters=True,
        )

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
        reranked = _call_retrieve(
            request.query,
            filters=filters,
            history=history,
            rewritten_query=rewritten_query,
            reference_time=reference_time,
        )
        answer = generate_answer(request.query, reranked, history=history)
        return AgentResponse(answer=display_text(answer), sources=reranked,
                             metadata=outcome_metadata(answer))


RetrieverAgent._REAL_RUN = staticmethod(RetrieverAgent.run)
_REAL_RUN = RetrieverAgent.run
