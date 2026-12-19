"""
AnalyzerAgent: computes statistical summaries (top senders, label distribution,
daily volume) and uses LLM to interpret results in natural language.

`compute_email_stats()` is a module-level function so the agent tool layer
(agents/tools.py) can reuse the exact same stats computation without reaching
into the agent.
"""
from __future__ import annotations

import copy
import json
import logging
from typing import Any, Dict, Iterator

from openai import OpenAI

from models.schemas import AgentRequest, AgentResponse
from core.embedder import get_all_metadata as get_all_chunks
from core.generator import AgentStreamHandle, iter_stream_completion
from agents.runtime import remaining_timeout
from core.memory import build_model_messages
from core.model_outcomes import ModelText, display_text, outcome_metadata, text_from_choice
import config.settings as cfg

from core.model_clients import _configured_model, create_completion, get_model_client

logger = logging.getLogger(__name__)

_SYSTEM = (
    "你是邮件数据分析专家。根据统计数据，用清晰、简洁的语言回答用户的分析问题。"
    "只按 coverage 中的明确范围解释；未解析用户自然语言范围，不能把全索引统计冒充指定期间或指定集合。"
    "若用户指定了时间范围或特定集合但统计数据未按该条件单独筛选，必须先在开头说明当前仅为全索引统计范围，再给出全索引发件人排行与总量，切勿先断言指定期间的结论。"
    "在明确范围的前提下保持简明扼要：除非用户明确要求逐日明细，否则仅汇总关键日期区间、峰值与总量，避免逐日列表铺陈。"
    "存在未读附件、解码疑点或同步不完整时明确说明，日期较新也不自动代表结论仍有效。"
)


def compute_email_stats() -> Dict[str, Any]:
    """Deterministic whole-index statistics; natural-language scope is not inferred."""
    from core.evidence_pages import compute_scoped_stats
    return compute_scoped_stats(get_all_chunks())


def _compact_stats_for_prompt(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Build a token-compact prompt copy of email stats without mutating ``stats``."""
    if not isinstance(stats, dict):
        return copy.deepcopy(stats)
    compact = copy.deepcopy(stats)
    compact.pop("source_set_hash", None)
    compact.pop("source_version", None)

    daily = compact.get("daily_counts")
    if isinstance(daily, list):
        daily_map: Dict[str, Any] = {}
        convertible = True
        for item in daily:
            if isinstance(item, dict) and "date" in item and "count" in item:
                key = str(item["date"])
                if key in daily_map:
                    convertible = False
                    break
                daily_map[key] = item["count"]
            else:
                convertible = False
                break
        if convertible:
            compact["daily_counts"] = daily_map

    senders = compact.get("top5_senders")
    if isinstance(senders, list):
        sender_map: Dict[str, Any] = {}
        convertible = True
        for item in senders:
            if isinstance(item, dict) and "sender" in item and "count" in item:
                key = str(item["sender"])
                if key in sender_map:
                    convertible = False
                    break
                sender_map[key] = item["count"]
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                key = str(item[0])
                if key in sender_map:
                    convertible = False
                    break
                sender_map[key] = item[1]
            else:
                convertible = False
                break
        if convertible:
            compact["top5_senders"] = sender_map

    return compact


class AnalyzerAgent:
    def __init__(self):
        self._client = get_model_client(factory=OpenAI)

    def _prepare(self, request: AgentRequest | str, memory=None):
        remaining_timeout(cfg.LLM_TIMEOUT)
        query = request if isinstance(request, str) else request.query
        stats = compute_email_stats()
        stats_json = json.dumps(
            _compact_stats_for_prompt(stats),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        history = memory.to_messages() if memory is not None else None
        messages = build_model_messages(
            _SYSTEM,
            f"邮件统计数据如下：\n{stats_json}\n\n用户问题：{query}",
            history,
            stage="analyze",
            model=_configured_model(),
            model_revision=getattr(cfg, "MODEL_REVISION", None),
            max_output_tokens=1000,
            original_request=query,
        )
        return stats, messages

    def run(self, request: AgentRequest, memory=None) -> AgentResponse:
        active_model = _configured_model()
        stats, messages = self._prepare(request, memory=memory)
        resp = create_completion(self._client, stage="analyze",
            model=active_model,
            messages=messages,
            temperature=0.2,
            max_tokens=1000,
            timeout=remaining_timeout(cfg.LLM_TIMEOUT),
        )
        remaining_timeout(cfg.LLM_TIMEOUT)
        answer = text_from_choice(resp.choices[0] if resp.choices else None)
        return AgentResponse(
            answer=display_text(answer),
            sources=[],
            metadata={**stats, **outcome_metadata(answer)},
        )

    def stream_run(self, request: AgentRequest | str, memory=None) -> AgentStreamHandle:
        active_model = _configured_model()
        stats, messages = self._prepare(request, memory=memory)
        base_metadata = copy.deepcopy(stats)
        stream_state = {"completed": False}

        def _tokens() -> Iterator[str]:
            stream = create_completion(
                self._client,
                stage="analyze",
                model=active_model,
                messages=messages,
                temperature=0.2,
                max_tokens=1000,
                stream=True,
                timeout=remaining_timeout(cfg.LLM_TIMEOUT),
            )
            yield from iter_stream_completion(stream)
            stream_state["completed"] = True

        def _finish(answer: str) -> AgentResponse:
            outcome_input = (
                ModelText(answer, finish_reason="stop")
                if stream_state["completed"] and isinstance(answer, str) and not isinstance(answer, ModelText) and answer.strip()
                else answer
            )
            return AgentResponse(
                answer=display_text(outcome_input),
                sources=[],
                metadata={**copy.deepcopy(stats), **outcome_metadata(outcome_input)},
            )

        return AgentStreamHandle(
            tokens=_tokens(),
            sources=[],
            base_metadata=base_metadata,
            _finish=_finish,
        )


AnalyzerAgent._REAL_RUN = staticmethod(AnalyzerAgent.run)
_REAL_RUN = AnalyzerAgent.run
