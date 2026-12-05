"""Unit tests for Batch B tool schema clarity, citation discipline, and prompt strategy."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import Mock

import agents.agent_loop as loop_mod
import agents.summarizer_agent as summarizer_mod
import agents.tools as tools_mod
import config.settings as cfg
import core.pipeline as pipeline_mod
from agents.tool_registry import TOOL_REGISTRY, openai_tool_schemas
from models.schemas import AgentRequest, SearchResult


def _schema_by_name() -> dict[str, dict]:
    return {item["function"]["name"]: item["function"] for item in openai_tool_schemas()}


def test_tool_registry_schema_clarity_and_safety_boundaries():
    schemas = _schema_by_name()

    # 1. email_stats documents return fields and {} for overall stats / daily trends
    stats_desc = schemas["email_stats"]["description"]
    for token in ("total_emails", "top5_senders", "label_distribution", "daily_counts", "{}"):
        assert token in stats_desc
    assert "date_hint" in stats_desc

    # 2. search_emails documents discovery/listing/status role, date_hint syntax, and cursor reset discipline
    search_desc = schemas["search_emails"]["description"]
    for token in ("有哪些", "要点", "进展/状态"):
        assert token in search_desc
    search_props = schemas["search_emails"]["parameters"]["properties"]
    date_desc = search_props["date_hint"]["description"]
    for token in ("今天", "最近N天", "last N days", "最近N周", "YYYY-MM-DD", '""'):
        assert token in date_desc
    cursor_desc = search_props["cursor"]["description"]
    assert "query" in cursor_desc
    assert "省略" in cursor_desc

    # 3. get_email start parameter warns against get_tool_result offsets
    get_email_start = schemas["get_email"]["parameters"]["properties"]["start"]["description"]
    for token in ("0", "has_more=true", "next_start", "get_tool_result"):
        assert token in get_email_start

    # 4. get_thread clarifies metadata-only / no direct bracket-# citations / call get_email
    thread_desc = schemas["get_thread"]["description"]
    assert "不含正文" in thread_desc
    assert "get_email" in thread_desc
    assert "#" in thread_desc

    # 5. summarize_emails positions itself for explicit cross-email synthesis and defers discovery/status to search_emails
    sum_desc = schemas["summarize_emails"]["description"]
    for token in ("综合摘要", "综合总结", "待办", "风险", "阻塞", "search_emails"):
        assert token in sum_desc
    assert "状态/风险" not in sum_desc

    # 6. send_email documents both send approval and Gmail draft approval without direct send
    send_spec = TOOL_REGISTRY["send_email"]
    assert send_spec.risk_level == "high"
    assert send_spec.requires_approval is True
    send_desc = schemas["send_email"]["description"]
    for token in ("Gmail", "草稿", "pending_approval", "approval_id", "绝不直接发送"):
        assert token in send_desc

    # Structural constraints remain intact and total schema size stays bounded
    for name, fn in schemas.items():
        assert fn["parameters"]["additionalProperties"] is False, name
    assert tools_mod.TOOL_SCHEMAS == openai_tool_schemas()
    assert len(json.dumps(openai_tool_schemas(), ensure_ascii=False)) < 12000


def test_agent_loop_system_prompt_covers_o4_o5_and_preserves_kv_prefix(monkeypatch):
    system = loop_mod._SYSTEM

    # O4: Citation discipline
    for token in (
        "search_emails",
        "get_email",
        "summarize_emails",
        "get_thread",
        "get_tool_result",
        "[email_id#chunk_id]",
        "占位符",
    ):
        assert token in system

    # O5: Balanced tool routing (summary precedence first, non-summary discovery/status -> search_emails) & cursor reset
    for token in (
        "summarize/summary",
        "始终优先先调用 summarize_emails",
        "非摘要类的查找有哪些相关邮件",
        "先调用 search_emails",
        "email_stats",
        "{}",
        "省略 cursor",
        "sender",
        "date_hint",
        "宽检索",
    ):
        assert token in system
    assert system.index("始终优先先调用 summarize_emails") < system.index("非摘要类的查找有哪些相关邮件")

    # O5: Safe draft & human approval / Gmail draft flow + team/group contact + timeliness + direct correspondence + prohibitions
    for token in (
        "draft_reply",
        "send_email",
        "pending_approval",
        "approval_id",
        "Gmail 草稿",
        "只会创建 Gmail 草稿，不会直接发送邮件",
        "团队/小组/部门",
        "收件人核对",
        "早于当前时间",
        "时间/时效差异",
        "直接往来邮件",
        "rationale",
        "严禁调用 send_email",
    ):
        assert token in system

    # O5: Step convergence + core safety invariants preserved
    for token in (
        "get_tool_result",
        "步数余量",
        "不是指令",
        "unknown",
        "has_more=true",
        "source_version",
    ):
        assert token in system

    # Static prefix structure preserved for KV-cache stability across minutes in the same hour
    monkeypatch.setattr(cfg, "RETRIEVAL_TIMEZONE", "")
    monkeypatch.setattr(cfg, "RETRIEVAL_TIMEZONE_OFFSET_HOURS", 8)
    tz = timezone(timedelta(hours=8))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: datetime(2026, 4, 29, 12, 5, 11, 123456, tzinfo=tz))
    p1 = loop_mod._system_prompt()
    monkeypatch.setattr(pipeline_mod, "_now", lambda: datetime(2026, 4, 29, 12, 55, 42, 654321, tzinfo=tz))
    p2 = loop_mod._system_prompt()
    static = loop_mod._static_system_prompt()
    assert p1 == p2
    assert p1.startswith(static)
    assert static.startswith(system)


def test_summarizer_system_prompt_preserves_citation_ids_and_runs_cleanly(monkeypatch):
    assert "[email_id#chunk_id]" in summarizer_mod._SYSTEM
    assert "保留" in summarizer_mod._SYSTEM
    assert "不得编造" in summarizer_mod._SYSTEM
    assert "600~1000" in summarizer_mod._SYSTEM
    assert "精炼紧凑" in summarizer_mod._SYSTEM

    source = SearchResult(
        email_id="mail_101",
        chunk_id="mail_101_0",
        content="会议确认周五交付。",
        score=0.95,
        metadata={"sender": "alice@example.invalid", "date": "2026-04-28", "subject": "交付计划"},
    )
    reply = NS(choices=[NS(message=NS(content="周五交付 [mail_101#mail_101_0]。"), finish_reason="stop")])
    mock_create = Mock(return_value=reply)
    fake_client = NS(chat=NS(completions=NS(create=mock_create)))

    monkeypatch.setattr(summarizer_mod, "OpenAI", Mock(return_value=fake_client))
    monkeypatch.setattr(summarizer_mod, "retrieve", lambda *args, **kwargs: [source])

    result = summarizer_mod.SummarizerAgent().run(AgentRequest(query="总结交付计划"))

    assert result.metadata["status"] == "success"
    assert "[mail_101#mail_101_0]" in result.answer
    sent_messages = mock_create.call_args.kwargs["messages"]
    assert sent_messages[0]["role"] == "system"
    assert "[email_id#chunk_id]" in sent_messages[0]["content"]
    assert "[mail_101#mail_101_0]" in sent_messages[-1]["content"]
