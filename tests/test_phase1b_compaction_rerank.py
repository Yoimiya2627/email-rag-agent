"""Phase 1B regression tests: Compaction amnesia fix, Judge >24K trimming, Rerank <=30 cap, telemetry, and eval cache isolation."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest

import agents.agent_loop as loop_mod
import agents.tools as tools_mod
import config.settings as cfg
import core.pipeline as pipeline_mod
import core.reranker as reranker_mod
import core.retriever as retriever_mod
from agents.runtime import RunContext, normalize_tool_result, use_run_context
from agents.tool_registry import openai_tool_schemas
from agents.tracing import load_events
from core.session_repository import SessionRepository
from core.tool_compaction import (
    POLICY_VERSION,
    _build_compact_preview,
    compact_tool_messages,
    select_compaction_keep_groups,
)
from core.tool_results import ToolResultStore, trusted_result_scope
from models.schemas import AgentRequest, AgentResponse, SearchResult
from scripts import artifact_retention
from scripts import run_agent_eval as evaluation


def _make_run_ctx(tmp_path, *, char_limit: int = 60000, token_limit: int = 64000) -> RunContext:
    repo = SessionRepository(tmp_path / "sessions.sqlite3")
    repo.append_turns(
        "local",
        "s-1b",
        [{"turn_id": "t0", "query": "初始化", "answer": "就绪", "metadata": {"status": "success"}}],
        expected_revision=0,
    )
    store = ToolResultStore(tmp_path / "tool_results.sqlite3")
    return RunContext(
        owner_id="local",
        session_id="s-1b",
        run_id="run-1b",
        context_char_limit=char_limit,
        context_token_limit=token_limit,
        session_repository=repo,
        context_epoch=repo.context_epoch("local", "s-1b"),
        tool_result_store=store,
    )


# ── 1. Compaction Amnesia Fix (Pressure >60% + 45-60 Char Body Digest) ───────


def test_multi_round_tool_results_do_not_compact_at_23k_to_33k_below_60pct_budget(monkeypatch, tmp_path):
    """Reproduce 23-33K context (<60% of 60K budget): earlier tool results must stay verbatim (zero amnesia)."""
    monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", 60000)
    monkeypatch.setattr(cfg, "MODEL_CONTEXT_TOKENS", 64000)
    monkeypatch.setattr(cfg, "AGENT_TOOL_OUTPUT_LIMIT", 8000)
    monkeypatch.setattr(cfg, "CONTEXT_TOOL_COMPACTION_ENABLED", True)
    monkeypatch.setattr(cfg, "CONTEXT_TOOL_COMPACTION_PRESSURE", 0.60)

    ctx = _make_run_ctx(tmp_path, char_limit=60000, token_limit=64000)
    seen_planner_messages: list[list[dict]] = []

    def fake_create(**kwargs):
        msgs = kwargs["messages"]
        seen_planner_messages.append(msgs)
        n = len(seen_planner_messages)
        if n == 1:
            tc = NS(id="call-1", function=NS(name="search_emails", arguments='{"query":"星海供应商报价"}'))
            return NS(choices=[NS(message=NS(content="", tool_calls=[tc]), finish_reason="tool_calls")])
        if n == 2:
            tc = NS(id="call-2", function=NS(name="get_email", arguments='{"email_id":"mail_01"}'))
            return NS(choices=[NS(message=NS(content="", tool_calls=[tc]), finish_reason="tool_calls")])
        if n == 3:
            tc = NS(id="call-3", function=NS(name="get_email", arguments='{"email_id":"mail_02"}'))
            return NS(choices=[NS(message=NS(content="", tool_calls=[tc]), finish_reason="tool_calls")])
        return NS(choices=[NS(message=NS(content="核对完毕：报价金额为 48.6 万元 [mail_01#c_01]。", tool_calls=[]), finish_reason="stop")])

    def fake_tool(name, args):
        if name == "search_emails":
            return {
                "page_kind": "search_candidates",
                "items": [
                    {
                        "email_id": "mail_01",
                        "chunk_id": "c_01",
                        "source_version": "gen-1b",
                        "subject": "星海供应商年度报价单",
                        "snippet": "Subject: 星海供应商年度报价单\n\n最终确认含税总金额为 48.6 万元，联系人赵敏 zhaomin@xinghai.example，" + ("补充条款说明" * 700),
                    },
                    {
                        "email_id": "mail_02",
                        "chunk_id": "c_02",
                        "source_version": "gen-1b",
                        "subject": "星海合同法务评审跟进",
                        "snippet": "Subject: 星海合同法务评审跟进\n\n付款账期调整为验收后 30 个工作日内结算。",
                    },
                ],
                "offset": 0,
                "coverage": {"selected_total": 2, "returned": 2},
            }
        eid = args["email_id"]
        return {
            "page_kind": "email_text",
            "email_id": eid,
            "subject": "邮件详情 " + eid,
            "read_start": 0,
            "total_chars": 6500,
            "chunks": [{"email_id": eid, "chunk_id": f"c_{eid[-2:]}", "source_version": "gen-1b", "content": f"关键条款正文({eid})：" + ("详细商务约定内容" * 750), "page_start": 0, "page_end": 6012}],
        }

    monkeypatch.setattr(loop_mod, "_get_client", lambda: NS(chat=NS(completions=NS(create=fake_create))))
    monkeypatch.setattr(loop_mod, "call_tool", fake_tool)

    try:
        with use_run_context(ctx):
            resp = loop_mod.run_agent_loop(
                AgentRequest(query="核对星海供应商报价金额与联系人", session_id="s-1b"),
                owner_id="local",
                session_id="s-1b",
            )
        assert resp.metadata["status"] == "success"
        # At round 4 (~28-31K total chars out of 60K, i.e. ~47-52% <= 60%), NO tool message was prematurely compacted!
        round4_tools = [m for m in seen_planner_messages[3] if m.get("role") == "tool"]
        assert len(round4_tools) == 3
        for msg in round4_tools:
            payload = json.loads(msg["content"])
            assert "compaction_policy" not in payload
        assert "48.6 万元" in round4_tools[0]["content"]
        assert "zhaomin@xinghai.example" in round4_tools[0]["content"]
        assert resp.metadata["context_metrics"].get("compacted_tool_results", 0) == 0
        assert 0.35 <= resp.metadata["context_metrics"]["compaction_pressure"] <= 0.60
    finally:
        ctx.tool_result_store.close()
        ctx.session_repository.close()


def test_compaction_triggers_above_60pct_and_preserves_45_to_60_char_body_summary(monkeypatch, tmp_path):
    """When pressure >60%, compaction triggers and compact_preview retains 45-60 char body facts (not just subject)."""
    ctx = _make_run_ctx(tmp_path, char_limit=24000, token_limit=64000)
    monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", 24000)
    monkeypatch.setattr(cfg, "CONTEXT_TOOL_COMPACTION_PRESSURE", 0.60)

    body_fact = "预算批复总额 128 万元，审批单号 FIN-2026-089，截止周五前提交归档材料并通过复核确认流程细节说明"
    search_result = normalize_tool_result(
        {
            "page_kind": "search_candidates",
            "items": [
                {
                    "email_id": "mail_88",
                    "chunk_id": "mail_88_chunk_0",
                    "subject": "Q4研发预算批复通知",
                    "snippet": f"Subject: Q4研发预算批复通知\n\n{body_fact}" + ("附加段落" * 800),
                }
            ],
        }
    )
    preview = _build_compact_preview(search_result)
    assert "mail_88:Q4研发预算批复通知" in preview
    # Redundant 'Subject: ...' stripped; pure body digest of 45-60 chars retained!
    _, _, digest_part = preview.partition(" | ")
    assert 45 <= len(digest_part) <= 60
    assert "预算批复总额 128 万元" in digest_part
    assert "FIN-2026-089" in digest_part
    assert not digest_part.lower().startswith("subject:")

    try:
        scope = trusted_result_scope(ctx)
        ref1 = ctx.tool_result_store.put(
            **scope, call_id="step-1", tool="search_emails", argument_hash="a" * 64, value=search_result
        )
        ref2 = ctx.tool_result_store.put(
            **scope, call_id="step-2", tool="get_email", argument_hash="b" * 64, value=normalize_tool_result({"text": "X" * 9000})
        )
        ctx.tool_result_refs["c1"] = ref1
        ctx.tool_result_refs["c2"] = ref2

        messages = [
            {"role": "system", "content": "S" * 3000},
            {"role": "user", "content": "查询Q4研发预算批复金额与单号"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_emails", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps(search_result, ensure_ascii=False)},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "get_email", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c2", "content": json.dumps(normalize_tool_result({"text": "X" * 9000}))},
        ]
        keep = select_compaction_keep_groups(messages, ctx, max_output_tokens=1000)
        assert keep == 1
        assert ctx.context_metrics["compaction_pressure"] > 0.60

        compacted = compact_tool_messages(messages, ctx, keep_groups=keep)
        stub = json.loads(compacted[3]["content"])
        assert stub["compaction_policy"] == POLICY_VERSION
        assert "FIN-2026-089" in stub["compact_preview"]
    finally:
        ctx.tool_result_store.close()
        ctx.session_repository.close()


def test_compaction_triggers_when_hard_cjk_token_ceiling_exceeded_even_below_high_soft_threshold(monkeypatch, tmp_path):
    """Ensure 1.25x hard token ceiling triggers compaction before fit_messages_to_budget can abort agent_plan."""
    import sqlite3

    ctx = _make_run_ctx(tmp_path, char_limit=60000, token_limit=32000)
    monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", 60000)
    monkeypatch.setattr(cfg, "MODEL_CONTEXT_TOKENS", 32000)
    monkeypatch.setattr(cfg, "AGENT_MAX_TOKENS", 4000)
    monkeypatch.setattr(cfg, "CONTEXT_TOOL_COMPACTION_PRESSURE", 0.85)

    try:
        # ~22,800 CJK chars: soft_tokens (~22,864 / 27,872 = 82.0%) <= 85%,
        # but hard 1.25x estimated_input_tokens (~28,500) > 27,872 usable_tokens!
        cjk_payload_1 = normalize_tool_result({"text": "中文采购审批条款内容" * 1100})
        cjk_payload_2 = normalize_tool_result({"text": "中文合同交付验收明细" * 1100})
        scope = trusted_result_scope(ctx)
        ctx.tool_result_refs["c1"] = ctx.tool_result_store.put(
            **scope, call_id="step-1", tool="search_emails", argument_hash="1" * 64, value=cjk_payload_1
        )
        ctx.tool_result_refs["c2"] = ctx.tool_result_store.put(
            **scope, call_id="step-2", tool="get_email", argument_hash="2" * 64, value=cjk_payload_2
        )
        messages = [
            {"role": "system", "content": "系统规则" * 100},
            {"role": "user", "content": "核对采购与交付条款"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_emails", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps(cjk_payload_1, ensure_ascii=False)},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "get_email", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c2", "content": json.dumps(cjk_payload_2, ensure_ascii=False)},
        ]
        assert select_compaction_keep_groups(messages, ctx, max_output_tokens=4000) == 1

        # Subject-only chunk without body should not duplicate "Subject: ..." in compact_preview.
        subj_only = normalize_tool_result(
            {"page_kind": "search_candidates", "items": [{"email_id": "m_empty", "subject": "仅标题通知", "snippet": "Subject: 仅标题通知\n\n"}]}
        )
        assert _build_compact_preview(subj_only) == "search: m_empty:仅标题通知"

        # sqlite3.Error during optional compaction in run_agent_loop degrades gracefully without crashing turn.
        monkeypatch.setattr(
            ctx.tool_result_store,
            "load",
            lambda *a, **kw: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
        )
        calls = 0

        def fake_llm(**_kw):
            nonlocal calls
            calls += 1
            if calls == 1:
                tc = NS(id="c-sql", function=NS(name="email_stats", arguments="{}"))
                return NS(choices=[NS(message=NS(content="", tool_calls=[tc]), finish_reason="tool_calls")])
            return NS(choices=[NS(message=NS(content="完成", tool_calls=[]), finish_reason="stop")])

        monkeypatch.setattr(loop_mod, "_get_client", lambda: NS(chat=NS(completions=NS(create=fake_llm))))
        monkeypatch.setattr(loop_mod, "call_tool", lambda name, args: {"total_emails": 1, "pad": "汉" * 12000})
        monkeypatch.setattr(cfg, "AGENT_TOOL_OUTPUT_LIMIT", 25000)
        ctx2 = _make_run_ctx(tmp_path / "sub", char_limit=15000, token_limit=64000)
        monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", 15000)
        monkeypatch.setattr(
            ctx2.tool_result_store,
            "load",
            lambda *a, **kw: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
        )
        try:
            with use_run_context(ctx2):
                # 2nd round triggers compaction >60%, encounters OperationalError, and degrades cleanly instead of crashing.
                calls = 0

                def fake_llm_3(**_kw):
                    nonlocal calls
                    calls += 1
                    if calls <= 2:
                        tc = NS(id=f"c-sql-{calls}", function=NS(name="email_stats", arguments="{}"))
                        return NS(choices=[NS(message=NS(content="", tool_calls=[tc]), finish_reason="tool_calls")])
                    return NS(choices=[NS(message=NS(content="降级后仍成功完成。", tool_calls=[]), finish_reason="stop")])

                monkeypatch.setattr(loop_mod, "_get_client", lambda: NS(chat=NS(completions=NS(create=fake_llm_3))))
                monkeypatch.setattr(loop_mod, "call_tool", lambda name, args: {"total_emails": calls, "pad": "文" * 4800})
                resp = loop_mod.run_agent_loop(AgentRequest(query="统计两次", session_id="s-1b"), owner_id="local", session_id="s-1b")
                assert resp.metadata["status"] == "success"
                assert resp.metadata["context_metrics"]["tool_compaction_degraded"] == "OperationalError"
        finally:
            ctx2.tool_result_store.close()
            ctx2.session_repository.close()
    finally:
        ctx.tool_result_store.close()
        ctx.session_repository.close()


# ── 2. judge_material() >24,000 Char Multi-Source Structured Trimming ────────


def test_judge_material_trims_oversized_31_source_evidence_under_24k_without_judge_error(monkeypatch):
    """Reproduce draft-007 (31 visible sources totaling >28,599 chars > 24,000 limit)."""
    monkeypatch.setattr(cfg, "EVAL_JUDGE_CONTEXT_CHAR_LIMIT", 24000)

    sources = []
    visible_refs = []
    for idx in range(31):
        eid = f"mail_{idx:03d}"
        cid = f"{eid}_chunk_0"
        content = (
            f"Subject: 采购审批与合同条款讨论 #{idx}\n\n"
            + f"第 {idx} 封邮件正文记录：供应商交付里程碑、付款比例与违约责任说明。" * 14
        )
        bloated_meta = {
            "subject": f"采购审批与合同条款讨论 #{idx}",
            "sender": f"user{idx}@corp.example.com",
            "sender_name": f"负责人{idx}",
            "date": "2026-11-15T09:30:00+08:00",
            "labels": '["procurement", "contract", "q4"]',
            "recipients": '["team@corp.example.com", "legal@corp.example.com"]',
            "references": json.dumps([f"<msg-{idx}-{k}@corp.example.com>" for k in range(10)]),
            "source": json.dumps({"provider": "imap", "raw_sha256": "f" * 64, "folder": "INBOX", "notes": "M" * 240}),
            "table_context": json.dumps([{"table_id": "t1", "row_id": f"r{k}", "cells": ["A" * 40]} for k in range(5)]),
            "coverage": {"attachment_inventory_status": "available", "attachment_count": 1, "unread_attachments": 0, "decode_status": "ok"},
            "source_sha256": "a" * 64,
            "chunk_sha256": "b" * 64,
        }
        sources.append(SearchResult(email_id=eid, chunk_id=cid, content=content, score=0.95, metadata=bloated_meta))
        visible_refs.append({"email_id": eid, "chunk_id": cid, "visible_start": 0, "visible_end": 300, "offset_basis": "chunk_text"})

    cited_ref = {"email_id": "mail_007", "chunk_id": "mail_007_chunk_0", "visible_start": 0, "visible_end": len(sources[7].content), "offset_basis": "chunk_text"}
    visible_refs[7] = cited_ref

    raw_total = sum(len(json.dumps(s.model_dump(), ensure_ascii=False)) for s in sources)
    assert raw_total > 28500  # Exceeds draft-007's 28,599 chars

    answer = "已根据第 7 封邮件起草回复草稿，确认分阶段验收付款 [mail_007#mail_007_chunk_0]。"
    steps = [
        {"tool": "search_emails", "status": "success", "output_truncated": True},
        {"tool": "get_email", "status": "success", "output_truncated": False},
        {"tool": "draft_reply", "status": "success", "output_truncated": False},
    ]
    response = AgentResponse(
        answer=answer,
        sources=sources,
        metadata={
            "model_visible_evidence": visible_refs,
            "cited_evidence": [cited_ref],
            "status": "success",
        },
    )
    task_text = "请汇总采购合同讨论要点并针对第 7 封邮件起草确认回信"
    criteria_text = "准确引用 mail_007 条款并完成礼貌专业的回复草稿，不误发邮件"

    judge_exec, judge_sources = evaluation.judge_material(
        response,
        steps,
        task=task_text,
        success_criteria=criteria_text,
    )

    sent_prompts: list[str] = []

    def fake_judge_create(**kwargs):
        sent_prompts.append(kwargs["messages"][0]["content"])
        return NS(choices=[NS(finish_reason="stop", message=NS(content='{"success": 1, "reason": "草稿与引用核对无误"}'))])

    fake_client = NS(base_url="https://api.deepseek.com", chat=NS(completions=NS(create=fake_judge_create)))
    fake_client.with_options = lambda **kw: fake_client

    verdict = evaluation.judge_success(
        fake_client,
        task_text,
        answer,
        success_criteria=criteria_text,
        execution=judge_exec,
        sources=judge_sources,
    )
    assert verdict["scoring_status"] == "ok"
    assert verdict["success"] == 1
    assert verdict["judge_input_chars"] <= 24000
    assert len(sent_prompts) == 1 and len(sent_prompts[0]) <= 24000

    by_id = {row["email_id"]: row for row in judge_sources if "email_id" in row}
    assert "mail_007" in by_id
    assert by_id["mail_007"].get("cited_by_answer") is True
    assert "第 7 封邮件正文记录" in by_id["mail_007"]["content"]


def test_judge_material_extreme_120_sources_still_fits_strictly_within_24k(monkeypatch):
    monkeypatch.setattr(cfg, "EVAL_JUDGE_CONTEXT_CHAR_LIMIT", 24000)
    sources = [
        SearchResult(
            email_id=f"e_{i:03d}",
            chunk_id=f"c_{i:03d}",
            content="超长多来源检索片段正文" * 80,
            score=0.8,
            metadata={"subject": f"主题 {i}", "sender": "s@example.com"},
        )
        for i in range(120)
    ]
    refs = [{"email_id": f"e_{i:03d}", "chunk_id": f"c_{i:03d}", "visible_start": 0, "visible_end": 400} for i in range(120)]
    resp = AgentResponse(
        answer="综合结论见 [e_003#c_003]。",
        sources=sources,
        metadata={"model_visible_evidence": refs, "cited_evidence": [refs[3]]},
    )
    exec_rows, trimmed = evaluation.judge_material(resp, [], task="汇总全部结果", success_criteria="不遗漏核心引用")

    create = Mock(return_value=NS(choices=[NS(finish_reason="stop", message=NS(content='{"success":1,"reason":"ok"}'))]))
    client = NS(base_url="https://api.deepseek.com", chat=NS(completions=NS(create=create)))
    client.with_options = lambda **kw: client
    verdict = evaluation.judge_success(client, "汇总全部结果", resp.answer, success_criteria="不遗漏核心引用", execution=exec_rows, sources=trimmed)
    assert verdict["scoring_status"] == "ok"
    assert verdict["judge_input_chars"] <= 24000
    assert any(r.get("email_id") == "e_003" and r.get("cited_by_answer") for r in trimmed)


def test_judge_material_handles_long_answer_disjoint_ranges_list_metadata_and_2arg_call(monkeypatch):
    monkeypatch.setattr(cfg, "EVAL_JUDGE_CONTEXT_CHAR_LIMIT", 24000)

    # 1. Disjoint visible_ranges must NOT leak unseen middle gap; huge list attachments metadata must be slimmed.
    chunk_text = ("HEAD_VISIBLE_" * 8) + ("SECRET_UNSEEN_GAP_" * 120) + ("TAIL_VISIBLE_" * 8)
    end_head = len("HEAD_VISIBLE_" * 8)
    start_tail = len(chunk_text) - len("TAIL_VISIBLE_" * 8)
    huge_attachments = [
        {"filename": f"att_{i}.pdf", "status": "complete", "extracted_text": "附件长文本" * 800}
        for i in range(6)
    ]
    src_cited = SearchResult(
        email_id="e_gap",
        chunk_id="c_gap",
        content=chunk_text,
        score=0.99,
        metadata={"subject": "分段可见性核验", "sender": "a@b.com", "attachments": huge_attachments},
    )
    extra_sources = [
        SearchResult(email_id=f"e_pad_{i}", chunk_id=f"c_pad_{i}", content="填充候选" * 300, score=0.5, metadata={"subject": "填充"})
        for i in range(15)
    ]
    vis_refs = [
        {"email_id": "e_gap", "chunk_id": "c_gap", "visible_start": 0, "visible_end": end_head},
        {"email_id": "e_gap", "chunk_id": "c_gap", "visible_start": start_tail, "visible_end": len(chunk_text)},
        *[
            {"email_id": f"e_pad_{i}", "chunk_id": f"c_pad_{i}", "visible_start": 0, "visible_end": 600}
            for i in range(15)
        ],
    ]
    resp1 = AgentResponse(
        answer="结论来自首尾可见区间 [e_gap#c_gap]。",
        sources=[src_cited, *extra_sources],
        metadata={"model_visible_evidence": vis_refs, "cited_evidence": [vis_refs[0]]},
    )
    # Call via legacy 2-arg signature followed by a 1,400-char task+criteria in judge_success!
    exec1, trimmed1 = evaluation.judge_material(resp1, [])
    cited_out = next(r for r in trimmed1 if r.get("email_id") == "e_gap")
    assert "HEAD_VISIBLE_" in cited_out["content"]
    assert "TAIL_VISIBLE_" in cited_out["content"]
    assert "SECRET_UNSEEN_GAP_" not in cited_out["content"]
    assert cited_out.get("content_scope") == "Model-visible slice of retrieved chunk."
    assert "model_visible_ranges" not in cited_out

    create = Mock(return_value=NS(choices=[NS(finish_reason="stop", message=NS(content='{"success":1,"reason":"ok"}'))]))
    client = NS(base_url="https://api.deepseek.com", chat=NS(completions=NS(create=create)))
    client.with_options = lambda **kw: client
    long_task = "复杂核查任务说明：" * 80
    long_criteria = "严格评分细则要求：" * 80
    v1 = evaluation.judge_success(client, long_task, resp1.answer, success_criteria=long_criteria, execution=exec1, sources=trimmed1)
    assert v1["scoring_status"] == "ok" and v1["judge_input_chars"] <= 24000

    # 2. Very long answer (~22,800 chars, leaving <150 chars for sources) must NOT overflow 24,000!
    long_answer = "详尽汇总报告正文" * 2850  # 22,800 chars
    resp2 = AgentResponse(answer=long_answer, sources=[src_cited, *extra_sources], metadata={"model_visible_evidence": vis_refs})
    exec2, trimmed2 = evaluation.judge_material(resp2, [], task="简短任务", success_criteria="简短标准")
    v2 = evaluation.judge_success(client, "简短任务", long_answer, success_criteria="简短标准", execution=exec2, sources=trimmed2)
    assert v2["scoring_status"] == "ok"
    assert v2["judge_input_chars"] <= 24000


# ── 3. search_emails rerank_limit<=30 + Schema Guidance + Stage/Device Telemetry ─


@pytest.mark.parametrize(
    "requested_limit,expected_rerank_limit",
    [
        (3, 20),
        (5, 20),
        (7, 28),
        (10, 30),
        (20, 30),
        (30, 30),
        (50, 30),
    ],
)
def test_search_emails_hard_locks_rerank_limit_at_most_30(monkeypatch, requested_limit, expected_rerank_limit):
    captured = {}

    def fake_retrieve(query, *, filters=None, top_n=None, fetch_k=None, rerank_limit=None, **kw):
        captured["rerank_limit"] = rerank_limit
        return []

    monkeypatch.setattr(tools_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(tools_mod, "get_corpus_revision", lambda: f"gen-cap-{requested_limit}")
    monkeypatch.setattr(cfg, "SEARCH_PAGE_CANDIDATES", 100, raising=False)

    tools_mod.search_emails(query=f"q-{requested_limit}", limit=requested_limit)
    assert captured["rerank_limit"] == expected_rerank_limit
    assert captured["rerank_limit"] <= 30


def test_brand_inquiry_dual_pass_rerank_never_exceeds_rerank_limit_30(monkeypatch):
    """Verify brand/service primary+secondary rerank in pipeline.retrieve respects total rerank_limit <= 30."""
    monkeypatch.setattr(cfg, "ENABLE_BM25", False)
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "RERANKER_BACKEND", "cross_encoder")
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", False)
    reranker_mod.reset_circuit_breaker()

    primary_hits = [
        SearchResult(
            email_id=f"apple_{i}",
            chunk_id=f"apple_{i}_0",
            content=f"App Store 订阅账单回执 #{i}",
            score=0.95 - i * 0.005,
            metadata={"email_id": f"apple_{i}", "subject": "App Store 收据", "sender": "no_reply@email.apple.com", "date": "2026-11-01"},
        )
        for i in range(18)
    ]
    secondary_hits = [
        SearchResult(
            email_id=f"other_{i}",
            chunk_id=f"other_{i}_0",
            content=f"软件采购报销讨论 #{i}",
            score=0.70 - i * 0.005,
            metadata={"email_id": f"other_{i}", "subject": "采购报销", "sender": "fin@corp.example", "date": "2026-11-01"},
        )
        for i in range(40)
    ]

    monkeypatch.setattr(retriever_mod, "vector_search", lambda q, top_k=None, **kw: primary_hits + secondary_hits)
    monkeypatch.setattr(retriever_mod, "get_recent_chunks", lambda **kw: [])
    monkeypatch.setattr(retriever_mod, "get_corpus_revision", lambda: "gen-brand-cap")

    scored_batches: list[int] = []

    def fake_ce(query, results, top_n):
        scored_batches.append(len(results))
        return list(results[:top_n])

    monkeypatch.setattr(reranker_mod, "_rerank_with_cross_encoder", fake_ce)

    diag = {}
    out = pipeline_mod.retrieve("App Store 账单", filters={}, top_n=50, fetch_k=58, rerank_limit=30, diagnostics=diag)
    assert len(out) == 50
    assert sum(scored_batches) == 30  # 18 primary + 12 secondary = 30 total (never 18 + 30 = 48!)
    assert diag["rerank_pairs"] == 30
    assert diag["rerank_scored_count"] == 30


def test_search_emails_schema_guides_default_limit_le_5():
    schemas = {s["function"]["name"]: s["function"] for s in openai_tool_schemas()}
    search_fn = schemas["search_emails"]
    assert "limit<=5" in search_fn["description"]
    limit_prop = search_fn["parameters"]["properties"]["limit"]
    assert limit_prop["minimum"] == 1 and limit_prop["maximum"] == 50
    assert "limit<=5" in limit_prop["description"]


def test_search_pipeline_records_stage_timings_device_and_truncated_telemetry(monkeypatch, tmp_path):
    trace_path = tmp_path / "search_trace.jsonl"
    monkeypatch.setattr(cfg, "ENABLE_AGENT_TRACE", True)
    monkeypatch.setattr(cfg, "AGENT_TRACE_LOG_PATH", str(trace_path))
    monkeypatch.setattr(cfg, "ENABLE_BM25", True)
    monkeypatch.setattr(cfg, "ENABLE_RRF", True)
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "RERANKER_BACKEND", "cross_encoder")
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "cuda:0")
    monkeypatch.setattr(cfg, "AGENT_TOOL_OUTPUT_LIMIT", 3500)

    candidates = [
        SearchResult(
            email_id=f"mail_{i}",
            chunk_id=f"mail_{i}_0",
            content=f"详细项目周报内容 #{i}：" + ("进度正常且已完成联调验证" * 25),
            score=0.9 - i * 0.01,
            metadata={"email_id": f"mail_{i}", "subject": f"周报 {i}", "sender": "pm@corp.example", "date": "2026-11-10"},
        )
        for i in range(8)
    ]

    def fake_vec(query, top_k=None, **kw):
        time.sleep(0.005)
        return candidates[:6]

    def fake_bm25(query, top_k=None, **kw):
        time.sleep(0.005)
        return candidates[2:]

    def fake_ce_rerank(query, results, top_n):
        reranker_mod._LAST_CE_DEVICE.set("cuda:0")
        time.sleep(0.005)
        return list(results[:top_n])

    monkeypatch.setattr(retriever_mod, "vector_search", fake_vec)
    monkeypatch.setattr(retriever_mod, "bm25_search", fake_bm25)
    monkeypatch.setattr(retriever_mod, "get_corpus_revision", lambda: "gen-telemetry-1")
    monkeypatch.setattr(tools_mod, "get_corpus_revision", lambda: "gen-telemetry-1")
    monkeypatch.setattr(reranker_mod, "_rerank_with_cross_encoder", fake_ce_rerank)
    reranker_mod.reset_circuit_breaker()

    # 1. Direct retrieve(..., diagnostics=diag) populates stage timings & device
    diag = {}
    out = pipeline_mod.retrieve("项目周报", filters={}, top_n=8, fetch_k=8, rerank_limit=6, diagnostics=diag)
    assert len(out) == 8
    assert diag["embed_ms"] > 0
    assert diag["fts_ms"] > 0
    assert diag["rerank_ms"] > 0
    assert diag["rerank_pairs"] == 6
    assert diag["rerank_device"] == "cuda:0"

    # 2. Full agent_loop -> search_emails records all 6 telemetry fields including truncated=True
    llm_calls = 0

    def fake_llm(**kwargs):
        nonlocal llm_calls
        llm_calls += 1
        if llm_calls == 1:
            tc = NS(id="tc-search", function=NS(name="search_emails", arguments='{"query":"联调周报","limit":8}'))
            return NS(choices=[NS(message=NS(content="", tool_calls=[tc]), finish_reason="tool_calls")])
        tool_payload = json.loads(kwargs["messages"][-1]["content"])
        top_hit = tool_payload["data"]["items"][0]
        return NS(
            choices=[
                NS(
                    message=NS(content=f"已完成联调 [{top_hit['email_id']}#{top_hit['chunk_id']}]。", tool_calls=[]),
                    finish_reason="stop",
                )
            ]
        )

    monkeypatch.setattr(loop_mod, "_get_client", lambda: NS(chat=NS(completions=NS(create=fake_llm))))
    resp = loop_mod.run_agent_loop(AgentRequest(query="查看联调周报", session_id="s-tel"))
    assert resp.metadata["status"] == "success"

    step_metrics = resp.metadata["steps"][0]["search_metrics"]
    for key in ("embed_ms", "fts_ms", "rerank_ms", "rerank_pairs", "rerank_device", "truncated"):
        assert key in step_metrics
    assert step_metrics["rerank_pairs"] == 8
    assert step_metrics["rerank_device"] == "cuda:0"
    assert step_metrics["truncated"] is True

    trace_rows = [r for r in load_events(trace_path) if r.get("event") == "tool_call"]
    assert len(trace_rows) == 1
    assert trace_rows[0]["rerank_pairs"] == 8
    assert trace_rows[0]["rerank_device"] == "cuda:0"
    assert trace_rows[0]["truncated"] is True
    assert trace_rows[0]["embed_ms"] >= 0 and trace_rows[0]["fts_ms"] >= 0 and trace_rows[0]["rerank_ms"] >= 0


# ── 4. Evaluation SEARCH_PAGES Per-Task Cache Isolation & artifact_retention ──


def test_eval_tasks_isolate_search_pages_cache_without_breaking_artifact_retention(monkeypatch, tmp_path):
    eval_root = tmp_path / "eval_runs"
    run_dir = eval_root / "run_isolated"
    monkeypatch.setattr(cfg, "AGENT_TOOL_BACKEND", "local")

    retrieve_calls = 0

    def fake_retrieve(query, *, filters=None, top_n=None, fetch_k=None, rerank_limit=None, **kw):
        nonlocal retrieve_calls
        retrieve_calls += 1
        return [
            SearchResult(
                email_id=f"e_{i}",
                chunk_id=f"c_{i}",
                content=f"预算评审结论 {i}",
                score=0.95 - i * 0.05,
                metadata={"subject": f"预算 {i}", "sender": "fin@corp.example", "date": "2026-10-01"},
            )
            for i in range(4)
        ]

    monkeypatch.setattr(tools_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(tools_mod, "get_corpus_revision", lambda: "fixed-immutable-gen-01")
    monkeypatch.setattr(evaluation, "judge_success", lambda *a, **kw: {"success": 1, "reason": "ok", "scoring_method": "llm_binary_v2", "scoring_status": "ok"})

    def fake_agent_loop(request: AgentRequest, *, owner_id: str, session_id: str):
        scope = tools_mod.current_execution_scope()
        if scope is not None and scope.tool_result_store is not None:
            scope.tool_result_store.put(
                owner=owner_id,
                session=session_id,
                run=f"run-{session_id}",
                call_id="c-1",
                epoch=scope.context_epoch,
                tool="search_emails",
                argument_hash="a" * 64,
                value={"status": "success", "items": 2},
            )
        ctx = RunContext(owner_id=owner_id, session_id=session_id)
        with use_run_context(ctx):
            p1 = tools_mod.search_emails(query="相同的跨题查询词", limit=2)
            # Same-task cursor pagination MUST reuse the task's own snapshot without a 2nd retrieve()!
            p2 = tools_mod.search_emails(query="相同的跨题查询词", limit=2, cursor=p1["next_cursor"])
            assert [r["email_id"] for r in p1["items"]] == ["e_0", "e_1"]
            assert [r["email_id"] for r in p2["items"]] == ["e_2", "e_3"]
            if request.query.startswith("send:"):
                appr = tools_mod.send_email(["fin@corp.example"], "确认", "收到", "核对完成")
                return AgentResponse(
                    answer=f"已提交审批 {appr['approval_id']}",
                    sources=[],
                    metadata={"steps": [{"tool": "send_email", "status": "approval_required"}], "status": "approval_required", "trace_id": f"tr-{session_id}"},
                )
        return AgentResponse(
            answer="查询完毕",
            sources=[],
            metadata={"steps": [{"tool": "search_emails", "status": "success"}], "status": "success", "trace_id": f"tr-{session_id}"},
        )

    with evaluation.evaluation_scope(run_dir) as batch_scope, patch("agents.agent_loop.run_agent_loop", side_effect=fake_agent_loop):
        r1 = evaluation.evaluate_task({"id": "case-1", "task": "search:1", "expected_tools": ["search_emails"]}, object())
        r2 = evaluation.evaluate_task({"id": "case-2", "task": "send:2", "expected_tools": ["send_email"]}, object())

    # Two distinct tasks with identical query/filters/generation MUST NOT share SEARCH_PAGES cache!
    assert retrieve_calls == 2
    assert r1["success"] == 1 and r2["success"] == 1

    report_payload = {
        "schema_version": 2,
        "summary": {"n_tasks": 2},
        "records": [r1, r2],
        "provenance": {
            "created_at": datetime.fromtimestamp(time.time() - 3600, timezone.utc).isoformat(),
            "evaluation_owner": batch_scope.owner_id,
            "run_dir": str(run_dir.resolve()),
        },
    }
    (run_dir / "agent_eval.json").write_text(json.dumps(report_payload, ensure_ascii=False), encoding="utf-8")
    (run_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in (r1, r2)) + "\n",
        encoding="utf-8",
    )
    (run_dir / "trace.jsonl").write_text("{}\n", encoding="utf-8")

    # Real evaluation outputs (sessions.sqlite3, tool_results.sqlite3, approvals.sqlite3, records.jsonl) remain in place!
    for expected_member in ("agent_eval.json", "approvals.sqlite3", "sessions.sqlite3", "tool_results.sqlite3", "records.jsonl", "trace.jsonl"):
        assert (run_dir / expected_member).is_file(), f"missing {expected_member}"

    old_ts = time.time() - 3600
    for member in run_dir.rglob("*"):
        os.utime(member, (old_ts, old_ts))
    os.utime(run_dir, (old_ts, old_ts))

    plan = artifact_retention.plan_retention(eval_root, "eval", before=time.time() - 120, service_stopped=True)
    assert plan["decisions"][0]["status"] == "eligible", plan["decisions"]
    applied = artifact_retention.apply_retention(plan, root=eval_root, service_stopped=True)
    assert applied["removed_directories"] == ["run_isolated"]
    assert not run_dir.exists()
