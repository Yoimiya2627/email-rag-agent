"""Offline tests for Phase 3 W4 unified query planner, coordinator routing,
mailbox status plan caching, retriever forwarding, and Self-RAG graph integration.
"""
from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

import agents.coordinator as coord_mod
from agents.coordinator import (
    QueryPlan,
    _INTENT_SYSTEM,
    _PLANNER_SYSTEM,
    _REAL_CLASSIFY_INTENT,
    classify_intent,
    plan_query,
    route,
)
import agents.graph_workflow as graph_mod
import agents.mailbox_status_agent as status_mod
import agents.retriever_agent as retriever_mod
import agents.summarizer_agent as summarizer_mod
import agents.writer_agent as writer_mod
from agents.execution_scope import ExecutionScope, use_execution_scope
from agents.runtime import RunContext, use_run_context
import config.settings as cfg
import core.generator as generator_mod
import core.pipeline as pipeline_mod
from core.model_errors import PermanentModelProviderError
from models.schemas import AgentRequest, AgentResponse, IntentType, SearchResult

REPO_ROOT = Path(__file__).resolve().parent.parent


def _reply(content, *, finish="stop", reasoning=None, tool_calls=None, refusal=None):
    return NS(
        choices=[
            NS(
                finish_reason=finish,
                message=NS(
                    content=content,
                    reasoning_content=reasoning,
                    tool_calls=tool_calls,
                    refusal=refusal,
                ),
            )
        ]
    )


def _mock_client(return_value=None, *, side_effect=None):
    create = Mock(return_value=return_value, side_effect=side_effect)
    return NS(chat=NS(completions=NS(create=create)))


def _hit(email_id="e1", chunk_id="e1_0", content="预算审批为5000元", **metadata):
    meta = {
        "email_id": email_id,
        "sender": "alice@example.test",
        "date": "2026-09-10T10:00:00+08:00",
        "subject": "星舟项目预算",
        "labels": '["财务"]',
        **metadata,
    }
    return SearchResult(
        chunk_id=chunk_id,
        email_id=email_id,
        content=content,
        score=0.95,
        metadata=meta,
    )


@pytest.fixture(autouse=True)
def _clean_planner_defaults(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_UNIFIED_QUERY_PLANNER", True, raising=False)
    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(cfg, "DEEPSEEK_THINKING_MODE", "disabled", raising=False)
    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", "", raising=False)
    monkeypatch.setattr(cfg, "MODEL_REVISION", None, raising=False)
    monkeypatch.setattr(cfg, "MODEL_CONTEXT_PROFILES", {}, raising=False)
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
    monkeypatch.setattr(graph_mod, "_graph", None)


# ── 1. QueryPlan dataclass & static prompt contracts ──────────────────────────


def test_query_plan_is_immutable_and_prompts_satisfy_contracts():
    plan = QueryPlan(intent=IntentType.RETRIEVE, filters={"query": "预算"}, rewritten_query="预算")
    with pytest.raises(FrozenInstanceError):
        plan.intent = IntentType.GENERAL  # type: ignore[misc]

    # First sentence of both prompts MUST contain "任务协调器".
    first_intent_sentence = _INTENT_SYSTEM.splitlines()[0]
    first_planner_sentence = _PLANNER_SYSTEM.splitlines()[0]
    assert "任务协调器" in first_intent_sentence
    assert "任务协调器" in first_planner_sentence

    # No "reason" field in either prompt.
    assert '"reason"' not in _INTENT_SYSTEM
    assert "reason" not in _INTENT_SYSTEM
    assert '"reason"' not in _PLANNER_SYSTEM
    assert "reason" not in _PLANNER_SYSTEM

    # All exact IntentType values are documented in _PLANNER_SYSTEM.
    for member in IntentType:
        assert member.value in _PLANNER_SYSTEM

    # Key filter & coreference rules + positive/negative examples are present.
    for required_fragment in (
        "发送日期",
        "12月销售报告里的收入",
        "12月发来的销售报告邮件",
        "本周收到的周报",
        "缺少年份",
        "禁止通过清空 date_hint",
        "发件人",
        "提到张三的合同邮件",
        "张三发来的合同邮件",
        "导入邮件",
        "查询标签为财务的预算邮件",
        "指代",
    ):
        assert required_fragment in _PLANNER_SYSTEM

    assert _REAL_CLASSIFY_INTENT is classify_intent


# ── 2. plan_query() single-call planning, original_request, router/tokens ─────


@pytest.mark.parametrize(
    "intent_str,expected_intent",
    [
        ("retrieve", IntentType.RETRIEVE),
        ("summarize", IntentType.SUMMARIZE),
        ("write_reply", IntentType.WRITE_REPLY),
    ],
)
def test_plan_query_single_call_for_retrieval_intents_and_original_request(
    monkeypatch, intent_str, expected_intent
):
    fixed_now = datetime(2026, 9, 10, 14, 30, 45, 123456, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)

    payload = {
        "intent": intent_str,
        "query": "星舟项目 批准预算",
        "sender": "alice@example.test",
        "date_hint": "本周",
        "labels": ["财务"],
    }
    model = _mock_client(_reply(json.dumps(payload, ensure_ascii=False)))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: model)

    seen_build_kwargs = []
    real_build = coord_mod.build_model_messages

    def spy_build(*args, **kwargs):
        seen_build_kwargs.append((args, dict(kwargs)))
        return real_build(*args, **kwargs)

    monkeypatch.setattr(coord_mod, "build_model_messages", spy_build)

    query = "查一下标签为财务的本周 alice 发来的星舟项目预算邮件"
    history = [
        {"role": "user", "content": "之前我们聊过星舟项目"},
        {"role": "assistant", "content": "好的，已记录。"},
    ]
    run = RunContext(owner_id="owner-a", session_id="s1")
    with use_run_context(run):
        plan = plan_query(query, history=history)

    assert model.chat.completions.create.call_count == 1
    assert plan.intent == expected_intent
    assert plan.filters == {
        "query": "星舟项目 批准预算",
        "sender": "alice@example.test",
        "date_hint": "本周",
        "labels": ["财务"],
    }
    assert plan.rewritten_query == "星舟项目 批准预算"
    assert plan.reference_time == fixed_now
    assert plan.filter_error is None

    # Verify original_request=query propagated into build_model_messages and user prompt format.
    assert len(seen_build_kwargs) == 1
    call_args, call_kwargs = seen_build_kwargs[0]
    assert call_kwargs["original_request"] == query
    assert call_kwargs["stage"] == "intent"
    assert call_args[0] == _PLANNER_SYSTEM
    # Live clock microsecond!=0 is truncated to minute precision in prompt for KV caching.
    assert call_args[1] == f"检索参考时间（含时区）：2026-09-10T14:30:00+08:00。\n{query}"

    sent_kwargs = model.chat.completions.create.call_args.kwargs
    assert sent_kwargs["max_tokens"] == 256
    assert sent_kwargs["messages"][1:-1] == history


@pytest.mark.parametrize(
    "intent_str,expected_intent",
    [
        ("general", IntentType.GENERAL),
        ("analyze", IntentType.ANALYZE),
        ("mailbox_status", IntentType.MAILBOX_STATUS),
    ],
)
def test_plan_query_non_retrieval_intents_skip_filter_validation(
    monkeypatch, intent_str, expected_intent
):
    fixed_now = datetime(2026, 9, 10, 9, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)
    model = _mock_client(_reply(json.dumps({"intent": intent_str})))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: model)

    plan = plan_query("统计一下发件人分布")
    assert plan == QueryPlan(
        intent=expected_intent,
        filters=None,
        rewritten_query=None,
        reference_time=fixed_now,
        filter_error=None,
    )
    assert model.chat.completions.create.call_count == 1


def test_plan_query_respects_evaluation_reference_instant_and_fast_paths(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("fast path must not call model"))
    monkeypatch.setattr(coord_mod, "_get_client", forbidden)
    assert plan_query("你好！") == QueryPlan(intent=IntentType.GENERAL)
    assert plan_query("我的邮箱有多少封邮件？") == QueryPlan(intent=IntentType.MAILBOX_STATUS)
    forbidden.assert_not_called()

    # Under an explicit evaluation execution scope, plan_query freezes the exact evaluation instant.
    eval_time = datetime(2026, 4, 28, 4, 0, 0, tzinfo=timezone.utc)
    scope = ExecutionScope(
        owner_id="eval:planner",
        evaluation=True,
        evaluation_reference_time=eval_time,
        approval_store_path="unused",
        run_dir="unused",
    )
    model = _mock_client(_reply('{"intent":"retrieve","query":"预算","sender":"","date_hint":"今天","labels":[]}'))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: model)
    with use_execution_scope(scope):
        plan = plan_query("今天发来的预算邮件")
    assert plan.reference_time == eval_time.astimezone(timezone(timedelta(hours=8)))
    user_content = model.chat.completions.create.call_args.kwargs["messages"][-1]["content"]
    assert "2026-04-28T12:00:00+08:00" in user_content


def test_plan_query_multi_turn_and_single_turn_label_guards(monkeypatch):
    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)

    # Single-turn hallucinated label -> strip labels AND restore original query.
    single_payload = {
        "intent": "retrieve",
        "query": "project budget",
        "sender": "",
        "date_hint": "",
        "labels": ["导入邮件"],
    }
    monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(_reply(json.dumps(single_payload))))
    q = "请检索导入邮件中的星舟项目预算"
    plan_single = plan_query(q)
    assert plan_single.filter_error is None
    assert plan_single.filters["labels"] == []
    assert plan_single.filters["query"] == q
    assert plan_single.rewritten_query == q

    # Multi-turn: assistant mentioned "标签" only -> strip labels, KEEP resolved query.
    mt_payload = {
        "intent": "retrieve",
        "query": "星舟项目 批准预算",
        "sender": "",
        "date_hint": "",
        "labels": ["项目文档"],
    }
    monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(_reply(json.dumps(mt_payload))))
    history = [
        {"role": "user", "content": "查一下星舟项目邮件"},
        {"role": "assistant", "content": "这封邮件标签是项目文档。"},
    ]
    plan_mt = plan_query("那它的预算是多少？", history=history)
    assert plan_mt.filter_error is None
    assert plan_mt.filters["labels"] == []
    assert plan_mt.filters["query"] == "星舟项目 批准预算"
    assert plan_mt.rewritten_query == "星舟项目 批准预算"


# ── 3. Envelope stripping vs strict unknown-key / NaN fail-closed ─────────────


def test_plan_query_strips_known_envelope_keys_only_and_fails_closed_on_unknown_keys(monkeypatch):
    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)

    # Legacy envelope key "reason" is allowed and stripped cleanly.
    ok_payload = {
        "intent": "retrieve",
        "reason": "legacy explanation",
        "query": "合同报价",
        "sender": "bob",
        "date_hint": "",
        "labels": [],
    }
    monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(_reply(json.dumps(ok_payload))))
    ok_plan = plan_query("找一下bob发来的合同报价")
    assert ok_plan.filter_error is None
    assert ok_plan.filters == {"query": "合同报价", "sender": "bob", "date_hint": "", "labels": []}
    assert "reason" not in ok_plan.filters
    assert "intent" not in ok_plan.filters

    # Unknown hallucinated keys MUST NOT be stripped and MUST trigger filter_error.
    for bad_raw in (
        '{"intent": "retrieve", "query": "发票", "recipient": "bob"}',
        '{"intent": "retrieve", "query": "发票", "has_attachment": true}',
        '{"intent": "summarize", "query": "周报", "date_hint": "3月26日"}',
        '{"intent": "write_reply", "query": "报价", "date_hint": NaN}',
        '{"intent": "retrieve", "query": "报价", "sender": Infinity}',
    ):
        monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(_reply(bad_raw)))
        bad_plan = plan_query("查一下相关邮件")
        assert bad_plan.intent in (IntentType.RETRIEVE, IntentType.SUMMARIZE, IntentType.WRITE_REPLY)
        assert bad_plan.filters is None
        assert bad_plan.filter_error is not None
        assert bad_plan.reference_time == fixed_now

        # route() MUST fail closed with ValueError without invoking any specialist agent.
        monkeypatch.setattr(
            retriever_mod,
            "RetrieverAgent",
            Mock(side_effect=AssertionError("Specialist must not run on filter_error")),
        )
        monkeypatch.setattr(
            summarizer_mod,
            "SummarizerAgent",
            Mock(side_effect=AssertionError("Specialist must not run on filter_error")),
        )
        monkeypatch.setattr(
            writer_mod,
            "WriterAgent",
            Mock(side_effect=AssertionError("Specialist must not run on filter_error")),
        )
        with pytest.raises(ValueError):
            route(AgentRequest(query="查一下相关邮件"))


# ── 4. Safety degradation: incomplete, refusal, tool_calls, errors ────────────


@pytest.mark.parametrize(
    "response",
    [
        _reply('{"intent":"retrieve","query":"预算"}', finish="length"),
        _reply('{"intent":"retrieve","query":"预算"}', finish="content_filter"),
        _reply('{"intent":"retrieve","query":"预算"}', finish=None),
        _reply("", finish="stop", reasoning='{"intent":"retrieve"}'),
        _reply('{"intent":"retrieve","query":"预算"}', finish="stop", tool_calls=[NS(id="tc1")]),
        _reply('{"intent":"retrieve","query":"预算"}', finish="stop", refusal="cannot answer"),
        _reply("not json", finish="stop"),
        _reply('["retrieve"]', finish="stop"),
        _reply('{"intent":"unknown_action"}', finish="stop"),
    ],
)
def test_plan_query_degrades_safely_to_general_on_incomplete_or_unsafe_output(monkeypatch, response):
    monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(response))
    plan = plan_query("查找重要财务邮件")
    assert plan == QueryPlan(intent=IntentType.GENERAL)
    assert plan.filters is None
    assert plan.filter_error is None


def test_plan_query_propagates_permanent_errors_and_redacts_unexpected_logs(monkeypatch, caplog):
    perm = PermanentModelProviderError(404, "intent")
    monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(side_effect=perm))
    with pytest.raises(PermanentModelProviderError) as caught:
        plan_query("找一下预算邮件")
    assert caught.value is perm

    # Unexpected runtime error degrades safely and never leaks exception text to logs.
    monkeypatch.setattr(
        coord_mod,
        "_get_client",
        lambda: _mock_client(side_effect=RuntimeError("SECRET_PLANNER_CANARY")),
    )
    with caplog.at_level("WARNING", logger=coord_mod.logger.name):
        plan = plan_query("找一下预算邮件")
    assert plan == QueryPlan(intent=IntentType.GENERAL)
    assert "error_type=RuntimeError" in caplog.text
    assert "SECRET_PLANNER_CANARY" not in caplog.text


# ── 5. Fallback guards & router_model / stage_max_tokens wiring ───────────────


def test_plan_query_fallback_guards_and_bare_string_classify_intent(monkeypatch):
    # Guard 1: monkeypatched classify_intent returning bare string 'retrieve'
    seen = []

    def fake_classify(q, history=None):
        seen.append((q, history))
        return "retrieve"

    monkeypatch.setattr(coord_mod, "classify_intent", fake_classify)
    monkeypatch.setattr(
        coord_mod, "_get_client", Mock(side_effect=AssertionError("Must not call unified LLM"))
    )
    plan = plan_query("查一下报价")
    assert plan == QueryPlan(intent=IntentType.RETRIEVE)
    assert seen == [("查一下报价", None)]

    # Guard 2: single-arg lambda classify_intent (no history param) when history is None
    monkeypatch.setattr(coord_mod, "classify_intent", lambda q: IntentType.GENERAL)
    assert plan_query("模糊请求") == QueryPlan(intent=IntentType.GENERAL)


def test_plan_query_respects_feature_flag_and_allow_filters(monkeypatch):
    model = _mock_client(_reply('{"intent":"analyze"}'))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: model)

    # ENABLE_UNIFIED_QUERY_PLANNER=False delegates to classify_intent (_INTENT_SYSTEM, compact=128).
    monkeypatch.setattr(cfg, "ENABLE_UNIFIED_QUERY_PLANNER", False)
    plan_off = plan_query("统计发件人")
    assert plan_off == QueryPlan(intent=IntentType.ANALYZE)
    sent_off = model.chat.completions.create.call_args.kwargs
    assert sent_off["messages"][0]["content"] == _INTENT_SYSTEM
    assert sent_off["max_tokens"] == 128

    # allow_filters=False also delegates to classify_intent.
    monkeypatch.setattr(cfg, "ENABLE_UNIFIED_QUERY_PLANNER", True)
    plan_no_filters = plan_query("统计发件人", allow_filters=False)
    assert plan_no_filters == QueryPlan(intent=IntentType.ANALYZE)
    sent_nf = model.chat.completions.create.call_args.kwargs
    assert sent_nf["messages"][0]["content"] == _INTENT_SYSTEM
    assert sent_nf["max_tokens"] == 128


def test_router_model_revision_and_stage_max_tokens_in_coordinator_and_graph(monkeypatch):
    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(cfg, "MODEL_REVISION", "primary-rev-v4")
    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", "deepseek-chat")
    monkeypatch.setattr(
        cfg,
        "MODEL_CONTEXT_PROFILES",
        {"deepseek-chat": {"revision": "router-rev-1"}},
    )

    seen_revisions = []
    real_build = coord_mod.build_model_messages

    def spy_coord_build(*args, **kwargs):
        seen_revisions.append((kwargs.get("stage"), kwargs.get("model"), kwargs.get("model_revision"), kwargs.get("max_output_tokens")))
        return real_build(*args, **kwargs)

    monkeypatch.setattr(coord_mod, "build_model_messages", spy_coord_build)
    monkeypatch.setattr(graph_mod, "build_model_messages", spy_coord_build)

    coord_client = _mock_client(_reply('{"intent":"retrieve","query":"预算","sender":"","date_hint":"","labels":[]}'))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: coord_client)
    plan_query("查一下预算")
    classify_intent("查一下预算")

    graph_client = _mock_client(side_effect=[_reply("[0]"), _reply("新检索词")])
    monkeypatch.setattr(graph_mod, "_get_client", lambda: graph_client)
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", True)
    graph_mod.node_grade_contexts({"query": "预算", "results": [_hit()]})
    graph_mod.node_rewrite({"query": "预算"})

    assert seen_revisions == [
        ("intent", "deepseek-chat", "router-rev-1", 256),
        ("intent", "deepseek-chat", "router-rev-1", 128),
        ("graph_grade", "deepseek-chat", "router-rev-1", 128),
        ("rewrite", "deepseek-chat", "router-rev-1", 256),
    ]
    assert coord_client.chat.completions.create.call_args_list[0].kwargs["model"] == "deepseek-chat"
    assert coord_client.chat.completions.create.call_args_list[0].kwargs["max_tokens"] == 256
    assert coord_client.chat.completions.create.call_args_list[1].kwargs["max_tokens"] == 128
    assert graph_client.chat.completions.create.call_args_list[0].kwargs["model"] == "deepseek-chat"
    assert graph_client.chat.completions.create.call_args_list[0].kwargs["max_tokens"] == 128
    assert graph_client.chat.completions.create.call_args_list[1].kwargs["model"] == "deepseek-chat"
    assert graph_client.chat.completions.create.call_args_list[1].kwargs["max_tokens"] == 256

    # Reasoning router model always gets thinking_tokens=1500.
    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", "deepseek-reasoner")
    reason_client = _mock_client(_reply('{"intent":"analyze"}'))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: reason_client)
    plan_query("谁发邮件最多")
    assert reason_client.chat.completions.create.call_args.kwargs["max_tokens"] == 1500


# ── 6. route() strict-signature safety & RetrieverAgent parallel-wave compat ──


def test_route_protects_strict_signature_fake_retriever_agent(monkeypatch):
    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)
    planner_resp = _reply('{"intent":"retrieve","query":"项目报价","sender":"alice","date_hint":"","labels":[]}')
    monkeypatch.setattr(coord_mod, "_get_client", lambda: _mock_client(planner_resp))

    observed = {}

    class StrictFakeRetrieverAgent:
        def run(self, request, memory=None):
            observed["query"] = request.query
            observed["memory"] = memory
            return AgentResponse(answer="strict ok", sources=[])

    monkeypatch.setattr(retriever_mod, "RetrieverAgent", StrictFakeRetrieverAgent)
    resp = route(AgentRequest(query="找一下alice的项目报价"))
    assert resp.answer == "strict ok"
    assert resp.intent == IntentType.RETRIEVE
    assert observed == {"query": "找一下alice的项目报价", "memory": None}


def test_retriever_agent_guards_rewritten_query_and_reference_time_by_signature(monkeypatch):
    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone.utc)
    hit = _hit()
    monkeypatch.setattr(retriever_mod, "generate_answer", lambda q, docs, history=None: "完成")

    # Strict mock WITHOUT rewritten_query or reference_time
    strict_calls = []

    def strict_retrieve(query, *, filters=None, history=None):
        strict_calls.append((query, filters, history))
        return [hit]

    monkeypatch.setattr(retriever_mod, "retrieve", strict_retrieve)
    resp_strict = retriever_mod.RetrieverAgent().run(
        AgentRequest(query="找报价"),
        filters={"query": "项目报价", "sender": "alice"},
        rewritten_query="项目报价",
        reference_time=fixed_now,
    )
    assert resp_strict.answer == "完成"
    assert strict_calls == [("找报价", {"query": "项目报价", "sender": "alice"}, None)]

    # W3-style retrieve WITH rewritten_query & reference_time -> automatically forwarded!
    w3_calls = []

    def w3_retrieve(query, *, filters=None, history=None, rewritten_query=None, reference_time=None):
        w3_calls.append((query, filters, history, rewritten_query, reference_time))
        return [hit]

    monkeypatch.setattr(retriever_mod, "retrieve", w3_retrieve)
    resp_w3 = retriever_mod.RetrieverAgent().run(
        AgentRequest(query="找报价"),
        filters={"query": "项目报价", "sender": "alice"},
        rewritten_query="项目报价",
        reference_time=fixed_now,
    )
    assert resp_w3.answer == "完成"
    assert w3_calls == [
        ("找报价", {"query": "项目报价", "sender": "alice"}, None, "项目报价", fixed_now)
    ]

    # prepare_contexts respects the exact same signature guard.
    w3_calls.clear()
    retriever_mod.RetrieverAgent().prepare_contexts(
        "找报价",
        filters={"query": "项目报价"},
        rewritten_query="项目报价",
        reference_time=fixed_now,
    )
    assert w3_calls == [("找报价", {"query": "项目报价"}, None, "项目报价", fixed_now)]


def test_route_end_to_end_eliminates_redundant_pipeline_llm_calls(monkeypatch):
    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", True)

    hit = _hit()
    planner_client = _mock_client(
        _reply('{"intent":"retrieve","query":"星舟预算","sender":"alice","date_hint":"","labels":[]}')
    )
    gen_client = _mock_client(_reply("预算为5000元[e1#e1_0]。"))
    forbidden_pipeline = Mock(side_effect=AssertionError("pipeline LLM must not be called"))

    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_client)
    monkeypatch.setattr(generator_mod, "_get_client", lambda: gen_client)
    monkeypatch.setattr(pipeline_mod, "_get_client", forbidden_pipeline)
    monkeypatch.setattr(pipeline_mod, "hybrid_search", lambda q, top_k=None, filters=None: [hit])
    monkeypatch.setattr(pipeline_mod, "rerank", lambda q, rows, top_n=None: rows[:top_n])

    resp = route(AgentRequest(query="找一下alice发来的星舟预算邮件"))
    assert resp.intent == IntentType.RETRIEVE
    assert "5000" in resp.answer
    assert planner_client.chat.completions.create.call_count == 1
    assert gen_client.chat.completions.create.call_count == 1
    forbidden_pipeline.assert_not_called()

    # SummarizerAgent and WriterAgent also work cleanly via route() on real core.pipeline.retrieve
    # (pre-W3 without rewritten_query param AND auto-forwarding post-W3).
    sum_planner = _mock_client(
        _reply('{"intent":"summarize","query":"星舟预算","sender":"alice","date_hint":"","labels":[]}')
    )
    sum_llm = _mock_client(_reply("1. 核心议题：星舟预算5000元。"))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: sum_planner)
    monkeypatch.setattr(summarizer_mod, "OpenAI", Mock(return_value=sum_llm))
    sum_resp = route(AgentRequest(query="总结alice发来的星舟预算邮件"))
    assert sum_resp.intent == IntentType.SUMMARIZE
    assert "星舟预算" in sum_resp.answer
    forbidden_pipeline.assert_not_called()

    # WriterAgent via route() also skips pipeline LLM calls and forwards filters cleanly.
    writer_planner = _mock_client(
        _reply('{"intent":"write_reply","query":"星舟预算","sender":"alice","date_hint":"","labels":[]}')
    )
    writer_llm = _mock_client(_reply("您好，Alice：已收到星舟预算，待核对后回复。"))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: writer_planner)
    monkeypatch.setattr(writer_mod, "_get_client", lambda: writer_llm)
    monkeypatch.setattr(
        writer_mod,
        "get_indexed_email",
        lambda eid: {
            "email_id": eid,
            "sender": "alice@example.test",
            "date": "2026-09-10T10:00:00+08:00",
            "subject": "星舟项目预算",
            "body": hit.content,
            "chunks": [hit.model_dump()],
        },
    )
    writer_resp = route(AgentRequest(query="帮我回复alice的星舟预算邮件"))
    assert writer_resp.intent == IntentType.WRITE_REPLY
    assert "Alice" in writer_resp.answer
    forbidden_pipeline.assert_not_called()

    # Pre-computed plan passed to route(..., plan=...) makes 0 planner calls.
    pre_plan = QueryPlan(
        intent=IntentType.RETRIEVE,
        filters={"query": "星舟预算", "sender": "alice", "date_hint": "", "labels": []},
        rewritten_query="星舟预算",
        reference_time=fixed_now,
    )
    monkeypatch.setattr(
        coord_mod, "_get_client", Mock(side_effect=AssertionError("Must reuse precomputed plan"))
    )
    resp_reused = route(AgentRequest(query="找一下alice发来的星舟预算邮件"), plan=pre_plan)
    assert resp_reused.intent == IntentType.RETRIEVE
    assert "5000" in resp_reused.answer


@pytest.mark.parametrize(
    "sentinel_attr,target_attr",
    [
        ("_REAL_EXTRACT_FILTERS", "extract_filters"),
        ("_REAL_REWRITE_QUERY", "rewrite_query"),
        ("_REAL_RETRIEVE", "retrieve"),
    ],
)
def test_route_passes_allow_filters_false_when_pipeline_sentinel_is_patched(
    monkeypatch, sentinel_attr, target_attr
):
    real_fn = getattr(pipeline_mod, target_attr)
    # Ensure the W3 sentinel exists even on pre-W3 worktree bases.
    monkeypatch.setattr(pipeline_mod, sentinel_attr, real_fn, raising=False)
    monkeypatch.setattr(pipeline_mod, target_attr, lambda *a, **kw: None)

    seen_calls = []
    real_plan_query = coord_mod.plan_query

    def spy_plan_query(query, history=None, *, allow_filters=True):
        seen_calls.append((query, history, allow_filters))
        return real_plan_query(query, history=history, allow_filters=allow_filters)

    monkeypatch.setattr(coord_mod, "plan_query", spy_plan_query)
    model = _mock_client(_reply('{"intent":"retrieve"}'))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: model)
    monkeypatch.setattr(
        retriever_mod,
        "RetrieverAgent",
        lambda: NS(run=lambda req, memory=None, **kw: AgentResponse(answer="ok", sources=[], metadata={"kw": kw})),
    )

    resp = route(AgentRequest(query="查一下预算邮件"))
    assert resp.intent == IntentType.RETRIEVE
    assert seen_calls == [("查一下预算邮件", None, False)]
    # With allow_filters=False, plan_query delegated to classify_intent (_INTENT_SYSTEM) and emitted no filters.
    assert model.chat.completions.create.call_args.kwargs["messages"][0]["content"] == _INTENT_SYSTEM
    assert resp.metadata["kw"] == {}

    # When sentinel matches unpatched function, route() passes allow_filters=True.
    seen_calls.clear()
    monkeypatch.setattr(pipeline_mod, target_attr, real_fn)
    unpatched_model = _mock_client(
        _reply('{"intent":"retrieve","query":"预算邮件","sender":"","date_hint":"","labels":[]}')
    )
    monkeypatch.setattr(coord_mod, "_get_client", lambda: unpatched_model)
    resp_unpatched = route(AgentRequest(query="查一下预算邮件"))
    assert resp_unpatched.intent == IntentType.RETRIEVE
    assert seen_calls == [("查一下预算邮件", None, True)]
    assert resp_unpatched.metadata["kw"]["filters"]["query"] == "预算邮件"


# ── 7. mailbox_status_agent plan caching ──────────────────────────────────────


def test_mailbox_status_agent_caches_plan_on_status_candidate(monkeypatch):
    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)

    # Matches status_candidate (邮件 + 多少 + 接入) but NOT deterministic is_mailbox_status_question.
    query = "上个月项目邮件里大概提到了多少次预算接入方案"
    assert status_mod.status_candidate(query) is True
    assert status_mod.is_mailbox_status_question(query) is False

    planner_client = _mock_client(
        _reply('{"intent":"retrieve","query":"预算接入方案","sender":"","date_hint":"上月","labels":[]}')
    )
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner_client)

    classified = {}
    res = status_mod.direct_mailbox_status_response(
        AgentRequest(query=query), "owner-a", classified_out=classified
    )
    assert res is None
    assert classified["intent"] == IntentType.RETRIEVE
    assert isinstance(classified["plan"], QueryPlan)
    assert classified["plan"].intent == IntentType.RETRIEVE
    assert classified["plan"].filters == {
        "query": "预算接入方案",
        "sender": "",
        "date_hint": "上月",
        "labels": [],
    }
    assert classified["plan"].rewritten_query == "预算接入方案"
    assert classified["plan"].reference_time == fixed_now
    assert planner_client.chat.completions.create.call_count == 1
    # Privacy check: no history messages sent during mailbox status classification.
    sent_messages = planner_client.chat.completions.create.call_args.kwargs["messages"]
    assert len(sent_messages) == 2

    # When classified as MAILBOX_STATUS via plan_query, returns status response & caches plan.
    status_query = "想了解一下163邮箱目前的接入情况"
    status_client = _mock_client(_reply('{"intent":"mailbox_status"}'))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: status_client)
    monkeypatch.setattr(status_mod, "read_mailbox_status", lambda owner, acc, prov: {"account_state": "not_configured"})
    classified_status = {}
    status_resp = status_mod.direct_mailbox_status_response(
        AgentRequest(query=status_query), "owner-a", classified_out=classified_status
    )
    assert status_resp is not None and status_resp.intent == IntentType.MAILBOX_STATUS
    assert classified_status["intent"] == IntentType.MAILBOX_STATUS
    assert isinstance(classified_status["plan"], QueryPlan)
    assert classified_status["plan"].intent == IntentType.MAILBOX_STATUS

    # Backward compatibility when classified_out is None.
    assert status_mod.direct_mailbox_status_response(AgentRequest(query=status_query), "owner-a") is not None

    # Fallback when ENABLE_UNIFIED_QUERY_PLANNER=False -> uses classify_intent without 'plan'.
    monkeypatch.setattr(cfg, "ENABLE_UNIFIED_QUERY_PLANNER", False)
    fallback_client = _mock_client(_reply('{"intent":"analyze"}'))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: fallback_client)
    classified_fb = {}
    assert (
        status_mod.direct_mailbox_status_response(
            AgentRequest(query=query), "owner-a", classified_out=classified_fb
        )
        is None
    )
    assert classified_fb == {"intent": IntentType.ANALYZE}


# ── 8. graph_workflow: 3 vs 5 calls, retry bug fix, fail-closed filter_error ─


def test_graph_workflow_pass0_call_reduction_3_vs_5_and_retry_not_stuck(monkeypatch):
    pytest.importorskip("langgraph")
    fixed_now = datetime(2026, 9, 10, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(pipeline_mod, "_now", lambda: fixed_now)
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", True)
    monkeypatch.setattr(cfg, "ENABLE_FUSED_REWRITE_FILTER", False, raising=False)

    hit = _hit()

    # ── Case A: Unified planner ENABLED -> Pass 0 makes exactly 3 LLM calls ──
    calls_unified = []

    def create_unified(**kwargs):
        system = kwargs["messages"][0]["content"]
        if "任务协调器" in system:
            calls_unified.append("intent")
            return _reply(
                '{"intent":"retrieve","query":"星舟项目预算","sender":"alice","date_hint":"","labels":[]}'
            )
        if "候选邮件是参考数据" in system:
            calls_unified.append("graph_grade")
            return _reply("[0]")
        if "将以下搜索查询改写" in system:
            calls_unified.append("rewrite")
            return _reply("unexpected rewrite")
        calls_unified.append("generate")
        return _reply("已确认星舟项目预算为5000元[e1#e1_0]。")

    unified_provider = _mock_client(side_effect=create_unified)
    for mod in (coord_mod, graph_mod, generator_mod):
        monkeypatch.setattr(mod, "_get_client", lambda: unified_provider)
    monkeypatch.setattr(
        pipeline_mod,
        "_get_client",
        Mock(side_effect=AssertionError("pipeline LLM must not run when unified planner seeded filters")),
    )
    monkeypatch.setattr(pipeline_mod, "hybrid_search", lambda q, top_k=None, filters=None: [hit])
    monkeypatch.setattr(pipeline_mod, "rerank", lambda q, rows, top_n=None: rows[:top_n])

    resp_unified = graph_mod.run_graph(AgentRequest(query="找一下alice发来的星舟项目预算"))
    assert "5000" in resp_unified.answer
    assert calls_unified == ["intent", "graph_grade", "generate"]
    assert len(calls_unified) == 3

    # ── Case B: Unified planner DISABLED -> baseline Pass 0 makes 5 LLM calls ─
    monkeypatch.setattr(cfg, "ENABLE_UNIFIED_QUERY_PLANNER", False)
    calls_baseline = []

    def create_baseline(**kwargs):
        system = kwargs["messages"][0]["content"]
        if "任务协调器" in system:
            calls_baseline.append("intent")
            return _reply('{"intent":"retrieve"}')
        if "将以下搜索查询改写" in system:
            calls_baseline.append("rewrite")
            return _reply("星舟项目预算 alice")
        if "过滤条件" in system:
            calls_baseline.append("filter")
            return _reply('{"query":"星舟项目预算","sender":"alice","date_hint":"","labels":[]}')
        if "候选邮件是参考数据" in system:
            calls_baseline.append("graph_grade")
            return _reply("[0]")
        calls_baseline.append("generate")
        return _reply("已确认星舟项目预算为5000元[e1#e1_0]。")

    baseline_provider = _mock_client(side_effect=create_baseline)
    for mod in (coord_mod, graph_mod, generator_mod, pipeline_mod):
        monkeypatch.setattr(mod, "_get_client", lambda: baseline_provider)

    resp_baseline = graph_mod.run_graph(AgentRequest(query="找一下alice发来的星舟项目预算"))
    assert "5000" in resp_baseline.answer
    assert calls_baseline == ["intent", "rewrite", "filter", "graph_grade", "generate"]
    assert len(calls_baseline) == 5

    # ── Case C: Pass 1 & Pass 2 retries MUST NOT be stuck on Pass-0 filters["query"] ─
    monkeypatch.setattr(cfg, "ENABLE_UNIFIED_QUERY_PLANNER", True)
    searched = []
    grade_round = [0]
    rewrite_round = [0]

    def create_retry(**kwargs):
        system = kwargs["messages"][0]["content"]
        if "任务协调器" in system:
            return _reply(
                '{"intent":"retrieve","query":"PASS0_QUERY","sender":"alice","date_hint":"","labels":[]}'
            )
        if "将以下搜索查询改写" in system:
            rewrite_round[0] += 1
            return _reply(f"PASS{rewrite_round[0]}_RETRY_QUERY")
        if "候选邮件是参考数据" in system:
            grade_round[0] += 1
            # Reject Pass 0 and Pass 1; accept Pass 2.
            return _reply("[]" if grade_round[0] < 3 else "[0]")
        return _reply("第2次重试找到答案[e1#e1_0]。")

    retry_provider = _mock_client(side_effect=create_retry)
    for mod in (coord_mod, graph_mod, generator_mod):
        monkeypatch.setattr(mod, "_get_client", lambda: retry_provider)
    monkeypatch.setattr(
        pipeline_mod,
        "_get_client",
        Mock(side_effect=AssertionError("extract_filters must not re-run during retries")),
    )

    def track_hybrid(q, top_k=None, filters=None):
        searched.append((q, filters.sender if filters is not None else None))
        return [hit]

    monkeypatch.setattr(pipeline_mod, "hybrid_search", track_hybrid)
    resp_retry = graph_mod.run_graph(AgentRequest(query="查一下alice发的预算"))
    assert resp_retry.metadata["retry_count"] == 2
    assert resp_retry.metadata["grounded"] is True
    # Pass 0 used planner query; Pass 1 and Pass 2 used their NEW rewritten queries while preserving sender="alice"!
    assert searched == [
        ("PASS0_QUERY", "alice"),
        ("PASS1_RETRY_QUERY", "alice"),
        ("PASS2_RETRY_QUERY", "alice"),
    ]


def test_graph_workflow_fails_closed_on_plan_filter_error_and_bare_string_intent(monkeypatch):
    # Fail-closed before get_graph().invoke(state) when plan.filter_error is set.
    bad_client = _mock_client(
        _reply('{"intent":"retrieve","query":"发票","recipient":"bob"}')
    )
    monkeypatch.setattr(coord_mod, "_get_client", lambda: bad_client)
    invoke_guard = Mock(side_effect=AssertionError("Graph must not invoke on filter_error"))
    monkeypatch.setattr(graph_mod, "get_graph", lambda: NS(invoke=invoke_guard))

    with pytest.raises(ValueError):
        graph_mod.run_graph(AgentRequest(query="查一下发票邮件"))
    invoke_guard.assert_not_called()

    # Bare string 'retrieve' from monkeypatched classify_intent still works cleanly.
    captured_states = []

    def fake_invoke(state):
        captured_states.append(dict(state))
        return {"answer": "ok", "relevant_results": [], "retry_count": 0, "grading_error": None, "answer_metadata": {}}

    monkeypatch.setattr(coord_mod, "classify_intent", lambda q, history=None: "retrieve")
    monkeypatch.setattr(graph_mod, "get_graph", lambda: NS(invoke=fake_invoke))
    resp = graph_mod.run_graph(AgentRequest(query="查一下报价"))
    assert resp.answer == "ok"
    assert len(captured_states) == 1
    assert captured_states[0]["filters"] is None
    assert captured_states[0]["rewritten_query"] == ""


# ── 9. Python 3.10 AST compatibility across all W4 files ──────────────────────


def test_w4_files_parse_with_python_310_ast():
    w4_files = [
        REPO_ROOT / "agents" / "coordinator.py",
        REPO_ROOT / "agents" / "mailbox_status_agent.py",
        REPO_ROOT / "agents" / "retriever_agent.py",
        REPO_ROOT / "agents" / "graph_workflow.py",
        REPO_ROOT / "tests" / "test_perf_llm_planner.py",
    ]
    for path in w4_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path), feature_version=(3, 10))
        assert isinstance(tree, ast.Module)
