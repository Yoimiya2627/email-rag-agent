"""Unit tests for graceful tool-free synthesis on mid-run context budget exhaustion."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace as NS

import agents.agent_loop as loop
import config.settings as cfg
from agents.runtime import RunContext, tool_error, use_run_context
from core.context_budget import measure_context
from core.memory import ConversationMemory
from core.session_repository import SessionRepository
from core.tool_compaction import POLICY_VERSION
from core.tool_results import ToolResultStore
from models.schemas import AgentRequest


def _tool_call(call_id: str, name: str, arguments: dict) -> NS:
    return NS(
        id=call_id,
        type="function",
        function=NS(name=name, arguments=json.dumps(arguments, ensure_ascii=False)),
    )


def _reply(content: str | None = "done", calls=None, finish: str = "stop") -> NS:
    return NS(
        choices=[
            NS(
                message=NS(content=content, tool_calls=calls),
                finish_reason=finish,
            )
        ]
    )


class _ScriptedClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if not self._responses:
            raise AssertionError("Unexpected extra LLM call")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _make_schemas(padding_chars: int = 5500) -> list[dict]:
    pad = "s" * padding_chars
    return [
        {
            "type": "function",
            "function": {
                "name": "search_emails",
                "description": f"Search emails. {pad}",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "send_email",
                "description": "Request human approval before sending.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "to": {"type": "array", "items": {"type": "string"}},
                        "subject": {"type": "string"},
                        "body": {"type": "string"},
                        "rationale": {"type": "string"},
                    },
                    "required": ["to", "subject", "body", "rationale"],
                    "additionalProperties": False,
                },
            },
        },
    ]


def _make_backend(schemas: list[dict], handler):
    return NS(
        tool_schemas=lambda: schemas,
        call_tool=lambda name, args: handler(name, args),
    )


def _baseline_chars(query: str, schemas: list[dict], memory: ConversationMemory | None = None) -> int:
    from core.memory import conversation_pairs

    messages = [{"role": "system", "content": loop._system_prompt()}]
    messages.extend(conversation_pairs(memory.to_messages() if memory is not None else None))
    messages.append({"role": "user", "content": query})
    return measure_context(messages, schemas)["context_chars"]


def _store_context(tmp_path, **ctx_kwargs) -> RunContext:
    tmp_path.mkdir(parents=True, exist_ok=True)
    repo = SessionRepository(tmp_path / "sessions.sqlite3")
    repo.append_turns(
        "owner",
        "session",
        [{"turn_id": "t0", "query": "seed", "answer": "ok", "metadata": {"status": "success"}}],
        expected_revision=0,
    )
    store = ToolResultStore(tmp_path / "tool_results.sqlite3")
    return RunContext(
        owner_id="owner",
        session_id="session",
        run_id="run-budget-opt",
        session_repository=repo,
        context_epoch=repo.context_epoch("owner", "session"),
        tool_result_store=store,
        **ctx_kwargs,
    )


def test_round0_no_steps_budget_exceeded_makes_zero_llm_calls(monkeypatch):
    schemas = _make_schemas(5000)
    client = _ScriptedClient([])
    backend = _make_backend(schemas, lambda name, args: [])
    monkeypatch.setattr(loop, "_get_client", lambda: client)
    monkeypatch.setattr(loop, "_get_tool_backend", lambda: backend)
    monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", 100)

    ctx = RunContext(context_token_limit=200_000)
    with use_run_context(ctx):
        res = loop.run_agent_loop(AgentRequest(query="查找财务邮件"))

    assert res.metadata["status"] == "context_budget_exceeded"
    assert client.calls == []
    assert "budget_synthesis_triggered" not in res.metadata["context_metrics"]


def test_mid_run_budget_exhaustion_synthesizes_without_tools_and_validates_citations(monkeypatch):
    schemas = _make_schemas(6000)
    query = "总结合同更新邮件"
    base_chars = _baseline_chars(query, schemas)
    # Round 0 fits with schemas; after a ~2500-char tool result, round 1 with schemas
    # overflows by ~1300 chars, while dropping the ~6000-char schemas leaves plenty of room.
    char_limit = base_chars + 1200

    hit = {
        "email_id": "e1",
        "chunk_id": "c1",
        "snippet": "合同金额已确认 " + ("A" * 2200),
        "score": 0.95,
    }
    client = _ScriptedClient([
        _reply(content="", calls=[_tool_call("call-1", "search_emails", {"query": "合同"})], finish="tool_calls"),
        _reply(content="根据检索证据，合同金额已确认 [e1#c1]。", finish="stop"),
    ])
    backend = _make_backend(schemas, lambda name, args: [hit])
    monkeypatch.setattr(loop, "_get_client", lambda: client)
    monkeypatch.setattr(loop, "_get_tool_backend", lambda: backend)
    monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", char_limit)

    ctx = RunContext(context_token_limit=200_000)
    with use_run_context(ctx):
        res = loop.run_agent_loop(AgentRequest(query=query))

    assert res.metadata["status"] == "success"
    assert res.metadata["execution_status"] == "success"
    assert res.metadata["max_steps_reached"] is False
    assert res.metadata["context_metrics"]["budget_synthesis_triggered"] is True
    assert "budget_failure" not in res.metadata["context_metrics"]
    assert res.metadata["invalid_citation_count"] == 0
    assert len(res.metadata["cited_evidence"]) == 1
    assert res.metadata["cited_evidence"][0]["email_id"] == "e1"
    assert res.metadata["cited_evidence"][0]["chunk_id"] == "c1"

    assert len(client.calls) == 2
    assert "tools" in client.calls[0]
    assert "tools" not in client.calls[1]
    assert client.calls[1]["messages"][-1]["role"] == "user"
    assert "不要再调用工具" in client.calls[1]["messages"][-1]["content"]
    assert [c["stage"] for c in res.metadata["model_usage"]["calls"]] == ["agent_plan", "agent_finalize"]


def test_mid_run_budget_synthesis_flags_invalid_citations_as_needs_review(monkeypatch):
    schemas = _make_schemas(6000)
    query = "核对邮件引用"
    char_limit = _baseline_chars(query, schemas) + 1200

    hit = {"email_id": "e1", "chunk_id": "c1", "snippet": "正文 " + ("B" * 2200), "score": 0.9}
    client = _ScriptedClient([
        _reply(content="", calls=[_tool_call("call-1", "search_emails", {"query": "核对"})], finish="tool_calls"),
        _reply(content="真实 [e1#c1] 与虚构 [fake#c9]。", finish="stop"),
    ])
    backend = _make_backend(schemas, lambda name, args: [hit])
    monkeypatch.setattr(loop, "_get_client", lambda: client)
    monkeypatch.setattr(loop, "_get_tool_backend", lambda: backend)
    monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", char_limit)

    ctx = RunContext(context_token_limit=200_000)
    with use_run_context(ctx):
        res = loop.run_agent_loop(AgentRequest(query=query))

    assert res.metadata["status"] == "needs_review"
    assert res.metadata["execution_status"] == "success"
    assert res.metadata["context_metrics"]["budget_synthesis_triggered"] is True
    assert res.metadata["invalid_citation_count"] == 1
    assert "[引用无效]" in res.answer
    assert "[fake#c9]" not in res.answer
    assert "tools" not in client.calls[1]


def test_mid_run_budget_synthesis_preserves_partial_and_approval_required_status(monkeypatch):
    schemas = _make_schemas(6000)
    query = "检查并申请发送审批"
    char_limit = _baseline_chars(query, schemas) + 1200
    monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", char_limit)

    # Case 1: earlier tool error -> partial
    def error_handler(name, args):
        return tool_error("tool_failed", "E" * 2200)

    client_partial = _ScriptedClient([
        _reply(content="", calls=[_tool_call("call-1", "search_emails", {"query": "x"})], finish="tool_calls"),
        _reply(content="查询失败，暂无可用证据。", finish="stop"),
    ])
    monkeypatch.setattr(loop, "_get_client", lambda: client_partial)
    monkeypatch.setattr(loop, "_get_tool_backend", lambda: _make_backend(schemas, error_handler))

    ctx_partial = RunContext(context_token_limit=200_000)
    with use_run_context(ctx_partial):
        res_partial = loop.run_agent_loop(AgentRequest(query=query))

    assert res_partial.metadata["status"] == "partial"
    assert res_partial.metadata["context_metrics"]["budget_synthesis_triggered"] is True
    assert "tools" not in client_partial.calls[1]
    assert [c["stage"] for c in res_partial.metadata["model_usage"]["calls"]] == ["agent_plan", "agent_finalize"]

    # Case 2: pending approval takes precedence over partial (matches agent_loop contract)
    send_payload = {
        "to": ["recipient@example.invalid"],
        "subject": "审批测试",
        "body": "内容",
        "rationale": "用户要求",
    }

    def approval_handler(name, args):
        if name == "search_emails":
            return tool_error("tool_failed", "E" * 2200)
        return {"status": "pending_approval", "approval_id": "appr-42"}

    client_approval = _ScriptedClient([
        _reply(
            content="",
            calls=[
                _tool_call("call-1", "search_emails", {"query": "x"}),
                _tool_call("call-2", "send_email", send_payload),
            ],
            finish="tool_calls",
        ),
        _reply(content="已提交待审批申请 appr-42。", finish="stop"),
    ])
    monkeypatch.setattr(loop, "_get_client", lambda: client_approval)
    monkeypatch.setattr(loop, "_get_tool_backend", lambda: _make_backend(schemas, approval_handler))

    ctx_approval = RunContext(context_token_limit=200_000)
    with use_run_context(ctx_approval):
        res_approval = loop.run_agent_loop(AgentRequest(query=query))

    assert res_approval.metadata["status"] == "approval_required"
    assert res_approval.metadata["pending_approval_ids"] == ["appr-42"]
    assert res_approval.metadata["context_metrics"]["budget_synthesis_triggered"] is True
    assert "tools" not in client_approval.calls[1]
    assert [c["stage"] for c in res_approval.metadata["model_usage"]["calls"]] == ["agent_plan", "agent_finalize"]


def test_mid_run_budget_synthesis_falls_back_to_keep_groups_zero_compaction(tmp_path, monkeypatch):
    # Use small schemas so dropping schemas alone (~900 chars) CANNOT compensate for
    # a ~3200-char tool output, forcing compact_tool_messages(..., keep_groups=0).
    schemas = _make_schemas(200)
    query = "汇总长邮件内容"
    base_chars = _baseline_chars(query, schemas)
    # Fits round 0 (base_chars), overflows round 1 both with and without schemas (+3500 chars),
    # but fits after keep_groups=0 replaces the tool output with a compact stub (~500-900 chars).
    char_limit = base_chars + 1600

    hit = {
        "email_id": "e1",
        "chunk_id": "c1",
        "snippet": "关键交付日期为下周五 " + ("X" * 3200),
        "score": 0.99,
    }
    client = _ScriptedClient([
        _reply(content="", calls=[_tool_call("call-1", "search_emails", {"query": "交付"})], finish="tool_calls"),
        _reply(content="关键交付日期为下周五 [e1#c1]。", finish="stop"),
    ])
    backend = _make_backend(schemas, lambda name, args: [hit])
    monkeypatch.setattr(loop, "_get_client", lambda: client)
    monkeypatch.setattr(loop, "_get_tool_backend", lambda: backend)
    monkeypatch.setattr(cfg, "AGENT_TOOL_OUTPUT_LIMIT", 6000)
    monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", char_limit)

    ctx = _store_context(tmp_path, context_token_limit=200_000)
    with use_run_context(ctx):
        res = loop.run_agent_loop(AgentRequest(query=query, session_id="session"), owner_id="owner", session_id="session")

    assert res.metadata["status"] == "success"
    assert res.metadata["context_metrics"]["budget_synthesis_triggered"] is True
    assert res.metadata["context_metrics"]["compacted_tool_results"] >= 1
    assert res.metadata["invalid_citation_count"] == 0
    assert len(res.metadata["cited_evidence"]) == 1

    assert len(client.calls) == 2
    assert "tools" not in client.calls[1]
    assert [c["stage"] for c in res.metadata["model_usage"]["calls"]] == ["agent_plan", "agent_finalize"]
    tool_msgs = [m for m in client.calls[1]["messages"] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert json.loads(tool_msgs[0]["content"])["compaction_policy"] == POLICY_VERSION


def test_mid_run_budget_still_raises_when_even_keep_groups_zero_cannot_fit(tmp_path, monkeypatch):
    schemas = _make_schemas(200)
    query = "超紧预算测试"
    base_chars = _baseline_chars(query, schemas)
    # Round 0 barely fits; after adding assistant tool_call + even compacted stub + synthesis prompt,
    # it STILL exceeds char_limit, so budget hard bound must fail closed without a second LLM call.
    char_limit = base_chars + 50

    hit = {"email_id": "e1", "chunk_id": "c1", "snippet": "Z" * 3000, "score": 0.9}
    client = _ScriptedClient([
        _reply(content="", calls=[_tool_call("call-1", "search_emails", {"query": "超紧"})], finish="tool_calls"),
    ])
    backend = _make_backend(schemas, lambda name, args: [hit])
    monkeypatch.setattr(loop, "_get_client", lambda: client)
    monkeypatch.setattr(loop, "_get_tool_backend", lambda: backend)
    monkeypatch.setattr(cfg, "AGENT_TOOL_OUTPUT_LIMIT", 6000)
    monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", char_limit)

    ctx = _store_context(tmp_path, context_token_limit=200_000)
    with use_run_context(ctx):
        res = loop.run_agent_loop(AgentRequest(query=query, session_id="session"), owner_id="owner", session_id="session")

    assert res.metadata["status"] == "context_budget_exceeded"
    assert len(client.calls) == 1
    assert "budget_synthesis_triggered" not in res.metadata["context_metrics"]
    assert res.metadata["context_metrics"]["budget_failure"] == "required_input_over_budget"


def test_mid_run_budget_respects_disabled_compaction_and_degraded_compaction(tmp_path, monkeypatch):
    schemas = _make_schemas(200)
    query = "压缩开关与异常降级测试"
    char_limit = _baseline_chars(query, schemas) + 1600
    hit = {"email_id": "e1", "chunk_id": "c1", "snippet": "Y" * 3200, "score": 0.9}

    monkeypatch.setattr(cfg, "AGENT_TOOL_OUTPUT_LIMIT", 6000)
    monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", char_limit)

    # 1) Compaction disabled -> must fail closed with context_budget_exceeded and no 2nd LLM call
    client1 = _ScriptedClient([
        _reply(content="", calls=[_tool_call("call-1", "search_emails", {"query": "q"})], finish="tool_calls"),
    ])
    monkeypatch.setattr(loop, "_get_client", lambda: client1)
    monkeypatch.setattr(loop, "_get_tool_backend", lambda: _make_backend(schemas, lambda n, a: [hit]))
    monkeypatch.setattr(cfg, "CONTEXT_TOOL_COMPACTION_ENABLED", False, raising=False)

    ctx1 = _store_context(tmp_path / "case1", context_token_limit=200_000)
    with use_run_context(ctx1):
        res1 = loop.run_agent_loop(AgentRequest(query=query, session_id="session"), owner_id="owner", session_id="session")
    assert res1.metadata["status"] == "context_budget_exceeded"
    assert len(client1.calls) == 1

    # 2) Compaction raises OSError -> records tool_compaction_degraded and fails closed as context_budget_exceeded
    client2 = _ScriptedClient([
        _reply(content="", calls=[_tool_call("call-1", "search_emails", {"query": "q"})], finish="tool_calls"),
    ])
    monkeypatch.setattr(loop, "_get_client", lambda: client2)
    monkeypatch.setattr(cfg, "CONTEXT_TOOL_COMPACTION_ENABLED", True, raising=False)
    monkeypatch.setattr(loop, "compact_tool_messages", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk error")))

    ctx2 = _store_context(tmp_path / "case2", context_token_limit=200_000)
    with use_run_context(ctx2):
        res2 = loop.run_agent_loop(AgentRequest(query=query, session_id="session"), owner_id="owner", session_id="session")
    assert res2.metadata["status"] == "context_budget_exceeded"
    assert res2.metadata["context_metrics"]["tool_compaction_degraded"] == "OSError"
    assert len(client2.calls) == 1


def test_mid_run_budget_synthesis_handles_incomplete_and_empty_outputs(monkeypatch):
    schemas = _make_schemas(6000)
    query = "截断与空回答处理"
    char_limit = _baseline_chars(query, schemas) + 1200
    hit = {"email_id": "e1", "chunk_id": "c1", "snippet": "W" * 2200, "score": 0.9}
    backend = _make_backend(schemas, lambda n, a: [hit])
    monkeypatch.setattr(loop, "_get_tool_backend", lambda: backend)
    monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", char_limit)

    # 1) Truncated (finish_reason="length") -> incomplete, saves resumable answer_only checkpoint
    snapshots: list[dict] = []
    client_inc = _ScriptedClient([
        _reply(content="", calls=[_tool_call("call-1", "search_emails", {"query": "q"})], finish="tool_calls"),
        _reply(content="前半段总结", finish="length"),
    ])
    monkeypatch.setattr(loop, "_get_client", lambda: client_inc)
    ctx_inc = RunContext(
        context_token_limit=200_000,
        checkpoint_callback=lambda value: snapshots.append(copy.deepcopy(value)),
    )
    with use_run_context(ctx_inc):
        res_inc = loop.run_agent_loop(AgentRequest(query=query))

    assert res_inc.metadata["status"] == "incomplete"
    assert res_inc.metadata["completion_status"] == "incomplete"
    assert res_inc.metadata["finish_reason"] == "length"
    assert "budget_synthesis_triggered" not in res_inc.metadata["context_metrics"]
    assert snapshots[-1]["answer_only"] is True
    assert snapshots[-1]["partial_answer"] == "前半段总结"
    assert len(client_inc.calls) == 2
    assert "tools" not in client_inc.calls[1]
    assert [c["stage"] for c in res_inc.metadata["model_usage"]["calls"]] == ["agent_plan", "agent_finalize"]

    # Resuming the saved answer_only checkpoint continues tool-free and completes cleanly
    client_resume = _ScriptedClient([_reply(content="后半段补充", finish="stop")])
    monkeypatch.setattr(loop, "_get_client", lambda: client_resume)
    ctx_resume = RunContext(context_token_limit=200_000)
    with use_run_context(ctx_resume):
        res_resume = loop.run_agent_loop(AgentRequest(query=query), checkpoint=snapshots[-1])
    assert res_resume.metadata["status"] == "success"
    assert res_resume.answer == "前半段总结\n后半段补充"
    assert "tools" not in client_resume.calls[0]

    # 2) Empty model response -> empty_model_response, does not invoke extra max_steps finalize call
    client_empty = _ScriptedClient([
        _reply(content="", calls=[_tool_call("call-1", "search_emails", {"query": "q"})], finish="tool_calls"),
        _reply(content="", finish="stop"),
    ])
    monkeypatch.setattr(loop, "_get_client", lambda: client_empty)
    ctx_empty = RunContext(context_token_limit=200_000)
    with use_run_context(ctx_empty):
        res_empty = loop.run_agent_loop(AgentRequest(query=query))

    assert res_empty.metadata["status"] == "empty_model_response"
    assert res_empty.metadata["completion_status"] == "error"
    assert "budget_synthesis_triggered" not in res_empty.metadata["context_metrics"]
    assert len(client_empty.calls) == 2
    assert "tools" not in client_empty.calls[1]
    assert [c["stage"] for c in res_empty.metadata["model_usage"]["calls"]] == ["agent_plan", "agent_finalize"]


def test_mid_run_budget_synthesis_triggers_on_token_limit_and_drops_history(monkeypatch):
    schemas = _make_schemas(6000)
    query = "基于历史再查一封邮件"
    memory = ConversationMemory()
    memory.add("user", "上一轮问题 " + ("h" * 600))
    memory.add("assistant", "上一轮回答 " + ("a" * 600))

    from core.memory import conversation_pairs

    initial_msgs = [
        {"role": "system", "content": loop._system_prompt()},
        *conversation_pairs(memory.to_messages()),
        {"role": "user", "content": query},
    ]
    base_tokens = measure_context(initial_msgs, schemas)["estimated_input_tokens"]
    output_reserve = cfg.AGENT_MAX_TOKENS + int(getattr(cfg, "MODEL_CONTEXT_SAFETY_TOKENS", 128))
    # Token limit allows round 0 with schemas, overflows round 1 with schemas even after dropping history,
    # and succeeds without schemas.
    token_limit = base_tokens + output_reserve + 500

    hit = {"email_id": "e1", "chunk_id": "c1", "snippet": "结果 " + ("T" * 2400), "score": 0.95}
    client = _ScriptedClient([
        _reply(content="", calls=[_tool_call("call-1", "search_emails", {"query": "历史"})], finish="tool_calls"),
        _reply(content="已汇总 [e1#c1]。", finish="stop"),
    ])
    backend = _make_backend(schemas, lambda n, a: [hit])
    monkeypatch.setattr(loop, "_get_client", lambda: client)
    monkeypatch.setattr(loop, "_get_tool_backend", lambda: backend)
    monkeypatch.setattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", 500_000)

    ctx = RunContext(context_token_limit=token_limit)
    with use_run_context(ctx):
        res = loop.run_agent_loop(AgentRequest(query=query), memory=memory)

    assert res.metadata["status"] == "success"
    assert res.metadata["context_metrics"]["budget_synthesis_triggered"] is True
    assert "tools" not in client.calls[1]
    assert [c["stage"] for c in res.metadata["model_usage"]["calls"]] == ["agent_plan", "agent_finalize"]
    assert len(client.calls) == 2
