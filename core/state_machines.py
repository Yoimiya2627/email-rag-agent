"""Declarative state machine registry and runtime affordance engine.

Single source of truth for the application's lifecycle state machines across
backend stores (DX), API/tool contracts (AX), and UI presentation (UX).
Pure Python standard library only so minimal frontends and offline tests can
import it without ML, database, or web-framework dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping


class InvalidStateTransition(ValueError):
    """Raised when an operation violates a declared state machine transition."""

    def __init__(
        self,
        message: str,
        *,
        machine: str,
        from_state: str,
        to_state: str | None = None,
        action: str | None = None,
        reason: str = "invalid_transition",
    ):
        super().__init__(message)
        self.machine = machine
        self.from_state = from_state
        self.to_state = to_state
        self.action = action
        self.reason = reason


@dataclass(frozen=True)
class StateSpec:
    name: str
    label: str
    label_en: str
    category: str  # initial | active | waiting_human | terminal_ok | terminal_error | degraded | uncertain
    is_terminal: bool
    is_active: bool
    requires_human_attention: bool
    safe_to_retry: bool | None
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "label_en": self.label_en,
            "category": self.category,
            "is_terminal": self.is_terminal,
            "is_active": self.is_active,
            "requires_human_attention": self.requires_human_attention,
            "safe_to_retry": self.safe_to_retry,
            "description": self.description,
        }


@dataclass(frozen=True)
class TransitionSpec:
    action: str
    from_states: frozenset[str]
    to_state: str
    actor: str  # human | system | agent | timer
    label: str
    endpoint: str | None = None
    preconditions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "action": self.action,
            "from_states": sorted(self.from_states),
            "to_state": self.to_state,
            "actor": self.actor,
            "label": self.label,
        }
        if self.endpoint is not None:
            data["endpoint"] = self.endpoint
        if self.preconditions:
            data["preconditions"] = list(self.preconditions)
        return data


@dataclass(frozen=True)
class StateMachineSpec:
    name: str
    title: str
    owner_field: str
    source_modules: tuple[str, ...]
    states: Mapping[str, StateSpec]
    transitions: tuple[TransitionSpec, ...]
    invariants: tuple[str, ...] = ()

    def state_names(self) -> frozenset[str]:
        return frozenset(self.states)

    def active_states(self) -> frozenset[str]:
        return frozenset(name for name, spec in self.states.items() if spec.is_active)

    def terminal_states(self) -> frozenset[str]:
        return frozenset(name for name, spec in self.states.items() if spec.is_terminal)

    def attention_states(self) -> frozenset[str]:
        return frozenset(name for name, spec in self.states.items() if spec.requires_human_attention)

    def label_for(self, state: Any, *, default: str | None = None) -> str:
        if isinstance(state, str) and state in self.states:
            return self.states[state].label
        if default is not None:
            return default
        return str(state) if state is not None else "未知状态"

    def can_transition(self, from_state: str, action: str) -> bool:
        return any(
            t.action == action and from_state in t.from_states
            for t in self.transitions
        )

    def allowed_transitions_from(
        self,
        state: str,
        *,
        actor: str | None = None,
    ) -> tuple[TransitionSpec, ...]:
        return tuple(
            t
            for t in self.transitions
            if state in t.from_states and (actor is None or t.actor == actor)
        )

    def validate_transition(
        self,
        from_state: str,
        to_state: str,
        *,
        action: str | None = None,
    ) -> None:
        if from_state not in self.states:
            raise InvalidStateTransition(
                f"Unknown source state {from_state!r} for {self.name}",
                machine=self.name,
                from_state=str(from_state),
                to_state=to_state,
                action=action,
                reason="unknown_state",
            )
        if to_state not in self.states:
            raise InvalidStateTransition(
                f"Unknown target state {to_state!r} for {self.name}",
                machine=self.name,
                from_state=from_state,
                to_state=str(to_state),
                action=action,
                reason="unknown_target_state",
            )
        matches = [
            t
            for t in self.transitions
            if from_state in t.from_states
            and t.to_state == to_state
            and (action is None or t.action == action)
        ]
        if not matches:
            raise InvalidStateTransition(
                f"Transition {from_state!r} -> {to_state!r} (action={action!r}) is not allowed in {self.name}",
                machine=self.name,
                from_state=from_state,
                to_state=to_state,
                action=action,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "owner_field": self.owner_field,
            "source_modules": list(self.source_modules),
            "states": {name: spec.to_dict() for name, spec in self.states.items()},
            "transitions": [t.to_dict() for t in self.transitions],
            "invariants": list(self.invariants),
        }


def _states(*specs: StateSpec) -> Mapping[str, StateSpec]:
    return MappingProxyType({spec.name: spec for spec in specs})


# ── 1. Background Job Lifecycle ───────────────────────────────────────────────

JOB_MACHINE = StateMachineSpec(
    name="job",
    title="后台任务生命周期",
    owner_field="status (+ cancel_requested, resumable, resume_block_reason)",
    source_modules=(
        "core/jobs.py",
        "api/main.py",
        "core/mail_schedule.py",
        "core/mailbox_status.py",
        "frontend/app.py",
        "frontend/agent_activity.py",
        "frontend/mailbox_view.py",
    ),
    states=_states(
        StateSpec("queued", "排队中", "Queued", "initial", False, True, False, False, "任务已登记，等待后台 worker 认领执行。"),
        StateSpec("running", "执行中", "Running", "active", False, True, False, False, "后台 worker 正在执行任务。"),
        StateSpec("succeeded", "已完成", "Succeeded", "terminal_ok", True, False, False, False, "任务已完整完成并保存结果。"),
        StateSpec("failed", "执行失败", "Failed", "terminal_error", True, False, True, None, "任务执行失败；仅在存在安全检查点时可显式恢复。"),
        StateSpec("incomplete", "尚未完成", "Incomplete", "degraded", True, False, True, None, "任务未完整结束（如预算或输出限制）；需核对已有结果。"),
        StateSpec("cancelled", "已停止", "Cancelled", "terminal_error", True, False, False, None, "任务已停止或对应会话已失效。"),
        StateSpec("interrupted", "服务中断", "Interrupted", "degraded", True, False, True, None, "服务重启导致任务中断，系统不会自动重放。"),
    ),
    transitions=(
        TransitionSpec("claim", frozenset({"queued"}), "running", "system", "认领执行", preconditions=("cancel_requested=false",)),
        TransitionSpec("cancel", frozenset({"queued"}), "cancelled", "human", "停止后续执行", endpoint="POST /jobs/{id}/cancel"),
        TransitionSpec("cancel", frozenset({"running"}), "running", "human", "请求停止后续执行", endpoint="POST /jobs/{id}/cancel", preconditions=("cancel_requested=false",)),
        TransitionSpec("finish_succeeded", frozenset({"running"}), "succeeded", "system", "完成并发布结果"),
        TransitionSpec("finish_incomplete", frozenset({"running"}), "incomplete", "system", "记录未完整结果"),
        TransitionSpec("finish_cancelled", frozenset({"running"}), "cancelled", "system", "响应停止并结束"),
        TransitionSpec("finish_failed", frozenset({"queued", "running"}), "failed", "system", "记录执行失败"),
        TransitionSpec("recover_interrupted", frozenset({"queued", "running"}), "interrupted", "system", "启动中断恢复标记"),
        TransitionSpec(
            "resume",
            frozenset({"interrupted", "cancelled", "failed", "incomplete"}),
            "queued",
            "human",
            "从保存的检查点继续",
            endpoint="POST /jobs/{id}/resume",
            preconditions=("checkpoint.safe=true", "attempt<10", "not_blocked_by_session_or_clock"),
        ),
        TransitionSpec(
            "invalidate_session",
            frozenset({"queued", "running", "succeeded", "failed", "incomplete", "cancelled", "interrupted"}),
            "cancelled",
            "system",
            "随会话删除失效",
        ),
        TransitionSpec(
            "disable_on_restore",
            frozenset({"queued", "running"}),
            "cancelled",
            "system",
            "备份恢复时禁用旧执行任务",
        ),
    ),
    invariants=(
        "中断任务永不自动重放，必须由人工显式调用 resume。",
        "已完成结果的提交与 completed_result 检查点原子落盘，迟到的 cancel 不会回滚已完成工作。",
        "attempt >= 10、checkpoint.safe != True、session_invalidated 或缺少参考时钟时禁止恢复。",
        "备份恢复会清空检查点并将 queued/running 任务标记为 cancelled (restored_execution_disabled)。",
    ),
)

# ── 2. Human-in-the-Loop Approval Lifecycle ───────────────────────────────────

APPROVAL_MACHINE = StateMachineSpec(
    name="approval",
    title="高风险动作人工审批生命周期",
    owner_field="status (+ execution_state, expires_at)",
    source_modules=(
        "agents/approvals.py",
        "agents/tools.py",
        "agents/mail_providers.py",
        "api/main.py",
        "frontend/app.py",
    ),
    states=_states(
        StateSpec("pending", "待人工审批", "Pending Approval", "waiting_human", False, False, True, False, "等待人工审核批准或拒绝；超过有效期自动转为已过期。"),
        StateSpec("executing", "执行中（待核对）", "Executing", "uncertain", False, True, True, False, "外部动作已被认领执行中；禁止自动重放，异常时需人工核对。"),
        StateSpec("approved", "已批准执行", "Approved", "terminal_ok", True, False, False, False, "已批准并确认完成（本地模拟或创建 Gmail 草稿，不直接发信）。"),
        StateSpec("rejected", "已拒绝", "Rejected", "terminal_error", True, False, False, True, "人工已拒绝该请求；未执行任何外部动作。"),
        StateSpec("expired", "已过期", "Expired", "terminal_error", True, False, False, True, "超过审批有效期，未执行；如需操作请重新发起。"),
        StateSpec("failed", "未执行（已失败）", "Failed", "terminal_error", True, False, False, True, "执行前校验失败或人工确认未执行；无远端副作用。"),
        StateSpec("unknown", "结果未知（待核对）", "Unknown Outcome", "uncertain", False, False, True, False, "远端执行结果尚未确认，禁止重放；必须人工核对后结案。"),
    ),
    transitions=(
        TransitionSpec("approve", frozenset({"pending"}), "executing", "human", "批准创建草稿", endpoint="POST /agent/approvals/{id}/approve", preconditions=("not_expired", "payload_hash_valid")),
        TransitionSpec("reject", frozenset({"pending"}), "rejected", "human", "拒绝", endpoint="POST /agent/approvals/{id}/reject", preconditions=("not_expired",)),
        TransitionSpec("expire", frozenset({"pending"}), "expired", "timer", "到期自动失效", preconditions=("expires_at<=now",)),
        TransitionSpec("payload_integrity_failed", frozenset({"pending"}), "failed", "system", "载荷校验失败"),
        TransitionSpec("complete", frozenset({"executing"}), "approved", "system", "确认远端执行成功"),
        TransitionSpec("precondition_failed", frozenset({"executing"}), "failed", "system", "提交前前置校验失败"),
        TransitionSpec("mark_unknown", frozenset({"executing"}), "unknown", "system", "远端结果不确定"),
        TransitionSpec(
            "reconcile_succeeded",
            frozenset({"executing", "unknown"}),
            "approved",
            "human",
            "人工核对：已找到草稿",
            endpoint="POST /agent/approvals/{id}/reconcile",
            preconditions=("expected_payload_hash", "evidence", "result.draft_id", "result.sent=false"),
        ),
        TransitionSpec(
            "reconcile_not_executed",
            frozenset({"executing", "unknown"}),
            "failed",
            "human",
            "人工核对：确认未执行",
            endpoint="POST /agent/approvals/{id}/reconcile",
            preconditions=("expected_payload_hash", "evidence", "execution_stopped=true", "no_observed_draft_id"),
        ),
        TransitionSpec(
            "reconcile_unresolved",
            frozenset({"executing", "unknown"}),
            "unknown",
            "human",
            "人工核对：仍无法确认",
            endpoint="POST /agent/approvals/{id}/reconcile",
            preconditions=("expected_payload_hash", "evidence"),
        ),
        TransitionSpec(
            "quarantine_on_restore",
            frozenset({"pending", "executing", "unknown"}),
            "unknown",
            "system",
            "备份恢复时隔离未结案审批",
        ),
        TransitionSpec(
            "idempotent_approve",
            frozenset({"approved"}),
            "approved",
            "human",
            "重复批准幂等返回原结果",
            endpoint="POST /agent/approvals/{id}/approve",
        ),
        TransitionSpec(
            "idempotent_reject",
            frozenset({"rejected"}),
            "rejected",
            "human",
            "重复拒绝幂等返回原结果",
            endpoint="POST /agent/approvals/{id}/reject",
        ),
    ),
    invariants=(
        "Agent 只能创建 pending 审批单，不能自行批准、拒绝或核对结案。",
        "executing 与 unknown 永远不会自动重放，只能经人工核对（reconcile）结案。",
        "已观测到远端 draft_id 的记录不能核对为 not_executed，只能核对为 succeeded 或 unresolved。",
        "当前所有 provider 仅模拟或创建草稿（sent=false），不真实发送邮件。",
    ),
)

# ── 3. Agent Loop Run Outcome ─────────────────────────────────────────────────

AGENT_RUN_MACHINE = StateMachineSpec(
    name="agent_run",
    title="Agent 执行结果状态",
    owner_field="metadata.status (+ execution_status, completion_status)",
    source_modules=(
        "agents/agent_loop.py",
        "agents/runtime.py",
        "api/contracts.py",
        "core/model_outcomes.py",
        "frontend/app.py",
    ),
    states=_states(
        StateSpec("success", "已完成", "Success", "terminal_ok", True, False, False, False, "回答已完整生成且引用校验通过。"),
        StateSpec("approval_required", "待人工审批", "Approval Required", "waiting_human", True, False, True, False, "已生成高风险操作审批单，等待人工确认。"),
        StateSpec("partial", "部分完成", "Partial", "degraded", True, False, True, True, "部分工具调用失败或输出受限，结果可能不完整。"),
        StateSpec("needs_review", "需核对引用", "Needs Review", "degraded", True, False, True, True, "回答包含无效或版本冲突的引用标记，请先核对原文。"),
        StateSpec("unknown", "结果未知（待核对）", "Unknown", "uncertain", True, False, True, False, "工具操作结果尚未确认，禁止盲目重试写操作。"),
        StateSpec("max_steps_reached", "达到最大步数上限", "Max Steps Reached", "degraded", True, False, True, True, "已达单次规划最大轮数，未完成事项需拆分继续。"),
        StateSpec("tool_budget_exceeded", "达到工具调用预算上限", "Tool Budget Exceeded", "degraded", True, False, True, True, "已达单次工具调用上限，请缩小范围后继续。"),
        StateSpec("model_budget_exceeded", "达到模型预算上限", "Model Budget Exceeded", "degraded", True, False, True, False, "模型 token 或费用预算已耗尽，请先检查已完成步骤。"),
        StateSpec("context_budget_exceeded", "超出上下文预算", "Context Budget Exceeded", "degraded", True, False, True, True, "当前输入或证据超出上下文预算，请缩小任务范围。"),
        StateSpec("timeout", "执行超时", "Timeout", "uncertain", True, False, True, False, "任务时间预算耗尽；已提交操作需先核对结果。"),
        StateSpec("cancelled", "已停止", "Cancelled", "terminal_error", True, False, False, True, "任务已取消，已完成步骤已保留。"),
        StateSpec("incomplete", "回答未完整结束", "Incomplete", "degraded", True, False, True, True, "模型输出被长度或策略截断，未完整结束。"),
        StateSpec("empty_model_response", "模型未返回有效回答", "Empty Model Response", "terminal_error", True, False, True, True, "模型未返回有效文本内容。"),
        StateSpec("error", "执行出错", "Error", "terminal_error", True, False, True, True, "模型服务配置、访问或运行出错，任务未完成。"),
    ),
    transitions=(
        TransitionSpec("finish_complete", frozenset({"partial", "incomplete"}), "success", "system", "完成最终答复"),
        TransitionSpec("flag_citation_review", frozenset({"success", "approval_required", "partial", "max_steps_reached", "timeout", "context_budget_exceeded"}), "needs_review", "system", "引用校验降级为待核对"),
    ),
    invariants=(
        "仅 status=='success' 且 completion_status=='complete' 且回答非空、未设置 exclude_from_model_context 时才写入模型多轮上下文（core/memory.py, core/session_repository.py）。",
        "status in {success, approval_required} 且 completion_status=='complete' 视为已完成的传输/任务结果（api/contracts.py, core/jobs.py），但 approval_required 不自动进入后续模型对话历史。",
        "工具返回 status=='unknown' 时循环立即中止，不自动重试。",
        "引用校验失败将顶层 status 降级为 needs_review，同时保留 execution_status。",
    ),
)

# ── 4. Index Generation Build Lifecycle ───────────────────────────────────────

INDEX_GENERATION_MACHINE = StateMachineSpec(
    name="index_generation",
    title="索引代构建与发布生命周期",
    owner_field="status × phase (copy -> embed -> verify -> complete)",
    source_modules=(
        "core/index_generation.py",
        "core/index_manifest.py",
        "core/index_metrics.py",
        "frontend/app.py",
    ),
    states=_states(
        StateSpec("building", "构建中", "Building", "active", False, True, False, False, "正在暂存集合中按 copy -> embed -> verify 阶段构建新索引代。"),
        StateSpec("paused", "已暂停（可恢复）", "Paused", "degraded", False, False, True, True, "构建因异常或取消暂停，已持久化检查点等待恢复或重建。"),
        StateSpec("ready", "已就绪（不可变）", "Ready", "terminal_ok", True, False, False, False, "校验与 sidecar 构建完成，可原子激活或作为回滚目标。"),
    ),
    transitions=(
        TransitionSpec("create_build", frozenset({"building"}), "building", "system", "推进 copy -> embed -> verify 阶段"),
        TransitionSpec("pause_on_error", frozenset({"building"}), "paused", "system", "异常/取消时落盘断点"),
        TransitionSpec("resume_build", frozenset({"paused"}), "building", "human", "从断点继续构建", preconditions=("base_generation_unchanged", "source_sha256_valid")),
        TransitionSpec("verify_and_publish", frozenset({"building"}), "ready", "system", "校验完整并原子切换 active.json"),
        TransitionSpec("rollback", frozenset({"ready"}), "ready", "human", "校验后回滚激活历史代"),
    ),
    invariants=(
        "active 索引代永不原地修改；仅 status=='ready' 且校验通过的索引代允许激活或回滚。",
        "阶段严格单调推进：copy -> embed -> verify -> complete。",
    ),
)

# ── 5. Process Warmup & Readiness ─────────────────────────────────────────────

READINESS_MACHINE = StateMachineSpec(
    name="readiness",
    title="API 进程预热与就绪状态",
    owner_field="status",
    source_modules=("api/readiness.py", "api/main.py", "frontend/app.py"),
    states=_states(
        StateSpec("cold", "未预热", "Cold", "initial", False, False, False, True, "进程存活但本地模型与索引尚未完成预热。"),
        StateSpec("warming", "预热中", "Warming", "active", False, True, False, False, "单飞后台预热正在加载嵌入/重排模型并校验存储。"),
        StateSpec("ready", "已就绪", "Ready", "terminal_ok", True, False, False, False, "进程组件已预热完成；/ready 另需校验索引可用。"),
        StateSpec("failed", "预热失败", "Failed", "terminal_error", False, False, True, True, "上次预热失败，可显式再次触发 /warmup 重试。"),
    ),
    transitions=(
        TransitionSpec("start_warmup", frozenset({"cold", "failed"}), "warming", "human", "在 API 中预热模型", endpoint="POST /warmup"),
        TransitionSpec("warmup_succeeded", frozenset({"warming"}), "ready", "system", "预热完成"),
        TransitionSpec("warmup_failed", frozenset({"warming"}), "failed", "system", "预热失败"),
    ),
    invariants=(
        "/health 仅表示进程存活，不代表模型或索引就绪。",
        "warming 与 ready 状态下重复调用 /warmup 保持单飞幂等，不启动第二个预热线程。",
    ),
)

# ── 6. Reranker Circuit Breaker ───────────────────────────────────────────────

RERANKER_CIRCUIT_MACHINE = StateMachineSpec(
    name="reranker_circuit",
    title="重排器熔断器状态",
    owner_field="state (_consecutive_failures, _open_until, _half_open_inflight)",
    source_modules=("core/reranker.py",),
    states=_states(
        StateSpec("closed", "正常闭合", "Closed", "initial", False, False, False, True, "正常执行重排；连续失败达到 3 次后熔断打开。"),
        StateSpec("open", "熔断打开（已降级）", "Open", "degraded", False, False, True, False, "冷却期内跳过重排并保留原排序结果。"),
        StateSpec("half_open", "半开探测中", "Half-Open", "active", False, True, False, False, "冷却期结束，放行单个探测请求验证恢复。"),
    ),
    transitions=(
        TransitionSpec("trip_open", frozenset({"closed", "half_open"}), "open", "system", "连续失败触发熔断", preconditions=("consecutive_failures>=3",)),
        TransitionSpec("enter_half_open", frozenset({"open"}), "half_open", "timer", "冷却结束进入探测", preconditions=("now>=open_until",)),
        TransitionSpec("probe_succeeded", frozenset({"half_open"}), "closed", "system", "探测成功恢复闭合"),
        TransitionSpec("probe_aborted", frozenset({"half_open"}), "open", "system", "探测超时/取消重新冷却"),
        TransitionSpec("reset", frozenset({"closed", "open", "half_open"}), "closed", "system", "显式重置熔断器"),
    ),
    invariants=(
        "预算耗尽、取消或永久模型配置错误直接上抛，不计入熔断器连续失败次数。",
        "generation 代次保护避免旧请求覆盖新熔断/重置状态。",
    ),
)

# ── 7. Mailbox Auto-Sync Schedule ─────────────────────────────────────────────

MAIL_SCHEDULE_MACHINE = StateMachineSpec(
    name="mail_schedule",
    title="邮箱自动同步计划状态",
    owner_field="state (derived from enabled, failure_count, operation_key, worker_enabled)",
    source_modules=("core/mail_schedule.py", "core/mailbox_status.py", "api/mailbox_routes.py", "frontend/mailbox_view.py"),
    states=_states(
        StateSpec("disabled", "未开启", "Disabled", "initial", False, False, False, True, "自动同步已关闭；进行中的旧批次会自然结束，不再提交新批次。"),
        StateSpec("waiting", "等待下次检查", "Waiting", "initial", False, False, False, True, "自动同步已启用，等待到达下次计划执行时间。"),
        StateSpec("active", "批次执行中", "Active", "active", False, True, False, False, "当前已登记同步意图或正在执行同步批次，同账号不并发重叠。"),
        StateSpec("blocked", "连续失败已暂停", "Blocked", "terminal_error", False, False, True, True, "连续失败达到 8 次上限，自动同步已暂停，需排查后重新保存设置。"),
    ),
    transitions=(
        TransitionSpec("save_schedule", frozenset({"disabled", "waiting", "active", "blocked"}), "waiting", "human", "保存并启用自动同步", endpoint="POST /mailboxes/{id}/schedule", preconditions=("enabled=true",)),
        TransitionSpec("save_schedule_while_active", frozenset({"disabled", "active", "blocked"}), "active", "human", "更新执行中或待清理批次的计划配置（旧批次结束后生效）", endpoint="POST /mailboxes/{id}/schedule", preconditions=("enabled=true",)),
        TransitionSpec("pause_schedule", frozenset({"disabled", "waiting", "active", "blocked"}), "disabled", "human", "暂停自动同步", endpoint="POST /mailboxes/{id}/schedule", preconditions=("enabled=false",)),
        TransitionSpec("dispatch_batch", frozenset({"waiting"}), "active", "timer", "到达计划时间派发批次", preconditions=("next_due<=now", "MAIL_SCHEDULER_ENABLED=true")),
        TransitionSpec("complete_batch", frozenset({"active"}), "waiting", "system", "批次完成并排定下次时间"),
        TransitionSpec("retry_after_failure", frozenset({"active", "waiting"}), "waiting", "system", "单次失败后按指数退避等待重试", preconditions=("failure_count<8",)),
        TransitionSpec("retry_in_flight_failure", frozenset({"active"}), "active", "system", "提交异常后保留幂等意图等待退避重试", preconditions=("failure_count<8",)),
        TransitionSpec("block_on_failures", frozenset({"active", "waiting"}), "blocked", "system", "连续失败达到上限暂停", preconditions=("failure_count>=8",)),
    ),
    invariants=(
        "先持久化 operation_key 意图再提交后台任务，崩溃恢复通过 operation_key 去重。",
        "连续失败 8 次进入 blocked，指数退避上限 3600 秒；重新保存配置将重置失败计数。",
    ),
)

# ── 8. Mailbox AI Index Lifecycle ─────────────────────────────────────────────

MAIL_AI_INDEX_MACHINE = StateMachineSpec(
    name="mail_ai_index",
    title="邮箱正文自动 AI 索引状态",
    owner_field="ai_index.state",
    source_modules=("core/mail_index.py", "core/mailbox_status.py", "frontend/mailbox_view.py"),
    states=_states(
        StateSpec("disabled", "未开启", "Disabled", "initial", False, False, False, True, "自动 AI 索引未开启；关闭不会删除已有索引。"),
        StateSpec("not_started", "等待首次同步", "Not Started", "initial", False, False, False, True, "已启用自动 AI 索引，等待该邮箱完成同步。"),
        StateSpec("running", "正在更新索引", "Running", "active", False, True, False, False, "正在使用本地嵌入模型更新该邮箱正文索引，已有资料仍可查询。"),
        StateSpec("ready", "已更新", "Ready", "terminal_ok", False, False, False, False, "该邮箱最新本地正文快照已发布到当前激活索引代。"),
        StateSpec("needs_sync", "需要重新同步", "Needs Sync", "degraded", False, False, True, True, "当前激活索引代已变化（如被清空或替换），需再次同步更新。"),
        StateSpec("error", "更新失败", "Error", "terminal_error", False, False, True, True, "上次索引更新失败，已保留上一版索引，下次同步会重试。"),
        StateSpec("unavailable", "状态不可读", "Unavailable", "degraded", False, False, True, True, "索引或清单状态暂时无法读取。"),
    ),
    transitions=(
        TransitionSpec("enable_index", frozenset({"disabled"}), "not_started", "human", "开启自动 AI 索引", preconditions=("MAIL_AI_INDEX_ENABLED=true",)),
        TransitionSpec("disable_index", frozenset({"not_started", "running", "ready", "needs_sync", "error", "unavailable"}), "disabled", "human", "关闭自动 AI 索引（不删已有索引）", preconditions=("MAIL_AI_INDEX_ENABLED=false",)),
        TransitionSpec("start_index", frozenset({"not_started", "running", "ready", "needs_sync", "error", "unavailable"}), "running", "system", "同步后触发本地正文索引", preconditions=("sync_lock_held",)),
        TransitionSpec("publish_ready", frozenset({"running"}), "ready", "system", "发布新索引代"),
        TransitionSpec("fail_index", frozenset({"running"}), "error", "system", "索引失败并保留旧版"),
        TransitionSpec("detect_drift", frozenset({"ready"}), "needs_sync", "system", "检测到激活索引代已变更"),
        TransitionSpec("detect_unreadable", frozenset({"ready"}), "unavailable", "system", "激活清单读取失败"),
    ),
    invariants=(
        "索引仅使用本地嵌入模型，不调用远端 LLM；失败时保留上一版激活索引。",
    ),
)

# ── 9. IMAP Message Sync & Parse Lifecycle ────────────────────────────────────

IMAP_MESSAGE_MACHINE = StateMachineSpec(
    name="imap_message",
    title="IMAP 单封邮件同步与解析状态",
    owner_field="messages.(present, status, parser_version, attempts)",
    source_modules=("core/mail_sync.py", "core/mailbox_status.py"),
    states=_states(
        StateSpec("not_downloaded", "待下载", "Not Downloaded", "initial", False, False, False, True, "远端快照中存在，本地尚未下载解析。"),
        StateSpec("parsed", "解析成功", "Parsed", "terminal_ok", False, False, False, False, "原件已落盘且隔离解析成功，可搜索与阅读。"),
        StateSpec("failed", "解析/下载失败", "Failed", "terminal_error", False, False, True, True, "单封拉取或隔离解析失败；默认最多自动重试 3 次，之后需显式 retry_failed。"),
        StateSpec("archived", "已归档（远端移除）", "Archived", "terminal_ok", False, False, False, False, "远端文件夹快照中已不存在（present=0），已从当前检索移除。"),
    ),
    transitions=(
        TransitionSpec("fetch_and_parse_ok", frozenset({"not_downloaded", "failed", "archived"}), "parsed", "system", "拉取原件并隔离解析成功"),
        TransitionSpec("fetch_or_parse_failed", frozenset({"not_downloaded", "failed", "parsed", "archived"}), "failed", "system", "记录失败与错误码"),
        TransitionSpec("reparse_new_version", frozenset({"parsed"}), "parsed", "system", "解析器版本升级后重解析"),
        TransitionSpec("retire_missing", frozenset({"parsed", "failed"}), "archived", "system", "快照中移除或文件夹下线"),
        TransitionSpec("restore_present", frozenset({"archived"}), "parsed", "system", "快照中重新出现，恢复已解析状态"),
        TransitionSpec("restore_present", frozenset({"archived"}), "failed", "system", "快照中重新出现，恢复失败待重试状态"),
    ),
    invariants=(
        "先将原始 MIME 原子写入 raw/ 再提交 SQLite，绝不跳过失败邮件。",
        "UID 与 UIDVALIDITY 强绑定；单封损坏隔离，不中断整批健康邮件。",
    ),
)

# ── 10. Session Task Facts / Constraints ──────────────────────────────────────

TASK_FACT_MACHINE = StateMachineSpec(
    name="task_fact",
    title="会话任务约束与记忆生命周期",
    owner_field="context_facts.status",
    source_modules=("core/session_state.py", "core/session_candidates.py", "api/context_routes.py", "frontend/context_view.py"),
    states=_states(
        StateSpec("candidate", "待人工核对", "Candidate", "waiting_human", False, False, True, False, "模型提取的候选记忆，未经用户确认前不生效。"),
        StateSpec("active", "生效中", "Active", "terminal_ok", False, False, False, False, "用户显式确认或录入的约束，随会话提供给模型（不含执行权限）。"),
        StateSpec("superseded", "已被替代", "Superseded", "terminal_ok", True, False, False, False, "已被新版本或用户显式更正替代。"),
        StateSpec("revoked", "已撤销", "Revoked", "terminal_ok", True, False, False, False, "用户已显式撤销该条约束或候选。"),
    ),
    transitions=(
        TransitionSpec("propose_candidate", frozenset({"candidate"}), "candidate", "system", "提取候选记忆"),
        TransitionSpec("set_fact", frozenset({"candidate", "active", "superseded", "revoked"}), "active", "human", "保存或更新约束", endpoint="POST /chat/facts"),
        TransitionSpec("confirm", frozenset({"candidate"}), "active", "human", "确认这条记忆", endpoint="POST /chat/facts/confirm"),
        TransitionSpec("supersede", frozenset({"candidate", "active"}), "superseded", "system", "被新版本或更正替代"),
        TransitionSpec("revoke", frozenset({"candidate", "active", "superseded", "revoked"}), "revoked", "human", "撤销约束", endpoint="POST /chat/facts/revoke"),
        TransitionSpec("delete", frozenset({"candidate", "active", "superseded", "revoked"}), "revoked", "human", "删除约束（以撤销新版本落盘）", endpoint="POST /chat/facts/delete"),
    ),
    invariants=(
        "候选记忆永不替代已确认约束；确认、新增、撤销均要求显式用户操作与乐观锁 expected_version。",
    ),
)

# ── 11. Semantic Summary Lifecycle ────────────────────────────────────────────

SEMANTIC_SUMMARY_MACHINE = StateMachineSpec(
    name="semantic_summary",
    title="会话语义摘要生命周期",
    owner_field="semantic_summaries.status (+ summary_attempts.status)",
    source_modules=("core/session_summary.py", "core/session_state.py", "api/context_routes.py", "frontend/context_view.py"),
    states=_states(
        StateSpec("valid", "有效可用", "Valid", "terminal_ok", False, False, False, False, "来源哈希与会话版本一致，可作为派生参考上下文。"),
        StateSpec("stale", "已失效", "Stale", "degraded", True, False, False, True, "会话新增更正或版本变化导致旧摘要失效，自动回退原文摘录。"),
        StateSpec("superseded", "已被新摘要替代", "Superseded", "terminal_ok", True, False, False, False, "已被更新的校验通过摘要替代。"),
    ),
    transitions=(
        TransitionSpec("publish_new", frozenset({"valid"}), "superseded", "system", "发布新摘要并替换旧版", endpoint="POST /chat/summary/rebuild"),
        TransitionSpec("invalidate", frozenset({"valid"}), "stale", "system", "会话上下文变更或备份恢复导致失效"),
    ),
    invariants=(
        "每次从原始轮次重建并插入新的 valid 记录（旧 valid 置为 superseded），永不对旧摘要递归再摘要；摘要是派生参考，不是邮件证据。",
    ),
)

# ── 12. GPU Model Slot Residency & Lease ──────────────────────────────────────

GPU_SLOT_MACHINE = StateMachineSpec(
    name="gpu_slot",
    title="GPU 模型槽位驻留与租约状态",
    owner_field="_ModelSlot.(model, resident_device, busy, transitioning, draining_waiters)",
    source_modules=("core/gpu_runtime.py", "core/embedder.py", "core/reranker.py"),
    states=_states(
        StateSpec("unloaded", "未加载", "Unloaded", "initial", False, False, False, True, "槽位尚未加载任何模型实例。"),
        StateSpec("transitioning", "设备迁移/加载中", "Transitioning", "active", False, True, False, False, "正在加载或跨设备迁移权重，其他请求等待或降级 CPU。"),
        StateSpec("resident_cpu", "CPU 驻留", "Resident on CPU", "initial", False, False, False, True, "模型驻留在主机内存（执行时使用 FP32）。"),
        StateSpec("resident_gpu", "GPU 驻留", "Resident on GPU", "initial", False, False, False, True, "模型驻留在显存；<=6GiB 显存下与其他槽位互斥。"),
        StateSpec("draining", "排空等待驱逐", "Draining", "active", False, True, False, False, "另一高优槽位等待占用显存，当前槽位拒绝新租约直到 busy 归零。"),
    ),
    transitions=(
        TransitionSpec("register_resident", frozenset({"unloaded", "resident_cpu", "resident_gpu", "draining"}), "resident_cpu", "system", "直接登记常驻 CPU 模型"),
        TransitionSpec("register_resident", frozenset({"unloaded", "resident_cpu", "resident_gpu"}), "resident_gpu", "system", "直接登记常驻 GPU 模型"),
        TransitionSpec("load_or_move", frozenset({"unloaded", "resident_cpu", "resident_gpu", "draining"}), "transitioning", "system", "开始加载或迁移"),
        TransitionSpec("ready_cpu", frozenset({"transitioning"}), "resident_cpu", "system", "就绪于 CPU FP32"),
        TransitionSpec("ready_gpu", frozenset({"transitioning"}), "resident_gpu", "system", "就绪于 GPU"),
        TransitionSpec("ready_draining", frozenset({"transitioning"}), "draining", "system", "GPU 就绪或回滚时已有排空等待者"),
        TransitionSpec("load_failed", frozenset({"transitioning"}), "unloaded", "system", "加载失败回滚至未加载"),
        TransitionSpec("mark_draining", frozenset({"resident_gpu"}), "draining", "system", "标记排空以便驱逐"),
        TransitionSpec("drain_cancelled", frozenset({"draining"}), "resident_gpu", "system", "等待驱逐超时取消排空"),
        TransitionSpec("evict_to_cpu", frozenset({"draining", "resident_gpu"}), "transitioning", "system", "驱逐至主机内存并释放显存"),
        TransitionSpec("unregister", frozenset({"resident_cpu", "resident_gpu", "draining"}), "unloaded", "system", "注销并释放槽位引用"),
    ),
    invariants=(
        "<=6GiB 显存严格保证单模型独占显存；OOM 或等待超时自动回退 CPU FP32。",
    ),
)

# ── 13. SSE Stream Chat Turn ──────────────────────────────────────────────────

STREAM_TURN_MACHINE = StateMachineSpec(
    name="stream_turn",
    title="SSE 流式对话轮次状态",
    owner_field="StreamAccumulator.(done, error, metadata.status)",
    source_modules=("api/main.py", "frontend/client.py", "frontend/app.py"),
    states=_states(
        StateSpec("streaming", "流式生成中", "Streaming", "active", False, True, False, False, "后端 worker 线程正在经有界队列推送 intent/token 事件。"),
        StateSpec("completed", "流式完成", "Completed", "terminal_ok", True, False, False, False, "已收到最终来源/元数据与 [DONE] 结束哨兵。"),
        StateSpec("incomplete", "流式中断/未完整", "Incomplete", "degraded", True, False, True, True, "连接中断、超时或模型截断，已显示文字不写入模型上下文。"),
        StateSpec("error", "流式失败", "Error", "terminal_error", True, False, True, True, "服务端或网络错误导致流式轮次失败。"),
    ),
    transitions=(
        TransitionSpec("receive_done", frozenset({"streaming"}), "completed", "system", "收到 [DONE] 且回答非空"),
        TransitionSpec("disconnect_or_truncate", frozenset({"streaming"}), "incomplete", "system", "流中断或输出截断"),
        TransitionSpec("stream_error", frozenset({"streaming"}), "error", "system", "流式执行错误"),
    ),
    invariants=(
        "未收到 [DONE] 或收到 error 时，StreamAccumulator 强制把 success 降级为 incomplete/error，防止不完整输出混入上下文。",
    ),
)

# ── 14. In-Memory Session Cache Concurrency ───────────────────────────────────

SESSION_CACHE_MACHINE = StateMachineSpec(
    name="session_cache",
    title="会话内存缓存并发与失效状态",
    owner_field="_Session.(active, invalidated, revision)",
    source_modules=("api/sessions.py", "core/session_repository.py"),
    states=_states(
        StateSpec("idle", "空闲可进入", "Idle", "initial", False, False, False, True, "缓存会话当前无运行中的轮次，可进入或按 TTL/字节预算驱逐。"),
        StateSpec("active", "轮次执行中", "Active Turn", "active", False, True, False, False, "单会话单活锁已占用，同会话并发请求返回 409 SessionBusyError。"),
        StateSpec("invalidated", "已删除失效", "Invalidated", "terminal_error", True, False, False, False, "会话在执行期间被显式删除，迟到提交将被 CAS/epoch 拒绝并淘汰缓存。"),
    ),
    transitions=(
        TransitionSpec("enter_turn", frozenset({"idle"}), "active", "system", "进入会话轮次"),
        TransitionSpec("commit_turn", frozenset({"active"}), "idle", "system", "提交轮次并释放锁"),
        TransitionSpec("abort_turn", frozenset({"active"}), "idle", "system", "异常回滚快照并释放锁"),
        TransitionSpec("invalidate_active", frozenset({"active"}), "invalidated", "human", "删除会话并标记失效", endpoint="DELETE /chat/history"),
    ),
    invariants=(
        "同一 (owner_id, session_id) 最多同时执行 1 个轮次；删除后旧 epoch 永不可复活或提交。",
    ),
)


# ── 15. Gmail Read-Only Sync CLI Lifecycle ────────────────────────────────────

GMAIL_SYNC_MACHINE = StateMachineSpec(
    name="gmail_sync",
    title="Gmail 只读同步检查点状态",
    owner_field="state_file.status (+ pagination.completed, backfill_complete, metadata_complete)",
    source_modules=("scripts/sync_gmail_readonly.py", "agents/gmail_readonly.py"),
    states=_states(
        StateSpec("backfilling", "分页回补中", "Backfilling", "active", False, True, False, True, "已持久化分页游标与待处理队列，等待下一批续接。"),
        StateSpec("running", "拉取解析中", "Running", "active", False, True, False, False, "正在逐批归档原件、解析正文并落盘检查点。"),
        StateSpec("complete", "同步完成", "Complete", "terminal_ok", True, False, False, True, "当前查询范围完整遍历且无失败消息，可安全执行范围外核对移除。"),
        StateSpec("partial", "部分完成（含隔离失败）", "Partial", "degraded", True, False, True, True, "部分消息内容异常已隔离到 failed_messages，下次同步将优先重试。"),
        StateSpec("aborted", "异常中止", "Aborted", "terminal_error", True, False, True, True, "因网络/归档/限流等错误中断，已保留断点，不删除范围外邮件。"),
    ),
    transitions=(
        TransitionSpec("list_page", frozenset({"backfilling", "running", "complete", "partial", "aborted"}), "backfilling", "system", "持久化分页游标与待抓队列"),
        TransitionSpec("begin_fetch", frozenset({"backfilling", "complete", "partial", "aborted"}), "running", "system", "进入消息抓取与归档阶段"),
        TransitionSpec("checkpoint_running", frozenset({"running"}), "running", "system", "批内归档与解析落盘检查点"),
        TransitionSpec("finish_complete", frozenset({"running"}), "complete", "system", "范围遍历完成且无失败"),
        TransitionSpec("finish_partial", frozenset({"running"}), "partial", "system", "存在内容错误隔离"),
        TransitionSpec("finish_backfilling", frozenset({"running"}), "backfilling", "system", "单次预算耗尽保留游标"),
        TransitionSpec("abort_on_error", frozenset({"backfilling", "running", "complete", "partial", "aborted"}), "aborted", "system", "传输或存储错误中止并落盘"),
    ),
    invariants=(
        "语料 JSON 先于状态文件落盘；只有 pagination.completed 且无 pending/failed 才允许移除范围外邮件。",
        "404 单条删除直接记入 deleted_message_ids，不会卡住同步队列。",
    ),
)

# ── 16. Context Event Correction Change Lifecycle ─────────────────────────────

CONTEXT_EVENT_CHANGE_MACHINE = StateMachineSpec(
    name="context_event_change",
    title="用户更正事件变更状态",
    owner_field="context_event_changes.status",
    source_modules=("core/session_state.py", "api/context_routes.py", "frontend/context_view.py"),
    states=_states(
        StateSpec("active", "生效保护中", "Active", "active", False, True, False, False, "用户更正已触发并对对应约束键保持保护，不会被近期对话窗口挤出。"),
        StateSpec("superseded", "已被新更正替代", "Superseded", "terminal_ok", True, False, False, False, "同一约束键已被更新的用户更正事件替代。"),
        StateSpec("resolved", "已通过显式约束结案", "Resolved", "terminal_ok", True, False, False, False, "用户已显式确认或撤销对应约束，该变更追踪已结案。"),
    ),
    transitions=(
        TransitionSpec("supersede_by_correction", frozenset({"active"}), "superseded", "system", "更新的用户更正覆盖同键旧事件"),
        TransitionSpec("resolve_by_fact_update", frozenset({"active"}), "resolved", "human", "用户显式保存、确认或撤销约束", endpoint="POST /chat/facts/confirm"),
    ),
    invariants=(
        "active 更正事件作为状态优先装入上下文，不受近期对话轮数窗口淘汰。",
    ),
)

# ── 17. Background Context Extraction / Summary Attempt Lifecycle ─────────────

CONTEXT_ATTEMPT_MACHINE = StateMachineSpec(
    name="context_attempt",
    title="语义摘要与候选记忆后台尝试状态",
    owner_field="summary_attempts.status / candidate_attempts.status",
    source_modules=("core/session_summary.py", "core/session_candidates.py", "core/session_state.py"),
    states=_states(
        StateSpec("running", "执行中", "Running", "active", False, True, False, False, "正在后台执行摘要生成或候选记忆提取尝试，并计入单输入尝试预算。"),
        StateSpec("succeeded", "发布成功", "Succeeded", "terminal_ok", True, False, False, False, "校验通过且源会话版本未变化，结果已原子落盘。"),
        StateSpec("stale", "源已变更（已丢弃）", "Stale", "degraded", True, False, False, True, "尝试期间会话版本、任务或删除代次已变化，未发布旧结果。"),
        StateSpec("failed", "尝试失败", "Failed", "terminal_error", True, False, False, True, "模型调用或输出校验失败，已回退确定性原文摘录。"),
    ),
    transitions=(
        TransitionSpec("publish_succeeded", frozenset({"running"}), "succeeded", "system", "校验通过并发布结果"),
        TransitionSpec("abort_source_changed", frozenset({"running"}), "stale", "system", "检测到源版本变更放弃发布"),
        TransitionSpec("fail_attempt", frozenset({"running"}), "failed", "system", "模型或校验失败记录错误类型"),
    ),
    invariants=(
        "不持久化模型原始异常文本；同一 input_sha256 达到 max_attempts 后停止重试以防无限消耗预算。",
    ),
)

# ── 18. Local Mailbox FTS5 Search Index Lifecycle ─────────────────────────────

MAIL_SEARCH_INDEX_MACHINE = StateMachineSpec(
    name="mail_search_index",
    title="邮箱本地 FTS5 全文搜索索引状态",
    owner_field="local_search.status (derived from mail_search_meta.version, indexed_count, eligible_count)",
    source_modules=("core/mail_search.py", "core/mail_sync.py", "api/mailbox_routes.py"),
    states=_states(
        StateSpec("not_ready", "索引未就绪", "Not Ready", "initial", False, False, True, True, "本地 FTS5 搜索索引尚未初始化或分析器版本不匹配，检索将快速失败而不回退全库扫描。"),
        StateSpec("incomplete", "索引覆盖不完整", "Incomplete", "degraded", False, False, True, True, "部分已解析且未删除的邮件尚未进入本地 FTS5 索引，搜索结果可能遗漏未覆盖邮件。"),
        StateSpec("ready", "索引就绪", "Ready", "terminal_ok", False, False, False, False, "所有当前已解析且未删除的本地邮件均已纳入 FTS5 全文检索索引。"),
    ),
    transitions=(
        TransitionSpec("ensure_rebuild", frozenset({"not_ready", "incomplete", "ready"}), "ready", "system", "事务性初始化或重建本地 FTS5 索引"),
        TransitionSpec("upsert_message", frozenset({"incomplete", "ready"}), "ready", "system", "随单封邮件写入事务同步更新索引（补齐全部覆盖）"),
        TransitionSpec("upsert_message", frozenset({"incomplete"}), "incomplete", "system", "随单封邮件写入事务更新索引（仍有其他未覆盖邮件）"),
        TransitionSpec("remove_message", frozenset({"incomplete", "ready"}), "ready", "system", "移除已删除或归档邮件的索引词项（覆盖完整）"),
        TransitionSpec("remove_message", frozenset({"incomplete"}), "incomplete", "system", "移除已删除或归档邮件的索引词项（仍有其他未覆盖邮件）"),
        TransitionSpec("detect_missing_coverage", frozenset({"ready"}), "incomplete", "system", "检测到存在未建索引的已解析邮件"),
        TransitionSpec("version_mismatch", frozenset({"incomplete", "ready"}), "not_ready", "system", "分析器或索引版本升级后需重新构建"),
    ),
    invariants=(
        "写操作全程在调用方 SQLite 事务内完成；未就绪时 search() 抛出 index_not_ready，绝不退化为全库扫描。",
        "仅索引当前 present=1、status='parsed' 且不含 \\Deleted 标记的本地邮件。",
    ),
)


STATE_MACHINES: Mapping[str, StateMachineSpec] = MappingProxyType({
    machine.name: machine
    for machine in (
        JOB_MACHINE,
        APPROVAL_MACHINE,
        AGENT_RUN_MACHINE,
        INDEX_GENERATION_MACHINE,
        READINESS_MACHINE,
        RERANKER_CIRCUIT_MACHINE,
        MAIL_SCHEDULE_MACHINE,
        MAIL_AI_INDEX_MACHINE,
        IMAP_MESSAGE_MACHINE,
        TASK_FACT_MACHINE,
        SEMANTIC_SUMMARY_MACHINE,
        GPU_SLOT_MACHINE,
        STREAM_TURN_MACHINE,
        SESSION_CACHE_MACHINE,
        GMAIL_SYNC_MACHINE,
        CONTEXT_EVENT_CHANGE_MACHINE,
        CONTEXT_ATTEMPT_MACHINE,
        MAIL_SEARCH_INDEX_MACHINE,
    )
})

# Reference to the one already-explicit graph state machine in the codebase.
EXPLICIT_STATE_MACHINES: Mapping[str, dict[str, Any]] = MappingProxyType({
    "self_rag": {
        "name": "self_rag",
        "title": "LangGraph Self-RAG 检索反思工作流（显式 StateGraph）",
        "source_modules": ["agents/graph_workflow.py"],
        "nodes": ["rewrite", "retrieve", "grade", "bump_retry", "generate", "END"],
        "max_retries": 2,
    },
})


# ── Shared Canonical State Sets & Labels (Zero-Duplication Constants) ─────────

JOB_ACTIVE_STATES: frozenset[str] = JOB_MACHINE.active_states()
JOB_TERMINAL_STATES: frozenset[str] = JOB_MACHINE.terminal_states()
JOB_RECOVERABLE_STATES: frozenset[str] = frozenset({"interrupted", "cancelled", "failed", "incomplete"})
JOB_FINISH_STATES: frozenset[str] = frozenset({"succeeded", "incomplete", "cancelled", "failed"})
JOB_ALL_STATES: frozenset[str] = JOB_MACHINE.state_names()

JOB_KIND_LABELS: Mapping[str, str] = MappingProxyType({
    "agent": "Agent 任务",
    "index": "索引构建",
    "imap_sync": "邮箱同步",
})

APPROVAL_STATUS_TO_EXECUTION_STATE: Mapping[str, str] = MappingProxyType({
    "pending": "not_started",
    "approved": "succeeded",
    "rejected": "not_started",
    "expired": "not_started",
    "failed": "not_started",
    "executing": "executing",
    "unknown": "unknown",
})
APPROVAL_UNCERTAIN_STATES: frozenset[str] = frozenset({"executing", "unknown"})
APPROVAL_TERMINAL_STATES: frozenset[str] = APPROVAL_MACHINE.terminal_states()
APPROVAL_ATTENTION_STATES: frozenset[str] = APPROVAL_MACHINE.attention_states()

AGENT_RUN_COMMITTABLE_STATES: frozenset[str] = frozenset({"success", "approval_required"})
AGENT_RUN_HISTORY_COMMITTABLE_STATES: frozenset[str] = frozenset({"success"})

TOOL_STEP_LABELS: Mapping[str, str] = MappingProxyType({
    "success": "成功",
    "approval_required": "待审批",
    "error": "失败",
    "unknown": "结果未知",
})

INDEX_GENERATION_STATUSES: frozenset[str] = INDEX_GENERATION_MACHINE.state_names()
INDEX_GENERATION_PHASES: tuple[str, ...] = ("copy", "embed", "verify", "complete")
INDEX_OUTCOMES: frozenset[str] = frozenset({"pending", "unchanged", "published", "failed", "cancelled"})
INDEX_STAGE_LABELS: Mapping[str, str] = MappingProxyType({
    "validating": "校验输入",
    "indexing": "构建索引",
    "embedding": "计算向量",
    "copying": "复用索引",
    "verifying": "验证索引",
    "publishing": "发布索引",
    "unchanged": "索引无需更新",
    "reusing": "复用向量",
    "index_copy": "复用索引",
    "index_embed": "计算向量",
    "index_verify": "验证索引",
    "index_complete": "索引完成",
    "index_unchanged": "索引无需更新",
    "imap_indexing": "更新邮箱 AI 索引",
})
INDEX_OUTCOME_LABELS: Mapping[str, str] = MappingProxyType({
    "unchanged": "索引未变化，已跳过重建",
    "published": "索引已发布",
    "failed": "索引未完成",
    "cancelled": "索引已停止",
    "pending": "等待索引结果",
})

READINESS_STATES: frozenset[str] = READINESS_MACHINE.state_names()
READINESS_ACTIVE_OR_DONE_STATES: frozenset[str] = frozenset({"warming", "ready"})
CIRCUIT_BREAKER_STATES: frozenset[str] = RERANKER_CIRCUIT_MACHINE.state_names()
SCHEDULE_ACTIVE_STATES: frozenset[str] = MAIL_SCHEDULE_MACHINE.active_states()
SCHEDULE_ALL_STATES: frozenset[str] = MAIL_SCHEDULE_MACHINE.state_names()
MAIL_AI_INDEX_STATES: frozenset[str] = MAIL_AI_INDEX_MACHINE.state_names()
MAIL_AI_INDEX_ATTENTION_STATES: frozenset[str] = MAIL_AI_INDEX_MACHINE.attention_states()
TASK_FACT_STATES: frozenset[str] = TASK_FACT_MACHINE.state_names()
TASK_FACT_WRITABLE_STATES: frozenset[str] = frozenset({"active", "candidate", "revoked"})
SUMMARY_STATES: frozenset[str] = SEMANTIC_SUMMARY_MACHINE.state_names()
CONTEXT_EVENT_CHANGE_STATES: frozenset[str] = CONTEXT_EVENT_CHANGE_MACHINE.state_names()
ATTEMPT_STATES: frozenset[str] = CONTEXT_ATTEMPT_MACHINE.state_names()
MAIL_SEARCH_INDEX_STATES: frozenset[str] = MAIL_SEARCH_INDEX_MACHINE.state_names()

_RESUME_BLOCK_MESSAGES: Mapping[str, str] = MappingProxyType({
    "recovery_budget_exhausted": "这项任务已达到恢复次数上限。请核对已有结果，再明确创建新任务。",
    "checkpoint_reference_requires_restart": "旧任务未保存可靠的检索参考时间，无法继续恢复。请先核对已完成的步骤和审批状态，再创建新任务。",
    "session_invalidated": "该会话历史已被删除，旧检查点已失效，无法恢复。请新建任务。",
    "restored_execution_disabled": "备份恢复已禁用旧任务的续跑检查点。请先核对已有步骤和审批状态，再新建任务。",
    "retention_redacted": "该历史任务数据已按保留策略脱敏清理，仅保留去重墓碑，无法恢复。如需继续请新建任务。",
    "unsafe_checkpoint": "没有可安全恢复的检查点。请先核对已有步骤和审批状态。",
})


def job_resume_block_reason(
    *,
    error_code: Any,
    attempt: int,
    checkpoint_safe: bool,
) -> str | None:
    """Canonical resume-block classification shared by JobStore and API summaries."""
    if error_code == "checkpoint_reference_requires_restart":
        return "checkpoint_reference_requires_restart"
    if error_code == "session_invalidated":
        return "session_invalidated"
    if error_code == "restored_execution_disabled":
        return "restored_execution_disabled"
    if error_code == "retention_redacted":
        return "retention_redacted"
    if (attempt or 0) >= 10:
        return "recovery_budget_exhausted"
    if not checkpoint_safe:
        return "unsafe_checkpoint"
    return None


# ── Runtime State + Affordance Evaluators (UX + DX + AX) ──────────────────────

def _action_dict(spec: TransitionSpec) -> dict[str, Any]:
    data: dict[str, Any] = {
        "action": spec.action,
        "actor": spec.actor,
        "label": spec.label,
    }
    if spec.endpoint is not None:
        data["endpoint"] = spec.endpoint
    if spec.preconditions:
        data["preconditions"] = list(spec.preconditions)
    return data


def describe_job_state(job: Mapping[str, Any] | None) -> dict[str, Any]:
    """Compute a secret-free state + affordance descriptor for a background job."""
    data = job if isinstance(job, Mapping) else {}
    raw_status = str(data.get("status") or "unknown")
    cancel_requested = bool(data.get("cancel_requested"))
    resumable = bool(data.get("resumable"))
    block_reason = data.get("resume_block_reason")
    if not block_reason and data.get("error_code") in _RESUME_BLOCK_MESSAGES:
        block_reason = data.get("error_code")

    spec = JOB_MACHINE.states.get(raw_status)
    if spec is None:
        return {
            "machine": "job",
            "state": raw_status,
            "effective_state": raw_status,
            "label": "任务与当前会话不匹配" if raw_status == "invalid" else "状态未知",
            "category": "uncertain",
            "is_terminal": True,
            "is_active": False,
            "requires_human_attention": True,
            "safe_to_retry": False,
            "allowed_actions": [],
            "blocked_actions": [],
            "next_step": "请先在高级工具中核对任务归属和已有步骤。",
        }

    effective_state = "cancelling" if (raw_status == "running" and cancel_requested) else raw_status
    label = "正在停止" if effective_state == "cancelling" else spec.label
    allowed: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []

    if raw_status in JOB_ACTIVE_STATES:
        if cancel_requested:
            blocked.append({
                "action": "cancel",
                "reason": "cancel_already_requested",
                "message": "停止请求已送达，正在等待当前步骤结束。",
            })
            next_step = "停止请求已送达；正在等待当前调用返回，期间不会启动后续操作。"
        else:
            allowed.append({
                "action": "cancel",
                "actor": "human",
                "label": "停止后续执行",
                "endpoint": "POST /jobs/{id}/cancel",
            })
            next_step = "正在等待后台执行；如需中断可点击停止后续执行。" if raw_status == "queued" else "后台正在执行；如需中断可停止后续操作。"
        blocked.append({
            "action": "resume",
            "reason": "job_active",
            "message": "任务仍在执行或排队中，不能恢复。",
        })
        safe_to_retry = False
        requires_attention = False
    elif raw_status == "succeeded":
        error_code = data.get("error_code")
        if error_code == "retention_redacted":
            next_step = "该历史已完成任务的数据已按保留策略脱敏清理，仅保留去重墓碑。"
        elif error_code == "restored_execution_disabled":
            next_step = "任务已完成并保存结果（来自备份恢复快照）。"
        elif cancel_requested:
            next_step = "停止请求到达时，本次结果已经完成并保存。"
        else:
            next_step = "任务已完成，可直接查看结果。"
        blocked.append({
            "action": "resume",
            "reason": "already_succeeded",
            "message": "任务已完成，不需要也不允许重复恢复。",
        })
        safe_to_retry = False
        requires_attention = False
    elif resumable:
        allowed.append({
            "action": "resume",
            "actor": "human",
            "label": "从保存的检查点继续",
            "endpoint": "POST /jobs/{id}/resume",
            "preconditions": ["checkpoint.safe=true", "attempt<10"],
        })
        next_step = "已保存安全检查点，可显式从检查点继续执行。"
        safe_to_retry = True
        requires_attention = True
    else:
        reason_code = str(block_reason or "unsafe_checkpoint")
        block_msg = _RESUME_BLOCK_MESSAGES.get(reason_code, _RESUME_BLOCK_MESSAGES["unsafe_checkpoint"])
        blocked.append({
            "action": "resume",
            "reason": reason_code,
            "message": block_msg,
        })
        next_step = block_msg
        safe_to_retry = False
        requires_attention = (
            spec.requires_human_attention
            and reason_code not in {"session_invalidated", "retention_redacted"}
        )

    return {
        "machine": "job",
        "state": raw_status,
        "effective_state": effective_state,
        "label": label,
        "category": spec.category,
        "is_terminal": spec.is_terminal,
        "is_active": spec.is_active,
        "requires_human_attention": requires_attention,
        "safe_to_retry": safe_to_retry,
        "allowed_actions": allowed,
        "blocked_actions": blocked,
        "next_step": next_step,
    }


def describe_approval_state(approval: Mapping[str, Any] | None) -> dict[str, Any]:
    """Compute a secret-free state + affordance descriptor for an approval record."""
    data = approval if isinstance(approval, Mapping) else {}
    raw_status = str(data.get("status") or "pending")
    if raw_status == "pending_approval":
        raw_status = "pending"
    spec = APPROVAL_MACHINE.states.get(raw_status)
    if spec is None:
        return {
            "machine": "approval",
            "state": raw_status,
            "effective_state": "unknown",
            "label": "状态未知（待核对）",
            "category": "uncertain",
            "is_terminal": False,
            "is_active": False,
            "requires_human_attention": True,
            "safe_to_retry": False,
            "allowed_actions": [],
            "blocked_actions": [
                {"action": "approve", "reason": "unknown_state", "message": "审批状态异常，禁止自动执行。"}
            ],
            "next_step": "请人工核对审批记录和外部邮箱草稿后再做决定。",
        }

    allowed: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []

    if raw_status == "pending":
        for t in APPROVAL_MACHINE.allowed_transitions_from("pending", actor="human"):
            allowed.append(_action_dict(t))
        next_step = "等待人工核对收件人、主题与正文后批准或拒绝；当前不会直接发送邮件。"
    elif raw_status in APPROVAL_UNCERTAIN_STATES:
        observed_result = data.get("result")
        observed_draft = isinstance(observed_result, Mapping) and bool(observed_result.get("draft_id"))
        for t in APPROVAL_MACHINE.allowed_transitions_from(raw_status, actor="human"):
            if observed_draft and t.action == "reconcile_not_executed":
                blocked.append({
                    "action": "reconcile_not_executed",
                    "reason": "draft_already_observed",
                    "message": "已观测到远端草稿 ID，不能核对为未执行；请核对为已找到草稿或仍无法确认。",
                })
                continue
            allowed.append(_action_dict(t))
        blocked.append({
            "action": "approve",
            "reason": "approval_uncertain_no_replay",
            "message": "远端执行结果尚未确认，禁止重放或再次批准。",
        })
        blocked.append({
            "action": "reject",
            "reason": "not_pending",
            "message": "该审批已进入执行/未知状态，不能直接拒绝，请通过人工核对结案。",
        })
        next_step = (
            "已记录到远端草稿 ID，请核对草稿并保存「已找到草稿」结论。"
            if observed_draft
            else "不要重复提交。请先在邮箱草稿中核对这一次操作的结果，再保存人工核对结论。"
        )
    elif raw_status == "approved":
        blocked.append({
            "action": "approve",
            "reason": "already_approved",
            "message": "该审批已完成，重复批准将幂等返回原结果，不会再次执行。",
        })
        blocked.append({
            "action": "reject",
            "reason": "already_approved",
            "message": "已批准执行的审批不能拒绝。",
        })
        next_step = "该审批已执行完成，无需重复操作。"
    else:
        reason = f"approval_{raw_status}"
        blocked.append({
            "action": "approve",
            "reason": reason,
            "message": f"该审批状态为「{spec.label}」，不能再批准执行。",
        })
        next_step = "原审批已结束且未产生外部发送；如仍需操作，请明确发起新的审批请求。"

    return {
        "machine": "approval",
        "state": raw_status,
        "effective_state": raw_status,
        "execution_state": str(data.get("execution_state") or APPROVAL_STATUS_TO_EXECUTION_STATE.get(raw_status, "unknown")),
        "label": spec.label,
        "category": spec.category,
        "is_terminal": spec.is_terminal,
        "is_active": spec.is_active,
        "requires_human_attention": spec.requires_human_attention,
        "safe_to_retry": bool(spec.safe_to_retry),
        "allowed_actions": allowed,
        "blocked_actions": blocked,
        "next_step": next_step,
    }


def describe_agent_run_state(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Compute a secret-free state + affordance descriptor for an agent/chat response."""
    data = metadata if isinstance(metadata, Mapping) else {}
    raw_status = str(data.get("status") or "success")
    completion_status = str(data.get("completion_status") or ("complete" if raw_status in AGENT_RUN_COMMITTABLE_STATES else "incomplete"))
    pending_approvals = data.get("pending_approval_ids") or []
    spec = AGENT_RUN_MACHINE.states.get(raw_status)

    if spec is None:
        return {
            "machine": "agent_run",
            "state": raw_status,
            "effective_state": raw_status,
            "label": raw_status,
            "category": "degraded",
            "is_terminal": True,
            "is_active": False,
            "requires_human_attention": True,
            "safe_to_retry": False,
            "committable_to_history": False,
            "allowed_actions": [],
            "blocked_actions": [],
            "next_step": "此结果尚未完整完成，请先核对已有结果。",
        }

    excluded_from_context = bool(data.get("exclude_from_model_context"))
    committable = (
        raw_status in AGENT_RUN_HISTORY_COMMITTABLE_STATES
        and completion_status == "complete"
        and not excluded_from_context
    )
    incomplete_success = raw_status == "success" and completion_status != "complete"
    effective_state = "incomplete" if incomplete_success else raw_status
    effective_spec = AGENT_RUN_MACHINE.states["incomplete"] if incomplete_success else spec
    safe_to_retry = bool(effective_spec.safe_to_retry) and not pending_approvals
    allowed: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []

    if raw_status == "approval_required" or pending_approvals:
        allowed.append({
            "action": "review_approval",
            "actor": "human",
            "label": "前往审批待办核对并批准或拒绝",
            "endpoint": "GET /agent/approvals?status=pending",
        })

    if raw_status == "unknown":
        blocked.append({
            "action": "retry",
            "reason": "uncertain_side_effect",
            "message": "存在未确认的外部工具执行结果，禁止自动重试。",
        })
        next_step = "工具操作结果尚未确认，请先核对审批或执行记录后再决定后续操作。"
    elif raw_status == "needs_review":
        next_step = (
            "回答中存在无效或版本冲突的引用，请先展开证据核对原文，并前往审批待办核对待审批草稿。"
            if pending_approvals
            else "回答中存在无效或版本冲突的引用，请展开证据核对原文后再采用。"
        )
    elif raw_status == "approval_required":
        next_step = "草稿请求待人工审批，请在审批待办中核对收件人与正文后再决定批准或拒绝。"
    elif incomplete_success or raw_status == "incomplete":
        next_step = (
            "回答受到输出长度或模型中断限制，且存在待人工审批的草稿请求，请核对已有内容并前往审批待办核对。"
            if pending_approvals
            else "回答受到输出长度或模型中断限制，请核对已有内容后再继续。"
        )
    elif raw_status == "success":
        next_step = (
            "回答已完成，且存在待人工审批的草稿请求，请前往审批待办核对。"
            if pending_approvals
            else "回答已完成。"
        )
    elif raw_status in {"max_steps_reached", "tool_budget_exceeded", "context_budget_exceeded"}:
        next_step = (
            "执行或上下文预算已达上限，且存在待人工审批的草稿请求；请先前往审批待办核对，再缩小范围继续。"
            if pending_approvals
            else "执行或上下文预算已达上限，请缩小问题范围或分批继续。"
        )
    elif raw_status == "timeout":
        next_step = (
            "任务已超时，且存在待人工审批的草稿请求；请先前往审批待办核对，切勿盲目重试。"
            if pending_approvals
            else "任务已超时；若涉及高风险工具，请先核对审批记录再决定是否重试。"
        )
    else:
        next_step = (
            "此结果尚未完整完成，且存在待人工审批的草稿请求；请先核对已有结果并前往审批待办核对，切勿盲目重试。"
            if pending_approvals
            else "此结果尚未完整完成，请先核对已有结果后再重试。"
        )

    return {
        "machine": "agent_run",
        "state": raw_status,
        "effective_state": effective_state,
        "label": effective_spec.label,
        "category": effective_spec.category,
        "is_terminal": effective_spec.is_terminal,
        "is_active": effective_spec.is_active,
        "requires_human_attention": effective_spec.requires_human_attention or bool(pending_approvals),
        "safe_to_retry": safe_to_retry,
        "committable_to_history": committable,
        "allowed_actions": allowed,
        "blocked_actions": blocked,
        "next_step": next_step,
    }


def describe_mail_schedule_state(schedule: Mapping[str, Any] | None) -> dict[str, Any]:
    """Compute a secret-free state + affordance descriptor for a mailbox auto-sync schedule."""
    data = schedule if isinstance(schedule, Mapping) else {}
    raw_state = str(data.get("state") or ("waiting" if data.get("enabled") else "disabled"))
    if raw_state in JOB_ACTIVE_STATES:
        raw_state = "active"
    enabled = bool(data.get("enabled"))
    worker_enabled = data.get("worker_enabled", True)
    spec = MAIL_SCHEDULE_MACHINE.states.get(raw_state) or MAIL_SCHEDULE_MACHINE.states["disabled"]

    effective_state = "worker_disabled" if (enabled and worker_enabled is False) else spec.name
    label = "后台同步服务未启用" if effective_state == "worker_disabled" else spec.label

    allowed: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []

    if effective_state == "worker_disabled":
        allowed.append({
            "action": "save_schedule",
            "actor": "human",
            "label": "修改并保存同步计划配置",
            "endpoint": "POST /mailboxes/{id}/schedule",
        })
        allowed.append({
            "action": "pause_schedule",
            "actor": "human",
            "label": "暂停自动同步",
            "endpoint": "POST /mailboxes/{id}/schedule",
        })
        blocked.append({
            "action": "dispatch_batch",
            "reason": "scheduler_worker_disabled",
            "message": "后台自动同步服务未启用，已保存的计划当前不会自动触发。",
        })
        next_step = "后台自动同步服务未启用；可启用 MAIL_SCHEDULER_ENABLED 后重启服务，或使用手动同步。"
        requires_attention = True
    elif spec.name == "blocked":
        allowed.append({
            "action": "save_schedule",
            "actor": "human",
            "label": "重新保存设置以恢复自动同步",
            "endpoint": "POST /mailboxes/{id}/schedule",
        })
        allowed.append({
            "action": "pause_schedule",
            "actor": "human",
            "label": "暂停自动同步",
            "endpoint": "POST /mailboxes/{id}/schedule",
        })
        next_step = "连续同步失败，自动同步已暂停。请检查网络与邮箱设置后重新保存以恢复。"
        requires_attention = True
    elif spec.name == "disabled":
        allowed.append({
            "action": "save_schedule",
            "actor": "human",
            "label": "开启自动同步",
            "endpoint": "POST /mailboxes/{id}/schedule",
        })
        next_step = "自动同步未开启，可按需手动同步或在设置中启用自动同步。"
        requires_attention = False
    elif spec.name == "active":
        allowed.append({
            "action": "pause_schedule",
            "actor": "human",
            "label": "暂停后续自动同步",
            "endpoint": "POST /mailboxes/{id}/schedule",
        })
        next_step = "当前同步批次正在执行，完成后会自动排定下次检查。"
        requires_attention = False
    else:
        allowed.append({
            "action": "pause_schedule",
            "actor": "human",
            "label": "暂停自动同步",
            "endpoint": "POST /mailboxes/{id}/schedule",
        })
        failures = int(data.get("failure_count") or 0)
        next_step = (
            "近期同步有失败，正在按退避间隔等待重试。"
            if failures > 0
            else "自动同步已启用，到达计划时间后将自动增量同步。"
        )
        requires_attention = failures > 0

    return {
        "machine": "mail_schedule",
        "state": spec.name,
        "effective_state": effective_state,
        "label": label,
        "category": "degraded" if effective_state == "worker_disabled" else spec.category,
        "is_terminal": False,
        "is_active": spec.is_active and effective_state != "worker_disabled",
        "requires_human_attention": requires_attention,
        "safe_to_retry": spec.name != "active",
        "allowed_actions": allowed,
        "blocked_actions": blocked,
        "next_step": next_step,
    }


def describe_mail_ai_index_state(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """Compute a secret-free state + affordance descriptor for mailbox AI indexing."""
    data = record if isinstance(record, Mapping) else {}
    raw_state = str(data.get("state") or ("not_started" if data.get("enabled") else "disabled"))
    spec = MAIL_AI_INDEX_MACHINE.states.get(raw_state) or MAIL_AI_INDEX_MACHINE.states["unavailable"]

    if spec.name == "ready":
        count = data.get("email_count", 0)
        next_step = f"AI 索引已更新 · {count} 封正文可参与问答"
    elif spec.name in MAIL_AI_INDEX_ATTENTION_STATES:
        next_step = "AI 索引尚未确认更新，问答可能使用上一版资料。请再次同步并检查报告。"
    elif spec.name == "running":
        next_step = "邮件已保存，正在更新 AI 索引；已有资料仍可查询。"
    elif spec.name == "disabled":
        next_step = "自动 AI 索引未开启。开启 MAIL_AI_INDEX_ENABLED 后重启服务并同步即可生效；关闭不会删除已有索引。"
    else:
        next_step = "已启用自动 AI 索引，等待首次同步完成。"

    allowed = (
        [{"action": "sync_mailbox", "actor": "human", "label": "立即同步以更新 AI 索引", "endpoint": "POST /mailboxes/{id}/sync"}]
        if spec.name in {"not_started", "needs_sync", "error", "unavailable"}
        else []
    )
    return {
        "machine": "mail_ai_index",
        "state": spec.name,
        "effective_state": spec.name,
        "label": spec.label,
        "category": spec.category,
        "is_terminal": spec.is_terminal,
        "is_active": spec.is_active,
        "requires_human_attention": spec.requires_human_attention,
        "safe_to_retry": bool(spec.safe_to_retry),
        "allowed_actions": allowed,
        "blocked_actions": [],
        "next_step": next_step,
    }


def describe_readiness_state(
    snapshot: Mapping[str, Any] | None,
    index_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a secret-free state + affordance descriptor for API process readiness."""
    data = snapshot if isinstance(snapshot, Mapping) else {}
    raw_status = str(data.get("status") or "cold")
    spec = READINESS_MACHINE.states.get(raw_status) or READINESS_MACHINE.states["cold"]
    idx = index_info if isinstance(index_info, Mapping) else None

    effective_state = spec.name
    label = spec.label
    requires_attention = spec.requires_human_attention
    allowed: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []

    if spec.name in {"cold", "failed"}:
        allowed.append({
            "action": "start_warmup",
            "actor": "human",
            "label": "在 API 中预热模型",
            "endpoint": "POST /warmup",
        })
        next_step = (
            "上次预热失败，请检查模型缓存与索引状态后重新触发 /warmup。"
            if spec.name == "failed"
            else "服务已启动但尚未预热，可调用 POST /warmup 完成组件预热。"
        )
    elif spec.name == "warming":
        blocked.append({
            "action": "start_warmup",
            "reason": "already_warming",
            "message": "预热已在进行中，无需重复触发。",
        })
        next_step = "正在加载本地模型并验证索引，请稍候轮询 /ready。"
    else:
        if idx is not None and idx.get("requires_rebuild"):
            effective_state = "index_rebuild_required"
            label = "索引需重建"
            requires_attention = True
            allowed.append({
                "action": "submit_index_job",
                "actor": "human",
                "label": "重建索引",
                "endpoint": "POST /jobs/index",
                "preconditions": ["replace=true"],
            })
            next_step = "模型已预热，但旧索引不兼容，需要显式重建索引。"
        elif idx is not None and idx.get("status") == "unavailable":
            effective_state = "index_unavailable"
            label = "索引不可读"
            requires_attention = True
            next_step = "模型已预热，但本地索引不可读，请检查存储目录后重试。"
        elif idx is not None and not idx.get("chunk_count", 0):
            effective_state = "index_empty"
            label = "索引为空"
            requires_attention = True
            allowed.append({
                "action": "submit_index_job",
                "actor": "human",
                "label": "索引邮件",
                "endpoint": "POST /jobs/index",
            })
            next_step = "组件已预热，但当前索引为空；请先导入并索引邮件。"
        else:
            next_step = "服务与索引均已就绪，可正常处理问答请求。"

    return {
        "machine": "readiness",
        "state": spec.name,
        "effective_state": effective_state,
        "label": label,
        "category": "degraded" if effective_state != spec.name else spec.category,
        "is_terminal": spec.is_terminal and effective_state == spec.name,
        "is_active": spec.is_active,
        "requires_human_attention": requires_attention,
        "safe_to_retry": bool(spec.safe_to_retry),
        "allowed_actions": allowed,
        "blocked_actions": blocked,
        "next_step": next_step,
    }


def describe_reranker_circuit_state(snapshot: Mapping[str, Any] | None) -> dict[str, Any]:
    """Compute a secret-free state + affordance descriptor for the reranker circuit breaker."""
    data = snapshot if isinstance(snapshot, Mapping) else {}
    raw_state = str(data.get("state") or "closed")
    spec = RERANKER_CIRCUIT_MACHINE.states.get(raw_state) or RERANKER_CIRCUIT_MACHINE.states["closed"]
    retry_after = float(data.get("retry_after_seconds") or 0.0)
    if spec.name == "open":
        next_step = (
            f"重排器已熔断降级，将在约 {retry_after:.1f} 秒后进入半开探测。"
            if retry_after > 0.0
            else "重排器已熔断降级，冷却期已结束，下次请求将进入半开探测。"
        )
    elif spec.name == "half_open":
        next_step = "重排器正在执行单请求恢复探测。"
    else:
        next_step = "重排器熔断器正常闭合。"
    return {
        "machine": "reranker_circuit",
        "state": spec.name,
        "effective_state": spec.name,
        "label": spec.label,
        "category": spec.category,
        "is_terminal": False,
        "is_active": spec.is_active,
        "requires_human_attention": spec.requires_human_attention,
        "safe_to_retry": bool(spec.safe_to_retry),
        "allowed_actions": [],
        "blocked_actions": [],
        "next_step": next_step,
    }


def describe_mail_search_index_state(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """Compute a secret-free state + affordance descriptor for the local FTS5 mail search index."""
    data = record if isinstance(record, Mapping) else {}
    raw_status = str(data.get("status") or "not_ready")
    spec = MAIL_SEARCH_INDEX_MACHINE.states.get(raw_status) or MAIL_SEARCH_INDEX_MACHINE.states["not_ready"]
    allowed: list[dict[str, Any]] = []
    if spec.name == "ready":
        indexed = data.get("indexed_count")
        next_step = (
            f"本地 FTS5 检索索引已就绪 · 已覆盖 {indexed} 封邮件。"
            if isinstance(indexed, int)
            else "本地 FTS5 检索索引已就绪。"
        )
    elif spec.name == "incomplete":
        missing = data.get("missing_count")
        next_step = (
            f"本地 FTS5 检索索引尚缺少 {missing} 封已解析邮件，请同步或重建本地搜索索引以补齐覆盖。"
            if isinstance(missing, int) and missing > 0
            else "本地 FTS5 检索索引覆盖不完整，请重新同步以补齐覆盖。"
        )
        allowed.append({
            "action": "sync_mailbox",
            "actor": "human",
            "label": "同步邮箱以更新本地搜索索引",
            "endpoint": "POST /mailboxes/{id}/sync",
        })
    else:
        next_step = "本地 FTS5 搜索索引尚未初始化或版本不匹配，检索不会退化为全库扫描；请打开或同步邮箱以完成初始化。"
        allowed.append({
            "action": "sync_mailbox",
            "actor": "human",
            "label": "同步邮箱以初始化本地搜索索引",
            "endpoint": "POST /mailboxes/{id}/sync",
        })
    return {
        "machine": "mail_search_index",
        "state": spec.name,
        "effective_state": spec.name,
        "label": spec.label,
        "category": spec.category,
        "is_terminal": spec.is_terminal,
        "is_active": spec.is_active,
        "requires_human_attention": spec.requires_human_attention,
        "safe_to_retry": bool(spec.safe_to_retry),
        "allowed_actions": allowed,
        "blocked_actions": [],
        "next_step": next_step,
    }


_EVALUATORS = MappingProxyType({
    "job": describe_job_state,
    "approval": describe_approval_state,
    "agent_run": describe_agent_run_state,
    "mail_schedule": describe_mail_schedule_state,
    "mail_ai_index": describe_mail_ai_index_state,
    "mail_search_index": describe_mail_search_index_state,
    "readiness": describe_readiness_state,
    "reranker_circuit": describe_reranker_circuit_state,
})


def describe_state(machine: str, record: Mapping[str, Any] | None) -> dict[str, Any]:
    """Dispatch to a specialized evaluator or generic machine spec projection."""
    evaluator = _EVALUATORS.get(machine)
    if evaluator is not None:
        return evaluator(record)
    spec_machine = STATE_MACHINES.get(machine)
    if spec_machine is None:
        raise KeyError(f"Unknown state machine: {machine!r}")
    data = record if isinstance(record, Mapping) else {}
    raw_state = str(data.get("status") or data.get("state") or "")
    state_spec = spec_machine.states.get(raw_state)
    if state_spec is None:
        return {
            "machine": machine,
            "state": raw_state,
            "effective_state": raw_state,
            "label": "未知状态",
            "category": "uncertain",
            "is_terminal": False,
            "is_active": False,
            "requires_human_attention": True,
            "safe_to_retry": False,
            "allowed_actions": [],
            "blocked_actions": [],
            "next_step": "未识别的状态值，请核对后端记录。",
        }
    return {
        "machine": machine,
        "state": state_spec.name,
        "effective_state": state_spec.name,
        "label": state_spec.label,
        "category": state_spec.category,
        "is_terminal": state_spec.is_terminal,
        "is_active": state_spec.is_active,
        "requires_human_attention": state_spec.requires_human_attention,
        "safe_to_retry": bool(state_spec.safe_to_retry) if state_spec.safe_to_retry is not None else False,
        "allowed_actions": [_action_dict(t) for t in spec_machine.allowed_transitions_from(state_spec.name)],
        "blocked_actions": [],
        "next_step": state_spec.description,
    }


def resolve_state_info(
    record: Mapping[str, Any] | None,
    evaluator,
    *,
    required_keys: tuple[str, ...] = ("label", "next_step"),
) -> dict[str, Any]:
    """Return a validated state_info dict from a payload, falling back to evaluator."""
    if isinstance(record, Mapping):
        embedded = record.get("state_info")
        if isinstance(embedded, Mapping) and all(isinstance(embedded.get(k), str) and embedded.get(k) for k in required_keys):
            embedded_state = embedded.get("state")
            raw_state = record.get("status") if "status" in record else record.get("state")
            if isinstance(embedded_state, str) and isinstance(raw_state, str) and raw_state:
                machine = embedded.get("machine")
                normalized_raw = (
                    "pending" if raw_state == "pending_approval" and machine == "approval"
                    else "active" if raw_state in JOB_ACTIVE_STATES and machine == "mail_schedule"
                    else raw_state
                )
                if normalized_raw != embedded_state:
                    return evaluator(record)
            return dict(embedded)
    return evaluator(record)


def compact_state_info(info: Mapping[str, Any]) -> dict[str, Any]:
    """Token-lean state summary for LLM tool outputs (preserves safety invariants)."""
    allowed = info.get("allowed_actions") or []
    action_names = [a["action"] for a in allowed if isinstance(a, Mapping) and a.get("action")]
    actors = sorted({str(a["actor"]) for a in allowed if isinstance(a, Mapping) and a.get("actor")})
    compact: dict[str, Any] = {
        "machine": info.get("machine"),
        "state": info.get("state"),
        "effective_state": info.get("effective_state"),
        "safe_to_retry": bool(info.get("safe_to_retry")),
        "requires_human_attention": bool(info.get("requires_human_attention")),
        "allowed_actions": action_names,
        "next_step": info.get("next_step", ""),
    }
    if actors:
        compact["allowed_actors"] = actors
    return compact


def catalog_dict(machine: str | None = None) -> dict[str, Any]:
    """Return a JSON-safe, secret-free catalog of registered application state machines."""
    if machine is not None:
        if machine in STATE_MACHINES:
            return STATE_MACHINES[machine].to_dict()
        if machine in EXPLICIT_STATE_MACHINES:
            return dict(EXPLICIT_STATE_MACHINES[machine])
        raise KeyError(f"Unknown state machine: {machine!r}")
    return {
        "schema_version": 1,
        "count": len(STATE_MACHINES),
        "machines": {name: spec.to_dict() for name, spec in STATE_MACHINES.items()},
        "explicit_workflows": {name: dict(info) for name, info in EXPLICIT_STATE_MACHINES.items()},
    }
