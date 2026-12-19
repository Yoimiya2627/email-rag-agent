"""FastAPI SSE streaming and persistent resume routes for LangGraph HITL agent."""
from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Iterator, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import AfterValidator, BaseModel, Field

import config.settings as cfg
from agents.approval_graph import (
    _TERMINAL_STATUSES,
    ApprovalGraphDeps,
    ApprovalGraphRuntime,
    build_approval_graph,
    is_approval_tool,
    is_pending_approval_handoff_gap,
    is_terminal_approval_replay_state,
    is_waiting_human_review,
    resolve_operation_key,
    resolve_session_id,
)
from agents.execution_scope import ExecutionScope, use_execution_scope
from agents.runtime import RunCancelled, RunContext, use_run_context
from api.security import Identity, require_identity
from models.schemas import QueryText

_runtime_build_lock = threading.Lock()
_runtime_lock = threading.Lock()
_runtime_cache: tuple[tuple[str, Any, int], ApprovalGraphRuntime] | None = None
_deps_override: ApprovalGraphDeps | None = None
_deps_version = 0
_active_streams_lock = threading.Lock()
_active_streams: set[tuple[threading.Event, threading.Thread]] = set()
_thread_locks_guard = threading.Lock()
_thread_locks: dict[str, list[Any]] = {}


def _nonblank_optional(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise ValueError("must contain non-whitespace text")
    return stripped


OptionalIdText = Annotated[Optional[str], Field(default=None, min_length=1, max_length=128), AfterValidator(_nonblank_optional)]


class GraphStreamRequest(BaseModel):
    query: QueryText
    thread_id: Optional[str] = Field(default=None, min_length=1, max_length=120, pattern=r"^[A-Za-z0-9._:-]+$")
    session_id: OptionalIdText = None
    operation_key: Optional[str] = Field(default=None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")


class GraphResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, max_length=120, pattern=r"^[A-Za-z0-9._:-]+$")
    decision: Literal["approve", "reject"]
    note: str = Field(default="", max_length=2000)


def _file_identity(path: Path):
    try:
        st = os.stat(path)
        return (st.st_dev, st.st_ino)
    except OSError:
        return None


def _is_thread_busy(thread_id: str) -> bool:
    with _thread_locks_guard:
        entry = _thread_locks.get(thread_id)
        return bool(entry is not None and entry[0].locked())


@contextmanager
def _thread_guard(thread_id: str, *, blocking: bool):
    with _thread_locks_guard:
        entry = _thread_locks.setdefault(thread_id, [threading.Lock(), 0])
        entry[1] += 1
        lock = entry[0]
    if not lock.acquire(blocking=blocking):
        with _thread_locks_guard:
            entry[1] -= 1
            if entry[1] <= 0 and _thread_locks.get(thread_id) is entry:
                _thread_locks.pop(thread_id, None)
        raise HTTPException(409, "Graph thread is currently busy")
    try:
        yield
    finally:
        lock.release()
        with _thread_locks_guard:
            entry[1] -= 1
            if entry[1] <= 0 and _thread_locks.get(thread_id) is entry:
                _thread_locks.pop(thread_id, None)


def stop_active_graph_streams(timeout: float = 5.0) -> None:
    """Signal active graph SSE workers to stop and wait up to timeout seconds."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    with _active_streams_lock:
        entries = list(_active_streams)
    for stop_ev, _ in entries:
        stop_ev.set()
    for _, worker in entries:
        if worker.is_alive():
            worker.join(timeout=max(0.0, deadline - time.monotonic()))


def close_graph_runtime(timeout: float = 5.0) -> None:
    """Drain active graph SSE workers and close the SQLite WAL checkpointer cleanly."""
    global _runtime_cache, _deps_version
    deadline = time.monotonic() + max(0.0, float(timeout))
    stop_active_graph_streams(timeout=max(0.0, deadline - time.monotonic()))
    with _runtime_lock:
        _deps_version += 1
        cached = _runtime_cache
        _runtime_cache = None
    if cached is not None:
        cached[1].close(defer_if_busy=True, wait_timeout=max(0.0, deadline - time.monotonic()))


def set_graph_deps(deps: ApprovalGraphDeps | None) -> None:
    """Inject explicit dependencies for the graph routes and reset the cached runtime."""
    global _deps_override, _deps_version, _runtime_cache
    deadline = time.monotonic() + 5.0
    with _runtime_lock:
        _deps_override = deps
        _deps_version += 1
        cached = _runtime_cache
        _runtime_cache = None
    stop_active_graph_streams(timeout=max(0.0, deadline - time.monotonic()))
    with _runtime_lock:
        _deps_version += 1
        rebuilt = _runtime_cache
        _runtime_cache = None
    if cached is not None:
        cached[1].close(defer_if_busy=True, wait_timeout=max(0.0, deadline - time.monotonic()))
    if rebuilt is not None and (cached is None or rebuilt[1] is not cached[1]):
        rebuilt[1].close(defer_if_busy=True, wait_timeout=max(0.0, deadline - time.monotonic()))


@contextmanager
def override_graph_deps(deps: ApprovalGraphDeps):
    """Scoped dependency injection helper (closes checkpointer cleanly on exit)."""
    with _runtime_lock:
        previous = _deps_override
    set_graph_deps(deps)
    try:
        yield
    finally:
        set_graph_deps(previous)


def _acquire_graph_runtime(*, borrow: bool, cancel_event: threading.Event | None = None) -> ApprovalGraphRuntime:
    global _runtime_cache
    if cancel_event is not None and cancel_event.is_set():
        raise RunCancelled("run cancelled")
    resolved = Path(cfg.GRAPH_CHECKPOINT_PATH).expanduser().resolve()
    ident = _file_identity(resolved)
    with _runtime_lock:
        if cancel_event is not None and cancel_event.is_set():
            raise RunCancelled("run cancelled")
        key = (str(resolved), ident, _deps_version)
        if _runtime_cache is not None and ident is not None and _runtime_cache[0] == key:
            rt = _runtime_cache[1]
            if borrow:
                if rt.try_borrow():
                    return rt
            elif not rt._closed and not rt._close_pending:
                return rt

    with _runtime_build_lock:
        if cancel_event is not None and cancel_event.is_set():
            raise RunCancelled("run cancelled")
        resolved = Path(cfg.GRAPH_CHECKPOINT_PATH).expanduser().resolve()
        ident = _file_identity(resolved)
        stale: ApprovalGraphRuntime | None = None
        with _runtime_lock:
            if cancel_event is not None and cancel_event.is_set():
                raise RunCancelled("run cancelled")
            version = _deps_version
            key = (str(resolved), ident, version)
            if _runtime_cache is not None and ident is not None and _runtime_cache[0] == key:
                rt = _runtime_cache[1]
                if borrow:
                    if rt.try_borrow():
                        return rt
                elif not rt._closed and not rt._close_pending:
                    return rt
            if _runtime_cache is not None:
                stale = _runtime_cache[1]
                _runtime_cache = None
            deps = _deps_override or ApprovalGraphDeps()
        if stale is not None:
            stale.close(defer_if_busy=True)
        if cancel_event is not None and cancel_event.is_set():
            raise RunCancelled("run cancelled")
        try:
            candidate = build_approval_graph(resolved, deps=deps)
        except ImportError:
            raise HTTPException(503, "Graph HITL mode requires langgraph and langgraph-checkpoint-sqlite") from None
        new_key = (str(resolved), _file_identity(resolved), version)
        discard: ApprovalGraphRuntime | None = None
        active: ApprovalGraphRuntime | None = None
        cancelled = False
        with _runtime_lock:
            if cancel_event is not None and cancel_event.is_set():
                discard = candidate
                cancelled = True
            elif _deps_version != version:
                discard = candidate
            else:
                if _runtime_cache is not None:
                    discard = _runtime_cache[1]
                if not borrow or candidate.try_borrow():
                    _runtime_cache = (new_key, candidate)
                    active = candidate
                else:
                    discard = candidate
        if discard is not None and discard is not active:
            discard.close(defer_if_busy=True)
        if cancelled:
            raise RunCancelled("run cancelled")
        if active is not None:
            return active
    raise HTTPException(503, "Graph runtime is reconfiguring; retry")


def get_graph_runtime() -> ApprovalGraphRuntime:
    return _acquire_graph_runtime(borrow=False)


@contextmanager
def _borrow_graph_runtime_ctx(cancel_event: threading.Event | None = None) -> Iterator[ApprovalGraphRuntime]:
    runtime = _acquire_graph_runtime(borrow=True, cancel_event=cancel_event)
    try:
        yield runtime
    finally:
        runtime.release()


def _effective_resolved_decision(values: dict[str, Any]) -> str | None:
    astatus = values.get("approval_status")
    if astatus == "approved":
        return "approve"
    if astatus == "rejected":
        return "reject"
    return None


def _validate_stream_thread(runtime: ApprovalGraphRuntime, thread_id: str, owner_id: str, *, check_busy: bool) -> None:
    if check_busy and _is_thread_busy(thread_id):
        raise HTTPException(409, "Graph thread is currently busy")
    existing = runtime.get_state(thread_id)
    existing_values = getattr(existing, "values", None) or {}
    if not existing_values:
        return
    if existing_values.get("owner_id") != owner_id:
        raise HTTPException(403, "Resource access denied")
    if is_waiting_human_review(existing) or is_pending_approval_handoff_gap(existing):
        raise HTTPException(409, "Thread is waiting for human approval; call /chat/graph/agent/resume")
    if getattr(existing, "next", ()):
        raise HTTPException(409, "Thread did not finish cleanly; start a new thread_id")
    if existing_values.get("status") == "approval_unknown":
        raise HTTPException(409, "Thread has an unknown approval outcome; reconcile before starting a new thread")
    if existing_values.get("status") not in _TERMINAL_STATUSES:
        raise HTTPException(409, "Thread did not finish cleanly; start a new thread_id")
    if existing_values.get("approval_id"):
        raise HTTPException(409, "Thread already completed an approval workflow; start a new thread_id")


def _extract_interrupt_payload(raw_interrupt: Any) -> dict[str, Any]:
    item = raw_interrupt[0] if isinstance(raw_interrupt, (list, tuple)) and raw_interrupt else raw_interrupt
    val = getattr(item, "value", item)
    return dict(val) if isinstance(val, dict) else {"value": val}


def _resume_payload(thread_id: str, values: dict[str, Any], *, idempotent_replay: bool) -> dict[str, Any]:
    return {
        "thread_id": thread_id, "status": values.get("status", "error"), "answer": values.get("final_answer", ""),
        "approval_id": values.get("approval_id"), "approval_decision": values.get("approval_decision"),
        "approval_status": values.get("approval_status"), "approval_result": values.get("approval_result"),
        "error_code": values.get("error_code"), "idempotent_replay": idempotent_replay,
    }


def _sse_frame(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@contextmanager
def _execution_contexts(runtime: ApprovalGraphRuntime, owner_id: str, session_id: str, thread_id: str,
                        operation_key: str, deadline: float, cancel_event: threading.Event | None = None):
    context = RunContext(owner_id=owner_id, session_id=session_id, run_id=thread_id, deadline=deadline,
                         context_char_limit=cfg.AGENT_CONTEXT_CHAR_LIMIT, cancel_event=cancel_event)
    scope = ExecutionScope(owner_id=owner_id, session_id=session_id, operation_key=operation_key,
                           approval_store_path=runtime.deps.approval_store_path or cfg.APPROVAL_STORE_PATH)
    with use_execution_scope(scope), use_run_context(context):
        yield


def graph_router(admission, safe_error) -> APIRouter:
    router = APIRouter(prefix="/chat/graph/agent")

    @router.post("/stream")
    async def chat_graph_agent_stream(request: GraphStreamRequest, identity: Identity = Depends(require_identity)):
        thread_id = request.thread_id or str(uuid.uuid4())
        operation_key = resolve_operation_key(thread_id, request.operation_key)
        session_id = resolve_session_id(thread_id, identity.owner_id, request.session_id, request.operation_key)

        def _preflight() -> None:
            with _borrow_graph_runtime_ctx() as rt:
                _validate_stream_thread(rt, thread_id, identity.owner_id, check_busy=True)

        try:
            await asyncio.to_thread(_preflight)
        except Exception as exc:
            raise safe_error(exc) from None

        stopped, events = threading.Event(), queue.Queue(maxsize=128)
        deadline = time.monotonic() + float(getattr(cfg, "AGENT_RUN_TIMEOUT", 120))
        stream_entry: list[Any] = [stopped, None]

        def emit(event_name: str, payload: dict[str, Any]) -> bool:
            while not stopped.is_set() and time.monotonic() < deadline:
                try:
                    events.put((event_name, payload), timeout=0.1)
                    return True
                except queue.Full:
                    pass
            stopped.set()
            return False

        def producer() -> None:
            interrupted: dict[str, Any] | None = None
            done_payload: dict[str, Any] | None = None
            try:
                if stopped.is_set():
                    return
                with _borrow_graph_runtime_ctx(cancel_event=stopped) as runtime, _thread_guard(thread_id, blocking=False), admission.slot(), _execution_contexts(
                    runtime, identity.owner_id, session_id, thread_id, operation_key, deadline, stopped,
                ):
                    _validate_stream_thread(runtime, thread_id, identity.owner_id, check_busy=False)
                    if stopped.is_set():
                        return
                    stream_iter = runtime.stream_start(
                        request.query, thread_id=thread_id, owner_id=identity.owner_id,
                        session_id=session_id, operation_key=operation_key,
                    )
                    approval_handoff = False
                    try:
                        for mode, chunk in stream_iter:
                            if mode == "custom" and isinstance(chunk, dict):
                                ev_type = str(chunk.get("type") or "")
                                if ev_type == "tool_end" and is_approval_tool(str(chunk.get("tool") or "")):
                                    approval_handoff = True
                                if not approval_handoff and stopped.is_set():
                                    return
                                if ev_type in {"token", "tool_start", "tool_end"}:
                                    if not stopped.is_set() and not emit(ev_type, {**chunk, "thread_id": thread_id}):
                                        if not approval_handoff:
                                            return
                            elif mode == "updates" and isinstance(chunk, dict):
                                if "prepare_approval" in chunk:
                                    approval_handoff = True
                                if not approval_handoff and stopped.is_set():
                                    return
                                if "__interrupt__" in chunk:
                                    interrupted = _extract_interrupt_payload(chunk["__interrupt__"])
                                    if not stopped.is_set():
                                        emit("approval_required", {**interrupted, "type": "approval_required", "thread_id": thread_id})
                            elif not approval_handoff and stopped.is_set():
                                return
                    finally:
                        close_iter = getattr(stream_iter, "close", None)
                        if callable(close_iter):
                            close_iter()
                    if interrupted is not None:
                        done_payload = {"type": "done", "thread_id": thread_id, "status": "approval_required",
                                        "interrupted": True, "approval_id": interrupted.get("approval_id"),
                                        "preview": interrupted.get("preview")}
                    else:
                        values = getattr(runtime.get_state(thread_id), "values", None) or {}
                        done_payload = {"type": "done", "thread_id": thread_id, "status": values.get("status", "completed"),
                                        "interrupted": False, "answer": values.get("final_answer", ""),
                                        "approval_id": values.get("approval_id"), "approval_status": values.get("approval_status"),
                                        "error_code": values.get("error_code"), "tool_history": values.get("tool_history") or []}
                if done_payload is not None and not stopped.is_set():
                    emit("done", done_payload)
            except RunCancelled:
                return
            except Exception as exc:
                if not stopped.is_set():
                    emit("error", {"type": "error", "thread_id": thread_id, "error": safe_error(exc).detail, "error_code": type(exc).__name__})
                    emit("done", {"type": "done", "thread_id": thread_id, "status": "error", "interrupted": False, "error_code": type(exc).__name__})
            finally:
                while not stopped.is_set() and time.monotonic() < deadline:
                    try:
                        events.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        pass
                with _active_streams_lock:
                    _active_streams.discard((stream_entry[0], stream_entry[1]))

        async def event_generator():
            worker = threading.Thread(target=producer, daemon=True, name="graph-agent-sse")
            stream_entry[1] = worker
            registered = (stopped, worker)
            with _active_streams_lock:
                _active_streams.add(registered)
            try:
                worker.start()
            except BaseException:
                with _active_streams_lock:
                    _active_streams.discard(registered)
                raise
            saw_done = False
            try:
                while time.monotonic() < deadline:
                    try:
                        item = await asyncio.to_thread(events.get, True, 0.2)
                    except queue.Empty:
                        if worker.is_alive():
                            continue
                        try:
                            item = events.get_nowait()
                        except queue.Empty:
                            break
                    if item is None:
                        return
                    if item[0] == "done":
                        saw_done = True
                    yield _sse_frame(item[0], item[1])
                if saw_done:
                    return
                timed_out = time.monotonic() >= deadline
                code = "timeout" if timed_out else "stream_interrupted"
                msg = "Stream timed out" if timed_out else "Stream interrupted"
                yield _sse_frame("error", {"type": "error", "thread_id": thread_id, "error": msg, "error_code": code})
                yield _sse_frame("done", {"type": "done", "thread_id": thread_id, "status": "error", "interrupted": False, "error_code": code})
            finally:
                stopped.set()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/resume")
    def chat_graph_agent_resume(request: GraphResumeRequest, identity: Identity = Depends(require_identity)):
        try:
            with _borrow_graph_runtime_ctx() as runtime, _thread_guard(request.thread_id, blocking=True):
                snap = runtime.get_state(request.thread_id)
                values = getattr(snap, "values", None) or {}
                if snap is None or (getattr(snap, "created_at", None) is None and not values):
                    raise HTTPException(404, "Graph thread not found")
                if values.get("owner_id") != identity.owner_id:
                    raise HTTPException(403, "Resource access denied")
                if not getattr(snap, "next", ()):
                    if is_terminal_approval_replay_state(snap):
                        prior = _effective_resolved_decision(values)
                        if prior and prior != request.decision:
                            raise HTTPException(409, f"Thread already resolved with decision '{prior}'")
                        return _resume_payload(request.thread_id, values, idempotent_replay=True)
                    if not is_pending_approval_handoff_gap(snap):
                        if not values.get("approval_id") and values.get("status") in _TERMINAL_STATUSES:
                            raise HTTPException(409, "Thread has no approval checkpoint to resume")
                        raise HTTPException(409, "Thread is in an incomplete non-resumable state")
                elif not is_waiting_human_review(snap) and not is_pending_approval_handoff_gap(snap):
                    raise HTTPException(409, "Thread is not waiting at a human approval checkpoint")

                deadline = time.monotonic() + float(getattr(cfg, "AGENT_RUN_TIMEOUT", 120))
                operation_key = resolve_operation_key(request.thread_id, values.get("operation_key"))
                explicit_op = None if operation_key == resolve_operation_key(request.thread_id, None) else operation_key
                session_id = resolve_session_id(request.thread_id, identity.owner_id, values.get("session_id"), explicit_op)
                with admission.slot(), _execution_contexts(
                    runtime, identity.owner_id, session_id, request.thread_id, operation_key, deadline,
                ):
                    if is_pending_approval_handoff_gap(snap):
                        snap = runtime.advance_pending_approval_handoff(request.thread_id)
                        if not is_waiting_human_review(snap):
                            raise HTTPException(409, "Thread is not waiting at a human approval checkpoint")
                    final_values = runtime.resume(request.thread_id, decision=request.decision, note=request.note)
                resolved = _effective_resolved_decision(final_values)
                if resolved and resolved != request.decision:
                    raise HTTPException(409, f"Approval was already {final_values.get('approval_status')}")
                return _resume_payload(request.thread_id, final_values, idempotent_replay=False)
        except Exception as exc:
            raise safe_error(exc) from None

    return router
