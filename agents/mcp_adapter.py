"""Adapters between MCP tools and the existing agent loop.

The agent loop is synchronous today, so the live Streamable HTTP client runs
MCP SDK async calls inside a short-lived worker thread.  The default backend
remains local; MCP is only used when `AGENT_TOOL_BACKEND=mcp`.
"""
from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import contextvars
import copy
import json
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Any, Callable

import config.settings as cfg
from agents.runtime import (current_run, remaining_timeout, normalize_tool_result, tool_error, content_digest,
                            validate_schema, RunCancelled, RunDeadlineExceeded, ContextBudgetExceeded)
from agents.tool_policy import ToolPolicy
from agents.tool_registry import TOOL_REGISTRY
from agents.tracing import safe_event


# Transport metadata only: never added to model-facing tool arguments.
REFERENCE_CLOCK_META = "email-agent/reference-clock"
IDEMPOTENCY_KEY_META = "email-agent/idempotency-key"


def build_mcp_idempotency_key(operation_key: str, arguments: dict) -> str:
    """Build a deterministic cross-retry idempotency key from operation_key + args_digest.

    Never include run_id: a retry creates a new RunContext with a fresh run_id.
    """
    if (
        not isinstance(operation_key, str)
        or not operation_key.strip()
        or len(operation_key.strip()) > 128
        or "\n" in operation_key
        or "\r" in operation_key
    ):
        raise ValueError("operation_key must contain 1 to 128 characters without newlines")
    op = operation_key.strip()
    args_digest = content_digest(arguments)
    import hashlib
    digest = hashlib.sha256(f"{op}:{args_digest}".encode("utf-8")).hexdigest()
    return f"mcp:{digest}"


def _active_idempotency_key(arguments: dict) -> str | None:
    from agents.execution_scope import current_execution_scope
    scope = current_execution_scope()
    if scope is None or not scope.operation_key:
        return None
    return build_mcp_idempotency_key(scope.operation_key, arguments)


def _mark_pre_submit(exc: BaseException) -> BaseException:
    """Tag transport/setup failures raised strictly before sending a tools/call RPC."""
    try:
        setattr(exc, "_mcp_pre_submit", True)
    except Exception:
        pass
    return exc


class MCPReferenceClockError(RuntimeError):
    def __init__(self, code="mcp_reference_clock_unsupported"):
        self.error_code = code
        super().__init__("MCP server must support the requested reference clock contract; upgrade the server or use local tools.")


def _active_reference_clock():
    from core.pipeline import _clock_reference
    from core.run_reference import prepare_reference
    return prepare_reference()[1] if _clock_reference() is not None else None


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def mcp_tool_to_openai_schema(tool: Any) -> dict:
    """Convert an MCP tool description to an OpenAI-compatible tool schema."""
    name = _get_field(tool, "name")
    description = _get_field(tool, "description", default="") or ""
    input_schema = _get_field(
        tool,
        "inputSchema",
        "input_schema",
        default={"type": "object", "properties": {}},
    )
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": input_schema,
        },
    }


def normalize_mcp_result(result: Any) -> Any:
    """Return the model-facing payload from an MCP call result."""
    if _get_field(result, "isError", "is_error", default=False):
        return normalize_tool_result(None, protocol_error=True)
    if isinstance(result, dict):
        if result.get("_tool_result") == 1:
            return normalize_tool_result(result)

    structured = _get_field(result, "structuredContent", "structured_content")
    if structured is not None:
        return normalize_tool_result(structured)

    content = _get_field(result, "content", default=None)
    if content:
        texts = []
        for item in content:
            text = _get_field(item, "text", default=None)
            if text is not None:
                texts.append(text)
        if len(texts) == 1:
            try:
                return normalize_tool_result(json.loads(texts[0]))
            except json.JSONDecodeError:
                return normalize_tool_result(texts[0])
        if texts:
            return normalize_tool_result("\n".join(texts))

    return normalize_tool_result(result)


class LocalToolBackend:
    """Adapter for the existing in-process tool schema + dispatch path."""

    def __init__(
        self,
        schemas_provider: Callable[[], list[dict]],
        call_tool_fn: Callable[[str, dict], Any],
    ):
        self._schemas_provider = schemas_provider
        self._call_tool_fn = call_tool_fn

    def tool_schemas(self) -> list[dict]:
        return self._schemas_provider()

    def validate_reference_clock(self, contract: dict) -> None:
        # Local tools share the run ContextVar directly.
        return None

    def call_tool(self, name: str, arguments: dict) -> Any:
        return normalize_tool_result(self._call_tool_fn(name, arguments))


class MCPToolBackend:
    """Adapter for a synchronous MCP client facade."""

    def __init__(
        self,
        client: Any,
        schema_cache_seconds: int | None = None,
        audit_logger: "MCPAuditLogger | None" = None,
    ):
        self.client = client
        self.schema_cache_seconds = (
            cfg.MCP_TOOL_SCHEMA_CACHE_SECONDS
            if schema_cache_seconds is None
            else schema_cache_seconds
        )
        self.audit_logger = audit_logger or MCPAuditLogger.from_settings()
        self._schema_cache: list[dict] | None = None
        self._schema_cache_at = 0.0
        self._schema_cache_policy: tuple | None = None
        # Keyed by (owner_id, run_id, name, args_digest) so reusing this backend
        # across runs never leaks approval state across distinct runs.
        self._approval_results: dict[tuple[str, str, str, str], dict] = {}
        self._state_lock = threading.Lock()

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    def tool_schemas(self) -> list[dict]:
        now = time.monotonic()
        policy_key = (
            tuple(sorted(getattr(cfg, "MCP_ALLOWED_TOOLS", ()) or ())),
            bool(getattr(cfg, "MCP_READ_ONLY_MODE", False)),
        )
        with self._state_lock:
            if (
                self._schema_cache is not None
                and self._schema_cache_policy == policy_key
                and self.schema_cache_seconds > 0
                and now - self._schema_cache_at < self.schema_cache_seconds
            ):
                return self._schema_cache

        result = self.client.list_tools()
        tools = _get_field(result, "tools", default=result)
        visible = ToolPolicy.from_settings().visible_specs(TOOL_REGISTRY)
        schemas = [mcp_tool_to_openai_schema(tool) for tool in tools
                   if _get_field(tool, "name") in visible]
        with self._state_lock:
            self._schema_cache = schemas
            self._schema_cache_at = now
            self._schema_cache_policy = policy_key
        return schemas

    def refresh_tools(self) -> list[dict]:
        with self._state_lock:
            self._schema_cache = None
            self._schema_cache_at = 0.0
            self._schema_cache_policy = None
        return self.tool_schemas()

    def validate_reference_clock(self, contract: dict) -> None:
        # The production transport owns protocol negotiation. Injected local test
        # clients do not acquire capabilities through dynamic Mock attributes.
        if isinstance(self.client, StreamableHttpMCPClient):
            with self._state_lock:
                cached = self._schema_cache or []
            names = [item["function"]["name"] for item in cached]
            self.client.validate_reference_clock(contract, names)

    def call_tool(self, name: str, arguments: dict) -> Any:
        started = time.perf_counter()
        request_id = str(uuid.uuid4())
        submitted = False
        cache_key = None
        context = current_run()
        cache_hit = False
        try:
            visible = ToolPolicy.from_settings().visible_specs(TOOL_REGISTRY)
            if name not in visible:
                normalized = tool_error("tool_not_allowed", "Tool is not allowed by policy.")
            else:
                validate_schema(arguments, visible[name].parameters)
                owner = getattr(cfg, "MCP_OWNER_ID", getattr(cfg, "API_OWNER_ID", "local"))
                if context and context.owner_id != owner:
                    normalized = tool_error("owner_mismatch", "MCP owner does not match this run.")
                else:
                    if context and visible[name].requires_approval:
                        cache_key = (context.owner_id, context.run_id, name, content_digest(arguments))
                    cached = None
                    if cache_key is not None:
                        with self._state_lock:
                            if cache_key in self._approval_results:
                                cached = copy.deepcopy(self._approval_results[cache_key])
                    if cached is not None:
                        normalized = cached
                        cache_hit = True
                    else:
                        submitted = True
                        result = self.client.call_tool(name, arguments)
                        normalized = normalize_mcp_result(result)
                        if (
                            normalized["status"] == "error"
                            and visible[name].requires_approval
                            and (
                                normalized.get("isError") is True
                                or normalized.get("side_effect_state") not in (None, "none")
                            )
                        ):
                            normalized = tool_error(
                                "mcp_write_error",
                                "Check the remote operation before retrying.",
                                unknown=True,
                            )
                        if normalized["status"] != "error":
                            self._cache_approval_result(cache_key, normalized, context)
            self.audit_logger.record(
                event="tool_call",
                tool=name,
                status=normalized["status"],
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                request_id=request_id,
                cache_hit=cache_hit,
            )
            return normalized
        except (RunDeadlineExceeded, ContextBudgetExceeded, RunCancelled):
            raise
        except MCPReferenceClockError as exc:
            spec = TOOL_REGISTRY.get(name)
            post_submit_uncertain = (
                submitted
                and exc.error_code == "mcp_reference_clock_mismatch"
                and (spec is None or spec.risk_level != "low")
            )
            normalized = tool_error(exc.error_code, str(exc), unknown=post_submit_uncertain)
            # Echo validation happens after the remote operation. Preserve an
            # uncertain approval outcome so a repeat cannot submit it again.
            if normalized["status"] != "error":
                self._cache_approval_result(cache_key, normalized, context)
            self.audit_logger.record(
                event="tool_call", tool=name, status=normalized["status"],
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                request_id=request_id, error_type=type(exc).__name__,
            )
            return normalized
        except Exception as exc:
            spec = TOOL_REGISTRY.get(name)
            effectively_submitted = submitted and not bool(getattr(exc, "_mcp_pre_submit", False))
            validation = not effectively_submitted and isinstance(exc, (ValueError, TypeError))
            normalized = tool_error(
                "validation_error" if validation else "mcp_transport_error",
                "Invalid tool arguments."
                if validation
                else (
                    "MCP transport failed before submission."
                    if not effectively_submitted
                    else "MCP transport failed; operation outcome may be unknown."
                ),
                unknown=effectively_submitted and not validation and (spec is None or spec.risk_level != "low"),
            )
            if normalized["status"] != "error":
                self._cache_approval_result(cache_key, normalized, context)
            self.audit_logger.record(
                event="tool_call",
                tool=name,
                status=normalized["status"],
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                request_id=request_id,
                error_type=type(exc).__name__,
            )
            return normalized

    def _cache_approval_result(self, key, result: dict, context) -> None:
        if key is None or context is None:
            return
        capacity = max(1, min(context.max_tool_calls, 128))
        with self._state_lock:
            if key not in self._approval_results and len(self._approval_results) >= capacity:
                self._approval_results.pop(next(iter(self._approval_results)))
            self._approval_results[key] = copy.deepcopy(result)


class MCPAuditLogger:
    """Append-only JSONL audit logger for MCP tool calls."""

    def __init__(self, path: str | Path, enabled: bool = True):
        self.path = Path(path)
        self.enabled = enabled

    @classmethod
    def from_settings(cls) -> "MCPAuditLogger":
        from agents.execution_scope import current_execution_scope
        scope = current_execution_scope()
        if scope is not None and scope.evaluation:
            return cls(path=Path(scope.run_dir) / 'mcp-audit.jsonl', enabled=True)
        return cls(path=cfg.MCP_AUDIT_LOG_PATH, enabled=cfg.ENABLE_MCP_AUDIT)

    def record(self, **event: Any) -> None:
        if not self.enabled:
            return
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "event": "tool_call", **safe_event(event)}
        try:
            from agents.log_storage import append_jsonl
            append_jsonl(self.path,row,max_bytes=getattr(cfg,'LOG_MAX_BYTES',5_000_000),
                         backups=getattr(cfg,'LOG_BACKUP_COUNT',3))
        except (OSError, ValueError):
            # An audit failure must never turn a completed write into a retryable tool failure.
            import logging
            logging.getLogger(__name__).warning("MCP audit write failed")

    @staticmethod
    def load_events(
        path: str | Path | None = None,
        tool: str | None = None,
        status: str | None = None,
        limit: int = 100,
        max_bytes: int = 1_000_000,
    ) -> list[dict[str, Any]]:
        """Load MCP audit events, optionally filtering by tool and status."""
        audit_path = Path(path or cfg.MCP_AUDIT_LOG_PATH)
        from agents.log_storage import read_jsonl_tail
        return read_jsonl_tail(audit_path,limit=limit,max_bytes=max_bytes,
                                predicate=lambda row:(not tool or row.get('tool')==tool)
                                and (not status or row.get('status')==status))


class StreamableHttpMCPClient:
    """Synchronous facade over a persistent MCP SDK streamable HTTP session.

    Maintains one lazily-started background asyncio event loop and one pooled
    keep-alive ClientSession owned by a single task (satisfying anyio's task-
    affine cancel-scope contract), eliminating per-call thread spawns, event-
    loop creation, and repeated MCP initialize() handshakes.
    """

    def __init__(self, server_url: str, timeout: int | None = None):
        self.server_url = server_url
        self.timeout = timeout or cfg.LLM_TIMEOUT
        self._reference_capabilities = None
        self._loop_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._async_lock: asyncio.Lock | None = None
        self._session: Any = None
        self._session_config: Any = None
        self._session_task: asyncio.Task | None = None
        self._session_close_event: asyncio.Event | None = None
        ref = weakref.ref(self)
        atexit.register(self._atexit_close, ref)

    @staticmethod
    def _atexit_close(ref) -> None:
        client = ref()
        if client is not None:
            try:
                client.close()
            except BaseException:
                pass

    def validate_reference_clock(self, contract: dict, names: list[str]) -> None:
        from core.run_reference import prepare_reference
        try:
            prepare_reference({"reference_clock": contract})
        except (ValueError, RuntimeError, TypeError):
            raise MCPReferenceClockError("mcp_reference_clock_invalid") from None
        capabilities = self._reference_capabilities
        if capabilities is None or any(capabilities.get(name) != 1 for name in names):
            raise MCPReferenceClockError()

    def headers(self) -> dict[str, str]:
        headers = {"X-Email-Agent-Client": "email-rag-agent"}
        if cfg.MCP_AUTH_TOKEN:
            headers["Authorization"] = f"Bearer {cfg.MCP_AUTH_TOKEN}"
        return headers

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._loop_lock:
            if (
                self._loop is not None
                and not self._loop.is_closed()
                and self._thread is not None
                and self._thread.is_alive()
            ):
                return self._loop
            loop = asyncio.new_event_loop()
            started = threading.Event()

            def run_loop() -> None:
                asyncio.set_event_loop(loop)
                started.set()
                try:
                    loop.run_forever()
                finally:
                    pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                    for task in pending:
                        task.cancel()
                    if pending:
                        try:
                            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                        except BaseException:
                            pass
                    loop.close()

            thread = threading.Thread(target=run_loop, daemon=True, name="mcp-client-loop")
            thread.start()
            started.wait(5.0)
            self._loop = loop
            self._thread = thread
            self._async_lock = None
            return loop

    def _get_async_lock(self) -> asyncio.Lock:
        if self._async_lock is None:
            self._async_lock = asyncio.Lock()
        return self._async_lock

    def _run(
        self,
        coro_factory: Callable[[], Any],
        *,
        submit_state: dict[str, bool] | None = None,
    ) -> Any:
        try:
            timeout = remaining_timeout(self.timeout)
            inherited = contextvars.copy_context()
            loop = self._ensure_loop()
        except BaseException as exc:
            _mark_pre_submit(exc)
            raise
        done: concurrent.futures.Future = concurrent.futures.Future()
        task_holder: dict[str, asyncio.Task] = {}

        def schedule() -> None:
            if done.cancelled():
                return

            async def run_bounded():
                return await asyncio.wait_for(coro_factory(), timeout=timeout)

            try:
                task = loop.create_task(run_bounded(), context=inherited)
            except TypeError:
                task = inherited.run(loop.create_task, run_bounded())
            task_holder["task"] = task

            def on_done(finished: asyncio.Task) -> None:
                if done.done():
                    return
                if finished.cancelled():
                    done.set_exception(asyncio.CancelledError())
                else:
                    exc = finished.exception()
                    if exc is not None:
                        done.set_exception(exc)
                    else:
                        done.set_result(finished.result())

            task.add_done_callback(on_done)

        try:
            loop.call_soon_threadsafe(schedule)
        except RuntimeError:
            raise _mark_pre_submit(TimeoutError("MCP event loop is unavailable; operation was not submitted")) from None

        try:
            return done.result(timeout=timeout + 0.05)
        except concurrent.futures.TimeoutError:
            # Snapshot rpc_sent and cancel atomically on the event-loop thread;
            # default fail-closed (was_sent=True) if the loop cannot acknowledge.
            was_sent = True
            cancel_ack: concurrent.futures.Future = concurrent.futures.Future()

            def _cancel_on_loop() -> None:
                sent = submit_state is None or bool(submit_state.get("rpc_sent"))
                task = task_holder.get("task")
                if task is not None and not task.done():
                    task.cancel()
                if not cancel_ack.done():
                    cancel_ack.set_result(sent)

            try:
                loop.call_soon_threadsafe(_cancel_on_loop)
                was_sent = bool(cancel_ack.result(timeout=0.2))
            except BaseException:
                was_sent = True
            if not was_sent:
                raise _mark_pre_submit(
                    TimeoutError("MCP wait timed out before submission")
                ) from None
            raise TimeoutError("MCP wait timed out; remote outcome is unknown") from None
        except (asyncio.CancelledError, asyncio.TimeoutError):
            was_sent = submit_state is None or bool(submit_state.get("rpc_sent"))
            if not was_sent:
                raise _mark_pre_submit(
                    TimeoutError("MCP request timed out before submission")
                ) from None
            raise TimeoutError("MCP request cancelled; remote outcome is unknown") from None

    async def _close_session_async(self) -> None:
        close_event = self._session_close_event
        task = self._session_task
        self._session = None
        self._session_config = None
        self._session_close_event = None
        self._session_task = None
        if close_event is not None:
            close_event.set()
        if task is not None:
            if not task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
                except BaseException:
                    task.cancel()
                    try:
                        await task
                    except BaseException:
                        pass
            else:
                try:
                    task.exception()
                except BaseException:
                    pass

    async def _ensure_session_async(self) -> tuple[Any, bool]:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        headers = self.headers()
        config = (
            self.server_url,
            tuple(sorted(headers.items())),
            streamablehttp_client,
            ClientSession,
        )
        if (
            self._session is not None
            and self._session_config == config
            and self._session_task is not None
            and not self._session_task.done()
        ):
            return self._session, True

        await self._close_session_async()

        loop = asyncio.get_running_loop()
        ready: asyncio.Future = loop.create_future()
        close_event = asyncio.Event()
        connect_timeout = remaining_timeout(self.timeout)

        async def owner_task() -> None:
            try:
                async with streamablehttp_client(
                    self.server_url,
                    headers=headers,
                    timeout=connect_timeout,
                ) as (read_stream, write_stream, _):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        if not ready.done():
                            ready.set_result(session)
                        await close_event.wait()
            except BaseException as exc:
                if not ready.done():
                    ready.set_exception(exc)

        task = loop.create_task(owner_task())
        try:
            session = await ready
        except BaseException:
            close_event.set()
            if not task.done():
                task.cancel()
            try:
                await task
            except BaseException:
                pass
            raise
        self._session = session
        self._session_config = config
        self._session_task = task
        self._session_close_event = close_event
        return session, False

    async def _list_tools_async(self) -> Any:
        async with self._get_async_lock():
            result = None
            for attempt in range(2):
                session, reused = await self._ensure_session_async()
                try:
                    result = await session.list_tools()
                    break
                except (asyncio.CancelledError, asyncio.TimeoutError, RunDeadlineExceeded, ContextBudgetExceeded):
                    await self._close_session_async()
                    raise
                except Exception:
                    await self._close_session_async()
                    if not reused or attempt == 1:
                        raise
            capabilities = {}
            for tool in result.tools:
                meta = _get_field(tool, "meta", "_meta", default=None)
                version = meta.get(REFERENCE_CLOCK_META) if isinstance(meta, dict) else None
                capabilities[tool.name] = version if type(version) is int else None
            self._reference_capabilities = capabilities
            return result

    async def _call_tool_async(
        self,
        name: str,
        arguments: dict,
        *,
        submit_state: dict[str, bool] | None = None,
    ) -> Any:
        try:
            contract = _active_reference_clock()
            if contract is not None:
                if self._reference_capabilities is None:
                    await self._list_tools_async()
                self.validate_reference_clock(contract, [name])
            idempotency_key = _active_idempotency_key(arguments)
            meta_payload: dict[str, Any] = {}
            if contract is not None:
                meta_payload[REFERENCE_CLOCK_META] = contract
            if idempotency_key is not None:
                meta_payload[IDEMPOTENCY_KEY_META] = idempotency_key
            lock = self._get_async_lock()
            await lock.acquire()
        except BaseException as exc:
            _mark_pre_submit(exc)
            raise
        try:
            try:
                session, _reused = await self._ensure_session_async()
                kwargs = {"meta": meta_payload} if meta_payload else {}
            except BaseException as exc:
                _mark_pre_submit(exc)
                raise
            if submit_state is not None:
                submit_state["rpc_sent"] = True
            try:
                result = await session.call_tool(name, arguments=arguments, **kwargs)
            except BaseException:
                # Never silently retry a submitted tool call; drop the broken
                # session so the next caller reconnects cleanly.
                await self._close_session_async()
                raise
        finally:
            lock.release()
        if contract is not None:
            from core.run_reference import prepare_reference
            payload = normalize_mcp_result(result)
            pre_exec_meta_rejection = (
                isinstance(payload, dict)
                and payload.get("status") == "error"
                and payload.get("side_effect_state") == "none"
                and not payload.get("isError")
                and payload.get("error_code") in {
                    "mcp_reference_clock_invalid",
                    "mcp_idempotency_key_invalid",
                    "validation_error",
                }
                and "reference_clock" not in payload
            )
            if not pre_exec_meta_rejection:
                echoed = payload.get("reference_clock") if isinstance(payload, dict) else None
                try:
                    canonical = prepare_reference({"reference_clock": echoed})[1]
                except (ValueError, RuntimeError, TypeError):
                    raise MCPReferenceClockError("mcp_reference_clock_mismatch") from None
                if canonical != contract:
                    raise MCPReferenceClockError("mcp_reference_clock_mismatch")
        return result

    def list_tools(self) -> Any:
        return self._run(self._list_tools_async)

    def call_tool(self, name: str, arguments: dict) -> Any:
        submit_state = {"rpc_sent": False}
        return self._run(
            lambda: self._call_tool_async(name, arguments, submit_state=submit_state),
            submit_state=submit_state,
        )

    def close(self) -> None:
        with self._loop_lock:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None
            self._async_lock = None
        if loop is not None and not loop.is_closed():
            try:
                fut = asyncio.run_coroutine_threadsafe(self._close_session_async(), loop)
                fut.result(timeout=2.0)
            except BaseException:
                pass
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)


def create_mcp_backend_from_settings() -> MCPToolBackend:
    return MCPToolBackend(StreamableHttpMCPClient(cfg.MCP_SERVER_URL))
