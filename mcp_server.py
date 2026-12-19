"""MCP server exposing the Email RAG Agent tool layer.

This module is deliberately thin: tool metadata lives in
``agents.tool_registry`` and implementations remain in ``agents.tools``.  The
server registers those tools with FastMCP so external MCP hosts can discover
and call the same capabilities that `/chat/agent` currently uses locally.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import functools
import hashlib
import hmac
import inspect
import ipaddress
import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Callable
from urllib.parse import urlsplit

import anyio
from pydantic import Field

import config.settings as cfg
from agents.execution_scope import ExecutionScope, use_execution_scope
from agents.tool_policy import ToolPolicy
from agents.tool_registry import TOOL_REGISTRY, ToolSpec, tool_dispatch
from agents.tools import email_stats, get_email
from agents.mcp_adapter import IDEMPOTENCY_KEY_META, REFERENCE_CLOCK_META
from agents.runtime import RunContext, use_run_context, normalize_tool_result, tool_error

_AUDIT_LOCK = threading.Lock()
_WILDCARD_HOSTS = frozenset({"0.0.0.0", "::", "[::]", ""})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})


def _offload_sync(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Offload synchronous MCP tool/resource handlers to a worker thread with ContextVars."""
    sig = inspect.signature(fn, eval_str=True)
    annotations = {
        name: param.annotation
        for name, param in sig.parameters.items()
        if param.annotation is not inspect.Parameter.empty
    }
    if sig.return_annotation is not inspect.Signature.empty:
        annotations["return"] = sig.return_annotation

    @functools.wraps(fn)
    async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
        return await anyio.to_thread.run_sync(functools.partial(fn, *args, **kwargs))

    async_wrapper.__signature__ = sig
    async_wrapper.__annotations__ = annotations
    return async_wrapper


def _format_host_for_url(host: str) -> str:
    cleaned = host.strip()
    if ":" in cleaned and not (cleaned.startswith("[") and cleaned.endswith("]")):
        return f"[{cleaned}]"
    return cleaned


def _is_wildcard_host(host: str) -> bool:
    cleaned = host.strip().lower()
    if cleaned in _WILDCARD_HOSTS:
        return True
    unbracketed = cleaned[1:-1] if cleaned.startswith("[") and cleaned.endswith("]") else cleaned
    try:
        return ipaddress.ip_address(unbracketed).is_unspecified
    except ValueError:
        return False


def _public_mcp_urls() -> tuple[str, str]:
    """Resolve reachable (issuer_url, resource_server_url); never emit 0.0.0.0 or ::."""
    raw_public = (getattr(cfg, "MCP_PUBLIC_URL", "") or "").strip()
    if raw_public:
        parsed = urlsplit(raw_public)
        hostname = (parsed.hostname or "").strip().lower()
        try:
            port_num = parsed.port
        except ValueError as exc:
            raise ValueError("MCP_PUBLIC_URL must have a valid port number") from exc
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or not hostname
            or _is_wildcard_host(hostname)
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("MCP_PUBLIC_URL must be a reachable http(s) URL, not a wildcard bind address")
        host_fmt = _format_host_for_url(hostname)
        canonical_netloc = f"{host_fmt}:{port_num}" if port_num is not None else host_fmt
        clean_path = parsed.path.rstrip("/")
        origin = f"{parsed.scheme}://{canonical_netloc}"
        if clean_path.endswith("/mcp"):
            prefix = clean_path[:-4]
            issuer_url = f"{origin}{prefix}" if prefix else origin
            resource_url = f"{origin}{clean_path}"
        else:
            issuer_url = f"{origin}{clean_path}" if clean_path else origin
            resource_url = f"{issuer_url}/mcp"
        return issuer_url, resource_url

    host = str(getattr(cfg, "MCP_HOST", "127.0.0.1") or "").strip()
    port = int(getattr(cfg, "MCP_PORT", 8001))
    url_host = "127.0.0.1" if _is_wildcard_host(host) else _format_host_for_url(host.lower())
    base_url = f"http://{url_host}:{port}"
    return base_url, f"{base_url}/mcp"


def _transport_security_kwargs() -> dict[str, Any]:
    """Explicitly configure DNS rebinding protection, including when binding 0.0.0.0/::."""
    try:
        from mcp.server.transport_security import TransportSecuritySettings
    except ImportError:
        return {}

    allowed_hosts: list[str] = [
        "127.0.0.1:*",
        "localhost:*",
        "[::1]:*",
        "127.0.0.1",
        "localhost",
        "[::1]",
    ]
    allowed_origins: list[str] = [
        "http://127.0.0.1:*",
        "http://localhost:*",
        "http://[::1]:*",
        "http://127.0.0.1",
        "http://localhost",
        "http://[::1]",
    ]

    def _add_unique(items: list[str], value: str) -> None:
        if value and value not in items:
            items.append(value)

    issuer_url, _ = _public_mcp_urls()
    parsed = urlsplit(issuer_url)
    if parsed.hostname:
        host_fmt = _format_host_for_url(parsed.hostname.lower())
        _add_unique(allowed_hosts, parsed.netloc)
        _add_unique(allowed_hosts, host_fmt)
        _add_unique(allowed_hosts, f"{host_fmt}:*")
        _add_unique(allowed_origins, f"{parsed.scheme}://{parsed.netloc}")
        _add_unique(allowed_origins, f"{parsed.scheme}://{host_fmt}")
        _add_unique(allowed_origins, f"{parsed.scheme}://{host_fmt}:*")

    raw_host = str(getattr(cfg, "MCP_HOST", "127.0.0.1") or "").strip()
    port = int(getattr(cfg, "MCP_PORT", 8001))
    if raw_host and not _is_wildcard_host(raw_host):
        bind_fmt = _format_host_for_url(raw_host.lower())
        _add_unique(allowed_hosts, f"{bind_fmt}:{port}")
        _add_unique(allowed_hosts, bind_fmt)
        _add_unique(allowed_hosts, f"{bind_fmt}:*")
        _add_unique(allowed_origins, f"http://{bind_fmt}:{port}")
        _add_unique(allowed_origins, f"http://{bind_fmt}")
        _add_unique(allowed_origins, f"http://{bind_fmt}:*")

    for extra_host in getattr(cfg, "MCP_ALLOWED_HOSTS", ()) or ():
        if isinstance(extra_host, str) and extra_host.strip():
            _add_unique(allowed_hosts, extra_host.strip().lower())
    for extra_origin in getattr(cfg, "MCP_ALLOWED_ORIGINS", ()) or ():
        if isinstance(extra_origin, str) and extra_origin.strip():
            _add_unique(allowed_origins, extra_origin.strip().lower())

    return {
        "transport_security": TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        )
    }


def _server_audit(event: str, *, request_id: str, target: str, status: str,
                  started: float, run_id: str | None = None) -> None:
    """Server-boundary scalars only; do not copy tool arguments or mail text."""
    if not getattr(cfg, 'ENABLE_MCP_AUDIT', True):
        return
    owner = str(getattr(cfg, 'MCP_OWNER_ID', getattr(cfg, 'API_OWNER_ID', 'local')))
    row = {'event': event, 'boundary': 'server', 'request_id': request_id, 'run_id': run_id,
           'owner_ref': hashlib.sha256(owner.encode('utf-8')).hexdigest(),
           'target': target, 'status': status,
           'latency_ms': round((time.perf_counter() - started) * 1000, 2),
           'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    try:
        default = Path(cfg.MCP_AUDIT_LOG_PATH).with_name('mcp_server.jsonl')
        path = Path(getattr(cfg, 'MCP_SERVER_AUDIT_LOG_PATH', default))
        from agents.log_storage import append_jsonl
        append_jsonl(path,row,max_bytes=getattr(cfg,'LOG_MAX_BYTES',5_000_000),
                     backups=getattr(cfg,'LOG_BACKUP_COUNT',3))
    except (OSError, TypeError, ValueError):
        logging.getLogger(__name__).warning('MCP server audit write failed')


class StaticBearerTokenVerifier:
    """Minimal bearer-token verifier for local/portfolio MCP deployments."""

    def __init__(self, token: str, client_id: str = "email-rag-agent", resource_url: str | None = None):
        self.token = token
        self.client_id = client_id
        self.resource_url = resource_url

    async def verify_token(self, token: str):
        started, request_id = time.perf_counter(), str(uuid.uuid4())
        if not hmac.compare_digest(token.encode('utf-8'), self.token.encode('utf-8')):
            _server_audit('authentication', request_id=request_id, target='bearer', status='denied', started=started)
            return None
        from mcp.server.auth.provider import AccessToken

        resource = self.resource_url or _public_mcp_urls()[1]
        return AccessToken(
            token=token,
            client_id=self.client_id,
            scopes=["tools:read", "tools:call"],
            expires_at=int(time.time()) + 3600,
            resource=resource,
        )


def _auth_kwargs() -> dict[str, Any]:
    """Return FastMCP auth kwargs when bearer-token auth is configured."""
    if not str(cfg.MCP_AUTH_TOKEN or "").strip():
        return {}

    from mcp.server.auth.settings import AuthSettings

    issuer_url, resource_url = _public_mcp_urls()
    return {
        "token_verifier": StaticBearerTokenVerifier(cfg.MCP_AUTH_TOKEN, resource_url=resource_url),
        "auth": AuthSettings(
            issuer_url=issuer_url,
            resource_server_url=resource_url,
            required_scopes=["tools:read", "tools:call"],
        ),
    }


def _tool_decorator(server: Any, spec: ToolSpec) -> Callable:
    """Return a FastMCP tool decorator, with compatibility for older SDKs."""
    try:
        return server.tool(
            name=spec.name,
            description=spec.description,
            meta={REFERENCE_CLOCK_META: 1, IDEMPOTENCY_KEY_META: 1},
        )
    except TypeError:
        # Legacy SDKs do not advertise clock support; live calls stay compatible.
        try:
            return server.tool(name=spec.name, description=spec.description)
        except TypeError:
            return server.tool()


def register_tools(server: Any, policy: ToolPolicy | None = None) -> list[str]:
    """Register every local email-agent tool on a FastMCP-compatible server."""
    dispatch = tool_dispatch()
    visible_specs = (policy or ToolPolicy.from_settings()).visible_specs(TOOL_REGISTRY)
    registered = []
    for name, spec in visible_specs.items():
        fn = dispatch[name]
        wrapped = _trusted_tool(name, fn, context_provider=getattr(server, "get_context", None))
        _tool_decorator(server, spec)(_offload_sync(wrapped))
        registered.append(name)
    return registered


def _trusted_tool(name: str, function: Callable, *, context_provider=None) -> Callable:
    """This MCP server has one configured owner, not caller-selected tenants."""
    @functools.wraps(function)
    def execute(*args, **kwargs):
        from agents.tools import call_tool
        started, request_id = time.perf_counter(), str(uuid.uuid4())
        prepared_reference = None
        idempotency_key = None
        invalid_idempotency_key = False

        def _pre_exec_error(code: str, message: str, *, audit_status: str) -> dict[str, Any]:
            err = tool_error(code, message)
            if prepared_reference is not None:
                err["reference_clock"] = prepared_reference[1]
            err["server_request_id"] = request_id
            _server_audit("tool_call", request_id=request_id, target=name, status=audit_status, started=started)
            return err

        if context_provider is not None:
            try:
                sdk_context = context_provider()
                try:
                    request_context = sdk_context.request_context
                except ValueError:
                    # FastMCP's public direct-call API has no transport request.
                    # Only the SDK Context's explicit absence is a live call;
                    # arbitrary context-provider failures remain rejected.
                    from mcp.server.fastmcp import Context
                    if not isinstance(sdk_context, Context):
                        raise
                    request_context = None
                request_meta = request_context.meta if request_context is not None else None
                if request_meta is not None:
                    meta = request_meta if isinstance(request_meta, dict) else request_meta.model_dump(by_alias=True)
                    if REFERENCE_CLOCK_META in meta:
                        from core.run_reference import prepare_reference
                        prepared_reference = prepare_reference({"reference_clock": meta[REFERENCE_CLOCK_META]})
                    if IDEMPOTENCY_KEY_META in meta:
                        raw_idem = meta[IDEMPOTENCY_KEY_META]
                        if (
                            not isinstance(raw_idem, str)
                            or not raw_idem.strip()
                            or len(raw_idem.strip()) > 128
                            or "\n" in raw_idem
                            or "\r" in raw_idem
                        ):
                            invalid_idempotency_key = True
                        else:
                            idempotency_key = raw_idem.strip()
            except Exception:
                return _pre_exec_error(
                    "mcp_reference_clock_invalid",
                    "Invalid or unavailable reference clock context.",
                    audit_status="reference_clock_invalid",
                )
        if invalid_idempotency_key:
            return _pre_exec_error(
                "mcp_idempotency_key_invalid",
                "Invalid idempotency key context.",
                audit_status="idempotency_key_invalid",
            )
        try:
            arguments = dict(inspect.signature(function).bind(*args, **kwargs).arguments)
        except TypeError:
            return _pre_exec_error(
                "validation_error",
                "Invalid tool arguments.",
                audit_status="validation_error",
            )
        owner_id = getattr(cfg, "MCP_OWNER_ID", getattr(cfg, "API_OWNER_ID", "local"))
        context = RunContext(
            owner_id=owner_id,
            session_id="mcp",
            deadline=time.monotonic() + float(getattr(cfg, "AGENT_RUN_TIMEOUT", 120)),
            context_char_limit=int(getattr(cfg, "AGENT_CONTEXT_CHAR_LIMIT", 60000)),
        )
        scope_cm = (
            use_execution_scope(ExecutionScope(owner_id=owner_id, operation_key=idempotency_key))
            if idempotency_key is not None
            else nullcontext()
        )
        from core.run_reference import run_reference
        clock_scope = run_reference(prepared=prepared_reference) if prepared_reference is not None else nullcontext()
        with use_run_context(context), scope_cm, clock_scope:
            try:
                result = normalize_tool_result(call_tool(name, arguments))
            except BaseException:
                _server_audit('tool_call', request_id=request_id, target=name, status='error',
                              started=started, run_id=context.run_id)
                raise
            result["evidence_refs"] = [{"email_id": email, "chunk_id": chunk}
                                       for email, chunk in context.tool_evidence]
            # Sources are actual retrieval candidates, not model-verified citations.
            if context.tool_evidence and result["status"] == "success":
                result["candidate_sources"] = list(context.tool_evidence.values())
            if prepared_reference is not None:
                result['reference_clock'] = prepared_reference[1]
            result['server_request_id'] = request_id
            _server_audit('tool_call', request_id=request_id, target=name, status=result['status'],
                          started=started, run_id=context.run_id)
            return result
    # wraps() otherwise exposes the business function's list/str return type,
    # while this boundary always returns a result envelope. FastMCP validates
    # both signatures, including defaults, before and after execution.
    spec = TOOL_REGISTRY[name]
    signature = inspect.signature(function, eval_str=True)
    parameters = [parameter.replace(
        annotation=_parameter_annotation(spec.parameters["properties"][parameter.name]),
        default=(inspect.Parameter.empty if parameter.name in spec.parameters.get("required", [])
                 else parameter.default),
    ) for parameter in signature.parameters.values()]
    execute.__signature__ = signature.replace(parameters=parameters, return_annotation=dict[str, Any])
    execute.__annotations__ = {parameter.name: parameter.annotation for parameter in parameters}
    execute.__annotations__["return"] = dict[str, Any]
    return execute


def _parameter_annotation(schema: dict) -> Any:
    """Project registry constraints into the SDK's inferred input model."""
    kind = schema["type"]
    nullable = isinstance(kind, list) and "null" in kind
    if isinstance(kind, list):
        kind = next(item for item in kind if item != "null")
    annotation = {"string": str, "integer": int, "boolean": bool, "number": float}.get(kind)
    if kind == "array":
        annotation = list[_parameter_annotation(schema["items"])]
    constraints = {"strict": True}
    for source, target in (("minLength", "min_length"), ("maxLength", "max_length"),
                           ("minItems", "min_length"), ("maxItems", "max_length"),
                           ("minimum", "ge"), ("maximum", "le"), ("description", "description")):
        if source in schema:
            constraints[target] = schema[source]
    annotation = Annotated[annotation, Field(**constraints)]
    return annotation | None if nullable else annotation


def read_email_resource(email_id: str) -> str:
    """Return one full email as a JSON resource."""
    return _read_resource('email', lambda: get_email(email_id))


def read_email_corpus_stats_resource() -> str:
    """Return corpus-level email statistics as a JSON resource."""
    return _read_resource('corpus_stats', email_stats)


def _read_resource(target: str, read: Callable) -> str:
    started, request_id = time.perf_counter(), str(uuid.uuid4())
    status = 'error'
    try:
        result = json.dumps(read(), ensure_ascii=False)
        status = 'success'
        return result
    finally:
        _server_audit('resource_read', request_id=request_id, target=target, status=status, started=started)


def draft_reply_prompt(email_id: str = "", instruction: str = "") -> str:
    """Build a reusable prompt for drafting a reply to an email."""
    target = f"邮件 ID：{email_id}" if email_id else "请先根据用户描述定位目标邮件"
    requirement = instruction or "保持礼貌、简洁，并明确下一步行动"
    return f"请根据邮件内容起草一封中文回复。\n{target}\n回复要求：{requirement}"


def summarize_emails_prompt(query: str) -> str:
    """Build a reusable prompt for summarizing matching emails."""
    return (
        "请检索并总结与下列主题相关的邮件，输出：核心结论、关键事实、"
        f"涉及人员和待办事项。\n主题：{query}"
    )


def register_resources(server: Any) -> list[str]:
    """Register read-only MCP resources for email content and corpus stats."""
    resources = [
        ("email://{email_id}", read_email_resource),
        ("email-corpus://stats", read_email_corpus_stats_resource),
    ]
    for uri, fn in resources:
        server.resource(uri)(_offload_sync(fn))
    return [uri for uri, _ in resources]


def _prompt_decorator(server: Any, name: str, description: str) -> Callable:
    try:
        return server.prompt(name=name, description=description)
    except TypeError:
        return server.prompt()


def register_prompts(server: Any) -> list[str]:
    """Register reusable MCP prompt helpers."""
    prompts = [
        (
            "draft_reply_prompt",
            "生成一段用于起草邮件回复的提示词。",
            draft_reply_prompt,
        ),
        (
            "summarize_emails_prompt",
            "生成一段用于总结相关邮件的提示词。",
            summarize_emails_prompt,
        ),
    ]
    for name, description, fn in prompts:
        _prompt_decorator(server, name, description)(fn)
    return [name for name, _, _ in prompts]


def build_server(
    server_factory: Callable[..., Any] | None = None,
    policy: ToolPolicy | None = None,
) -> Any:
    """Build a FastMCP server and register the email tools.

    ``server_factory`` is injectable so tests can verify registration without
    requiring the MCP SDK or opening a transport.
    """
    host_norm = str(cfg.MCP_HOST or "").strip().lower()
    if not str(cfg.MCP_AUTH_TOKEN or "").strip() and host_norm not in _LOOPBACK_HOSTS:
        raise ValueError("MCP_AUTH_TOKEN is required when binding outside loopback")
    if server_factory is None:
        from mcp.server.fastmcp import FastMCP

        server_factory = FastMCP

    ts_kwargs = _transport_security_kwargs()
    try:
        factory_params = inspect.signature(server_factory).parameters
        if "transport_security" not in factory_params and not any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in factory_params.values()
        ):
            ts_kwargs = {}
    except (TypeError, ValueError):
        pass

    server = server_factory(
        "Email RAG Agent",
        json_response=True,
        host=cfg.MCP_HOST,
        port=cfg.MCP_PORT,
        **ts_kwargs,
        **_auth_kwargs(),
    )
    register_tools(server, policy=policy)
    register_resources(server)
    register_prompts(server)
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Email RAG Agent MCP server")
    parser.add_argument(
        "--transport",
        default="streamable-http",
        choices=["stdio", "streamable-http", "sse"],
        help="MCP transport to use",
    )
    args = parser.parse_args()

    server = build_server()
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
