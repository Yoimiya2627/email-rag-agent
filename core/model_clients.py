"""Shared OpenAI client lifecycle and content-free per-run call accounting.

Prices are optional operator configuration, in one consistent currency per
million tokens. Estimates are conservative reservations, never billed usage.
Call ``close_model_clients`` only after stopping/waiting for active requests.
"""
from __future__ import annotations

import hashlib
import copy
import math
import re
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any
from collections.abc import Mapping
from urllib.parse import urlsplit

import httpx
from openai import APIStatusError, DefaultHttpxClient, OpenAI
from core.model_errors import provider_error_from_sdk
from core.model_outcomes import (
    _LeadingThinkFilter as _LeadingThinkFilter,
    strip_thinking_tags as strip_thinking_tags,
)

import config.settings as cfg
from core.context_budget import measure_context, model_profile


class ModelBudgetExceeded(RuntimeError):
    """A configured model budget prevents another provider request."""


_CLIENT_LOCK = threading.RLock()
_CLIENTS: dict[tuple, Any] = {}
_MANAGED = weakref.WeakValueDictionary()
_METER_LOCK = threading.RLock()
_STAGES = frozenset({"generate", "stream_generate", "intent", "write_reply", "summarize",
                     "analyze", "rewrite", "filter", "rerank", "graph_grade", "agent",
                     "agent_plan", "agent_finalize", "graph_generate", "session_summary", "context_compress", "context_candidates"})

_SSE_DONE_MARKERS = (b"data: [DONE]", b"data:[DONE]")
_SSE_TAIL_WINDOW = 32
_SSE_DRAIN_BYTE_LIMIT = 1024
_DEEPSEEK_V4_MODELS = frozenset({"deepseek-flash", "deepseek-v4-flash", "deepseek-v4-pro"})
_REASONING_MODEL_RE = re.compile(
    r"(reasoner|thinking|qwq|(?:^|[^a-z0-9])(?:r1|o1|o3)(?:$|[^a-z0-9]))",
    re.IGNORECASE,
)
_QWEN3_MODEL_RE = re.compile(
    r"(?:^|[^a-z0-9])qwen[-_]?3(?:$|[^0-9])",
    re.IGNORECASE,
)
_TRANSIENT_RETRY_STATUSES = frozenset({429, 502, 503, 504})


def _configured_api_key() -> str:
    return cfg.resolve_llm_setting(cfg, "LLM_API_KEY", "DEEPSEEK_API_KEY", strip=False)


def _configured_base_url() -> str:
    return cfg.resolve_llm_setting(cfg, "LLM_BASE_URL", "DEEPSEEK_BASE_URL", strip=True)


def _configured_model() -> str:
    return cfg.resolve_llm_setting(cfg, "LLM_MODEL", "DEEPSEEK_MODEL", strip=True)


def _configured_thinking_mode() -> str:
    return cfg.resolve_llm_setting(
        cfg, "LLM_THINKING_MODE", "DEEPSEEK_THINKING_MODE", "disabled", strip=True, lower=True
    )


class _SSEKeepAliveStream(httpx.SyncByteStream):
    """Drain trailing HTTP/1.1 chunked EOF after SSE ``[DONE]`` so sockets stay pooled."""

    def __init__(self, stream: httpx.SyncByteStream) -> None:
        self._stream = stream
        self._iter: Any = None
        self._tail = b""
        self._saw_done = False
        self._exhausted = False
        self._errored = False
        self._closed = False

    def __iter__(self):
        self._iter = iter(self._stream)
        try:
            for chunk in self._iter:
                if chunk and not self._saw_done:
                    window = self._tail + bytes(chunk)
                    if any(marker in window for marker in _SSE_DONE_MARKERS):
                        self._saw_done = True
                        self._tail = b""
                    else:
                        self._tail = window[-_SSE_TAIL_WINDOW:]
                yield chunk
        except Exception:
            self._errored = True
            raise
        self._exhausted = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if (self._iter is not None and not self._exhausted
                    and not self._errored and self._saw_done):
                drained = 0
                empty_reads = 0
                while drained < _SSE_DRAIN_BYTE_LIMIT:
                    try:
                        chunk = next(self._iter)
                    except StopIteration:
                        self._exhausted = True
                        break
                    except Exception:
                        break
                    if chunk:
                        drained += len(chunk)
                    else:
                        empty_reads += 1
                        if empty_reads > 16:
                            break
        finally:
            try:
                self._stream.close()
            finally:
                self._iter = None


class _KeepAliveHttpxClient(DefaultHttpxClient):
    """Preserve HTTP/1.1 keep-alive connections across OpenAI streaming SSE calls."""

    def send(
        self,
        request: httpx.Request,
        *args: Any,
        stream: bool = False,
        **kwargs: Any,
    ) -> httpx.Response:
        if stream:
            request.headers["accept-encoding"] = "identity"
        response = super().send(request, *args, stream=stream, **kwargs)
        if stream and isinstance(response.stream, httpx.SyncByteStream):
            content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            content_encoding = response.headers.get("content-encoding", "").strip().lower()
            if content_type == "text/event-stream" and content_encoding in ("", "identity"):
                response.stream = _SSEKeepAliveStream(response.stream)
        return response


def _pool_limits_config() -> tuple[int, int, float]:
    raw_max_conn = getattr(cfg, "LLM_MAX_CONNECTIONS", 32)
    if isinstance(raw_max_conn, bool) or not isinstance(raw_max_conn, int) or raw_max_conn < 1:
        max_connections = 32
    else:
        max_connections = raw_max_conn

    raw_max_keepalive = getattr(cfg, "LLM_MAX_KEEPALIVE_CONNECTIONS", 16)
    if (isinstance(raw_max_keepalive, bool) or not isinstance(raw_max_keepalive, int)
            or raw_max_keepalive < 0 or raw_max_keepalive > max_connections):
        max_keepalive_connections = min(16, max_connections)
    else:
        max_keepalive_connections = raw_max_keepalive

    raw_expiry = getattr(cfg, "LLM_KEEPALIVE_EXPIRY_SECONDS", 60.0)
    if (isinstance(raw_expiry, bool) or not isinstance(raw_expiry, (int, float))
            or not math.isfinite(raw_expiry) or raw_expiry < 0.0):
        keepalive_expiry = 60.0
    else:
        keepalive_expiry = float(raw_expiry)

    return (max_connections, max_keepalive_connections, keepalive_expiry)


def _is_official_deepseek_endpoint(base_url: Any) -> bool:
    try:
        url = urlsplit("" if base_url is None else str(base_url))
        return (
            url.scheme == "https"
            and url.hostname == "api.deepseek.com"
            and url.port in (None, 443)
            and not url.username
            and not url.password
            and not url.query
            and not url.fragment
            and url.path.rstrip("/") in ("", "/v1", "/beta")
        )
    except (TypeError, ValueError):
        return False


def _is_vllm_compatible_endpoint(base_url: Any) -> bool:
    raw = "" if base_url is None else str(base_url).strip()
    if not raw:
        return False
    try:
        url = urlsplit(raw)
        host = (url.hostname or "").strip().lower()
        if url.scheme not in {"http", "https"} or not host:
            return False
        if _is_official_deepseek_endpoint(raw):
            return False
        if host == "api.openai.com" or host.endswith(".openai.azure.com"):
            return False
        return True
    except (TypeError, ValueError):
        return False


def router_model() -> str:
    """Return optional lightweight router model, falling back to configured primary model."""
    return (getattr(cfg, "LLM_ROUTER_MODEL", "") or "").strip() or _configured_model()


def router_model_revision(model: str, stage: str) -> str | None:
    """Resolve model revision without leaking primary MODEL_REVISION to an independent router model."""
    if model == _configured_model():
        return getattr(cfg, "MODEL_REVISION", None)
    return model_profile(model, stage).get("revision")


def stage_max_tokens(
    stage: str,
    *,
    thinking_tokens: int = 1500,
    compact_tokens: int = 256,
    model: str | None = None,
    base_url: str | None = None,
) -> int:
    """Choose a thinking-safe max_tokens budget for lightweight structured stages."""
    primary_model = _configured_model()
    resolved_model = (model if model is not None else primary_model) or ""
    resolved_model = str(resolved_model).strip() or primary_model.strip()
    lower_model = resolved_model.lower()
    if _REASONING_MODEL_RE.search(lower_model):
        return thinking_tokens
    if _QWEN3_MODEL_RE.search(lower_model):
        resolved_base_url = _configured_base_url() if base_url is None else base_url
        if bool(getattr(cfg, "LLM_VLLM_DISABLE_THINKING", False)) and _is_vllm_compatible_endpoint(resolved_base_url):
            return compact_tokens
        return thinking_tokens
    if lower_model in _DEEPSEEK_V4_MODELS:
        resolved_base_url = _configured_base_url() if base_url is None else base_url
        mode = _configured_thinking_mode()
        if mode == "disabled" and _is_official_deepseek_endpoint(resolved_base_url):
            return compact_tokens
        return thinking_tokens
    return compact_tokens


def get_model_client(legacy=None, *, factory=None):
    """Singleflight construction keyed by SDK factory and connection settings.

    Caller-injected clients remain authoritative. A formerly managed client is
    refreshed on config changes; all modules sharing the same settings reuse it.
    At most eight configurations per SDK factory are retained until shutdown.
    """
    if factory is None:
        factory = OpenAI
    with _CLIENT_LOCK:
        if legacy is not None and _MANAGED.get(id(legacy)) is not legacy:
            return legacy
        api_key, base_url = _configured_api_key(), _configured_base_url()
        is_openai = factory is OpenAI
        pool = _pool_limits_config() if is_openai else None
        key = (factory, base_url, hashlib.sha256(api_key.encode()).digest(), pool)
        if key not in _CLIENTS:
            if sum(existing[0] is factory for existing in _CLIENTS) >= 8:
                raise RuntimeError("model client configuration capacity reached; restart after active requests finish")
            if is_openai:
                max_connections, max_keepalive_connections, keepalive_expiry = pool
                http_client = _KeepAliveHttpxClient(
                    limits=httpx.Limits(
                        max_connections=max_connections,
                        max_keepalive_connections=max_keepalive_connections,
                        keepalive_expiry=keepalive_expiry,
                    )
                )
                try:
                    client = factory(api_key=api_key, base_url=base_url, max_retries=0, http_client=http_client)
                except BaseException:
                    try:
                        http_client.close()
                    except Exception:
                        pass
                    raise
            else:
                client = factory(api_key=api_key, base_url=base_url, max_retries=0)
            _CLIENTS[key] = client
            try:
                _MANAGED[id(client)] = client
            except TypeError:
                # Non-weak-referenceable injected factories are test adapters.
                pass
        return _CLIENTS[key]


def close_model_clients():
    """Close owned clients at shutdown; never close injected client doubles."""
    with _CLIENT_LOCK:
        clients = list({id(client): client for client in _CLIENTS.values()}.values())
        _CLIENTS.clear()
        # Keep identities until their legacy references disappear: a stale
        # module reference must obtain a new client after shutdown/reinitializing.
        failed = False
        for client in clients:
            close = getattr(client, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    failed = True
        if failed:
            raise RuntimeError("one or more model clients could not close")


def _number(value, label, *, integer=False):
    if type(value) not in (int, float) or value < 0:
        raise ValueError(f"invalid {label}")
    if (type(value) is float and not math.isfinite(value)) or value > 2**63 - 1:
        raise ValueError(f"invalid {label}")
    if integer and type(value) is not int:
        raise ValueError(f"invalid {label}")
    return value


def _price(name):
    value = getattr(cfg, name, None)
    return None if value is None or value == "" else _number(float(value), name)


def _model_prices(model):
    prices = getattr(cfg, "MODEL_TOKEN_PRICES", {})
    if type(prices) is not dict:
        raise ValueError("model token prices must map model names to input/output prices")
    if model in prices:
        entry = prices[model]
        if type(entry) is not dict or set(entry) != {"input", "output"}:
            raise ValueError("model price entry requires input and output rates")
        return (_number(entry["input"], "model input price"),
                _number(entry["output"], "model output price"))
    if model == _configured_model():
        return _price("MODEL_INPUT_COST_PER_MILLION"), _price("MODEL_OUTPUT_COST_PER_MILLION")
    # A planner/reranker can use another model; never reuse its provider's
    # primary-model price silently for a differently priced model.
    return None, None


def _usage(response):
    usage = getattr(response, "usage", None)
    def read(name):
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        return value if type(value) is int and value >= 0 else None
    prompt, completion, total = read("prompt_tokens"), read("completion_tokens"), read("total_tokens")
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return {"input_tokens": prompt, "output_tokens": completion, "total_tokens": total}


def _cache_hit_tokens(response) -> int | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    direct = (
        usage.get("prompt_cache_hit_tokens")
        if isinstance(usage, Mapping)
        else getattr(usage, "prompt_cache_hit_tokens", None)
    )
    if type(direct) is int and direct >= 0:
        return direct
    details = (
        usage.get("prompt_tokens_details")
        if isinstance(usage, Mapping)
        else getattr(usage, "prompt_tokens_details", None)
    )
    if details is None:
        return None
    cached = (
        details.get("cached_tokens")
        if isinstance(details, Mapping)
        else getattr(details, "cached_tokens", None)
    )
    return cached if type(cached) is int and cached >= 0 else None


@dataclass
class ModelUsage:
    """One ledger shared by nested calls, with atomic budget reservations."""
    calls: list = field(default_factory=list)
    call_count: int = 0
    actual_total_tokens: int = 0
    actual_cost: float = 0.0
    unknown_usage_calls: int = 0
    unknown_cost_calls: int = 0
    unpriced_calls: int = 0
    budget_tokens: int = 0
    budget_cost: float = 0.0
    reserved_tokens: int = 0
    reserved_cost: float = 0.0
    lock: Any = field(default_factory=threading.RLock, repr=False)


def _meter(run):
    if run is None:
        return ModelUsage()
    with _METER_LOCK:
        if run.model_usage is None:
            run.model_usage = ModelUsage()
        return run.model_usage


def ensure_model_usage(run=None):
    """Initialize before constructing a nested RunContext; pass the same ledger."""
    from agents.runtime import current_run
    return _meter(run or current_run())


def model_metrics_snapshot(run=None):
    """Safe JSON data only; unknown provider usage/cost stays explicitly unknown."""
    from agents.runtime import current_run
    run = run or current_run()
    meter = _meter(run)
    with meter.lock:
        return {"call_count": meter.call_count, "actual_total_tokens": meter.actual_total_tokens,
                "actual_cost": meter.actual_cost, "unknown_usage_calls": meter.unknown_usage_calls,
                "unknown_cost_calls": meter.unknown_cost_calls,
                "unpriced_calls": meter.unpriced_calls,
                "budget_accounted_tokens": meter.budget_tokens,
                "budget_accounted_cost": meter.budget_cost,
                "reserved_tokens": meter.reserved_tokens, "reserved_cost": meter.reserved_cost,
                "calls": [dict(item) for item in meter.calls],
                "calls_truncated": meter.call_count > len(meter.calls)}


def restore_model_metrics(snapshot, run=None):
    """Restore a validated checkpoint only into a fresh ledger at a safe boundary.

    This validates representation, not ownership/authenticity. The caller must
    load its own trusted owner-bound checkpoint, never client-supplied counters.
    """
    from agents.runtime import current_run
    run = run or current_run()
    if run is None:
        raise ValueError("a run context is required to restore model accounting")
    integer_fields = ("call_count", "actual_total_tokens", "unknown_usage_calls", "unknown_cost_calls", "unpriced_calls",
                      "budget_accounted_tokens", "reserved_tokens")
    cost_fields = ("actual_cost", "budget_accounted_cost", "reserved_cost")
    expected = set(integer_fields + cost_fields + ("calls", "calls_truncated"))
    if type(snapshot) is not dict or set(snapshot) != expected:
        raise ValueError("invalid model accounting checkpoint fields")
    for name in integer_fields:
        _number(snapshot[name], name, integer=True)
        if snapshot[name] > 2**63 - 1:
            raise ValueError("model accounting integer exceeds storage range")
    for name in cost_fields:
        _number(snapshot[name], name)
    if snapshot["reserved_tokens"] or snapshot["reserved_cost"]:
        raise ValueError("cannot restore a model call in flight")
    calls = snapshot["calls"]
    if (type(calls) is not list or len(calls) != min(256, snapshot["call_count"])
            or type(snapshot["calls_truncated"]) is not bool
            or snapshot["calls_truncated"] != (snapshot["call_count"] > len(calls))
            or snapshot["unknown_usage_calls"] > snapshot["call_count"]
            or snapshot["unknown_cost_calls"] > snapshot["call_count"]
            or snapshot["unpriced_calls"] > snapshot["unknown_cost_calls"]
            or snapshot["budget_accounted_tokens"] < snapshot["actual_total_tokens"]
            or snapshot["budget_accounted_cost"] < snapshot["actual_cost"]):
        raise ValueError("inconsistent model accounting checkpoint")
    call_keys = {"stage", "duration_ms", "status", "input_tokens", "output_tokens", "total_tokens",
                 "actual_cost", "estimated_input_tokens", "reserved_output_tokens", "estimated_max_cost",
                 "token_estimation_method", "usage_source"}
    for item in calls:
        if type(item) is not dict or set(item) != call_keys:
            raise ValueError("invalid model call checkpoint fields")
        if (any(type(item[name]) is not str for name in ("stage", "status", "token_estimation_method", "usage_source"))
                or item["stage"] not in _STAGES | {"other"} or item["status"] not in {"complete", "closed", "error"}
                or item["token_estimation_method"] not in {"utf8_bytes_upper_bound", "injected_tokenizer", "validated_model_adapter"}
                or item["usage_source"] not in {"provider", "unavailable"}):
            raise ValueError("invalid model call checkpoint labels")
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            if item[name] is not None:
                _number(item[name], name, integer=True)
        for name in ("estimated_input_tokens", "reserved_output_tokens"):
            _number(item[name], name, integer=True)
        _number(item["duration_ms"], "duration_ms")
        for name in ("actual_cost", "estimated_max_cost"):
            if item[name] is not None:
                _number(item[name], name)
    if (snapshot["actual_total_tokens"] < sum(item["total_tokens"] or 0 for item in calls)
            or snapshot["actual_cost"] + 1e-12 < sum(item["actual_cost"] or 0 for item in calls)
            or snapshot["budget_accounted_tokens"] < sum(item["total_tokens"] if item["total_tokens"] is not None
                    else item["estimated_input_tokens"] + item["reserved_output_tokens"] for item in calls)
            or snapshot["budget_accounted_cost"] + 1e-12 < sum(item["actual_cost"] if item["actual_cost"] is not None
                    else item["estimated_max_cost"] or 0 for item in calls)):
        raise ValueError("model checkpoint totals omit recorded usage")
    meter = ModelUsage(calls=[dict(item) for item in calls], call_count=snapshot["call_count"],
                       actual_total_tokens=snapshot["actual_total_tokens"], actual_cost=snapshot["actual_cost"],
                       unknown_usage_calls=snapshot["unknown_usage_calls"], unknown_cost_calls=snapshot["unknown_cost_calls"],
                       unpriced_calls=snapshot["unpriced_calls"],
                       budget_tokens=snapshot["budget_accounted_tokens"], budget_cost=snapshot["budget_accounted_cost"])
    with _METER_LOCK:
        existing = run.model_usage
        if existing is not None:
            with existing.lock:
                if existing.call_count or existing.reserved_tokens or existing.reserved_cost:
                    raise ValueError("cannot replace an active or already used model ledger")
        run.model_usage = meter
    return meter


class _Call:
    def __init__(self, run, stage, kwargs):
        self.run, self.meter = run, _meter(run)
        self.stage = stage if stage in _STAGES else "other"
        self.started = time.monotonic()
        self.finished = False
        self.usage = {"input_tokens": None, "output_tokens": None, "total_tokens": None}
        self._provider_cache_hit_tokens: int | None = None
        estimate = measure_context(kwargs.get("messages", []), kwargs.get("tools"),
                                   token_counter=getattr(run, "token_counter", None), model=kwargs.get("model"),
                                   model_revision=model_profile(kwargs.get("model"), stage)["revision"], stage=stage)
        if run is not None:
            run.context_metrics.update(provider_input_tokens=None, input_estimate_error_tokens=None,
                                       provider_usage_available=False)
        self.input_estimate = estimate["estimated_input_tokens"]
        self.method = estimate["token_estimation_method"]
        self.output_reserve = kwargs.get("max_completion_tokens", kwargs.get("max_tokens", 0))
        _number(self.output_reserve, "output reservation", integer=True)
        self.tokens = self.input_estimate + self.output_reserve
        self.input_price, self.output_price = _model_prices(kwargs.get("model"))
        self.cost = self._cost(self.input_estimate, self.output_reserve)
        token_limit = getattr(run, "model_token_limit", None)
        cost_limit = getattr(run, "model_cost_limit", None)
        token_limit = _number(token_limit if token_limit is not None else getattr(cfg, "MODEL_RUN_TOKEN_LIMIT", 0), "run token limit", integer=True)
        cost_limit = _number(cost_limit if cost_limit is not None else getattr(cfg, "MODEL_RUN_COST_LIMIT", 0), "run cost limit")
        if (token_limit or cost_limit) and not self.output_reserve:
            raise ModelBudgetExceeded("a bounded output reservation is required for model budgets")
        with self.meter.lock:
            if token_limit and self.meter.budget_tokens + self.meter.reserved_tokens + self.tokens > token_limit:
                raise ModelBudgetExceeded("run model token budget exhausted")
            if cost_limit and self.cost is None:
                raise ModelBudgetExceeded("model cost budget requires configured input and output prices")
            if cost_limit and self.meter.unpriced_calls:
                raise ModelBudgetExceeded("previous run calls have no configured price; cost budget cannot be verified")
            if cost_limit and self.meter.budget_cost + self.meter.reserved_cost + self.cost > cost_limit:
                raise ModelBudgetExceeded("run model cost budget exhausted")
            self.meter.reserved_tokens += self.tokens
            self.meter.reserved_cost += self.cost or 0.0

    def _cost(self, prompt, completion):
        if self.input_price is None or self.output_price is None or prompt is None or completion is None:
            return None
        return _number((prompt * self.input_price + completion * self.output_price) / 1_000_000,
                       "model cost")

    def observe(self, response):
        usage = _usage(response)
        if any(value is not None for value in usage.values()):
            self.usage = usage
            if self.run is not None:
                actual = usage['input_tokens']
                self.run.context_metrics.update(provider_input_tokens=actual,
                    input_estimate_error_tokens=(actual-self.input_estimate if actual is not None else None),
                    provider_usage_available=actual is not None)
        cache_hits = _cache_hit_tokens(response)
        if cache_hits is not None:
            self._provider_cache_hit_tokens = cache_hits

    def finish(self, status):
        with self.meter.lock:
            if self.finished:
                return
            self.finished = True
            if self.run is not None and self._provider_cache_hit_tokens is not None:
                prev_total = self.run.context_metrics.get("provider_cache_hit_tokens_total", 0)
                if type(prev_total) is not int or prev_total < 0:
                    prev_total = 0
                self.run.context_metrics["provider_cache_hit_tokens"] = self._provider_cache_hit_tokens
                self.run.context_metrics["provider_cache_hit_tokens_total"] = (
                    prev_total + self._provider_cache_hit_tokens
                )
            actual_cost = self._cost(self.usage["input_tokens"], self.usage["output_tokens"])
            actual_tokens = self.usage["total_tokens"]
            self.meter.reserved_tokens -= self.tokens
            self.meter.reserved_cost = max(0.0, self.meter.reserved_cost - (self.cost or 0.0))
            self.meter.budget_tokens += actual_tokens if actual_tokens is not None else self.tokens
            self.meter.budget_cost += actual_cost if actual_cost is not None else self.cost or 0.0
            self.meter.actual_total_tokens += actual_tokens or 0
            self.meter.actual_cost += actual_cost or 0.0
            self.meter.unknown_usage_calls += int(actual_tokens is None)
            self.meter.unknown_cost_calls += int(actual_cost is None)
            self.meter.unpriced_calls += int(self.cost is None)
            self.meter.call_count += 1
            self.meter.calls.append({"stage": self.stage, "duration_ms": round((time.monotonic() - self.started) * 1000, 3),
                                     "status": status, **self.usage, "actual_cost": actual_cost,
                                     "estimated_input_tokens": self.input_estimate,
                                     "reserved_output_tokens": self.output_reserve,
                                     "estimated_max_cost": self.cost, "token_estimation_method": self.method,
                                     "usage_source": "provider" if actual_tokens is not None else "unavailable"})
            del self.meter.calls[:-256]


class _MeasuredStream:
    def __init__(self, stream, call):
        self.stream, self.call, self.iterator = stream, call, iter(stream)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            if self.call.run is not None:
                self.call.run.remaining(1)
            try:
                chunk = next(self.iterator)
            except Exception as exc:
                failure = provider_error_from_sdk(exc, stage=self.call.stage)
                if failure is not None:
                    raise failure from None
                raise
            self.call.observe(chunk)
            return chunk
        except StopIteration:
            self.call.finish("complete")
            raise
        except BaseException:
            self.call.finish("error")
            raise

    def close(self):
        try:
            close = getattr(self.stream, "close", None)
            if close is not None:
                try:
                    close()
                except Exception as exc:
                    failure = provider_error_from_sdk(exc, stage=self.call.stage)
                    if failure is not None:
                        raise failure from None
                    raise
        except BaseException:
            self.call.finish("error")
            raise
        finally:
            self.call.finish("closed")


def _apply_deepseek_thinking(client, kwargs):
    """Scope provider extensions to official DeepSeek V4 or configured vLLM/Qwen3."""
    extra = kwargs.get('extra_body')
    if extra is not None and not isinstance(extra, Mapping):
        return  # Preserve SDK-specific sentinels and its argument validation.
    model = extra.get('model', kwargs.get('model')) if extra is not None else kwargs.get('model')
    client_base_url = getattr(client, 'base_url', None)
    is_official_ds = _is_official_deepseek_endpoint(client_base_url)
    if model in _DEEPSEEK_V4_MODELS and is_official_ds:
        body = copy.deepcopy(dict(extra)) if extra is not None else {}
        if 'thinking' not in body:
            mode = _configured_thinking_mode()
            if mode not in {'enabled', 'disabled'}:
                raise ValueError('DEEPSEEK_THINKING_MODE must be enabled or disabled')
            body['thinking'] = {'type': mode}
        kwargs['extra_body'] = body
        return
    model_norm = str(model or '').strip().lower()
    if (
        bool(getattr(cfg, 'LLM_VLLM_DISABLE_THINKING', False))
        and model_norm not in _DEEPSEEK_V4_MODELS
        and _is_vllm_compatible_endpoint(client_base_url)
    ):
        body = copy.deepcopy(dict(extra)) if extra is not None else {}
        ct_kwargs = body.get('chat_template_kwargs')
        if ct_kwargs is None:
            body['chat_template_kwargs'] = {'enable_thinking': False}
        elif isinstance(ct_kwargs, Mapping) and 'enable_thinking' not in ct_kwargs:
            merged = dict(ct_kwargs)
            merged['enable_thinking'] = False
            body['chat_template_kwargs'] = merged
        kwargs['extra_body'] = body


def _is_transient_retryable_sdk_error(exc: BaseException) -> bool:
    return (
        isinstance(exc, APIStatusError)
        and type(getattr(exc, "status_code", None)) is int
        and exc.status_code in _TRANSIENT_RETRY_STATUSES
    )


def _retry_config() -> tuple[int, float, float]:
    raw_retries = getattr(cfg, "LLM_MAX_RETRIES", 2)
    if isinstance(raw_retries, bool) or not isinstance(raw_retries, int) or raw_retries < 0:
        max_retries = 2
    else:
        max_retries = min(raw_retries, 10)

    raw_base = getattr(cfg, "LLM_RETRY_BASE_DELAY", 0.25)
    if (
        isinstance(raw_base, bool)
        or not isinstance(raw_base, (int, float))
        or not math.isfinite(raw_base)
        or raw_base < 0.0
    ):
        base_delay = 0.25
    else:
        base_delay = float(raw_base)

    raw_max = getattr(cfg, "LLM_RETRY_MAX_DELAY", 4.0)
    if (
        isinstance(raw_max, bool)
        or not isinstance(raw_max, (int, float))
        or not math.isfinite(raw_max)
        or raw_max < base_delay
    ):
        max_delay = max(4.0, base_delay)
    else:
        max_delay = float(raw_max)

    return max_retries, base_delay, max_delay


def _wait_before_retry(delay: float, run: Any) -> None:
    """Sleep with exponential backoff while strictly guarding run=None, cancel_event=None, and deadline."""
    from agents.runtime import RunCancelled, RunDeadlineExceeded

    cancel_event = getattr(run, "cancel_event", None) if run is not None else None
    if cancel_event is not None and cancel_event.is_set():
        raise RunCancelled("run cancelled")

    wait_seconds = max(0.0, float(delay))
    deadline = getattr(run, "deadline", None) if run is not None else None
    if deadline is not None:
        left = deadline - time.monotonic()
        if left <= 0 or wait_seconds >= left:
            raise RunDeadlineExceeded("run deadline exceeded")

    if wait_seconds > 0:
        if cancel_event is not None and callable(getattr(cancel_event, "wait", None)):
            if cancel_event.wait(timeout=wait_seconds):
                raise RunCancelled("run cancelled")
        else:
            time.sleep(wait_seconds)

    if cancel_event is not None and cancel_event.is_set():
        raise RunCancelled("run cancelled")
    if deadline is not None and (deadline - time.monotonic()) <= 0:
        raise RunDeadlineExceeded("run deadline exceeded")


def create_completion(client, *, stage="other", evidence_refs=None, **kwargs):
    """Execute one logical provider request with bounded transient 429/502/503/504 backoff.

    Transport success does not assert a complete model answer; callers must
    retain the ModelText/finish_reason checks. Missing usage reserves the full
    requested output budget; it is not reported as actual provider consumption.
    """
    from agents.runtime import current_run
    _apply_deepseek_thinking(client, kwargs)
    run = current_run()
    requested_timeout = None
    if run is not None:
        raw_timeout = kwargs.get("timeout", cfg.LLM_TIMEOUT)
        requested_timeout = float(cfg.LLM_TIMEOUT if raw_timeout is None else raw_timeout)
        kwargs["timeout"] = run.remaining(requested_timeout)
    if kwargs.get("stream") and getattr(cfg, "MODEL_STREAM_INCLUDE_USAGE", True):
        kwargs.setdefault("stream_options", {"include_usage": True})
    # The last shared boundary validates the actual model output reservation,
    # including tools. Earlier selection never grants a larger call budget.
    from core.memory import fit_messages_to_budget
    output = kwargs.get("max_completion_tokens", kwargs.get("max_tokens", 0))
    kwargs["messages"] = fit_messages_to_budget(kwargs.get("messages", []), schemas=kwargs.get("tools"),
        model=kwargs.get("model"), model_revision=model_profile(kwargs.get("model"), stage)["revision"], stage=stage,
        max_output_tokens=output)[0]
    call = _Call(run, stage, kwargs)
    max_retries, base_delay, max_delay = _retry_config()
    try:
        response = None
        for attempt in range(max_retries + 1):
            if run is not None and requested_timeout is not None:
                kwargs["timeout"] = run.remaining(requested_timeout)
            try:
                response = client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                failure = provider_error_from_sdk(exc, stage=stage)
                if failure is not None:
                    raise failure from None
                if attempt < max_retries and _is_transient_retryable_sdk_error(exc):
                    delay = min(max_delay, base_delay * (2 ** attempt))
                    _wait_before_retry(delay, run)
                    continue
                raise
        if evidence_refs:
            from agents.runtime import record_generation_evidence
            record_generation_evidence(evidence_refs)
        if kwargs.get("stream"):
            return _MeasuredStream(response, call)
        call.observe(response)
        if run is not None:
            run.remaining(1)
        call.finish("complete")
        return response
    except BaseException:
        call.finish("error")
        raise
