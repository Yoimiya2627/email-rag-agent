"""Phase 3 offline tests for LLM transport keep-alive, pool config, router helpers,
provider prompt-cache telemetry, filter sanitization, provenance sync, and Py3.10 AST.
"""
from __future__ import annotations

import ast
from collections import deque
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import httpcore
import httpx
from openai import DefaultHttpxClient, OpenAI
import pytest

import config.settings as cfg
from agents.eval_contract import SAFE_CONFIG_FIELDS, effective_config
from agents.runtime import RunContext, use_run_context
from core.filters import LABEL_REQUEST_RE, sanitize_extracted_filters
import core.model_clients as mc
from core.model_clients import (
    _KeepAliveHttpxClient,
    _SSEKeepAliveStream,
    close_model_clients,
    create_completion,
    get_model_client,
    model_metrics_snapshot,
    restore_model_metrics,
    router_model,
    router_model_revision,
    stage_max_tokens,
)
from scripts import evaluate_context_recall as recall_mod
from scripts import paired_acceptance as paired_mod

ROOT = Path(__file__).resolve().parents[1]

PHASE3_SETTINGS = (
    "ENABLE_UNIFIED_QUERY_PLANNER",
    "ENABLE_FUSED_REWRITE_FILTER",
    "LLM_ROUTER_MODEL",
    "LLM_KEEPALIVE_EXPIRY_SECONDS",
    "LLM_MAX_CONNECTIONS",
    "LLM_MAX_KEEPALIVE_CONNECTIONS",
)


@pytest.fixture(autouse=True)
def isolated_model_clients(monkeypatch):
    close_model_clients()
    monkeypatch.setattr(cfg, "DEEPSEEK_API_KEY", "test-only-placeholder")
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://offline.invalid")
    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(cfg, "DEEPSEEK_THINKING_MODE", "disabled", raising=False)
    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", "", raising=False)
    monkeypatch.setattr(cfg, "LLM_KEEPALIVE_EXPIRY_SECONDS", 60.0, raising=False)
    monkeypatch.setattr(cfg, "LLM_MAX_CONNECTIONS", 32, raising=False)
    monkeypatch.setattr(cfg, "LLM_MAX_KEEPALIVE_CONNECTIONS", 16, raising=False)
    monkeypatch.setattr(cfg, "MODEL_REVISION", None, raising=False)
    monkeypatch.setattr(cfg, "MODEL_CONTEXT_PROFILES", {}, raising=False)
    monkeypatch.setattr(cfg, "MODEL_TOKEN_PRICES", {}, raising=False)
    monkeypatch.setattr(cfg, "MODEL_RUN_TOKEN_LIMIT", 0, raising=False)
    monkeypatch.setattr(cfg, "MODEL_RUN_COST_LIMIT", 0, raising=False)
    yield
    close_model_clients()


# ── Offline HTTP/1.1 httpcore network double for real h11 keep-alive tests ──


def _chunked_frame(data: bytes) -> bytes:
    return f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n"


def _sse_response_packets(*, split_eof: bool, split_done: bool = False, extra_chunks: list[bytes] | None = None) -> list[bytes]:
    headers = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/event-stream; charset=utf-8\r\n"
        b"Transfer-Encoding: chunked\r\n"
        b"Connection: keep-alive\r\n"
        b"\r\n"
    )
    delta = (
        b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
        b'"model":"deepseek-v4-flash","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},'
        b'"finish_reason":null}]}\n\n'
    )
    finish = (
        b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
        b'"model":"deepseek-v4-flash","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    )
    if split_done:
        done_frames = [_chunked_frame(b"data: [DO"), _chunked_frame(b"NE]\n\n")]
    else:
        done_frames = [_chunked_frame(b"data: [DONE]\n\n")]
    trailing = [_chunked_frame(c) for c in (extra_chunks or [])]
    eof = b"0\r\n\r\n"

    if split_eof:
        packets = [headers + _chunked_frame(delta) + _chunked_frame(finish)]
        packets.extend(done_frames)
        packets.extend(trailing)
        packets.append(eof)
        return packets
    return [headers + _chunked_frame(delta) + _chunked_frame(finish) + b"".join(done_frames) + b"".join(trailing) + eof]


class _ScriptedNetworkStream(httpcore.NetworkStream):
    def __init__(self, responses: deque[list[bytes]], backend: _ScriptedNetworkBackend) -> None:
        self._responses = responses
        self._backend = backend
        self._current: deque[bytes] = deque()
        self._closed = False
        self.reads = 0

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        self.reads += 1
        self._backend.total_reads += 1
        if not self._current:
            return b""
        packet = self._current.popleft()
        if len(packet) > max_bytes:
            self._current.appendleft(packet[max_bytes:])
            return packet[:max_bytes]
        return packet

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        if not self._current and self._responses:
            self._current.extend(self._responses.popleft())

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._backend.close_count += 1


class _ScriptedNetworkBackend(httpcore.NetworkBackend):
    def __init__(self, responses: list[list[bytes]]) -> None:
        self._responses: deque[list[bytes]] = deque(responses)
        self.connect_count = 0
        self.close_count = 0
        self.total_reads = 0
        self.streams: list[_ScriptedNetworkStream] = []

    def connect_tcp(self, host: str, port: int, timeout: float | None = None, local_address: str | None = None, socket_options=None):
        self.connect_count += 1
        stream = _ScriptedNetworkStream(self._responses, self)
        self.streams.append(stream)
        return stream


class _PoolTransport(httpx.HTTPTransport):
    def __init__(self, backend: httpcore.NetworkBackend, *, limits: httpx.Limits | None = None) -> None:
        super().__init__(limits=limits or httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=60.0))
        self._pool = httpcore.ConnectionPool(
            max_connections=8,
            max_keepalive_connections=4,
            keepalive_expiry=60.0,
            network_backend=backend,
        )


def _run_two_openai_sse_streams(http_client: httpx.Client) -> list[list[str]]:
    sdk = OpenAI(api_key="test-key", base_url="http://offline.test/v1", max_retries=0, http_client=http_client)
    outputs = []
    try:
        for _ in range(2):
            stream = sdk.chat.completions.create(
                model="deepseek-v4-flash",
                messages=[{"role": "user", "content": "ping"}],
                stream=True,
            )
            tokens = [chunk.choices[0].delta.content for chunk in stream if chunk.choices and chunk.choices[0].delta.content]
            outputs.append(tokens)
    finally:
        sdk.close()
    return outputs


# ── 1. SSE Keep-Alive Socket-Teardown Fix ───────────────────────────────────


@pytest.mark.parametrize("split_eof,split_done", [(False, False), (True, False), (True, True)])
def test_sse_keepalive_reuses_single_http11_socket_across_openai_streams(split_eof, split_done):
    # Control: vanilla DefaultHttpxClient tears down and opens 2 TCP sockets because
    # openai.Stream breaks on [DONE] before h11 consumes chunked 0\r\n\r\n.
    vanilla_backend = _ScriptedNetworkBackend([
        _sse_response_packets(split_eof=split_eof, split_done=split_done),
        _sse_response_packets(split_eof=split_eof, split_done=split_done),
    ])
    vanilla_http = DefaultHttpxClient(transport=_PoolTransport(vanilla_backend))
    assert _run_two_openai_sse_streams(vanilla_http) == [["hi"], ["hi"]]
    assert vanilla_backend.connect_count == 2

    # Fix: _KeepAliveHttpxClient drains trailing chunked EOF after [DONE] so httpcore
    # returns the HTTP/1.1 connection to IDLE and reuses 1 socket across both streams.
    fixed_backend = _ScriptedNetworkBackend([
        _sse_response_packets(split_eof=split_eof, split_done=split_done),
        _sse_response_packets(split_eof=split_eof, split_done=split_done),
    ])
    fixed_http = _KeepAliveHttpxClient(transport=_PoolTransport(fixed_backend))
    assert _run_two_openai_sse_streams(fixed_http) == [["hi"], ["hi"]]
    assert fixed_backend.connect_count == 1


@pytest.mark.parametrize(
    "chunks",
    [
        [b"x" * 64 + b"data: [DO", b"NE]\n\n", b"\n", b""],
        [b"x" * 64 + b"dat", b"a:[DO", b"NE]\n\n", b"\n"],
    ],
)
def test_sse_keepalive_rolling_tail_detects_done_across_32_byte_boundary(chunks):
    class ChunkStream(httpx.SyncByteStream):
        def __init__(self, items: list[bytes]) -> None:
            self._chunks = items
            self.yielded = 0
            self.closed = 0

        def __iter__(self):
            for item in self._chunks:
                self.yielded += 1
                yield item

        def close(self) -> None:
            self.closed += 1

    # Split data: [DONE] / data:[DONE] across chunk boundaries after >32 bytes of prior data.
    raw = ChunkStream(chunks)
    wrapped = _SSEKeepAliveStream(raw)
    it = iter(wrapped)
    done_idx = next(i for i, c in enumerate(chunks) if b"NE]" in c)
    for i in range(done_idx):
        assert next(it) == chunks[i]
        assert wrapped._saw_done is False
    assert next(it) == chunks[done_idx]
    assert wrapped._saw_done is True
    assert raw.yielded == done_idx + 1
    wrapped.close()
    # close() drained remaining small trailing chunks until StopIteration and closed inner stream.
    assert raw.yielded == len(chunks)
    assert wrapped._exhausted is True
    assert raw.closed == 1


def test_sse_keepalive_ignores_bare_done_in_midstream_payload_on_early_close():
    class PayloadStream(httpx.SyncByteStream):
        def __init__(self) -> None:
            self.yielded = 0
            self.closed = 0

        def __iter__(self):
            items = [
                b'data: {"choices":[{"delta":{"content":"Email body says [DONE] mid-stream"}}]}\n\n',
                b'data: {"choices":[{"delta":{"content":"never-drained"}}]}\n\n',
                b"data: [DONE]\n\n",
            ]
            for item in items:
                self.yielded += 1
                yield item

        def close(self) -> None:
            self.closed += 1

    raw = PayloadStream()
    wrapped = _SSEKeepAliveStream(raw)
    it = iter(wrapped)
    first = next(it)
    assert b"[DONE]" in first
    # Bare [DONE] without SSE "data:" prefix MUST NOT mark stream done or trigger drain.
    assert wrapped._saw_done is False
    wrapped.close()
    assert raw.yielded == 1
    assert wrapped._exhausted is False
    assert raw.closed == 1


def test_sse_keepalive_early_abort_before_done_never_drains_and_tears_down_socket():
    # Stream with 2 separate packets before [DONE]; caller aborts after packet 1.
    headers = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/event-stream\r\n"
        b"Transfer-Encoding: chunked\r\n"
        b"Connection: keep-alive\r\n\r\n"
    )
    chunk1 = (
        b'data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"m",'
        b'"choices":[{"index":0,"delta":{"content":"first"},"finish_reason":null}]}\n\n'
    )
    chunk2 = (
        b'data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"m",'
        b'"choices":[{"index":0,"delta":{"content":"never-read"},"finish_reason":"stop"}]}\n\n'
    )
    packets_first = [headers + _chunked_frame(chunk1), _chunked_frame(chunk2), _chunked_frame(b"data: [DONE]\n\n"), b"0\r\n\r\n"]
    packets_second = _sse_response_packets(split_eof=True)
    backend = _ScriptedNetworkBackend([packets_first, packets_second])
    http_client = _KeepAliveHttpxClient(transport=_PoolTransport(backend))
    sdk = OpenAI(api_key="test-key", base_url="http://offline.test/v1", max_retries=0, http_client=http_client)
    try:
        stream = sdk.chat.completions.create(model="m", messages=[{"role": "user", "content": "q"}], stream=True)
        first = next(iter(stream))
        assert first.choices[0].delta.content == "first"
        reads_before_close = backend.streams[0].reads
        stream.close()
        # Early abort before [DONE] MUST NOT issue any drain reads and MUST close the socket.
        assert backend.streams[0].reads == reads_before_close
        assert backend.close_count == 1
        # Next request therefore opens a fresh connection.
        stream2 = sdk.chat.completions.create(model="m", messages=[{"role": "user", "content": "q"}], stream=True)
        assert [c.choices[0].delta.content for c in stream2 if c.choices and c.choices[0].delta.content] == ["hi"]
        assert backend.connect_count == 2
    finally:
        sdk.close()


def test_sse_keepalive_caps_drain_at_1024_bytes_and_handles_drain_errors():
    class FloodStream(httpx.SyncByteStream):
        def __init__(self) -> None:
            self.drained_after_done = 0
            self.closed = 0

        def __iter__(self):
            yield b"data: [DONE]\n\n"
            for _ in range(100):
                self.drained_after_done += 256
                yield b"z" * 256

        def close(self) -> None:
            self.closed += 1

    flood = FloodStream()
    wrapped = _SSEKeepAliveStream(flood)
    it = iter(wrapped)
    assert next(it) == b"data: [DONE]\n\n"
    wrapped.close()
    assert flood.drained_after_done == 1024
    assert flood.closed == 1
    assert wrapped._exhausted is False

    # Error during drain after [DONE] must not raise out of close(), and still closes inner stream.
    class FailingDrainStream(httpx.SyncByteStream):
        def __init__(self) -> None:
            self.closed = 0

        def __iter__(self):
            yield b"data: [DONE]\n\n"
            raise httpx.ReadError("peer reset after DONE")

        def close(self) -> None:
            self.closed += 1

    failing = FailingDrainStream()
    wrapped_err = _SSEKeepAliveStream(failing)
    assert next(iter(wrapped_err)) == b"data: [DONE]\n\n"
    wrapped_err.close()
    assert failing.closed == 1

    # Natural exhaustion skips draining and closes inner stream cleanly.
    class ExhaustedStream(httpx.SyncByteStream):
        def __init__(self) -> None:
            self.closed = 0

        def __iter__(self):
            yield b"data: [DONE]\n\n"

        def close(self) -> None:
            self.closed += 1

    ex = ExhaustedStream()
    wrapped_ex = _SSEKeepAliveStream(ex)
    assert list(wrapped_ex) == [b"data: [DONE]\n\n"]
    assert wrapped_ex._exhausted is True
    wrapped_ex.close()
    assert ex.closed == 1


def test_keepalive_client_forces_identity_encoding_for_streams_and_falls_back_on_compressed_sse():
    seen_accept_encodings: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        ae = request.headers.get("accept-encoding")
        seen_accept_encodings.append((path, ae))
        if path == "/sse-negotiated":
            # Mimic api.deepseek.com: compresses SSE with zstd when client advertises it,
            # returns uncompressed SSE when client sends accept-encoding: identity.
            if ae == "identity":
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream; charset=utf-8"},
                    stream=httpx.ByteStream(b"data: [DONE]\n\n"),
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "content-encoding": "zstd"},
                stream=httpx.ByteStream(b"\x28\xb5\x2f\xfd"),
            )
        if path == "/sse-identity":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "content-encoding": "identity"},
                stream=httpx.ByteStream(b"data: [DONE]\n\n"),
            )
        if path == "/sse-gzip":
            # Server ignores accept-encoding: identity and still responds with gzip.
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "content-encoding": "gzip"},
                stream=httpx.ByteStream(gzip.compress(b"data: [DONE]\n\n")),
            )
        if path == "/sse-zstd":
            # Server ignores accept-encoding: identity and still responds with zstd.
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "content-encoding": "zstd"},
                stream=httpx.ByteStream(b"\x28\xb5\x2f\xfd"),
            )
        return httpx.Response(200, headers={"content-type": "application/json"}, content=b'{"ok":true}')

    client = _KeepAliveHttpxClient(transport=httpx.MockTransport(handler))
    try:
        # stream=True forces accept-encoding: identity (even when caller/default advertised zstd/gzip).
        req_stream = client.build_request(
            "POST",
            "http://offline.test/sse-negotiated",
            headers={"Accept-Encoding": "gzip, deflate, zstd"},
        )
        r_plain = client.send(req_stream, stream=True)
        assert seen_accept_encodings[-1] == ("/sse-negotiated", "identity")
        assert len(req_stream.headers.get_list("accept-encoding")) == 1
        assert isinstance(r_plain.stream, _SSEKeepAliveStream)
        r_plain.close()

        r_identity = client.send(client.build_request("GET", "http://offline.test/sse-identity"), stream=True)
        assert seen_accept_encodings[-1] == ("/sse-identity", "identity")
        assert isinstance(r_identity.stream, _SSEKeepAliveStream)
        r_identity.close()

        # Defense-in-depth: if server ignores identity and still sends compressed SSE (gzip/zstd),
        # _SSEKeepAliveStream MUST NOT wrap or inspect compressed wire bytes.
        r_gzip = client.send(client.build_request("GET", "http://offline.test/sse-gzip"), stream=True)
        assert seen_accept_encodings[-1] == ("/sse-gzip", "identity")
        assert not isinstance(r_gzip.stream, _SSEKeepAliveStream)
        r_gzip.close()

        r_zstd = client.send(client.build_request("GET", "http://offline.test/sse-zstd"), stream=True)
        assert seen_accept_encodings[-1] == ("/sse-zstd", "identity")
        assert not isinstance(r_zstd.stream, _SSEKeepAliveStream)
        r_zstd.close()

        # Non-SSE streaming response MUST NOT be wrapped.
        r_json_stream = client.send(client.build_request("GET", "http://offline.test/json"), stream=True)
        assert not isinstance(r_json_stream.stream, _SSEKeepAliveStream)
        r_json_stream.close()

        # Non-streaming (stream=False) MUST keep default compression (NOT forced to identity) and NOT wrap.
        r_nonstream = client.send(client.build_request("GET", "http://offline.test/json"), stream=False)
        nonstream_ae = seen_accept_encodings[-1][1] or ""
        assert nonstream_ae != "identity"
        assert "gzip" in nonstream_ae.lower()
        assert not isinstance(r_nonstream.stream, _SSEKeepAliveStream)
        r_nonstream.close()
    finally:
        client.close()


def test_openai_sdk_streaming_sends_identity_while_nonstreaming_keeps_compression():
    recorded: list[tuple[bool, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        is_stream = bool(body.get("stream"))
        recorded.append((is_stream, request.headers.get("accept-encoding")))
        if is_stream:
            sse = (
                b'data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"m",'
                b'"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                b"data:[DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        payload = {
            "id": "2",
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        }
        return httpx.Response(200, headers={"content-type": "application/json"}, json=payload)

    sdk = OpenAI(
        api_key="test-key",
        base_url="http://offline.test/v1",
        max_retries=0,
        http_client=_KeepAliveHttpxClient(transport=httpx.MockTransport(handler)),
    )
    try:
        stream = sdk.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}], stream=True)
        assert [c.choices[0].delta.content for c in stream if c.choices and c.choices[0].delta.content] == ["ok"]
        resp = sdk.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}], stream=False)
        assert resp.choices[0].message.content == "ok"
    finally:
        sdk.close()

    assert recorded[0] == (True, "identity")
    assert recorded[1][0] is False
    assert recorded[1][1] is not None and recorded[1][1] != "identity" and "gzip" in recorded[1][1].lower()


# ── 2. get_model_client Pool Key, Mock Isolation & Exception Close ──────────


def test_get_model_client_injects_keepalive_pool_for_openai_and_keys_by_pool(monkeypatch):
    monkeypatch.setattr(cfg, "LLM_MAX_CONNECTIONS", 24, raising=False)
    monkeypatch.setattr(cfg, "LLM_MAX_KEEPALIVE_CONNECTIONS", 12, raising=False)
    monkeypatch.setattr(cfg, "LLM_KEEPALIVE_EXPIRY_SECONDS", 45.0, raising=False)

    first = get_model_client(factory=OpenAI)
    assert isinstance(first._client, _KeepAliveHttpxClient)
    pool = first._client._transport._pool
    assert pool._max_connections == 24
    assert pool._max_keepalive_connections == 12
    assert pool._keepalive_expiry == 45.0
    assert get_model_client(factory=OpenAI) is first

    # Changing pool settings creates a distinct cached client instance.
    monkeypatch.setattr(cfg, "LLM_KEEPALIVE_EXPIRY_SECONDS", 90.0, raising=False)
    second = get_model_client(legacy=first, factory=OpenAI)
    assert second is not first
    assert second._client._transport._pool._keepalive_expiry == 90.0

    # Invalid runtime pool config falls back safely without raising.
    monkeypatch.setattr(cfg, "LLM_MAX_CONNECTIONS", 0, raising=False)
    monkeypatch.setattr(cfg, "LLM_MAX_KEEPALIVE_CONNECTIONS", 999, raising=False)
    monkeypatch.setattr(cfg, "LLM_KEEPALIVE_EXPIRY_SECONDS", float("nan"), raising=False)
    fallback = get_model_client(legacy=second, factory=OpenAI)
    fb_pool = fallback._client._transport._pool
    assert fb_pool._max_connections == 32
    assert fb_pool._max_keepalive_connections == 16
    assert fb_pool._keepalive_expiry == 60.0

    # max_keepalive > max_connections clamps safely to <= max_connections.
    monkeypatch.setattr(cfg, "LLM_MAX_CONNECTIONS", 6, raising=False)
    monkeypatch.setattr(cfg, "LLM_MAX_KEEPALIVE_CONNECTIONS", 16, raising=False)
    monkeypatch.setattr(cfg, "LLM_KEEPALIVE_EXPIRY_SECONDS", 0.0, raising=False)
    clamped = get_model_client(legacy=fallback, factory=OpenAI)
    cl_pool = clamped._client._transport._pool
    assert cl_pool._max_connections == 6
    assert cl_pool._max_keepalive_connections == 6
    assert cl_pool._keepalive_expiry == 0.0


def test_get_model_client_isolates_mock_factory_and_closes_http_client_on_openai_error(monkeypatch):
    # Mock factory must receive NO http_client and use None pool tuple in _CLIENTS key.
    seen_kwargs = []
    mock_factory = Mock(side_effect=lambda **kw: seen_kwargs.append(dict(kw)) or NS(close=lambda: None))
    c1 = get_model_client(factory=mock_factory)
    monkeypatch.setattr(cfg, "LLM_MAX_CONNECTIONS", 64, raising=False)
    c2 = get_model_client(factory=mock_factory)
    assert c1 is c2
    assert seen_kwargs == [{"api_key": "test-only-placeholder", "base_url": "https://offline.invalid", "max_retries": 0}]
    mock_keys = [k for k in mc._CLIENTS if k[0] is mock_factory]
    assert len(mock_keys) == 1 and mock_keys[0][3] is None

    # When factory is OpenAI and raises, the constructed _KeepAliveHttpxClient MUST be closed.
    created_http_clients = []

    def failing_openai(**kwargs):
        created_http_clients.append(kwargs["http_client"])
        raise RuntimeError("sdk init boom")

    monkeypatch.setattr(mc, "OpenAI", failing_openai)
    with pytest.raises(RuntimeError, match="sdk init boom"):
        get_model_client()
    assert len(created_http_clients) == 1
    assert isinstance(created_http_clients[0], _KeepAliveHttpxClient)
    assert created_http_clients[0].is_closed is True


# ── 3. stage_max_tokens & router_model / router_model_revision ──────────────


@pytest.mark.parametrize(
    "model,mode,base_url,expected",
    [
        # DeepSeek V4 family: compact ONLY on official api.deepseek.com with thinking disabled.
        ("deepseek-v4-flash", "disabled", "https://api.deepseek.com", 256),
        ("deepseek-v4-flash", "disabled", "https://api.deepseek.com/v1", 256),
        ("deepseek-v4-flash", "disabled", "https://api.deepseek.com/v1/", 256),
        ("deepseek-v4-flash", "disabled", "https://api.deepseek.com/beta", 256),
        ("deepseek-v4-flash", "disabled", "https://api.deepseek.com:443/v1", 256),
        ("deepseek-v4-pro", "disabled", "https://api.deepseek.com", 256),
        ("deepseek-flash", "disabled", "https://api.deepseek.com", 256),
        ("deepseek-v4-flash", "enabled", "https://api.deepseek.com", 1500),
        ("deepseek-v4-flash", "disabled", "https://proxy.example.com/v1", 1500),
        ("deepseek-v4-flash", "disabled", "http://api.deepseek.com/v1", 1500),
        ("deepseek-v4-flash", "disabled", "https://api.deepseek.com:8443/v1", 1500),
        ("deepseek-v4-flash", "disabled", "https://api.deepseek.com.evil.example/v1", 1500),
        ("deepseek-v4-flash", "disabled", "https://api.deepseek.com/proxy", 1500),
        ("deepseek-v4-flash", "disabled", "https://api.deepseek.com/?route=1", 1500),
        ("deepseek-v4-flash", "disabled", "", 1500),
        # Reasoning models always receive thinking_tokens.
        ("deepseek-reasoner", "disabled", "https://api.deepseek.com", 1500),
        ("deepseek-r1", "disabled", "https://api.deepseek.com", 1500),
        ("DeepSeek-R1-Distill-Qwen-32B", "disabled", "https://proxy.example.com/v1", 1500),
        ("qwq-32b", "disabled", "https://proxy.example.com/v1", 1500),
        ("claude-3-7-sonnet-thinking", "disabled", "https://proxy.example.com/v1", 1500),
        ("o1", "disabled", "https://api.openai.com/v1", 1500),
        ("o1-mini", "disabled", "https://api.openai.com/v1", 1500),
        ("o3-mini", "disabled", "https://api.openai.com/v1", 1500),
        # Non-reasoning non-V4 models always receive compact_tokens.
        ("deepseek-chat", "disabled", "https://api.deepseek.com", 256),
        ("deepseek-chat", "enabled", "https://proxy.example.com/v1", 256),
        ("gpt-4o-mini", "enabled", "https://proxy.example.com/v1", 256),
        ("router1", "disabled", "https://proxy.example.com/v1", 256),
    ],
)
def test_stage_max_tokens_matrix(monkeypatch, model, mode, base_url, expected):
    monkeypatch.setattr(cfg, "DEEPSEEK_THINKING_MODE", mode, raising=False)
    assert stage_max_tokens("intent", model=model, base_url=base_url) == expected


def test_stage_max_tokens_defaults_and_custom_budgets(monkeypatch):
    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(cfg, "DEEPSEEK_THINKING_MODE", "disabled")
    assert stage_max_tokens("filter", thinking_tokens=1800, compact_tokens=320) == 320

    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://third-party-proxy.invalid/v1")
    assert stage_max_tokens("filter", thinking_tokens=1800, compact_tokens=320) == 1800


def test_router_model_and_revision_isolation(monkeypatch):
    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(cfg, "MODEL_REVISION", "primary-rev-2026")
    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", "   ")
    assert router_model() == "deepseek-v4-flash"
    assert router_model_revision("deepseek-v4-flash", "intent") == "primary-rev-2026"

    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", " deepseek-chat ")
    assert router_model() == "deepseek-chat"
    # Independent router model must NOT inherit main MODEL_REVISION.
    assert router_model_revision("deepseek-chat", "intent") is None

    # Explicit profile/stage revision for router model IS resolved cleanly.
    monkeypatch.setattr(
        cfg,
        "MODEL_CONTEXT_PROFILES",
        {"deepseek-chat": {"revision": "chat-rev-1", "stages": {"intent": {"revision": "chat-intent-rev-2"}}}},
    )
    assert router_model_revision("deepseek-chat", "filter") == "chat-rev-1"
    assert router_model_revision("deepseek-chat", "intent") == "chat-intent-rev-2"
    assert router_model_revision("deepseek-v4-flash", "intent") == "primary-rev-2026"


# ── 4. Provider Prompt-Cache Hit Telemetry & Snapshot Schema Invariance ─────


class _FakeStream:
    def __init__(self, chunks):
        self._iter = iter(chunks)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._iter)

    def close(self):
        self.closed = True


def test_provider_cache_hit_telemetry_multi_stage_no_double_count_and_schema_invariance():
    run = RunContext()
    client_obj_usage = NS(
        chat=NS(
            completions=NS(
                create=Mock(
                    return_value=NS(
                        choices=[],
                        usage=NS(prompt_tokens=200, completion_tokens=20, total_tokens=220, prompt_cache_hit_tokens=128),
                    )
                )
            )
        )
    )
    # Stream sends usage on TWO chunks (cumulative) AND caller calls close() after exhaustion.
    stream_chunks = [
        NS(choices=[NS(delta=NS(content="a"))], usage=None),
        NS(
            choices=[NS(delta=NS(content="b"))],
            usage={"prompt_tokens": 300, "completion_tokens": 10, "total_tokens": 310, "prompt_tokens_details": {"cached_tokens": 256}},
        ),
        NS(
            choices=[],
            usage={"prompt_tokens": 300, "completion_tokens": 15, "total_tokens": 315, "prompt_tokens_details": {"cached_tokens": 256}},
        ),
    ]
    stream = _FakeStream(stream_chunks)
    client_stream = NS(chat=NS(completions=NS(create=Mock(return_value=stream))))
    client_details_obj = NS(
        chat=NS(
            completions=NS(
                create=Mock(
                    return_value=NS(
                        choices=[],
                        usage=NS(
                            prompt_tokens=100,
                            completion_tokens=10,
                            total_tokens=110,
                            prompt_cache_hit_tokens=None,
                            prompt_tokens_details=NS(cached_tokens=64),
                        ),
                    )
                )
            )
        )
    )
    client_invalid_cache = NS(
        chat=NS(
            completions=NS(
                create=Mock(
                    return_value=NS(
                        choices=[],
                        usage=NS(prompt_tokens=50, completion_tokens=5, total_tokens=55, prompt_cache_hit_tokens=True),
                    )
                )
            )
        )
    )

    with use_run_context(run):
        create_completion(client_obj_usage, stage="intent", model="deepseek-v4-flash", messages=[{"role": "user", "content": "q"}], max_tokens=64)
        assert run.context_metrics["provider_cache_hit_tokens"] == 128
        assert run.context_metrics["provider_cache_hit_tokens_total"] == 128

        wrapped = create_completion(client_stream, stage="stream_generate", model="deepseek-v4-flash", messages=[{"role": "user", "content": "q"}], max_tokens=128, stream=True)
        assert list(wrapped) == stream_chunks
        wrapped.close()
        # Stream counted ONCE (256), never 512!
        assert run.context_metrics["provider_cache_hit_tokens"] == 256
        assert run.context_metrics["provider_cache_hit_tokens_total"] == 384

        create_completion(client_details_obj, stage="filter", model="deepseek-v4-flash", messages=[{"role": "user", "content": "q"}], max_tokens=64)
        assert run.context_metrics["provider_cache_hit_tokens"] == 64
        assert run.context_metrics["provider_cache_hit_tokens_total"] == 448

        # Invalid/boolean cache hit value ignored without corrupting total.
        create_completion(client_invalid_cache, stage="rewrite", model="deepseek-v4-flash", messages=[{"role": "user", "content": "q"}], max_tokens=64)
        assert run.context_metrics["provider_cache_hit_tokens"] == 64
        assert run.context_metrics["provider_cache_hit_tokens_total"] == 448

    # model_metrics_snapshot() schema MUST remain 100% invariant and checkpoint-restorable!
    snapshot = model_metrics_snapshot(run)
    expected_top_keys = {
        "call_count", "actual_total_tokens", "actual_cost",
        "unknown_usage_calls", "unknown_cost_calls", "unpriced_calls",
        "budget_accounted_tokens", "budget_accounted_cost",
        "reserved_tokens", "reserved_cost", "calls", "calls_truncated",
    }
    expected_call_keys = {
        "stage", "duration_ms", "status", "input_tokens", "output_tokens", "total_tokens",
        "actual_cost", "estimated_input_tokens", "reserved_output_tokens", "estimated_max_cost",
        "token_estimation_method", "usage_source",
    }
    assert set(snapshot) == expected_top_keys
    assert snapshot["call_count"] == 4
    for row in snapshot["calls"]:
        assert set(row) == expected_call_keys
    restored = RunContext()
    restore_model_metrics(json.loads(json.dumps(snapshot)), restored)
    assert model_metrics_snapshot(restored) == snapshot


# ── 5. core/filters.py: LABEL_REQUEST_RE & sanitize_extracted_filters ───────


def test_sanitize_extracted_filters_single_turn_and_multi_turn_label_guards():
    now = datetime(2026, 11, 2, 12, tzinfo=timezone.utc)
    assert LABEL_REQUEST_RE.search("查找标签为财务的邮件")
    assert LABEL_REQUEST_RE.search("Find emails labeled urgent")
    assert not LABEL_REQUEST_RE.search("请检索导入邮件中的预算")

    # Single-turn hallucinated label: strip labels AND restore filters["query"] = query.
    original_parsed = {"query": "project budget", "sender": "", "date_hint": "", "labels": ["导入邮件"]}
    diag = {}
    out = sanitize_extracted_filters(original_parsed, "请检索导入邮件，星舟项目批准的预算是多少元？", now=now, diagnostics=diag)
    assert out == {"query": "请检索导入邮件，星舟项目批准的预算是多少元？", "sender": "", "date_hint": "", "labels": []}
    assert diag["parsed_filters"] == original_parsed
    # Input dict must not be mutated.
    assert original_parsed["labels"] == ["导入邮件"]

    # Single-turn with explicit label request keeps labels and model query.
    explicit = {"query": "预算", "sender": "", "date_hint": "", "labels": ["财务"]}
    assert sanitize_extracted_filters(explicit, "查找标签为财务的预算邮件", now=now) == explicit

    # Multi-turn: user history explicitly asked for a label -> keep labels!
    history_user_label = [
        {"role": "user", "content": "帮我找标签为财务的邮件"},
        {"role": "assistant", "content": "找到了3封相关邮件。"},
    ]
    mt_parsed = {"query": "上周财务邮件", "sender": "", "date_hint": "上周", "labels": ["财务"]}
    assert sanitize_extracted_filters(mt_parsed, "那上周的呢？", now=now, history=history_user_label) == mt_parsed

    # Multi-turn: ONLY assistant mentioned "标签" (user never asked for label filtering!) ->
    # MUST strip hallucinated labels, and MUST keep resolved non-empty filters["query"] intact!
    history_assistant_only_label = [
        {"role": "user", "content": "查一下星舟项目的邮件"},
        {"role": "assistant", "content": "这封邮件的标签是项目文档，提到了审批流程。"},
    ]
    mt_hallucinated = {"query": "星舟项目 批准预算", "sender": "", "date_hint": "", "labels": ["项目文档"]}
    mt_out = sanitize_extracted_filters(
        mt_hallucinated, "那它的预算是多少？", now=now, history=history_assistant_only_label
    )
    assert mt_out["labels"] == []
    assert mt_out["query"] == "星舟项目 批准预算"


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"query": "q", "unknown": True},
        {"query": "q", "sender": 42},
        {"query": [], "sender": ""},
        {"query": "q", "labels": "finance"},
        {"query": "q", "labels": [""]},
        {"query": "q", "date_hint": None},
        {"query": "q", "date_hint": "3月26日"},
        ["not", "a", "dict"],
    ],
)
def test_sanitize_extracted_filters_fail_closed_and_records_diagnostics_before_validation(bad_payload):
    diag = {}
    with pytest.raises(ValueError):
        sanitize_extracted_filters(
            bad_payload, "q", now=datetime(2026, 11, 2, tzinfo=timezone.utc), diagnostics=diag
        )
    assert diag["parsed_filters"] == bad_payload


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), float("-inf")])
def test_sanitize_extracted_filters_rejects_nonfinite_before_touching_diagnostics(nonfinite):
    diag = {}
    with pytest.raises(ValueError):
        sanitize_extracted_filters(
            {"query": "q", "date_hint": nonfinite},
            "q",
            now=datetime(2026, 11, 2, tzinfo=timezone.utc),
            diagnostics=diag,
        )
    assert "parsed_filters" not in diag
    json.dumps(diag, allow_nan=False)


# ── 6. Settings Parsing, .env.example, 3-File Provenance Sync & Py3.10 AST ─


def test_settings_env_parsing_defaults_and_fallbacks(monkeypatch):
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **kw: False)
    for key in PHASE3_SETTINGS:
        monkeypatch.delenv(key, raising=False)
    defaults = runpy.run_path(cfg.__file__)
    assert defaults["ENABLE_UNIFIED_QUERY_PLANNER"] is True
    assert defaults["ENABLE_FUSED_REWRITE_FILTER"] is True
    assert defaults["LLM_ROUTER_MODEL"] == ""
    assert defaults["LLM_KEEPALIVE_EXPIRY_SECONDS"] == 60.0
    assert defaults["LLM_MAX_CONNECTIONS"] == 32
    assert defaults["LLM_MAX_KEEPALIVE_CONNECTIONS"] == 16

    # Valid overrides.
    monkeypatch.setenv("ENABLE_UNIFIED_QUERY_PLANNER", "false")
    monkeypatch.setenv("ENABLE_FUSED_REWRITE_FILTER", "FALSE")
    monkeypatch.setenv("LLM_ROUTER_MODEL", " deepseek-chat ")
    monkeypatch.setenv("LLM_KEEPALIVE_EXPIRY_SECONDS", "12.5")
    monkeypatch.setenv("LLM_MAX_CONNECTIONS", "20")
    monkeypatch.setenv("LLM_MAX_KEEPALIVE_CONNECTIONS", "10")
    custom = runpy.run_path(cfg.__file__)
    assert custom["ENABLE_UNIFIED_QUERY_PLANNER"] is False
    assert custom["ENABLE_FUSED_REWRITE_FILTER"] is False
    assert custom["LLM_ROUTER_MODEL"] == "deepseek-chat"
    assert custom["LLM_KEEPALIVE_EXPIRY_SECONDS"] == 12.5
    assert custom["LLM_MAX_CONNECTIONS"] == 20
    assert custom["LLM_MAX_KEEPALIVE_CONNECTIONS"] == 10

    # Invalid pool values fall back safely.
    monkeypatch.setenv("LLM_KEEPALIVE_EXPIRY_SECONDS", "nan")
    monkeypatch.setenv("LLM_MAX_CONNECTIONS", "0")
    monkeypatch.setenv("LLM_MAX_KEEPALIVE_CONNECTIONS", "-3")
    invalid1 = runpy.run_path(cfg.__file__)
    assert invalid1["LLM_KEEPALIVE_EXPIRY_SECONDS"] == 60.0
    assert invalid1["LLM_MAX_CONNECTIONS"] == 32
    assert invalid1["LLM_MAX_KEEPALIVE_CONNECTIONS"] == 16

    monkeypatch.setenv("LLM_KEEPALIVE_EXPIRY_SECONDS", "inf")
    monkeypatch.setenv("LLM_MAX_CONNECTIONS", "8")
    monkeypatch.setenv("LLM_MAX_KEEPALIVE_CONNECTIONS", "20")
    invalid2 = runpy.run_path(cfg.__file__)
    assert invalid2["LLM_KEEPALIVE_EXPIRY_SECONDS"] == 60.0
    assert invalid2["LLM_MAX_CONNECTIONS"] == 8
    assert invalid2["LLM_MAX_KEEPALIVE_CONNECTIONS"] == 8

    monkeypatch.setenv("LLM_KEEPALIVE_EXPIRY_SECONDS", "-5.0")
    monkeypatch.setenv("LLM_MAX_CONNECTIONS", "not-an-int")
    monkeypatch.setenv("LLM_MAX_KEEPALIVE_CONNECTIONS", "99")
    invalid3 = runpy.run_path(cfg.__file__)
    assert invalid3["LLM_KEEPALIVE_EXPIRY_SECONDS"] == 60.0
    assert invalid3["LLM_MAX_CONNECTIONS"] == 32
    assert invalid3["LLM_MAX_KEEPALIVE_CONNECTIONS"] == 16


def test_env_example_and_three_file_provenance_sync(monkeypatch, tmp_path):
    # .env.example documents all 6 settings with expected defaults.
    entries = {}
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        entries[k.strip()] = v.strip()
    assert entries["ENABLE_UNIFIED_QUERY_PLANNER"] == "true"
    assert entries["ENABLE_FUSED_REWRITE_FILTER"] == "true"
    assert entries["LLM_ROUTER_MODEL"] == ""
    assert float(entries["LLM_KEEPALIVE_EXPIRY_SECONDS"]) == 60.0
    assert entries["LLM_MAX_CONNECTIONS"] == "32"
    assert entries["LLM_MAX_KEEPALIVE_CONNECTIONS"] == "16"

    # 1. agents/eval_contract.py
    for key in PHASE3_SETTINGS:
        assert key in SAFE_CONFIG_FIELDS
    ec = effective_config(
        NS(
            ENABLE_UNIFIED_QUERY_PLANNER=True,
            ENABLE_FUSED_REWRITE_FILTER=False,
            LLM_ROUTER_MODEL="deepseek-chat",
            LLM_KEEPALIVE_EXPIRY_SECONDS=60.0,
            LLM_MAX_CONNECTIONS=32,
            LLM_MAX_KEEPALIVE_CONNECTIONS=16,
            DEEPSEEK_API_KEY="DO-NOT-LEAK",
        )
    )
    for key in PHASE3_SETTINGS:
        assert key in ec
    assert "DO-NOT-LEAK" not in json.dumps(ec)

    # 2. scripts/paired_acceptance.py
    for key in PHASE3_SETTINGS:
        assert key in paired_mod.SETTING_NAMES
    corpus = tmp_path / "emails.json"
    corpus.write_text("[]", encoding="utf-8")
    gold = tmp_path / "gold.json"
    gold.write_text('[{"id":"a","question":"q","gold_chunk_ids":["c1"]}]', encoding="utf-8")
    fake_rt = NS(
        cfg=NS(
            DEEPSEEK_BASE_URL="https://example.test/v1",
            ENABLE_UNIFIED_QUERY_PLANNER=True,
            ENABLE_FUSED_REWRITE_FILTER=True,
            LLM_ROUTER_MODEL="deepseek-chat",
            LLM_KEEPALIVE_EXPIRY_SECONDS=45.0,
            LLM_MAX_CONNECTIONS=24,
            LLM_MAX_KEEPALIVE_CONNECTIONS=12,
        ),
        corpus_path=corpus,
        current_index_manifest=lambda: None,
        get_corpus_revision=lambda: "rev-1",
    )
    monkeypatch.setattr(paired_mod, "_source_hashes", lambda _root: {"a.py": "0" * 64})
    monkeypatch.setattr(paired_mod.subprocess, "run", lambda *a, **kw: NS(stdout="deadbeef\n"))
    paired_meta = paired_mod._metadata(tmp_path, gold, fake_rt, datetime(2026, 11, 2, 12, tzinfo=timezone.utc))
    for key in PHASE3_SETTINGS:
        assert key in paired_meta["settings"]
    assert paired_meta["settings"]["LLM_ROUTER_MODEL"] == "deepseek-chat"
    assert paired_meta["settings"]["LLM_MAX_CONNECTIONS"] == 24

    # 3. scripts/evaluate_context_recall.py
    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", "deepseek-chat", raising=False)
    monkeypatch.setattr(cfg, "LLM_MAX_CONNECTIONS", 24, raising=False)
    recall_meta = recall_mod._run_metadata(datetime(2026, 11, 2, 12, tzinfo=timezone.utc), gold)
    for key in PHASE3_SETTINGS:
        assert key in recall_meta["settings"]
    assert recall_meta["settings"]["LLM_ROUTER_MODEL"] == "deepseek-chat"
    assert recall_meta["settings"]["LLM_MAX_CONNECTIONS"] == 24
    assert "test-only-placeholder" not in json.dumps(recall_meta)


def test_w1_owned_python_files_parse_under_python_310_ast():
    owned_py_files = (
        "config/settings.py",
        "core/model_clients.py",
        "core/filters.py",
        "agents/eval_contract.py",
        "scripts/paired_acceptance.py",
        "scripts/evaluate_context_recall.py",
        "tests/test_perf_llm_transport.py",
    )
    for rel in owned_py_files:
        source = (ROOT / rel).read_text(encoding="utf-8")
        ast.parse(source, filename=rel, feature_version=(3, 10))
