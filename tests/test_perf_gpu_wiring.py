"""Phase 2 GPU wiring, preload safety, lifespan cleanup, provenance & config tests."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import api.main as api
import config.settings as cfg
from agents.eval_contract import SAFE_CONFIG_FIELDS, effective_config
from scripts import evaluate_context_recall as recall_mod
from scripts import measure_reranker_latency as bench_mod
from scripts import paired_acceptance as paired_mod
from scripts import preload_model

ROOT = Path(__file__).resolve().parents[1]

GPU_PROVENANCE_KEYS = (
    "CROSS_ENCODER_BATCH_SIZE",
    "EMBEDDING_DTYPE",
    "CROSS_ENCODER_DTYPE",
    "GPU_VRAM_HEADROOM_MB",
    "GPU_BULK_EMBED_THRESHOLD",
    "GPU_EMBEDDING_BATCH_SIZE",
)


class _FakeTorchDevice:
    def __init__(self, spec: str):
        self._spec = spec
        self.type = spec.split(":", 1)[0]

    def __str__(self) -> str:
        return self._spec


class _FakeDtype:
    def __init__(self, name: str):
        self._name = name

    def __str__(self) -> str:
        return self._name


_FakeDtype.__name__ = "dtype"


# ── 1. scripts/preload_model.py ─────────────────────────────────────────────


def test_preload_model_resolves_auto_to_cpu_without_gpu_runtime(monkeypatch):
    calls = []
    fake_st = SimpleNamespace(
        SentenceTransformer=lambda name, **kwargs: (
            calls.append((name, dict(kwargs)))
            or SimpleNamespace(encode=lambda *a, **k: None)
        )
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    monkeypatch.setitem(sys.modules, "core.gpu_runtime", None)
    monkeypatch.setattr(preload_model.cfg, "EMBEDDING_MODEL", "fixture/bge-m3")
    monkeypatch.setattr(preload_model.cfg, "EMBEDDING_MODEL_REVISION", None, raising=False)
    monkeypatch.setattr(preload_model.cfg, "EMBEDDING_DEVICE", "auto")

    preload_model.main()
    assert calls == [("fixture/bge-m3", {"device": "cpu"})]
    assert calls[0][1]["device"] != "auto"


def test_preload_model_preserves_exact_cpu_kwargs_and_delegates_to_gpu_runtime(monkeypatch):
    calls = []
    fake_st = SimpleNamespace(
        SentenceTransformer=lambda name, **kwargs: (
            calls.append((name, dict(kwargs)))
            or SimpleNamespace(encode=lambda *a, **k: None)
        )
    )
    runtime_calls = []
    fake_runtime = ModuleType("core.gpu_runtime")
    fake_runtime.resolve_preload_device = lambda dev: (
        runtime_calls.append(dev) or ("cpu" if str(dev).lower() in ("", "cpu", "auto") else "cuda:0")
    )

    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    monkeypatch.setitem(sys.modules, "core.gpu_runtime", fake_runtime)
    monkeypatch.setattr(preload_model.cfg, "EMBEDDING_MODEL", "fixture/model")
    monkeypatch.setattr(preload_model.cfg, "EMBEDDING_MODEL_REVISION", "rev-abc")
    monkeypatch.setattr(preload_model.cfg, "EMBEDDING_DEVICE", "cpu")

    preload_model.main()
    assert runtime_calls == ["cpu"]
    assert calls == [("fixture/model", {"device": "cpu", "revision": "rev-abc"})]

    # When configured as "auto", gpu_runtime.resolve_preload_device still resolves to "cpu".
    calls.clear()
    runtime_calls.clear()
    monkeypatch.setattr(preload_model.cfg, "EMBEDDING_DEVICE", "auto")
    preload_model.main()
    assert runtime_calls == ["auto"]
    assert calls == [("fixture/model", {"device": "cpu", "revision": "rev-abc"})]


# ── 2. api/main.py warmup & lifespan GPU release ────────────────────────────


def test_warm_components_preserves_order_and_skips_cpu_or_object_predict(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "RERANKER_BACKEND", "cross_encoder", raising=False)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "cpu", raising=False)
    monkeypatch.setattr(cfg, "ENABLE_BM25", True)

    calls = []
    cpu_predict = Mock(return_value=[0.5])
    cpu_encoder = SimpleNamespace(device=_FakeTorchDevice("cpu"), predict=cpu_predict)

    monkeypatch.setattr(api, "verify_collection_readiness", lambda: calls.append("verify") or {"chunk_count": 3})
    monkeypatch.setattr("core.embedder.embed_texts", lambda texts: calls.append("embed") or [[0.0]])
    monkeypatch.setattr("core.generator._get_client", lambda: calls.append("client") or object())
    monkeypatch.setattr("core.reranker._get_cross_encoder", lambda: calls.append("reranker") or cpu_encoder)
    monkeypatch.setattr("core.retriever._get_bm25_index", lambda: calls.append("bm25") or ("idx", [], []))

    result = api._warm_components()
    assert calls == ["verify", "embed", "client", "reranker", "bm25"]
    assert result["reranker"] == "initialized"
    assert result["lexical_index"] == "initialized"
    cpu_predict.assert_not_called()

    # Even when configured as "auto", a cross-encoder that fell back to CPU must not run kernel warmup.
    calls.clear()
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto", raising=False)
    api._warm_components()
    assert calls == ["verify", "embed", "client", "reranker", "bm25"]
    cpu_predict.assert_not_called()

    # Bare object() mock without .predict also succeeds cleanly.
    calls.clear()
    monkeypatch.setattr("core.reranker._get_cross_encoder", lambda: calls.append("reranker") or object())
    assert api._warm_components()["reranker"] == "initialized"
    assert calls == ["verify", "embed", "client", "reranker", "bm25"]


def test_warm_components_runs_one_pair_kernel_warmup_for_gpu_reranker(monkeypatch):
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "RERANKER_BACKEND", "cross_encoder", raising=False)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto", raising=False)
    monkeypatch.setattr(cfg, "ENABLE_BM25", True)

    calls = []
    predict_calls = []

    class GpuCrossEncoder:
        device = _FakeTorchDevice("cuda:0")

        def predict(self, pairs, batch_size=32, show_progress_bar=None):
            predict_calls.append((list(pairs), batch_size, show_progress_bar))
            return [0.1]

    monkeypatch.setattr(api, "verify_collection_readiness", lambda: calls.append("verify") or {"chunk_count": 3})
    monkeypatch.setattr("core.embedder.embed_texts", lambda texts: calls.append("embed") or [[0.0]])
    monkeypatch.setattr("core.generator._get_client", lambda: calls.append("client") or object())
    monkeypatch.setattr("core.reranker._get_cross_encoder", lambda: calls.append("reranker") or GpuCrossEncoder())
    monkeypatch.setattr("core.retriever._get_bm25_index", lambda: calls.append("bm25") or ("idx", [], []))

    result = api._warm_components()
    assert calls == ["verify", "embed", "client", "reranker", "bm25"]
    assert result["reranker"] == "initialized"
    assert predict_calls == [([("warmup", "warmup")], 1, False)]

    # Minimal 1-arg predict stub detected via real snapshot() resident_device schema also works.
    minimal_calls = []
    fake_runtime = ModuleType("core.gpu_runtime")
    fake_runtime.get_runtime_status = lambda: {
        "slots": {"reranker": {"loaded": True, "resident_device": "cuda:0", "resident_dtype": "float16"}}
    }
    monkeypatch.setitem(sys.modules, "core.gpu_runtime", fake_runtime)
    monkeypatch.setattr(
        "core.reranker._get_cross_encoder",
        lambda: SimpleNamespace(predict=lambda pairs: minimal_calls.append(list(pairs)) or [0.0]),
    )
    assert api._warm_components()["reranker"] == "initialized"
    assert minimal_calls == [[("warmup", "warmup")]]

    # Kernel warmup failure is logged and swallowed rather than breaking startup.
    monkeypatch.setattr(
        "core.reranker._get_cross_encoder",
        lambda: SimpleNamespace(device="cuda:0", predict=Mock(side_effect=RuntimeError("transient"))),
    )
    assert api._warm_components()["reranker"] == "initialized"


def test_warm_cross_encoder_kernel_leases_gpu_coordinator_for_torch_model(monkeypatch):
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto", raising=False)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DTYPE", "auto", raising=False)

    state = {"in_lease": False, "lease_calls": [], "predict_calls": [], "lease_device": "cuda:0"}

    class FakeTorchCrossEncoder:
        def to(self, *args, **kwargs):
            return self

        def parameters(self):
            return iter(())

        def predict(self, pairs, batch_size=32, show_progress_bar=None):
            state["predict_calls"].append((list(pairs), batch_size, show_progress_bar, state["in_lease"]))
            return [0.2]

    ce = FakeTorchCrossEncoder()

    @contextmanager
    def fake_lease(slot_name, **kwargs):
        state["lease_calls"].append((slot_name, kwargs))
        assert kwargs["load_model"]("cuda:0", "float16") is ce
        assert kwargs["current_model_fn"]("cuda:0", "float16") is ce
        state["in_lease"] = True
        try:
            yield SimpleNamespace(model=ce, device=state["lease_device"], dtype="float16")
        finally:
            state["in_lease"] = False

    fake_runtime = ModuleType("core.gpu_runtime")
    fake_runtime.is_torch_model = lambda m: callable(getattr(m, "to", None)) and callable(getattr(m, "parameters", None))
    fake_runtime.gpu_coordinator = SimpleNamespace(lease=fake_lease)
    monkeypatch.setitem(sys.modules, "core.gpu_runtime", fake_runtime)

    assert api._warm_cross_encoder_kernel(ce) is True
    assert state["in_lease"] is False
    assert len(state["lease_calls"]) == 1
    slot_name, kwargs = state["lease_calls"][0]
    assert slot_name == "reranker"
    assert kwargs["configured_device"] == "auto"
    assert kwargs["configured_dtype"] == "auto"
    assert kwargs["priority"] == 2
    assert kwargs["release_to_cpu_on_exit"] is False
    assert state["predict_calls"] == [([("warmup", "warmup")], 1, False, True)]

    # If the coordinator lease resolves to CPU (e.g. low VRAM or CPU mode), skip predict.
    state["lease_calls"].clear()
    state["predict_calls"].clear()
    state["lease_device"] = "cpu"
    assert api._warm_cross_encoder_kernel(ce) is False
    assert len(state["lease_calls"]) == 1
    assert state["predict_calls"] == []

    # Non-torch mocks bypass coordinator lease cleanly.
    state["lease_calls"].clear()
    mock_predict = Mock(return_value=[0.0])
    assert api._warm_cross_encoder_kernel(SimpleNamespace(device="cuda:0", predict=mock_predict)) is True
    assert state["lease_calls"] == []
    assert mock_predict.call_count == 1


def test_warm_components_leases_gpu_coordinator_around_real_loader_and_preserves_mock_fast_path(monkeypatch):
    import core.reranker as reranker_mod

    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "RERANKER_BACKEND", "cross_encoder", raising=False)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto", raising=False)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DTYPE", "auto", raising=False)
    monkeypatch.setattr(cfg, "ENABLE_BM25", True)

    events = []
    lease_calls = []
    lease_state = {"device": "cuda:0"}

    class LoadedEncoder:
        device = _FakeTorchDevice("cuda:0")

        def predict(self, pairs, batch_size=32, show_progress_bar=None):
            events.append(("predict_warmup", list(pairs), batch_size, show_progress_bar))
            return [0.5]

    loaded = LoadedEncoder()

    def real_loader(*, target_device=None, target_dtype=None):
        events.append(("load_reranker", target_device, target_dtype))
        return loaded

    current_fn = lambda dev, dt: None
    sync_fn = lambda model, dev, dt: None

    @contextmanager
    def fake_lease(slot_name, **kwargs):
        lease_calls.append((slot_name, kwargs))
        events.append("lease_enter")
        model = kwargs["load_model"](lease_state["device"], "float16")
        try:
            yield SimpleNamespace(model=model, device=lease_state["device"], dtype="float16")
        finally:
            events.append("lease_exit")

    fake_runtime = ModuleType("core.gpu_runtime")
    fake_runtime.gpu_coordinator = SimpleNamespace(lease=fake_lease)
    fake_runtime.is_torch_model = lambda _m: False
    monkeypatch.setitem(sys.modules, "core.gpu_runtime", fake_runtime)

    monkeypatch.setattr(api, "verify_collection_readiness", lambda: events.append("verify") or {"chunk_count": 3})
    monkeypatch.setattr("core.embedder.embed_texts", lambda texts: events.append("embed") or [[0.0]])
    monkeypatch.setattr("core.generator._get_client", lambda: events.append("client") or object())
    monkeypatch.setattr("core.retriever._get_bm25_index", lambda: events.append("bm25") or ("idx", [], []))
    monkeypatch.setattr(reranker_mod, "_REAL_GET_CROSS_ENCODER", real_loader, raising=False)
    monkeypatch.setattr(reranker_mod, "_get_cross_encoder", real_loader)
    monkeypatch.setattr(reranker_mod, "_current_cross_encoder_for", current_fn, raising=False)
    monkeypatch.setattr(reranker_mod, "_sync_cross_encoder_ready", sync_fn, raising=False)

    result = api._warm_components()
    assert result["reranker"] == "initialized"
    assert events == [
        "verify",
        "embed",
        "client",
        "lease_enter",
        ("load_reranker", "cuda:0", "float16"),
        ("predict_warmup", [("warmup", "warmup")], 1, False),
        "lease_exit",
        "bm25",
    ]
    assert len(lease_calls) == 1
    slot_name, kw = lease_calls[0]
    assert slot_name == "reranker"
    assert kw["configured_device"] == "auto"
    assert kw["configured_dtype"] == "auto"
    assert kw["current_model_fn"] is current_fn
    assert kw["on_model_ready"] is sync_fn
    assert kw["priority"] == 2
    assert kw["release_to_cpu_on_exit"] is False

    # When lease resolves to CPU, load still runs inside lease while 1-pair warmup predict is skipped.
    events.clear()
    lease_calls.clear()
    lease_state["device"] = "cpu"
    assert api._warm_components()["reranker"] == "initialized"
    assert events == [
        "verify",
        "embed",
        "client",
        "lease_enter",
        ("load_reranker", "cpu", "float16"),
        "lease_exit",
        "bm25",
    ]

    # When _get_cross_encoder is monkeypatched (mock fast path), coordinator lease is bypassed for loading.
    events.clear()
    lease_calls.clear()
    mock_predict = Mock(return_value=[0.1])
    monkeypatch.setattr(
        reranker_mod,
        "_get_cross_encoder",
        lambda: events.append("mock_loader") or SimpleNamespace(device="cuda:0", predict=mock_predict),
    )
    assert api._warm_components()["reranker"] == "initialized"
    assert lease_calls == []
    assert events == ["verify", "embed", "client", "mock_loader", "bm25"]
    assert mock_predict.call_count == 1


def test_lazy_device_resolution_skips_deprecated_target_device(monkeypatch):
    monkeypatch.setitem(sys.modules, "core.gpu_runtime", None)

    class DeviceFirstModel:
        device = _FakeTorchDevice("cuda:0")
        dtype = _FakeDtype("torch.float16")

        @property
        def _target_device(self):
            raise AssertionError("deprecated _target_device must not be accessed when .device resolves")

    class InnerDeviceModel:
        device = None
        model = SimpleNamespace(device=_FakeTorchDevice("cuda:0"), dtype=_FakeDtype("torch.float16"))

        @property
        def _target_device(self):
            raise AssertionError("deprecated _target_device must not be accessed when .model.device resolves")

    class LegacyTargetDeviceModel:
        device = None
        model = None
        _target_device = _FakeTorchDevice("cuda:0")

    for model in (DeviceFirstModel(), InnerDeviceModel(), LegacyTargetDeviceModel()):
        assert api._reranker_target_device(model) == "cuda:0"
        rt = bench_mod._collect_runtime_metadata(SimpleNamespace(_cross_encoder=model), mock_cross_encoder=False)
        assert rt["device"] == "cuda:0"


def test_sys_modules_override_and_none_work_when_core_attribute_already_bound(monkeypatch):
    import core as core_pkg

    stale = ModuleType("core.gpu_runtime")
    stale.release_all = Mock(side_effect=AssertionError("stale core.gpu_runtime attribute must not be used"))
    stale.resolve_preload_device = Mock(side_effect=AssertionError("stale core.gpu_runtime attribute must not be used"))
    stale.get_runtime_status = Mock(side_effect=AssertionError("stale core.gpu_runtime attribute must not be used"))
    monkeypatch.setattr(core_pkg, "gpu_runtime", stale, raising=False)

    override_calls = []
    override = ModuleType("core.gpu_runtime")
    override.release_all = lambda: override_calls.append("release")
    override.resolve_preload_device = lambda dev: override_calls.append(("preload", dev)) or "cpu"
    override.get_runtime_status = lambda: {
        "cuda_available": True,
        "slots": {"reranker": {"loaded": True, "resident_device": "cuda:0", "resident_dtype": "float16"}},
    }
    monkeypatch.setitem(sys.modules, "core.gpu_runtime", override)

    # All three consumers must read sys.modules["core.gpu_runtime"] via importlib, never core.gpu_runtime attr.
    assert api._gpu_runtime_module() is override
    api._release_gpu_runtime()
    assert api._reranker_target_device(SimpleNamespace()) == "cuda:0"
    assert preload_model._resolve_preload_device("auto") == "cpu"
    status = bench_mod._gpu_runtime_status()
    assert status["slots"]["reranker"]["resident_device"] == "cuda:0"
    assert override_calls == ["release", ("preload", "auto")]

    # Real snapshot() resident_device / resident_dtype schema populates measure_reranker_latency metadata
    # even when the model stub has no .device / .dtype attributes.
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto", raising=False)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DTYPE", "auto", raising=False)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_BATCH_SIZE", None, raising=False)
    rt = bench_mod._collect_runtime_metadata(
        SimpleNamespace(_cross_encoder=SimpleNamespace(), _cross_encoder_batch_size=lambda device=None: 8 if device != "cpu" else 4),
        mock_cross_encoder=False,
    )
    assert rt["device"] == "cuda:0"
    assert rt["dtype"] == "float16"
    assert rt["batch_size"] == 8

    # Setting sys.modules["core.gpu_runtime"] = None must behave like ImportError even when core.gpu_runtime attr exists.
    monkeypatch.setitem(sys.modules, "core.gpu_runtime", None)
    assert api._gpu_runtime_module() is None
    api._release_gpu_runtime()
    assert preload_model._resolve_preload_device("auto") == "cpu"
    assert bench_mod._gpu_runtime_status() is None


def test_lifespan_shutdown_releases_gpu_runtime_safely(monkeypatch):
    released = []
    fake_runtime = ModuleType("core.gpu_runtime")
    fake_runtime.release_all = lambda: released.append("released")

    monkeypatch.setitem(sys.modules, "core.gpu_runtime", fake_runtime)
    monkeypatch.setattr(cfg, "WARMUP_ON_START", False)
    monkeypatch.setattr(cfg, "MAIL_SCHEDULER_ENABLED", False)
    monkeypatch.setattr(api, "_jobs", None)
    monkeypatch.setattr(api, "validate_chroma_path", lambda path: path)
    monkeypatch.setattr("core.model_clients.close_model_clients", lambda: None)
    monkeypatch.setattr("agents.agent_loop.close_mcp_backend", lambda: None)

    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 200
        assert released == []
    assert released == ["released"]

    # Missing core.gpu_runtime (ImportError) must shut down cleanly without raising.
    monkeypatch.setitem(sys.modules, "core.gpu_runtime", None)
    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 200

    # Active requests guard: do not release while admission.active > 0.
    released.clear()
    monkeypatch.setitem(sys.modules, "core.gpu_runtime", fake_runtime)
    with api.admission.slot():
        with TestClient(api.app) as client:
            assert client.get("/health").status_code == 200
    assert released == []


# ── 3. Provenance & Benchmark Scripts ───────────────────────────────────────


def test_eval_contract_allowlists_gpu_and_batch_settings_without_secrets():
    for key in GPU_PROVENANCE_KEYS:
        assert key in SAFE_CONFIG_FIELDS

    settings = SimpleNamespace(
        EMBEDDING_DEVICE="auto",
        CROSS_ENCODER_DEVICE="auto",
        CROSS_ENCODER_BATCH_SIZE=8,
        EMBEDDING_DTYPE="auto",
        CROSS_ENCODER_DTYPE="float16",
        GPU_VRAM_HEADROOM_MB=256,
        GPU_BULK_EMBED_THRESHOLD=16,
        GPU_EMBEDDING_BATCH_SIZE=16,
        DEEPSEEK_API_KEY="SECRET-VALUE",
    )
    out = effective_config(settings)
    assert out["CROSS_ENCODER_BATCH_SIZE"] == 8
    assert out["EMBEDDING_DTYPE"] == "auto"
    assert out["CROSS_ENCODER_DTYPE"] == "float16"
    assert out["GPU_VRAM_HEADROOM_MB"] == 256
    assert out["GPU_BULK_EMBED_THRESHOLD"] == 16
    assert out["GPU_EMBEDDING_BATCH_SIZE"] == 16
    assert "SECRET-VALUE" not in json.dumps(out)

    # Works when new attributes are absent on legacy settings objects.
    minimal = effective_config(SimpleNamespace(EMBEDDING_DEVICE="cpu"))
    assert minimal["EMBEDDING_DEVICE"] == "cpu"
    assert "CROSS_ENCODER_BATCH_SIZE" not in minimal


def test_paired_acceptance_setting_names_include_gpu_fields(monkeypatch, tmp_path):
    for key in GPU_PROVENANCE_KEYS:
        assert key in paired_mod.SETTING_NAMES

    corpus = tmp_path / "emails.json"
    corpus.write_text("[]", encoding="utf-8")
    gold = tmp_path / "gold.json"
    gold.write_text('[{"id":"a","question":"q","gold_chunk_ids":["c1"]}]', encoding="utf-8")

    fake_cfg = SimpleNamespace(
        DEEPSEEK_BASE_URL="https://example.test/v1",
        EMBEDDING_DEVICE="auto",
        EMBEDDING_DTYPE="auto",
        CROSS_ENCODER_DEVICE="auto",
        CROSS_ENCODER_DTYPE="float16",
        CROSS_ENCODER_BATCH_SIZE=8,
        GPU_VRAM_HEADROOM_MB=256,
        GPU_BULK_EMBED_THRESHOLD=16,
        GPU_EMBEDDING_BATCH_SIZE=16,
    )
    fake_rt = SimpleNamespace(
        cfg=fake_cfg,
        corpus_path=corpus,
        current_index_manifest=lambda: None,
        get_corpus_revision=lambda: "rev-1",
    )
    monkeypatch.setattr(paired_mod, "_source_hashes", lambda _root: {"a.py": "0" * 64})
    monkeypatch.setattr(
        paired_mod.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout="deadbeef\n"),
    )
    meta = paired_mod._metadata(tmp_path, gold, fake_rt, datetime(2026, 11, 2, 12, tzinfo=timezone.utc))
    snapshot = meta["settings"]
    assert snapshot["CROSS_ENCODER_BATCH_SIZE"] == 8
    assert snapshot["EMBEDDING_DTYPE"] == "auto"
    assert snapshot["CROSS_ENCODER_DTYPE"] == "float16"
    assert snapshot["GPU_VRAM_HEADROOM_MB"] == 256
    assert snapshot["GPU_BULK_EMBED_THRESHOLD"] == 16
    assert snapshot["GPU_EMBEDDING_BATCH_SIZE"] == 16

    # Missing GPU attributes degrade safely to None.
    fake_rt.cfg = SimpleNamespace(DEEPSEEK_BASE_URL="https://example.test/v1", EMBEDDING_DEVICE="cpu")
    legacy_snapshot = paired_mod._metadata(tmp_path, gold, fake_rt, datetime(2026, 11, 2, 12, tzinfo=timezone.utc))["settings"]
    assert legacy_snapshot["EMBEDDING_DEVICE"] == "cpu"
    assert legacy_snapshot["CROSS_ENCODER_BATCH_SIZE"] is None


def test_evaluate_context_recall_run_metadata_includes_gpu_settings(monkeypatch, tmp_path):
    gold = tmp_path / "gold.json"
    gold.write_text('[{"question":"q","gold_chunk_ids":["c1"]}]', encoding="utf-8")

    monkeypatch.setattr(cfg, "EMBEDDING_DEVICE", "auto", raising=False)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto", raising=False)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_BATCH_SIZE", 8, raising=False)
    monkeypatch.setattr(cfg, "EMBEDDING_DTYPE", "auto", raising=False)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DTYPE", "float16", raising=False)

    meta = recall_mod._run_metadata(datetime(2026, 11, 2, 12, tzinfo=timezone.utc), gold)
    settings = meta["settings"]
    assert settings["EMBEDDING_DEVICE"] == "auto"
    assert settings["CROSS_ENCODER_DEVICE"] == "auto"
    assert settings["CROSS_ENCODER_BATCH_SIZE"] == 8
    assert settings["EMBEDDING_DTYPE"] == "auto"
    assert settings["CROSS_ENCODER_DTYPE"] == "float16"
    assert "API_KEY" not in json.dumps(meta)


def test_measure_reranker_latency_records_runtime_metadata_for_mock_and_gpu(monkeypatch, tmp_path):
    import core.reranker as reranker_mod

    cases = bench_mod.build_cases([{"question": "budget?", "ground_truth": "Q3 budget approved"}], limit=1, candidate_count=2)

    # 1. Mock cross-encoder path stays compatible and JSON-serializable.
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", getattr(cfg, "ENABLE_RERANKER", False))
    monkeypatch.setattr(cfg, "RERANKER_BACKEND", getattr(cfg, "RERANKER_BACKEND", "cross_encoder"))
    orig_ce = getattr(reranker_mod, "_cross_encoder", None)
    orig_key = getattr(reranker_mod, "_cross_encoder_key", None)
    try:
        monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "cpu", raising=False)
        monkeypatch.setattr(cfg, "CROSS_ENCODER_DTYPE", "auto", raising=False)
        monkeypatch.setattr(cfg, "CROSS_ENCODER_BATCH_SIZE", None, raising=False)
        report = bench_mod.measure_target(
            bench_mod.RERANKER_TARGETS["V7"], cases, runs=1, mock_cross_encoder=True
        )
        assert report["succeeded"] == 1
        assert report["runtime"]["device"] == "mock"
        assert report["runtime"]["dtype"] == "mock"
        assert report["runtime"]["mock_cross_encoder"] is True
        assert isinstance(report["runtime"]["batch_size"], int) and report["runtime"]["batch_size"] >= 1
        json.dumps(report, allow_nan=False)

        # 2. GPU runtime metadata path (real snapshot() resident_device/resident_dtype schema, no extra _get_cross_encoder calls).
        fake_runtime = ModuleType("core.gpu_runtime")
        fake_runtime.get_runtime_status = lambda: {
            "cuda_available": True,
            "slots": {"reranker": {"loaded": True, "resident_device": "cuda:0", "resident_dtype": "float16"}},
        }
        monkeypatch.setitem(sys.modules, "core.gpu_runtime", fake_runtime)
        monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto", raising=False)
        monkeypatch.setattr(cfg, "CROSS_ENCODER_DTYPE", "auto", raising=False)
        monkeypatch.setattr(cfg, "CROSS_ENCODER_BATCH_SIZE", 8, raising=False)

        gpu_model = SimpleNamespace(
            device=_FakeTorchDevice("cuda:0"),
            model=SimpleNamespace(device=_FakeTorchDevice("cuda:0"), dtype=_FakeDtype("torch.float16")),
            predict=lambda pairs, **kw: [float(i) for i in range(len(pairs))],
        )
        reranker_mod._cross_encoder = gpu_model
        monkeypatch.setattr(reranker_mod, "_get_cross_encoder", lambda: gpu_model)

        gpu_report = bench_mod.measure_target(
            bench_mod.RERANKER_TARGETS["V7"], cases, runs=1, mock_cross_encoder=False
        )
        assert gpu_report["succeeded"] == 1
        rt = gpu_report["runtime"]
        assert rt["device"] == "cuda:0"
        assert rt["dtype"] == "float16"
        assert rt["batch_size"] == 8
        assert rt["configured_device"] == "auto"
        assert rt["configured_dtype"] == "auto"
        assert rt["configured_batch_size"] == 8
        assert rt["mock_cross_encoder"] is False
        assert rt["gpu_runtime"]["cuda_available"] is True
        json.dumps(gpu_report, allow_nan=False)

        # 3. main() writes top-level and per-target runtime metadata cleanly.
        output = tmp_path / "reranker_latency.json"
        monkeypatch.setattr(
            bench_mod,
            "load_testset",
            lambda _path: [{"question": "budget?", "ground_truth": "Q3 budget approved"}],
        )
        bench_mod.main(
            ["--versions", "V2,V7", "--limit", "1", "--candidate-count", "2", "--runs", "1",
             "--mock-cross-encoder", "--output", str(output)]
        )
        saved = json.loads(output.read_text(encoding="utf-8"))
        assert saved["runtime"]["device"] == "mock"
        assert saved["runtime"]["dtype"] == "mock"
        assert len(saved["results"]) == 2
        assert "runtime" in saved["results"][1]
    finally:
        reranker_mod._cross_encoder = orig_ce
        if hasattr(reranker_mod, "_cross_encoder_key"):
            reranker_mod._cross_encoder_key = orig_key
        reranker_mod.reset_circuit_breaker()


# ── 4. .env.example & Python 3.10 AST compatibility ─────────────────────────


def test_env_example_documents_gpu_settings_with_safe_cpu_defaults():
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    entries = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        entries[key.strip()] = value.strip()

    assert entries["EMBEDDING_DEVICE"] == "cpu"
    assert entries["CROSS_ENCODER_DEVICE"] == "cpu"
    assert entries["EMBEDDING_DTYPE"] == "auto"
    assert entries["CROSS_ENCODER_DTYPE"] == "auto"
    assert entries["CROSS_ENCODER_BATCH_SIZE"] == ""
    assert entries["GPU_VRAM_HEADROOM_MB"] == "256"
    assert entries["GPU_BULK_EMBED_THRESHOLD"] == "16"
    assert entries["GPU_EMBEDDING_BATCH_SIZE"] == "16"


def test_gpu_wiring_files_parse_under_python_310_ast():
    owned_py_files = (
        "api/main.py",
        "scripts/preload_model.py",
        "agents/eval_contract.py",
        "scripts/paired_acceptance.py",
        "scripts/evaluate_context_recall.py",
        "scripts/measure_reranker_latency.py",
        "tests/test_perf_gpu_wiring.py",
    )
    for rel in owned_py_files:
        source = (ROOT / rel).read_text(encoding="utf-8")
        ast.parse(source, filename=rel, feature_version=(3, 10))
