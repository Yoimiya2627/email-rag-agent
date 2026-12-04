"""Offline unit & stress tests for Phase 2 GPU runtime, embedder, and reranker."""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import config.settings as cfg
from agents.runtime import RunContext, use_run_context
from core import embedder, gpu_runtime, reranker
from models.schemas import SearchResult

ROOT = Path(__file__).resolve().parents[1]
OWNED_FILES = (
    ROOT / "config" / "settings.py",
    ROOT / "core" / "gpu_runtime.py",
    ROOT / "core" / "embedder.py",
    ROOT / "core" / "reranker.py",
    ROOT / "tests" / "test_perf_gpu_runtime.py",
)


def _search_result(cid: str, content: str, score: float = 0.1) -> SearchResult:
    return SearchResult(
        chunk_id=cid,
        email_id=f"email-{cid}",
        content=content,
        score=score,
        metadata={"subject": f"subj-{cid}"},
    )


class FakeGPUEnvironment:
    """Stateful fake CUDA runtime tracking per-model VRAM residency and WDDM budgets."""

    def __init__(
        self,
        *,
        total_mb: float = 4096.0,
        base_free_mb: float = 3305.0,
        model_footprint_mb: float = 1150.0,
        cached_free_mb: float = 0.0,
        device_count: int = 1,
        cuda_available: bool = True,
        mps_available: bool = False,
    ) -> None:
        self.lock = threading.Lock()
        self.total_mb = float(total_mb)
        self.base_free_mb = float(base_free_mb)
        self.model_footprint_mb = float(model_footprint_mb)
        self.cached_free_mb = float(cached_free_mb)
        self.device_count = int(device_count)
        self.cuda_available = bool(cuda_available)
        self.mps_available = bool(mps_available)
        self.resident_models: set[int] = set()
        self.max_simultaneous_gpu_models = 0
        self.empty_cache_calls = 0
        self.events: list[tuple] = []

    def mark_resident(self, model_id: int, on_gpu: bool) -> None:
        with self.lock:
            if on_gpu:
                self.resident_models.add(model_id)
                if len(self.resident_models) > self.max_simultaneous_gpu_models:
                    self.max_simultaneous_gpu_models = len(self.resident_models)
            else:
                self.resident_models.discard(model_id)

    def mem_get_info(self, idx: int = 0) -> tuple[int, int]:
        mib = 1024 * 1024
        with self.lock:
            used = len(self.resident_models) * self.model_footprint_mb
            free_mb = max(0.0, self.base_free_mb - used - self.cached_free_mb)
            return int(free_mb * mib), int(self.total_mb * mib)

    def memory_allocated(self, idx: int = 0) -> int:
        mib = 1024 * 1024
        with self.lock:
            return int(len(self.resident_models) * self.model_footprint_mb * mib)

    def memory_reserved(self, idx: int = 0) -> int:
        mib = 1024 * 1024
        with self.lock:
            return int((len(self.resident_models) * self.model_footprint_mb + self.cached_free_mb) * mib)

    def empty_cache(self) -> None:
        with self.lock:
            self.empty_cache_calls += 1

    def make_torch_module(self) -> ModuleType:
        mod = ModuleType("torch")
        mod.float16 = "torch.float16"
        mod.float32 = "torch.float32"
        mod.bfloat16 = "torch.bfloat16"

        class FakeOOMError(RuntimeError):
            pass

        mod.OutOfMemoryError = FakeOOMError
        mod.set_num_threads = lambda n: self.events.append(("set_num_threads", n))
        mod.cuda = SimpleNamespace(
            is_available=lambda: self.cuda_available,
            device_count=lambda: self.device_count if self.cuda_available else 0,
            get_device_name=lambda idx=0: f"Fake RTX ({int(self.total_mb)} MiB)",
            mem_get_info=self.mem_get_info,
            memory_allocated=self.memory_allocated,
            memory_reserved=self.memory_reserved,
            empty_cache=self.empty_cache,
            ipc_collect=lambda: None,
            OutOfMemoryError=FakeOOMError,
        )
        mod.backends = SimpleNamespace(
            mps=SimpleNamespace(is_available=lambda: self.mps_available)
        )
        return mod


class FakeTorchEmbedModel:
    """Stateful fake SentenceTransformer that enforces strict single-device execution."""

    def __init__(
        self,
        env: FakeGPUEnvironment,
        name: str,
        *,
        device: str = "cpu",
        revision: str | None = None,
        local_files_only: bool = False,
        model_kwargs: dict | None = None,
        commit_hash: str = "commit-bge-m3-deadbeef",
        oom_predicate=None,
        encode_delay: float = 0.0,
    ) -> None:
        self.env = env
        self.name = name
        self.device = str(device).lower()
        raw_dtype = (model_kwargs or {}).get("torch_dtype", "torch.float32")
        self.dtype = str(raw_dtype).replace("torch.", "")
        self.init_kwargs = {
            "device": device,
            "revision": revision,
            "local_files_only": local_files_only,
            "model_kwargs": model_kwargs,
        }
        self._modules = [
            SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace(_commit_hash=commit_hash)))
        ]
        self.oom_predicate = oom_predicate
        self.encode_delay = encode_delay
        self.active_calls = 0
        self.move_history: list[tuple[str, str | None]] = []
        self.encode_history: list[tuple[str, str, int, int]] = []
        self._guard = threading.Lock()
        self.env.mark_resident(id(self), self.device.startswith("cuda"))

    def __getitem__(self, idx: int):
        return self._modules[idx]

    def parameters(self):
        return iter([SimpleNamespace(device=self.device, dtype=f"torch.{self.dtype}")])

    def to(self, device, dtype=None):
        with self._guard:
            if self.active_calls > 0:
                raise AssertionError(
                    f"Cross-device race: moved embedder while active_calls={self.active_calls}"
                )
            self.device = str(device).lower()
            if dtype is not None:
                self.dtype = str(dtype).replace("torch.", "")
            self.move_history.append((self.device, self.dtype))
            self.env.mark_resident(id(self), self.device.startswith("cuda"))
        return self

    def encode(self, texts, *, batch_size: int = 32, normalize_embeddings: bool = True, show_progress_bar: bool = False):
        with self._guard:
            self.active_calls += 1
            cur_device, cur_dtype = self.device, self.dtype
        try:
            if cur_device == "cpu" and cur_dtype != "float32":
                raise AssertionError(f"CPU execution forbidden in half precision: {cur_dtype}")
            self.encode_history.append((cur_device, cur_dtype, batch_size, len(texts)))
            if self.oom_predicate is not None and self.oom_predicate(cur_device, cur_dtype, batch_size):
                raise RuntimeError("CUDA out of memory. Tried to allocate 256.00 MiB")
            if self.encode_delay > 0:
                time.sleep(self.encode_delay)
            if cur_dtype == "float16":
                # Simulate sentence-transformers 5.4.1 FP16 output with slight L2 norm drift.
                vecs = np.array([[0.6, 0.8, 0.0, 0.0] for _ in texts], dtype=np.float16)
                vecs = (vecs * np.float16(1.0004)).astype(np.float16)
                return vecs
            return np.array([[0.6, 0.8, 0.0, 0.0] for _ in texts], dtype=np.float32)
        finally:
            with self._guard:
                assert (self.device, self.dtype) == (cur_device, cur_dtype), (
                    f"Device/dtype mutated during encode: {(cur_device, cur_dtype)} -> {(self.device, self.dtype)}"
                )
                self.active_calls -= 1


class FakeTorchCrossEncoder:
    """Stateful fake CrossEncoder with activation_fn and strict single-device checks."""

    def __init__(
        self,
        env: FakeGPUEnvironment,
        name: str,
        *,
        device: str = "cpu",
        max_length: int | None = None,
        local_files_only: bool = False,
        model_kwargs: dict | None = None,
        oom_predicate=None,
        predict_delay: float = 0.0,
    ) -> None:
        self.env = env
        self.name = name
        self.device = str(device).lower()
        raw_dtype = (model_kwargs or {}).get("torch_dtype", "torch.float32")
        self.dtype = str(raw_dtype).replace("torch.", "")
        self.init_kwargs = {
            "device": device,
            "max_length": max_length,
            "local_files_only": local_files_only,
            "model_kwargs": model_kwargs,
        }
        self.activation_fn = lambda logits: logits
        self.oom_predicate = oom_predicate
        self.predict_delay = predict_delay
        self.active_calls = 0
        self.move_history: list[tuple[str, str | None]] = []
        self.predict_history: list[tuple[str, str, int, int]] = []
        self._guard = threading.Lock()
        self.env.mark_resident(id(self), self.device.startswith("cuda"))

    def parameters(self):
        return iter([SimpleNamespace(device=self.device, dtype=f"torch.{self.dtype}")])

    def to(self, device, dtype=None):
        with self._guard:
            if self.active_calls > 0:
                raise AssertionError(
                    f"Cross-device race: moved reranker while active_calls={self.active_calls}"
                )
            self.device = str(device).lower()
            if dtype is not None:
                self.dtype = str(dtype).replace("torch.", "")
            self.move_history.append((self.device, self.dtype))
            self.env.mark_resident(id(self), self.device.startswith("cuda"))
        return self

    def predict(self, pairs, batch_size: int = 32, show_progress_bar: bool = False):
        with self._guard:
            self.active_calls += 1
            cur_device, cur_dtype = self.device, self.dtype
        try:
            if cur_device == "cpu" and cur_dtype != "float32":
                raise AssertionError(f"CPU rerank forbidden in half precision: {cur_dtype}")
            self.predict_history.append((cur_device, cur_dtype, batch_size, len(pairs)))
            if self.oom_predicate is not None and self.oom_predicate(cur_device, cur_dtype, batch_size):
                raise RuntimeError("CUDA out of memory. Tried to allocate 128.00 MiB")
            if self.predict_delay > 0:
                time.sleep(self.predict_delay)
            return [float(len(doc)) / 10.0 for _, doc in pairs]
        finally:
            with self._guard:
                assert (self.device, self.dtype) == (cur_device, cur_dtype), (
                    f"Device/dtype mutated during predict: {(cur_device, cur_dtype)} -> {(self.device, self.dtype)}"
                )
                self.active_calls -= 1


@pytest.fixture(autouse=True)
def _clean_gpu_singletons(monkeypatch):
    gpu_runtime.gpu_coordinator.reset()
    monkeypatch.setattr(embedder, "_model", None)
    monkeypatch.setattr(embedder, "_model_key", None)
    monkeypatch.setattr(embedder, "_model_identity", None)
    monkeypatch.setattr(embedder, "_resolved_commit_hash", None)
    monkeypatch.setattr(embedder, "_resolved_commit_identity", None)
    monkeypatch.setattr(reranker, "_cross_encoder", None)
    monkeypatch.setattr(reranker, "_cross_encoder_key", None)
    monkeypatch.setattr(reranker, "_cross_encoder_identity", None)
    reranker.reset_circuit_breaker()
    monkeypatch.setattr(cfg, "EMBEDDING_DEVICE", "cpu")
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "cpu")
    monkeypatch.setattr(cfg, "EMBEDDING_DTYPE", "auto")
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DTYPE", "auto")
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", None)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_MODEL_REVISION", None, raising=False)
    monkeypatch.setattr(cfg, "CROSS_ENCODER_BATCH_SIZE", None)
    monkeypatch.setattr(cfg, "EMBEDDING_BATCH_SIZE", 32)
    monkeypatch.setattr(cfg, "EMBEDDING_CPU_THREADS", 0)
    monkeypatch.setattr(cfg, "GPU_VRAM_HEADROOM_MB", 256)
    monkeypatch.setattr(cfg, "GPU_BULK_EMBED_THRESHOLD", 16)
    monkeypatch.setattr(cfg, "GPU_EMBEDDING_BATCH_SIZE", 16)
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "RERANKER_BACKEND", "cross_encoder")
    yield
    gpu_runtime.gpu_coordinator.reset()
    reranker.reset_circuit_breaker()


# ── 1. Zero top-level torch import, no-torch CI safety & Python 3.10 AST ─────


def test_gpu_runtime_has_zero_top_level_torch_import_and_works_without_torch(monkeypatch):
    source = (ROOT / "core" / "gpu_runtime.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="core/gpu_runtime.py", feature_version=(3, 10))
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = [alias.name.split(".")[0] for alias in node.names]
            assert "torch" not in names and "numpy" not in names
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            assert top not in {"torch", "numpy"}

    # Simulate CI environment with torch completely absent (sys.modules["torch"] = None).
    monkeypatch.setitem(sys.modules, "torch", None)
    assert gpu_runtime.resolve_preload_device(None) == "cpu"
    assert gpu_runtime.resolve_preload_device("") == "cpu"
    assert gpu_runtime.resolve_preload_device("cpu") == "cpu"
    assert gpu_runtime.resolve_preload_device("auto") == "cpu"
    assert gpu_runtime.resolve_preload_device("cuda") == "cpu"
    assert gpu_runtime.resolve_device_and_dtype("cpu", "auto") == ("cpu", "float32")
    assert gpu_runtime.resolve_device_and_dtype("auto", "auto") == ("cpu", "float32")
    assert gpu_runtime.resolve_device_and_dtype("cuda", "float16") == ("cpu", "float32")
    assert gpu_runtime.available_vram_mb() is None
    assert gpu_runtime.total_vram_mb() is None
    assert gpu_runtime.is_oom_error(RuntimeError("CUDA out of memory")) is True
    assert gpu_runtime.is_oom_error(ValueError("not oom")) is False
    gpu_runtime.clear_cuda_cache()
    gpu_runtime.release_all()
    status = gpu_runtime.get_runtime_status()
    assert status["torch_installed"] is False
    assert status["cuda_available"] is False
    assert status["available_vram_mb"] is None

    # Minimal SimpleNamespace test stub (matching tests/test_index_encoding_options.py).
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    assert gpu_runtime.resolve_device_and_dtype("auto", "auto") == ("cpu", "float32")
    assert gpu_runtime.resolve_device_and_dtype("cuda:0", "auto") == ("cpu", "float32")
    assert gpu_runtime.available_vram_mb() is None
    assert gpu_runtime.get_runtime_status()["cuda_available"] is False


def test_python310_ast_and_settings_getenv_contract():
    for path in OWNED_FILES:
        src = path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(path), feature_version=(3, 10))

    # Every new setting must use os.getenv(...) so run_portfolio_eval.py strips it.
    settings_text = (ROOT / "config" / "settings.py").read_text(encoding="utf-8")
    env_keys = set(re.findall(r'os\.getenv\([\s]*[\'\"]([^\'\"]+)', settings_text))
    expected_keys = {
        "CROSS_ENCODER_BATCH_SIZE",
        "EMBEDDING_DTYPE",
        "CROSS_ENCODER_DTYPE",
        "GPU_VRAM_HEADROOM_MB",
        "GPU_BULK_EMBED_THRESHOLD",
        "GPU_EMBEDDING_BATCH_SIZE",
    }
    assert expected_keys <= env_keys
    assert cfg.EMBEDDING_DEVICE == "cpu"
    assert cfg.CROSS_ENCODER_DEVICE == "cpu"
    assert cfg.CROSS_ENCODER_BATCH_SIZE is None
    assert cfg.EMBEDDING_DTYPE == "auto"
    assert cfg.CROSS_ENCODER_DTYPE == "auto"
    assert cfg.GPU_VRAM_HEADROOM_MB == 256
    assert cfg.GPU_BULK_EMBED_THRESHOLD == 16
    assert cfg.GPU_EMBEDDING_BATCH_SIZE == 16


# ── 2. Device & dtype resolution ─────────────────────────────────────────────


def test_device_and_dtype_resolution_rules(monkeypatch, caplog):
    # CPU configured: NEVER imports torch and ALWAYS coerces half precision to float32.
    import_called = []

    def fail_if_imported():
        import_called.append(True)
        raise AssertionError("torch must not be imported when device is cpu")

    monkeypatch.setattr(gpu_runtime, "_import_torch", fail_if_imported)
    assert gpu_runtime.resolve_device_and_dtype("cpu", "auto", role="embedder") == ("cpu", "float32")
    assert gpu_runtime.resolve_device_and_dtype("", "auto", role="embedder") == ("cpu", "float32")
    assert gpu_runtime.resolve_device_and_dtype(None, "float16", role="embedder") == ("cpu", "float32")
    assert gpu_runtime.resolve_device_and_dtype("cpu", "bfloat16", role="reranker") == ("cpu", "float32")
    assert gpu_runtime.resolve_preload_device("auto") == "cpu"
    assert gpu_runtime.resolve_preload_device("cpu") == "cpu"
    assert import_called == []

    # Restore real lazy importer and install fake CUDA runtime.
    monkeypatch.undo()
    env = FakeGPUEnvironment(total_mb=4096.0, base_free_mb=2200.0, device_count=1)
    monkeypatch.setitem(sys.modules, "torch", env.make_torch_module())

    assert gpu_runtime.resolve_device_and_dtype("auto", "auto", role="reranker") == ("cuda", "float16")
    assert gpu_runtime.resolve_device_and_dtype("cuda", "auto", role="reranker") == ("cuda", "float16")
    assert gpu_runtime.resolve_device_and_dtype("cuda:0", "float32", role="reranker") == ("cuda:0", "float32")
    assert gpu_runtime.resolve_device_and_dtype("cuda:0", "fp16", role="reranker") == ("cuda:0", "float16")
    assert gpu_runtime.resolve_preload_device("auto") == "cpu"
    assert gpu_runtime.resolve_preload_device("cuda") == "cuda"
    assert gpu_runtime.resolve_preload_device("cuda:0") == "cuda:0"

    # Out-of-range GPU index falls back to CPU with warning.
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert gpu_runtime.resolve_device_and_dtype("cuda:2", "auto", role="reranker") == ("cpu", "float32")
        assert gpu_runtime.resolve_preload_device("cuda:2") == "cpu"
    assert any("unavailable" in rec.message.lower() for rec in caplog.records)

    # Low VRAM fallback for both "auto" and explicit "cuda".
    env.base_free_mb = 1000.0
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert gpu_runtime.resolve_device_and_dtype("auto", "auto", role="reranker", require_vram_mb=1356) == (
            "cpu",
            "float32",
        )
        assert gpu_runtime.resolve_device_and_dtype("cuda", "auto", role="reranker", require_vram_mb=1356) == (
            "cpu",
            "float32",
        )
    assert len([r for r in caplog.records if "insufficient free vram" in r.message.lower()]) == 2

    # Unavailable CUDA + available MPS.
    env.cuda_available = False
    env.mps_available = True
    assert gpu_runtime.resolve_device_and_dtype("auto", "auto") == ("mps", "float32")
    assert gpu_runtime.resolve_device_and_dtype("mps", "float16") == ("mps", "float16")
    assert gpu_runtime.resolve_preload_device("mps") == "mps"
    assert gpu_runtime.resolve_device_and_dtype("cuda", "auto") == ("cpu", "float32")


# ── 3. Post-context VRAM math & <=6GB WDDM exclusivity vs 12GB co-residency ──


def test_available_vram_mb_adds_pytorch_free_cached_blocks(monkeypatch):
    mib = 1024 * 1024
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            mem_get_info=lambda idx=0: (1100 * mib, 4096 * mib),
            memory_reserved=lambda idx=0: 500 * mib,
            memory_allocated=lambda idx=0: 200 * mib,
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    # 1100 MiB driver free + (500 - 200) MiB cached free = 1400 MiB.
    assert gpu_runtime.available_vram_mb("cuda") == pytest.approx(1400.0)
    assert gpu_runtime.total_vram_mb("cuda") == pytest.approx(4096.0)

    # Guard against reserved < allocated (clamped to 0).
    fake_torch.cuda.memory_reserved = lambda idx=0: 100 * mib
    fake_torch.cuda.memory_allocated = lambda idx=0: 250 * mib
    assert gpu_runtime.available_vram_mb("cuda") == pytest.approx(1100.0)


@pytest.mark.parametrize(
    "total_mb,base_free_mb,expect_eviction",
    [
        # RTX 3050 4GB under Windows WDDM: mem_get_info() reports ~3305 MiB free (~2155 MiB
        # even after loading Model 1), yet <=6144 MiB MUST strictly enforce single-slot eviction!
        (4096.0, 3305.0, True),
        # 6GB GPU boundary (<= 6144 MiB) MUST also enforce single-slot eviction.
        (6144.0, 5000.0, True),
        # 12GB GPU (> 6144 MiB) with 9000 MiB free permits co-residency without evicting slot 1!
        (12288.0, 10150.0, False),
    ],
)
def test_wddm_4gb_enforces_single_slot_eviction_while_12gb_allows_coresidency(
    monkeypatch, total_mb, base_free_mb, expect_eviction
):
    env = FakeGPUEnvironment(total_mb=total_mb, base_free_mb=base_free_mb, model_footprint_mb=1150.0)
    monkeypatch.setitem(sys.modules, "torch", env.make_torch_module())

    st_mod = ModuleType("sentence_transformers")
    created_embed: list[FakeTorchEmbedModel] = []
    created_ce: list[FakeTorchCrossEncoder] = []

    def make_st(name, **kwargs):
        m = FakeTorchEmbedModel(env, name, **kwargs)
        created_embed.append(m)
        return m

    def make_ce(name, **kwargs):
        m = FakeTorchCrossEncoder(env, name, **kwargs)
        created_ce.append(m)
        return m

    st_mod.SentenceTransformer = make_st
    st_mod.CrossEncoder = make_ce
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

    monkeypatch.setattr(cfg, "EMBEDDING_DEVICE", "auto")
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto")
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)

    # Step 1: Load embedder on GPU while reranker is disabled (e.g. V2).
    vecs_v2 = embedder.embed_texts(["query-v2"])
    assert len(created_embed) == 1
    assert created_embed[0].device == "cuda"
    assert created_embed[0].dtype == "float16"
    # FP16 output from FakeTorchEmbedModel had norm ~1.0004; embed_texts re-normalizes to unit norm in FP32!
    assert np.linalg.norm(np.asarray(vecs_v2[0], dtype=np.float32)) == pytest.approx(1.0, abs=1e-6)

    # Confirm post-slot-1 mem_get_info free VRAM is still high (2155 MiB on 4GB WDDM!).
    assert gpu_runtime.available_vram_mb("cuda") >= 2150.0

    # Step 2: Flip ENABLE_RERANKER=True and invoke reranker (e.g. V7).
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    results = [_search_result("a", "short"), _search_result("b", "much longer relevant text")]
    reranked = reranker.rerank("query", results, top_n=2)
    assert [r.chunk_id for r in reranked] == ["b", "a"]
    assert len(created_ce) == 1
    assert created_ce[0].device == "cuda"
    assert created_ce[0].dtype == "float16"
    assert created_ce[0].predict_history[-1][2] == 8  # GPU default bs=8

    if expect_eviction:
        assert created_embed[0].device == "cpu"
        assert created_embed[0].dtype == "float16"  # Parked FP16 in RAM!
        assert env.max_simultaneous_gpu_models == 1
        assert env.empty_cache_calls >= 1
    else:
        assert created_embed[0].device == "cuda"
        assert created_embed[0].dtype == "float16"
        assert env.max_simultaneous_gpu_models == 2


# ── 4. Mid-process ENABLE_RERANKER False -> True & revision preservation ────


def test_midprocess_enable_reranker_evicts_embedder_keeps_model_and_revision_intact(monkeypatch):
    env = FakeGPUEnvironment(total_mb=4096.0, base_free_mb=3305.0, model_footprint_mb=1150.0)
    monkeypatch.setitem(sys.modules, "torch", env.make_torch_module())
    st_mod = ModuleType("sentence_transformers")
    embed_models: list[FakeTorchEmbedModel] = []
    ce_models: list[FakeTorchCrossEncoder] = []
    st_mod.SentenceTransformer = lambda name, **kw: (
        embed_models.append(FakeTorchEmbedModel(env, name, commit_hash="sha-bge-m3-pinned", **kw))
        or embed_models[-1]
    )
    st_mod.CrossEncoder = lambda name, **kw: (
        ce_models.append(FakeTorchCrossEncoder(env, name, **kw)) or ce_models[-1]
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

    monkeypatch.setattr(cfg, "EMBEDDING_DEVICE", "auto")
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto")
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", None)
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)

    # V2 run: embedder uses GPU FP16 and caches resolved commit hash.
    vecs = embedder.embed_texts(["budget review"])
    assert len(vecs) == 1
    assert embedder._model is embed_models[0]
    assert embedder.resolved_model_revision() == "sha-bge-m3-pinned"
    assert embed_models[0].device == "cuda"

    # Flip ENABLE_RERANKER mid-process -> reranker claims GPU, evicts embedder to CPU.
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    out = reranker.rerank("budget", [_search_result("1", "a"), _search_result("2", "long budget")], top_n=2)
    assert out[0].chunk_id == "2"

    # Embedder stays alive (never set to None), parked in FP16 on CPU, revision intact!
    assert embedder._model is embed_models[0]
    assert embed_models[0].device == "cpu"
    assert embed_models[0].dtype == "float16"
    assert embedder.resolved_model_revision() == "sha-bge-m3-pinned"

    # Even if config._commit_hash becomes unreadable after offload, cached hash persists!
    embed_models[0]._modules[0].auto_model.config._commit_hash = None
    assert embedder.resolved_model_revision() == "sha-bge-m3-pinned"

    # Next single-query embed (ENABLE_RERANKER=True) casts parked FP16 -> CPU FP32
    # without evicting reranker from CUDA or reloading from disk!
    embedder.embed_texts(["single query while reranker active"])
    assert len(embed_models) == 1  # Zero disk reload!
    assert embed_models[0].device == "cpu"
    assert embed_models[0].dtype == "float32"
    assert ce_models[0].device == "cuda"
    assert env.max_simultaneous_gpu_models == 1


# ── 5. Bulk embed GPU lease, bs=16, finally release & timeout CPU fallback ───


def test_bulk_embed_evicts_reranker_uses_bs16_and_releases_in_finally(monkeypatch):
    env = FakeGPUEnvironment(total_mb=4096.0, base_free_mb=3305.0, model_footprint_mb=1150.0)
    monkeypatch.setitem(sys.modules, "torch", env.make_torch_module())
    st_mod = ModuleType("sentence_transformers")
    embed_models: list[FakeTorchEmbedModel] = []
    ce_models: list[FakeTorchCrossEncoder] = []
    st_mod.SentenceTransformer = lambda name, **kw: (
        embed_models.append(FakeTorchEmbedModel(env, name, **kw)) or embed_models[-1]
    )
    st_mod.CrossEncoder = lambda name, **kw: (
        ce_models.append(FakeTorchCrossEncoder(env, name, **kw)) or ce_models[-1]
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

    monkeypatch.setattr(cfg, "EMBEDDING_DEVICE", "auto")
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto")
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "EMBEDDING_BATCH_SIZE", 32)
    monkeypatch.setattr(cfg, "GPU_EMBEDDING_BATCH_SIZE", 16)
    monkeypatch.setattr(cfg, "GPU_BULK_EMBED_THRESHOLD", 16)

    # Warm reranker onto GPU FP16 first.
    reranker.rerank("q", [_search_result("1", "x"), _search_result("2", "yy")], top_n=2)
    assert ce_models[0].device == "cuda"

    # Bulk embed (>= 16 texts): evicts reranker (keeping _cross_encoder alive!),
    # runs on CUDA FP16 with bs=16, then offloads embedder back to CPU in finally:.
    bulk_texts = [f"chunk {i}" for i in range(20)]
    vecs = embedder.embed_texts(bulk_texts)
    assert len(vecs) == 20
    assert reranker._cross_encoder is ce_models[0]  # Never set to None!
    assert ce_models[0].device == "cpu"
    assert ce_models[0].dtype == "float16"
    assert embed_models[0].encode_history[-1] == ("cuda", "float16", 16, 20)
    # In finally:, embedder was offloaded back to CPU (parked FP16) + empty_cache()!
    assert embed_models[0].device == "cpu"
    assert embed_models[0].dtype == "float16"
    assert env.max_simultaneous_gpu_models == 1

    # Explicit smaller EMBEDDING_BATCH_SIZE=8 is honored on CUDA bulk (min(8, 16) = 8).
    monkeypatch.setattr(cfg, "EMBEDDING_BATCH_SIZE", 8)
    embedder.embed_texts(bulk_texts)
    assert len(embed_models) == 1  # Moved in-place, never reloaded from disk!
    assert embed_models[0].encode_history[-1] == ("cuda", "float16", 8, 20)
    assert embed_models[0].device == "cpu"

    # Next rerank moves reranker back to CUDA FP16 without disk reload!
    reranker.rerank("q", [_search_result("1", "x"), _search_result("2", "yy")], top_n=2)
    assert len(ce_models) == 1
    assert ce_models[0].device == "cuda"
    assert ce_models[0].dtype == "float16"


def test_bulk_embed_falls_back_to_cpu_fp32_when_reranker_busy_past_timeout(monkeypatch):
    env = FakeGPUEnvironment(total_mb=4096.0, base_free_mb=3305.0, model_footprint_mb=1150.0)
    monkeypatch.setitem(sys.modules, "torch", env.make_torch_module())
    st_mod = ModuleType("sentence_transformers")
    embed_models: list[FakeTorchEmbedModel] = []
    ce_started = threading.Event()
    ce_release = threading.Event()

    class BlockingCrossEncoder(FakeTorchCrossEncoder):
        def predict(self, pairs, batch_size: int = 32, show_progress_bar: bool = False):
            ce_started.set()
            assert ce_release.wait(timeout=3.0), "test did not release blocking rerank"
            return super().predict(pairs, batch_size=batch_size, show_progress_bar=show_progress_bar)

    ce_models: list[BlockingCrossEncoder] = []
    st_mod.SentenceTransformer = lambda name, **kw: (
        embed_models.append(FakeTorchEmbedModel(env, name, **kw)) or embed_models[-1]
    )
    st_mod.CrossEncoder = lambda name, **kw: (
        ce_models.append(BlockingCrossEncoder(env, name, **kw)) or ce_models[-1]
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

    monkeypatch.setattr(cfg, "EMBEDDING_DEVICE", "auto")
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto")
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "GPU_BULK_EMBED_THRESHOLD", 4)
    monkeypatch.setattr(cfg, "EMBEDDING_BATCH_SIZE", 12)

    with ThreadPoolExecutor(max_workers=2) as pool:
        ce_future = pool.submit(
            reranker.rerank,
            "q",
            [_search_result("1", "a"), _search_result("2", "bb")],
            2,
        )
        try:
            assert ce_started.wait(timeout=2.0)
            # Short RunContext deadline expires wait budget -> falls back to CPU FP32 cleanly!
            run = RunContext(deadline=time.monotonic() + 0.08)
            with use_run_context(run):
                vecs = embedder.embed_texts(["t1", "t2", "t3", "t4", "t5"])
            assert len(vecs) == 5
            assert embed_models[0].encode_history[-1] == ("cpu", "float32", 12, 5)
            assert ce_models[0].device == "cuda"
        finally:
            ce_release.set()
        ce_future.result(timeout=3.0)


# ── 6. Concurrent serving + bulk stress test (zero deadlock / zero race) ─────


def test_concurrent_single_query_gpu_rerank_and_bulk_embed_stress(monkeypatch):
    env = FakeGPUEnvironment(total_mb=4096.0, base_free_mb=3305.0, model_footprint_mb=1150.0)
    monkeypatch.setitem(sys.modules, "torch", env.make_torch_module())
    st_mod = ModuleType("sentence_transformers")
    embed_models: list[FakeTorchEmbedModel] = []
    ce_models: list[FakeTorchCrossEncoder] = []
    st_mod.SentenceTransformer = lambda name, **kw: (
        embed_models.append(FakeTorchEmbedModel(env, name, encode_delay=0.004, **kw)) or embed_models[-1]
    )
    st_mod.CrossEncoder = lambda name, **kw: (
        ce_models.append(FakeTorchCrossEncoder(env, name, predict_delay=0.004, **kw)) or ce_models[-1]
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

    monkeypatch.setattr(cfg, "EMBEDDING_DEVICE", "auto")
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto")
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "GPU_BULK_EMBED_THRESHOLD", 8)
    monkeypatch.setattr(cfg, "GPU_EMBEDDING_BATCH_SIZE", 16)

    candidates = [_search_result(f"c{i}", "x" * (10 + i * 5)) for i in range(6)]
    bulk_batch = [f"bulk-doc-{i}" for i in range(10)]

    def run_single_queries():
        for i in range(12):
            out = embedder.embed_texts([f"q-{i}"])
            assert len(out) == 1

    def run_reranks():
        for i in range(12):
            out = reranker.rerank(f"q-{i}", candidates, top_n=3)
            assert [r.chunk_id for r in out] == ["c5", "c4", "c3"]

    def run_bulk_embeds():
        for _ in range(4):
            out = embedder.embed_texts(bulk_batch)
            assert len(out) == 10

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(run_single_queries),
            pool.submit(run_single_queries),
            pool.submit(run_reranks),
            pool.submit(run_bulk_embeds),
        ]
        for fut in futs:
            fut.result(timeout=15.0)

    # Strict 4GB single-slot exclusivity held across every single concurrent op!
    assert env.max_simultaneous_gpu_models == 1
    assert len(embed_models) == 1
    assert len(ce_models) == 1
    assert reranker.get_circuit_breaker_state()["consecutive_failures"] == 0
    # After all calls finish, coordinator refcounts return to 0.
    snap = gpu_runtime.gpu_coordinator.snapshot()
    assert snap["embedder"]["busy"] == 0 and snap["embedder"]["transitioning"] is False
    assert snap["reranker"]["busy"] == 0 and snap["reranker"]["transitioning"] is False
    assert snap["embedder"]["pending_device"] is None
    assert snap["reranker"]["pending_device"] is None


def test_concurrent_cold_and_cpu_parked_cuda_transitions_never_coreside_on_4gb(monkeypatch):
    """Regression for DEFECT-1: two CPU-parked or cold slots racing to CUDA on <=6 GiB GPU."""
    env = FakeGPUEnvironment(total_mb=4096.0, base_free_mb=3305.0, model_footprint_mb=1150.0)
    monkeypatch.setitem(sys.modules, "torch", env.make_torch_module())

    class SlowTransitionEmbedModel(FakeTorchEmbedModel):
        def to(self, device, dtype=None):
            if str(device).lower().startswith("cuda"):
                time.sleep(0.035)
            return super().to(device, dtype=dtype)

    class SlowTransitionCrossEncoder(FakeTorchCrossEncoder):
        def to(self, device, dtype=None):
            if str(device).lower().startswith("cuda"):
                time.sleep(0.035)
            return super().to(device, dtype=dtype)

    embed_models: list[SlowTransitionEmbedModel] = []
    ce_models: list[SlowTransitionCrossEncoder] = []

    def make_st(name, **kw):
        if str(kw.get("device", "")).lower().startswith("cuda"):
            time.sleep(0.035)
        m = SlowTransitionEmbedModel(env, name, encode_delay=0.015, **kw)
        embed_models.append(m)
        return m

    def make_ce(name, **kw):
        if str(kw.get("device", "")).lower().startswith("cuda"):
            time.sleep(0.035)
        m = SlowTransitionCrossEncoder(env, name, predict_delay=0.015, **kw)
        ce_models.append(m)
        return m

    st_mod = ModuleType("sentence_transformers")
    st_mod.SentenceTransformer = make_st
    st_mod.CrossEncoder = make_ce
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

    monkeypatch.setattr(cfg, "EMBEDDING_DEVICE", "cuda")
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "cuda")
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    monkeypatch.setattr(cfg, "GPU_BULK_EMBED_THRESHOLD", 4)

    candidates = [_search_result("a", "short"), _search_result("b", "longer candidate")]
    bulk_texts = [f"bulk-{i}" for i in range(6)]

    # Phase A: Cold-start race (both slots start with model=None, resident_device=None).
    barrier_cold = threading.Barrier(2, timeout=5.0)

    def race_rerank(bar):
        bar.wait()
        out = reranker.rerank("q", candidates, top_n=2)
        assert [r.chunk_id for r in out] == ["b", "a"]

    def race_bulk_embed(bar):
        bar.wait()
        vecs = embedder.embed_texts(bulk_texts)
        assert len(vecs) == len(bulk_texts)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(race_rerank, barrier_cold)
        f2 = pool.submit(race_bulk_embed, barrier_cold)
        f1.result(timeout=10.0)
        f2.result(timeout=10.0)

    assert env.max_simultaneous_gpu_models == 1
    assert len(embed_models) == 1 and len(ce_models) == 1

    # Phase B: CPU-parked race (both models loaded, then release_all() parks both on CPU).
    gpu_runtime.release_all()
    assert embed_models[0].device == "cpu"
    assert ce_models[0].device == "cpu"

    for _ in range(3):
        gpu_runtime.release_all()
        barrier_parked = threading.Barrier(2, timeout=5.0)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(race_rerank, barrier_parked)
            f2 = pool.submit(race_bulk_embed, barrier_parked)
            f1.result(timeout=10.0)
            f2.result(timeout=10.0)
        assert env.max_simultaneous_gpu_models == 1

    snap = gpu_runtime.gpu_coordinator.snapshot()
    assert snap["embedder"]["busy"] == 0 and snap["embedder"]["transitioning"] is False
    assert snap["embedder"]["pending_device"] is None
    assert snap["reranker"]["busy"] == 0 and snap["reranker"]["transitioning"] is False
    assert snap["reranker"]["pending_device"] is None


# ── 7. FP16 activation saturation fix & FP32 L2 re-normalization ─────────────


def test_wrap_fp32_activation_prevents_fp16_sigmoid_saturation_and_is_idempotent():
    # Pure numpy-backed tensor double so test works even without real torch.
    class FakeHalfTensor:
        def __init__(self, arr: np.ndarray):
            self.arr = arr

        def float(self):
            return FakeHalfTensor(self.arr.astype(np.float32))

    def sigmoid(t: FakeHalfTensor) -> FakeHalfTensor:
        x = t.arr
        with np.errstate(over="ignore"):
            out = (1.0 / (1.0 + np.exp(-x))).astype(x.dtype)
        return FakeHalfTensor(out)

    logits_fp16 = FakeHalfTensor(np.array([10.0], dtype=np.float16))
    # Raw FP16 sigmoid saturates logit=10.0 to exact 1.0!
    assert float(sigmoid(logits_fp16).arr[0]) == 1.0

    # Wrapped activation upcasts to FP32 first, preserving exact 0.9999546...
    model = SimpleNamespace(activation_fn=sigmoid)
    gpu_runtime.wrap_fp32_activation(model)
    wrapped_once = model.activation_fn
    gpu_runtime.wrap_fp32_activation(model)
    assert model.activation_fn is wrapped_once  # Idempotent!

    out = model.activation_fn(logits_fp16)
    assert out.arr.dtype == np.float32
    expected = float(1.0 / (1.0 + np.exp(-10.0)))
    assert float(out.arr[0]) == pytest.approx(expected, abs=1e-6)
    assert float(out.arr[0]) < 1.0

    # Preserves multi-label Identity activation and is safe on mock without activation_fn.
    multi_label = SimpleNamespace(activation_fn=lambda t: t)
    gpu_runtime.wrap_fp32_activation(multi_label)
    ml_out = multi_label.activation_fn(FakeHalfTensor(np.array([[1.5, -2.5]], dtype=np.float16)))
    assert ml_out.arr.dtype == np.float32
    assert ml_out.arr[0].tolist() == pytest.approx([1.5, -2.5])

    mock_no_act = object()
    gpu_runtime.wrap_fp32_activation(mock_no_act)  # Must not raise!

    # Verify against real PyTorch nn.Sigmoid when torch is installed.
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and hasattr(torch, "tensor") and hasattr(torch, "nn"):
        t_fp16 = torch.tensor([10.0], dtype=torch.float16)
        raw_sig = torch.nn.Sigmoid()
        assert float(raw_sig(t_fp16).item()) == 1.0
        ce_stub = SimpleNamespace(activation_fn=raw_sig)
        gpu_runtime.wrap_fp32_activation(ce_stub)
        fixed_val = float(ce_stub.activation_fn(t_fp16).item())
        assert fixed_val == pytest.approx(0.9999546, abs=1e-6)
        assert fixed_val < 1.0


def test_normalize_float32_embeddings_fixes_fp16_norm_drift_and_guards_zero_rows():
    # Drifted FP16 vectors + zero-norm row.
    drifted_fp16 = np.array(
        [
            [0.6001, 0.8003, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [-0.4995, 0.4995, 0.4995, 0.4995],
        ],
        dtype=np.float16,
    )
    out = gpu_runtime.normalize_float32_embeddings(drifted_fp16, normalize=True)
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float32
    assert np.linalg.norm(out[0]) == pytest.approx(1.0, abs=1e-6)
    assert np.all(out[1] == 0.0) and np.isfinite(out[1]).all()
    assert np.linalg.norm(out[2]) == pytest.approx(1.0, abs=1e-6)

    # normalize=False casts to float32 without scaling.
    unscaled = gpu_runtime.normalize_float32_embeddings(np.array([[3.0, 4.0]], dtype=np.float16), normalize=False)
    assert unscaled.dtype == np.float32
    assert unscaled[0].tolist() == pytest.approx([3.0, 4.0])

    # Chained & class-based OOM detection checks.
    try:
        raise RuntimeError("CUBLAS_STATUS_ALLOC_FAILED")
    except RuntimeError as root_err:
        wrapped = ValueError("outer")
        wrapped.__cause__ = root_err
        assert gpu_runtime.is_oom_error(wrapped) is True
    assert gpu_runtime.is_oom_error(RuntimeError("shape mismatch")) is False

    # Verify torch.Tensor FP16 input when real torch is installed.
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and hasattr(torch, "tensor"):
        t = torch.tensor([[0.6001, 0.8003, 0.0]], dtype=torch.float16)
        t_out = gpu_runtime.normalize_float32_embeddings(t, normalize=True)
        assert t_out.dtype == np.float32
        assert np.linalg.norm(t_out[0]) == pytest.approx(1.0, abs=1e-6)


# ── 8. CUDA OOM batch halving -> CPU FP32 fallback (reranker & embedder) ────


def test_reranker_oom_halves_batch_size_then_falls_back_to_cpu_without_tripping_breaker(monkeypatch):
    env = FakeGPUEnvironment(total_mb=4096.0, base_free_mb=3305.0, model_footprint_mb=1150.0)
    monkeypatch.setitem(sys.modules, "torch", env.make_torch_module())
    st_mod = ModuleType("sentence_transformers")
    ce_models: list[FakeTorchCrossEncoder] = []

    def always_oom_on_cuda(device, dtype, bs):
        return device.startswith("cuda")

    st_mod.CrossEncoder = lambda name, **kw: (
        ce_models.append(FakeTorchCrossEncoder(env, name, oom_predicate=always_oom_on_cuda, **kw))
        or ce_models[-1]
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto")
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DTYPE", "auto")
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)

    candidates = [_search_result("a", "short"), _search_result("b", "very relevant budget detail")]
    diagnostics: dict = {}
    out = reranker.rerank("budget", candidates, top_n=2, diagnostics=diagnostics)

    assert [r.chunk_id for r in out] == ["b", "a"]
    assert diagnostics["status"] == "succeeded"
    # Exact batch halving progression 8 -> 4 -> 2 -> 1 on CUDA, then CPU FP32 bs=4!
    assert [(d, dt, bs) for d, dt, bs, _ in ce_models[0].predict_history] == [
        ("cuda", "float16", 8),
        ("cuda", "float16", 4),
        ("cuda", "float16", 2),
        ("cuda", "float16", 1),
        ("cpu", "float32", 4),
    ]
    # Circuit breaker MUST stay closed with 0 failures!
    breaker = reranker.get_circuit_breaker_state()
    assert breaker["state"] == "closed"
    assert breaker["consecutive_failures"] == 0
    assert env.empty_cache_calls >= 4

    # Partial OOM recovery: fails at bs=8, succeeds at bs=4 ON CUDA without CPU fallback!
    reranker.reset_circuit_breaker()
    monkeypatch.setattr(reranker, "_cross_encoder", None)
    monkeypatch.setattr(reranker, "_cross_encoder_key", None)
    gpu_runtime.gpu_coordinator.reset()
    ce_models.clear()
    st_mod.CrossEncoder = lambda name, **kw: (
        ce_models.append(
            FakeTorchCrossEncoder(env, name, oom_predicate=lambda d, dt, bs: d.startswith("cuda") and bs > 4, **kw)
        )
        or ce_models[-1]
    )
    out_partial = reranker.rerank("budget", candidates, top_n=2)
    assert [r.chunk_id for r in out_partial] == ["b", "a"]
    assert [(d, dt, bs) for d, dt, bs, _ in ce_models[0].predict_history] == [
        ("cuda", "float16", 8),
        ("cuda", "float16", 4),
    ]
    assert ce_models[0].device == "cuda"
    assert reranker.get_circuit_breaker_state()["consecutive_failures"] == 0


def test_wddm_low_vram_with_no_resident_model_falls_back_to_cpu_fp32(monkeypatch):
    env = FakeGPUEnvironment(total_mb=4096.0, base_free_mb=950.0, model_footprint_mb=1150.0)
    monkeypatch.setitem(sys.modules, "torch", env.make_torch_module())
    st_mod = ModuleType("sentence_transformers")
    embed_models: list[FakeTorchEmbedModel] = []
    ce_models: list[FakeTorchCrossEncoder] = []
    st_mod.SentenceTransformer = lambda name, **kw: (
        embed_models.append(FakeTorchEmbedModel(env, name, **kw)) or embed_models[-1]
    )
    st_mod.CrossEncoder = lambda name, **kw: (
        ce_models.append(FakeTorchCrossEncoder(env, name, **kw)) or ce_models[-1]
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "cuda")
    monkeypatch.setattr(cfg, "EMBEDDING_DEVICE", "cuda")
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)

    out = reranker.rerank("q", [_search_result("1", "a"), _search_result("2", "bbb")], top_n=2)
    assert [r.chunk_id for r in out] == ["2", "1"]
    assert ce_models[0].device == "cpu" and ce_models[0].dtype == "float32"
    assert ce_models[0].predict_history[-1][2] == 4  # CPU bs=4

    vecs = embedder.embed_texts([f"doc-{i}" for i in range(20)])
    assert len(vecs) == 20
    assert embed_models[0].device == "cpu" and embed_models[0].dtype == "float32"
    assert embed_models[0].encode_history[-1][2] == 32  # CPU EMBEDDING_BATCH_SIZE preserved!


def test_embedder_oom_halves_batch_size_then_falls_back_to_cpu_fp32(monkeypatch):
    env = FakeGPUEnvironment(total_mb=4096.0, base_free_mb=3305.0, model_footprint_mb=1150.0)
    monkeypatch.setitem(sys.modules, "torch", env.make_torch_module())
    st_mod = ModuleType("sentence_transformers")
    embed_models: list[FakeTorchEmbedModel] = []

    st_mod.SentenceTransformer = lambda name, **kw: (
        embed_models.append(
            FakeTorchEmbedModel(
                env,
                name,
                oom_predicate=lambda dev, dt, bs: dev.startswith("cuda"),
                **kw,
            )
        )
        or embed_models[-1]
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

    monkeypatch.setattr(cfg, "EMBEDDING_DEVICE", "auto")
    monkeypatch.setattr(cfg, "EMBEDDING_DTYPE", "auto")
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
    monkeypatch.setattr(cfg, "EMBEDDING_BATCH_SIZE", 32)
    monkeypatch.setattr(cfg, "GPU_EMBEDDING_BATCH_SIZE", 16)

    vecs = embedder.embed_texts([f"doc-{i}" for i in range(4)])
    assert len(vecs) == 4
    # Exact CUDA batch halving 16 -> 8 -> 4 -> 2 -> 1, then CPU FP32 at EMBEDDING_BATCH_SIZE=32!
    assert [(d, dt, bs) for d, dt, bs, _ in embed_models[0].encode_history] == [
        ("cuda", "float16", 16),
        ("cuda", "float16", 8),
        ("cuda", "float16", 4),
        ("cuda", "float16", 2),
        ("cuda", "float16", 1),
        ("cpu", "float32", 32),
    ]
    assert env.empty_cache_calls >= 5


# ── 9. Mock safety, release_all() & constructor kwargs fallback ──────────────


def test_injected_mock_cross_encoder_and_release_all_are_safe(monkeypatch):
    env = FakeGPUEnvironment(total_mb=4096.0, base_free_mb=3305.0, model_footprint_mb=1150.0)
    monkeypatch.setitem(sys.modules, "torch", env.make_torch_module())
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto")
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)

    class PlainMockCrossEncoder:
        def predict(self, pairs):
            return [float(len(doc)) for _, doc in pairs]

    mock_ce = PlainMockCrossEncoder()
    monkeypatch.setattr(reranker, "_cross_encoder", mock_ce)
    monkeypatch.setattr(reranker, "_cross_encoder_key", None)

    out = reranker.rerank("q", [_search_result("1", "a"), _search_result("2", "bbb")], top_n=2)
    assert [r.chunk_id for r in out] == ["2", "1"]

    # Now load a real fake-torch cross-encoder on CUDA and verify release_all() offloads it.
    st_mod = ModuleType("sentence_transformers")
    ce_models: list[FakeTorchCrossEncoder] = []
    st_mod.CrossEncoder = lambda name, **kw: (
        ce_models.append(FakeTorchCrossEncoder(env, name, **kw)) or ce_models[-1]
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)
    monkeypatch.setattr(reranker, "_cross_encoder", None)
    monkeypatch.setattr(reranker, "_cross_encoder_key", None)

    reranker.rerank("q", [_search_result("1", "a"), _search_result("2", "bbb")], top_n=2)
    assert ce_models[0].device == "cuda"
    gpu_runtime.release_all()
    assert ce_models[0].device == "cpu"
    assert reranker._cross_encoder is ce_models[0]  # Offloaded, never cleared!
    assert env.empty_cache_calls >= 1


def test_constructors_strip_model_kwargs_for_minimal_test_doubles(monkeypatch):
    env = FakeGPUEnvironment(total_mb=4096.0, base_free_mb=3305.0, model_footprint_mb=1150.0)
    monkeypatch.setitem(sys.modules, "torch", env.make_torch_module())

    st_calls = []
    ce_calls = []

    class StrictST:
        def __init__(self, name, *, device="cpu", local_files_only=False):
            st_calls.append((name, device, local_files_only))

        def encode(self, texts, **kwargs):
            return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

    class StrictCE:
        def __init__(self, name, *, device="cpu", max_length=None, local_files_only=False):
            ce_calls.append((name, device, max_length, local_files_only))

        def predict(self, pairs, **kwargs):
            return [1.0 for _ in pairs]

    st_mod = ModuleType("sentence_transformers")
    st_mod.SentenceTransformer = StrictST
    st_mod.CrossEncoder = StrictCE
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

    monkeypatch.setattr(cfg, "EMBEDDING_DEVICE", "auto")
    monkeypatch.setattr(cfg, "CROSS_ENCODER_DEVICE", "auto")
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
    embedder.embed_texts(["hi"])
    assert st_calls == [(cfg.EMBEDDING_MODEL, "cuda", True)]

    monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
    reranker.rerank("q", [_search_result("1", "a"), _search_result("2", "bb")], top_n=2)
    assert ce_calls == [(cfg.CROSS_ENCODER_MODEL, "cuda", cfg.CROSS_ENCODER_MAX_LENGTH, True)]
