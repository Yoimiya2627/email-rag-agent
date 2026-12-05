"""VRAM-aware GPU runtime coordination, device/dtype resolution, and FP16 precision guards.

This module intentionally avoids any top-level `torch` or `numpy` import so CI
environments and lightweight unit tests without ML dependencies can import it
safely with zero overhead.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import logging
import threading
import time
from typing import Any, Callable

import config.settings as cfg
from core.state_machines import GPU_SLOT_MACHINE

logger = logging.getLogger(__name__)

_DEFAULT_ESTIMATED_MODEL_MB = 1100
_DEFAULT_WAIT_TIMEOUT_SECONDS = 5.0
_CORESIDENCY_MIN_TOTAL_VRAM_MB = 6144.0

_DTYPE_ALIASES = {
    "": "auto",
    "auto": "auto",
    "fp32": "float32",
    "float": "float32",
    "float32": "float32",
    "fp16": "float16",
    "half": "float16",
    "float16": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
}

_OOM_MESSAGE_MARKERS = (
    "out of memory",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
)


def _import_torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def _cuda_is_available(torch_mod) -> bool:
    if torch_mod is None:
        return False
    cuda = getattr(torch_mod, "cuda", None)
    fn = getattr(cuda, "is_available", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _cuda_device_count(torch_mod) -> int:
    if torch_mod is None:
        return 0
    cuda = getattr(torch_mod, "cuda", None)
    fn = getattr(cuda, "device_count", None)
    if callable(fn):
        try:
            count = int(fn())
            if count >= 0:
                return count
        except Exception:
            pass
    return 1 if _cuda_is_available(torch_mod) else 0


def _mps_is_available(torch_mod) -> bool:
    if torch_mod is None:
        return False
    backends = getattr(torch_mod, "backends", None)
    mps = getattr(backends, "mps", None)
    fn = getattr(mps, "is_available", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _parse_cuda_index(device: str) -> int | None:
    text = (device or "").strip().lower()
    if text == "cuda":
        return 0
    if text.startswith("cuda:"):
        suffix = text[5:]
        if not suffix or not suffix.isdigit():
            return None
        return int(suffix)
    return None


def _normalize_dtype_name(dtype: str | None) -> str:
    if dtype is None:
        return "auto"
    raw = str(dtype).strip().lower()
    if raw.startswith("torch."):
        raw = raw[6:]
    mapped = _DTYPE_ALIASES.get(raw)
    if mapped is not None:
        return mapped
    logger.warning("Unknown dtype %r; defaulting to 'auto'", dtype)
    return "auto"


def _dtype_obj_to_name(dtype_obj: Any) -> str | None:
    if dtype_obj is None:
        return None
    raw = str(dtype_obj).strip().lower()
    if raw.startswith("torch."):
        raw = raw[6:]
    return _DTYPE_ALIASES.get(raw)


def is_cuda_device(device: str | None) -> bool:
    if not device:
        return False
    text = str(device).strip().lower()
    return text == "cuda" or text.startswith("cuda:")


def is_gpu_device(device: str | None) -> bool:
    if not device:
        return False
    text = str(device).strip().lower()
    return text == "cuda" or text.startswith("cuda:") or text == "mps"


def _same_device(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    left = str(a).strip().lower()
    right = str(b).strip().lower()
    if left == right:
        return True
    return {left, right} == {"cuda", "cuda:0"}


def resolve_torch_dtype(dtype_name: str | None):
    """Map canonical dtype name to torch.dtype without importing torch for None/auto."""
    norm = _normalize_dtype_name(dtype_name)
    if norm == "auto":
        return None
    torch_mod = _import_torch()
    if torch_mod is None:
        return None
    return getattr(torch_mod, norm, None)


def is_torch_model(model: Any) -> bool:
    """Duck-type check for torch-backed models (SentenceTransformer, CrossEncoder, nn.Module)."""
    if model is None:
        return False
    if type(model).__module__.startswith("unittest.mock"):
        return False
    return callable(getattr(model, "to", None)) and callable(getattr(model, "parameters", None))


def inspect_model_device_dtype(model: Any) -> tuple[str | None, str | None]:
    """Read current parameter device and canonical dtype from a torch-backed model."""
    if not is_torch_model(model):
        return None, None
    try:
        param = next(iter(model.parameters()), None)
    except Exception:
        param = None
    if param is None:
        dev = getattr(model, "device", None)
        return (str(dev).strip().lower() if dev is not None else None), None
    dev = getattr(param, "device", None)
    dt = getattr(param, "dtype", None)
    dev_str = str(dev).strip().lower() if dev is not None else None
    return dev_str, _dtype_obj_to_name(dt)


def move_model(model: Any, device: str, dtype: str | None = None) -> bool:
    """Safely move a torch-backed model to target device and optional dtype.

    When `dtype` is None and `device == "cpu"`, weights are offloaded to host RAM
    keeping their parked dtype (e.g. FP16) for compact storage and fast GPU reload.
    Before executing on CPU, callers must pass `dtype="float32"`.
    """
    if not is_torch_model(model):
        return False
    target_device = str(device).strip().lower()
    if dtype is None:
        model.to(target_device)
        return True
    norm_dtype = _normalize_dtype_name(dtype)
    if target_device == "cpu" and norm_dtype != "float32":
        norm_dtype = "float32"
    torch_dtype = resolve_torch_dtype(norm_dtype)
    if torch_dtype is not None:
        model.to(target_device, dtype=torch_dtype)
    else:
        try:
            model.to(target_device, dtype=norm_dtype)
        except TypeError:
            model.to(target_device)
    return True


def required_vram_mb(slot_name: str = "generic", estimated_mb: int | None = None) -> int:
    """Return post-context VRAM threshold (model footprint + configured headroom)."""
    base = _DEFAULT_ESTIMATED_MODEL_MB if estimated_mb is None else max(0, int(estimated_mb))
    headroom = max(0, int(getattr(cfg, "GPU_VRAM_HEADROOM_MB", 256)))
    return base + headroom


def _cuda_memory_stats_mb(device: str = "cuda") -> dict[str, float] | None:
    torch_mod = _import_torch()
    if not _cuda_is_available(torch_mod):
        return None
    idx = _parse_cuda_index(device)
    if idx is None or idx >= _cuda_device_count(torch_mod):
        return None
    cuda = getattr(torch_mod, "cuda", None)
    mem_get_info = getattr(cuda, "mem_get_info", None)
    if not callable(mem_get_info):
        return None
    try:
        try:
            free_bytes, total_bytes = mem_get_info(idx)
        except TypeError:
            free_bytes, total_bytes = mem_get_info()
    except Exception:
        return None

    allocated = 0
    reserved = 0
    mem_reserved_fn = getattr(cuda, "memory_reserved", None)
    mem_allocated_fn = getattr(cuda, "memory_allocated", None)
    if callable(mem_reserved_fn) and callable(mem_allocated_fn):
        try:
            try:
                reserved = int(mem_reserved_fn(idx))
                allocated = int(mem_allocated_fn(idx))
            except TypeError:
                reserved = int(mem_reserved_fn())
                allocated = int(mem_allocated_fn())
        except Exception:
            allocated = 0
            reserved = 0

    cached_free = max(0, reserved - allocated)
    avail_bytes = max(0, int(free_bytes)) + cached_free
    mib = 1024.0 * 1024.0
    return {
        "free_mb": max(0, int(free_bytes)) / mib,
        "cached_free_mb": cached_free / mib,
        "available_mb": avail_bytes / mib,
        "total_mb": max(0, int(total_bytes)) / mib,
        "allocated_mb": max(0, allocated) / mib,
        "reserved_mb": max(0, reserved) / mib,
    }


def available_vram_mb(device: str = "cuda") -> float | None:
    """Return usable post-context VRAM in MiB: driver free + PyTorch free cached blocks."""
    stats = _cuda_memory_stats_mb(device)
    return stats["available_mb"] if stats is not None else None


def total_vram_mb(device: str = "cuda") -> float | None:
    """Return total dedicated VRAM reported by CUDA in MiB."""
    stats = _cuda_memory_stats_mb(device)
    return stats["total_mb"] if stats is not None else None


def resolve_preload_device(configured_device: str | None) -> str:
    """Resolve device for offline model preloading without passing 'auto' to SentenceTransformer."""
    raw = (configured_device or "").strip().lower()
    if raw in ("", "cpu", "auto"):
        return "cpu"
    if is_cuda_device(raw):
        torch_mod = _import_torch()
        idx = _parse_cuda_index(raw)
        if idx is not None and _cuda_is_available(torch_mod) and idx < _cuda_device_count(torch_mod):
            return raw
        logger.warning(
            "Preload device %r requested but CUDA is unavailable; falling back to 'cpu'",
            configured_device,
        )
        return "cpu"
    if raw == "mps":
        torch_mod = _import_torch()
        if _mps_is_available(torch_mod):
            return "mps"
        logger.warning(
            "Preload device %r requested but MPS is unavailable; falling back to 'cpu'",
            configured_device,
        )
        return "cpu"
    logger.warning(
        "Unknown preload device %r; falling back to 'cpu'",
        configured_device,
    )
    return "cpu"


def resolve_device_and_dtype(
    configured_device: str | None,
    configured_dtype: str | None,
    *,
    role: str = "generic",
    require_vram_mb: int | None = None,
) -> tuple[str, str]:
    """Resolve configured device/dtype into a concrete PyTorch device and safe dtype.

    Guarantees:
    - Never returns `"auto"` (sentence-transformers 5.4.1 rejects `device="auto"`).
    - Returns `("cpu", "float32")` without importing `torch` when CPU is configured.
    - Never returns `"float16"` or `"bfloat16"` on `"cpu"` (CPU FP16 is 2.7x-5.5x slower).
    - Resolves `"auto"` dtype to `"float16"` on CUDA and `"float32"` on CPU.
    - Falls back cleanly to `("cpu", "float32")` with a structured warning when
      CUDA/MPS is unavailable or free VRAM is below `require_vram_mb`.
    """
    raw_device = (configured_device or "cpu").strip().lower()
    norm_dtype = _normalize_dtype_name(configured_dtype)

    if not raw_device or raw_device == "cpu":
        if norm_dtype in ("float16", "bfloat16"):
            logger.warning(
                "Coercing %s to float32 on cpu for role=%s (half precision on CPU is severely slower)",
                norm_dtype,
                role,
            )
        return ("cpu", "float32")

    torch_mod = _import_torch()

    if raw_device == "auto":
        if _cuda_is_available(torch_mod):
            if require_vram_mb is not None and require_vram_mb > 0:
                avail = available_vram_mb("cuda")
                if avail is not None and avail < require_vram_mb:
                    logger.warning(
                        "Insufficient free VRAM for role=%s on cuda (available_mb=%.1f < required_mb=%d); "
                        "falling back to cpu float32",
                        role,
                        avail,
                        require_vram_mb,
                    )
                    return ("cpu", "float32")
            resolved_dtype = "float16" if norm_dtype == "auto" else norm_dtype
            return ("cuda", resolved_dtype)
        if _mps_is_available(torch_mod):
            resolved_dtype = "float32" if norm_dtype == "auto" else norm_dtype
            return ("mps", resolved_dtype)
        logger.warning(
            "Auto device requested for role=%s but no CUDA/MPS accelerator is available; "
            "falling back to cpu float32",
            role,
        )
        return ("cpu", "float32")

    if is_cuda_device(raw_device):
        idx = _parse_cuda_index(raw_device)
        if idx is None or not _cuda_is_available(torch_mod) or idx >= _cuda_device_count(torch_mod):
            logger.warning(
                "CUDA device %r requested for role=%s but unavailable; falling back to cpu float32",
                configured_device,
                role,
            )
            return ("cpu", "float32")
        if require_vram_mb is not None and require_vram_mb > 0:
            avail = available_vram_mb(raw_device)
            if avail is not None and avail < require_vram_mb:
                logger.warning(
                    "Insufficient free VRAM for role=%s on %s (available_mb=%.1f < required_mb=%d); "
                    "falling back to cpu float32",
                    role,
                    raw_device,
                    avail,
                    require_vram_mb,
                )
                return ("cpu", "float32")
        resolved_dtype = "float16" if norm_dtype == "auto" else norm_dtype
        return (raw_device, resolved_dtype)

    if raw_device == "mps":
        if not _mps_is_available(torch_mod):
            logger.warning(
                "MPS device requested for role=%s but unavailable; falling back to cpu float32",
                role,
            )
            return ("cpu", "float32")
        resolved_dtype = "float32" if norm_dtype == "auto" else norm_dtype
        return ("mps", resolved_dtype)

    logger.warning(
        "Unknown device %r requested for role=%s; falling back to cpu float32",
        configured_device,
        role,
    )
    return ("cpu", "float32")


def wrap_fp32_activation(model: Any) -> None:
    """Wrap CrossEncoder.activation_fn in-place so logits upcast to FP32 before activation.

    Fixes a sentence-transformers 5.4.1 FP16 bug where `nn.Sigmoid()(fp16_logits)` runs
    in float16 before `.float()`, saturating high logits (e.g. >= 9.0) to exact 1.0.
    Idempotent and safe for multi-label models (`num_labels > 1`) and mock objects.
    """
    if model is None:
        return
    orig = getattr(model, "activation_fn", None)
    if not callable(orig) or getattr(orig, "_fp32_activation_wrapped", False):
        return

    def _fp32_activation(logits):
        to_float = getattr(logits, "float", None)
        if callable(to_float):
            logits = to_float()
        return orig(logits)

    _fp32_activation._fp32_activation_wrapped = True
    _fp32_activation._wrapped_activation_fn = orig
    try:
        setattr(model, "activation_fn", _fp32_activation)
    except Exception:
        pass


def is_half_precision_array(vectors: Any) -> bool:
    """Return True if vectors is a float16/bfloat16 numpy array or torch tensor."""
    if vectors is None:
        return False
    dt = getattr(vectors, "dtype", None)
    if dt is None:
        return False
    name = _dtype_obj_to_name(dt)
    return name in ("float16", "bfloat16")


def normalize_float32_embeddings(vectors: Any, *, normalize: bool = True):
    """Convert half-precision (or tensor/list) embeddings to float32 and L2 re-normalize.

    Fixes sentence-transformers 5.4.1 returning `np.float16` from `SentenceTransformer.encode()`
    in FP16 mode, which introduces L2 norm drift (~[0.9997, 1.0005]). Zero-norm and non-finite
    rows are left unscaled so downstream validators handle them cleanly.
    """
    import numpy as np

    if hasattr(vectors, "detach") and callable(vectors.detach):
        tensor = vectors.detach()
        if hasattr(tensor, "cpu") and callable(tensor.cpu):
            tensor = tensor.cpu()
        if hasattr(tensor, "float") and callable(tensor.float):
            tensor = tensor.float()
        arr = np.asarray(tensor.numpy(), dtype=np.float32)
    elif isinstance(vectors, np.ndarray):
        arr = np.asarray(vectors, dtype=np.float32)
    elif isinstance(vectors, (list, tuple)):
        arr = np.asarray(vectors, dtype=np.float32)
    elif hasattr(vectors, "tolist") and callable(vectors.tolist):
        arr = np.asarray(vectors.tolist(), dtype=np.float32)
    else:
        arr = np.asarray(vectors, dtype=np.float32)

    if not normalize or arr.size == 0:
        return arr

    # Compute L2 norms in float64 for full float32 unit-norm precision.
    norms = np.linalg.norm(arr.astype(np.float64, copy=False), axis=-1, keepdims=True)
    valid = np.isfinite(norms) & (norms > 0.0)
    safe_norms = np.where(valid, norms, 1.0)
    normalized = (arr.astype(np.float64, copy=False) / safe_norms).astype(np.float32, copy=False)
    return normalized


def is_oom_error(exc: BaseException) -> bool:
    """Detect PyTorch CUDA/MPS/GPU out-of-memory exceptions across chained causes."""
    torch_mod = _import_torch()
    oom_types: list[type] = []
    if torch_mod is not None:
        for candidate in (
            getattr(torch_mod, "OutOfMemoryError", None),
            getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None),
        ):
            if isinstance(candidate, type) and issubclass(candidate, BaseException):
                oom_types.append(candidate)

    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if oom_types and isinstance(current, tuple(oom_types)):
            return True
        if type(current).__name__ == "OutOfMemoryError":
            return True
        if isinstance(current, RuntimeError):
            msg = str(current).lower()
            if any(marker in msg for marker in _OOM_MESSAGE_MARKERS):
                return True
        current = current.__cause__ or current.__context__
    return False


def clear_cuda_cache() -> None:
    """Release unreachable Python objects and PyTorch CUDA caching-allocator blocks."""
    torch_mod = _import_torch()
    if torch_mod is None or not _cuda_is_available(torch_mod):
        return
    gc.collect()
    cuda = getattr(torch_mod, "cuda", None)
    empty_cache = getattr(cuda, "empty_cache", None)
    if callable(empty_cache):
        try:
            empty_cache()
        except Exception:
            pass
    ipc_collect = getattr(cuda, "ipc_collect", None)
    if callable(ipc_collect):
        try:
            ipc_collect()
        except Exception:
            pass


def _lease_wait_timeout(explicit_timeout: float | None = None) -> float:
    if explicit_timeout is not None:
        return max(0.0, float(explicit_timeout))
    default_wait = float(getattr(cfg, "GPU_LEASE_WAIT_TIMEOUT", _DEFAULT_WAIT_TIMEOUT_SECONDS))
    try:
        from agents.runtime import current_run
        run = current_run()
        if run is not None:
            if run.cancel_event is not None and run.cancel_event.is_set():
                return 0.0
            if run.deadline is not None:
                left = run.deadline - time.monotonic()
                if left <= 0:
                    return 0.0
                # Reserve half the remaining run budget so CPU fallback can still finish.
                return min(default_wait, max(0.0, left * 0.5))
    except ImportError:
        pass
    return max(0.0, default_wait)


@dataclass
class _ModelSlot:
    name: str
    priority: int
    estimated_mb: int = _DEFAULT_ESTIMATED_MODEL_MB
    model: Any = None
    resident_device: str | None = None
    resident_dtype: str | None = None
    busy: int = 0
    transitioning: bool = False
    pending_device: str | None = None
    draining_waiters: int = 0


class GPULease:
    """Active model execution lease yielded by `GPUModelCoordinator.lease()`."""

    def __init__(
        self,
        coordinator: "GPUModelCoordinator",
        slot_name: str,
        model: Any,
        device: str,
        dtype: str,
    ) -> None:
        self._coordinator = coordinator
        self.slot_name = slot_name
        self.model = model
        self.device = device
        self.dtype = dtype

    def fallback_to_cpu(self) -> tuple[str, str]:
        """Safely transition this active lease's model to CPU FP32 (e.g. after CUDA OOM)."""
        self.device, self.dtype = self._coordinator._fallback_active_lease_to_cpu(
            self.slot_name, self.model
        )
        return self.device, self.dtype


class GPUModelCoordinator:
    """Coordinates single-GPU-model exclusivity on 4GB VRAM and co-residency on large GPUs.

    Lock ordering invariant:
      Module loader locks (`embedder._model_lock`, `reranker._cross_encoder_lock`) may
      call `register_model()` which acquires `self._cond` briefly (never waiting).
      `GPUModelCoordinator` NEVER acquires any module loader lock while holding `self._cond`.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.RLock())
        self._slots: dict[str, _ModelSlot] = {
            "reranker": _ModelSlot(name="reranker", priority=2, estimated_mb=_DEFAULT_ESTIMATED_MODEL_MB),
            "embedder": _ModelSlot(name="embedder", priority=1, estimated_mb=_DEFAULT_ESTIMATED_MODEL_MB),
        }

    def _get_slot(self, name: str) -> _ModelSlot:
        slot = self._slots.get(name)
        if slot is None:
            slot = _ModelSlot(name=name, priority=1, estimated_mb=_DEFAULT_ESTIMATED_MODEL_MB)
            self._slots[name] = slot
        return slot

    @staticmethod
    def _slot_state(slot: _ModelSlot) -> str:
        if slot.transitioning:
            return "transitioning"
        if slot.model is None:
            return "unloaded"
        if slot.draining_waiters > 0 and is_gpu_device(slot.resident_device):
            return "draining"
        if is_gpu_device(slot.resident_device):
            return "resident_gpu"
        return "resident_cpu"

    @classmethod
    def _begin_transition(cls, slot: _ModelSlot, pending_device: str, *, evict: bool = False) -> None:
        prev = cls._slot_state(slot)
        action = (
            "evict_to_cpu"
            if (evict or (prev == "draining" and not is_gpu_device(pending_device)))
            else "load_or_move"
        )
        GPU_SLOT_MACHINE.validate_transition(prev, "transitioning", action=action)
        slot.transitioning = True
        slot.pending_device = pending_device

    @classmethod
    def _finish_transition(cls, slot: _ModelSlot) -> None:
        prev = cls._slot_state(slot)
        if slot.model is None:
            target, action = "unloaded", "load_failed"
        elif is_gpu_device(slot.resident_device):
            if slot.draining_waiters > 0:
                target, action = "draining", "ready_draining"
            else:
                target, action = "resident_gpu", "ready_gpu"
        else:
            target, action = "resident_cpu", "ready_cpu"
        GPU_SLOT_MACHINE.validate_transition(prev, target, action=action)
        slot.transitioning = False
        slot.pending_device = None

    def register_model(
        self,
        slot_name: str,
        model: Any,
        *,
        device: str | None = None,
        dtype: str | None = None,
        estimated_mb: int | None = None,
    ) -> None:
        """Record a freshly loaded model in its slot without waiting or acquiring external locks."""
        inferred_dev, inferred_dtype = inspect_model_device_dtype(model)
        eff_dev = str(device).strip().lower() if device is not None else inferred_dev
        eff_dtype = _normalize_dtype_name(dtype) if dtype is not None else inferred_dtype
        if eff_dtype == "auto":
            eff_dtype = inferred_dtype
        with self._cond:
            slot = self._get_slot(slot_name)
            if not slot.transitioning:
                prev = self._slot_state(slot)
                if model is None:
                    if prev != "unloaded":
                        GPU_SLOT_MACHINE.validate_transition(prev, "unloaded", action="unregister")
                else:
                    next_dev = eff_dev if eff_dev is not None else slot.resident_device
                    if is_gpu_device(next_dev):
                        if not (slot.draining_waiters > 0 and prev == "draining"):
                            GPU_SLOT_MACHINE.validate_transition(prev, "resident_gpu", action="register_resident")
                            if slot.draining_waiters > 0:
                                GPU_SLOT_MACHINE.validate_transition("resident_gpu", "draining", action="mark_draining")
                    else:
                        GPU_SLOT_MACHINE.validate_transition(prev, "resident_cpu", action="register_resident")
            slot.model = model
            if eff_dev is not None:
                slot.resident_device = eff_dev
            if eff_dtype is not None:
                slot.resident_dtype = eff_dtype
            if estimated_mb is not None:
                slot.estimated_mb = max(0, int(estimated_mb))
            self._cond.notify_all()

    def unregister_model(self, slot_name: str, model: Any = None) -> None:
        with self._cond:
            slot = self._slots.get(slot_name)
            if slot is None:
                return
            if slot.model is not None and (model is None or slot.model is model):
                if not slot.transitioning:
                    GPU_SLOT_MACHINE.validate_transition(self._slot_state(slot), "unloaded", action="unregister")
                slot.model = None
                slot.resident_device = None
                slot.resident_dtype = None
                self._cond.notify_all()

    def is_resident_on_gpu(self, slot_name: str) -> bool:
        with self._cond:
            slot = self._slots.get(slot_name)
            return bool(slot and slot.model is not None and is_gpu_device(slot.resident_device))

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._cond:
            return {
                name: {
                    "loaded": slot.model is not None,
                    "resident_device": slot.resident_device,
                    "resident_dtype": slot.resident_dtype,
                    "busy": slot.busy,
                    "transitioning": slot.transitioning,
                    "pending_device": slot.pending_device,
                    "priority": slot.priority,
                    "estimated_mb": slot.estimated_mb,
                }
                for name, slot in self._slots.items()
            }

    def reset(self) -> None:
        """Clear coordinator slot state (primarily for isolated unit tests)."""
        with self._cond:
            for slot in self._slots.values():
                slot.model = None
                slot.resident_device = None
                slot.resident_dtype = None
                slot.busy = 0
                slot.transitioning = False
                slot.pending_device = None
                slot.draining_waiters = 0
            self._cond.notify_all()

    def release_all(self) -> None:
        """Offload all idle GPU-resident models to CPU and empty the CUDA cache."""
        to_offload: list[_ModelSlot] = []
        with self._cond:
            for slot in self._slots.values():
                if (
                    slot.model is not None
                    and is_gpu_device(slot.resident_device)
                    and slot.busy == 0
                    and not slot.transitioning
                    and is_torch_model(slot.model)
                ):
                    self._begin_transition(slot, "cpu", evict=True)
                    to_offload.append(slot)

        offloaded_any = False
        for slot in to_offload:
            moved_ok = False
            try:
                moved_ok = move_model(slot.model, "cpu", dtype=None)
            except Exception:
                logger.warning("Failed to offload slot %s during release_all", slot.name, exc_info=True)
            finally:
                with self._cond:
                    if moved_ok:
                        slot.resident_device = "cpu"
                        offloaded_any = True
                    self._finish_transition(slot)
                    self._cond.notify_all()

        if offloaded_any or _cuda_is_available(_import_torch()):
            clear_cuda_cache()

    def _fallback_active_lease_to_cpu(self, slot_name: str, model: Any) -> tuple[str, str]:
        """Release current busy count, wait for exclusive slot control, cast to CPU FP32, re-acquire."""
        with self._cond:
            slot = self._get_slot(slot_name)
            slot.busy = max(0, slot.busy - 1)
            self._cond.notify_all()
            while slot.transitioning or slot.busy > 0:
                self._cond.wait(timeout=0.25)
            self._begin_transition(slot, "cpu")

        try:
            if is_torch_model(model):
                move_model(model, "cpu", dtype="float32")
            clear_cuda_cache()
        finally:
            with self._cond:
                slot.model = model
                slot.resident_device = "cpu"
                slot.resident_dtype = "float32"
                self._finish_transition(slot)
                slot.busy += 1
                self._cond.notify_all()
        return ("cpu", "float32")

    def _acquire_cpu_slot(
        self,
        slot: _ModelSlot,
        *,
        load_model: Callable[[str, str], Any],
        current_model_fn: Callable[[str, str], Any] | None,
        on_model_ready: Callable[[Any, str, str], None] | None,
    ) -> tuple[Any, str, str]:
        with self._cond:
            while True:
                if slot.transitioning:
                    self._cond.wait(timeout=0.25)
                    continue
                cur = current_model_fn("cpu", "float32") if current_model_fn is not None else slot.model
                if cur is not None and cur is slot.model:
                    if not is_torch_model(cur):
                        slot.busy += 1
                        return (cur, "cpu", "float32")
                    if (
                        _same_device(slot.resident_device, "cpu")
                        and slot.resident_dtype == "float32"
                        and slot.draining_waiters == 0
                    ):
                        slot.busy += 1
                        return (cur, "cpu", "float32")
                if slot.busy > 0:
                    self._cond.wait(timeout=0.25)
                    continue
                self._begin_transition(slot, "cpu")
                break

        try:
            model = load_model("cpu", "float32")
            was_cuda = is_cuda_device(slot.resident_device)
            if is_torch_model(model):
                cur_dev, cur_dt = inspect_model_device_dtype(model)
                was_cuda = was_cuda or is_cuda_device(cur_dev)
                if not _same_device(cur_dev, "cpu") or cur_dt != "float32":
                    move_model(model, "cpu", dtype="float32")
                if was_cuda:
                    clear_cuda_cache()
            if on_model_ready is not None:
                on_model_ready(model, "cpu", "float32")
        except BaseException:
            with self._cond:
                self._finish_transition(slot)
                self._cond.notify_all()
            raise

        with self._cond:
            slot.model = model
            slot.resident_device = "cpu"
            slot.resident_dtype = "float32"
            self._finish_transition(slot)
            slot.busy += 1
            self._cond.notify_all()
        return (model, "cpu", "float32")

    @contextmanager
    def lease(
        self,
        slot_name: str,
        *,
        configured_device: str | None,
        configured_dtype: str | None,
        load_model: Callable[[str, str], Any],
        current_model_fn: Callable[[str, str], Any] | None = None,
        on_model_ready: Callable[[Any, str, str], None] | None = None,
        priority: int | None = None,
        release_to_cpu_on_exit: bool = False,
        wait_timeout: float | None = None,
        estimated_mb: int | None = None,
    ):
        """Acquire a VRAM-safe execution lease yielding a `GPULease(model, device, dtype)`."""
        slot = self._get_slot(slot_name)
        target_device, target_dtype = resolve_device_and_dtype(
            configured_device,
            configured_dtype,
            role=slot_name,
            require_vram_mb=None,
        )

        if target_device == "cpu":
            model, active_device, active_dtype = self._acquire_cpu_slot(
                slot,
                load_model=load_model,
                current_model_fn=current_model_fn,
                on_model_ready=on_model_ready,
            )
            lease_obj = GPULease(self, slot_name, model, active_device, active_dtype)
            try:
                yield lease_obj
            finally:
                self._release_slot(slot, release_to_cpu_on_exit=False)
            return

        req_mb = required_vram_mb(
            slot_name,
            estimated_mb if estimated_mb is not None else slot.estimated_mb,
        )
        deadline = time.monotonic() + _lease_wait_timeout(wait_timeout)
        fallback_cpu = False
        already_acquired: tuple[Any, str, str] | None = None
        to_evict: list[_ModelSlot] = []
        marked_draining: list[_ModelSlot] = []

        with self._cond:
            try:
                while True:
                    if slot.transitioning:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            logger.warning(
                                "Timed out waiting for slot %s transition; falling back to cpu float32",
                                slot_name,
                            )
                            fallback_cpu = True
                            break
                        self._cond.wait(timeout=min(remaining, 0.25))
                        continue

                    cur = current_model_fn(target_device, target_dtype) if current_model_fn is not None else slot.model
                    if cur is not None and cur is slot.model:
                        if not is_torch_model(cur):
                            slot.busy += 1
                            already_acquired = (cur, target_device, target_dtype)
                            break
                        if (
                            _same_device(slot.resident_device, target_device)
                            and slot.resident_dtype == target_dtype
                            and slot.draining_waiters == 0
                        ):
                            slot.busy += 1
                            already_acquired = (cur, target_device, target_dtype)
                            break

                    if slot.busy > 0:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            logger.warning(
                                "Timed out waiting for slot %s busy=%d; falling back to cpu float32",
                                slot_name,
                                slot.busy,
                            )
                            fallback_cpu = True
                            break
                        self._cond.wait(timeout=min(remaining, 0.25))
                        continue

                    # Serialize concurrent CUDA transitions so two CPU-parked or cold slots
                    # cannot simultaneously evaluate `candidates == []` and co-load onto a <=6 GiB GPU
                    # before the first slot updates `resident_device` and VRAM usage.
                    if is_cuda_device(target_device):
                        inflight_cuda = [
                            other
                            for other in self._slots.values()
                            if other.name != slot_name
                            and other.transitioning
                            and is_cuda_device(other.pending_device)
                        ]
                        if inflight_cuda:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                logger.warning(
                                    "Timed out waiting for in-flight CUDA transition on slot(s) %s "
                                    "before loading %s; falling back to cpu float32",
                                    [o.name for o in inflight_cuda],
                                    slot_name,
                                )
                                fallback_cpu = True
                                break
                            self._cond.wait(timeout=min(remaining, 0.25))
                            continue

                    # Determine whether co-residency is safe or another resident GPU slot must be evicted.
                    # On <= 6 GiB GPUs (e.g. RTX 3050 4GB under Windows WDDM where mem_get_info()
                    # reports WDDM process budget above raw nvidia-smi free), strictly enforce
                    # single-slot exclusivity whenever another GPU model is resident.
                    avail = available_vram_mb(target_device) if is_cuda_device(target_device) else None
                    total = total_vram_mb(target_device) if is_cuda_device(target_device) else None
                    candidates = [
                        other
                        for other in self._slots.values()
                        if other.name != slot_name
                        and other.model is not None
                        and is_cuda_device(other.resident_device)
                        and is_torch_model(other.model)
                    ]
                    coresidency_allowed = (
                        total is not None
                        and total > _CORESIDENCY_MIN_TOTAL_VRAM_MB
                        and avail is not None
                        and avail >= req_mb
                    )
                    need_eviction = bool(candidates) and is_cuda_device(target_device) and not coresidency_allowed
                    if not need_eviction:
                        if is_cuda_device(target_device) and avail is not None and avail < req_mb:
                            logger.warning(
                                "Insufficient free VRAM for role=%s on %s (available_mb=%.1f < required_mb=%d) "
                                "and no resident GPU model to evict; falling back to cpu float32",
                                slot_name,
                                target_device,
                                avail,
                                req_mb,
                            )
                            fallback_cpu = True
                            break
                        self._begin_transition(slot, target_device)
                        to_evict = []
                        break

                    for other in candidates:
                        if other not in marked_draining:
                            if (
                                other.draining_waiters == 0
                                and not other.transitioning
                                and other.model is not None
                                and is_gpu_device(other.resident_device)
                            ):
                                GPU_SLOT_MACHINE.validate_transition(
                                    self._slot_state(other), "draining", action="mark_draining"
                                )
                            other.draining_waiters += 1
                            marked_draining.append(other)

                    if all(not other.transitioning and other.busy == 0 for other in candidates):
                        slot_prev = self._slot_state(slot)
                        slot_action = (
                            "evict_to_cpu"
                            if (slot_prev == "draining" and not is_gpu_device(target_device))
                            else "load_or_move"
                        )
                        GPU_SLOT_MACHINE.validate_transition(slot_prev, "transitioning", action=slot_action)
                        for other in candidates:
                            GPU_SLOT_MACHINE.validate_transition(
                                self._slot_state(other), "transitioning", action="evict_to_cpu"
                            )
                        slot.transitioning = True
                        slot.pending_device = target_device
                        for other in candidates:
                            other.transitioning = True
                            other.pending_device = "cpu"
                        to_evict = list(candidates)
                        break

                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        logger.warning(
                            "Timed out waiting for active GPU slot(s) %s before loading %s; "
                            "falling back to cpu float32",
                            [o.name for o in candidates],
                            slot_name,
                        )
                        fallback_cpu = True
                        break
                    self._cond.wait(timeout=min(remaining, 0.25))
            finally:
                if marked_draining:
                    for other in marked_draining:
                        if (
                            other.draining_waiters == 1
                            and not other.transitioning
                            and other.model is not None
                            and is_gpu_device(other.resident_device)
                        ):
                            GPU_SLOT_MACHINE.validate_transition(
                                self._slot_state(other), "resident_gpu", action="drain_cancelled"
                            )
                        other.draining_waiters = max(0, other.draining_waiters - 1)
                    self._cond.notify_all()

        if already_acquired is not None:
            model, active_device, active_dtype = already_acquired
            lease_obj = GPULease(self, slot_name, model, active_device, active_dtype)
            try:
                yield lease_obj
            finally:
                self._release_slot(slot, release_to_cpu_on_exit=release_to_cpu_on_exit)
            return

        if fallback_cpu:
            model, active_device, active_dtype = self._acquire_cpu_slot(
                slot,
                load_model=load_model,
                current_model_fn=current_model_fn,
                on_model_ready=on_model_ready,
            )
            lease_obj = GPULease(self, slot_name, model, active_device, active_dtype)
            try:
                yield lease_obj
            finally:
                self._release_slot(slot, release_to_cpu_on_exit=False)
            return

        # We own `slot.transitioning = True` and `other.transitioning = True` for every `other in to_evict`.
        remaining_evict = list(to_evict)
        try:
            if to_evict:
                for other in to_evict:
                    moved_ok = False
                    try:
                        moved_ok = move_model(other.model, "cpu", dtype=None)
                    except Exception:
                        logger.warning(
                            "Failed to evict GPU slot %s to CPU while preparing %s",
                            other.name,
                            slot_name,
                            exc_info=True,
                        )
                    finally:
                        with self._cond:
                            if moved_ok:
                                other.resident_device = "cpu"
                            self._finish_transition(other)
                            if other in remaining_evict:
                                remaining_evict.remove(other)
                            self._cond.notify_all()
                clear_cuda_cache()

            active_device = target_device
            active_dtype = target_dtype
            if is_cuda_device(target_device):
                avail_after = available_vram_mb(target_device)
                if avail_after is not None and avail_after < req_mb:
                    logger.warning(
                        "Post-eviction free VRAM insufficient for role=%s on %s "
                        "(available_mb=%.1f < required_mb=%d); falling back to cpu float32",
                        slot_name,
                        target_device,
                        avail_after,
                        req_mb,
                    )
                    active_device = "cpu"
                    active_dtype = "float32"

            try:
                model = load_model(active_device, active_dtype)
            except Exception as exc:
                if is_oom_error(exc) and active_device != "cpu":
                    logger.warning(
                        "CUDA OOM loading role=%s on %s; retrying on cpu float32",
                        slot_name,
                        active_device,
                    )
                    clear_cuda_cache()
                    active_device = "cpu"
                    active_dtype = "float32"
                    model = load_model("cpu", "float32")
                else:
                    raise

            if is_torch_model(model):
                cur_dev, cur_dt = inspect_model_device_dtype(model)
                if active_device == "cpu":
                    if not _same_device(cur_dev, "cpu") or cur_dt != "float32":
                        move_model(model, "cpu", dtype="float32")
                        if is_cuda_device(cur_dev):
                            clear_cuda_cache()
                else:
                    if not _same_device(cur_dev, active_device) or (active_dtype and cur_dt != active_dtype):
                        try:
                            move_model(model, active_device, dtype=active_dtype)
                        except Exception as exc:
                            if is_oom_error(exc):
                                logger.warning(
                                    "CUDA OOM moving role=%s to %s (%s); falling back to cpu float32",
                                    slot_name,
                                    active_device,
                                    active_dtype,
                                )
                                move_model(model, "cpu", dtype="float32")
                                clear_cuda_cache()
                                active_device = "cpu"
                                active_dtype = "float32"
                            else:
                                raise

            if on_model_ready is not None:
                on_model_ready(model, active_device, active_dtype)
        except BaseException:
            with self._cond:
                for leftover in remaining_evict:
                    self._finish_transition(leftover)
                self._finish_transition(slot)
                self._cond.notify_all()
            raise

        with self._cond:
            slot.model = model
            slot.resident_device = active_device
            slot.resident_dtype = active_dtype
            self._finish_transition(slot)
            slot.busy += 1
            self._cond.notify_all()

        lease_obj = GPULease(self, slot_name, model, active_device, active_dtype)
        try:
            yield lease_obj
        finally:
            self._release_slot(slot, release_to_cpu_on_exit=release_to_cpu_on_exit)

    def _release_slot(self, slot: _ModelSlot, *, release_to_cpu_on_exit: bool) -> None:
        offload_model = None
        with self._cond:
            slot.busy = max(0, slot.busy - 1)
            if (
                release_to_cpu_on_exit
                and slot.busy == 0
                and not slot.transitioning
                and slot.model is not None
                and is_cuda_device(slot.resident_device)
                and is_torch_model(slot.model)
            ):
                self._begin_transition(slot, "cpu", evict=True)
                offload_model = slot.model
            else:
                self._cond.notify_all()

        if offload_model is not None:
            moved_ok = False
            try:
                moved_ok = move_model(offload_model, "cpu", dtype=None)
                clear_cuda_cache()
            except Exception:
                logger.warning(
                    "Failed to offload slot %s back to CPU on lease exit",
                    slot.name,
                    exc_info=True,
                )
            finally:
                with self._cond:
                    if moved_ok:
                        slot.resident_device = "cpu"
                    self._finish_transition(slot)
                    self._cond.notify_all()


gpu_coordinator = GPUModelCoordinator()


def release_all() -> None:
    """Offload all idle GPU-resident models to CPU and empty the CUDA cache."""
    gpu_coordinator.release_all()


def get_runtime_status() -> dict[str, Any]:
    """Return JSON-safe diagnostics about accelerator availability, VRAM, and model residency."""
    torch_mod = _import_torch()
    cuda_avail = _cuda_is_available(torch_mod)
    mps_avail = _mps_is_available(torch_mod)
    device_name = None
    available_mb = None
    total_mb = None
    allocated_mb = None
    reserved_mb = None
    if cuda_avail:
        try:
            get_name = getattr(torch_mod.cuda, "get_device_name", None)
            if callable(get_name):
                device_name = str(get_name(0))
        except Exception:
            device_name = None
        stats = _cuda_memory_stats_mb("cuda")
        if stats is not None:
            available_mb = round(stats["available_mb"], 1)
            total_mb = round(stats["total_mb"], 1)
            allocated_mb = round(stats["allocated_mb"], 1)
            reserved_mb = round(stats["reserved_mb"], 1)

    return {
        "torch_installed": torch_mod is not None,
        "cuda_available": cuda_avail,
        "mps_available": mps_avail,
        "device_name": device_name,
        "available_vram_mb": available_mb,
        "total_vram_mb": total_mb,
        "allocated_vram_mb": allocated_mb,
        "reserved_vram_mb": reserved_mb,
        "vram_headroom_mb": int(getattr(cfg, "GPU_VRAM_HEADROOM_MB", 256)),
        "bulk_embed_threshold": int(getattr(cfg, "GPU_BULK_EMBED_THRESHOLD", 16)),
        "gpu_embedding_batch_size": int(getattr(cfg, "GPU_EMBEDDING_BATCH_SIZE", 16)),
        "slots": gpu_coordinator.snapshot(),
    }
