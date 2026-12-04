"""Explicit embedding preparation; uses configured model/revision/endpoint.

This command may download weights. Dependency installation does not invoke it.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config.settings as cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _resolve_preload_device(configured_device):
    import importlib
    try:
        gpu_runtime = importlib.import_module("core.gpu_runtime")
    except ImportError:
        gpu_runtime = None
    resolve_preload_device = getattr(gpu_runtime, "resolve_preload_device", None)
    if callable(resolve_preload_device):
        return resolve_preload_device(configured_device)
    if not isinstance(configured_device, str):
        return "cpu"
    normalized = configured_device.strip().lower()
    if normalized in ("", "cpu", "auto"):
        return "cpu"
    return configured_device.strip()


def main():
    configured_device = getattr(cfg, "EMBEDDING_DEVICE", "cpu")
    device = _resolve_preload_device(configured_device)
    logger.info(
        "Preloading embedding model %s (configured_device=%s, preload_device=%s) ...",
        cfg.EMBEDDING_MODEL,
        configured_device,
        device,
    )
    logger.info("Explicit model preparation may download weights; size depends on the selected model.")

    from sentence_transformers import SentenceTransformer

    revision = getattr(cfg, 'EMBEDDING_MODEL_REVISION', None)
    options = {'revision': revision} if revision else {}
    model = SentenceTransformer(cfg.EMBEDDING_MODEL, device=device, **options)
    # Force a tiny encode so any lazy initialization (tokenizer, weights) finishes now.
    _ = model.encode(["hello"], show_progress_bar=False)
    logger.info("Embedding model ready.")


if __name__ == "__main__":
    main()
