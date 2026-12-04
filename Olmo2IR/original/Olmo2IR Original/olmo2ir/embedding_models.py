"""Shared embedding model defaults and download preflight helpers."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def ensure_sentence_transformer_model(model_name: str) -> dict[str, str]:
    """Ensure a SentenceTransformers model is locally available.

    Hugging Face's snapshot download is resumable and returns immediately when
    the model is already present in the configured cache.
    """
    model_path = Path(model_name).expanduser()
    if model_path.exists():
        return {"model": model_name, "source": "local_path", "path": str(model_path.resolve())}

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install huggingface-hub to preflight embedding model downloads.") from exc

    try:
        cache_path = snapshot_download(
            repo_id=model_name,
            cache_dir=os.environ.get("SENTENCE_TRANSFORMERS_HOME") or None,
        )
    except Exception as exc:
        raise SystemExit(
            f"Could not download or locate embedding model '{model_name}'. "
            "Check network access and the configured Hugging Face cache."
        ) from exc

    return {"model": model_name, "source": "huggingface_hub", "path": cache_path}
