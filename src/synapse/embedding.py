"""Local text embeddings via fastembed.

A single :class:`fastembed.TextEmbedding` model is constructed lazily on first
use and reused for the lifetime of the process. The configured model
(``jinaai/jina-embeddings-v2-base-code``) produces 768-dimensional vectors.
"""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING

from .config import get_settings

if TYPE_CHECKING:  # pragma: no cover - import only for type checkers
    from fastembed import TextEmbedding

_model: "TextEmbedding | None" = None
_lock = Lock()


def _get_model() -> "TextEmbedding":
    """Return the lazily-constructed shared embedding model.

    Raises:
        RuntimeError: if the model cannot be constructed, typically because it
            could not be downloaded (no network) or the cache is unavailable.
    """
    global _model
    if _model is not None:
        return _model

    with _lock:
        if _model is not None:
            return _model
        settings = get_settings()
        try:
            from fastembed import TextEmbedding

            kwargs: dict[str, object] = {"model_name": settings.embedding_model}
            if settings.fastembed_cache_dir:
                kwargs["cache_dir"] = settings.fastembed_cache_dir
            _model = TextEmbedding(**kwargs)
        except Exception as exc:  # noqa: BLE001 - re-raised with guidance
            raise RuntimeError(
                "Failed to load the fastembed embedding model "
                f"'{settings.embedding_model}'. The model is downloaded on "
                "first use, so this usually means no network connection or an "
                "unwritable cache directory. Check connectivity and "
                "SYNAPSE_FASTEMBED_CACHE_DIR, then retry."
            ) from exc
        return _model


def embed(text: str) -> list[float]:
    """Embed a single string into a 768-dimensional float list."""
    return embed_many([text])[0]


def embed_many(texts: list[str]) -> list[list[float]]:
    """Embed a batch of strings, returning one float list per input."""
    model = _get_model()
    try:
        return [vector.tolist() for vector in model.embed(texts)]
    except Exception as exc:  # noqa: BLE001 - re-raised with guidance
        raise RuntimeError(
            "fastembed failed while computing embeddings. If this is the "
            "first call, the model may still be downloading; otherwise check "
            "the model cache and available memory."
        ) from exc
