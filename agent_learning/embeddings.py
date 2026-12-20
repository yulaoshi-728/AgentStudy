from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from .config import PROJECT_ROOT

# 把 Hugging Face 的缓存固定到项目里，避免写到用户目录时遇到权限问题。
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from fastembed import TextEmbedding  # noqa: E402

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
MODEL_CACHE_DIR = PROJECT_ROOT / "models"


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    return TextEmbedding(model_name=MODEL_NAME, cache_dir=str(MODEL_CACHE_DIR))


def embed_texts(texts: list[str]) -> np.ndarray:
    embedder = get_embedder()
    vectors = list(embedder.embed(texts))
    return np.asarray(vectors, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text])[0]


def cosine_similarity(query_vector: np.ndarray, chunk_vectors: np.ndarray) -> np.ndarray:
    if len(chunk_vectors) == 0:
        return np.empty((0,), dtype=np.float32)
    query_norm = np.linalg.norm(query_vector)
    chunk_norms = np.linalg.norm(chunk_vectors, axis=1)
    if query_norm == 0:
        return np.zeros((len(chunk_vectors),), dtype=np.float32)
    chunk_norms = np.where(chunk_norms == 0, 1.0, chunk_norms)
    return (chunk_vectors @ query_vector) / (chunk_norms * query_norm)
