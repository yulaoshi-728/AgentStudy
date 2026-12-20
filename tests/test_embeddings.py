from __future__ import annotations

import numpy as np

from agent_learning import embeddings, rag
from agent_learning.embeddings import cosine_similarity


def test_cosine_similarity() -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    query = np.array([1.0, 0.0], dtype=np.float32)
    scores = cosine_similarity(query, vectors)
    assert scores[0] == 1.0
    assert scores[1] == 0.0


def test_vector_search_ranks_by_similarity(monkeypatch) -> None:
    monkeypatch.setattr(
        embeddings,
        "embed_texts",
        lambda texts: np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    monkeypatch.setattr(
        embeddings,
        "embed_query",
        lambda text: np.array([0.0, 1.0], dtype=np.float32),
    )

    results = rag.vector_search("any question", ["chunk A", "chunk B"], top_k=1)
    assert results[0]["chunk_index"] == 1
