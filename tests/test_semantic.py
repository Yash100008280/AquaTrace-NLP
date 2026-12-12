
import numpy as np
import pytest

from src.retrieval.vector_index import VectorIndex


def test_flat_index():

    vectors = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.6, 0.8]
    ], dtype=np.float32)

    index = VectorIndex(2)

    index.add(vectors)

    assert index.index.ntotal == 3


def test_exact_search():

    vectors = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.6, 0.8]
    ], dtype=np.float32)

    index = VectorIndex(2)

    index.add(vectors)

    query = np.array([
        [1.0, 0.0]
    ], dtype=np.float32)

    scores, ids = index.search(query, top_k=3)

    assert ids[0].tolist() == [0, 2, 1]

    assert scores[0][0] == pytest.approx(1.0)

    assert scores[0][1] == pytest.approx(0.6)


def test_empty_index():

    index = VectorIndex(2)

    query = np.array([
        [1.0, 0.0]
    ], dtype=np.float32)

    scores, ids = index.search(query)

    assert scores.shape == (1, 0)
    assert ids.shape == (1, 0)


def test_dimension_mismatch():

    index = VectorIndex(2)

    with pytest.raises(ValueError):

        index.add(
            np.ones((3, 4), dtype=np.float32)
        )


def test_save_and_load(tmp_path):

    index = VectorIndex(2)

    index.add(
        np.array([[1.0, 0.0]], dtype=np.float32)
    )

    path = tmp_path / "test.faiss"

    index.save(path)

    restored = VectorIndex.load(path)

    assert restored.index.ntotal == 1

    assert restored.dimension == 2


def test_hnsw_index():

    index = VectorIndex(
        dimension=2,
        index_type="hnsw"
    )

    index.add(
        np.array([
            [1.0, 0.0],
            [0.0, 1.0]
        ], dtype=np.float32)
    )

    scores, ids = index.search(
        np.array([[1.0, 0.0]], dtype=np.float32),
        top_k=1
    )

    assert ids[0][0] == 0

    assert scores[0][0] == pytest.approx(1.0)
