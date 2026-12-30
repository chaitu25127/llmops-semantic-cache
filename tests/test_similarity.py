import math

import pytest

from app.cache.similarity import cosine_similarity, normalize_vector


def test_identical_vectors_have_similarity_one():
    assert cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_scaled_vectors_are_identical_after_normalization():
    v = [3.0, 4.0]
    assert math.isclose(normalize_vector(v)[0], 0.6)
    assert math.isclose(normalize_vector(v)[1], 0.8)
    assert cosine_similarity(v, [6.0, 8.0]) == pytest.approx(1.0)


def test_orthogonal_vectors_have_zero_similarity():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_opposite_vectors_have_negative_one_similarity():
    assert cosine_similarity([1.0, 2.0], [-1.0, -2.0]) == pytest.approx(-1.0)


def test_expected_similarity_value():
    # [1, 0] vs [0.6, 0.8] -> cosine 0.6
    assert cosine_similarity([1.0, 0.0], [0.6, 0.8]) == pytest.approx(0.6)


def test_zero_vector_has_zero_similarity_and_stays_zero():
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert normalize_vector([0.0, 0.0]) == [0.0, 0.0]


def test_dimension_mismatch_raises():
    with pytest.raises(ValueError, match="dimensions differ"):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])


def test_normalize_rejects_empty_and_non_finite_vectors():
    with pytest.raises(ValueError):
        normalize_vector([])
    with pytest.raises(ValueError):
        normalize_vector([1.0, float("nan")])
    with pytest.raises(ValueError):
        normalize_vector([1.0, float("inf")])
