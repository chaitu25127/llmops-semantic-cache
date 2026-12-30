import math

import pytest

from app.cache.similarity import cosine_similarity
from app.embeddings.mock import MockEmbeddings


async def test_embedding_is_deterministic_and_normalized():
    embedder = MockEmbeddings(dim=128)
    first = await embedder.embed("How does semantic caching with Redis work?")
    second = await embedder.embed("How does semantic caching with Redis work?")
    assert first == second
    assert len(first) == 128
    assert math.sqrt(sum(x * x for x in first)) == pytest.approx(1.0)


async def test_fresh_instances_produce_identical_vectors():
    a = await MockEmbeddings(dim=64).embed("reverse a list in Python")
    b = await MockEmbeddings(dim=64).embed("reverse a list in Python")
    assert a == b


async def test_paraphrases_with_the_same_content_words_are_identical():
    embedder = MockEmbeddings()
    canonical = await embedder.embed("How do I reverse a list in Python?")
    paraphrase = await embedder.embed("How can you reverse a list in Python?")
    assert cosine_similarity(canonical, paraphrase) == pytest.approx(1.0, abs=1e-9)


async def test_unrelated_queries_are_dissimilar():
    embedder = MockEmbeddings()
    a = await embedder.embed("What is the capital of France?")
    b = await embedder.embed("How do banks calculate compound interest?")
    assert cosine_similarity(a, b) < 0.3


async def test_word_order_does_not_matter():
    embedder = MockEmbeddings()
    a = await embedder.embed("reverse a list in Python")
    b = await embedder.embed("Python list reverse a")
    assert cosine_similarity(a, b) == pytest.approx(1.0, abs=1e-9)


async def test_morphological_variants_share_some_similarity():
    embedder = MockEmbeddings()
    a = await embedder.embed("How does Redis caching work?")
    b = await embedder.embed("How does Redis cache work?")
    similarity = cosine_similarity(a, b)
    assert 0.5 < similarity < 1.0


async def test_stopword_only_query_is_stable_and_non_zero():
    embedder = MockEmbeddings(dim=32)
    first = await embedder.embed("what is the")
    second = await embedder.embed("what is the")
    assert first == second
    assert any(x != 0 for x in first)
    assert math.sqrt(sum(x * x for x in first)) == pytest.approx(1.0)


def test_signature_reflects_dimension():
    assert MockEmbeddings(dim=384).signature == "mock:384"
    assert MockEmbeddings(dim=64).signature == "mock:64"
    with pytest.raises(ValueError):
        MockEmbeddings(dim=4)
