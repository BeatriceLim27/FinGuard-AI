"""
Unit tests for the FinGuard AI embedding engine.

Uses a mock model to avoid network requests,
model downloads and expensive inference.
"""

import numpy as np
import pytest

from app.rag import embedder


# -----------------------------------------
# Mock tokenizer
# -----------------------------------------

class FakeTokenizer:

    def encode(
        self,
        text,
        add_special_tokens=True,
        truncation=False,
    ):
        tokens = text.split()

        if add_special_tokens:
            tokens = ["[CLS]"] + tokens + ["[SEP]"]

        return tokens


# -----------------------------------------
# Mock embedding model
# -----------------------------------------

class FakeModel:

    max_seq_length = 512

    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.calls = []

    def get_embedding_dimension(self):
        return 384

    def encode(self, texts, **kwargs):

        self.calls.append({
            "texts": texts,
            "kwargs": kwargs,
        })

        vectors = np.zeros(
            (len(texts), 384),
            dtype=np.float32,
        )

        vectors[:, 0] = 1.0

        return vectors


# -----------------------------------------
# Test fixture
# -----------------------------------------

@pytest.fixture
def fake_model(monkeypatch):

    model = FakeModel()

    monkeypatch.setattr(
        embedder,
        "load_model",
        lambda: model,
    )

    return model


# -----------------------------------------
# Model loading and caching
# -----------------------------------------

def test_model_loading_and_caching(monkeypatch):

    model = FakeModel()
    calls = []

    def fake_constructor(*args, **kwargs):
        calls.append((args, kwargs))
        return model

    embedder.load_model.cache_clear()

    monkeypatch.setattr(
        embedder,
        "SentenceTransformer",
        fake_constructor,
    )

    try:
        first = embedder.load_model()
        second = embedder.load_model()

        assert first is second
        assert len(calls) == 1

        args, kwargs = calls[0]

        assert args[0] == embedder.MODEL_NAME
        assert kwargs["revision"] == embedder.MODEL_REVISION
        assert kwargs["device"] == embedder.DEVICE

    finally:
        embedder.load_model.cache_clear()


# -----------------------------------------
# Document embeddings
# -----------------------------------------

def test_document_embedding_shape(fake_model):

    vectors = embedder.embed_documents([
        "Operating revenue increased.",
        "Borrowings decreased.",
    ])

    assert vectors.shape == (2, 384)


def test_document_embedding_dtype(fake_model):

    vectors = embedder.embed_documents([
        "Financial performance."
    ])

    assert vectors.dtype == np.float32


def test_document_embeddings_normalised(fake_model):

    vectors = embedder.embed_documents([
        "Liquidity position.",
        "Debt obligations.",
    ])

    norms = np.linalg.norm(vectors, axis=1)

    assert np.allclose(norms, 1.0)


def test_document_text_preserved(fake_model):

    texts = ["Operating revenue was disclosed."]

    embedder.embed_documents(texts)

    assert fake_model.calls[0]["texts"] == texts


def test_batch_configuration(fake_model):

    embedder.embed_documents(
        ["Financial statement."],
        batch_size=8,
        show_progress=True,
    )

    kwargs = fake_model.calls[0]["kwargs"]

    assert kwargs["batch_size"] == 8
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["convert_to_numpy"] is True
    assert kwargs["show_progress_bar"] is True


# -----------------------------------------
# Query embeddings
# -----------------------------------------

def test_query_embedding_shape(fake_model):

    vector = embedder.embed_query(
        "What is the operating revenue?"
    )

    assert vector.shape == (384,)


def test_query_prefix_applied(fake_model):

    query = "What are the debt obligations?"

    embedder.embed_query(query)

    expected = embedder.QUERY_PREFIX + query

    assert fake_model.calls[0]["texts"] == [
        expected
    ]


def test_query_whitespace_removed(fake_model):

    embedder.embed_query("  Revenue growth  ")

    expected = (
        embedder.QUERY_PREFIX + "Revenue growth"
    )

    assert fake_model.calls[0]["texts"] == [
        expected
    ]


# -----------------------------------------
# Invalid document inputs
# -----------------------------------------

@pytest.mark.parametrize(
    "texts",
    [
        [],
        [""],
        ["   "],
        [None],
        [123],
        "Not a list",
    ],
)
def test_invalid_document_inputs(fake_model, texts):

    with pytest.raises(ValueError):
        embedder.embed_documents(texts)

    assert not fake_model.calls


@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123],
)
def test_invalid_queries(fake_model, query):

    with pytest.raises(ValueError):
        embedder.embed_query(query)

    assert not fake_model.calls


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, 1.5, True],
)
def test_invalid_batch_sizes(fake_model, batch_size):

    with pytest.raises(ValueError):
        embedder.embed_documents(
            ["Financial statement."],
            batch_size=batch_size,
        )

    assert not fake_model.calls


# -----------------------------------------
# Token limit validation
# -----------------------------------------

def test_token_limit_boundary(fake_model):

    text = "word " * 510

    vectors = embedder.embed_documents([text])

    assert vectors.shape == (1, 384)


def test_oversized_document_rejected(fake_model):

    text = "word " * 511

    with pytest.raises(
        ValueError,
        match="exceeding",
    ):
        embedder.embed_documents([text])

    assert not fake_model.calls


def test_oversized_query_rejected(fake_model):

    query = "word " * 510

    with pytest.raises(
        ValueError,
        match="exceeding",
    ):
        embedder.embed_query(query)

    assert not fake_model.calls


# -----------------------------------------
# Numerical integrity validation
# -----------------------------------------

def valid_vectors():

    vectors = np.zeros(
        (2, 384),
        dtype=np.float32,
    )

    vectors[:, 0] = 1.0

    return vectors


def test_valid_embeddings():

    embedder.validate_embeddings(
        valid_vectors(),
        expected_count=2,
    )


def test_incorrect_dimensions():

    vectors = np.zeros(
        (2, 128),
        dtype=np.float32,
    )

    with pytest.raises(ValueError, match="shape"):
        embedder.validate_embeddings(vectors, 2)


def test_incorrect_vector_count():

    with pytest.raises(ValueError, match="shape"):
        embedder.validate_embeddings(
            valid_vectors(),
            expected_count=3,
        )


def test_incorrect_dtype():

    vectors = valid_vectors().astype(np.float64)

    with pytest.raises(ValueError, match="float32"):
        embedder.validate_embeddings(vectors, 2)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_embeddings(invalid_value):

    vectors = valid_vectors()

    vectors[0, 0] = invalid_value

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        embedder.validate_embeddings(vectors, 2)


def test_non_normalised_embeddings():

    vectors = valid_vectors() * 2

    with pytest.raises(
        ValueError,
        match="normalised",
    ):
        embedder.validate_embeddings(vectors, 2)


def test_zero_vectors_rejected():

    vectors = np.zeros(
        (2, 384),
        dtype=np.float32,
    )

    with pytest.raises(
        ValueError,
        match="normalised",
    ):
        embedder.validate_embeddings(vectors, 2)
