"""
Reusable semantic embedding engine for FinGuard AI.

Converts document passages and search queries into
normalised numerical vectors for semantic retrieval.
"""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


# -----------------------------------------
# Model configuration
# -----------------------------------------

MODEL_NAME = "BAAI/bge-small-en-v1.5"

MODEL_REVISION = (
    "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
)

EMBEDDING_DIMENSION = 384

MAX_TOKENS = 512

BATCH_SIZE = 16

DEVICE = "cpu"

QUERY_PREFIX = (
    "Represent this sentence for searching "
    "relevant passages: "
)


# -----------------------------------------
# Model loading
# -----------------------------------------

@lru_cache(maxsize=1)
def load_model():
    """
    Load the pretrained embedding model once
    and reuse it within the current process.
    """

    model = SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device=DEVICE,
    )

    if model.get_embedding_dimension() != EMBEDDING_DIMENSION:
        raise ValueError(
            "Unexpected model embedding dimension."
        )

    if model.max_seq_length != MAX_TOKENS:
        raise ValueError(
            "Unexpected model token limit."
        )

    return model


# -----------------------------------------
# Input validation
# -----------------------------------------

def validate_texts(texts, model):
    """
    Reject empty inputs and text exceeding
    the model's token capacity.
    """

    if not isinstance(texts, list) or not texts:
        raise ValueError(
            "Expected a non-empty list of texts."
        )

    for index, text in enumerate(texts):

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Text at index {index} is invalid or empty."
            )

        token_count = len(
            model.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False,
            )
        )

        if token_count > model.max_seq_length:
            raise ValueError(
                f"Text at index {index} contains "
                f"{token_count} tokens, exceeding "
                f"the {model.max_seq_length}-token limit."
            )


# -----------------------------------------
# Numerical validation
# -----------------------------------------

def validate_embeddings(embeddings, expected_count):
    """
    Validate vector dimensions, numerical values,
    data type and normalisation.
    """

    expected_shape = (
        expected_count,
        EMBEDDING_DIMENSION,
    )

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Expected shape {expected_shape}, "
            f"received {embeddings.shape}."
        )

    if embeddings.dtype != np.float32:
        raise ValueError(
            "Embeddings must use float32."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings contain non-finite values."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-5,
    ):
        raise ValueError(
            "Embeddings are not correctly normalised."
        )


# -----------------------------------------
# Document embedding
# -----------------------------------------

def embed_documents(
    texts,
    batch_size=BATCH_SIZE,
    show_progress=False,
):
    """
    Convert document passages into a matrix
    of normalised embeddings.
    """

    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size < 1
    ):
        raise ValueError(
            "Batch size must be a positive integer."
        )

    model = load_model()

    validate_texts(texts, model)

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress,
    )

    validate_embeddings(
        embeddings,
        expected_count=len(texts),
    )

    return embeddings


# -----------------------------------------
# Query embedding
# -----------------------------------------

def embed_query(query):
    """
    Convert a natural-language search query
    into one normalised embedding vector.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Search query cannot be empty."
        )

    model = load_model()

    prepared_query = QUERY_PREFIX + query.strip()

    validate_texts(
        [prepared_query],
        model,
    )

    embeddings = model.encode(
        [prepared_query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    validate_embeddings(
        embeddings,
        expected_count=1,
    )

    return embeddings[0]
