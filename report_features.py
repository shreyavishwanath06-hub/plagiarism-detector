# report_features.py

import re
import numpy as np
from typing import List, Set, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer


# --------- BASIC TEXT CLEANING --------- #

def clean_text(text: str) -> str:
    """Lowercase and remove extra whitespace."""
    text = text.lower()
    # remove weird control characters
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# --------- N-GRAMS (WORD LEVEL) --------- #

def get_ngrams(text: str, n: int = 3) -> Set[str]:
    """Return a set of word n-grams (default trigrams)."""
    cleaned = clean_text(text)
    tokens = cleaned.split()
    grams = []
    for i in range(len(tokens) - n + 1):
        grams.append(" ".join(tokens[i:i + n]))
    return set(grams)


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    return inter / union


# --------- TF-IDF COSINE SIMILARITY --------- #

def tfidf_cosine_similarity(text_a: str, text_b: str) -> float:
    """
    Compute TF-IDF cosine similarity between two texts.
    Fits a tiny vectorizer on the pair (fine for small project).
    """
    docs = [clean_text(text_a), clean_text(text_b)]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(docs)  # shape (2, vocab_size)
    vec_a = tfidf_matrix[0].toarray()[0]
    vec_b = tfidf_matrix[1].toarray()[0]

    return cosine_similarity(vec_a, vec_b)


# --------- SENTENCE EMBEDDINGS --------- #

_EMBED_MODEL = None  # global cache


def get_embedding_model() -> SentenceTransformer:
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        # lightweight but good general-purpose model
        _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBED_MODEL


def embedding_cosine_similarity(text_a: str, text_b: str) -> float:
    model = get_embedding_model()
    texts = [clean_text(text_a), clean_text(text_b)]
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    vec_a, vec_b = embeddings[0], embeddings[1]
    return float(np.dot(vec_a, vec_b))


# --------- GENERIC COSINE FOR NUMPY VECTORS --------- #

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    num = float(np.dot(vec_a, vec_b))
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    return num / denom
