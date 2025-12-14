# report_similarity.py

from typing import Tuple
from report_features import (
    tfidf_cosine_similarity,
    get_ngrams,
    jaccard_similarity,
    embedding_cosine_similarity,
    clean_text,
)


def compute_report_similarities(text_a: str, text_b: str) -> Tuple[float, float, float]:
    """
    Compute (tfidf_cosine, ngram_jaccard, embedding_cosine)
    for two report texts.
    """
    # 1. TF-IDF cosine
    tfidf_sim = tfidf_cosine_similarity(text_a, text_b)

    # 2. word 3-gram Jaccard
    ngrams_a = get_ngrams(text_a, n=3)
    ngrams_b = get_ngrams(text_b, n=3)
    ngram_jacc = jaccard_similarity(ngrams_a, ngrams_b)

    # 3. embedding cosine
    emb_sim = embedding_cosine_similarity(text_a, text_b)

    return tfidf_sim, ngram_jacc, emb_sim
