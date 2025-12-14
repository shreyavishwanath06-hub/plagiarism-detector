from collections import Counter
import math

# ------------- COSINE SIMILARITY ------------- #

def cosine_similarity_from_counters(counter_a: Counter, counter_b: Counter) -> float:
    common_keys = set(counter_a.keys()) & set(counter_b.keys())
    dot = sum(counter_a[k] * counter_b[k] for k in common_keys)

    norm_a = math.sqrt(sum(v * v for v in counter_a.values()))
    norm_b = math.sqrt(sum(v * v for v in counter_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ------------- JACCARD SIMILARITY (SETS) ------------- #

def jaccard_similarity(set_a, set_b) -> float:
    if not set_a and not set_b:
        return 1.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    return intersection / union


# ------------- LCS (LONGEST COMMON SUBSEQUENCE) ------------- #

def lcs_length(seq_a, seq_b) -> int:
    n, m = len(seq_a), len(seq_b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq_a[i - 1] == seq_b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[n][m]


def lcs_normalized(seq_a, seq_b) -> float:
    if not seq_a and not seq_b:
        return 1.0
    L = lcs_length(seq_a, seq_b)
    return (2 * L) / (len(seq_a) + len(seq_b))


# ------------- COMBINED VECTOR (TOKENS + STRUCTURE) ------------- #

def build_combined_counter(token_freq: Counter, structural_feats: dict) -> Counter:
    """
    Combine token frequencies and structural features into one vector.
    Structural features are added as separate dimensions.
    """
    combined = Counter(token_freq)
    for key, value in structural_feats.items():
        combined[f"STRUCT_{key}"] = float(value)
    return combined


# ------------- HIGH-LEVEL SIMILARITY COMPUTATION ------------- #

def compute_code_similarities(feats_a: dict, feats_b: dict):
    """
    feats_a / feats_b come from extract_code_features_from_path in code_features.py
    Returns (cosine, lcs_norm, jaccard).
    """
    # Combined vectors
    vec_a = build_combined_counter(feats_a['token_freq'], feats_a['structural_feats'])
    vec_b = build_combined_counter(feats_b['token_freq'], feats_b['structural_feats'])
    cosine = cosine_similarity_from_counters(vec_a, vec_b)

    # LCS
    lcs_norm = lcs_normalized(feats_a['token_seq'], feats_b['token_seq'])

    # Jaccard
    jacc = jaccard_similarity(feats_a['token_set'], feats_b['token_set'])

    return cosine, lcs_norm, jacc
