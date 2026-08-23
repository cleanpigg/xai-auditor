"""Ranking evaluation metrics including Top-K Jaccard and Rank-Biased Overlap (RBO)."""

import math
from typing import Any, List, Sequence, Set


def top_k_jaccard_similarity(
    list_a: Sequence[Any],
    list_b: Sequence[Any],
    k: int = 3,
) -> float:
    """
    Compute Jaccard similarity between top-k elements of two lists:
    J_k = |A_k cap B_k| / |A_k cup B_k|
    """
    if k <= 0:
        return 1.0

    set_a = set(list_a[:k])
    set_b = set(list_b[:k])

    union = set_a | set_b
    if not union:
        return 1.0

    intersection = set_a & set_b
    return len(intersection) / len(union)


# Alias
top_k_jaccard = top_k_jaccard_similarity



def rank_biased_overlap(
    list_a: Sequence[Any],
    list_b: Sequence[Any],
    p: float = 0.9,
    k: int = 10,
) -> float:
    """
    Compute Rank-Biased Overlap (RBO) between two ranked lists.
    RBO is a top-weighted ranking similarity metric that models user persistence
    with probability p.
    
    Equation:
    RBO = (1 - p) * sum_{d=1}^k (p^{d-1} * A_d) + p^k * A_k
    where A_d = |list_a[1:d] cap list_b[1:d]| / d
    """
    if not list_a or not list_b:
        return 0.0

    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"Persistence parameter p must be in (0, 1), got {p}")

    depth = min(k, len(list_a), len(list_b))
    if depth == 0:
        return 0.0

    seen_a: Set[Any] = set()
    seen_b: Set[Any] = set()
    overlap_count = 0
    score = 0.0

    for d in range(1, depth + 1):
        item_a = list_a[d - 1]
        item_b = list_b[d - 1]

        if item_a in seen_b:
            overlap_count += 1
        seen_a.add(item_a)

        if item_b in seen_a:
            overlap_count += 1
        seen_b.add(item_b)

        # Agreement at depth d: A_d = overlap / d
        agreement = len(seen_a & seen_b) / d
        weight = (1.0 - p) * (p ** (d - 1))
        score += weight * agreement

    # Extrapolated tail bound
    final_agreement = len(seen_a & seen_b) / depth
    score += (p ** depth) * final_agreement

    return max(0.0, min(1.0, score))


def kendall_tau_distance(list_a: Sequence[Any], list_b: Sequence[Any]) -> float:
    """
    Compute normalized Kendall tau distance (fraction of discordant pairs)
    between two permutations of identical items.
    """
    items = list(list_a)
    n = len(items)
    if n <= 1:
        return 0.0

    rank_a = {item: idx for idx, item in enumerate(list_a)}
    rank_b = {item: idx for idx, item in enumerate(list_b)}

    discordant = 0
    total_pairs = n * (n - 1) // 2

    for i in range(n):
        for j in range(i + 1, n):
            u, v = items[i], items[j]
            if u not in rank_b or v not in rank_b:
                continue
            dir_a = rank_a[u] - rank_a[v]
            dir_b = rank_b[u] - rank_b[v]
            if (dir_a * dir_b) < 0:
                discordant += 1

    return discordant / total_pairs if total_pairs > 0 else 0.0
