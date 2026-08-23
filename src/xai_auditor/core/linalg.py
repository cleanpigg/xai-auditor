"""Self-contained numerical, vector, and linear algebra routines."""

import math
from typing import List, Sequence, Tuple, Union


def mean(values: Sequence[float]) -> float:
    """Compute arithmetic mean of a sequence."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def variance(values: Sequence[float], ddof: int = 1) -> float:
    """Compute sample or population variance."""
    n = len(values)
    if n <= ddof:
        return 0.0
    m = mean(values)
    return sum((x - m) ** 2 for x in values) / (n - ddof)


def std_dev(values: Sequence[float], ddof: int = 1) -> float:
    """Compute standard deviation."""
    return math.sqrt(max(0.0, variance(values, ddof=ddof)))


def dot_product(u: Sequence[float], v: Sequence[float]) -> float:
    """Compute inner dot product between two vectors."""
    if len(u) != len(v):
        raise ValueError(f"Vector dimensions do not match: {len(u)} vs {len(v)}")
    return sum(x * y for x, y in zip(u, v))


def euclidean_norm(v: Sequence[float]) -> float:
    """Compute L2 Euclidean norm of a vector."""
    return math.sqrt(sum(x * x for x in v))


def euclidean_distance(u: Sequence[float], v: Sequence[float]) -> float:
    """Compute Euclidean distance between two vectors."""
    if len(u) != len(v):
        raise ValueError(f"Vector dimensions do not match: {len(u)} vs {len(v)}")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(u, v)))


def cosine_similarity(u: Sequence[float], v: Sequence[float]) -> float:
    """Compute cosine similarity between two vectors."""
    norm_u = euclidean_norm(u)
    norm_v = euclidean_norm(v)
    if norm_u < 1e-12 or norm_v < 1e-12:
        return 0.0
    val = dot_product(u, v) / (norm_u * norm_v)
    return max(-1.0, min(1.0, val))


def normalize_unit_l2(v: Sequence[float]) -> List[float]:
    """Normalize vector to unit Euclidean length."""
    norm = euclidean_norm(v)
    if norm < 1e-12:
        return [0.0 for _ in v]
    return [x / norm for x in v]


def matrix_transpose(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    """Transpose a 2D matrix."""
    if not matrix or not matrix[0]:
        return []
    rows = len(matrix)
    cols = len(matrix[0])
    return [[matrix[r][c] for r in range(rows)] for c in range(cols)]


def matrix_vector_mult(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> List[float]:
    """Multiply 2D matrix by vector (M x v)."""
    return [dot_product(row, vector) for row in matrix]


def matrix_matrix_mult(
    A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]
) -> List[List[float]]:
    """Multiply two 2D matrices (A x B)."""
    if not A or not B:
        return []
    rows_A = len(A)
    cols_A = len(A[0])
    rows_B = len(B)
    cols_B = len(B[0])
    if cols_A != rows_B:
        raise ValueError(f"Incompatible matrix shapes for multiplication: ({rows_A}x{cols_A}) and ({rows_B}x{cols_B})")

    B_T = matrix_transpose(B)
    return [[dot_product(row_A, col_B) for col_B in B_T] for row_A in A]


def solve_linear_system_gaussian(
    A: Sequence[Sequence[float]], b: Sequence[float]
) -> List[float]:
    """Solve linear system Ax = b using Gaussian elimination with partial pivoting."""
    n = len(A)
    if n == 0 or len(b) != n:
        raise ValueError("Invalid dimensions for linear system solver.")

    # Augmented matrix [A | b]
    M = [list(A[i]) + [b[i]] for i in range(n)]

    for col in range(n):
        # Partial pivoting
        max_row = col
        max_val = abs(M[col][col])
        for r in range(col + 1, n):
            if abs(M[r][col]) > max_val:
                max_val = abs(M[r][col])
                max_row = r

        if max_row != col:
            M[col], M[max_row] = M[max_row], M[col]

        pivot = M[col][col]
        if abs(pivot) < 1e-12:
            # Add small regularizer to pivot
            pivot = 1e-12 if pivot >= 0 else -1e-12
            M[col][col] = pivot

        # Normalize pivot row
        for c in range(col, n + 1):
            M[col][c] /= pivot

        # Eliminate other rows
        for r in range(n):
            if r != col:
                factor = M[r][col]
                if abs(factor) > 1e-14:
                    for c in range(col, n + 1):
                        M[r][c] -= factor * M[col][c]

    return [M[i][n] for i in range(n)]


def solve_weighted_ridge_regression(
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    weights: Sequence[float],
    alpha: float = 1.0,
) -> List[float]:
    """
    Solve weighted ridge regression problem:
    min_w sum_i w_i * (y_i - X_i * w)^2 + alpha * ||w||_2^2
    Normal equations: (X^T W X + alpha * I) w = X^T W y
    """
    n_samples = len(X)
    if n_samples == 0:
        return []
    n_features = len(X[0])

    # Construct X^T W X and X^T W y
    XTWX = [[0.0] * n_features for _ in range(n_features)]
    XTWy = [0.0] * n_features

    for i in range(n_samples):
        w_i = weights[i]
        x_i = X[i]
        y_i = y[i]
        for j in range(n_features):
            XTWy[j] += w_i * x_i[j] * y_i
            for k in range(n_features):
                XTWX[j][k] += w_i * x_i[j] * x_i[k]

    # Add ridge regularization alpha * I
    for j in range(n_features):
        XTWX[j][j] += alpha

    return solve_linear_system_gaussian(XTWX, XTWy)


def rank_data(values: Sequence[float]) -> List[float]:
    """
    Rank elements in values with fractional tie-handling.
    Returns 1-based ranks (1.0 = lowest value).
    """
    n = len(values)
    if n == 0:
        return []
    # Store (value, original_index)
    indexed = sorted([(val, idx) for idx, val in enumerate(values)], key=lambda item: item[0])
    ranks = [0.0] * n

    i = 0
    while i < n:
        j = i
        # Find all tied elements
        while j + 1 < n and math.isclose(indexed[j + 1][0], indexed[i][0], abs_tol=1e-12):
            j += 1
        # Fractional rank average: sum(i+1..j+1) / count
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            orig_idx = indexed[k][1]
            ranks[orig_idx] = avg_rank
        i = j + 1

    return ranks


def percentile(values: Sequence[float], p: float) -> float:
    """Compute p-th percentile (0.0 to 100.0) of a sequence."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    rank = (p / 100.0) * (n - 1)
    k = math.floor(rank)
    d = rank - k
    if k + 1 < n:
        return sorted_vals[k] + d * (sorted_vals[k + 1] - sorted_vals[k])
    return sorted_vals[k]
