"""
Tanimoto (Jaccard) kernel SVM for binary molecular fingerprints.

The classical QSAR workhorse, and a genuinely strong baseline on datasets of this
size. It is not an ensemble, so including it widens the paper's model-family
coverage from "five variants of boosted trees" to a real comparison.

For binary vectors the Tanimoto kernel is

    K(x, y) = <x, y> / (|x|^2 + |y|^2 - <x, y>)

which is a valid positive-definite kernel on binary data (Ralaivola et al.,
Neural Networks 2005), so SVC(kernel="precomputed") is exact rather than a hack.
"""
from __future__ import annotations

import numpy as np


def tanimoto_kernel(X: np.ndarray, Y: np.ndarray | None = None,
                    dtype=np.float32) -> np.ndarray:
    """Tanimoto kernel matrix. X: (n, d) binary. Returns (n, m)."""
    X = np.asarray(X, dtype=dtype)
    Y = X if Y is None else np.asarray(Y, dtype=dtype)
    dot = X @ Y.T
    nx = (X * X).sum(axis=1)[:, None]
    ny = (Y * Y).sum(axis=1)[None, :]
    denom = nx + ny - dot
    # identical all-zero vectors would give 0/0; define their similarity as 1
    with np.errstate(divide="ignore", invalid="ignore"):
        K = np.where(denom > 0, dot / denom, 1.0)
    return K.astype(dtype)


def minmax_kernel(X: np.ndarray, Y: np.ndarray | None = None,
                  dtype=np.float32) -> np.ndarray:
    """MinMax kernel - the count-fingerprint generalisation of Tanimoto."""
    X = np.asarray(X, dtype=dtype)
    Y = X if Y is None else np.asarray(Y, dtype=dtype)
    n, m = len(X), len(Y)
    K = np.empty((n, m), dtype=dtype)
    for i in range(n):
        mn = np.minimum(X[i], Y).sum(axis=1)
        mx = np.maximum(X[i], Y).sum(axis=1)
        K[i] = np.where(mx > 0, mn / mx, 1.0)
    return K
