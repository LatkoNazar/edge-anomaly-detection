"""Anonymous product grouping. Component IDs are local to a snapshot."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import silhouette_score


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def discover(x, k=None):
    """Select graph connectivity by cosine silhouette on fit vectors only."""
    if len(x) < 2:
        return np.zeros(len(x), dtype=int)
    z = normalize(x)
    dist = np.maximum(1 - z @ z.T, 0)
    np.fill_diagonal(dist, np.inf)
    sizes = (
        [min(k, len(x) - 1)]
        if k is not None
        else [i for i in (4, 8, 16, 32, 64) if i < len(x)]
    )
    if not sizes:
        return np.zeros(len(x), dtype=int)
    near = dist.argpartition(np.array(sizes) - 1, axis=1)[:, : max(sizes)]
    np.fill_diagonal(dist, 0)
    best = np.zeros(len(x), dtype=int)
    high = -np.inf
    previous = None
    for size in sizes:
        rows = np.repeat(np.arange(len(z)), size)
        graph = csr_matrix(
            (np.ones(rows.size), (rows, near[:, :size].ravel())), shape=dist.shape
        )
        count, labels = connected_components(graph, directed=False)
        if k is not None:
            return labels
        if count == 1:
            break
        if count == previous:
            continue
        previous = count
        score = silhouette_score(dist, labels, metric="precomputed")
        if score > high:
            best, high = labels, score
    return best
