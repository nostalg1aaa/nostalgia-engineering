"""Positive directed arc routing. Arc order carries identity even for parallel links."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree


def snap(xy, points, limit):
    """Metric input; index -1 means reject. Also returns second-nearest margin."""
    if not 0 <= limit < np.inf or len(xy) == 0:
        raise ValueError("support")
    d, i = cKDTree(xy).query(np.atleast_2d(points), k=2)
    return np.where(d[:, 0] <= limit, i[:, 0], -1), d[:, 0], d[:, 1] - d[:, 0]


def _ids(values, n):
    ids = np.asarray(values)
    if ids.size and (ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= n)):
        raise ValueError("integer node ID outside graph")
    return ids.astype(np.int64)


class Graph:
    def __init__(self, n, u, v):
        if not isinstance(n, (int, np.integer)) or not 1 <= n <= 2**31 - 1:
            raise ValueError("graph size")
        self.n = n = int(n)
        self.u, self.v = _ids(u, n), _ids(v, n)
        if (
            n < 1
            or self.u.ndim != 1
            or self.u.shape != self.v.shape
            or any(np.any((a < 0) | (a >= n)) for a in [self.u, self.v])
        ):
            raise ValueError("nodes")
        key = self.u * n + self.v
        self.order = np.argsort(key, kind="stable")
        self.keys, self.first, self.count = np.unique(
            key[self.order], return_index=True, return_counts=True
        )
        self.duplicates = [
            self.order[i : i + c] for i, c in zip(self.first, self.count) if c > 1
        ]
        self.dupidx = np.flatnonzero(self.count > 1)

    def matrix(self, cost):
        c = np.asarray(cost, float)
        if c.shape != self.u.shape or np.any(np.isnan(c) | (c <= 0)):
            raise ValueError("use +inf for closures")
        ids = self.order[self.first].copy()
        for k, r in zip(self.dupidx, self.duplicates):
            ids[k] = r[c[r].argmin()]
        good = np.isfinite(c[ids])
        ij = self.keys[good]
        mat = csr_matrix(
            (
                c[ids[good]],
                ij % self.n,
                np.r_[0, np.cumsum(np.bincount(ij // self.n, minlength=self.n))],
            ),
            shape=(self.n, self.n),
        )
        return mat, ids

    def scc(self, cost):
        return connected_components(self.matrix(cost)[0], connection="strong")

    def paths(self, cost, pairs):
        mat, ids = self.matrix(cost)
        pairs = _ids(pairs, self.n)
        if pairs.shape == (0,):
            return np.empty(0), []
        if pairs.shape == (2,):
            pairs = pairs.reshape(1, 2)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("OD")
        if mat.nnz and mat.data.max() > np.finfo(float).max / max(1, self.n - 1):
            raise ArithmeticError("rescale path costs")
        src, inv = np.unique(pairs[:, 0], return_inverse=True)
        d, p = dijkstra(mat, indices=src, return_predecessors=True)
        times = d[inv, pairs[:, 1]]
        paths = []
        keys = []
        for (s, t), j, ok in zip(pairs, inv, np.isfinite(times)):
            if not ok:
                paths.append(None)
                continue
            path = []
            while s != t:
                a = int(p[j, t])
                path.append(a * self.n + int(t))
                t = a
            keys.extend(path[::-1])
            paths.append(len(path))
        idx = ids[np.searchsorted(self.keys, np.array(keys, dtype=int))]
        off = 0
        for i, k in enumerate(paths):
            if k is not None:
                paths[i] = tuple(idx[off : off + k].tolist())
                off += k
        return times, paths
