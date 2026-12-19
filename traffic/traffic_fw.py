"""Fully corrective path-column assignment with restricted Frank-Wolfe steps."""

import numpy as np
from scipy.sparse import csc_matrix
from time import perf_counter


@np.errstate(over="raise", invalid="raise", divide="raise")
def assign(
    graph,
    pairs,
    volume,
    t0,
    cap,
    mode="UE",
    tol=0.001,
    rounds=42,
    inner=180,
    alpha=0.15,
    beta=4,
):
    start = perf_counter()
    q, t, c = [np.asarray(x, float) for x in (volume, t0, cap)]
    if (
        q.ndim != 1
        or t.ndim != 1
        or t.shape != graph.u.shape
        or not np.isfinite([alpha, beta, tol]).all()
        or not 0 <= tol < 1
        or any(not isinstance(value, (int, np.integer)) for value in (rounds, inner))
    ):
        raise ValueError("dimensions or convergence parameters")
    if (
        mode not in ("UE", "SO", "AON")
        or len(q) != len(pairs)
        or q.ndim != 1
        or t.shape != c.shape
        or np.any(c <= 0)
        or not np.isfinite(c).all()
        or not np.isfinite(q).all()
        or np.any(q < 0)
        or alpha < 0
        or beta < 1
        or rounds < 1
        or inner < 1
    ):
        raise ValueError("input")
    n = len(q)
    m = len(t)
    f = np.where(np.isfinite(t), t, 0.0)
    b = f * alpha
    g = b * (1 + beta if mode == "SO" else 1)

    def congestion(flow, capacity, coefficient):
        if not alpha:
            return np.zeros_like(flow)
        return coefficient * (np.maximum(flow, 0) / capacity) ** beta

    logs = []
    paths = {}
    owner = []
    w = np.zeros(0)
    x = np.zeros(m)
    for it in range(rounds + 1):
        dist, pp = graph.paths(t + congestion(x, c, g), pairs)
        ok = np.isfinite(dist)
        if it == 0:
            served = np.where(ok, q, 0)
            w = np.zeros(ok.sum())
            w[:] = q[ok]
        for j, path in enumerate(pp):
            if path is not None and (j, path) not in paths:
                paths[j, path] = len(paths)
                owner.append(j)
        w = np.pad(w, (0, len(paths) - len(w)))
        a = csc_matrix(
            (
                np.ones(sum(len(p) for _, p in paths)),
                [e for _, p in paths for e in p],
                np.cumsum([0] + [len(p) for _, p in paths]),
            ),
            shape=(m, len(paths)),
        )
        active = np.unique(a.indices)
        A = a[active].tocsr()
        T = A.T.tocsr()
        z = A @ w
        ft = f[active]
        bt = g[active]
        o = np.asarray(owner, int)
        capacity = c[active]

        def gradient(flow):
            return ft + congestion(flow, capacity, bt)

        def obj(z):
            return float(z @ (ft + congestion(z, capacity, bt) / (beta + 1)))

        def gap(z):
            if not z.any():
                return 0.0
            total = float(z @ gradient(z))
            if not 0 < total < np.inf:
                raise ArithmeticError("rescale travel costs")
            return max(0.0, 1 - float(dist[ok] @ q[ok]) / total)

        row = [it, obj(z), gap(z), 0.0, 0, perf_counter() - start, len(paths)]
        logs.append(row)
        if (it and row[2] <= tol) or mode == "AON" or it == rounds:
            break
        if it == 0:
            x[active] = z
            continue
        # Winner per commodity and a scalar convex line search on the feasible segment.
        for k in range(inner):
            h = gradient(z)
            cost = T @ h
            best = np.full(n, np.inf)
            np.minimum.at(best, o, cost)
            winners = np.flatnonzero(cost == best[o])
            chosen = np.full(n, -1)
            chosen[o[winners]] = winners
            y = np.zeros_like(w)
            y[chosen[ok]] = q[ok]
            delta = A @ y - z
            if -h @ delta <= tol * 0.35 * (h @ z):
                break
            l = 0.0
            r = 1.0
            for _ in range(23):
                u = (l + r) / 2
                if delta @ gradient(z + u * delta) < 0:
                    l = u
                else:
                    r = u
            w += (y - w) * u
            z = A @ w
            row[3] = u
            row[4] = k + 1
        x[active] = z
    x = a @ w
    if (
        not np.allclose(np.bincount(o, weights=w, minlength=n), served, rtol=1e-8)
        or np.min(x, initial=0) < -1e-9
    ):
        raise ArithmeticError("conservation")
    return dict(
        flow=x,
        time=t + congestion(x, c, b),
        unserved=q - served,
        paths=list(paths),
        weights=w,
        log=logs[1:] if mode != "AON" else logs,
        dist=dist,
        converged=mode != "AON" and logs[-1][2] <= tol and not np.any(q > served),
    )
