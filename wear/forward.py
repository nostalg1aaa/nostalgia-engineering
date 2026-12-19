"""Normalized tread kernels. Coordinates (x,v) span [-1,1] by [0,1]."""
import numpy as np
from scipy.optimize import nnls

WIDTH, RUN = 1.42, .32
AREA = WIDTH * RUN


def grid(nx=25, nv=17):
    return np.meshgrid((np.arange(nx)+.5)*2/nx-1, (np.arange(nv)+.5)/nv)


def kernels(x, v):
    lateral = [np.exp(-.5*(x/.30)**2),
               (np.exp(-.5*((x-.47)/.16)**2) + np.exp(-.5*((x+.47)/.16)**2))/2]
    depth = [np.exp(-.5*((v-.66)/.155)**2),
             np.exp(-.5*((v-.36)/.155)**2)]
    return np.stack([a*b for a in lateral for b in depth], axis=-1)


_NORM = kernels(*grid(300, 200)).mean(axis=(0, 1))


def basis(x, v):
    return kernels(x, v) / _NORM


def geometry(x, v):
    return np.stack([np.ones_like(x), x, 2*v-1], axis=-1)


def problem_matrix(k, kind):
    if kind == "uniform":
        return np.ones((*k.shape[:-1], 1))
    if kind == "single":
        return k[..., :2].mean(axis=-1, keepdims=True)
    if kind == "undirected":
        return np.stack([k[..., :2].mean(axis=-1), k[..., 2:].mean(axis=-1)], axis=-1)
    return k


def fit_shape(k, g, z, anchors, kind="direction", regularize=False, sigma=.18):
    """Anchor likelihood is the same geometrical nuisance term shared across models."""
    if not (np.any(anchors & np.isfinite(z)) and np.count_nonzero(np.isfinite(z)) >= 8):
        raise ValueError("too few observations or reference points")
    mask = np.isfinite(z)
    k = problem_matrix(k, kind)
    width = k.shape[-1]
    design = np.column_stack([k, g])
    # Outside reference readings have their own calibrated no-traffic status.
    design = design.copy()
    design[anchors, :width] = 0
    penalty = np.zeros((2, width+3))
    if regularize and width == 4:
        penalty[0, :4] = [1,-1,0,0]
        penalty[1, :4] = [0,0,1,-1]
    design = np.vstack([design[mask], penalty * (.5 if regularize else 0)])
    target = np.r_[z[mask], 0., 0.]
    traffic, datum = design[:, :width], design[:, width:]
    orthogonal, r = np.linalg.qr(datum, mode="reduced")
    if np.linalg.matrix_rank(r) < 3:
        raise ValueError("measurement must span 3 datum coordinates")
    reduced = traffic - orthogonal @ (orthogonal.T @ traffic)
    rhs = target - orthogonal @ (orthogonal.T @ target)
    coeff, _ = nnls(reduced, rhs)
    offset = np.linalg.solve(r, orthogonal.T @ (target-traffic @ coeff))
    residual = target - design @ np.r_[coeff, offset]
    # Finite discrepancy floor for working pseudo-likelihood, with effective spatial correlation.
    variance = max(sigma**2, np.mean(residual**2))
    covariance = 3.5 * variance * np.linalg.pinv(reduced.T @ reduced)
    return coeff, offset, covariance


def summaries(coeff):
    total = np.sum(coeff)
    return np.array([total, (coeff[0]+coeff[2])/max(total, 1e-12),
                     (coeff[2]+coeff[3])/max(total, 1e-12)])


def basismatrix():
    x, v = grid()
    return basis(x, v), geometry(x, v)
