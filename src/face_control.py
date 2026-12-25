import numpy as np
from numba import njit
from kernels import fused_projection, integer_core_cg


@njit(cache=True)
def active_face(index, B, initial, upper, maxiter):
    (d, P) = index.shape
    M = len(B)
    degree = np.zeros(M)
    for j in range(P):
        for h in range(d):
            degree[index[h, j]] += 1
    L = max(1.0, d * np.max(degree))
    x = np.minimum(upper, np.maximum(0.0, initial))
    y = x.copy()
    a = 1.0
    for step in range(maxiter):
        fit = fused_projection(index, y, M)
        gradient = np.zeros(P)
        for j in range(P):
            for h in range(d):
                gradient[j] += fit[index[h, j]] - B[index[h, j]]
        new = np.minimum(upper, np.maximum(0.0, y - gradient / L))
        an = (1.0 + np.sqrt(1.0 + 4.0 * a * a)) / 2.0
        y = new + (a - 1.0) / an * (new - x)
        x = new
        a = an
        if (step + 1) % 50 == 0:
            rounded = np.rint(x)
            if np.array_equal(fused_projection(index, rounded, M), B):
                return (rounded, step + 1, True)
            free = np.flatnonzero(x > 1e-07)
            if len(free) < P and len(free) > 0:
                (answer, _, ok) = integer_core_cg(
                    index[:, free],
                    B,
                    x[free],
                    upper[free],
                    min(1500, max(20, 4 * len(free))),
                )
                if ok:
                    result = np.zeros(P)
                    result[free] = answer
                    return (result, step + 1, True)
    return (initial, maxiter, False)
