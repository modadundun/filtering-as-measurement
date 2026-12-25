import numpy as np
from numba import njit
from kernels import direct_graph, fused_projection, integer_core_cg
from face_control import active_face


@njit(cache=True)
def bounds(index, B, upper):
    (rows, where, ptr, col) = direct_graph(index, len(B))
    b = B[rows]
    P = index.shape[1]
    d = index.shape[0]
    lo = np.zeros(P)
    hi = np.floor(upper.copy())
    rlo = np.zeros(len(rows))
    rhi = np.zeros(len(rows))
    for j in range(P):
        for h in range(d):
            rhi[where[h, j]] += hi[j]
    queue = np.arange(P)
    queued = np.ones(P, np.bool_)
    head = 0
    tail = 0
    count = P
    visits = 0
    while count and visits < max(1000, 100 * P):
        j = queue[head]
        head = (head + 1) % P
        count -= 1
        queued[j] = False
        visits += 1
        lower = lo[j]
        higher = hi[j]
        for h in range(d):
            r = where[h, j]
            lower = max(lower, b[r] - rhi[r] + hi[j])
            higher = min(higher, b[r] - rlo[r] + lo[j])
        if higher < lower:
            return (lo, hi, False, visits)
        if lower != lo[j] or higher != hi[j]:
            dl = lower - lo[j]
            dh = higher - hi[j]
            lo[j] = lower
            hi[j] = higher
            for h in range(d):
                r = where[h, j]
                rlo[r] += dl
                rhi[r] += dh
                for at in range(ptr[r], ptr[r + 1]):
                    neighbor = col[at]
                    if not queued[neighbor]:
                        queue[tail] = neighbor
                        tail = (tail + 1) % P
                        count += 1
                        queued[neighbor] = True
    return (lo, hi, True, visits)


def solve(index, B, initial, upper, maxiter):
    (lo, hi, valid, visits) = bounds(index, B, upper)
    if not valid:
        return (initial, 0, False)
    free = np.flatnonzero(hi > lo)
    if not len(free):
        return (
            (lo, visits, True)
            if np.array_equal(fused_projection(index, lo, len(B)), B)
            else (initial, visits, False)
        )
    rhs = B - fused_projection(index, lo, len(B))
    small = index[:, free]
    start = np.minimum(hi[free] - lo[free], np.maximum(0.0, initial[free] - lo[free]))
    cap = hi[free] - lo[free]
    (x, steps, ok) = integer_core_cg(
        small, rhs, start, cap, min(1000, max(20, 2 * len(free)))
    )
    if not ok:
        (x, extra, ok) = active_face(small, rhs, start, cap, 2000)
        steps += extra
    if ok:
        candidate = lo.copy()
        candidate[free] += x
        if np.array_equal(fused_projection(index, candidate, len(B)), B):
            return (candidate, steps + visits, True)
    return (initial, steps + visits, False)
