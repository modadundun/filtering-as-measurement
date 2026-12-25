import numpy as np
from numba import njit


@njit(cache=True)
def conditional_caps(index, b, bf_index, witnesses, stamps, first, epoch):
    for rank in range(len(witnesses)):
        key = witnesses[rank]
        for h in range(bf_index.shape[0]):
            pos = bf_index[h, key]
            if stamps[pos] != epoch:
                stamps[pos] = epoch
                first[pos] = rank + 1
    selected = np.empty(index.shape[1], np.int64)
    upper = np.empty(index.shape[1], np.float64)
    coverage = np.empty(index.shape[1], np.float64)
    P = 0
    for key in range(index.shape[1]):
        cap = b[index[0, key]]
        for row in range(1, index.shape[0]):
            cap = min(cap, b[index[row, key]])
            if cap == 0:
                break
        if cap <= 0:
            continue
        last = 0
        possible = True
        for h in range(bf_index.shape[0]):
            pos = bf_index[h, key]
            if stamps[pos] != epoch:
                possible = False
                break
            last = max(last, first[pos])
        if possible:
            selected[P] = key
            upper[P] = cap
            coverage[P] = last / (len(witnesses) + 1.0)
            P += 1
    return (selected[:P], upper[:P], coverage[:P])


@njit(cache=True)
def subperiod_possible(
    bf_index, selected, witness_ids, offsets, begin, end, stamps, base
):
    possible = np.zeros(len(selected), np.bool_)
    for block in range(begin, end):
        stamp = base + block + 1
        W = witness_ids[offsets[block] : offsets[block + 1]]
        for key in W:
            for h in range(bf_index.shape[0]):
                stamps[bf_index[h, key]] = stamp
        for i in range(len(selected)):
            if possible[i]:
                continue
            key = selected[i]
            covered = True
            for h in range(bf_index.shape[0]):
                if stamps[bf_index[h, key]] != stamp:
                    covered = False
                    break
            if covered:
                possible[i] = True
    return possible


@njit(cache=True)
def discovery_exposure(bf_index, witness_ids, offsets, bits_size, weights):
    N = bf_index.shape[1]
    stamps = np.zeros(bits_size, np.int32)
    first = np.empty(bits_size, np.int32)
    exposure = np.zeros(N)
    for epoch in range(len(offsets) - 1):
        W = witness_ids[offsets[epoch] : offsets[epoch + 1]]
        for rank in range(len(W)):
            key = W[rank]
            for h in range(bf_index.shape[0]):
                pos = bf_index[h, key]
                if stamps[pos] != epoch + 1:
                    stamps[pos] = epoch + 1
                    first[pos] = rank + 1
        for key in range(N):
            last = 0
            covered = True
            for h in range(bf_index.shape[0]):
                pos = bf_index[h, key]
                if stamps[pos] != epoch + 1:
                    covered = False
                    break
                last = max(last, first[pos])
            exposure[key] += weights[epoch] * (
                last / (len(W) + 1.0) if covered else 1.0
            )
    return exposure


@njit(cache=True)
def fused_em(index, B, X, upper, iterations):
    (d, P) = index.shape
    y = np.empty(len(B), np.float64)
    ratio = np.empty(len(B), np.float64)
    for step in range(iterations):
        y[:] = 0.0
        for key in range(P):
            for row in range(d):
                y[index[row, key]] += X[key]
        for row in range(len(B)):
            ratio[row] = B[row] / y[row] if y[row] > 1e-12 else 0.0
        for key in range(P):
            value = 0.0
            for row in range(d):
                value += ratio[index[row, key]]
            X[key] = min(upper[key], X[key] * value / d)
    return X


@njit(cache=True)
def direct_graph(index, M):
    (d, P) = index.shape
    counts = np.zeros(M, np.int64)
    for key in range(P):
        for row in range(d):
            counts[index[row, key]] += 1
    rows = np.flatnonzero(counts)
    lookup = np.empty(M, np.int64)
    indptr = np.empty(len(rows) + 1, np.int64)
    indptr[0] = 0
    for row in range(len(rows)):
        lookup[rows[row]] = row
        indptr[row + 1] = indptr[row] + counts[rows[row]]
    cursor = indptr[:-1].copy()
    columns = np.empty(d * P, np.int64)
    where = np.empty((d, P), np.int64)
    for key in range(P):
        for row in range(d):
            compact = lookup[index[row, key]]
            where[row, key] = compact
            columns[cursor[compact]] = key
            cursor[compact] += 1
    return (rows, where, indptr, columns)


@njit(cache=True)
def fused_projection(index, X, M):
    y = np.zeros(M)
    for key in range(index.shape[1]):
        for row in range(index.shape[0]):
            y[index[row, key]] += X[key]
    return y


@njit(cache=True)
def integer_core_cg(index, B, initial, upper, maxiter):
    (d, P) = index.shape
    M = len(B)
    X = initial.copy()
    projected = fused_projection(index, X, M)
    r = np.zeros(P)
    for key in range(P):
        for row in range(d):
            r[key] += B[index[row, key]] - projected[index[row, key]]
    p = r.copy()
    rs = np.dot(r, r)
    initial_rs = rs
    steps = 0
    for step in range(maxiter):
        projected = fused_projection(index, p, M)
        Ap = np.zeros(P)
        for key in range(P):
            for row in range(d):
                Ap[key] += projected[index[row, key]]
        denominator = np.dot(p, Ap)
        if denominator <= 1e-30:
            break
        alpha = rs / denominator
        X += alpha * p
        r -= alpha * Ap
        steps = step + 1
        new_rs = np.dot(r, r)
        if (
            steps % 5 == 0
            or steps == maxiter
            or new_rs <= max(1e-24, initial_rs * 1e-24)
        ):
            rounded = np.rint(X)
            bounds = True
            for key in range(P):
                if not 0 <= rounded[key] <= upper[key]:
                    bounds = False
                    break
            if bounds:
                fitted = fused_projection(index, rounded, M)
                exact = True
                for row in range(M):
                    if fitted[row] != B[row]:
                        exact = False
                        break
                if exact:
                    return (rounded, steps, True)
        if new_rs <= max(1e-24, initial_rs * 1e-24):
            break
        p = r + new_rs / rs * p
        rs = new_rs
    return (initial, steps, False)
