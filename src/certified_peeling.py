import numpy as np
from numba import njit


@njit(cache=True)
def peel(index, b, indptr, columns):
    P = index.shape[1]
    M = len(b)
    values = b.copy()
    degree = np.diff(indptr)
    solved = np.zeros(P, np.bool_)
    result = np.zeros(P)
    zero_queued = np.zeros(M, np.bool_)
    queue = np.empty(max(1, 2 * M), np.int64)
    head = 0
    tail = 0
    contradictions = 0
    for row in range(M):
        if values[row] == 0:
            queue[tail] = row
            tail += 1
            zero_queued[row] = True
        elif degree[row] == 1:
            queue[tail] = row
            tail += 1
    while head < tail:
        row = queue[head]
        head += 1
        if degree[row] == 0:
            continue
        if values[row] != 0 and degree[row] != 1:
            continue
        begin = indptr[row]
        end = indptr[row + 1]
        for offset in range(begin, end):
            key = columns[offset]
            if solved[key]:
                continue
            value = 0.0 if values[row] == 0 else values[row]
            feasible = True
            for d in range(index.shape[0]):
                if value > values[index[d, key]]:
                    feasible = False
                    break
            if not feasible:
                contradictions += 1
                continue
            solved[key] = True
            result[key] = value
            for d in range(index.shape[0]):
                r = index[d, key]
                values[r] -= value
                old = degree[r]
                degree[r] -= 1
                if values[r] == 0 and (not zero_queued[r]):
                    queue[tail] = r
                    tail += 1
                    zero_queued[r] = True
                elif degree[r] == 1 and old != 1:
                    queue[tail] = r
                    tail += 1
            if value != 0:
                break
    return (result, np.flatnonzero(~solved), values, contradictions)
