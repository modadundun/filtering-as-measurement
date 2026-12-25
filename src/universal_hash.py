import numpy as np
from numba import njit, prange

P = (1 << 61) - 1


@njit(cache=True, parallel=True)
def batch_hash(data, coeff, widths):
    N = data.shape[0]
    R = len(widths)
    out = np.empty((R, N), np.int32)
    mask = np.uint64(4294967295)
    prime = np.uint64((1 << 61) - 1)
    fields = 1 if data.shape[1] == 4 else 4
    for i in prange(N):
        x0 = (
            np.uint64(data[i, 0])
            | np.uint64(data[i, 1]) << 8
            | np.uint64(data[i, 2]) << 16
            | np.uint64(data[i, 3]) << 24
        )
        x1 = np.uint64(0)
        x2 = np.uint64(0)
        x3 = np.uint64(0)
        if fields == 4:
            x1 = (
                np.uint64(data[i, 4])
                | np.uint64(data[i, 5]) << 8
                | np.uint64(data[i, 6]) << 16
                | np.uint64(data[i, 7]) << 24
            )
            x2 = (
                np.uint64(data[i, 8])
                | np.uint64(data[i, 9]) << 8
                | np.uint64(data[i, 10]) << 16
                | np.uint64(data[i, 11]) << 24
            )
            x3 = np.uint64(data[i, 12])
        for r in range(R):
            lo = coeff[r, 4]
            hi = np.uint64(0)
            for j in range(fields):
                x = x0 if j == 0 else x1 if j == 1 else x2 if j == 2 else x3
                a = coeff[r, j]
                product = a * x
                high = (a >> 32) * x + ((a & mask) * x >> 32) >> 32
                new = lo + product
                hi += high + np.uint64(new < lo)
                lo = new
            value = (lo & prime) + (lo >> 61) + (hi << 3)
            if value >= prime:
                value -= prime
            out[r, i] = np.int32(value % widths[r])
    return out


def packed_coefficients(rows):
    result = np.zeros((len(rows), 5), np.uint64)
    for i, row in enumerate(rows):
        result[i, : len(row) - 1] = row[:-1]
        result[i, 4] = row[-1]
    return result
