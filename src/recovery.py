import time
import numpy as np
from kernels import (
    discovery_exposure,
    conditional_caps,
    subperiod_possible,
    fused_em,
    direct_graph,
    fused_projection,
)
from certified_peeling import peel
from interval_control import bounds as interval_bounds, solve


def recover(
    index,
    snapshots,
    final,
    witness_ids,
    witness_offsets,
    bf_index,
    bits_size,
    discovery_partition,
):
    started = time.perf_counter()
    (d, N) = index.shape
    M = np.asarray(final).size
    T = len(snapshots) + 1
    rates = None
    estimate = np.zeros(N)
    previous = np.zeros(M)
    stamps = np.zeros(bits_size, np.int32)
    first = np.empty(bits_size, np.int32)
    epoch_base = 0
    (block_offsets, frame_blocks) = discovery_partition
    if len(frame_blocks) != T + 1:
        raise ValueError("Discovery partition must bind every counter interval")
    fine_stamps = np.zeros(bits_size, np.int32)
    fine_base = 0
    for epoch, counters in enumerate(list(snapshots) + [final]):
        b = np.asarray(counters, dtype=np.float64).reshape(-1) - previous
        interval_mass = float(b.sum() / d)
        previous = np.asarray(counters, dtype=np.float64).reshape(-1)
        W = np.asarray(
            witness_ids[witness_offsets[epoch] : witness_offsets[epoch + 1]], np.int64
        )
        np.subtract.at(b, index[:, W].reshape(-1), 1.0)
        np.add.at(estimate, W, 1.0)
        if np.any(b < 0):
            raise ValueError("Witness exceeds actual released counter mass")
        (selected, upper, coverage) = conditional_caps(
            index, b, bf_index, W, stamps, first, epoch_base + epoch + 1
        )
        if len(selected):
            allowed = subperiod_possible(
                bf_index,
                selected,
                witness_ids,
                block_offsets,
                frame_blocks[epoch],
                frame_blocks[epoch + 1],
                fine_stamps,
                fine_base,
            )
            selected = selected[allowed]
            upper = upper[allowed]
            coverage = coverage[allowed]
        P = len(selected)
        if not P:
            continue
        absolute = index[:, selected]
        (rows, where, indptr, columns) = direct_graph(absolute, M)
        B = b[rows]
        (exact, core, remaining, _) = peel(where, B, indptr, columns)
        estimate[selected] += exact
        B = remaining
        if not len(core):
            continue
        selected = selected[core]
        coverage = coverage[core]
        where = where[:, core]
        upper = np.min(B[where], axis=0)
        P = len(core)
        (lo, hi, valid, _) = interval_bounds(where, B, upper)
        if (
            valid
            and np.array_equal(lo, hi)
            and np.array_equal(fused_projection(where, lo, len(B)), B)
        ):
            estimate[selected] += lo
            continue
        if rates is None:
            H = min(T, 128)
            calibration_ids = witness_ids[: witness_offsets[H]]
            presence = np.bincount(calibration_ids, minlength=N)
            counter_mass = np.asarray(
                [np.asarray(x).sum() / d for x in list(snapshots) + [final]]
            )
            masses = np.diff(np.r_[0.0, counter_mass])
            mean_mass = float(masses[:H].mean())
            weights = masses[:H] / max(1e-15, mean_mass)
            exposure = discovery_exposure(
                bf_index, calibration_ids, witness_offsets[: H + 1], bits_size, weights
            )
            rates = (presence + 0.5) / np.maximum(1e-12, exposure + 0.5)
        rate = rates[selected] * (interval_mass / max(1e-15, mean_mass))
        X = np.minimum(upper, np.maximum(1e-12, rate * (1 - coverage)))
        X = fused_em(where, B, X, upper, 20)
        (candidate, _, accepted) = solve(
            where, B, X, upper, min(1000, max(20, 2 * P))
        )
        if accepted:
            X = candidate
        estimate[selected] += X
    estimate = np.rint(estimate)
    return (estimate, time.perf_counter() - started)
