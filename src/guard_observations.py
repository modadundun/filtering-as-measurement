import numpy as np
from numba import njit


@njit(cache=True)
def replay_guard(
    events,
    cm_positions,
    hf_positions,
    bf_positions,
    depth,
    width,
    nslots,
    nper,
    bits_size,
    interval,
    discovery_interval=2500,
    regular=False,
):
    refresh_discovery = True
    refresh_every = 1
    counters = np.zeros((depth, width), np.int64)
    slots = np.full((nslots, nper), -1, np.int64)
    values = np.zeros((nslots, nper), np.int64)
    bits = np.zeros(bits_size, np.bool_)
    tracked = np.empty(cm_positions.shape[0], np.int64)
    ntracked = 0
    history = np.empty((len(events) // interval, depth, width), np.int64)
    nsamples = 0
    guard_history = np.empty((len(events) // interval, nslots), np.int64)
    tail_bucket = np.zeros(nslots, np.int64)
    max_guard = 0
    slots[:, 0] = 0
    exports = 0
    export_values = np.empty(len(events), np.int64)
    seen = np.full(cm_positions.shape[0], -1, np.int64)
    export_ids = np.empty(len(events), np.int64)
    export_offsets = np.empty(len(events) // interval + 2, np.int64)
    export_offsets[0] = 0
    registration_counts = np.empty(len(events) // interval, np.int64)
    block_offsets = np.empty(len(events) // discovery_interval + 3, np.int64)
    block_offsets[0] = 0
    block_parent = np.empty(len(events) // discovery_interval + 2, np.int64)
    nblocks = 0
    for idx in range(len(events)):
        key = events[idx]
        slot = hf_positions[key]
        handled = False
        tail = -1
        volume = 0
        for j in range(1, nper):
            if slots[slot, j] == -1 or slots[slot, j] == key:
                slots[slot, j] = key
                values[slot, j] += 1
                handled = True
                break
        if not handled:
            jmin = 1
            for j in range(2, nper):
                if values[slot, j] < values[slot, jmin]:
                    jmin = j
            values[slot, 0] += 1
            max_guard = max(max_guard, values[slot, 0])
            if values[slot, 0] < 8 * values[slot, jmin]:
                tail = key
                volume = 1
            else:
                tail = slots[slot, jmin]
                volume = values[slot, jmin]
                slots[slot, 0] = (slots[slot, 0] + 9 * volume - 1) % 4294967296
                values[slot, 0] = 0
                slots[slot, jmin] = key
                values[slot, jmin] = 1
            tail_bucket[slot] += volume
            for row in range(depth):
                counters[row, cm_positions[tail, row]] += volume
            present = True
            for j in range(bf_positions.shape[1]):
                if not bits[bf_positions[tail, j]]:
                    present = False
                    break
            if not present:
                for j in range(bf_positions.shape[1]):
                    bits[bf_positions[tail, j]] = True
                if seen[tail] < 0:
                    tracked[ntracked] = tail
                    seen[tail] = ntracked
                    ntracked += 1
                export_ids[exports] = seen[tail]
                export_values[exports] = volume
                exports += 1
        if (
            (idx + 1) % interval == 0
            if regular
            else idx > interval and idx % interval == 0
        ):
            guard_history[nsamples] = (slots[:, 0] + values[:, 0]) % 4294967296
            if not np.array_equal(guard_history[nsamples], tail_bucket):
                raise ValueError("vote-potential conservation failed at release")
            history[nsamples] = counters
            registration_counts[nsamples] = ntracked
            nsamples += 1
            export_offsets[nsamples] = exports
            if (
                refresh_discovery
                and discovery_interval == 0
                and (nsamples % refresh_every == 0)
            ):
                bits[:] = False
        if (
            refresh_discovery
            and discovery_interval > 0
            and (
                (idx + 1) % discovery_interval == 0
                if regular
                else idx > discovery_interval and idx % discovery_interval == 0
            )
        ):
            block_parent[nblocks] = (
                nsamples - 1
                if (
                    (idx + 1) % interval == 0
                    if regular
                    else idx > interval and idx % interval == 0
                )
                else nsamples
            )
            nblocks += 1
            block_offsets[nblocks] = exports
            bits[:] = False
    export_offsets[nsamples + 1] = exports
    block_parent[nblocks] = nsamples
    nblocks += 1
    block_offsets[nblocks] = exports
    return (
        counters,
        slots,
        values,
        bits,
        tracked[:ntracked],
        history[:nsamples],
        registration_counts[:nsamples],
        exports,
        export_ids[:exports],
        export_offsets[: nsamples + 2],
        block_offsets[: nblocks + 1],
        block_parent[:nblocks],
        export_values[:exports],
        guard_history[:nsamples],
        (slots[:, 0] + values[:, 0]) % 4294967296,
        tail_bucket,
        max_guard,
    )
