from typing import NamedTuple
import random
import time
import numpy as np
from recovery import recover
from guard_observations import replay_guard
from potential_runtime import replay_potential_runtime
from universal_hash import P, batch_hash, packed_coefficients
from evaluation import metrics
from complete_metric_semantics import scores

BOUND = 5000


class Layout(NamedTuple):
    depth: int
    width: int
    slots: int
    entries: int
    bloom: int


def load_stream(dataset, directory):
    path = directory / dataset["file"]
    size = dataset["records"]
    if path.suffix == ".npy":
        data = np.load(path, allow_pickle=False)[:size]
        if data.dtype.kind != "V":
            data = data.astype("<u4", copy=False).view("V4")
    elif dataset["key_bytes"] == 13:
        data = np.fromfile(path, dtype="V13", count=size)
    else:
        with path.open(encoding="ascii") as stream:
            chunks = [np.fromstring(line, sep=" ", dtype="<u4") for line in stream]
        data = np.concatenate(chunks)[:size].view("V4")
    (keys, events) = np.unique(data, return_inverse=True)
    if len(data) != size or len(keys) != dataset["unique_keys"]:
        raise ValueError(
            f"{path.name}: input does not match the benchmark record and key counts"
        )
    return (keys, events.astype(np.int32))


def prepare(keys, budget, repeat, depth, entries):
    size = keys.dtype.itemsize
    parts = 1 if size == 4 else 4
    hash_bytes = 12 * (parts + 1) * 8
    bloom_bytes = min(budget // 4, 32768)
    remainder = budget - hash_bytes - bloom_bytes
    light = min(remainder // 2, 65536)
    initial_slots = (remainder - light) // (64 * (size + 4))
    counter_bytes = min(remainder - initial_slots * 64 * (size + 4), 65536) // 16 * 16
    layout = Layout(
        depth,
        counter_bytes // (4 * depth),
        initial_slots * 64 // entries,
        entries,
        bloom_bytes * 8,
    )
    rng = random.Random(12345 + 104729 * repeat)
    coefficients = tuple(
        (tuple((rng.randrange(P) for _ in range(parts + 1))) for _ in range(12))
    )
    data = keys.view(np.uint8).reshape(len(keys), size)
    widths = np.array(
        [layout.slots, *[layout.width] * 4, *[layout.bloom] * 7], dtype=np.uint64
    )
    return (layout, batch_hash(data, packed_coefficients(coefficients), widths))


def replay_inputs(events, layout, positions, cadence):
    return (
        events,
        positions[1 : 1 + layout.depth].T.copy(),
        positions[0].copy(),
        positions[5:].T.copy(),
        *layout,
        BOUND,
        cadence,
        True,
    )


def observe(events, keys, layout, positions, cadence):
    args = replay_inputs(events, layout, positions, cadence)
    result = replay_guard(*args)
    (
        final,
        slots,
        values,
        _,
        tracked,
        history,
        _,
        _,
        witnesses,
        offsets,
        blocks,
        parent,
        _,
        guard_history,
        guard_final,
        transferred,
        _,
    ) = result
    if not np.array_equal(guard_final, transferred):
        raise ValueError("Filter mass conservation failed")
    index = positions[1 : 1 + layout.depth, tracked].astype(np.int64)
    index += np.arange(layout.depth)[:, None] * layout.width
    heavy = np.zeros(len(keys))
    for bucket, counts in zip(slots, values):
        for key, value in zip(bucket[1:], counts[1:]):
            if key >= 0:
                heavy[key] += value
    return {
        "index": index,
        "bf": positions[5:, tracked],
        "history": history,
        "final": final,
        "witness": witnesses,
        "offsets": offsets,
        "block_offsets": blocks,
        "frame_blocks": np.r_[
            0, np.cumsum(np.bincount(parent, minlength=len(history) + 1))
        ].astype(np.int64),
        "tail_ids": tracked,
        "heavy": heavy,
        "bits_size": layout.bloom,
        "guard_history": guard_history,
        "guard_final": guard_final,
        "guard_ids": positions[0, tracked],
    }


def decode(state, filter_measurement):
    (index, history, final) = (state["index"], state["history"], state["final"])
    if filter_measurement:
        index = np.vstack([index, state["guard_ids"] + final.size])
        history = np.concatenate(
            [history.reshape(len(history), final.size), state["guard_history"]], axis=1
        )
        final = np.r_[final.reshape(-1), state["guard_final"]]
    tail, elapsed = recover(
        index,
        history,
        final,
        state["witness"],
        state["offsets"],
        state["bf"],
        state["bits_size"],
        (state["block_offsets"], state["frame_blocks"]),
    )
    prediction = state["heavy"].copy()
    prediction[state["tail_ids"]] += tail
    return (prediction, elapsed)


def measure_update(events, layout, positions, cadence, observation):
    replay_potential_runtime(
        *replay_inputs(events[:2].copy(), layout, positions, cadence)
    )
    args = replay_inputs(events, layout, positions, cadence)
    start = time.perf_counter()
    runtime = replay_potential_runtime(*args)
    elapsed = time.perf_counter() - start
    for actual, field in [
        (runtime[0], "final"),
        (runtime[4], "tail_ids"),
        (runtime[5], "history"),
        (runtime[13], "guard_history"),
        (runtime[14], "guard_final"),
    ]:
        if not np.array_equal(actual, observation[field]):
            raise ValueError(f"Timed replay and reference observations differ: {field}")
    return elapsed


def payload(state, key_bytes):
    cm = (state["history"].size + state["final"].size) * 4
    notifications = len(state["witness"])
    identities = notifications * key_bytes
    lengths = (len(state["block_offsets"]) - 1) * 2
    heavy = np.count_nonzero(state["heavy"]) * (key_bytes + 4)
    final = state["guard_final"]
    delta = np.diff(
        np.vstack(
            [np.zeros((1, len(final)), np.int64), state["guard_history"], final[None]]
        ),
        axis=0,
    )
    index_bytes = max(1, (int(np.ceil(np.log2(max(2, len(final))))) + 7) // 8)
    filter_bytes = np.count_nonzero(delta) * (4 + index_bytes) + len(delta) * 4
    return {
        "cm_delta_uint32_bytes": int(cm),
        "identity_full_key_bytes": int(identities),
        "discovery_length_uint16_bytes": int(lengths),
        "active_heavy_key_count_bytes": int(heavy),
        "sparse_potential_value_index_bytes": int(filter_bytes),
        "total_logical_payload_bytes": int(
            cm + identities + lengths + heavy + filter_bytes
        ),
        "identity_notifications": notifications,
    }


def evaluate(truth, prediction, order):
    result = metrics(truth, prediction)
    result.update(scores(truth, prediction, order))
    return result
