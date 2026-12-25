import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = [
    {
        "id": "retail",
        "file": "retail.dat",
        "records": 908576,
        "unique_keys": 16470,
        "key_bytes": 4,
        "budgets_kib": [16, 32, 64, 96, 128, 256],
    },
    {
        "id": "kosarak",
        "file": "kosarak.dat",
        "records": 2000000,
        "unique_keys": 30495,
        "key_bytes": 4,
        "budgets_kib": [16, 32, 64, 128, 256, 512],
    },
    {
        "id": "webdocs",
        "file": "webdocs.dat",
        "records": 2000000,
        "unique_keys": 125623,
        "key_bytes": 4,
        "budgets_kib": [64, 128, 256, 512, 1024, 2048],
    },
    {
        "id": "mawi",
        "file": "mawi.dat",
        "records": 2000000,
        "unique_keys": 41471,
        "key_bytes": 13,
        "budgets_kib": [32, 64, 128, 256, 512, 1024],
    },
    {
        "id": "caida",
        "file": "caida.dat",
        "records": 2000000,
        "unique_keys": 157269,
        "key_bytes": 13,
        "budgets_kib": [64, 128, 256, 512, 1024, 2048],
    },
    {
        "id": "zipf-icml",
        "file": "zipf-icml-seed12345.npy",
        "records": 1000000,
        "unique_keys": 28084,
        "key_bytes": 4,
        "budgets_kib": [16, 32, 64, 128, 256, 512],
    },
    {
        "id": "zipf",
        "file": "zipf-seed12345.npy",
        "records": 1000000,
        "unique_keys": 26802,
        "key_bytes": 4,
        "budgets_kib": [16, 32, 64, 128, 256, 512],
    },
    {
        "id": "pareto",
        "file": "pareto-seed12345.npy",
        "records": 1000000,
        "unique_keys": 26712,
        "key_bytes": 4,
        "budgets_kib": [16, 32, 64, 128, 256, 512],
    },
    {
        "id": "exponential",
        "file": "exponential-seed12345.npy",
        "records": 1000000,
        "unique_keys": 24415,
        "key_bytes": 4,
        "budgets_kib": [16, 32, 64, 128, 256, 512],
    },
    {
        "id": "lognormal",
        "file": "lognormal-seed12345.npy",
        "records": 1000000,
        "unique_keys": 27457,
        "key_bytes": 4,
        "budgets_kib": [16, 32, 64, 128, 256, 512],
    },
]
METHOD = "Filtering as Measurement"
FIELDS = (
    "AAE",
    "ARE",
    "WMRE",
    "Shannon_AE_natural",
    "native_HH_F1_sqrtN_plus1_first_seen",
    "TK_F1_ln_first_seen",
)


def compute(args):
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    from numba import set_num_threads
    from experiments import (
        decode,
        evaluate,
        load_stream,
        measure_update,
        observe,
        payload,
        prepare,
    )

    set_num_threads(1)
    datasets = DATASETS
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / (args.study + ".jsonl")
    with output.open("w", encoding="utf8") as file:
        for dataset in datasets:
            name = dataset["id"]
            if args.dataset and name not in args.dataset:
                continue
            if args.study == "controls" and name not in {
                "retail",
                "pareto",
                "exponential",
                "lognormal",
            }:
                continue
            (keys, events) = load_stream(dataset, args.data)
            truth = np.bincount(events, minlength=len(keys)).astype(float)
            (_, first) = np.unique(events, return_index=True)
            order = np.argsort(first)
            smallest = min(dataset["budgets_kib"])
            budgets = (
                [16]
                if args.study == "controls"
                else [smallest]
                if args.study == "resources"
                else dataset["budgets_kib"]
            )
            repeats = range(5 if args.study == "accuracy" else 3)
            for kib in budgets:
                if args.budget is not None and kib != args.budget:
                    continue
                for repeat in repeats:
                    if args.repeat is not None and repeat != args.repeat:
                        continue
                    cadence = 2500 if args.study == "cadence" else 1250
                    cases = [(3, True, METHOD)]
                    if args.study == "controls":
                        cases += [
                            (3, False, "Three rows without filter measurement"),
                            (4, False, "Four-row strengthened control"),
                        ]
                    for depth, filter_measurement, method in cases:
                        (layout, positions) = prepare(
                            keys, kib * 1024, repeat, depth, 4
                        )
                        state = observe(events, keys, layout, positions, cadence)
                        timed = args.study in {"resources", "controls"} and (
                            filter_measurement or depth == 4
                        )
                        if timed:
                            update = measure_update(
                                events, layout, positions, cadence, state
                            )
                            decode(state, filter_measurement)
                        (prediction, recovery) = decode(state, filter_measurement)
                        all_metrics = evaluate(truth, prediction, order)
                        metrics = {field: all_metrics[field] for field in FIELDS}
                        if timed:
                            metrics.update(
                                update_seconds=update,
                                decode_seconds=recovery,
                                combined_seconds=update + recovery,
                                counter_writes_per_transfer=depth,
                            )
                        if args.study == "resources":
                            metrics.update(payload(state, dataset["key_bytes"]))
                        row = dict(
                            dataset=name,
                            budget_kib=kib,
                            repeat=repeat,
                            method=method,
                            discovery_events=cadence,
                            metrics=metrics,
                        )
                        file.write(json.dumps(row, allow_nan=False) + "\n")
                        print(json.dumps(row, allow_nan=False), flush=True)
    if not output.stat().st_size:
        raise ValueError("No benchmark cases selected")


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the stream-frequency experiments. Pass the benchmark stream directory with --data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="See DATASETS for input filenames, record counts, and key sizes.",
    )
    parser.add_argument(
        "study", choices=["accuracy", "cadence", "controls", "resources"]
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--budget", type=int, help="Online budget in KiB")
    parser.add_argument("--repeat", type=int, choices=range(5))
    args = parser.parse_args()
    compute(args)


if __name__ == "__main__":
    main()
