# Filtering as Measurement: Exact Frequency Recovery in Stream Sketches

[View supplement](./Supplement.pdf) · [Download PDF](https://raw.githubusercontent.com/modadundun/filtering-as-measurement/main/Supplement.pdf) · [Browse source](./src) · [Experiment runner](./reproduce.py)

A stream sketch can identify the largest flows and still miscount individual keys. Filtering as Measurement uses the filter in front of the sketch to recover information lost in collisions. At each reset, the filter saves the guard value and the evicted count in a spare field. These bucket totals give the decoder a second way to group the same traffic, without adding another counter array.

In the paper, the method recovered every key count in all 60 combinations of ten streams and six memory budgets. The recovered counts support queries over groups of keys chosen after collection.

## Run one experiment

Use Python 3.10. From the repository root, install the dependencies and inspect the available options.

```sh
python -m pip install -r requirements.txt
python reproduce.py --help
```

Download the [Retail transactions from FIMI](https://fimi.uantwerpen.be/data/retail.dat) and save the file as `data/retail.dat`. Keep the original transaction order. Run the 16 KiB configuration with the first hash configuration.

```sh
python reproduce.py accuracy --data data --dataset retail --budget 16 --repeat 0
```

The command prints one JSON record and writes it to `outputs/accuracy.jsonl`. An `AAE` of zero means every key count is exact. Each run replaces the output file for that study. Use `--out` to keep runs in separate directories.

## Experiments

| Study | What it measures | Hash configurations |
| --- | --- | --- |
| `accuracy` | Frequency errors, entropy error and ranking accuracy across memory budgets | 5 |
| `cadence` | Recovery with discovery every 2,500 events instead of 1,250 | 3 |
| `controls` | Three rows with and without bucket totals, plus a four-row control at 16 KiB | 3 |
| `resources` | Update time, decoding time and payload size at each stream’s smallest budget | 3 |

Omit `--repeat` to run every hash configuration. The controls use Retail, Pareto, Exponential and Lognormal. The runner covers the proposed method and its controls. External baselines are reported in the paper.

## Input data

Datasets are distributed separately. [DATASETS in reproduce.py](./reproduce.py) lists filenames, record counts, distinct key counts and memory budgets. The loader checks both counts. Matching the benchmark also requires preserving event order.

- **Retail, Kosarak and Webdocs** use [FIMI](https://fimi.uantwerpen.be/data/) transaction files read in order.
- **MAWI and CAIDA** use preprocessed 13-byte flow keys. CAIDA access may require authorization.
- **Synthetic streams** use one-dimensional NumPy arrays of integer keys. Obtain the matching arrays and flow exports from the FLORE benchmark authors.

## Code guide

Start with [experiments.py](./src/experiments.py) for the path from stream records to estimated counts. [guard_observations.py](./src/guard_observations.py) records bucket totals during updates. [recovery.py](./src/recovery.py) combines those totals with sketch counters, [peels resolved keys](./src/certified_peeling.py) and [bounds the remaining counts](./src/interval_control.py).
