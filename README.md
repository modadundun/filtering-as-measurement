<h1 align="center">Filtering as Measurement<br>Exact Frequency Recovery in Stream Sketches</h1>

<p align="center">
  Tao Zhu<sup>*</sup> &nbsp; Jiaxin Liu<sup>*</sup> &nbsp; Yuheng Cheng &nbsp; Qi Fu<sup>†</sup>
</p>

<p align="center">
  <sup>*</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="https://raw.githubusercontent.com/modadundun/filtering-as-measurement/main/Supplement.pdf"><b>Supplementary Material</b></a> &nbsp; · &nbsp;
  <a href="./src"><b>Code</b></a> &nbsp; · &nbsp;
  <a href="#quick-start"><b>Quick Start</b></a>
</p>

Two keys collide in every Count–Min row. Each row reports a total of five. **How much belongs to each key?**

The filter has already grouped the same traffic by source bucket. We preserve each bucket’s forwarded count across resets using a spare field. In the example below, the two bucket totals recover the split exactly: two for *a* and three for *b*.

![A filter reset preserves the forwarded counts. Three sketch rows give a combined count of five, while the two filter buckets resolve the individual counts.](./assets/method.png)

Across ten streams and six memory budgets per stream, we recovered every key count in **60 of 60 settings**, compared with **8 of 60** for Elastic Sketch, the strongest baseline for exact recovery.

## Quick Start

With Python 3.10, save [retail.dat](https://fimi.uantwerpen.be/data/retail.dat) in `data/` and run:

```bash
python -m pip install -r requirements.txt
python reproduce.py accuracy --data data --dataset retail --budget 16 --repeat 0
```

The example returns zero average absolute error (`AAE`) in `outputs/accuracy.jsonl`.

<details>
<summary><b>Experiments and datasets</b></summary>

| Study | Evaluation | Hash configurations |
| --- | --- | ---: |
| `accuracy` | Frequency, entropy and ranking accuracy | 5 |
| `cadence` | Discovery every 2,500 events | 3 |
| `controls` | Three rows with and without bucket totals and a four-row control at 16 KiB | 3 |
| `resources` | Update time, decoding time and communication cost | 3 |

Omit `--repeat` to run all hash configurations. Use `--out` to select a separate output directory for each run. The runner covers our method and the controls. The paper compares against stored baseline results, using zero mean absolute error across three runs as the baseline criterion for exact recovery.

[reproduce.py](./reproduce.py) lists the filenames, stream lengths and budgets. Preserve event order for all inputs.

- Retail, Kosarak and Webdocs use [FIMI](https://fimi.uantwerpen.be/data/) transactions.
- MAWI and CAIDA use 13-byte flow keys. See the [FLORE datasets](https://github.com/Y-debug-sys/FLORE#-datasets) for real streams.
- Synthetic streams require the matching one-dimensional integer arrays from the benchmark authors.

</details>

## Acknowledgments

We thank Xinyu Yuan, Yan Qiao, Zonghui Wang and Wenzhi Chen for open-sourcing [FLORE](https://github.com/Y-debug-sys/FLORE) and sharing their benchmark data and baseline implementations. We use their stream workloads and memory budgets to evaluate exact frequency recovery.
