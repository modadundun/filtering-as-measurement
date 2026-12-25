# Filtering as Measurement: Exact Frequency Recovery in Stream Sketches

[Source code](code.zip) · [Supplementary material](Supplement.pdf)

Extract code.zip and run the following commands from the directory containing reproduce.py.

```sh
python -m pip install numpy==1.26.4 scipy==1.13.0 numba==0.60.0
python reproduce.py --help
python reproduce.py accuracy --data ./data --dataset retail --budget 16 --repeat 0
```

Place retail.dat from [FIMI](http://fimi.uantwerpen.be/data/) in data for this example. Datasets are not included. See DATASETS in reproduce.py for filenames and sizes. Read FIMI transactions in file order. MAWI and CAIDA require ordered 13-byte flow keys, not packet captures. Obtain the matching exports and one-dimensional integer arrays for synthetic streams from the FLORE benchmark authors. CAIDA may require authorization.

The other study commands are cadence, controls and resources.
