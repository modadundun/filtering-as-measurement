# Filtering as Measurement: Exact Frequency Recovery in Stream Sketches

[Source code](code.zip) · [Supplementary material](Supplement.pdf)

Extract code.zip and run the following commands from the directory containing reproduce.py.

```sh
python -m pip install numpy==1.26.4 scipy==1.13.0 numba==0.60.0
python reproduce.py --help
python reproduce.py accuracy --data ./data --dataset retail --budget 16 --repeat 0
```

Place retail.dat from [FIMI](http://fimi.uantwerpen.be/data/) in data for this example. The archive does not include datasets. See DATASETS and the help output for file formats and sources. MAWI and CAIDA require preprocessed flow keys. Obtain the matching flow exports and synthetic arrays from the FLORE benchmark authors.

The other study commands are cadence, controls and resources.
