"""
Where the benchmark downloads are, from configs/datasets.yaml. fetch_data.py saves there, and every
script that opens a download asks here, so the one setting data_dir moves them all.

A library: the scripts of this folder import it, nothing runs it.
"""
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
with open(REPO / 'configs' / 'datasets.yaml') as _file:
    CONFIG = yaml.safe_load(_file)
DATA_DIR = (REPO / Path(CONFIG['data_dir']).expanduser()).resolve()


def source(benchmark, kind):
    """The benchmark's source of that kind: 'huggingface' or 'git'."""
    return next(s for s in CONFIG['benchmarks'][benchmark] if kind in s)


def folder(benchmark, kind):
    """The folder that source is saved in."""
    return DATA_DIR / source(benchmark, kind)['folder']
