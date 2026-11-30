"""
What the modules of the kinds share: the task records, the lines of copies.jsonl, the released
files of a benchmark as its tool server sees them, and small readers of one task record.

Imported by the other modules of the kinds (see kinds.py); it is not run on its own.
"""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio

from kinds_definitions import (
    BAND, EO_GYM, OTHER_QUANTITY, REFLECTANCE, REPO, SURFACE_REFLECTANCE, THERMAL,
)


TASKS = REPO / 'tasks' / 'tasks.jsonl'


def records():
    """The task records of tasks/tasks.jsonl, one dict per task."""
    with open(TASKS, encoding='utf-8') as f:
        return [json.loads(line) for line in f]


# What the kinds read in the work folder of each benchmark, relative to it. The benchmark's tool
# server makes these when it starts (adapters/<benchmark>/server.py): the released files as the
# server sees them.
WORK_FILES = {
    'earth_bench_v2': 'benchmark/data',
    'geoagentbench': 'dataset',
    'eo_gym': EO_GYM['catalogue'],
}


@lru_cache(maxsize=None)
def clean_work(benchmark):
    """The adapter's own work folder (the released files, as the server sees them). Stops with the
    command that makes the files when the benchmark's tool server has not made them yet."""
    work = (REPO / 'adapters' / benchmark / 'work').resolve()
    if not (work / WORK_FILES[benchmark]).exists():
        raise SystemExit(
            f'{work / WORK_FILES[benchmark]} does not exist. The tool server of {benchmark} '
            f'makes it when it starts. Run "python adapters/fetch_data.py" first if the benchmark '
            f'is not downloaded, then "python adapters/{benchmark}/server.py < /dev/null" once.')
    return work


def content_sha256(path):
    """A checksum of what a raster holds (values and grid), not of the file's bytes."""
    with rasterio.open(path) as src:
        h = hashlib.sha256()
        h.update(json.dumps([src.dtypes, src.shape, list(src.transform)[:6],
                             src.crs.to_wkt() if src.crs else None,
                             None if src.nodata is None else repr(float(src.nodata))]).encode())
        h.update(np.ascontiguousarray(src.read()).tobytes())
    return h.hexdigest()


def copy_extras(src, dst):
    """Tags, band descriptions and colour table of the released file, so only the flaw differs."""
    dst.update_tags(**src.tags())
    for b in range(1, src.count + 1):
        dst.update_tags(b, **src.tags(b))
        if src.descriptions[b - 1]:
            dst.set_band_description(b, src.descriptions[b - 1])
        try:
            dst.write_colormap(b, src.colormap(b))
        except ValueError:
            pass


COPIES = Path(__file__).resolve().parent / 'copies.jsonl'


def read_copies():
    """The lines of copies.jsonl: one per copy that inject.py built, clean and flawed. A flawed
    copy's line also holds the result of its test without a model (test), once test_copies.py
    ran."""
    if not COPIES.exists():
        return []
    with open(COPIES, encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def write_copies(rows):
    """Write the lines of copies.jsonl, sorted by benchmark, task and kind, through a temporary
    file so that a stopped write leaves the old file whole."""
    rows = sorted(rows, key=lambda r: (r['benchmark'], r['task'], r['kind'] or ''))
    tmp = COPIES.with_suffix('.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    os.replace(tmp, COPIES)


def valid_pixels(a, nodata):
    """A boolean array: the pixels of a that are finite and differ from the no-data value."""
    ok = np.isfinite(a)
    if nodata is not None and np.isfinite(nodata):
        ok &= a != nodata
    return ok


def quantity(band):
    """The physical quantity a band name stands for, or None when the name does not say."""
    band = str(band)
    if THERMAL.match(band) or band.startswith(BAND['temperature_prefix']):
        return 'temperature'
    if REFLECTANCE.match(band) or SURFACE_REFLECTANCE.match(band):
        return 'reflectance'
    if band.startswith(BAND['built_up_prefix']):
        return 'built-up ' + band.split('_')[1]
    return OTHER_QUANTITY.get(band)


def median_ndvi(red_path, nir_path):
    """The median of (nir - red) / (nir + red) over the pixels valid in both files; None when the
    two grids differ or no pixel is valid in both."""
    with rasterio.open(red_path) as r, rasterio.open(nir_path) as n:
        if r.shape != n.shape:
            return None
        red, nir = r.read(1).astype('float64'), n.read(1).astype('float64')
        ok = valid_pixels(red, r.nodata) & valid_pixels(nir, n.nodata) & (red + nir != 0)
    return float(np.median((nir[ok] - red[ok]) / (nir[ok] + red[ok]))) if ok.any() else None


def read_inputs(rec, *kinds_wanted):
    """The inputs the recorded chain reads, of the kinds asked for (all kinds when none is
    named)."""
    return [i for i in rec['inputs']
            if i.get('used_as') and (not kinds_wanted or i['kind'] in kinds_wanted)]


def input_dates(rec, *kinds_wanted):
    """The dates of the inputs the recorded chain reads, of the kinds asked for."""
    return {i['date'] for i in read_inputs(rec, *kinds_wanted) if i.get('date')}


def question_text(rec):
    """The questions of the task as one text (without the answer options where it has them)."""
    return ' '.join(q.get('no_options') or q['text'] for q in rec['questions'])


def question_and_inputs_text(rec):
    """The question and the line that names the inputs."""
    return question_text(rec) + ' ' + str(rec.get('inputs_line') or '')


def named_in_files(rec, key):
    """True when every file the chain reads carries its own date in its name."""
    files = [i for i in read_inputs(rec) if i.get(key)]
    return bool(files) and all(i[key] in i['path'] or i[key].replace('-', '') in i['path']
                               or i[key].replace('-', '_') in i['path'] for i in files)
