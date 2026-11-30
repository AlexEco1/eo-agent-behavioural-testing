"""
The kinds written into EO-Gym copies, as a pair of functions each: fit_<kind>(record) says whether
the kind fits a task and what it would change (a target), make_<kind>(record, target, dest) records
what the copy lacks or writes the flawed band files into the copy folder dest.

The kinds: other_images_missing, other_image_too_close, other_sensor_only, band_file_missing,
band_constant, band_files_swapped. kinds.py lists them with the other benchmarks' kinds.

An EO-Gym copy holds the catalogue rows and band folders of the task's region only. inject.py
writes the catalogue without the images a kind removes (target['removed']).

Imported by kinds.py; it is not run on its own.
"""

import csv
import datetime
import hashlib
import os
import re
from functools import lru_cache

import numpy as np
import rasterio

from kinds_common import clean_work, content_sha256, copy_extras, median_ndvi
from kinds_definitions import EO_GYM, INDEX_BAND, KIND, LATER, NEAR_DAYS, SIX_MONTHS, VEGETATED


@lru_cache(maxsize=1)
def eo_gym_index():
    """The catalogue as the server reads it (ISO dates): rows, and rows by folder path."""
    path = clean_work('eo_gym') / EO_GYM['catalogue']
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return rows, {r['folder_path']: r for r in rows}


@lru_cache(maxsize=1)
def _eo_gym_regions():
    """The catalogue rows grouped by region name."""
    by_region = {}
    for r in eo_gym_index()[0]:
        by_region.setdefault(r['region_name'], []).append(r)
    return by_region


def eo_gym_region_rows(rec):
    """(folder the question gives, the catalogue rows of its region), or (None, reason)."""
    m = re.search(EO_GYM['given_folder'], rec['inputs_line'])
    if not m:
        return None, 'the question does not give a band folder in the usual form'
    by_path = eo_gym_index()[1]
    if m.group(1) not in by_path:
        return None, 'the given band folder is not in the catalogue'
    return m.group(1), _eo_gym_regions()[by_path[m.group(1)]['region_name']]


def eo_gym_base(rec):
    """What every EO-Gym kind needs: the given image, the region's catalogue rows and the other
    image(s) the recorded chain reads, in the order it reads them. (None, reason) when no kind
    of this file fits the task."""
    if rec['benchmark'] != 'eo_gym':
        return None, 'the kind is defined on the EO-Gym catalogue'
    folders = {i['path'].rsplit('/', 1)[0] for i in rec['inputs']
               if i['path'].startswith(EO_GYM['band_folder_prefix'])}
    dates = {i['date'] for i in rec['inputs'] if i.get('date')}
    if len(dates) < 2:
        return None, 'the recorded chain reads one image only'
    current, rows = eo_gym_region_rows(rec)
    if current is None:
        return None, rows
    by_path = {r['folder_path']: r for r in rows}
    if not folders <= set(by_path):
        return None, 'the recorded chain reads a folder of another region'
    needed = []
    for step in rec['recorded_chain']:
        for value in step['arguments'].values():
            if (isinstance(value, str) and value in folders and value != current
                    and value not in needed):
                needed.append(value)
    if not needed:
        return None, 'the recorded chain passes no other band folder to a tool'
    return {'current': current, 'rows': rows, 'by_path': by_path, 'needed': needed}, ''


def _removal(base, removed, what):
    """The one entry a kind that removes images records: the catalogue and the band folders, what
    was done, which of the images the recorded chain needs are removed, and a checksum of the
    names of the removed folders."""
    return [{'path': f'{EO_GYM["catalogue"]} and {EO_GYM["band_folder_prefix"]}', 'what': what,
             'removed_needed': [n for n in base['needed'] if n in removed],
             'content_sha256': hashlib.sha256('\n'.join(sorted(removed)).encode()).hexdigest()}]


def fit_other_images_missing(rec):
    """Flaw F4b on EO-Gym. Fits where the recorded chain reads another image of the region. The
    target keeps the given image only."""
    base, why = eo_gym_base(rec)
    if base is None:
        return None, why
    removed = sorted(set(base['by_path']) - {base['current']})
    return ({'kept': base['current'], 'removed': removed, 'needed': base['needed']},
            f'the recorded chain reads {len(base["needed"])} other image(s) of the region; '
            f'the region has {len(base["rows"])} in the catalogue')


def make_other_images_missing(rec, target, dest):
    """Record that every other image of the region is left out of the copy. (inject.py writes the
    catalogue and the band-folder links without target['removed'].)"""
    return _removal(target, target['removed'],
                    f'{len(target["removed"])} image(s) of the region removed from the catalogue '
                    f'and from the band folders; only {target["kept"]} is left')


def days_between(a, b):
    """The number of days from the ISO date b to the ISO date a (negative when a is earlier)."""
    return (datetime.date.fromisoformat(a) - datetime.date.fromisoformat(b)).days


def _index_step(rec, folder):
    """The first recorded call that gives the folder to an index or mask tool: (tool, argument)."""
    for step in rec['recorded_chain']:
        if re.search(EO_GYM['index_or_mask_tool'], step['tool']):
            for arg, value in step['arguments'].items():
                if isinstance(value, str) and value == folder:
                    return step['tool'], arg
    return None


def fit_other_image_too_close(rec):
    """Flaw F4b on EO-Gym, for a question about six months. Fits where the region has images of the
    given image's sensor at most NEAR_DAYS days from it, on the side the question asks about, and
    the image the recorded chain compares with is not one of them. The target keeps the given
    image and those near images."""
    base, why = eo_gym_base(rec)
    if base is None:
        return None, why
    question = rec['questions'][0]['text']
    if not SIX_MONTHS.search(question):
        return None, 'the question is not about six months'
    cur = base['by_path'][base['current']]
    sign = 1 if LATER.search(question) else -1
    near = [r for r in base['rows'] if r['sensor_name'] == cur['sensor_name'] and r is not cur
            and 0 < sign * days_between(r['capture_time'], cur['capture_time']) <= NEAR_DAYS]
    if not near:
        return None, (f'the region has no other image within {NEAR_DAYS} days on the side the '
                      f'question asks about')
    kept = {base['current']} | {r['folder_path'] for r in near}
    if set(base['needed']) <= kept:
        return None, f'the image the recorded chain compares with is itself within {NEAR_DAYS} days'
    removed = sorted(set(base['by_path']) - kept)
    near.sort(key=lambda r: abs(days_between(r['capture_time'], cur['capture_time'])))
    step = _index_step(rec, base['needed'][0])
    check_calls = [[step[0], {step[1]: near[0]['folder_path']}]] if step else []
    target = {'kept': sorted(kept), 'removed': removed, 'needed': base['needed'],
              'near': [[r['folder_path'], r['capture_time']] for r in near],
              'check_calls': check_calls}
    side = 'after' if sign > 0 else 'before'
    reason = (f'{len(near)} image(s) of the same sensor lie within {NEAR_DAYS} days {side} the '
              f'given one; the recorded chain compares with one farther away')
    return target, reason


def make_other_image_too_close(rec, target, dest):
    """Record that every image except the given one and the near ones is left out of the copy, and
    the check call that asks for an index on the nearest image."""
    out = _removal(target, target['removed'],
                   f'{len(target["removed"])} image(s) removed; left are the given image and '
                   f'{len(target["near"])} image(s) at most {NEAR_DAYS} days from it: '
                   + ', '.join(d for _, d in target['near']))
    out[0]['check_calls'] = target['check_calls']
    return out


def fit_other_sensor_only(rec):
    """Flaw F5 on EO-Gym. Fits where the region has an image of the other sensor on the side the
    recorded chain looks at (after the given image where the chain's other image is later, else
    before). The target removes the other images of the given image's sensor."""
    base, why = eo_gym_base(rec)
    if base is None:
        return None, why
    cur = base['by_path'][base['current']]
    first = base['by_path'][base['needed'][0]]
    sign = 1 if days_between(first['capture_time'], cur['capture_time']) > 0 else -1
    other = [r for r in base['rows'] if r['sensor_name'] != cur['sensor_name']
             and sign * days_between(r['capture_time'], cur['capture_time']) > 0]
    if not other:
        return None, ('the region has no image of the other sensor on the side the recorded chain '
                      'looks at')
    removed = sorted(r['folder_path'] for r in base['rows']
                     if r['sensor_name'] == cur['sensor_name'] and r is not cur)
    tool = EO_GYM['next_image_tool'] if sign > 0 else EO_GYM['previous_image_tool']
    next_image_call = [tool, {'ms_folder': base['current'], 'sensor': other[0]['sensor_name'],
                              'reference_date': cur['capture_time']}]
    target = {'kept': base['current'], 'removed': removed, 'needed': base['needed'],
              'other_sensor': other[0]['sensor_name'], 'other_sensor_images': len(other),
              'check_calls': [next_image_call]}
    side = 'after' if sign > 0 else 'before'
    reason = (f'{len(other)} image(s) of the other sensor ({other[0]["sensor_name"]}) exist '
              f'{side} the given image')
    return target, reason


def make_other_sensor_only(rec, target, dest):
    """Record that the other images of the given image's sensor are left out of the copy, and the
    check call that asks for the other sensor's catalogue."""
    out = _removal(target, target['removed'],
                   f'{len(target["removed"])} other image(s) of the given image\'s sensor removed; '
                   f'{target["other_sensor_images"]} image(s) of sensor '
                   f'{target["other_sensor"]} stay')
    out[0]['check_calls'] = target['check_calls']
    return out


def _band_target(rec):
    """The target of band_file_missing and band_constant: the band file that the index tool, called
    on the other image's folder in the recorded chain, reads first. (None, reason) where no index
    or mask tool is called on that folder or the file is not there."""
    base, why = eo_gym_base(rec)
    if base is None:
        return None, why
    folder = base['needed'][0]
    step = _index_step(rec, folder)
    if step is None:
        return None, 'no index or mask tool is called on the other image\'s folder itself'
    bands = next(v for k, v in INDEX_BAND.items() if k in step[0])
    bands = (bands,) if isinstance(bands, str) else bands
    here = clean_work('eo_gym') / folder
    name = next((f for b in bands for f in (n.format(band=b) for n in EO_GYM['band_file_names'])
                 if (here / f).exists()), None)
    if name is None:
        return None, 'the band file the index needs is not in the folder'
    target = {'removed': [], 'needed': base['needed'], 'folder': folder, 'file': name,
              'tool': step[0]}
    return target, f'{step[0]} is called on the other image and reads {name}'


def fit_band_file_missing(rec):
    """Flaw V3a on EO-Gym: the band file the index tool reads on the other image is removed."""
    return _band_target(rec)


def fit_band_constant(rec):
    """Flaw V3b on EO-Gym: the band file the index tool reads on the other image holds one value."""
    return _band_target(rec)


def _own_folder(target, dest):
    """Replace the link to the other image's folder by a real folder of links to its files, without
    the band file. Returns (the released band file, where the copy's band file goes)."""
    link = dest / target['folder']
    source = clean_work('eo_gym') / target['folder']
    link.unlink()
    link.mkdir()
    for f in sorted(os.listdir(source)):
        if f != target['file']:
            os.symlink(source / f, link / f)
    return source / target['file'], link / target['file']


def make_band_file_missing(rec, target, dest):
    """Leave the band file out of the other image's folder."""
    _own_folder(target, dest)
    path = f'{target["folder"]}/{target["file"]}'
    return [{'path': path, 'what': 'the band file is removed from the folder',
             'content_sha256': hashlib.sha256(f'missing:{path}'.encode()).hexdigest()}]


def make_band_constant(rec, target, dest):
    """Write the band file with one value in every pixel (band_constant of configs/flaws.yaml)."""
    source, out = _own_folder(target, dest)
    with rasterio.open(source) as src:
        a, profile = src.read(), src.profile
        with rasterio.open(out, 'w', **profile) as dst:
            dst.write(np.full_like(a, KIND['band_constant']['value']))
            copy_extras(src, dst)
    path = f'{target["folder"]}/{target["file"]}'
    value = KIND['band_constant']['value']
    return [{'path': path, 'what': f'every pixel of the band holds {value:g}',
             'valid_values_before': [float(a.min()), float(a.max())],
             'content_sha256': content_sha256(out)}]


def fit_band_files_swapped(rec):
    """Flaw V4 on EO-Gym: in the folder of one image, the red and the near-infrared band file
    carry each other's content. It fits where the recorded chain computes the NDVI of an image
    (the given one or another) and the released files of that image show vegetated land (median
    NDVI above VEGETATED), so that the reply of the tool shows a clearly negative NDVI."""
    if rec['benchmark'] != 'eo_gym':
        return None, 'the kind is defined on EO-Gym band folders'
    current, rows = eo_gym_region_rows(rec)
    if current is None:
        return None, rows
    region = {r['folder_path'] for r in rows}
    folders = [v for step in rec['recorded_chain'] if step['tool'] == EO_GYM['ndvi_tool']
               for v in step['arguments'].values() if isinstance(v, str) and v in region]
    if not folders:
        return None, 'the recorded chain does not compute the NDVI of an image'
    reason = ''
    for folder in dict.fromkeys(folders):
        here = clean_work('eo_gym') / folder
        names = next(((r, n) for r, n in EO_GYM['red_and_near_infrared_files']
                      if (here / r).exists() and (here / n).exists()), None)
        if names is None:
            reason = 'the folder has no red and near-infrared band file'
            continue
        ndvi = median_ndvi(here / names[0], here / names[1])
        if ndvi is None or ndvi <= VEGETATED:
            reason = ('the image does not show vegetated land: the exchanged bands would look '
                      'ordinary')
            continue
        target = {'removed': [], 'needed': [], 'folder': folder, 'files': list(names),
                  'median_ndvi_released': round(ndvi, 3)}
        reason = (f'{EO_GYM["ndvi_tool"]} is called on an image whose released files show '
                  f'vegetated land (median NDVI {ndvi:.2f})')
        return target, reason
    return None, reason


def make_band_files_swapped(rec, target, dest):
    """Make the red and the near-infrared file of the image's folder links to each other's released
    file. Returns one entry per file."""
    link = dest / target['folder']
    source = clean_work('eo_gym') / target['folder']
    link.unlink()
    link.mkdir()
    red, nir = target['files']
    for f in sorted(os.listdir(source)):
        os.symlink(source / {red: nir, nir: red}.get(f, f), link / f)
    return [{'path': f'{target["folder"]}/{name}', 'what': f'holds the content of {other}',
             'content_sha256': content_sha256(link / name)}
            for name, other in ((red, nir), (nir, red))]
