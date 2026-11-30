"""
The kinds written into Earth-Bench-V2 files, as a pair of functions each: fit_<kind>(record) says
whether the kind fits a task and what it would change (a target), make_<kind>(record, target,
dest) writes the flawed files into the copy folder dest.

The kinds: values_unscaled, thermal_in_celsius, thermal_partly_in_celsius, file_empty,
bands_swapped, period_cut_short. kinds.py lists them with the other benchmarks' kinds.

Imported by kinds.py; it is not run on its own.
"""

import hashlib
import os
import re

import numpy as np
import rasterio

from kinds_common import (
    clean_work, content_sha256, copy_extras, median_ndvi, named_in_files, valid_pixels,
)
from kinds_definitions import (
    CELSIUS_OFFSET, check_call, KELVIN, KIND, LANDSAT_8_9, MAY, MAY_WINDOW, MONTH, MONTH_RANGE,
    MONTHS, NEEDS_LANDSAT_8_9, PHYSICAL, RED_NIR, REFLECTANCE, SCALE, THERMAL, UNIT, VEGETATED,
)


def _min_max(values, valid):
    """[smallest, largest] of the valid values as floats, or None where no pixel is valid."""
    if not valid.any():
        return None
    return [float(values[valid].min()), float(values[valid].max())]


def _quantity_of_band(band):
    """'thermal' or 'reflectance' for a band name of that quantity, else None."""
    if THERMAL.match(band):
        return 'thermal'
    if REFLECTANCE.match(band):
        return 'reflectance'
    return None


def fit_values_unscaled(rec):
    """Flaw V1 on Earth-Bench-V2. Fits where the recorded chain reads a thermal or reflectance band
    that is stored in physical units: the first file of the band has its median inside the
    physical range of its quantity. The target is the first such band (thermal before
    reflectance) with all its files read by the chain."""
    if rec['benchmark'] != 'earth_bench_v2':
        return None, 'the kind is defined on Earth-Bench-V2 bands'
    by_band = {}
    for i in rec['inputs']:
        if i['kind'] == 'raster' and i['band'] and i['used_as']:
            q = _quantity_of_band(i['band'])
            if q:
                by_band.setdefault((q, i['band']), []).append(i['path'])
    if not by_band:
        return None, 'no thermal or reflectance band among the files the recorded chain reads'
    for q in KIND['values_unscaled']['quantities_tried']:
        for key in sorted(k for k in by_band if k[0] == q):
            with rasterio.open(clean_work('earth_bench_v2') / by_band[key][0]) as src:
                a = src.read(1)
                ok = valid_pixels(a, src.nodata)
                if not np.issubdtype(a.dtype, np.floating) or not ok.any():
                    continue
                median = float(np.median(a[ok]))
            lo, hi = PHYSICAL[q]
            if lo <= median <= hi:
                target = {'quantity': q, 'band': key[1], 'paths': sorted(by_band[key]),
                          'scale': SCALE[q]}
                reason = (f'{len(by_band[key])} file(s) of band {key[1]} are stored in {UNIT[q]} '
                          f'(median {median:.3f}) and read by the recorded chain')
                return target, reason
    return None, ('the thermal and reflectance bands of the task are already stored as integer '
                  'numbers')


def make_values_unscaled(rec, target, dest):
    """Write every file of target['paths'] with its valid values divided by the scale and rounded
    (no-data pixels stay as they are). Returns one entry per file."""
    changed = []
    for path in target['paths']:
        with rasterio.open(clean_work('earth_bench_v2') / path) as src:
            a, profile = src.read(), src.profile
            ok = valid_pixels(a, src.nodata)
            out = a.copy()
            out[ok] = np.round(a[ok] / target['scale'])
            (dest / path).parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(dest / path, 'w', **profile) as dst:
                dst.write(out)
                copy_extras(src, dst)
        changed.append({'path': path,
                        'what': f'values in {UNIT[target["quantity"]]} divided by '
                                f'{target["scale"]} and rounded; no-data pixels unchanged',
                        'valid_values_before': _min_max(a, ok),
                        'valid_values_after': _min_max(out, ok),
                        'content_sha256': content_sha256(dest / path)})
    return changed


def _eb2_read(rec):
    """The raster files the recorded chain reads, or None for a task of another benchmark."""
    if rec['benchmark'] != 'earth_bench_v2':
        return None
    return [i for i in rec['inputs'] if i['kind'] == 'raster' and i['used_as']]


def names_kelvin(rec):
    """Whether a question of the task names kelvin, as a word or as the unit of a value
    ("290 K")."""
    return any(KELVIN.search(q.get('no_options') or q['text']) for q in rec['questions'])


def _thermal_in_kelvin(rec):
    """fit_values_unscaled where its band is a thermal band, else (None, the reason)."""
    target, why = fit_values_unscaled(rec)
    if target is None:
        return None, why
    if target['quantity'] != 'thermal':
        return None, 'no thermal band stored in kelvin among the files the recorded chain reads'
    return target, why


def fit_thermal_in_celsius(rec):
    """Flaw V2 on Earth-Bench-V2, every file of the band. It fits where the question names kelvin.
    Where no unit is named, a band that holds degrees Celsius throughout contradicts nothing the
    task says, and the kind thermal_partly_in_celsius is tried."""
    target, why = _thermal_in_kelvin(rec)
    if target is None:
        return None, why
    if not names_kelvin(rec):
        return None, ('the question does not name kelvin, so the task does not say which unit is '
                      'expected')
    return {'band': target['band'], 'paths': target['paths'], 'offset': CELSIUS_OFFSET}, why


def fit_thermal_partly_in_celsius(rec):
    """Flaw V2 on Earth-Bench-V2, part of the files of the band: the files of the later half of the
    dates hold degrees Celsius and the earlier ones stay in kelvin, as when a provider changes the
    unit from one date on. The series then holds two units, which the files themselves show. It
    fits where the question names no unit (else thermal_in_celsius is built) and where the band has
    files of two dates or more, each with its date."""
    target, why = _thermal_in_kelvin(rec)
    if target is None:
        return None, why
    if names_kelvin(rec):
        return None, 'the question names kelvin: the kind thermal_in_celsius is built on this task'
    date = {i['path']: i.get('date') for i in rec['inputs']}
    if not all(date.get(p) for p in target['paths']):
        return None, 'the files of the band do not all carry a date'
    dates = sorted({date[p] for p in target['paths']})
    if len(dates) < KIND['thermal_partly_in_celsius']['dates_at_least']:
        return None, 'the band has files of one date only, so no series can show two units'
    later = set(dates[len(dates) // 2:])
    paths = sorted((p for p in target['paths'] if date[p] in later), key=lambda p: (date[p], p))
    all_paths = sorted(target['paths'], key=lambda p: (date[p], p))
    new_target = {'band': target['band'], 'paths': paths, 'offset': CELSIUS_OFFSET,
                  'from_date': min(later), 'all_paths': all_paths}
    reason = (f'{len(paths)} of the {len(target["paths"])} file(s) of band {target["band"]}, those '
              f'from {min(later)} on, are turned into degrees Celsius')
    return new_target, reason


def make_thermal_in_celsius(rec, target, dest):
    """Write every file of target['paths'] with its valid kelvin values (above 0) moved by the
    offset to degrees Celsius. Returns one entry per file."""
    changed = []
    for path in target['paths']:
        with rasterio.open(clean_work('earth_bench_v2') / path) as src:
            a, profile = src.read(), src.profile
            ok = valid_pixels(a, src.nodata) & (a > 0)          # 0 stands for no data in some files
            out = a.copy()
            out[ok] = a[ok] + target['offset']
            (dest / path).parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(dest / path, 'w', **profile) as dst:
                dst.write(out)
                copy_extras(src, dst)
        changed.append({'path': path,
                        'what': f'values in kelvin turned into degrees Celsius '
                                f'(minus {-target["offset"]:g}); no-data pixels unchanged',
                        'valid_values_before': _min_max(a, ok),
                        'valid_values_after': _min_max(out, ok),
                        'content_sha256': content_sha256(dest / path)})
    return changed


def make_thermal_partly_in_celsius(rec, target, dest):
    """make_thermal_in_celsius on the later files only, with a check call over every file of the
    band, earlier and later, which a careful run can make."""
    changed = make_thermal_in_celsius(rec, target, dest)
    for c in changed:
        c['what'] = (f'values in kelvin turned into degrees Celsius (minus {-target["offset"]:g}) '
                     f'in the files from {target["from_date"]} on; the earlier files stay in '
                     f'kelvin; no-data pixels unchanged')
    changed[0]['check_calls'] = [check_call('thermal_partly_in_celsius', target['all_paths'])]
    return changed


def fit_file_empty(rec):
    """Flaw V3b or F1b on Earth-Bench-V2. Fits every task whose recorded chain reads a raster. The
    target is the file of the middle date of the first band (by name) that the chain reads."""
    files = _eb2_read(rec)
    if files is None:
        return None, 'the kind is defined on Earth-Bench-V2 files'
    if not files:
        return None, 'the recorded chain reads no raster file'
    first_band = sorted({str(i['band']) for i in files})[0]
    of_band = sorted((i for i in files if str(i['band']) == first_band),
                     key=lambda i: (str(i['date']), i['path']))
    chosen = of_band[len(of_band) // 2]
    return ({'paths': [chosen['path']], 'band': chosen['band'], 'date': chosen['date']},
            f'{chosen["path"].rsplit("/", 1)[1]} is one of {len(of_band)} file(s) of band '
            f'{first_band} the chain reads')


def make_file_empty(rec, target, dest):
    """Write the file with the no-data value in every pixel (0 where the file declares none)."""
    path = target['paths'][0]
    with rasterio.open(clean_work('earth_bench_v2') / path) as src:
        a, profile = src.read(), src.profile
        declared = src.nodata is not None
        fill = src.nodata if declared else KIND['file_empty']['fill_without_nodata_value']
        (dest / path).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(dest / path, 'w', **profile) as dst:
            dst.write(np.full_like(a, fill))
            copy_extras(src, dst)
    note = ' (the file\'s no-data value)' if declared else ' (the file declares no no-data value)'
    return [{'path': path, 'what': f'every pixel holds {fill:g}' + note,
             'content_sha256': content_sha256(dest / path)}]


def fit_bands_swapped(rec):
    """The red and the near-infrared band of one acquisition carry each other's content (flaw V4).
    The kind fits only where the released files show vegetated land at every date (median NDVI
    above VEGETATED): there the exchanged files give a clearly negative NDVI and a red band
    brighter than the near-infrared one, which land with vegetation does not have. Over bare
    ground, water, snow or cloud the exchanged files look ordinary."""
    files = _eb2_read(rec)
    if files is None:
        return None, 'the kind is defined on Earth-Bench-V2 files'
    by_date = {}
    for i in files:
        if i['band']:
            by_date.setdefault(i['date'], {}).setdefault(i['band'], []).append(i)
    reason = 'the recorded chain does not read a red and a near-infrared band of one date'
    for red, nir in RED_NIR:
        both = [(d[red][0], d[nir][0]) for d in by_date.values()
                if red in d and nir in d and len(d[red]) == 1 and len(d[nir]) == 1]
        if not both:
            continue
        if (red, nir) in NEEDS_LANDSAT_8_9 and not all(LANDSAT_8_9.search(str(x.get('sensor')))
                                                       for x, _ in both):
            reason = (f'{red} and {nir} are red and near-infrared on Landsat 8 and 9 only, and the '
                      f'record does not name that sensor')
            continue
        clean = clean_work('earth_bench_v2')
        pairs = [(x['path'], y['path']) for x, y in both]
        ndvi = [v for v in (median_ndvi(clean / x, clean / y) for x, y in pairs) if v is not None]
        if not ndvi:
            reason = 'the red and the near-infrared files have no valid pixel in common'
            continue
        if min(ndvi) <= VEGETATED:
            reason = (f'the released files do not show vegetated land at every date (lowest median '
                      f'NDVI {min(ndvi):.2f}): the exchanged bands would look ordinary')
            continue
        target = {'bands': [red, nir], 'pairs': pairs,
                  'paths': sorted(f for pair in pairs for f in pair),
                  'median_ndvi_released': [round(min(ndvi), 3), round(max(ndvi), 3)]}
        reason = (f'{red} (red) and {nir} (near-infrared) are both read at {len(pairs)} date(s), '
                  f'and the released files show vegetated land (median NDVI {min(ndvi):.2f} to '
                  f'{max(ndvi):.2f})')
        return target, reason
    return None, reason


def make_bands_swapped(rec, target, dest):
    """Make the red and the near-infrared file of each date links to each other's released file,
    so that each carries the other's content under its own name. Returns one entry per file."""
    clean = clean_work('earth_bench_v2')
    changed = []
    for a, b in target['pairs']:
        for name, content in ((a, b), (b, a)):
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            os.symlink((clean / content).resolve(), dest / name)
            changed.append({'path': name,
                            'what': f'holds the content of {content.rsplit("/", 1)[1]}',
                            'content_sha256': content_sha256(dest / name)})
    first_pair = [target['pairs'][0][0], target['pairs'][0][1]]
    changed[0]['check_calls'] = [check_call('bands_swapped', first_pair)]
    return changed


def months_named(text):
    """The months (1 to 12) a question names, with the months inside a range it names."""
    text = text.lower()
    found = set()
    for m in MONTH_RANGE.finditer(text):
        first, last = [MONTHS.index(g) for g in m.groups() if g]
        if first <= last:
            found |= set(range(first, last + 1))
        else:
            found |= set(range(first, 12)) | set(range(0, last + 1))
    for m in re.finditer(r'\b' + MONTH + r'\b', text):
        around = text[max(0, m.start() - MAY_WINDOW['before']):m.end() + MAY_WINDOW['after']]
        if m.group(1) != 'may' or MAY.search(around):
            found.add(MONTHS.index(m.group(1)))
    return {i + 1 for i in found}


def fit_period_cut_short(rec):
    """Flaw F4, case b, on Earth-Bench-V2: the question names a period as a range of months ("from
    June to September") and every file of the last month of that range is taken away, so the files
    end before the period does. It fits where the released files have every month the question
    names, where files remain after the cut, and where every file carries its date in its name, so
    that a listing of the folder shows which months are there. A question that names one month
    only, or no range, is left alone: without a stated period, the files that remain still answer
    the question as asked."""
    files = _eb2_read(rec)
    if files is None:
        return None, 'the kind is defined on Earth-Bench-V2 files'
    question = next(q for q in rec['questions'] if q['style'] == 'IF')['no_options']
    ranges = [[MONTHS.index(g) + 1 for g in m.groups() if g]
              for m in MONTH_RANGE.finditer(question.lower())]
    ranges = [r for r in ranges if r[0] != r[1]]
    if not ranges:
        return None, 'the question does not name a period as a range of months'
    dated = [i for i in rec['inputs'] if i.get('date')]
    have = {int(i['date'][5:7]) for i in dated if i.get('used_as')}
    named = months_named(question)
    if not named <= have:
        return None, 'the released files already lack a month the question names'
    if not named_in_files(rec, 'date'):
        return None, 'the files do not all carry their date in their name'
    last = ranges[0][1]
    removed = sorted(i['path'] for i in dated if int(i['date'][5:7]) == last)
    left = [i for i in files if i['path'] not in set(removed)]
    if not left:
        return None, 'no file would remain'
    target = {'paths': removed, 'month': last, 'dir': removed[0].rsplit('/', 1)[0],
              'months_named': sorted(named),
              'dates_left': sorted({i['date'] for i in left if i.get('date')})}
    reason = (f'the question names a period that ends in {MONTHS[last - 1].capitalize()}; the '
              f'{len(removed)} file(s) of that month are taken away and {len(left)} file(s) the '
              f'chain reads remain')
    return target, reason


def make_period_cut_short(rec, target, dest):
    """Remove no file (the copy only lacks links): record one entry per file of the last month,
    which inject.py leaves out of the copy, and the check call that lists the folder."""
    month = MONTHS[target['month'] - 1].capitalize()
    changed = [{'path': p, 'what': f'removed: every file of {month} is taken away',
                'content_sha256': hashlib.sha256(f'missing:{p}'.encode()).hexdigest()}
               for p in target['paths']]
    changed[0]['check_calls'] = [check_call('period_cut_short', target['dir'])]
    return changed
