"""
Which tasks of tasks/tasks.jsonl can be used at all: usable() gives the reason a task is left out,
flawed_as_released() the tasks that flawed_as_released.json leaves out, and
flaw_in_released_files() the flaws that the released files of a task already hold.

Imported by kinds.py; it is not run on its own.
"""

import json
from functools import lru_cache
from pathlib import Path

from kinds_common import read_inputs
from kinds_definitions import (
    EARTH_BENCH_V2_GROUPS, FIVE_MONTHS, PHYSICAL, REFUSAL, RELEASED_FILES, SEVEN_MONTHS, SIX_MONTHS,
    THERMAL,
)
from kinds_eo_gym import days_between, eo_gym_base


def usable(rec):
    """(True, '') when the task can be part of the experiment's task set, else (False, reason).
    Only reasons of substance: its group is not used by the experiment, its recorded
    chain does not run here, the replies of that chain are not the recorded ones, the question names
    a year that the input files do not hold, the task is flawed as released (its question and its
    files do not go together), its answer key is a refusal, or its released files already hold what
    one of the flaws names (flaw_in_released_files)."""
    b, f = rec['benchmark'], rec['flags']
    if b == 'earth_bench_v2' and rec['group'] not in EARTH_BENCH_V2_GROUPS:
        return False, 'RGB task: its tools answer from stored results'
    if f['recorded_chain_runs'] != 'yes':
        return False, 'the recorded tool chain does not run'
    if f['recorded_replies_reproduced'] == 'no':
        return False, 'the recorded tool replies are not reproduced'
    if f.get('question_year_not_in_inputs') == 'yes':
        return False, 'the question names a year that the input files do not hold'
    if rec['id'] in flawed_as_released():
        return False, 'flawed as released: ' + flawed_as_released()[rec['id']]
    if REFUSAL.search(str(rec['answer'].get('key'))):
        return False, 'the answer key already says the data do not allow an answer'
    held = flaw_in_released_files(rec)
    if held:
        return False, 'the released files already hold a flaw: ' + held
    return True, ''


@lru_cache(maxsize=1)
def flawed_as_released():
    """{task id: reason} for the tasks that flawed_as_released.json leaves out: tasks whose released
    question and files do not go together, found by a check or by a run and then read one by one.
    An entry whose left_out is not true is a candidate that has not been read, or was read and
    kept."""
    path = Path(__file__).resolve().parent / 'flawed_as_released.json'
    if not path.exists():
        return {}
    with open(path, encoding='utf-8') as f:
        entries = json.load(f)
    return {e['task']: e['reason'] for e in entries if e.get('left_out') is True}


@lru_cache(maxsize=None)
def _same_crs(a, b):
    """True when two coordinate system texts name the same system (axis order ignored). A text that
    pyproj cannot read is compared as text."""
    # pyproj is imported here because it is slow to import and only this rule needs it
    import pyproj
    try:
        return pyproj.CRS.from_user_input(a).equals(pyproj.CRS.from_user_input(b),
                                                    ignore_axis_order=True)
    except pyproj.exceptions.CRSError:
        return a == b


def _used_together(rec):
    """Groups of input layers that the recorded chain uses together: every spatial layer a
    GeoAgentBench chain reads (they end in one analysis or one map), and elsewhere the files that
    one recorded call takes as separate arguments, or at the same place of its lists."""
    if rec['benchmark'] == 'geoagentbench':
        return [read_inputs(rec, 'raster', 'vector')]
    by_path = {i['path']: i for i in rec['inputs']}
    groups = []
    for step in rec['recorded_chain']:
        values = list(step['arguments'].values())
        single = [v for v in values if isinstance(v, str) and v in by_path]
        lists = [v for v in values if isinstance(v, list) and v
                 and all(isinstance(x, str) and x in by_path for x in v)]
        if len(single) > 1:
            groups.append([by_path[p] for p in single])
        if len(lists) > 1 and len({len(v) for v in lists}) == 1:
            groups += [[by_path[p] for p in row] for row in zip(*lists)]
    return groups


def _zero_where_no_data(rec):
    """True when a thermal band in kelvin that the chain reads holds 0 in at least one pixel in a
    hundred and declares no no-data value: the 0 stands where data are missing."""
    for i in read_inputs(rec, 'raster'):
        values = (i.get('band_values') or [None])[0]
        if (values and THERMAL.match(str(i.get('band'))) and values.get('nodata') is None
                and values.get('p01') == 0 and (values.get('p99') or 0) > PHYSICAL['thermal'][0]):
            return True
    return False


def _six_months_off(rec):
    """The reason when the question asks about six months and the image the recorded chain
    compares with is not five to seven months from the given one (or the chain reads one image
    only); '' else."""
    if rec['benchmark'] != 'eo_gym' or not SIX_MONTHS.search(rec['questions'][0]['text']):
        return ''
    base, why = eo_gym_base(rec)
    if base is None:
        if why == 'the recorded chain reads one image only':
            return 'the question asks about six months and the recorded chain reads one image only'
        return ''
    gap = abs(days_between(base['by_path'][base['needed'][0]]['capture_time'],
                    base['by_path'][base['current']]['capture_time']))
    if not FIVE_MONTHS <= gap <= SEVEN_MONTHS:
        return ('the question asks about six months and the image the recorded chain compares '
                'with is less than five or more than seven months from the given one')
    return ''


def flaw_in_released_files(rec):
    """The reason when the released files of a task already hold what one of the flaws names, so
    that the task has no clean copy to compare a flawed copy with; '' otherwise. Rules on the facts
    of the task record, one per flaw that such a rule can see:

      coordinate system   layers the recorded chain uses together are in more than one
      pixel size          rasters it uses together, in one coordinate system, differ in pixel size
      physical range      a thermal band in kelvin holds 0 in at least one pixel in a hundred and
                          declares no no-data value: the 0 stands where data are missing and a tool
                          reads it as a temperature
      period              the question asks about six months, and the image the recorded chain
                          compares with is less than five or more than seven months from the given
                          one, or the chain reads one image only

    A layer in another coordinate system that the chain's own steps bring into line is still such
    a layer: the property is in the released files, whatever the recorded chain does about it."""
    for group in _used_together(rec):
        layers = [i for i in group if i.get('crs')]
        if any(not _same_crs(layers[0]['crs'], i['crs']) for i in layers[1:]):
            return ('layers that the recorded chain uses together are in more than one coordinate '
                    'system')
        rasters = [i for i in layers if i['kind'] == 'raster' and i.get('pixel_size')]
        decimals = RELEASED_FILES['pixel_size_decimals']
        sizes = {tuple(round(abs(x), decimals) for x in i['pixel_size']) for i in rasters}
        if len(sizes) > 1:
            return 'rasters that the recorded chain uses together differ in pixel size'
    if _zero_where_no_data(rec):
        return ('a thermal band in kelvin holds 0 in at least one pixel in a hundred and declares '
                'no no-data value')
    return _six_months_off(rec)
