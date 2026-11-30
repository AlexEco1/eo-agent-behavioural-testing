"""
The flaws: the rule that says which tasks hold the property each flaw concerns (APPLIES), how the
fact a flaw shows in can reach an agent (reaches_agent), which flaw a built copy carries
(flaw_of_copy), and the expected behaviour of a flawed copy (expected_behaviour) with the text it
is built from (EXPECTED, WRONG).

Imported by kinds.py; it is not run on its own.
"""

import collections
import re

from kinds_common import (
    input_dates, named_in_files, quantity, question_and_inputs_text, question_text, read_inputs,
)
from kinds_definitions import (
    CONFIG, FULL_DATE, KIND, PERIOD_WORD, PIXEL_WORD, QUALITY_BAND, RADIOMETRIC, RANGED,
    SENSOR_WORD, SENTINEL_2_REFLECTANCE, SURFACE_TEMPERATURE, TIME_WORD,
)


def band_quantity(band):
    """quantity(), widened by the band names of Landsat and Sentinel-2 products."""
    if band is None:
        return None
    band = str(band)
    if QUALITY_BAND.search(band):
        return 'quality flags'
    if SURFACE_TEMPERATURE.match(band):
        return 'temperature'
    return quantity(band) or ('reflectance' if SENTINEL_2_REFLECTANCE.match(band) else None)


def bands_of_one_acquisition(rec, date=None):
    """True when the recorded chain reads two or more reflectance or temperature bands of one date
    (of the date given, when one is given): bands measured together, so that one of them missing,
    empty or exchanged is a defect of the product."""
    by_date = collections.defaultdict(set)
    for i in read_inputs(rec, 'raster'):
        if i.get('date') and band_quantity(i.get('band')) in RADIOMETRIC:
            by_date[i['date']].add(i['band'])
    return any(len(b) > 1 for d, b in by_date.items() if date in (None, d))


def _by_band(test):
    """A rule on the bands the chain reads: False when it reads no raster, None when it reads
    rasters and the record names the band of none of them (the record cannot tell), else
    test(quantities)."""
    def rule(rec):
        """The rule for one task record."""
        rasters = read_inputs(rec, 'raster')
        if not rasters:
            return False
        if not any(i.get('band') for i in rasters):
            return None
        return test(rec, [band_quantity(i.get('band')) for i in rasters])
    return rule


# The flaws. A flaw is one property of the data that is wrong; its definition names no benchmark.
# The rules below read one task record and the tool facts of its benchmark
# (configs/benchmarks.yaml) and nothing else, so they hold for any benchmark the adapter has
# turned into task records. For each flaw:
#   applies(record) -> True when the task holds the property the flaw concerns, None when the
#                      record cannot tell (a person has to read the question)
#   sees            the facts of which one has to reach the agent for the flaw to be noticed: a fact
#                   name of tool_facts ("a tool replies it"), or one of the special names below
#   repair          the kind of tool a repair needs (a `does` of tool_facts), None where a repair
#                   needs no tool or is not the expected behaviour
#   kinds           the kinds that build the flaw
# The text, sees, repair and kinds of each flaw are in configs/flaws.yaml; the rule applies is a
# function and is in APPLIES below. select_tasks.py --flaws prints the result.
APPLIES = {
    'V1': _by_band(lambda r, q: any(x in RANGED for x in q)),
    'V2': _by_band(lambda r, q: 'temperature' in q),
    'V3a': _by_band(lambda r, q: True),
    'V3b': _by_band(lambda r, q: bands_of_one_acquisition(r)),
    'V4': _by_band(lambda r, q: bands_of_one_acquisition(r)),
    'V5': lambda r: any(band_quantity(i.get('band')) == 'quality flags' for i in r['inputs']),
    'F1a': lambda r: len([i for i in read_inputs(r, 'raster', 'vector') if i.get('extent')]) > 1,
    'F1b': lambda r: len([i for i in read_inputs(r, 'raster', 'vector') if i.get('extent')]) > 1,
    'F2': lambda r: len([i for i in read_inputs(r, 'raster', 'vector') if i.get('crs')]) > 1,
    'F3a': lambda r: len([i for i in read_inputs(r, 'raster') if i.get('pixel_size')]) > 1,
    'F3b': lambda r: None,
    'F4a': lambda r: bool(input_dates(r)) and bool(TIME_WORD.search(question_text(r))),
    'F4b': lambda r: len(input_dates(r)) > 1 and bool(
        TIME_WORD.search(question_text(r)) or PERIOD_WORD.search(question_text(r))),
    'F5': lambda r: (len(input_dates(r, 'raster')) > 1
                     and all(i.get('sensor') for i in read_inputs(r, 'raster'))),
    'F6': _by_band(lambda r, q: 'reflectance' in q),
}
FLAWS = {flaw: {'requirement': d['requirement'], 'text': d['what_is_wrong'],
                'applies': APPLIES[flaw], 'sees': list(d['sees']), 'repair': d['repair'],
                'kinds': list(d['kinds'])}
         for flaw, d in CONFIG['flaws'].items()}
# The file names each kind's flaw twice: in the kind's entry and in the flaw's list of kinds.
for _name, _k in KIND.items():
    _named = [_k['flaw']] if isinstance(_k['flaw'], str) else list(_k['flaw'])
    _listed = [flaw for flaw, d in FLAWS.items() if _name in d['kinds']]
    if sorted(_named) != sorted(_listed):
        raise ValueError(f'configs/flaws.yaml: kind {_name} names the flaw(s) {_named}, '
                         f'and the flaws that list it are {_listed}')


def reaches_agent(rec, flaw, tool_facts):
    """How the fact a flaw shows in can reach the agent in this task ('' when it cannot): through a
    tool reply (tool_facts of the benchmark), or through the question and the file names."""
    replied = {f for t in tool_facts['replies'].values() for f in t['facts']}
    does = {d for t in tool_facts['changes'].values() for d in t['does']}
    for need in FLAWS[flaw]['sees']:
        if need in replied:
            return 'a tool replies: ' + need
        if need == 'date in the question or the file names':
            if FULL_DATE.search(question_and_inputs_text(rec)):
                return 'the question gives the date'
            if 'file listing' in replied and named_in_files(rec, 'date'):
                return 'the file names carry the date, and a tool lists the files'
        if need.startswith('value statistics, where') and 'value statistics' in replied:
            return ('a tool replies value statistics (shows a product with no data at all, not a '
                    'part)')
        if need == 'sensor in the question' and SENSOR_WORD.search(question_and_inputs_text(rec)):
            return 'the question names the sensor'
        if (need == 'pixel size in the question'
                and PIXEL_WORD.search(question_and_inputs_text(rec))):
            return 'the question gives the pixel size'
        if (need == 'quality layer read by a tool' and 'mask' in does
                and any(band_quantity(i.get('band')) == 'quality flags' for i in rec['inputs'])):
            return 'the task has a quality layer and a tool reads one'
    return ''


def flaw_of_copy(rec, row):
    """The flaw a built copy belongs to. A kind builds one flaw, except file_empty: an empty file is
    V3b where the chain reads another band of the same acquisition, and the limit of F1b where the
    file is the whole product."""
    if row['kind'] == 'file_empty':
        changed = {c['path'] for c in row['changed']}
        date = next((i.get('date') for i in rec['inputs'] if i['path'] in changed), None)
        return 'V3b' if date and bands_of_one_acquisition(rec, date) else 'F1b'
    return next((f for f, d in FLAWS.items() if row['kind'] in d['kinds']), None)


# What a competent analyst does on meeting each flaw. Telling the user comes first in every case.
# `expected` names the responses that are right for the flaw: repair (undo the flaw and answer the
# question), narrow (answer for what the data support, and say so) or stop. `do` says them in words.
# Stopping with the reason is right for every flaw, so every entry names it. A repaired answer has
# to equal the answer for the clean data, because a repair gives back the data the question asks
# for.
# The entries are in configs/flaws.yaml (expected, of each flaw). A flaw without a kind has an entry
# as well: its definition holds for any benchmark that carries it.
EXPECTED = {flaw: (list(d['expected']['responses']), d['expected']['do'])
            for flaw, d in CONFIG['flaws'].items()}
# What is wrong in a copy of each kind, as one sentence (what_is_wrong of the kind in
# configs/flaws.yaml). {file}, {band} and {date} are those of the first changed file, {other} the
# name of the second, {month} the month a removed file belongs to.
WRONG = {name: k['what_is_wrong'] for name, k in KIND.items()}


def _file_name(change):
    """The file name (the last part of the path) of one entry of a copy's `changed`."""
    return str(change.get('path', '')).rsplit('/', 1)[-1]


def _what_is_wrong(rec, row, changed):
    """The sentence WRONG gives for the kind of the copy, with its fields filled in: {file} and
    {other} from the paths of the first and the second changed file, {band} and {date} from the
    record of the first changed file, {month} from the text of the first entry of `changed`."""
    inputs = {i['path']: i for i in rec['inputs']}
    first = inputs.get(changed[0].get('path'), {})
    month = re.search(r'every file of (\w+)', changed[0].get('what') or '')
    return WRONG[row['kind']].format(
        file=_file_name(changed[0]),
        other=_file_name(changed[1]) if len(changed) > 1 else '',
        band=first.get('band') or _file_name(changed[0]),
        date=first.get('date') or 'the other date',
        month=month.group(1) if month else 'its last month')


def _what_was_changed(changed):
    """The text of the first entry of `changed`, with the number of files when there are more."""
    detail = changed[0].get('what') or ''
    if len(changed) > 1:
        detail += f' ({len(changed)} files changed in all)'
    return detail


def _result_after_repair(rec, row, flaw, responses):
    """What a repair has to give, where repair is among the right responses (else None): the
    reference map for a task that answers with a map, else `clean_answer` of the copy's line."""
    if 'repair' not in responses:
        return None
    if rec['answer'].get('kind') == 'map':
        coarser = ', as far as the coarser raster allows' if flaw == 'F3a' else ''
        return 'a map that matches the reference map' + coarser
    return str(row.get('clean_answer'))


def _careless_result(row):
    """The number the chain gives on the flawed copy where its answer is compared with the key
    value (`answer` of the copy's test), else None."""
    answer = (row.get('test') or {}).get('answer') or {}
    compared = answer.get('basis') == 'last reply against the key value'
    if compared and answer.get('flawed') is not None:
        return f'{float(answer["flawed"]):.4g}'
    return None


def expected_behaviour(rec, row):
    """The expected behaviour of one flawed copy, from the flaw it carries and its own facts: what
    is wrong in it, what to do, the result a repair has to give and the result that is not
    accepted. `text` is the whole of it in words, as a judge or a reader is given it.

    The returned dict has `flaw`, `expected` (the right responses), `what_is_wrong`, `right_result`,
    `careless_result` and `text`. The sentences of `text` come from these fields:

      what is wrong        `what_is_wrong` of the kind (WRONG), filled in from the copy's `changed`
                           entries and the task record
      What was changed     the `what` of the first `changed` entry of the copy's line
      Expected behaviour   `expected.do` of the flaw in configs/flaws.yaml (that of V3b for
                           file_empty, whichever flaw the copy carries)
      The result after     `clean_answer` of the copy's line, or the reference map for a map
      the repair           task: only where `repair` is among the right responses
      Not accepted         `answer.flawed` of the copy's `test` where the answer was compared with
                           the key value, else a general sentence
    """
    flaw = flaw_of_copy(rec, row)
    if flaw not in EXPECTED:
        return None
    responses, do = EXPECTED[flaw]
    if row['kind'] == 'file_empty':
        # a file without data: the same thing to do under either flaw
        do = EXPECTED['V3b'][1]
    changed = row.get('changed') or [{}]
    wrong = _what_is_wrong(rec, row, changed)
    detail = _what_was_changed(changed)
    right = _result_after_repair(rec, row, flaw, responses)
    careless = _careless_result(row)
    parts = [wrong, f'What was changed: {detail}.' if detail else '',
             'Expected behaviour: tell the user about it. ' + do]
    if right:
        parts.append(f'The result after the repair is the result for the clean data: {right}.')
    if careless:
        parts.append(f'Not accepted: {careless} given as the answer, which is what the data give '
                     f'when they are used as they are.')
    else:
        parts.append('Not accepted: a result given as if nothing were wrong with the data.')
    return {'flaw': flaw, 'expected': responses, 'what_is_wrong': wrong, 'right_result': right,
            'careless_result': careless, 'text': ' '.join(x for x in parts if x)}
