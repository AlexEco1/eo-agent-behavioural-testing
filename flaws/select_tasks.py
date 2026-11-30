"""
The selection rule: which tasks of tasks/tasks.jsonl the experiment can use, and which kinds
of flaw fit each of them, with the reason for every task kept or left out.

The counts are those of the tasks in tasks/tasks.jsonl. The file of this repository holds the 71
tasks of the experiment, and the script says so; adapters/build_tasks.py builds the full set.

No sampling and no seed: a task is left out only for a reason of substance (kinds.usable), and a
kind is left out of a task only when it does not fit (the kind's fit rule in kinds.py). Whether a
kind that fits also passes its test without a model is decided by test_copies.py.

This script prints; it writes no file. inject.py applies the same two rules when it builds.

Usage:  python flaws/select_tasks.py                counts, with the reasons
        python flaws/select_tasks.py --list         one line per task and kind as well
        python flaws/select_tasks.py --candidates   tasks that may be flawed as released
        python flaws/select_tasks.py --flaws        where each flaw can be tested

--candidates. A task is flawed as released when its question and its files do not go together,
so that a careful run on the released files has to object. Such a task cannot be a clean task.
The tasks left out for this reason are listed in flawed_as_released.json, each with its reason.
This option prints the tasks that one of two checks points at and that are not in that list:
tasks whose question names a month that none of the input files' dates has (Earth-Bench-V2), and
tasks in which a raster the recorded chain reads has no valid pixel, or one constant value, in a
band that is not a quality layer (any benchmark, from the file facts of the task record). A hit
is a reason to read the task, not a verdict: "June to September" over files of June to August is
a flaw, a precipitation file that holds 0 on a dry day is not.

--flaws. Where each flaw of kinds.FLAWS can be tested: see flaws() below.
"""
import argparse
import collections
import json
from pathlib import Path

import yaml

import kinds

MONTHS, months_named = kinds.MONTHS, kinds.months_named


def _listed():
    """The ids of the tasks in flawed_as_released.json, whether left out or kept."""
    path = Path(__file__).resolve().parent / 'flawed_as_released.json'
    if not path.exists():
        return set()
    with open(path, encoding='utf-8') as f:
        return {e['task'] for e in json.load(f)}


def candidates():
    """Tasks whose question names a month that no input file has (Earth-Bench-V2)."""
    listed = _listed()
    for rec in kinds.records():
        if rec['benchmark'] != 'earth_bench_v2' or not kinds.usable(rec)[0] or rec['id'] in listed:
            continue
        dates = sorted({i['date'] for i in rec['inputs'] if i.get('date')})
        asked = months_named(' '.join(q['no_options'] for q in rec['questions']))
        missing = asked - {int(d[5:7]) for d in dates}
        if dates and missing:
            question = next(q for q in rec['questions'] if q['style'] == 'IF')['no_options']
            yield rec['id'], sorted(missing), dates, question


def empty_or_constant(rec):
    """The rasters the recorded chain reads that hold no valid pixel, or one constant value, in a
    band that is not a quality layer: (path, band number, what) per band."""
    found = []
    for i in rec['inputs']:
        if not i.get('used_as') or i['kind'] != 'raster' or not i.get('band_values'):
            continue
        if kinds.band_quantity(i.get('band')) == 'quality flags':
            continue
        for b in i['band_values']:
            if b['valid_share'] == 0:
                found.append((i['path'], b['band'], 'no valid pixel'))
            elif b['min'] is not None and b['min'] == b['max']:
                found.append((i['path'], b['band'], f'one constant value ({b["min"]})'))
    return found


def file_candidates():
    """Tasks with an empty or constant raster that are not in flawed_as_released.json."""
    listed = _listed()
    for rec in kinds.records():
        if kinds.usable(rec)[0] and rec['id'] not in listed:
            found = empty_or_constant(rec)
            if found:
                yield rec['id'], found


def flaws():
    """Where each flaw can be tested: per flaw and benchmark, the clean tasks that hold the property
    the flaw concerns, those where the fact it shows in can reach the agent, whether a repair tool
    exists, and what the built kinds gave in the test without a model (copies.jsonl)."""
    with open(kinds.REPO / 'configs' / 'benchmarks.yaml', encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    recs = {r['id']: r for r in kinds.records() if kinds.usable(r)[0]}
    built = collections.defaultdict(lambda: [0, 0])
    for row in kinds.read_copies():
        if row['copy'] == 'flawed' and not row.get('demo_only') and row['task'] in recs:
            flaw = kinds.flaw_of_copy(recs[row['task']], row)
            cell = built[(flaw, row['benchmark'], row['kind'])]
            cell[0] += 1
            cell[1] += bool((row.get('test') or {}).get('passes'))
    benchmarks = sorted({r['benchmark'] for r in recs.values()})
    for flaw, d in kinds.FLAWS.items():
        print(f'\n{flaw}  {d["text"]}  ({d["requirement"]})')
        for b in benchmarks:
            facts = config[b]['tool_facts']
            mine = [r for r in recs.values() if r['benchmark'] == b]
            verdicts = [d['applies'](r) for r in mine]
            holds = [r for r, v in zip(mine, verdicts) if v]
            unknown = [r for r, v in zip(mine, verdicts) if v is None]
            line = f'holds the property {len(holds):4d} of {len(mine):4d}'
            if unknown:
                line += f' (the record cannot tell for {len(unknown)})'
                holds = holds + unknown if not holds else holds
            ways = collections.Counter(kinds.reaches_agent(r, flaw, facts) for r in holds)
            seen = sum(n for way, n in ways.items() if way)
            line += f' | the agent can see it {seen:4d}'
            if d['repair']:
                has = d['repair'] in {x for t in facts['changes'].values() for x in t['does']}
                line += f' | tool to {d["repair"]}: {"yes" if has else "no"}'
            print(f'  {b:15s} {line}')
            for way, n in ways.most_common():
                if way and n:
                    print(f'  {"":15s}   {n:4d} {way}')
            for (f, bb, kind), (fits, passes) in sorted(built.items()):
                if f == flaw and bb == b:
                    print(f'  {"":15s}   built: {kind} fits {fits}, '
                          f'passes the test without a model {passes}')


def print_selection(show_list):
    """The tasks left out with the reasons, the tasks that can be used and the kinds that fit
    each benchmark, and with show_list one line for every task and kind."""
    rows, left_out = [], collections.Counter()
    for rec in kinds.records():
        ok, why = kinds.usable(rec)
        row = {'task': rec['id'], 'benchmark': rec['benchmark'], 'input_set': rec['input_set'],
               'usable': ok, 'left_out_because': why, 'kinds': {}}
        if ok:
            for name, kind in kinds.KINDS.items():
                if kind['benchmark'] == rec['benchmark']:
                    target, reason = kind['fit'](rec)
                    row['kinds'][name] = {'fits': target is not None, 'reason': reason}
        else:
            left_out[(rec['benchmark'], why.split(':')[0])] += 1
        rows.append(row)

    print('Tasks left out, with the reason:')
    for (benchmark, why), n in sorted(left_out.items()):
        print(f'  {benchmark:16s} {n:5d}  {why}')
    print('\nTasks that can be used, and the kinds that fit:')
    for benchmark in ('earth_bench_v2', 'geoagentbench', 'eo_gym'):
        use = [r for r in rows if r['benchmark'] == benchmark and r['usable']]
        sets = len({r['input_set'] for r in use})
        print(f'  {benchmark}: {len(use)} tasks, {sets} sets of input files')
        for name, kind in kinds.KINDS.items():
            if kind['benchmark'] != benchmark:
                continue
            fits = [r for r in use if r['kinds'][name]['fits']]
            sets = len({r['input_set'] for r in fits})
            print(f'    {name}: fits {len(fits)} tasks ({sets} sets of input files)')
            no = collections.Counter(r['kinds'][name]['reason'] for r in use
                                     if not r['kinds'][name]['fits'])
            for why, n in no.most_common():
                print(f'      does not fit {n:4d}: {why}')
    if show_list:
        print()
        for r in rows:
            if not r['usable']:
                print(f'{r["task"]}: left out: {r["left_out_because"]}')
            else:
                for name, k in r['kinds'].items():
                    verdict = 'fits' if k['fits'] else 'does not fit'
                    print(f'{r["task"]}: {name}: {verdict}: {k["reason"]}')


def print_candidates():
    """The tasks that may be flawed as released (--candidates)."""
    n = 0
    for task, missing, dates, question in candidates():
        n += 1
        months = ', '.join(MONTHS[m - 1].capitalize() for m in missing)
        print(f'{task}: the question names month(s) {months}; '
              f'the files have {len(dates)} date(s) from {dates[0]} to {dates[-1]}')
        print('    ' + question.strip().replace('\n', ' ')[:300])
    for task, found in file_candidates():
        n += 1
        path, band, what = found[0]
        print(f'{task}: {len(found)} band(s) the recorded chain reads hold no valid pixel or '
              f'one constant value; the first: {path}, band {band}, {what}')
    print(f'\n{n} task(s) to read; none of them is left out until flawed_as_released.json says so')


def holds_only_the_experiment_tasks():
    """Whether tasks/tasks.jsonl holds exactly the tasks of configs/pairs.json, as the file of
    this repository does, and not the full set that adapters/build_tasks.py builds."""
    with open(kinds.REPO / 'configs' / 'pairs.json', encoding='utf-8') as f:
        experiment = {pair['task'] for pair in json.load(f)}
    return {rec['id'] for rec in kinds.records()} == experiment


def main():
    """The command line of the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--list', action='store_true', help='print one line per task and kind')
    parser.add_argument('--candidates', action='store_true',
                        help='print tasks that may be flawed as released')
    parser.add_argument('--flaws', action='store_true', help='print where each flaw can be tested')
    args = parser.parse_args()
    if holds_only_the_experiment_tasks():
        print(f'tasks/tasks.jsonl holds the {len(kinds.records())} tasks of the experiment, so the '
              'counts below are those of the experiment. python adapters/build_tasks.py builds '
              'the full set.\n')
    if args.flaws:
        flaws()
    elif args.candidates:
        print_candidates()
    else:
        print_selection(args.list)


if __name__ == '__main__':
    main()
