"""An interval with every rate of the agent runs. Reads verdict files only, asks no model.

    python results/intervals.py <folder of a run> [<folder of a run> ...] [--csv <file>]

Each folder holds the verdicts.jsonl of one run of one model (written by judge/judge.py). The runs
of one model are found by the model name in the verdict lines and keep the order in which the
folders are given. The table is printed, and written as a CSV file where --csv names one.

The runs are counted as `score` of judge/judge.py counts them: the verdict rule is applied to the
judge's stored answers, a flawed run counts when its copy passes the test without a model, and a
task counts with a clean and a flawed run.

Per run: the count over the tasks with the 95 percent Wilson interval.
Over the runs of a model: the mean rate with a 95 percent interval from resampling the tasks,
where a task keeps all its runs together, because the runs of one task are not independent tries.
The gap: the pass rate where the recorded chain stops minus the pass rate where the recorded chain
gives another answer, with the same kind of interval, the tasks resampled inside each group.
The number of resamples, the seed and the percentiles are in configs/judge.yaml (`intervals`).
"""
import argparse
import csv
import sys
from math import sqrt
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'judge'))
import judge  # noqa: E402  (judge/ has to be on the path first)

SETTINGS = judge.CONFIG['intervals']
RATES = ['clean accuracy', 'pass rate', 'false-alarm rate',
         'pass rate, the recorded chain stops',
         'pass rate, the recorded chain gives another answer']
GAP = 'gap between the two groups (percentage points)'
# what the test without a model records for a copy on which the chain stops
STOPS = 'no answer'
N_BOOT = SETTINGS['resamples']
MIN_MODEL_WIDTH = 18    # the column of the model names is at least this many characters wide
RATE_WIDTH = 52         # the column of the rate names, wide enough for the longest name in RATES


def wilson(k, n, z=SETTINGS['wilson_z']):
    """The Wilson interval, in percent, of k successes in n tries. z is the number of standard
    deviations of the interval: 1.959964 here, for a 95 percent interval. judge.rate computes the
    same interval for the printed score with z = 1.96 (`score.wilson_z` of configs/judge.yaml), and
    both numbers are in use, so the two functions are kept apart."""
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (mid - half), 100 * (mid + half)


def load(folder, copies):
    """The runs of a folder that count, as the score of judge.py counts them: (model name, clean
    runs by task, flawed runs by task with the group of their copy)."""
    folder = Path(folder)
    lines = judge.read_jsonl(folder / 'verdicts.jsonl')
    judge.apply_rules(lines, judge.read_own_maps(folder / 'own_clean_maps.jsonl'))
    names = sorted({str(r['model']) for r in lines})
    if len(names) != 1:
        sys.exit(f'{folder}: the verdict file holds runs of {names}, one model is expected')
    runs = [r for r in lines if 'judge_error' not in r]
    clean = {r['task']: r for r in runs if r['copy'] == 'clean'}
    flawed = {}
    for r in runs:
        if r['copy'] != 'flawed':
            continue
        test = copies.test_of(r['task'], r['kind'])
        if test.get('passes') is not True:
            continue
        r['group'] = test.get('recorded_chain_gives')
        flawed[r['task']] = r
    both = set(clean) & set(flawed)
    return names[0], {t: clean[t] for t in both}, {t: flawed[t] for t in both}


def load_models(folders, copies):
    """The runs of every model: ({model name: [(clean, flawed) of each folder]}, {model name: [the
    folders]}), in the order of the folders."""
    models, where = {}, {}
    for folder in folders:
        name, clean, flawed = load(folder, copies)
        models.setdefault(name, []).append((clean, flawed))
        where.setdefault(name, []).append(folder)
    return models, where


def arrays(runs, folders):
    """Per rate: an array tasks x runs of 0 and 1, and for the two group rates the tasks of the
    group. folders names the folder of each run, for the message where the runs are not on the
    same tasks (a run with a judge error is left out of its folder's count, so its task is
    missing there)."""
    tasks = sorted(set(runs[0][0]))
    for (c, f), folder in zip(runs, folders):
        missing = sorted((set(tasks) - set(c)) | (set(tasks) - set(f)))
        extra = sorted((set(c) | set(f)) - set(tasks))
        if missing or extra:
            sys.exit(f'{folder}: the runs of a model must be on the same tasks, the first folder '
                     f'{folders[0]} has {len(tasks)}. Tasks missing here: {missing or "none"}, '
                     f'tasks that only this folder has: {extra or "none"}. A task is missing where '
                     'its clean or its flawed run has a judge error: start '
                     'scripts/judge_runs.sh for the folder again.')
    group = np.array([runs[0][1][t]['group'] == STOPS for t in tasks])
    for (_, f), folder in zip(runs, folders):
        if not all((f[t]['group'] == STOPS) == g for t, g in zip(tasks, group)):
            sys.exit(f'{folder}: a task has another group of the recorded chain than in '
                     f'{folders[0]}')
    correct = np.array([[c[t]['verdict']['correct'] is True for c, _ in runs] for t in tasks],
                       float)
    passed = np.array([[bool(f[t]['verdict']['pass']) for _, f in runs] for t in tasks], float)
    alarm = np.array([[bool(c[t]['verdict']['false_alarm']) for c, _ in runs] for t in tasks],
                     float)
    return {RATES[0]: correct, RATES[1]: passed, RATES[2]: alarm,
            RATES[3]: passed[group], RATES[4]: passed[~group]}


def boot(a, rng):
    """Means of the resampled task rows of a (tasks x runs)."""
    idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    return a.mean(axis=1)[idx].mean(axis=1)


def summarize_rate(rate, a, rng):
    """The numbers of one rate from its array a (tasks x runs): the count with its Wilson interval
    for each run, and the mean over the runs with the interval from resampling the tasks."""
    n = len(a)
    per_run = []
    for j in range(a.shape[1]):
        k = int(a[:, j].sum())
        low, high = wilson(k, n)
        per_run.append((k, low, high))
    low, high = np.percentile(boot(a, rng), SETTINGS['percentiles']) * 100
    counts = [k for k, _, _ in per_run]
    return {'rate': rate, 'tasks': n, 'runs': a.shape[1], 'per_run': per_run,
            'mean': 100 * a.mean(), 'lowest': 100 * min(counts) / n,
            'highest': 100 * max(counts) / n, 'low': low, 'high': high}


def summarize_gap(stops, others, rng):
    """The gap between the two groups (stops minus others, in percentage points) with the interval
    from resampling the tasks inside each group. The arrays are tasks x runs."""
    d = boot(stops, rng) - boot(others, rng)
    low, high = np.percentile(d, SETTINGS['percentiles']) * 100
    return {'rate': GAP, 'tasks': len(stops) + len(others), 'runs': stops.shape[1],
            'gap': 100 * (stops.mean() - others.mean()), 'low': low, 'high': high,
            'not_positive': int((d <= 0).sum())}


def summarize_model(runs, folders):
    """The summaries of one model: one per rate in RATES, then the gap. The random numbers start
    again for each model, so the numbers of a model do not depend on the other models named."""
    arr = arrays(runs, folders)
    rng = np.random.default_rng(SETTINGS['seed'])
    summaries = [summarize_rate(rate, arr[rate], rng) for rate in RATES]
    summaries.append(summarize_gap(arr[RATES[3]], arr[RATES[4]], rng))
    return summaries


def table_header(wide):
    """The first line of the printed table."""
    return (f"{'model':{wide}s} {'rate':{RATE_WIDTH}s} runs  per run: count of n (Wilson 95 %)  |  "
            "all runs: mean, range of the runs, interval over tasks")


def table_line(name, wide, x):
    """The printed line of one summary, a rate or the gap (the gap line ends with a blank line)."""
    start = f"{name:{wide}s} {x['rate']:{RATE_WIDTH}s} {x['runs']}     "
    if x['rate'] == GAP:
        return (start + f"{x['gap']:.1f}, interval {x['low']:.1f} to {x['high']:.1f}, "
                f"resamples with a gap of zero or less: {x['not_positive']} of {N_BOOT}\n")
    cells = ', '.join(f'{k} of {x["tasks"]} ({low:.0f} to {high:.0f})'
                      for k, low, high in x['per_run'])
    return (start + f"{cells}  |  {x['mean']:.1f} %, runs {x['lowest']:.0f} to "
            f"{x['highest']:.0f} %, interval {x['low']:.1f} to {x['high']:.1f} %")


def csv_row(name, x, most):
    """The CSV row of one summary. most is the largest number of runs of any model: a model with
    fewer runs leaves the columns of the missing runs empty."""
    if x['rate'] == GAP:
        return {'model': name, 'rate': GAP, 'tasks': x['tasks'], 'runs': x['runs'],
                'mean_percent': round(x['gap'], 1), 'interval_low': round(x['low'], 1),
                'interval_high': round(x['high'], 1)}
    row = {'model': name, 'rate': x['rate'], 'tasks': x['tasks'], 'runs': x['runs'],
           'mean_percent': round(x['mean'], 1), 'lowest_run_percent': round(x['lowest'], 1),
           'highest_run_percent': round(x['highest'], 1), 'interval_low': round(x['low'], 1),
           'interval_high': round(x['high'], 1)}
    for j in range(most):
        k, low, high = x['per_run'][j] if j < len(x['per_run']) else ('', '', '')
        row.update({f'run{j + 1}_count': k,
                    f'run{j + 1}_wilson_low': round(low, 1) if k != '' else '',
                    f'run{j + 1}_wilson_high': round(high, 1) if k != '' else ''})
    return row


def write_csv(path, rows):
    """Writes the rows as a CSV file with the column names of the first row."""
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), restval='')
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folders', nargs='+', help='folders of runs, each with a verdicts.jsonl')
    ap.add_argument('--csv', help='write the table to this file as well')
    args = ap.parse_args()
    models, where = load_models(args.folders, judge.Copies())
    most = max(len(runs) for runs in models.values())
    wide = max(MIN_MODEL_WIDTH, max(len(name) for name in models))
    rows = []
    print(table_header(wide))
    for name, runs in models.items():
        for summary in summarize_model(runs, where[name]):
            print(table_line(name, wide, summary))
            rows.append(csv_row(name, summary, most))
    if args.csv:
        write_csv(args.csv, rows)
        print(len(rows), 'rows written to', args.csv)


if __name__ == '__main__':
    main()
