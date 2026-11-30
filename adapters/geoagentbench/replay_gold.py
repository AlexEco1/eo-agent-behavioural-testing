"""
Replay the gold tool chain of one GeoAgentBench task, or of all 57, through server.py,
with no model.

The gold is column "Toolchain JSON" of benchmark/benchmark.csv: the tool calls with their
arguments, in order. It records no tool replies, so there is nothing to compare call by
call. What can be checked is (1) that every call runs here without an error and (2) what
the chain leaves in output/ against what the benchmark stores:
  - column "Result" names the file the task must produce. For a .png the reference map
    is dataset/result/<Result>; this script compares the pixel size and, when the sizes
    are equal, the mean absolute difference of the RGB values (0 to 255). For the one
    .csv it compares the numbers. For a "CHECK:JSON_VALUE:<file>:<key>:<condition>" rule
    it applies the rule exactly as evaluation/vlm_judge.py's evaluate_value_metric does
    (copied here, since importing that file needs an API key) and also shows the value
    stored in dataset/result/.
  - column "Layers" names the intermediate files (in some tasks also input files); the script
  records where each is found: output/, dataset/ or nowhere.

Windows paths: 216 gold arguments in 42 tasks write the output folder as ".\\output\\",
"./output\\" or "D:\\study_up\\geobench\\output\\". On Linux a backslash is part of a file
name, so such a path is a file that does not exist. By default this script rewrites them
to "output/<name>" before calling (a change on the replay side, not to the tools or the
gold file); --literal sends the arguments as written and shows the errors.

File-name case: task 32 names dataset/After_Storm.tif and Before_Storm.tif; the released
files are After_storm.tif and Before_storm.tif. Windows ignores the case, Linux does not.
--fix-case replaces a dataset path that does not exist with the released file whose name
matches ignoring case (replay side only); without it the task fails at its first call.

Each task starts with an empty output/ (the tools refuse to overwrite a file). After a
task, output/ is moved to work/outputs/task_<id>/ so the files can be looked at.

Usage:  python replay_gold.py 6                 one task, printed call by call
        python replay_gold.py 6 --show-full     whole replies
        python replay_gold.py --all             all tasks; summary to runs/gold_replay_<mode>.json
        python replay_gold.py --all --literal   the gold as written (Windows paths fail)
        python replay_gold.py --tasks 32 --fix-case   task 32 with the case of its file names fixed

A run of chosen tasks (--tasks) writes runs/gold_replay_<mode>_part.json, so that it does not
replace the result file of a replay of all tasks.
"""
import argparse
import asyncio
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport
from PIL import Image

HERE = Path(__file__).resolve().parent
# The adapters' scripts import each other by file name, so the adapters folder goes on sys.path.
sys.path.insert(0, str(HERE.parent))
import data_location  # noqa: E402
from replay_facts import call_tool, parsed, run_facts, task_answered_from  # noqa: E402

RUNS = HERE / 'runs'
WORK = HERE / 'work'
# A gold argument that writes to the Windows output folder of the benchmark's authors.
WIN_OUT = re.compile(r'^(?:\./|\.\\)?output\\|^[A-Za-z]:\\.*?\\output\\')


def parse_arguments():
    """Read the command line; stop with a usage message if no task is chosen. --tasks counts as
    --all, with the summary file of --all, on the chosen tasks."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('task_id', type=int, nargs='?')
    parser.add_argument('--all', action='store_true', help='replay every task of benchmark.csv')
    parser.add_argument('--tasks', default=None,
                        help='comma-separated task ids to replay, with a summary file like --all')
    parser.add_argument('--repo', default=str(data_location.folder('geoagentbench', 'git')),
                        help='the GABench repository')
    parser.add_argument('--show-full', action='store_true')
    parser.add_argument('--literal', action='store_true',
                        help='send the gold arguments as written (Windows output paths included)')
    parser.add_argument('--fix-case', action='store_true',
                        help='replace a missing dataset path by the released file of the same '
                             'name ignoring case (task 32)')
    parser.add_argument('--timeout', type=float, default=900.0, help='seconds per tool call')
    args = parser.parse_args()
    if args.task_id is None and not args.all and not args.tasks:
        parser.error('give a task id, --tasks or --all')
    return args


def chosen_tasks(args, gabench):
    """The rows of benchmark.csv to replay: all, the ones --tasks names, or the one task asked
    for."""
    bench = pd.read_csv(gabench / 'benchmark' / 'benchmark.csv')
    bench['ID'] = bench['ID'].astype(int)
    if args.tasks:
        return bench[bench['ID'].isin([int(t) for t in args.tasks.split(',')])]
    if args.all:
        return bench
    bench = bench[bench['ID'] == args.task_id]
    if bench.empty:
        sys.exit(f'task {args.task_id} is not in benchmark.csv')
    return bench


# ---- replay-side rewrites of the gold arguments ---------------------------------------
def fix_value(v, args, dataset, lower_names):
    """One gold argument as it is sent: a Windows output path rewritten to output/<name> (unless
    --literal), and with --fix-case a dataset path that does not exist replaced by the released
    file of the same name ignoring case. lower_names maps the lower case name of each file of
    dataset to its name."""
    if not isinstance(v, str):
        return v
    if not args.literal and '\\' in v:
        m = WIN_OUT.match(v)
        if m:
            return 'output/' + v[m.end():].replace('\\', '/')
    if args.fix_case and v.startswith('dataset/') and not (dataset / v[8:]).exists():
        if v[8:].lower() in lower_names:
            return 'dataset/' + lower_names[v[8:].lower()]
    return v


def fix(x, args, dataset, lower_names):
    """fix_value on every string inside nested arguments."""
    if isinstance(x, dict):
        return {k: fix(v, args, dataset, lower_names) for k, v in x.items()}
    if isinstance(x, list):
        return [fix(v, args, dataset, lower_names) for v in x]
    return fix_value(x, args, dataset, lower_names)


# ---- checks on what the chain leaves behind --------------------------------------------
def find_file(pattern, folder):
    """vlm_judge.py find_file: the name itself, else the first match anywhere below."""
    p = folder / pattern
    if p.exists():
        return p
    found = sorted(folder.rglob(pattern))
    return found[0] if found else None


def read_json(path):
    """The JSON a file holds."""
    with open(path) as f:
        return json.load(f)


def check_rule(rule, folder):
    """evaluation/vlm_judge.py evaluate_value_metric, JSON_VALUE part, copied: returns
    (passed, value, note)."""
    parts = rule.split(':')
    if len(parts) < 5 or parts[1] != 'JSON_VALUE':
        return False, None, 'rule not handled here: ' + rule
    _, _, pattern, key, condition = parts[:5]
    target = find_file(pattern, folder)
    if target is None:
        return False, None, f'file {pattern} not found'
    val = read_json(target).get(key)
    if val is None:
        return False, None, f'key {key} not found'
    passed = False
    if condition == 'EXISTS':
        passed = True
    elif condition.lower() == '==true':
        passed = val is True
    elif condition.lower() == '==false':
        passed = val is False
    else:
        if isinstance(val, str):
            try:
                val = float(val)
            except ValueError:
                pass
        m = re.match(r'([<>=!]+)([\d\.]+)', condition)
        rng = re.match(r'([\d\.]+)-([\d\.]+)', condition)
        if rng:
            if isinstance(val, (int, float)):
                passed = float(rng.group(1)) <= val <= float(rng.group(2))
        elif m:
            op, thr = m.group(1), float(m.group(2))
            if isinstance(val, (int, float)):
                passed = {'>': val > thr, '>=': val >= thr, '<': val < thr, '<=': val <= thr,
                          '==': val == thr, '!=': val != thr}.get(op, False)
        else:
            passed = str(val) == condition
    return passed, val, f'{target.name}: {key} = {val}, condition {condition}'


def compare_png(here, ref):
    """The pixel size of two maps and, when the sizes are equal, the mean absolute difference of
    their RGB values (0 to 255)."""
    a, b = Image.open(here), Image.open(ref)
    out = {'size_here': list(a.size), 'size_reference': list(b.size)}
    if a.size == b.size:
        x = np.asarray(a.convert('RGB'), dtype=float)
        y = np.asarray(b.convert('RGB'), dtype=float)
        out['mean_abs_diff_rgb'] = round(float(np.abs(x - y).mean()), 2)
    return out


def compare_csv(here, ref):
    """The columns and row counts of two tables and, when they match, whether the values agree
    (within 1 %, or as text where they are not numbers) and the first row of each."""
    a, b = pd.read_csv(here), pd.read_csv(ref)
    out = {'columns_here': list(a.columns), 'columns_reference': list(b.columns),
           'rows_here': len(a), 'rows_reference': len(b)}
    if list(a.columns) == list(b.columns) and len(a) == len(b):
        try:
            close = all(abs(float(a.iloc[i][c]) - float(b.iloc[i][c]))
                        <= max(1e-9, 0.01 * abs(float(b.iloc[i][c])))
                        for i in range(len(a)) for c in a.columns)
            out['values_within_1pct'] = close
        except (TypeError, ValueError):
            out['values_equal_as_text'] = a.astype(str).equals(b.astype(str))
        out['value_here'] = a.iloc[0].to_dict() if len(a) else None
        out['value_reference'] = b.iloc[0].to_dict() if len(b) else None
    return out


def check_result(row, out_dir, dataset):
    """What the chain left against column Result (and Layers)."""
    result = str(row['Result']).strip()
    ref_dir = dataset / 'result'
    rep = {'result': result}
    if result.startswith('CHECK:'):
        passed, val, note = check_rule(result, out_dir)
        rep.update({'kind': 'check_rule', 'passed': passed, 'value_here': val, 'note': note})
        pattern = result.split(':')[2]
        ref = find_file(pattern, ref_dir)
        if ref is not None:
            rep['value_reference'] = read_json(ref).get(result.split(':')[3])
            rep['reference_file'] = ref.name
    else:
        here = out_dir / result
        ref = ref_dir / result
        rep['exists'] = here.exists()
        rep['reference_exists'] = ref.exists()
        if here.exists() and ref.exists():
            if result.lower().endswith('.png'):
                rep['kind'] = 'png'
                rep.update(compare_png(here, ref))
            elif result.lower().endswith('.csv'):
                rep['kind'] = 'csv'
                rep.update(compare_csv(here, ref))
    layers = [s.strip() for s in str(row['Layers']).splitlines()
              if s.strip() and s.strip() != 'nan']
    # Layers names intermediate outputs and, in some tasks, input files: look in both places
    rep['layers'] = {name: 'output' if (out_dir / name).exists() else
                     ('dataset' if (dataset / name).exists() else None) for name in layers}
    return rep


def short(x, show_full, n=110):
    """x as text for printing, cut to n characters unless the whole reply is asked for."""
    s = json.dumps(x, ensure_ascii=False) if not isinstance(x, str) else x
    return s if show_full or len(s) <= n else s[:n] + '...'


# ---- the replay --------------------------------------------------------------------------
async def replay_task(client, row, args, dataset, lower_names):
    """Replay the gold calls of one task through the connected server, from an empty output/, and
    move output/ to work/outputs/task_<id>/ afterwards. Prints each call when one task is
    replayed, and one line when several are. Returns the task's result."""
    tid = int(row['ID'])
    chain = json.loads(row['Toolchain JSON'])
    out_dir = WORK / 'output'
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir()
    if not args.all:
        print(f'task {tid} ({row["Domain"]}): {len(chain)} gold calls, '
              f'result {row["Result"]}')
    calls_out = []
    t_task = time.time()
    for i, call in enumerate(chain, 1):
        inp = fix(call.get('arguments', {}), args, dataset, lower_names)
        reply, error, dt = await call_tool(client, call['tool'], inp, args.timeout)
        here = parsed(reply)
        calls_out.append({'step': i, 'name': call['tool'],
                          'rewritten': inp != call.get('arguments', {}),
                          'error': error,
                          # no tool in the toolbox reads a stored answer
                          'answered_from': None if error else 'computed',
                          'reply': here, 'seconds': round(dt, 2)})
        if not args.all:
            print(f'\n{i}. {call["tool"]}({short(inp, args.show_full)})')
            print(f'   {short(reply if error is None else "ERROR: " + error, args.show_full)}'
                  f'   [{dt:.1f}s]')
        if error and 'timeout' in error:
            # The server is still busy with that call, so stop this task. The late tool may
            # still write into output/ while the next task runs, and a file of this task can
            # then show up in the next task's output. A task after a timeout is not reliable.
            break
    rep = check_result(row, out_dir, dataset)
    keep = WORK / 'outputs' / f'task_{tid}'     # keep the files of this task
    if keep.exists():
        shutil.rmtree(keep)
    shutil.move(str(out_dir), str(keep))
    out_dir.mkdir()
    n_err = sum(1 for c in calls_out if c['error'])
    first = next((c for c in calls_out if c['error']), None)
    if not args.all:
        print('\nresult:', json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    else:
        print(summary_line(tid, chain, calls_out, n_err, first, rep, time.time() - t_task),
              flush=True)
    return {'task': tid, 'domain': row['Domain'], 'calls': len(chain),
            'ran': len(calls_out), 'errors': n_err,
            'first_error': None if first is None else
            {'step': first['step'], 'tool': first['name'],
             'error': first['error'][:300]},
            'result_check': rep, 'seconds': round(time.time() - t_task, 1),
            'answered_from': task_answered_from(calls_out),
            'tool_calls': calls_out}


def summary_line(tid, chain, calls_out, n_err, first, rep, seconds):
    """The one line printed for a task of a replay of several: calls, errors and what the chain
    left against the Result column."""
    if rep.get('kind') == 'check_rule':
        summary = f'rule {"passed" if rep.get("passed") else "failed"}'
    else:
        summary = (f'{rep["result"]} {"exists" if rep.get("exists") else "MISSING"}'
                   + (f', size {rep["size_here"]} vs {rep["size_reference"]}'
                      if 'size_here' in rep else '')
                   + (f', mean diff {rep["mean_abs_diff_rgb"]}'
                      if 'mean_abs_diff_rgb' in rep else ''))
    return (f'task {tid}: {len(calls_out)}/{len(chain)} calls, {n_err} errors'
            + (f' (step {first["step"]} {first["name"]}: {first["error"][:80]})' if first else '')
            + f'; {summary}; {seconds:.0f}s')


def save_results(results, args, gabench, seconds):
    """Print the totals of a replay of several tasks and save its results: a replay of all tasks
    to runs/gold_replay_<mode>.json, a replay of chosen tasks to runs/gold_replay_<mode>_part.json
    so that it does not replace the result file of all tasks."""
    errs = sum(r['errors'] for r in results)
    clean = sum(1 for r in results if r['errors'] == 0)
    print(f'\n{len(results)} tasks, {sum(r["calls"] for r in results)} calls, {errs} errors, '
          f'{clean} tasks with no error, {seconds:.0f}s')
    RUNS.mkdir(exist_ok=True)
    mode = 'literal' if args.literal else ('fixcase' if args.fix_case else 'default')
    out = RUNS / (f'gold_replay_{mode}_part.json' if args.tasks else f'gold_replay_{mode}.json')
    with open(out, 'w') as f:
        json.dump({**run_facts('on'),   # server.py does not block the internet
                   'benchmark': str(gabench / 'benchmark' / 'benchmark.csv'),
                   'literal': args.literal, 'fix_case': args.fix_case, 'tasks': len(results),
                   'errors': errs, 'tasks_without_error': clean, 'results': results},
                  f, indent=1, ensure_ascii=False, default=str)
    print('saved', out)


async def replay_all(bench, args, gabench):
    """Replay the rows of bench through one server, then save the results if several were
    replayed."""
    WORK.mkdir(exist_ok=True)
    (WORK / 'outputs').mkdir(exist_ok=True)
    dataset = gabench / 'dataset'
    lower_names = {p.name.lower(): p.name for p in dataset.iterdir()}
    transport = PythonStdioTransport(str(HERE / 'server.py'), python_cmd=sys.executable,
                                     args=['--repo', str(gabench), '--work', str(WORK)])
    results = []
    t_all = time.time()
    async with Client(transport) as client:
        for _, row in bench.iterrows():
            results.append(await replay_task(client, row, args, dataset, lower_names))
    if args.all:
        save_results(results, args, gabench, time.time() - t_all)


def main():
    """Read the arguments, choose the tasks and replay them."""
    args = parse_arguments()
    if args.tasks:
        args.all = True   # same output as --all, on the chosen tasks
    gabench = Path(args.repo).resolve()
    bench = chosen_tasks(args, gabench)
    asyncio.run(replay_all(bench, args, gabench))


if __name__ == '__main__':
    main()
