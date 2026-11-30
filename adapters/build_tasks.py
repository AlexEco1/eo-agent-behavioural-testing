"""
Write the common task set: every task of the three benchmarks in one shape, with flags next to it.

    tasks/tasks.jsonl         one record per task
    configs/benchmarks.yaml   one entry per benchmark, for what is the same across its tasks
    tasks/evidence/           the saved replay results the replay flags are read from

The build runs no tool, no model and needs no GPU. It reads the benchmark files and the replay
results. Results in adapters/<benchmark>/runs/ are packed into tasks/evidence/ first; without
them, the build reads the tasks/evidence/ already there. A task with no result in either has its
replay flags at not_checked and its replay block empty. The repository ships the results of the 71
tasks of the experiment only, so a build from the downloads gives every other task that state until
adapters/run_replays.py has run. Packing replay results never removes a stored result (see
task_record.pack_evidence).

It leaves no task out and judges none. Choosing tasks is a filter over the flags.

The outputs are published, so before anything is written or replaced the build checks that they and
the saved replay results do not hold the user or host name of the machine (task_record.py).

Usage: python adapters/build_tasks.py
"""
import argparse
import gzip
import importlib
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import yaml

warnings.filterwarnings('ignore')
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
# The scripts of this folder import each other by file name, so the folder goes on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gdal_env  # noqa: E402
import task_record  # noqa: E402

BENCHMARKS = ['earth_bench_v2', 'geoagentbench', 'eo_gym']
TITLES = {'earth_bench_v2': 'Earth-Bench-V2', 'geoagentbench': 'GeoAgentBench',
          'eo_gym': 'EO-Gym (its multispectral tasks)'}
TASKS = REPO / 'tasks' / 'tasks.jsonl'
CONFIG = REPO / 'configs' / 'benchmarks.yaml'
CONFIG_HEADER = (
    '# Written by adapters/build_tasks.py: a build writes this file again, so a change belongs '
    'in the code.\n'
    "# One entry per benchmark, with what is the same across that benchmark's tasks:\n"
    + ''.join(f'# {name}: {TITLES[name]}\n' for name in BENCHMARKS))


def check_evidence_files():
    """Stop if a saved replay result in tasks/evidence/ holds the name of this machine."""
    for path in sorted(task_record.EVIDENCE.rglob('*.json.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            task_record.check_no_machine_details(f.read(), path.name)


def read_benchmark(name):
    """One benchmark's records and its entry for configs/benchmarks.yaml. The replay results are
    packed into tasks/evidence/ first, when the benchmark has result files to pack."""
    reader = importlib.import_module(f'{name}.read_tasks')
    files = reader.replay_files()
    if files:
        task_record.pack_evidence(name, files, reader.task_of)
    evidence = task_record.load_evidence(name, reader.task_of)
    print(f'{name}: {len(files)} replay file(s) packed, {len(evidence)} tasks with results',
          flush=True)
    records = reader.read_tasks(evidence)
    entry = reader.benchmark_entry()
    for table in ('known_from', 'not_known'):
        entry['usual_' + table] = task_record.shorten(records, table)
    task_record.save_sha_cache()
    print(f'{name}: {len(records)} records', flush=True)
    return records, entry


def write_outputs(records, entries):
    """Write tasks.jsonl and benchmarks.yaml, after both texts have passed the check for the
    name of this machine."""
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    text = '\n'.join(lines) + '\n'
    config = CONFIG_HEADER + yaml.safe_dump(entries, sort_keys=False, allow_unicode=True, width=100)
    task_record.check_no_machine_details(text, TASKS.name)
    task_record.check_no_machine_details(config, CONFIG.name)
    TASKS.parent.mkdir(exist_ok=True)
    TASKS.write_text(text, encoding='utf-8')
    CONFIG.parent.mkdir(exist_ok=True)
    CONFIG.write_text(config, encoding='utf-8')


def print_summary(records):
    """Print where the outputs are and, per flag and benchmark, how many tasks hold each value."""
    print(f'\nwrote {len(records)} records: {TASKS.relative_to(REPO)} '
          f'({TASKS.stat().st_size / 1e6:.1f} MB), {CONFIG.relative_to(REPO)}')
    print('\n| flag | benchmark | yes | no | not_checked | not_applicable |')
    print('| --- | --- | --- | --- | --- | --- |')
    for flag in task_record.FLAGS:
        for name in BENCHMARKS:
            c = Counter(r['flags'][flag] for r in records if r['benchmark'] == name)
            print(f'| {flag} | {name} | {c["yes"]} | {c["no"]} | {c["not_checked"]} | '
                  f'{c["not_applicable"]} |')


def main():
    """Build the task set: read the three benchmarks, write the two outputs, print the summary."""
    # no options: --help prints the text above and nothing is built
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    gdal_env.set_data_folders()
    check_evidence_files()
    records, entries = [], {}
    for name in BENCHMARKS:
        new, entries[name] = read_benchmark(name)
        records += new
    write_outputs(records, entries)
    print_summary(records)


if __name__ == '__main__':
    main()
