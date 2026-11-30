"""
The flaw injector: writes, for every task a kind fits, a clean copy and a flawed copy of the
task's inputs, each as a work folder for the benchmark's own server (its --work).

What a copy is. The benchmarks' servers read their inputs relative to a work folder
(adapters/<benchmark>/server.py --work). A copy is such a work folder in which every input is a
link to the released file, except the files the kind changes; those are written as separate files.
The clean copy of a task is built by the same code with nothing changed. Tools, servers and
released files are not touched.

  adapters/<benchmark>/work/copies/<name>/     the folders (not in git)
  <name>/.copy.json                            the label: task, copy (clean or flawed), kind
  flaws/copies.jsonl                           one line per copy: what was changed, checksums,
                                               and later the result of test_copies.py

Folder names say nothing about the copy: <name> is "f" and the first ten hex digits of a SHA-256
of the task id and the kind, so a path that shows up in a tool reply does not tell clean from
flawed. A run picks the copy on its command line, starts one server process on that folder and
checks the label (one process must not serve two copies: EO-Gym's tools cache band arrays per
path).

One flawed copy per task and per kind that fits it; one flaw per copy.

Usage:  python flaws/inject.py                               every task and kind that fits
        python flaws/inject.py --benchmark geoagentbench
        python flaws/inject.py --task earth_bench_v2/53 --task eo_gym/feature_id_1010

        python flaws/inject.py --tidy                        build nothing, tidy copies.jsonl

A call without --benchmark, --task and --kind also tidies copies.jsonl: a copy that the rules do
not make any more is removed with its folder, and the copies of a task that is not usable any more
are kept and marked demo_only with the reason. --tidy does only that, for example after a task is
added to flawed_as_released.json.

The released files are read through the benchmarks' work folders: start each tool server once first
(see flaws/README.md, "Running it").
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import kinds

LABEL = '.copy.json'


def copy_name(task, kind):
    """The folder name of a copy: "f" and ten hex digits that say nothing about clean or flawed."""
    return 'f' + hashlib.sha256(f'{task}|{kind}'.encode()).hexdigest()[:10]


def copy_dir(benchmark, task, kind):
    """The folder of a copy: a work folder inside the benchmark's own work folder."""
    return kinds.clean_work(benchmark) / 'copies' / copy_name(task, kind)


def link_tree(src, dst, skip):
    """dst becomes a folder of links to the entries of src. A folder that holds a file named in
    skip (paths relative to src) is made as a real folder and descended into; the skipped file
    itself gets no link."""
    dst.mkdir(parents=True, exist_ok=True)
    for entry in sorted(os.listdir(src)):
        inside = [s[len(entry) + 1:] for s in skip if s.startswith(entry + '/')]
        if entry in skip:
            continue
        if inside:
            link_tree(src / entry, dst / entry, inside)
        else:
            os.symlink((src / entry).resolve(), dst / entry)


def build(job):
    """Build one copy. job = (record, kind name or None for the clean copy, target)."""
    rec, kind, target = job
    b = rec['benchmark']
    dest = copy_dir(b, rec['id'], kind or 'clean')
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    clean = kinds.clean_work(b)
    changed = []
    if b == 'earth_bench_v2' and kind:
        prefix = 'benchmark/data/'
        link_tree(clean / prefix, dest / prefix, [p[len(prefix):] for p in target['paths']])
    elif b == 'geoagentbench' and kind:
        name = target['path'][len('dataset/'):]
        link_tree(clean / 'dataset', dest / 'dataset',
                  target.get('skip') or [name, name + '.aux.xml', name + '.ovr'])
    elif b == 'eo_gym':
        current, region_rows = kinds.eo_gym_region_rows(rec)
        removed = set(target.get('removed', [])) if kind else set()
        kept = [r for r in region_rows if r['folder_path'] not in removed]
        catalogue = dest / kinds.EO_GYM['catalogue']
        catalogue.parent.mkdir()
        with open(catalogue, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(region_rows[0].keys()))
            writer.writeheader()
            writer.writerows(kept)
        for r in kept:
            (dest / r['folder_path']).parent.mkdir(parents=True, exist_ok=True)
            os.symlink(clean / r['folder_path'], dest / r['folder_path'])
    # Earth-Bench-V2 and GeoAgentBench clean copies: an empty folder; the server links the
    # released data into it when it starts.
    if kind:
        changed = kinds.KINDS[kind]['make'](rec, target, dest)
    label = {'folder': dest.name, 'task': rec['id'], 'copy': 'flawed' if kind else 'clean',
             'kind': kind}
    with open(dest / LABEL, 'w') as f:
        json.dump(label, f)
    line = dict(label, benchmark=b, changed=changed,
                work=str(Path('adapters') / b / 'work' / 'copies' / dest.name),
                clean_answer=rec['answer']['for_judge'])
    if kind:
        line.update(requirement=kinds.KINDS[kind]['requirement'],
                    shows_in=kinds.KINDS[kind]['shows_in'], test=None, expected_behaviour=None)
    return line


def jobs_for(records, benchmark=None, tasks=None, kind=None):
    """The copies to build: for every usable task of the benchmark and tasks asked for (all when
    none is asked) that a kind fits, one clean job (kind None) and one flawed job per fitting kind.
    A job is (record, kind name or None, the kind's target or None)."""
    jobs = []
    for rec in records:
        if benchmark and rec['benchmark'] != benchmark:
            continue
        if tasks and rec['id'] not in tasks:
            continue
        if not kinds.usable(rec)[0]:
            continue
        fitting = []
        for name, k in kinds.KINDS.items():
            if k['benchmark'] == rec['benchmark'] and (kind is None or kind == name):
                target, _ = k['fit'](rec)
                if target is not None:
                    fitting.append((rec, name, target))
        if fitting:
            jobs.append((rec, None, None))
            jobs.extend(fitting)
    return jobs


def tidy(old, made, records):
    """After a call that built everything: of the lines in copies.jsonl that this call did not
    rebuild, keep those of a task that is not usable any more (marked demo_only, with the reason)
    and drop the rest with their folders. A copy of a kind that is not in kinds.KINDS any more is
    always dropped. Returns (lines to keep, number dropped)."""
    why = {r['id']: kinds.usable(r) for r in records}
    kept, dropped = [], 0
    for row in old.values():
        if row['folder'] in made:
            continue
        ok, reason = why.get(row['task'], (False, 'the task is not in tasks/tasks.jsonl'))
        still_a_kind = row.get('kind') is None or row['kind'] in kinds.KINDS
        if not ok and still_a_kind:
            kept.append(dict(row, demo_only=reason))
        else:
            shutil.rmtree(kinds.REPO / row['work'], ignore_errors=True)
            dropped += 1
    return kept, dropped


def main():
    """The command line of the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--benchmark', choices=['earth_bench_v2', 'geoagentbench', 'eo_gym'])
    parser.add_argument('--task', action='append',
                        help='a task id of tasks/tasks.jsonl; may repeat')
    parser.add_argument('--kind', choices=list(kinds.KINDS))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--tidy', action='store_true', help='build nothing; tidy copies.jsonl')
    args = parser.parse_args()

    records = kinds.records()
    jobs = jobs_for(records, args.benchmark, args.task, args.kind)
    print(f'{len(jobs)} copies {"the rules make" if args.tidy else "to build"} '
          f'({sum(1 for j in jobs if j[1])} flawed, {sum(1 for j in jobs if not j[1])} clean)',
          flush=True)
    old = {row['folder']: row for row in kinds.read_copies()}
    if args.tidy:
        if args.benchmark or args.task or args.kind:
            parser.error('--tidy looks at every copy; give it alone')
        still = {copy_name(rec['id'], kind or 'clean') for rec, kind, _ in jobs}
        lines = [row for row in old.values() if row['folder'] in still and not row.get('demo_only')]
        print(f'nothing built; {len(jobs) - len(lines)} of these copies do not exist yet')
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            lines = list(pool.map(build, jobs, chunksize=4))
    # copies.jsonl keeps the lines of the copies that this call did not rebuild
    made = {row['folder']: row for row in lines}
    for row in lines:       # a rebuilt copy with the same content keeps the result of its test
        before = old.get(row['folder'])
        if before and before.get('changed') == row['changed'] and before.get('test'):
            row['test'] = before['test']
    if args.benchmark or args.task or args.kind:
        rows = [row for row in old.values() if row['folder'] not in made] + lines
    else:
        kept, dropped = tidy(old, made, records)
        rows = kept + lines
        print(f'{dropped} earlier copies removed (the rules no longer make them); '
              f'{len(kept)} kept as demo_only')
    kinds.write_copies(rows)
    print(f'{len(lines)} copies {"kept" if args.tidy else "built"}; '
          f'{len(rows)} lines in {kinds.COPIES.relative_to(kinds.REPO)}')


if __name__ == '__main__':
    main()
