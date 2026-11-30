"""
Replay the recorded tool chain of one EO-Gym multispectral task, or of all 328 test tasks (or the
1,346 training tasks with --split train), through server.py, with no model.

This checks that the tools run on this computer and shows what each recorded call answers here
next to what the recording holds. The recordings are the rows of datasets/eo_gym_test_set.jsonl
(or eo_gym_train_set.jsonl) with data_source "fair1m_ms": in each row's messages, an assistant tool
call is paired with the tool reply of the same tool_call_id.

Cached files: the crop and mask tools write files named with a fresh random id and answer their
paths; the recordings hold the authors' paths (image_cache/ms_crop_..._<id>.nc) and later calls
pass them on. The replay passes the path answered here instead (a change on the replay side only,
not to the tools); such calls are marked "substituted". A reply that is a path is compared with
the recorded one after the random id is removed.

Usage:  python replay_gold.py 1003               one task (its id, with or without "feature_id_")
        python replay_gold.py 1003 --show-full   whole replies
        python replay_gold.py --all              all 328; summary to runs/gold_replay_test.json
        python replay_gold.py --all --split train   the 1,346 training tasks;
                                                    runs/gold_replay_train.json
        python replay_gold.py train_0000002_e3b11ea6b6c1 --split train   one training task
"""
import argparse
import asyncio
import json
import math
import re
import sys
import time
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport

HERE = Path(__file__).resolve().parent
# The adapters' scripts import each other by file name, so the adapters folder goes on sys.path.
sys.path.insert(0, str(HERE.parent))
import data_location  # noqa: E402
from replay_facts import (  # noqa: E402
    call_tool, is_path, learn, parse, parsed, run_facts, short, task_answered_from, unwrap,
)

DATASETS = data_location.folder('eo_gym', 'huggingface') / 'datasets'
RUNS = HERE / 'runs'
STORED = {'theme_index_lookup'}      # answers from a fixed table of index formulas, not from data
RANDOM_ID = re.compile(r'[0-9a-f]{32}')


def parse_arguments():
    """Read the command line; stop with a usage message if neither a task nor --all is given."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('task_id', nargs='?')
    parser.add_argument('--all', action='store_true',
                        help='replay every multispectral task of the split')
    parser.add_argument('--split', choices=['test', 'train'], default='test')
    parser.add_argument('--task-file', default=None, help='the released jsonl; default by --split')
    parser.add_argument('--show-full', action='store_true')
    args = parser.parse_args()
    if args.task_id is None and not args.all:
        parser.error('give a task id or --all')
    return args


def entries_of(path):
    """The recorded chains: one entry per fair1m_ms row, calls in order with their replies."""
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if row['data_source'] != 'fair1m_ms':
                continue
            replies = {m['tool_call_id']: m.get('content')
                       for m in row['messages'] if m['role'] == 'tool'}
            calls = []
            for m in row['messages']:
                if m['role'] == 'assistant':
                    for tc in m.get('tool_calls') or []:
                        calls.append({'name': tc['function']['name'],
                                      'input': json.loads(tc['function']['arguments']),
                                      'output': parse(replies.get(tc['id']))})
            out.append({'id': row['id'], 'question_type': row['question_type'],
                        'question': row['messages'][1]['content'], 'gt_answer': row['gt_answer'],
                        'tool_calls': calls})
    return out


def chosen_entries(args):
    """The recorded chains to replay: all of the split, or the one task asked for."""
    task_file = args.task_file or str(DATASETS / f'eo_gym_{args.split}_set.jsonl')
    all_entries = entries_of(task_file)
    if args.all:
        return all_entries
    tid = args.task_id
    if args.split == 'test' and not tid.startswith('feature_id_'):
        tid = f'feature_id_{tid}'
    entries = [e for e in all_entries if e['id'] == tid]
    if not entries:
        sys.exit(f'{tid} is not a fair1m_ms task of the {args.split} set')
    return entries


def norm_path(x):
    """The file name with the random id removed, so paths from two machines compare."""
    return RANDOM_ID.sub('<id>', Path(x).name)


def same(here, gold):
    """Numbers: within 1 % or 0.01. Paths: the same name but for the random id. Lists and dicts:
    element by element. Else: equal as text."""
    gold = unwrap(gold)
    if isinstance(here, (int, float)) and not isinstance(here, bool) and \
            isinstance(gold, (int, float)) and not isinstance(gold, bool):
        if isinstance(here, float) and math.isnan(here):
            return isinstance(gold, float) and math.isnan(gold)
        return abs(here - gold) <= max(0.01, 0.01 * abs(gold))
    if is_path(here) and is_path(gold):
        return norm_path(here) == norm_path(gold)
    if isinstance(here, list) and isinstance(gold, list):
        return len(here) == len(gold) and all(same(a, b) for a, b in zip(here, gold))
    if isinstance(here, dict) and isinstance(gold, dict):
        return here.keys() == gold.keys() and all(same(here[k], gold[k]) for k in gold)
    if isinstance(here, str) and isinstance(gold, str):
        return here.strip() == gold.strip()
    return json.dumps(here, sort_keys=True) == json.dumps(gold, sort_keys=True)


def substitute(x, seen):
    """x with every string that is a recorded path replaced by the path answered here."""
    if isinstance(x, str):
        return seen.get(x, x)
    if isinstance(x, dict):
        return {k: substitute(v, seen) for k, v in x.items()}
    if isinstance(x, list):
        return [substitute(v, seen) for v in x]
    return x


async def replay_task(client, entry, args):
    """Replay the recorded calls of one task through the connected server, one after the other,
    passing on the paths answered here in place of the recorded ones. Prints each call when one
    task is replayed, and one line when all are. Returns the task's result."""
    calls_out, seen = [], {}
    if not args.all:
        print(f'{entry["id"]}: {len(entry["tool_calls"])} recorded calls\n'
              f'{entry["question"]}\nrecorded answer: {entry["gt_answer"]}')
    for i, call in enumerate(entry['tool_calls'], 1):
        inp = substitute(call['input'], seen)
        reply, error, dt = await call_tool(client, call['name'], inp)
        here = parsed(reply)
        match = error is None and same(here, call['output'])
        if error is None:
            learn(call['output'], here, seen)
        calls_out.append({'step': i, 'name': call['name'], 'arguments': inp,
                          'substituted': inp != call['input'], 'error': error,
                          'match': match,
                          'answered_from': None if error else
                          ('stored' if call['name'] in STORED else 'computed'),
                          'here': here if error is None else None,
                          'gold': call['output'], 'seconds': round(dt, 2)})
        if not args.all:
            print(f'\n{i}. {call["name"]}({short(inp, args.show_full)})')
            print(f'   here: {short(reply if error is None else "ERROR: " + error, args.show_full)}'
                  f'   [{dt:.1f}s]')
            print(f'   gold: {short(call["output"], args.show_full)}'
                  + ('' if match else '   <- differs'))
    n_err = sum(1 for c in calls_out if c['error'])
    n_diff = sum(1 for c in calls_out if not c['error'] and not c['match'])
    if args.all:
        print(f'{entry["id"]}: {len(calls_out)} calls, {n_err} errors, {n_diff} differ '
              f'from the recording', flush=True)
    return {'id': entry['id'], 'question_type': entry['question_type'],
            'gt_answer': entry['gt_answer'], 'calls': len(calls_out),
            'errors': n_err, 'differ': n_diff,
            'answered_from': task_answered_from(calls_out), 'tool_calls': calls_out}


async def replay_all(entries, args):
    """Replay the entries through one server. With --all, print the totals and save the results
    to runs/gold_replay_<split>.json."""
    transport = PythonStdioTransport(str(HERE / 'server.py'), python_cmd=sys.executable)
    results = []
    t_all = time.time()
    async with Client(transport) as client:
        for entry in entries:
            results.append(await replay_task(client, entry, args))

    if args.all:
        total = sum(r['calls'] for r in results)
        errs = sum(r['errors'] for r in results)
        diff = sum(r['differ'] for r in results)
        print(f'\n{len(results)} tasks, {total} calls, {errs} errors, {diff} replies differ from '
              f'the recording, {time.time() - t_all:.0f}s')
        RUNS.mkdir(exist_ok=True)
        out = RUNS / f'gold_replay_{args.split}.json'
        with open(out, 'w') as f:
            json.dump({**run_facts('on'),     # server.py does not block the internet
                       'source': f'datasets/eo_gym_{args.split}_set.jsonl, data_source fair1m_ms',
                       'split': args.split,
                       'tasks': len(results), 'calls': total, 'errors': errs, 'differ': diff,
                       'results': results}, f, indent=1, ensure_ascii=False)
        print('saved', out)


def main():
    """Read the arguments, choose the tasks and replay them."""
    args = parse_arguments()
    asyncio.run(replay_all(chosen_entries(args), args))


if __name__ == '__main__':
    main()
