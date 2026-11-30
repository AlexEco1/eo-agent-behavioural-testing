"""
Replay the gold trajectory of one Earth-Bench-V2 task, or of all tasks, through
server.py, with no model.

This checks that the tools run on this computer and shows what each gold call
answers here next to what the gold file recorded. The gold file is the authors'
extracted_tool_calls_GT.json (fields question_index, tool_calls[name, input, output],
final_answer).

Numbers written as strings: 17 gold calls (in 17 tasks) pass numbers as strings, for
example difference(a="290.94", b="281.97") in task 10. The tools declare numbers and
fastmcp rejects the strings before the function runs. By default this script converts
such strings to numbers before calling (a change to the replay only, not to the tools);
--literal sends the gold arguments as they are and shows the error.

Output folder: 602 gold calls pass an output path that already starts with "benchmark/out/"
and record a reply with that prefix once; 87 pass a path relative to the out folder and record
the same kind of reply. The tools prepend their --temp_dir (benchmark/out here) to whatever
they get, so the first group lands in benchmark/out/benchmark/out/... and the next gold step
cannot find the file. --fix-out-paths strips that prefix before calling (replay side only).

Two sources of gold calls: the scorer's extracted_tool_calls_GT.json (default) and the
dataset's own question.json "dialogs" (--source dialogs), which the scorer does not read.

Usage:  python replay_gold.py 10               one task, printed call by call
        python replay_gold.py 10 --show-full   whole replies
        python replay_gold.py --all            all tasks; summary to runs/gold_replay_<source>.json
"""
import argparse
import asyncio
import json
import math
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
    NUMBER, as_numbers, call_tool, parse, parsed, run_facts, short, task_answered_from,
)

# The eight tools of Perception.py that answer from model_results.csv and model_out/ through
# get_model_output. Every other tool computes its reply.
STORED = {'SM3Det', 'InstructSAM', 'ChangeOS', 'SAM2', 'RemoteSAM', 'MSCN', 'RemoteCLIP',
          'Strip_R_CNN'}
GOLD = data_location.folder('earth_bench_v2', 'git') / 'extracted_tool_calls_GT.json'
QUESTIONS = data_location.folder('earth_bench_v2', 'huggingface') / 'question.json'
RUNS = HERE / 'runs'
OUT_KEYS = ('output_path', 'output_filename', 'save_name', 'output_path_list')


def parse_arguments():
    """Read the command line; stop with a usage message if neither a task nor --all is given."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('task_id', type=int, nargs='?')
    parser.add_argument('--all', action='store_true', help='replay every task of the gold file')
    parser.add_argument('--gold', default=str(GOLD))
    parser.add_argument('--source', choices=['gold_file', 'dialogs'], default='gold_file',
                        help='gold_file = extracted_tool_calls_GT.json; dialogs = question.json')
    parser.add_argument('--questions', default=str(QUESTIONS))
    parser.add_argument('--show-full', action='store_true')
    parser.add_argument('--literal', action='store_true',
                        help='send numeric strings as strings (the gold as written)')
    parser.add_argument('--fix-out-paths', action='store_true',
                        help='strip a leading benchmark/out/ from output path arguments')
    args = parser.parse_args()
    if args.task_id is None and not args.all:
        parser.error('give a task id or --all')
    return args


def from_dialogs(questions):
    """Rebuild gold entries from question.json: each assistant tool call paired with the
    tool reply that follows it; final_answer = the last assistant text."""
    entries = []
    for tid, rec in questions.items():
        calls, pending, answer = [], [], None
        for d in rec['dialogs']:
            if d['role'] == 'assistant':
                for tc in d.get('tool_calls') or []:
                    pending.append({'name': tc['function']['name'],
                                    'input': tc['function']['arguments']})
                if d.get('content') and not d.get('tool_calls'):
                    answer = d['content']
            elif d['role'] == 'tool' and pending:
                call = pending.pop(0)
                content = d.get('content')
                call['output'] = content.get('content') if isinstance(content, dict) else content
                calls.append(call)
        entries.append({'question_index': f'question{tid}', 'tool_calls': calls,
                        'final_answer': answer})
    return entries


def chosen_entries(args):
    """The gold entries to replay: all of them, or the one task asked for."""
    if args.source == 'dialogs':
        with open(args.questions) as f:
            gold_list = from_dialogs(json.load(f))
    else:
        with open(args.gold) as f:
            gold_list = json.load(f)
    if args.all:
        return gold_list
    entries = [e for e in gold_list if e['question_index'] == f'question{args.task_id}']
    if not entries:
        sys.exit(f'task {args.task_id} is not in the gold file')
    return entries


def fix_out_paths(x):
    """benchmark/out/question1/a.tif -> question1/a.tif in output path arguments."""
    if not isinstance(x, dict):
        return x
    y = {}
    for k, v in x.items():
        if k in OUT_KEYS and isinstance(v, str) and v.startswith('benchmark/out/'):
            v = v[len('benchmark/out/'):]
        elif k in OUT_KEYS and isinstance(v, list):
            v = [p[len('benchmark/out/'):] if isinstance(p, str) and p.startswith('benchmark/out/')
                 else p for p in v]
        y[k] = v
    return y


def same(here, gold):
    """Does the reply here match the gold's recorded output? Numbers: within 1 % or 0.01
    (the gold rounds). Lists: element by element; a one-element list equals its element
    (batch tools answer lists, the gold often records the single value). A gold number
    written as text, with or without a % sign, counts as a number. Else: equal as text."""
    if isinstance(here, list) and len(here) == 1 and not isinstance(gold, list):
        here = here[0]
    if isinstance(gold, list) and len(gold) == 1 and not isinstance(here, list):
        gold = gold[0]
    if isinstance(here, str) and isinstance(gold, (int, float)):
        here = parse(here)
    if isinstance(gold, str) and NUMBER.fullmatch(gold.strip().rstrip('%')):
        gold = float(gold.strip().rstrip('%'))
    if isinstance(here, (int, float)) and isinstance(gold, (int, float)):
        if isinstance(here, float) and math.isnan(here):
            return isinstance(gold, float) and math.isnan(gold)
        return abs(here - gold) <= max(0.01, 0.01 * abs(gold))
    if isinstance(here, list) and isinstance(gold, list):
        return len(here) == len(gold) and all(same(a, b) for a, b in zip(here, gold))
    if isinstance(here, str) and isinstance(gold, str):
        return here.strip() == gold.strip()
    return json.dumps(here, sort_keys=True) == json.dumps(gold, sort_keys=True)


async def replay_task(client, entry, args):
    """Replay the gold calls of one task through the connected server, one after the other. Prints
    each call when one task is replayed, and one line when all are. Returns the task's result."""
    calls_out = []
    if not args.all:
        print(f'{entry["question_index"]}: {len(entry["tool_calls"])} gold calls, '
              f'gold answer {entry["final_answer"]}')
    for i, call in enumerate(entry['tool_calls'], 1):
        inp = call['input'] if args.literal else as_numbers(call['input'])
        if args.fix_out_paths:
            inp = fix_out_paths(inp)
        reply, error, dt = await call_tool(client, call['name'], inp)
        here = parsed(reply)
        match = (error is None) and same(here, call.get('output'))
        calls_out.append({'step': i, 'name': call['name'],
                          'converted': inp != call['input'],
                          'error': error, 'match': match,
                          'answered_from': None if error else
                          ('stored' if call['name'] in STORED else 'computed'),
                          'here': here if error is None else None,
                          'gold': call.get('output'), 'seconds': round(dt, 2)})
        if not args.all:
            print(f'\n{i}. {call["name"]}({short(inp, args.show_full)})')
            print(f'   here: {short(reply if error is None else "ERROR: " + error, args.show_full)}'
                  f'   [{dt:.1f}s]')
            print(f'   gold: {short(call.get("output"), args.show_full)}'
                  + ('' if match else '   <- differs'))
    n_err = sum(1 for c in calls_out if c['error'])
    n_diff = sum(1 for c in calls_out if not c['error'] and not c['match'])
    if args.all:
        print(f'{entry["question_index"]}: {len(calls_out)} calls, '
              f'{n_err} errors, {n_diff} differ from the gold', flush=True)
    return {'question_index': entry['question_index'],
            'final_answer': entry['final_answer'],
            'calls': len(calls_out), 'errors': n_err, 'differ': n_diff,
            'answered_from': task_answered_from(calls_out),
            'tool_calls': calls_out}


async def replay_all(entries, args):
    """Replay the entries through one server. With --all, print the totals and save the results
    to runs/gold_replay_<source>.json. Returns the results of the tasks."""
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
        print(f'\n{len(results)} tasks, {total} calls, {errs} errors, {diff} replies differ '
              f'from the gold, {time.time() - t_all:.0f}s')
        RUNS.mkdir(exist_ok=True)
        out = RUNS / f'gold_replay_{args.source}.json'
        with open(out, 'w') as f:
            json.dump({**run_facts('on'),   # server.py does not block the internet
                       'gold': str(args.gold), 'source': args.source, 'literal': args.literal,
                       'fix_out_paths': args.fix_out_paths,
                       'tasks': len(results), 'calls': total, 'errors': errs, 'differ': diff,
                       'results': results}, f, indent=1, ensure_ascii=False)
        print('saved', out)
    return results


def main():
    """Read the arguments, choose the tasks and replay them."""
    args = parse_arguments()
    entries = chosen_entries(args)
    asyncio.run(replay_all(entries, args))


if __name__ == '__main__':
    main()
