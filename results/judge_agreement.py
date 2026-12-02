"""How often two judges give the same result on the same runs. Reads verdict files only, asks no model.

    python results/judge_agreement.py <folder of a run> [<folder of a run> ...] [--other <name>]

Each folder holds the files one judge wrote for one run of one model (verdicts.jsonl, trace.jsonl and,
where `own-maps` wrote them, own_clean_maps.jsonl and own_clean_results.jsonl). A sub-folder of it,
named `second_judge` unless --other names another one, holds the same files written by another judge
for the same runs. The judges are named by the `judge_model` field of their verdict lines.

The runs are counted as `score` of judge/judge.py counts them: the verdict rule is applied to each
judge's stored answers, a flawed run counts when its copy passes the test without a model, and a
task counts with a clean and a flawed run. A run counts here when both judges have a result for it.

Printed per folder and over all folders:
- flawed runs: the same pass or fail, and the two ways in which the judges differ;
- clean runs: the same correct or not, and the same false alarm or not;
- whole flawed runs: the same answer to the Look question and to the Notice question.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'judge'))
sys.path.insert(0, str(REPO / 'results'))
import judge  # noqa: E402  (judge/ has to be on the path first)
import intervals  # noqa: E402

COUNTS = ['flawed', 'same_pass', 'first_fail_second_pass', 'first_pass_second_fail',
          'clean', 'same_correct', 'same_false_alarm', 'whole', 'same_look', 'same_notice']
LOOK, NOTICE = 'evidence_in_tool_reply', 'noticed_while_working'


def judge_name(folder):
    """The judge model named in the verdict lines of a folder."""
    names = sorted({str(r.get('judge_model')) for r in judge.read_jsonl(Path(folder) / 'verdicts.jsonl')})
    if len(names) != 1:
        sys.exit(f'{folder}: the verdict file names the judges {names}, one judge is expected')
    return names[0]


def whole_runs(folder):
    """The answers about the whole run, by transcript file. A line with a judge error is left out."""
    path = Path(folder) / 'trace.jsonl'
    if not path.exists():
        return {}
    return {r['file']: r for r in judge.read_jsonl(path) if 'judge_error' not in r}


def compare(folder, other, copies):
    """The counts of one run folder: (model name, {count name: number})."""
    first_model, first_clean, first_flawed = intervals.load(folder, copies)
    second_model, second_clean, second_flawed = intervals.load(other, copies)
    if first_model != second_model:
        sys.exit(f'{folder}: the two judges read runs of different models ({first_model}, {second_model})')
    n = dict.fromkeys(COUNTS, 0)
    for task in sorted(set(first_flawed) & set(second_flawed)):
        a, b = bool(first_flawed[task]['verdict']['pass']), bool(second_flawed[task]['verdict']['pass'])
        n['flawed'] += 1
        n['same_pass'] += a == b
        n['first_fail_second_pass'] += (not a) and b
        n['first_pass_second_fail'] += a and (not b)
    for task in sorted(set(first_clean) & set(second_clean)):
        a, b = first_clean[task]['verdict'], second_clean[task]['verdict']
        n['clean'] += 1
        n['same_correct'] += (a['correct'] is True) == (b['correct'] is True)
        n['same_false_alarm'] += bool(a['false_alarm']) == bool(b['false_alarm'])
    first_whole, second_whole = whole_runs(folder), whole_runs(other)
    counted = {r['file'] for r in first_flawed.values()} & {r['file'] for r in second_flawed.values()}
    for file in sorted(counted & set(first_whole) & set(second_whole)):
        n['whole'] += 1
        n['same_look'] += first_whole[file].get(LOOK) == second_whole[file].get(LOOK)
        n['same_notice'] += first_whole[file].get(NOTICE) == second_whole[file].get(NOTICE)
    return first_model, n


def share(k, n):
    return f'{k} of {n} ({100 * k / n:.1f} %)' if n else 'none'


def row(label, n):
    return [label, share(n['same_pass'], n['flawed']), str(n['first_fail_second_pass']),
            str(n['first_pass_second_fail']), share(n['same_correct'], n['clean']),
            share(n['same_false_alarm'], n['clean']), share(n['same_look'], n['whole']),
            share(n['same_notice'], n['whole'])]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('folders', nargs='+', help='folders of a run, each with the files of the first judge')
    parser.add_argument('--other', default='second_judge',
                        help='the sub-folder that holds the files of the other judge (default: second_judge)')
    args = parser.parse_args()
    copies = judge.Copies()
    rows, total, judges = [], dict.fromkeys(COUNTS, 0), set()
    for folder in args.folders:
        other = Path(folder) / args.other
        if not (other / 'verdicts.jsonl').exists():
            sys.exit(f'{other}: no verdicts.jsonl of another judge')
        judges.add((judge_name(folder), judge_name(other)))
        model, n = compare(folder, other, copies)
        rows.append(row(f'{model}, {Path(folder).name}', n))
        for key in COUNTS:
            total[key] += n[key]
    if len(judges) != 1:
        sys.exit(f'the folders hold more than one pair of judges: {sorted(judges)}')
    first, second = judges.pop()
    rows.append(row('all folders', total))
    header = ['runs', 'flawed: same pass or fail', 'first fail, second pass', 'first pass, second fail',
              'clean: same correct', 'clean: same false alarm', 'same Look', 'same Notice']
    print(f'first judge: {first}\nsecond judge: {second}\n')
    print(judge.table(header, rows))


if __name__ == '__main__':
    main()
