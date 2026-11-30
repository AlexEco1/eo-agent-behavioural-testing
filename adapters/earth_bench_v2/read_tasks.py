"""
Earth-Bench-V2 tasks as common task records (adapters/build_tasks.py runs this).

Questions, options, answers and recorded chains come from question.json, the group from
task_index.jsonl, the second answer from extracted_tool_calls_GT.json. The inputs of a task are
the files of its folder and any other file its recorded chain reads.
"""
import ast
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import data_location
import task_record as tr

HERE = Path(__file__).resolve().parent
DATASET = data_location.folder('earth_bench_v2', 'huggingface')
CODE = data_location.folder('earth_bench_v2', 'git')
GOLD_FILE = CODE / 'extracted_tool_calls_GT.json'
BENCHMARK = 'earth_bench_v2'

# Replay failures whose cause is the recording: the same calls sent again with the one argument
# corrected run.
RECORDING_ERRORS = {
    '40': 'steps 4 and 5 pass the text "false" for the boolean argument verbose',
    '54': 'step 3 passes the text "false" for the boolean argument verbose',
    '82': 'step 3 passes the text "false" for the boolean argument verbose',
    '187': 'step 10 reads Shanghai_residential_volume_<year>.tif, steps 2 to 9 write the name '
           'with a small s',
}
# Specific sensor names, longest first, for the input key sensor
SENSORS = ['Landsat 5', 'Landsat 7', 'Landsat 8', 'Landsat 9', 'Landsat', 'MODIS', 'ASTER', 'VIIRS',
           'Sentinel-1', 'Sentinel-2', 'Sentinel', 'CHIRPS', 'GHSL']
BAND_TOKEN = re.compile(r'(?i)(?:^|[_\- ])((?:SR_B|sur_refl_b|Reflectance_|BT_?|B|b)\d{1,2})'
                        r'(?=[_\-. ]|$)')
DATE_IN_NAME = [re.compile(r'(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)'),
                re.compile(r'(?<!\d)(\d{4})_(\d{2})_(\d{2})(?!\d)'),
                re.compile(r'(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)')]
# What the 104 served tools tell a model about a file, and which of them change data: read from
# the tool definitions (the dataset's tools/*.py). One line per tool that does one
# of these things; the other tools compute a product or work on numbers given in the call.
_PER_FILE = 'of the values of each file'
TOOL_REPLIES = {
    'get_filelist': (['file listing'], 'the file names of a folder; a date, band or sensor is '
                                       'in the reply only where a file name carries it'),
    'calc_batch_image_mean': (['value statistics'], 'mean ' + _PER_FILE),
    'calc_batch_image_std': (['value statistics'], 'standard deviation ' + _PER_FILE),
    'calc_batch_image_median': (['value statistics'], 'median ' + _PER_FILE),
    'calc_batch_image_min': (['value statistics'], 'minimum ' + _PER_FILE),
    'calc_batch_image_max': (['value statistics'], 'maximum ' + _PER_FILE),
    'calc_batch_image_sum': (['value statistics'], 'sum ' + _PER_FILE),
    'calc_batch_image_skewness': (['value statistics'], 'skewness ' + _PER_FILE),
    'calc_batch_image_kurtosis': (['value statistics'], 'kurtosis ' + _PER_FILE),
    'calc_batch_image_mean_mean': (['value statistics'], 'mean of the means of several files'),
    'calc_batch_image_mean_max': (['value statistics'], 'largest of the means of several files'),
    'calc_batch_image_mean_max_min': (['value statistics'],
                                      'mean of the means, largest maximum and smallest minimum of '
                                      'several files'),
    'get_percentile_value_from_image': (['value statistics'],
                                        'the percentile asked for, of the values of one file'),
    'identify_fire_prone_areas': (['value statistics'],
                                  'writes a map of the pixels at or above a percentile and '
                                  'replies the value of that percentile'),
    'image_division_mean': (['value statistics'],
                            'mean of the pixel-wise ratio of two files or two bands'),
    'calculate_band_mean_by_condition': (['value statistics'],
                                         'mean of one band over the pixels where another band '
                                         'passes a threshold'),
    'calc_threshold_value_mean': (['value statistics'],
                                  'mean of a second file over the pixels where a first file is '
                                  'above a threshold'),
    'calculate_mean_lst_by_ndvi': (['value statistics'],
                                   'mean of a temperature file over the pixels where the NDVI of '
                                   'a red and a near-infrared file passes a threshold'),
    'calculate_max_lst_by_ndvi': (['value statistics'], 'the same, the maximum'),
    'count_above_threshold': (['threshold count'], 'number of pixels above a threshold'),
    'calc_batch_fire_pixels': (['threshold count'],
                               'number of pixels above a threshold, per file'),
    'calc_batch_image_hotspot_percentage': (['threshold count'],
                                            'share (0 to 1) of the valid pixels above a '
                                            'threshold, per file'),
    'calculate_threshold_ratio': (['threshold count'],
                                  'percentage of pixels above a threshold, averaged over files'),
    'calculate_multi_band_threshold_ratio': (['threshold count'],
                                             'percentage of pixels that pass a threshold on '
                                             'each of several bands'),
    'count_pixels_satisfying_conditions': (['threshold count'], 'the same, as a number of pixels'),
    'calculate_intersection_percentage': (['threshold count'],
                                          'percentage of pixels that pass a threshold in each of '
                                          'two files'),
    'calc_batch_image_mean_threshold': (['threshold count'],
                                        'number or percentage of files whose mean is above or '
                                        'below a threshold'),
    'count_images_exceeding_threshold_ratio': (['threshold count'],
                                               'number of files in which the share of pixels '
                                               'beyond a value exceeds a ratio'),
    'average_ratio_exceeding_threshold': (['threshold count'],
                                          'mean of that share over the files where it exceeds '
                                          'the ratio'),
    'count_images_exceeding_mean_multiplier': (['threshold count'],
                                               'number of files whose mean is above or below a '
                                               'multiple of the mean of all files'),
    'calculate_area': (['threshold count'],
                       'number of non-zero pixels, times the squared pixel size given in the call'),
}
TOOL_CHANGES = {
    'radiometric_correction_sr': (['convert'],
                                  'writes a band multiplied by 0.0000275 with 0.2 subtracted, as '
                                  '32-bit numbers; the two constants are fixed in the tool'),
    'apply_cloud_mask': (['mask'], 'writes a band with no-data where bits 0 to 4 of a QA_PIXEL '
                                   'band are set'),
    'kelvin_to_celsius': (['convert'], 'one number given in the call, not a file'),
    'celsius_to_kelvin': (['convert'], 'one number given in the call, not a file'),
}
TOOL_NOTES = [
    'The tools that read a file through the shared reader (tool_utils.read_image) set the '
    "file's no-data value to NaN and compute over the other pixels; no reply says how many "
    'pixels were left out.',
    'No tool reads the tags of a file.',
    'calculate_batch_ndsi, modis_day_night_lst and ATI bring inputs of different sizes or grids '
    'to one grid inside their computation; the reply is the path of the product.',
]
FILE_IN_TEXT = re.compile(r'[\w\-]+\.(?:tif|tiff|png|jpg|jpeg|csv|nc)\b', re.I)
NUMBER = re.compile(r'-?\d+(\.\d+)?([eE][-+]?\d+)?')


def task_of(result):
    """The task id of a replay result."""
    return result['question_index'].replace('question', '')


def replay_files():
    """The full replay of question.json's dialogs."""
    file = HERE / 'runs' / 'gold_replay_dialogs.json'
    return [file] if file.exists() else []


def stored_table_tools():
    """The tools of the authors' code that answer through get_model_output."""
    out = set()
    for f in sorted((DATASET / 'tools').glob('*.py')):
        for node in ast.parse(f.read_text()).body:
            if isinstance(node, ast.FunctionDef) and any(
                    isinstance(n, ast.Call) and ast.unparse(n.func) == 'get_model_output'
                    for n in ast.walk(node)):
                out.add(node.name)
    return out


def recorded_calls(rec):
    """The tool calls (name and arguments) the recorded dialog of a task makes, in order."""
    calls = []
    for d in rec['dialogs']:
        if d['role'] == 'assistant':
            for tc in d.get('tool_calls') or []:
                calls.append({'tool': tc['function']['name'],
                              'arguments': tc['function']['arguments']})
    return calls


def date_from_tags(tags):
    """The acquisition date (YYYY-MM-DD) a raster's tags state, or None."""
    if tags.get('DATE_ACQUIRED'):
        return tags['DATE_ACQUIRED']
    if 'system-time_start' in tags:
        try:
            return datetime.fromtimestamp(int(tags['system-time_start']) / 1000,
                                          tz=timezone.utc).strftime('%Y-%m-%d')
        except (ValueError, OSError):
            return None
    return None


def date_from_name(name):
    """The first plausible date (1970 to 2030) in a file name, as YYYY-MM-DD, or None."""
    for rx in DATE_IN_NAME:
        for y, m, d in rx.findall(name):
            if 1970 <= int(y) <= 2030 and 1 <= int(m) <= 12 and 1 <= int(d) <= 31:
                return f'{y}-{m}-{d}'
    return None


def input_entry(rel, calls, sensor_in_question):
    """rel is relative to the dataset, such as data/question10/x.tif."""
    path = DATASET / rel
    kind = tr.kind_of(rel)
    used_as = []
    tool_path = 'benchmark/' + rel
    for call in calls:
        for arg, value in call['arguments'].items():
            if tool_path in tr.walk(value):
                use = {'tool': call['tool'], 'arg': arg}
                bands = {k: v for k, v in call['arguments'].items() if 'band' in k.lower()
                         and not any('/' in s for s in tr.walk(v))}     # band_paths and the like
                if bands:
                    use['bands'] = bands
                if use not in used_as:
                    used_as.append(use)
    entry = {'path': tool_path,
             'sha256': tr.sha256(path) if path.exists() else None, 'companions': [], 'kind': kind,
             'used_as': used_as, 'sensor': None, 'product': None, 'band': None, 'date': None,
             'crs': None, 'pixel_size': None, 'known_from': {}}
    known = entry['known_from']
    if sensor_in_question:
        entry['sensor'] = sensor_in_question
        known['sensor'] = 'question text'
    opened = False
    if kind == tr.RASTER and path.exists():
        facts = tr.raster_facts(path)
        opened, tags = facts['opened'], facts['tags']
        if tags.get('SPACECRAFT_ID'):
            entry['sensor'] = tags['SPACECRAFT_ID']
            known['sensor'] = 'tags'
        product = re.search(r'catalog/([^#]+)', tags.get('LICENSE', ''))
        if product:
            entry['product'] = product.group(1)
            known['product'] = 'tags'
        token = BAND_TOKEN.findall(path.name)
        if token:
            entry['band'] = token[0]
            known['band'] = 'file name'
        elif facts['descriptions']:
            entry['band'] = facts['descriptions'][0] if len(facts['descriptions']) == 1 \
                else facts['descriptions']
            known['band'] = 'tags'
        date = date_from_tags(tags)
        if date:
            entry['date'] = date
            known['date'] = 'tags'
        elif date_from_name(path.name):
            entry['date'] = date_from_name(path.name)
            known['date'] = 'file name'
        if facts['crs']:
            entry['crs'] = facts['crs']
            known['crs'] = 'file'
        if facts['pixel_size']:
            entry['pixel_size'] = facts['pixel_size']
            known['pixel_size'] = 'file'
    tr.describe(entry, path)
    return entry, (kind, opened, entry['crs'])


# ---- comparing a reply with the recorded one ------------------------------------------------
def _parsed(x):
    """A reply that is JSON text, read as JSON."""
    if isinstance(x, str):
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            return x
    return x


def _number(x):
    """x as a float if it is a number or text that is one (a % sign is allowed), else None."""
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str) and NUMBER.fullmatch(x.strip().rstrip('%')):
        return float(x.strip().rstrip('%'))
    return None


def _nan(x):
    """Whether x is a float NaN."""
    return isinstance(x, float) and math.isnan(x)


def _equal(here, gold, tolerance):
    """Equal up to form: a number or list recorded as text, a list in another order, NaN recorded
    as null; with tolerance, numbers within 1 % (or 0.01), as the recordings round."""
    here, gold = _parsed(here), _parsed(gold)
    if isinstance(here, list) and len(here) == 1 and not isinstance(gold, list):
        here = here[0]
    if isinstance(gold, list) and len(gold) == 1 and not isinstance(here, list):
        gold = gold[0]
    if here is None or gold is None or _nan(here):
        return (here is None or _nan(here)) and (gold is None or _nan(gold))
    a, b = _number(here), _number(gold)
    if a is not None and b is not None:
        return abs(a - b) <= max(0.01, 0.01 * abs(b)) if tolerance else a == b
    if isinstance(here, list) and isinstance(gold, list):
        if len(here) != len(gold):
            return False
        if all(_equal(x, y, tolerance) for x, y in zip(here, gold)):
            return True
        return sorted(map(str, here)) == sorted(map(str, gold))
    if isinstance(here, str) and isinstance(gold, str):
        return here.strip() == gold.strip()
    return json.dumps(here, sort_keys=True) == json.dumps(gold, sort_keys=True)


def compare(call):
    """exact, same numbers, within 1%, or differs."""
    here, gold = call['here'], call['gold']
    if json.dumps(here, sort_keys=True) == json.dumps(gold, sort_keys=True):
        return 'exact'
    if _equal(here, gold, False):
        return 'same numbers'
    return 'within 1%' if _equal(here, gold, True) else 'differs'


ORDER = ['exact', 'same numbers', 'within 1%', 'differs']


# ---- the records ----------------------------------------------------------------------------
def question_parts(rec):
    """A task's two question styles (instruction following and autonomous planning) as the common
    record's question list. Returns (by_type, question_list, data_line): the evaluation entry of
    each type, the questions, and the data line of the authors' prompt."""
    # the type label is "Instruction Following" in tasks 1-188, lower case in 189-248
    by_type = {e['type'].lower(): e for e in rec['evaluation']}
    styles = [('IF', by_type['instruction following']), ('AP', by_type['autonomous planning'])]
    question_list = [{'style': s, 'text': e['question'], 'no_options': e['question']}
                     for s, e in styles]
    data_line = next((e.get('data') for _, e in styles if e.get('data')), '')
    return by_type, question_list, data_line


def sensor_in(text):
    """The first sensor of SENSORS that the text names as a word, or None."""
    return next((s for s in SENSORS if re.search(r'(?<![\w-])' + re.escape(s) + r'(?![\w-])',
                                                 text, re.I)), None)


def task_inputs(tid, calls, sensor):
    """The inputs of a task: the files its recorded chain reads (folders are left out), then the
    other files of its folder. Returns (chain_paths, rels, pairs): the paths of the first group,
    the paths of both, and the (input, facts for the crs flag) of each path. Paths are relative
    to the dataset."""
    chain_paths = []
    for call in calls:
        for value in tr.walk(call['arguments']):
            if value.startswith('benchmark/data/') and not (DATASET / value[10:]).is_dir() \
                    and value[10:] not in chain_paths:
                chain_paths.append(value[10:])
    folder = DATASET / 'data' / f'question{tid}'
    in_folder = sorted(str(p.relative_to(DATASET)) for p in folder.rglob('*') if p.is_file())
    rels = chain_paths + [r for r in in_folder if r not in chain_paths]
    return chain_paths, rels, [input_entry(r, calls, sensor) for r in rels]


def answer_of(rec, by_type, gold_file_key):
    """The answer of a task: its options (if it has choices), the key of the instruction
    following question, the key of the authors' second file and what the judge compares with."""
    key = by_type['instruction following']['gt_answer']['whitelist']
    choices = rec.get('choices') or []
    options = {chr(ord('A') + i): c for i, c in enumerate(choices)} or None
    return {'kind': 'multiple_choice' if options else 'number', 'options': options, 'key': key,
            'gold_file_key': gold_file_key, 'for_judge': (options or {}).get(key, key),
            'reference_files': [], 'output_file': None, 'check_rule': None}


def flags_of(tid, question_list, calls, stored_tools, chain_paths, rels, pairs, has_options):
    """The flags that do not depend on a replay, with the notes that go with them.
    Returns (flags, notes)."""
    text = '\n'.join(q['text'] for q in question_list)
    tools = {c['tool'] for c in calls}
    inputs = [p[0] for p in pairs]
    flags, notes = tr.new_flags(), {}
    flags['calls_stored_table_tool'] = tr.yes_no(tools & stored_tools)
    flags['calls_tool_with_stored_answers'] = 'no'
    flags['needs_account_or_key'] = 'no'
    flags['calls_vision_model_tool'] = 'no'
    flags['inputs_released'] = tr.yes_no(all((DATASET / r).exists() for r in chain_paths))
    names = {Path(r).name for r in rels}
    wrong = sorted(set(FILE_IN_TEXT.findall(text)) - names)
    folder = DATASET / 'data' / f'question{tid}'
    flags['task_text_names_wrong_file'] = tr.yes_no(wrong or not folder.is_dir())
    if wrong:
        notes['task_text_names_wrong_file'] = ', '.join(wrong)
    flags['georeferenced_input_without_crs'] = tr.without_crs(p[1] for p in pairs)
    years = set(tr.YEAR.findall(text))
    carried = {i['date'][:4] for i in inputs if i['date']}
    flags['question_year_not_in_inputs'] = tr.yes_no(years - carried)
    if years - carried:
        notes['question_year_not_in_inputs'] = 'names ' + ', '.join(sorted(years - carried))
    flags['question_not_english'] = tr.yes_no(tr.CJK.search(text))
    flags['question_refers_to_options'], note = tr.options_flag(question_list, has_options)
    if note:
        notes['question_refers_to_options'] = note
    return flags, notes


def replay_of(tid, result, facts, flags, notes):
    """The replay flags of a task, set in flags and notes from its saved replay result, and the
    record's replay block."""
    # some tools raise an error, others answer with its text
    errors = [c for c in result['tool_calls'] if c['error']
              or str(c['here']).startswith('Error in ')]
    levels = Counter(compare(c) for c in result['tool_calls'] if c not in errors)
    runs = not errors
    flags['recorded_chain_runs'] = tr.yes_no(runs)
    flags['recorded_replies_reproduced'] = (tr.yes_no(not levels['differs']) if runs
                                            else 'not_checked')
    flags['tool_broken_as_shipped'] = 'no'
    flags['recording_has_error'] = tr.yes_no(tid in RECORDING_ERRORS and not runs)
    if tid in RECORDING_ERRORS and not runs:
        notes['recording_has_error'] = RECORDING_ERRORS[tid]
    worst = max(levels, key=ORDER.index) if levels else None
    return tr.replay_block(
        facts, cause='recording error' if tid in RECORDING_ERRORS and not runs else
        ('tool error' if not runs else None),
        repaired_args=tr.yes_no(any(c['converted'] for c in result['tool_calls'])),
        compared_how=worst if runs else None, answered_from=result.get('answered_from'))


def record_of(tid, rec, index, gold_file, stored_tools, evidence):
    """The common record of one task, from its entry in question.json."""
    calls = recorded_calls(rec)
    by_type, question_list, data_line = question_parts(rec)
    text = '\n'.join(q['text'] for q in question_list)
    chain_paths, rels, pairs = task_inputs(tid, calls, sensor_in(text))
    answer = answer_of(rec, by_type, gold_file.get(tid, {}).get('final_answer'))
    flags, notes = flags_of(tid, question_list, calls, stored_tools, chain_paths, rels, pairs,
                            bool(answer['options']))
    replay = tr.replay_block()
    if tid in evidence:
        result, facts = evidence[tid]
        replay = replay_of(tid, result, facts, flags, notes)
    return tr.record(
        id=f'{BENCHMARK}/{tid}', benchmark=BENCHMARK, group=index[tid]['modality'],
        source={'file': 'data/question.json', 'key': tid}, questions=question_list,
        inputs_line=data_line, task_args=[], inputs=[p[0] for p in pairs], chain=calls,
        answer=answer, flags=flags, notes=notes, replay=replay)


def read_tasks(evidence):
    """Every task of the benchmark as a common record. evidence maps a task id to its saved
    replay result and the facts of its run (task_record.load_evidence)."""
    if not DATASET.exists():
        raise SystemExit(f'no dataset at {DATASET}: run adapters/fetch_data.py first')
    with open(DATASET / 'question.json') as f:
        questions = json.load(f)
    with open(DATASET / 'task_index.jsonl') as f:
        index = {r['question_id']: r for r in map(json.loads, f)}
    gold_file = {}
    if GOLD_FILE.exists():
        with open(GOLD_FILE) as f:
            gold_file = {e['question_index'].replace('question', ''): e for e in json.load(f)}
    stored_tools = stored_table_tools()
    return [record_of(tid, rec, index, gold_file, stored_tools, evidence)
            for tid, rec in questions.items()]


def benchmark_entry():
    """This benchmark's entry in configs/benchmarks.yaml: versions, licences, how to start its tool
    server, the authors' prompts, answer format and scorer, and what its tools tell about a file."""
    source = data_location.source('earth_bench_v2', 'huggingface')
    code = data_location.source('earth_bench_v2', 'git')
    code_licence = (CODE / 'LICENSE').read_text().splitlines()[0].strip()
    return {
        # the tools are in the dataset; the code is the authors' scorer and second answer file
        'versions': {'questions': source['revision'], 'data': source['revision'],
                     'code': code['commit']},
        'licence': {'questions': source['licence'], 'data': source['licence'],
                    'code': code_licence},
        'server': {'interpreter': 'python', 'arguments': ['adapters/earth_bench_v2/server.py'],
                   'worker_phase': None},
        'tool_needs': {'all tools': 'run in the server process, on CPU'},
        'system_prompt': string_constant_prompt(),
        'user_message': 'Question: {question}{inputs_line}\nA.{option A}\nB.{option B}\n...',
        'answer_format': '<Answer>Your choice<Answer>',
        'scorer': 'code/Earth-Agent/evaluate/end_to_end.py',
        'judge_rules': None,
        'group_source': 'task_index.jsonl, field modality',
        # an input's path, as the tools read it, starts with the first; in the download the
        # file is under the second
        'path_in_download': {'benchmark/': 'data/'},
        'tool_facts': tr.tool_facts(
            'data/tools/*.py (Analysis, Index, Inversion, Perception, Statistics), served by '
            'adapters/earth_bench_v2/server.py',
            TOOL_REPLIES, TOOL_CHANGES, TOOL_NOTES,
            tr.function_names(sorted((DATASET / 'tools').glob('*.py')))),
    }


def string_constant_prompt():
    """The authors' system prompt, read from their runner without importing it."""
    return tr.string_constant(CODE / 'scripts' / 'langchain_gpt5.py', 'sys_prompt')
