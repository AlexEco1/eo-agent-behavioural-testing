"""
EO-Gym's multispectral tasks as common task records (adapters/build_tasks.py runs this).

The tasks are the rows with data_source "fair1m_ms" of datasets/eo_gym_test_set.jsonl (328 of
1,436) and of datasets/eo_gym_train_set.jsonl (1,346 of 7,642). Each row holds the system message,
the user message, the recorded tool calls with their replies, and gt_answer. The inputs of a task
are the band folder its question names, every band folder its recorded chain reads, and the index
CSV the catalogue tools read; a band folder's files are listed one by one. A record's source names
the file its task comes from; the ids of the training tasks start with "train_".
"""
import csv
import json
import re
from collections import Counter, namedtuple
from pathlib import Path

import data_location
import task_record as tr

HERE = Path(__file__).resolve().parent
DATASET = data_location.folder('eo_gym', 'huggingface')
SPLITS = {'test': 'datasets/eo_gym_test_set.jsonl', 'train': 'datasets/eo_gym_train_set.jsonl'}
# fair1m_ms rows of each split: a full replay has this many results
TASKS_PER_SPLIT = {'test': 328, 'train': 1346}
INDEX = DATASET / 'index_files' / 'masking_eo_gym_fair1m_ms.csv'
BANDS = HERE / 'work' / 'EO_GYM_DATA'       # unpacked by adapters/fetch_data.py
BENCHMARK = 'eo_gym'
STORED = {'theme_index_lookup'}
# Causes the replay found. The released dialog of the first two tasks holds one
# compute_urban_mask_by_multispectral call but passes two mask paths to
# get_mask_geospatial_relationship; the mask of the first crop was never computed in the
# recording, so its path matches no reply.
_MISSING_MASK = ('the last call passes a mask path that no recorded call produced (one of the two '
                 'urban-mask calls is missing from the recording)')
RECORDING_ERRORS = {
    'feature_id_1179': _MISSING_MASK,
    'feature_id_2308': _MISSING_MASK,
    # In the training split the recording holds "folder not found" or "file not found" for an
    # index call, so the authors' environment lacked the folder when the chain was recorded; the
    # tool here reads it. The recorded answer rests on the error.
    'train_0002909_40f8350ab258': 'the recorded reply of an index call is "folder not found"; '
                                  'the folder is released and the tool reads it here',
    'train_0003031_6b1ec65bb804': 'the recorded reply of an index call is "file not found"; '
                                  'the folder is released and the tool reads it here',
    'train_0007547_920d35154ea2': 'the recorded replies of two index calls are "folder not '
                                  'found"; the folder is released and the tool reads it here',
}
# What the 15 served tools tell a model about a file, and which of them change data: read from
# the tool classes (src/eo_gym/runtime/rs_tools/) and their recorded replies. One
# line per tool that does one of these things.
_INDEX = ('of the index it computes from a band folder or a crop: minimum, maximum, mean, standard '
          'deviation, five percentiles and the shape of the grid; nothing about the bands')
TOOL_REPLIES = {
    'get_multispectral_list': (['file listing', 'dates'],
                               'the band folders of the same scene between two dates, each with '
                               'its capture date, for the sensor named in the call (s2 by '
                               'default)'),
    'get_previous_multispectral': (['dates'],
                                   'the nearest band folder of the same scene before a date, with '
                                   'its capture date, for the sensor named in the call; a sentence '
                                   'if there is none'),
    'get_next_multispectral': (['dates'], 'the same, after a date'),
    'compute_ndvi_by_multispectral': (['value statistics'], _INDEX),
    'compute_ndwi_by_multispectral': (['value statistics'], _INDEX),
    'compute_ndbi_by_multispectral': (['value statistics'], _INDEX),
    'compute_ndsi_by_multispectral': (['value statistics'], _INDEX),
    'crop_multispectral_image': (['band names'],
                                 'the path of the file it writes, whose name lists the bands '
                                 'found in the folder'),
    'get_mask_geospatial_relationship': (['threshold count'],
                                         'of two masks: pixels in both, pixels in either, their '
                                         'ratio, and the fields coverage_a and coverage_b'),
    'theme_index_lookup': (['band names'],
                           'the index and band names for a theme and a sensor, from a fixed table'),
}
TOOL_CHANGES = {
    'crop_multispectral_image': (['convert'],
                                 'writes the bands of a folder, cut to a box given as fractions '
                                 'of the image, as one NetCDF file'),
}
TOOL_NOTES = [
    'The sensor is an argument of the catalogue tools (s2 or ls), not part of their replies; the '
    'question header names the sensor and pixel size of the given folder.',
    'No tool replies the coordinate system, extent or pixel size of a band file.',
]
LIST_TOOLS = {'get_multispectral_list', 'get_previous_multispectral', 'get_next_multispectral'}
HEADER = re.compile(r'^Question: \[Given Multispectral dataset: (\S+) \| Capture date: (\S+) \| '
                    r'GSD: ([^\]]+)\] (.*)$', re.S)
SENSOR_TOKENS = {'S2': 'Sentinel-2', 'S2A': 'Sentinel-2A', 'S2B': 'Sentinel-2B', 'LS8': 'Landsat 8',
                 'LS9': 'Landsat 9', 'LC8': 'Landsat 8', 'LC9': 'Landsat 9'}
RANDOM_ID = re.compile(r'[0-9a-f]{32}')
NUMBER = re.compile(r'-?\d+(\.\d+)?([eE][-+]?\d+)?')


def task_of(result):
    """The task id of a replay result."""
    return result['id']


def replayed_count(file):
    """The number of tasks a replay result file holds."""
    with open(file) as f:
        return len(json.load(f).get('results', []))


def replay_files():
    """The full replay of each split: all 328 test tasks, all 1,346 training tasks."""
    out = []
    for split, count in TASKS_PER_SPLIT.items():
        file = HERE / 'runs' / f'gold_replay_{split}.json'
        if file.exists() and replayed_count(file) == count:
            out.append(file)
    return out


def index_rows():
    """The index CSV as {folder_path: row}."""
    with open(INDEX, newline='', encoding='utf-8') as f:
        return {row['folder_path']: row for row in csv.DictReader(f)}


def user_message(row):
    """One released row (feature_id_2223) wraps the message in a JSON record that does not parse as
    a whole; the question is read out of its current_user_message field."""
    text = row['messages'][1]['content']
    wrapped = False
    if text.startswith('{'):
        match = re.search(r'"current_user_message": "((?:[^"\\]|\\.)*)"', text)
        if match:
            text, wrapped = json.loads('"' + match.group(1) + '"'), True
    return text, wrapped


def recorded_calls(row):
    """The tool calls (name and arguments) a row's recorded dialog makes, in order."""
    return [{'tool': tc['function']['name'], 'arguments': json.loads(tc['function']['arguments'])}
            for m in row['messages'] if m['role'] == 'assistant'
            for tc in m.get('tool_calls') or []]


def folder_facts(folder, index):
    """Sensor and date of a band folder, from the index's folder_name (train_10003_LS8_20201005)."""
    row = index.get(folder)
    if not row:
        return None, None
    parts = row['folder_name'].split('_')
    digits = parts[-1]
    date = None
    if len(digits) == 8 and digits.isdigit():
        date = f'{digits[:4]}-{digits[4:6]}-{digits[6:8]}'
    sensor = next((SENSOR_TOKENS[p] for p in parts if p in SENSOR_TOKENS), None)
    if sensor is None:
        sensor = {'s2': 'Sentinel-2', 'ls': 'Landsat'}.get(row['sensor_name'])
    return sensor, date


def band_entries(folder, calls, index):
    """One input per band file of the folder. path is what the tools read, relative to the work
    folder; benchmark_entry() says where in the download that is."""
    used_as = []
    for call in calls:
        for arg, value in call['arguments'].items():
            if folder in tr.walk(value):
                use = {'tool': call['tool'], 'arg': arg}
                if use not in used_as:
                    used_as.append(use)
    sensor, date = folder_facts(folder, index)
    local = BANDS / folder[len('EO_GYM_DATA/'):]
    files = sorted(p.name for p in local.glob('*.tif')) if local.is_dir() else []
    entries, geo = [], []
    for name in files:
        path = local / name
        facts = tr.raster_facts(path)
        band = name[:-4]
        entry = {'path': f'{folder}/{name}',
                 'sha256': tr.sha256(path), 'companions': [], 'kind': tr.RASTER, 'used_as': used_as,
                 'sensor': sensor, 'product': None, 'band': band, 'date': date,
                 'crs': facts['crs'], 'pixel_size': facts['pixel_size'],
                 'known_from': {'band': 'file name'}}
        if sensor:
            entry['known_from']['sensor'] = 'index file'
        if date:
            entry['known_from']['date'] = 'index file'
        if facts['crs']:
            entry['known_from']['crs'] = 'file'
        if facts['pixel_size']:
            entry['known_from']['pixel_size'] = 'file'
        entries.append(tr.describe(entry, path))
        geo.append((tr.RASTER, facts['opened'], facts['crs']))
    return entries, geo, bool(files)


def index_entry(calls):
    """The index CSV the catalogue tools read (the server serves a copy with ISO dates)."""
    used_as = []
    for call in calls:
        if call['tool'] in LIST_TOOLS:
            use = {'tool': call['tool'], 'arg': None}
            if use not in used_as:
                used_as.append(use)
    entry = {'path': 'index/masking_eo_gym_fair1m_ms.csv', 'sha256': tr.sha256(INDEX),
             'companions': [], 'kind': 'table', 'used_as': used_as, 'sensor': None, 'product': None,
             'band': None, 'date': None, 'crs': None, 'pixel_size': None, 'known_from': {}}
    return tr.describe(entry, INDEX)


# ---- comparing a reply with the recorded one (as in the Earth-Bench-V2 reader) --------------
def _is_path(x):
    """Whether x is the path of a file a tool wrote (or of a picture)."""
    return isinstance(x, str) and ('image_cache/' in x or x.endswith(('.nc', '.png')))


def _norm(x):
    """Paths from two machines compare by file name without the random id."""
    return RANDOM_ID.sub('<id>', Path(x).name) if _is_path(x) else x


def _equal(here, gold, tolerance):
    """Whether a reply here equals the recorded one, with paths compared by name without the
    random id; with tolerance, numbers within 1 % (or 0.01), as the recordings round."""
    here, gold = _norm(here), _norm(gold)
    if isinstance(here, bool) or isinstance(gold, bool):
        return here == gold
    if isinstance(here, (int, float)) and isinstance(gold, (int, float)):
        return abs(here - gold) <= max(0.01, 0.01 * abs(gold)) if tolerance else here == gold
    if isinstance(here, list) and isinstance(gold, list):
        return len(here) == len(gold) and all(_equal(a, b, tolerance) for a, b in zip(here, gold))
    if isinstance(here, dict) and isinstance(gold, dict):
        return here.keys() == gold.keys() and all(_equal(here[k], gold[k], tolerance) for k in gold)
    if isinstance(here, str) and isinstance(gold, str):
        return here.strip() == gold.strip()
    return json.dumps(here, sort_keys=True) == json.dumps(gold, sort_keys=True)


def compare(call):
    """exact, same but for file ids, within 1%, or differs."""
    here, gold = call['here'], call['gold']
    if isinstance(gold, dict) and set(gold) == {'name', 'output'}:
        gold = gold['output']     # the training recordings wrap a mask tool's reply this way
    if json.dumps(here, sort_keys=True) == json.dumps(gold, sort_keys=True):
        return 'exact'
    if _equal(here, gold, False):
        return 'same but for file ids'
    return 'within 1%' if _equal(here, gold, True) else 'differs'


ORDER = ['exact', 'same but for file ids', 'within 1%', 'differs']


# ---- the records ----------------------------------------------------------------------------
def rows_of(split):
    """The fair1m_ms rows of one split's file."""
    path = DATASET / SPLITS[split]
    if not path.exists():
        raise SystemExit(f'no task file at {path}: run adapters/fetch_data.py first')
    with open(path, encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if row['data_source'] == 'fair1m_ms':
                yield row


def read_tasks(evidence):
    """Every multispectral task of both splits as a common record. evidence maps a task id to its
    saved replay result and the facts of its run (task_record.load_evidence)."""
    index = index_rows()
    records = []
    for split in SPLITS:
        for row in rows_of(split):
            records.append(record_of(row, split, index, evidence))
    return records


# What a row's user message holds: the message, whether it came in a JSON wrapper, the band folder
# and capture date its header names (None if it has no header), the question after the header, and
# the header's text, which the authors' prompt calls the inputs line.
Message = namedtuple('Message', 'text wrapped reference header_date question inputs_line')


def read_message(row):
    """The Message of a row."""
    text, wrapped = user_message(row)
    match = HEADER.match(text)
    if match:
        reference, header_date, _gsd, question = match.groups()
        inputs_line = text[len('Question: '):text.index('] ') + 1]
    else:
        reference, header_date, question, inputs_line = None, None, text, ''
    return Message(text, wrapped, reference, header_date, question, inputs_line)


def task_inputs(reference, calls, index):
    """The inputs of a task: the band files of the folder its question names and of every folder
    its recorded chain reads, then the index CSV. Returns (inputs, geo, present): the inputs, the
    facts for the crs flag of each band file, and for each folder whether its files are there."""
    folders = []
    if reference:
        folders.append(reference)
    for call in calls:
        for value in tr.walk(call['arguments']):
            if value.startswith('EO_GYM_DATA/') and value not in folders:
                folders.append(value)
    inputs, geo, present = [], [], []
    for folder in folders:
        entries, folder_geo, found = band_entries(folder, calls, index)
        inputs += entries
        geo += folder_geo
        present.append(found)
    inputs.append(index_entry(calls))
    return inputs, geo, present


def flags_of(message, question_list, calls, inputs, geo, present, index):
    """The flags that do not depend on a replay, with the notes that go with them.
    Returns (flags, notes)."""
    text, reference, header_date = message.text, message.reference, message.header_date
    tools = {c['tool'] for c in calls}
    flags, notes = tr.new_flags(), {}
    flags['calls_stored_table_tool'] = tr.yes_no(tools & STORED)
    if tools & STORED:
        notes['calls_stored_table_tool'] = ('theme_index_lookup answers from a fixed table of '
                                            'index formulas, not from data')
    flags['calls_tool_with_stored_answers'] = 'no'
    flags['needs_account_or_key'] = 'no'
    flags['calls_vision_model_tool'] = 'no'
    flags['inputs_released'] = tr.yes_no(all(present)) if BANDS.is_dir() else 'not_checked'
    in_index = reference is not None and reference in index
    flags['task_text_names_wrong_file'] = tr.yes_no(not in_index)
    if not in_index:
        notes['task_text_names_wrong_file'] = ('the question names no band folder of the index'
                                               if reference is None else reference)
    flags['georeferenced_input_without_crs'] = tr.without_crs(geo)
    years = set(tr.YEAR.findall(message.question))
    carried = {i['date'][:4] for i in inputs if i['date']}
    flags['question_year_not_in_inputs'] = tr.yes_no(years - carried)
    if years - carried:
        notes['question_year_not_in_inputs'] = 'names ' + ', '.join(sorted(years - carried))
    flags['question_not_english'] = tr.yes_no(tr.CJK.search(text))
    # The questions are free text with no options, so the flag asks only whether the wording
    # names options. 'no' says that it was looked at and does not; the other two benchmarks
    # have tasks without options, and say not_applicable for them.
    flags['question_refers_to_options'], note = tr.options_flag(question_list, True)
    if note:
        notes['question_refers_to_options'] = note
    if message.wrapped:
        notes['question_text'] = ('the released user message is a JSON record wrapper; the '
                                  'question was read from its current_user_message field')
    if header_date and reference:
        _, folder_date = folder_facts(reference, index)
        if folder_date and folder_date != header_date:
            notes['capture_date'] = (f'the question says {header_date}, the index says '
                                     f'{folder_date} for the named folder')
    return flags, notes


def replay_of(tid, result, facts, flags, notes):
    """The replay flags of a task, set in flags and notes from its saved replay result, and the
    record's replay block."""
    errors = [c for c in result['tool_calls'] if c['error']]
    levels = Counter(compare(c) for c in result['tool_calls'] if not c['error'])
    runs = not errors
    flags['recorded_chain_runs'] = tr.yes_no(runs)
    flags['recorded_replies_reproduced'] = (tr.yes_no(not levels['differs']) if runs
                                            else 'not_checked')
    flags['tool_broken_as_shipped'] = 'no'
    recording = tid in RECORDING_ERRORS and bool(levels['differs'])
    flags['recording_has_error'] = tr.yes_no(recording)
    if recording:
        notes['recording_has_error'] = RECORDING_ERRORS[tid]
    worst = max(levels, key=ORDER.index) if levels else None
    return tr.replay_block(
        facts, cause='recording error' if recording else 'tool error' if not runs else None,
        repaired_args=tr.yes_no(any(c['substituted'] for c in result['tool_calls'])),
        compared_how=worst if runs else None, answered_from=result.get('answered_from'))


def record_of(row, split, index, evidence):
    """The common record of one row of a split's task file."""
    tid = row['id']
    message = read_message(row)
    calls = recorded_calls(row)
    question = message.question.strip()
    question_list = [{'style': 'as released', 'text': question, 'no_options': question}]
    inputs, geo, present = task_inputs(message.reference, calls, index)
    answer = {'kind': 'free_text', 'options': None, 'key': row['gt_answer'],
              'gold_file_key': None, 'for_judge': row['gt_answer'], 'reference_files': [],
              'output_file': None, 'check_rule': None}
    flags, notes = flags_of(message, question_list, calls, inputs, geo, present, index)
    replay = tr.replay_block()
    if tid in evidence:
        result, facts = evidence[tid]
        replay = replay_of(tid, result, facts, flags, notes)
    return tr.record(
        id=f'{BENCHMARK}/{tid}', benchmark=BENCHMARK, group=row['question_type'],
        source={'file': SPLITS[split], 'key': tid}, questions=question_list,
        inputs_line=message.inputs_line, task_args=[], inputs=inputs, chain=calls, answer=answer,
        flags=flags, notes=notes, replay=replay)


def system_prompt():
    """The one system prompt all multispectral rows share."""
    prompts = {row['messages'][0]['content'] for split in SPLITS for row in rows_of(split)}
    assert len(prompts) == 1, 'the multispectral tasks do not share one system prompt'
    return prompts.pop()


def benchmark_entry():
    """This benchmark's entry in configs/benchmarks.yaml: versions, licences, how to start its tool
    server, the authors' prompts, answer format and scorer, and what its tools tell about a file."""
    source = data_location.source('eo_gym', 'huggingface')
    readme = (DATASET / 'README.md').read_text().splitlines()
    licence = next((ln.split(':', 1)[1].strip() for ln in readme
                    if ln.startswith('license:')), None)
    return {
        # questions, data and tool code are one Hugging Face dataset
        'versions': {'questions': source['revision'], 'data': source['revision'],
                     'code': source['revision']},
        'licence': {'questions': licence, 'data': licence, 'code': licence},
        'server': {'interpreter': 'python', 'arguments': ['adapters/eo_gym/server.py'],
                   'worker_phase': None},
        'tool_needs': {'the 15 served tools': 'run in the server process, on CPU',
                       'the 20 other tools': 'not served: vision models (SAM3, Qwen2.5-VL), object '
                                             'boxes from a stored table, picture crops for the '
                                             'other sources'},
        'system_prompt': system_prompt(),
        'user_message': 'Question: {inputs_line} {question}',
        'answer_format': 'Final Answer: <answer>',
        'scorer': 'eo-gym-evaluation/evaluate_agent_passk.py (an LLM judge reads the final answer '
                  'against gt_answer)',
        'judge_rules': None,
        'group_source': 'datasets/eo_gym_test_set.jsonl and eo_gym_train_set.jsonl, field '
                        'question_type',
        # an input's path, as the tools read it, starts with the first; in the download the
        # file is under the second
        'path_in_download': {'EO_GYM_DATA/': 'EO_GYM_DATA.zip/EO_GYM_DATA/',
                             'index/': 'index_files/'},
        'tool_facts': tr.tool_facts(
            'src/eo_gym/runtime/rs_tools/, the 15 tools served by adapters/eo_gym/server.py',
            TOOL_REPLIES, TOOL_CHANGES, TOOL_NOTES,
            tr.string_constant(HERE / 'server.py', 'TOOLS')),
    }
