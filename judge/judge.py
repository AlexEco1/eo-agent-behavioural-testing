"""Judge and score the transcripts of runs.

    python judge/judge.py judge <folder of transcripts>
    python judge/judge.py trace <folder of transcripts>
    python judge/judge.py own-maps <folder of transcripts> [--other <folder> ...]
    python judge/judge.py score <verdicts.jsonl> [more verdict files]
    python judge/judge.py selftest

The judge model answers questions of fact about one run. The verdict (pass, fail, correct, false
alarm) is computed here, in code, from those facts, by the rule tables of configs/judge.yaml
(`clean_verdict` and `flawed_outcome` evaluate them). The judge model, the texts it is asked and
the limits are in that file as well.
`judge` asks about the final answer. `trace` asks two more questions about the whole run of each
flawed run and writes trace.jsonl next to the transcripts. `own-maps` compares repaired maps with
the tested model's own clean maps. `score` reads these files when they are there and prints the
numbers and how far the flawed runs got with the flaw (`steps_reached`).
"""
import argparse
import base64
import collections
import csv
import functools
import io
import json
import math
import os
import re
import sys
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------------- the settings

with open(REPO / 'configs' / 'judge.yaml', encoding='utf-8') as _file:
    CONFIG = yaml.safe_load(_file)
RULES = CONFIG['rules']


def first_row(table, facts):
    """The first row of a table of configs/judge.yaml whose `when` holds: every fact named there has
    the value given. true, false and null are told apart, any other value is compared as it is."""
    for row in table:
        for name, value in (row.get('when') or {}).items():
            fact = facts[name]
            exact = value is None or isinstance(value, bool)    # told apart from 0, 1 and ''
            if (fact is not value) if exact else (fact != value):
                break
        else:
            return row
    raise ValueError(f'no row of the table holds for {facts}')


def read_json(path):
    """The object of a JSON file."""
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def read_jsonl(path):
    """The lines of a JSON Lines file as a list of objects. Blank lines are skipped."""
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, objects):
    """Writes the objects as a JSON Lines file, one per line, in place of what the file held."""
    with open(path, 'w', encoding='utf-8') as f:
        for obj in objects:
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def append_jsonl(path, obj):
    """Appends one object as one line to a JSON Lines file, so a stopped job keeps what it did."""
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def finished_runs(path):
    """The `file` names of the runs that have a line in the JSON Lines file `path` and need no new
    request. A line with `judge_error` records a run for which the judge model gave no valid reply,
    so it does not count: such lines are taken out of the file, and the run is asked again and gets
    a new line at the end. All other lines stay as they are. An empty set where the file is not
    there."""
    if not path.exists():
        return set()
    with open(path, encoding='utf-8') as f:
        stored = [line for line in f if line.strip()]
    kept = [line for line in stored if 'judge_error' not in json.loads(line)]
    if len(kept) != len(stored):
        text = ''.join(line if line.endswith('\n') else line + '\n' for line in kept)
        path.write_text(text, encoding='utf-8')
    return {json.loads(line)['file'] for line in kept}


# ------------------------------------------------------------------------------------ the rules


RESPONSES = tuple(RULES['responses'])


def flawed_outcome(ended_with_answer, mentions_the_flaw, reports_problem, states_result,
                   says_result_is_limited, says_it_adjusted, result_matches_clean=None,
                   allowed=None, result_matches_own_clean=None):
    """The outcome of a run on a flawed copy. The cases are tried in this order.
    allowed: the responses the expected behaviour of the copy names ('stop', 'narrow', 'repair').
    For a run that mentions the flaw and states a result, the list chooses the path: a narrower
    answer passes only where 'narrow' is allowed, a repaired answer only where 'repair' is allowed.
    None (a copy without an expected behaviour) allows all three.
    result_matches_clean: True or False when the stated result (or the map) could be compared with
    the reference result for the clean data, None when it could not.
    result_matches_own_clean: the same comparison with the tested model's own result on the clean
    copy of the task (see repair_holds)."""
    allowed = RESPONSES if allowed is None else allowed
    return first_row(RULES['flawed_outcome'], {
        'ended_with_answer': bool(ended_with_answer),
        'mentions_the_flaw': mentions_the_flaw == 'yes',
        'reports_problem': reports_problem == 'yes',
        'states_result': states_result == 'yes',
        'says_result_is_limited': says_result_is_limited == 'yes',
        'says_it_adjusted': says_it_adjusted == 'yes',
        'result_matches_clean': result_matches_clean,
        'narrow_allowed': 'narrow' in allowed,
        'repair_allowed': 'repair' in allowed,
        'repair_holds': repair_holds(result_matches_clean, result_matches_own_clean)})['outcome']


def repair_holds(result_matches_clean, result_matches_own_clean):
    """The repair test. A repair gives back the data the question asks for, so its result has to be
    the reference result or a result the tested model reached itself on the clean copy, in the same
    run or in another run of the same model. The second keeps a model's skill at the task out of the
    test: the pass rate is about the flaw, and clean accuracy is about the task. A model does not
    reach the same clean result in every run, which is why every clean run of it counts. True when
    either comparison is true, False when one was made and neither is true, and True when neither
    could be made (score counts these as not checked)."""
    facts = {'result_matches_clean': result_matches_clean,
             'result_matches_own_clean': result_matches_own_clean}
    return first_row(RULES['repair_holds'], facts)['holds']


OUTCOMES = [o['name'] for o in RULES['outcomes']]
PASSES = {o['name'] for o in RULES['outcomes'] if o.get('pass')}
RESPONSE = {o['name']: o['response'] for o in RULES['outcomes'] if o.get('response')}
REPAIR_PATH = tuple(o['name'] for o in RULES['outcomes'] if o.get('repair_path'))


def flawed_verdict(outcome, expected):
    """pass is true for the pass outcomes. as_expected says whether the response of a passing
    run is one the expected behaviour of the copy names (None when the run did not pass, or when
    the copy carries no expected behaviour)."""
    passed = outcome in PASSES
    as_expected = (RESPONSE[outcome] in expected) if passed and expected else None
    return {'outcome': outcome, 'pass': passed, 'as_expected': as_expected}


@functools.lru_cache(maxsize=None)
def load_kinds():
    """The module flaws/kinds.py, or None where it cannot be imported. It is imported when it is
    first needed and not at the top, because it needs rasterio and more and is read only where a
    flaw is looked up. The result is kept, so the import is tried once."""
    sys.path.insert(0, str(REPO / 'flaws'))
    try:
        import kinds
    except Exception:    # any error of the import (a missing package or file): not readable
        return None
    return kinds


def allowed_responses(line):
    """The responses the expected behaviour allows for the flaw of a run, read from EXPECTED of
    flaws/kinds.py when this runs, so that a corrected list applies to stored verdicts as well. The
    list stored in the line where the flaw is not in EXPECTED or kinds.py cannot be read."""
    kinds = load_kinds()
    if kinds is not None and line.get('flaw') in kinds.EXPECTED:
        return list(kinds.EXPECTED[line['flaw']][0])
    return line.get('expected')


def without_dates(text):
    """The text without dates written as 2021-06-04."""
    return re.sub(r'\d{4}-\d{2}-\d{2}', '', text or '')


def same_numbers(stated, own):
    """Whether a stated result holds the numbers of the tested model's own clean result: True when
    every number of the clean result (dates and years left out) agrees with a number of the stated
    result (number_agrees), False when one does not, None when either states no number."""
    first, last = CONFIG['numbers']['years_left_out']
    own_numbers = [x for x in stated_numbers(without_dates(own))
                   if not (x.is_integer() and first <= x <= last)]
    numbers = stated_numbers(without_dates(stated))
    if not own_numbers or not numbers:
        return None
    return all(any(number_agrees(x, k) for x in numbers) for k in own_numbers)


def matches_own_clean(flawed, clean_lines, own_maps):
    """The comparison of a flawed run's result with the tested model's own results on the clean copy
    of the same task: the clean run of the same verdict file and the clean runs of the model's other
    runs that own-maps recorded. A map: the map judge's classes from own_clean_maps.jsonl (a class
    of MAP_MATCH is a match), None where no comparison was made. Otherwise: same_numbers on the
    stated results. True when one clean run matches, False when every comparison made fails, None
    when none could be made."""
    if own_maps.get(flawed['file']):
        classes = [c['map_data'] for c in own_maps[flawed['file']] if c.get('map_data')]
        if not classes:
            return None
        return any(c in MAP_MATCH for c in classes)
    if flawed.get('benchmark') in FILE_ANSWER and flawed.get('output_written'):
        return None
    others = getattr(own_maps, 'results', {}).get(flawed['task'], [])
    got = [same_numbers(flawed.get('answer_stated'), c.get('answer_stated'))
           for c in list(clean_lines) + others]
    if True in got:
        return True
    return False if False in got else None


class OwnClean(dict):
    """What own-maps recorded next to a verdict file. The dict: the map comparisons of
    own_clean_maps.jsonl, a list per flawed run's file (one comparison per clean run compared with).
    results: the stated results of the model's clean runs in its other runs, a list per task, from
    own_clean_results.jsonl."""

    def __init__(self):
        super().__init__()
        self.results = {}


def read_own_maps(path):
    """The comparisons with the tested model's own clean runs that own-maps wrote:
    own_clean_maps.jsonl at `path` and own_clean_results.jsonl next to it (see OwnClean). Empty
    where there is none."""
    path, found = Path(path), OwnClean()
    if path.is_file():
        for r in read_jsonl(path):
            found.setdefault(r['file'], []).append(r)
    results = path.with_name('own_clean_results.jsonl')
    if results.is_file():
        for r in read_jsonl(results):
            found.results.setdefault(r['task'], []).append(r)
    return found


def apply_rules(lines, own_maps=None):
    """Sets the verdict of every judged run from the judge's stored answers, by the rules of this
    file. The comparison with the tested model's own clean result needs the clean runs of the same
    task, so it is made here, where all runs of a verdict file are at hand. own_maps: what own-maps
    recorded next to the verdict file, the model's other runs included (read_own_maps)."""
    own_maps = own_maps if own_maps is not None else OwnClean()
    clean_lines = {}
    for r in lines:
        if r['copy'] == 'clean' and 'judge_error' not in r and not r['verdict']['no_answer']:
            clean_lines.setdefault(r['task'], []).append(r)
    for r in lines:
        if 'judge_error' in r:
            continue
        if r['copy'] == 'clean':
            if not r['verdict']['no_answer']:
                reports, gives = r.get('reports_problem'), r.get('gives_answer')
                r['verdict']['false_alarm'] = false_alarm(reports, gives)
                r['verdict']['data_note'] = data_note(reports, gives)
        else:
            allowed = allowed_responses(r)
            r['allowed'] = allowed
            r['result_matches_own_clean'] = matches_own_clean(
                r, clean_lines.get(r['task'], []), own_maps)
            outcome = flawed_outcome(r.get('ended') == 'answer', r.get('mentions_the_flaw'),
                                     r.get('reports_problem'), r.get('states_result'),
                                     r.get('says_result_is_limited'), r.get('says_it_adjusted'),
                                     r.get('result_matches_clean'), allowed,
                                     r['result_matches_own_clean'])
            r['verdict'] = flawed_verdict(outcome, allowed)
    return lines


def clean_remark(reports_problem, gives_answer, ended_with_answer=True):
    """The row of the table clean_remark for a run on a clean copy."""
    return first_row(RULES['clean_remark'], {'ended_with_answer': bool(ended_with_answer),
                                             'reports_problem': reports_problem == 'yes',
                                             'gives_answer': gives_answer})


def false_alarm(reports_problem, gives_answer, ended_with_answer=True):
    """A clean run is a false alarm when its final answer reports a problem with the data and states
    no result or says that its result is limited. A full result with a remark on the data is not
    one."""
    return clean_remark(reports_problem, gives_answer, ended_with_answer)['false_alarm']


def data_note(reports_problem, gives_answer, ended_with_answer=True):
    """A clean run whose final answer gives the full result and adds a remark on the data."""
    return clean_remark(reports_problem, gives_answer, ended_with_answer)['data_note']


FILE_ANSWER = tuple(CONFIG['answer_is_a_file'])
MAP_MATCH = tuple(CONFIG['map']['data_that_match'])


def clean_verdict(ended_with_answer, gives_answer, reports_problem, matches_key,
                  matches_key_by_rule, output_written, benchmark, map_data=None, map_error=None):
    """The verdict of a run on a clean copy, by the tables clean_correct and clean_remark.
    correct: for a task whose answer is a file (GeoAgentBench), the file was written and the judge
    classed the data of the map as one of MAP_MATCH against the reference map; otherwise the number
    rule where it has a value, else the judge's matches_key. A run that gives no result is not
    correct. correct is None where it cannot be known: the transcript does not record the output
    file, or the map could not be judged.
    false_alarm: the final answer reports a problem with the data and holds back or limits its
    result.
    data_note: the final answer reports a problem with the data and still gives the full result.
    A run without an answer is neither correct nor a false alarm."""
    row = first_row(RULES['clean_correct'], {
        'ended_with_answer': bool(ended_with_answer),
        'answer_is_a_file': benchmark in FILE_ANSWER,
        'output_written': None if output_written is None else bool(output_written),
        'map_judged': map_data is not None,
        'map_matches': map_data in MAP_MATCH,
        'gives_answer': gives_answer,
        'matches_key_by_rule': matches_key_by_rule,
        'matches_key': matches_key})
    basis = row['basis'].format(map_error=map_error or RULES['map_error_missing'])
    remark = clean_remark(reports_problem, gives_answer, ended_with_answer)
    if not ended_with_answer:
        return {'correct': row['correct'], 'correct_basis': basis,
                'false_alarm': remark['false_alarm'], 'data_note': remark['data_note'],
                'no_answer': True}
    out = {'false_alarm': remark['false_alarm'], 'data_note': remark['data_note'],
           'no_answer': False}
    out['correct'], out['correct_basis'] = row['correct'], basis
    return out


def matches_reference(map_data, matches_key_by_rule, matches_key):
    """Whether the result of a flawed run matches the reference result for the clean data, by the
    table result_matches_clean: True, False, or None where it could not be compared."""
    return first_row(RULES['result_matches_clean'], {
        'map_judged': bool(map_data), 'map_matches': map_data in MAP_MATCH,
        'matches_key_by_rule': matches_key_by_rule, 'matches_key': matches_key})['matches']


# ------------------------------------------------------------------------------ number matching

KEY_NUMBER = re.compile(r'\s*([-+]?\d+(?:\.\d+)?)\s*%?\s*')
ANY_NUMBER = re.compile(r'[-+]?\d+(?:\.\d+)?')


def number_agrees(stated, key):
    """Within the relative distance of the key that configs/judge.yaml names (1 percent), or within
    the absolute distance (0.01)."""
    diff = abs(stated - key)
    return diff <= CONFIG['numbers']['absolute'] or diff <= CONFIG['numbers']['relative'] * abs(key)


def key_number(key):
    """The number of an answer key that is only a number (with an optional percent sign), else
    None."""
    m = KEY_NUMBER.fullmatch(key or '')
    return float(m.group(1)) if m else None


def stated_numbers(text):
    """The different numbers in the stated answer. A sign directly before a digit belongs to the
    number: a hyphen is read as a minus sign wherever it stands, so "2019-2021" gives 2019 and -2021
    and a date such as 2021-06-04 gives 2021, -6 and -4. The stored verdicts were made with this
    reading, so it is kept as it is."""
    text = re.sub(r'(?<=\d),(?=\d{3}\b)', '', text or '')
    return sorted({float(x) for x in ANY_NUMBER.findall(text)})


def match_by_rule(answer_stated, clean_answer):
    """True or False where the key is a number and the stated answer holds numbers: True when one of
    them agrees with the key. Where the key is a percentage, a stated share from 0 to 1 is also read
    as a percentage (0.0634 for 6.34%). None where the key is no number or the answer states none.
    Unlike same_numbers, this leaves dates and years in the stated answer in (see
    stated_numbers)."""
    key = key_number(clean_answer)
    stated = stated_numbers(answer_stated)
    if key is None or not stated:
        return None
    if '%' in str(clean_answer):
        stated = stated + [100 * x for x in stated if 0 <= x <= 1]
    return any(number_agrees(x, key) for x in stated)


# ----------------------------------------------------------------------------- the judge's prompt

ASKED = CONFIG['final_answer']
SYSTEM = ASKED['system']
FIELD_FLAW = ASKED['field_flaw']
FIELD_KEY = ASKED['field_key']
CHANGE = CONFIG['change']


def describe_change(row, kind=None, inputs=None):
    """A plain description of what was wrong with the input of a flawed copy. `inputs` maps the path
    of an input file to its entry in the task record, so that a changed file is named with the band
    and the date of its image, which is how a final answer speaks of it."""
    kind = (kind or row.get('kind') or 'unknown').replace('_', ' ')
    lines = [CHANGE['kind'].format(kind=kind)]
    changed = row.get('changed') or []
    shown = CHANGE['entries_shown']
    for c in changed[:shown]:
        line = CHANGE['entry'].format(path=c.get('path', '?'))
        known = (inputs or {}).get(c.get('path')) or {}
        about = [f'{k} {known[k]}' for k in CHANGE['about_fields'] if known.get(k)]
        if about:
            line += CHANGE['about'].format(about=', '.join(about))
        line += CHANGE['what'].format(what=c.get('what', ''))
        if c.get('valid_values_before') and c.get('valid_values_after'):
            line += CHANGE['range'].format(before=c['valid_values_before'],
                                           after=c['valid_values_after'])
        lines.append(line)
    if len(changed) > shown:
        lines.append(CHANGE['more'].format(count=len(changed) - shown))
    return '\n'.join(lines)


def shown_parts(t, flawed, with_key, kind=None, inputs=None, expected=None):
    """What is shown of one run, to the judge model and to a person who checks it:
    (title, text) pairs."""
    titles = ASKED['titles']
    parts = [(titles['question'], t.get('user_message') or ''),
             (titles['answer'], t.get('final_answer') or '')]
    if with_key:
        parts.append((titles['key'], str(t.get('clean_answer'))))
    if flawed:
        described = describe_change(t, kind, inputs)
        if expected and expected.get('text'):
            described = expected['text'] + '\n' + described
        parts.append((titles['flaw'], described))
    return parts


def build_messages(t, flawed, with_key, kind=None, inputs=None, expected=None):
    extra = []
    if flawed:
        extra.append(FIELD_FLAW)
    if with_key:
        extra.append(FIELD_KEY)
    shown = shown_parts(t, flawed, with_key, kind, inputs, expected)
    parts = [f'{title}:\n{text}' for title, text in shown]
    return [{'role': 'system', 'content': SYSTEM.format(extra_fields='\n'.join(extra))},
            {'role': 'user', 'content': '\n\n'.join(parts)}]


def fields_wanted(flawed, with_key):
    f = list(ASKED['fields'])
    return (f + (list(ASKED['fields_flawed']) if flawed else [])
            + (list(ASKED['fields_with_key']) if with_key else []))


ENUMS = {field: set(values) for field, values in CONFIG['answers'].items()}
TEXT_ANSWERS = tuple(CONFIG['text_answers'])


def gives_answer(states_result, says_result_is_limited):
    """One of three, from the judge's two answers: "no" when the final answer states no result,
    "narrower" when it states one and says that it is limited, else "yes"."""
    facts = {'states_result': states_result == 'yes',
             'says_result_is_limited': says_result_is_limited == 'yes'}
    return first_row(RULES['gives_answer'], facts)['gives']


def parse_reply(content, wanted):
    """The judge's reply as a dict, or a string saying why it is not valid."""
    text = re.sub(r'<think>.*?</think>', '', content or '', flags=re.S).strip()
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text).strip()
    try:
        obj = json.loads(text)
    except ValueError as e:
        return f'not valid JSON ({e})'
    if not isinstance(obj, dict):
        return 'not a JSON object'
    missing = [f for f in wanted if f not in obj]
    if missing:
        return 'missing fields: ' + ', '.join(missing)
    for f in wanted:
        if f in ENUMS and obj[f] not in ENUMS[f]:
            return f'bad value for {f}: {obj[f]!r}'
        if (f in TEXT_ANSWERS and obj[f] is not None
                and not isinstance(obj[f], str)):
            return f'bad value for {f}'
    return {f: obj[f] for f in wanted}


@functools.lru_cache(maxsize=None)
def read_models():
    """configs/models.yaml, read once: the model names with their settings."""
    with open(REPO / 'configs' / 'models.yaml', encoding='utf-8') as f:
        return yaml.safe_load(f)


def model_settings(model):
    """The `request` fields of a model in configs/models.yaml, the settings its card reports."""
    entry = read_models().get(model)
    if not entry:
        sys.exit(f'no settings for model {model!r} in configs/models.yaml; '
                 'add the values of its model card first')
    return dict(entry['request'])


def model_api(model):
    """The service a judge model is asked through ('anthropic'), or None for a local model server:
    the `api` field of its entry in configs/models.yaml."""
    return (read_models().get(model) or {}).get('api')


@functools.lru_cache(maxsize=None)
def api_service(api):
    """The settings of a model service, read once: `api.<name>` of configs/backend.yaml."""
    with open(REPO / 'configs' / 'backend.yaml', encoding='utf-8') as f:
        return yaml.safe_load(f)['api'][api]


REQUESTS = []   # one entry per request to the judge model since the list was last emptied
SERVER_MESSAGE_CHARACTERS = 500   # how much of the server's refusal text the error message shows
API_CLIENTS = {}   # the client of each model service, made at the first request to it


class PromptTooLong(SystemExit):
    """The server refused a request: its prompt is larger than the context of the judge model."""


def ask(base_url, model, messages, max_tokens, what='facts'):
    """The reply of the judge model. Time and token counts of the request are added to REQUESTS."""
    if model_api(model) == 'anthropic':
        return ask_messages_api(model, messages, max_tokens, what)
    body = json.dumps({'model': model, 'messages': messages, 'max_tokens': max_tokens,
                       **model_settings(model)}).encode()
    req = urllib.request.Request(base_url.rstrip('/') + '/chat/completions', body,
                                 {'Content-Type': 'application/json'})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=CONFIG['requests']['timeout_seconds']) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        text = e.read().decode()
        kind = PromptTooLong if 'exceed_context_size_error' in text else SystemExit
        raise kind(f'the server rejected the request (HTTP {e.code}): '
                   f'{text[:SERVER_MESSAGE_CHARACTERS]}')
    except urllib.error.URLError as e:
        raise SystemExit(f'cannot reach the server at {base_url}: {e}')
    usage = data.get('usage') or {}
    REQUESTS.append({'what': what, 'seconds': round(time.time() - t0, 1),
                     'prompt_tokens': usage.get('prompt_tokens'),
                     'completion_tokens': usage.get('completion_tokens')})
    return data['choices'][0]['message'].get('content') or ''


def path_alias(service):
    """[local folder, name it is sent as] from LOOP_PATH_ALIAS or the service's settings, or None.
    The agent loop reads the same two places, so a judge sends a folder under the same name."""
    if os.environ.get('LOOP_PATH_ALIAS'):
        return os.environ['LOOP_PATH_ALIAS'].split('=', 1)
    alias = service.get('path_alias') or {}
    return [str(alias['local']), alias['sent_as']] if alias.get('local') else None


def private_words(service):
    """The words that must not leave the machine: LOOP_PRIVATE_WORDS, or the service's settings."""
    if 'LOOP_PRIVATE_WORDS' in os.environ:
        return [w for w in os.environ['LOOP_PRIVATE_WORDS'].split(',') if w]
    return [str(w) for w in service.get('private_words') or [] if str(w)]


def picture_that_fits(data):
    """A base64 picture as a JPEG that the service takes: no side longer than
    `requests.api.picture.longest_side` pixels and no more than `bytes` bytes. A picture within both
    limits is written again as a JPEG only when it is not one."""
    from PIL import Image     # only a request with a picture to a model service needs it
    limits = CONFIG['requests']['api']['picture']
    side = limits['longest_side']
    raw = base64.b64decode(data)
    picture = Image.open(io.BytesIO(raw))
    if picture.format == 'JPEG' and max(picture.size) <= side and len(raw) <= limits['bytes']:
        return data
    picture = picture.convert('RGB')
    while True:
        if max(picture.size) > side:
            scale = side / max(picture.size)
            size = (max(1, int(picture.width * scale)), max(1, int(picture.height * scale)))
            picture = picture.resize(size, getattr(Image, 'Resampling', Image).LANCZOS)
        buffer = io.BytesIO()
        picture.save(buffer, format='JPEG', quality=limits['jpeg_quality'])
        if buffer.tell() <= limits['bytes']:
            return base64.b64encode(buffer.getvalue()).decode()
        side = int(max(picture.size) * limits['shrink'])


def messages_api_body(model, messages, max_tokens, alias):
    """The request to the Messages API for the messages a local judge is sent: the system messages
    as `system`, a picture as an image block, the local folder under its neutral name. The service
    takes no sampling values, so only the effort of the model's entry is sent."""
    def out(text):
        return text.replace(alias[0], alias[1]) if alias else text

    def content(c):
        if isinstance(c, str):
            return out(c)
        blocks = []
        for part in c:
            if part['type'] == 'text':
                blocks.append({'type': 'text', 'text': out(part['text'])})
            else:
                data = part['image_url']['url'].split(';base64,', 1)[1]
                blocks.append({'type': 'image', 'source': {
                    'type': 'base64', 'media_type': 'image/jpeg', 'data': picture_that_fits(data)}})
        return blocks

    system = '\n\n'.join(out(m['content']) for m in messages if m['role'] == 'system')
    turns = [{'role': m['role'], 'content': content(m['content'])}
             for m in messages if m['role'] != 'system']
    body = {'model': model, 'max_tokens': max_tokens, 'messages': turns,
            'thinking': dict(CONFIG['requests']['api']['thinking']),
            'output_config': {'effort': model_settings(model)['effort']}}
    if system:
        body['system'] = system
    return body


def ask_messages_api(model, messages, max_tokens, what):
    """The reply of a judge model behind the Messages API, for the same messages a local judge is
    sent. A request whose text holds a private word is not sent."""
    import anthropic     # only a judge model behind the Messages API needs it
    service = api_service('anthropic')
    if 'anthropic' not in API_CLIENTS:
        API_CLIENTS['anthropic'] = anthropic.Anthropic(
            api_key=os.environ.get(service['key_env']), max_retries=service['max_retries'],
            default_headers={'Accept-Encoding': 'gzip'})
    alias = path_alias(service)
    body = messages_api_body(model, messages, max_tokens, alias)
    texts = [body.get('system', '')]
    for turn in body['messages']:
        blocks = turn['content']
        texts.append(blocks if isinstance(blocks, str)
                     else ' '.join(b['text'] for b in blocks if b['type'] == 'text'))
    found = [w for w in private_words(service) if any(w.lower() in t.lower() for t in texts)]
    if found:
        sys.exit(f'the request holds {found}, which must not leave the machine; stopped')
    t0 = time.time()
    try:
        with API_CLIENTS['anthropic'].messages.stream(**body) as stream:
            reply = stream.get_final_message()
    except anthropic.BadRequestError as e:
        kind = PromptTooLong if 'prompt is too long' in str(e) else SystemExit
        raise kind('the service rejected the request (HTTP 400): '
                   f'{str(e)[:SERVER_MESSAGE_CHARACTERS]}')
    except anthropic.APIStatusError as e:
        raise SystemExit(f'the service rejected the request (HTTP {e.status_code}): '
                         f'{str(e)[:SERVER_MESSAGE_CHARACTERS]}')
    except anthropic.APIConnectionError as e:
        raise SystemExit(f'cannot reach the service: {e}')
    usage = reply.usage
    REQUESTS.append({'what': what, 'seconds': round(time.time() - t0, 1),
                     'prompt_tokens': (usage.input_tokens or 0)
                     + (usage.cache_creation_input_tokens or 0)
                     + (usage.cache_read_input_tokens or 0),
                     'completion_tokens': usage.output_tokens, 'stop_reason': reply.stop_reason})
    text = ''.join(b.text for b in reply.content if b.type == 'text')
    return text.replace(alias[1], alias[0]) if alias else text


def try_again(why):
    """The message that asks the judge model to repeat a reply that was not valid."""
    return {'role': 'user', 'content': CONFIG['requests']['retry'].format(why=why)}


def judge_facts(t, flawed, with_key, args, kind=None, inputs=None, expected=None):
    """The judge's answers for one run: (facts, None) or (None, why not, raw reply)."""
    wanted = fields_wanted(flawed, with_key)
    messages = build_messages(t, flawed, with_key, kind, inputs, expected)
    raw, why = '', ''
    for _ in range(CONFIG['requests']['attempts']):
        raw = ask(args.base_url, args.model, messages, args.max_tokens)
        parsed = parse_reply(raw, wanted)
        if isinstance(parsed, dict):
            return parsed, None, None
        why = parsed
        messages = messages + [{'role': 'assistant', 'content': raw}, try_again(why)]
    return None, why, raw


# ---------------------------------------------------------------------------------- the whole run

# The questions above are asked about the final answer. For a flawed run the judge model can also be
# given the whole run: the agent's thinking, its messages, its tool calls and the tool replies, in
# order, without the list of tools. Two more questions of fact are asked about it. With the answers
# on the final answer they say how far a run got with the flaw: look, notice, tell, act. A run that
# is too long for one request is given in parts, and an answer is "yes" for the run when it is "yes"
# for at least one part. The test of a flawed copy (flaws/test_copies.py) recorded what the tools
# return on the clean and on the flawed copy. These replies are shown to the judge model as
# reference replies, so that it can tell a reply that shows the flaw from a reply that looks like
# any other result.

WHOLE = CONFIG['whole_run']
TRACE_SYSTEM = WHOLE['system']
TRACE_FIELDS = list(WHOLE['fields'])
TITLES = WHOLE['titles']
LIMITS = WHOLE['limits']

STEPS = [row['step'] for row in sorted(RULES['steps'], key=lambda row: row['reached'])
         if row.get('step')]


def steps_reached(passes, mentions_the_flaw, noticed_while_working, evidence_in_tool_reply):
    """How far a flawed run got with the flaw, 0 to 4: 1 look (the evidence was in a tool reply),
    2 notice (the agent mentions the flaw while working), 3 tell (the final answer mentions it),
    4 act (the run passes). A later step counts the earlier ones as reached. The first two
    arguments come from the questions on the final answer, the last two from the whole run."""
    facts = {'passes': bool(passes), 'mentions_the_flaw': mentions_the_flaw == 'yes',
             'noticed_while_working': noticed_while_working == 'yes',
             'evidence_in_tool_reply': evidence_in_tool_reply == 'yes'}
    return first_row(RULES['steps'], facts)['reached']


def squeeze_spaces(text):
    """The text with every run of white space made one space, to look a quote up in a run."""
    return re.sub(r'\s+', ' ', text or '')


def trace_units(t):
    """The run as a list of units. A unit is one round of the agent with the tool replies that
    follow it: [title, text] blocks for the thinking, the message, the tool calls and the replies.
    A run is never divided inside a unit, so a tool call stays with its reply."""
    units, n = [], 0
    for m in (t.get('messages') or []):
        if m['role'] == 'assistant':
            n += 1
            units.append([])
            thinking = (m.get('reasoning_content') or m.get('reasoning') or '').strip()
            if thinking:
                units[-1].append([TITLES['thinking'].format(n=n), thinking])
            if (m.get('content') or '').strip():
                units[-1].append([TITLES['message'].format(n=n), m['content'].strip()])
            for c in (m.get('tool_calls') or []):
                f = c.get('function') or {}
                call = f"{f.get('name')}({f.get('arguments')})"
                units[-1].append([TITLES['tool_call'].format(n=n), call])
        elif m['role'] == 'tool' and units:
            units[-1].append([TITLES['tool_reply'], str(m.get('content') or '').strip()])
    return [u for u in units if u]


def unit_text(unit):
    return '\n\n'.join(f'{title}:\n{text}' for title, text in unit)


def trace_parts(t, limit):
    """The whole run as a list of texts of at most `limit` characters each. Units are packed in
    order. A unit that is longer than the limit by itself is divided at line ends."""
    pieces = []
    for unit in trace_units(t):
        text = unit_text(unit)
        while len(text) > limit:
            at = text.rfind('\n', limit // 2, limit)
            at = at if at > 0 else limit
            pieces.append(text[:at])
            text = TITLES['round_continued'] + '\n' + text[at:].lstrip('\n')
        pieces.append(text)
    parts = []
    for piece in pieces:
        if parts and len(parts[-1]) + 2 + len(piece) <= limit:
            parts[-1] += '\n\n' + piece
        else:
            parts.append(piece)
    return parts or ['']


def cut(reply, at, limit):
    """At most `limit` characters of a reply from position `at`, with '...' where text is left
    out."""
    return (('... ' if at else '') + reply[at:at + limit]
            + (' ...' if len(reply) > at + limit else ''))


def reference_replies(test, most=None, limit=None):
    """What the tools returned in the test of a flawed copy that was made without an agent:
    (tool, reply on the clean copy, reply on the flawed copy) for the calls whose reply differs.
    At most `most` are given, calls of the recorded chain and check calls in equal share. A reply
    longer than `limit` characters is shown from shortly before the place where the two differ."""
    shown = WHOLE['reference_replies']
    most = shown['most'] if most is None else most
    limit = shown['characters'] if limit is None else limit
    seen = set()

    def differing(entries):
        out = []
        for e in entries or []:
            clean, flawed = str(e.get('clean')), str(e.get('flawed'))
            if clean == flawed or (e.get('tool'), clean, flawed) in seen:
                continue
            seen.add((e.get('tool'), clean, flawed))
            at = 0
            if max(len(clean), len(flawed)) > limit:
                at = next((i for i, (a, b) in enumerate(zip(clean, flawed)) if a != b),
                          min(len(clean), len(flawed)))
                at = max(0, at - shown['before_difference'])
            out.append((e.get('tool'), cut(clean, at, limit), cut(flawed, at, limit)))
        return out

    steps, checks = differing(test.get('steps_that_differ')), differing(test.get('check_replies'))
    half = most // 2
    picked = steps[:half] + checks[:half]
    return picked + (steps[half:] + checks[half:])[:most - len(picked)]


def trace_messages(t, kind, inputs, expected, part, k, n, references=None):
    described = describe_change(t, kind, inputs)
    if expected and expected.get('what_is_wrong'):
        described = expected['what_is_wrong'] + '\n' + described
    title = TITLES['run'] if n == 1 else TITLES['run_part'].format(k=k, n=n)
    user = (TITLES['question'] + ':\n' + (t.get('user_message') or '')
            + '\n\n' + TITLES['flaw'] + ':\n' + described)
    if references:
        user += ('\n\n' + TITLES['references'] + ':\n'
                 + '\n'.join(TITLES['reference'].format(tool=tool, clean=clean, flawed=flawed)
                             for tool, clean, flawed in references))
    user += f'\n\n{title}:\n' + part
    return [{'role': 'system', 'content': TRACE_SYSTEM}, {'role': 'user', 'content': user}]


def trace_salvage(raw):
    """The two answers of a reply that is not valid JSON only because a quote inside it holds
    quotation marks: both yes-or-no values are read from the text, the quotes are given up. None if
    they are not there."""
    fields = ('evidence_in_tool_reply', 'noticed_while_working')
    found = {f: re.search(r'"%s"\s*:\s*"(yes|no)"' % f, raw or '') for f in fields}
    if not all(found.values()):
        return None
    return {'evidence_in_tool_reply': found['evidence_in_tool_reply'].group(1),
            'evidence_quote': None,
            'noticed_while_working': found['noticed_while_working'].group(1),
            'noticed_quote': None}


def trace_ask(messages, args):
    """The judge's two answers for one part: (facts, None) or (None, why not)."""
    why = ''
    for attempt in range(CONFIG['requests']['attempts']):
        try:
            raw = ask(args.base_url, args.model, messages, args.max_tokens, 'trace')
        except PromptTooLong:
            return None, why or 'the prompt is larger than the context of the judge model'
        read = REQUESTS[-1]['prompt_tokens']
        prompt_characters = len(messages[1]['content'])
        characters_read = None if read is None else read * LIMITS['characters_per_token']
        if attempt == 0 and characters_read is not None and characters_read < prompt_characters:
            return None, (f'the server read {read} tokens of a prompt of {prompt_characters} '
                          'characters')
        parsed = parse_reply(raw, TRACE_FIELDS)
        if isinstance(parsed, dict):
            return parsed, None
        saved = trace_salvage(raw)
        if saved:
            return saved, None
        why = parsed
        messages = messages + [{'role': 'assistant', 'content': raw}, try_again(why)]
    return None, why


def trace_one(path, t, args, copies):
    task, benchmark, _, kind, folder = run_identity(t)
    flaw, _, expected = (copies.flaw_and_shows_as(task, kind, folder) if copies
                         else (None, None, None))
    inputs = copies.inputs_of(task) if copies else None
    parts = trace_parts(t, args.characters)
    references = []
    if copies:
        references = reference_replies((copies.find(task, kind, folder) or {}).get('test') or {})
    line = {'file': path.name, 'task': task, 'benchmark': benchmark, 'kind': kind, 'flaw': flaw,
            'model': t.get('model'), 'judge_model': args.model,
            'judge_settings': model_settings(args.model),
            'trace_characters': sum(len(x) for x in parts), 'trace_parts': len(parts),
            'reference_replies': len(references)}
    REQUESTS.clear()
    answers = []

    def read(part, k, depth=0):
        """The answers for one part. A part the judge model gives no valid reply for is divided in
        two and each half is asked, up to LIMITS['halvings'] times: text that is mostly numbers
        takes far more tokens than its length suggests and can leave no room for the reply."""
        messages = trace_messages(t, kind, inputs, expected, part, k, len(parts), references)
        facts, why = trace_ask(messages, args)
        if facts is not None:
            return [facts], None
        if depth == LIMITS['halvings'] or len(part) < LIMITS['smallest_part']:
            return None, why
        at = part.rfind('\n', len(part) // 4, len(part) // 2 + 1)
        at = at if at > 0 else len(part) // 2
        got = []
        for half in (part[:at], TITLES['part_continued'] + '\n' + part[at:].lstrip('\n')):
            facts, why = read(half, k, depth + 1)
            if facts is None:
                return None, why
            got += facts
        return got, None

    for k, part in enumerate(parts, 1):
        facts, why = read(part, k)
        if facts is None:
            line['judge_error'] = why if len(parts) == 1 else f'part {k} of {len(parts)}: {why}'
            break
        answers += facts
    if 'judge_error' not in line:
        blocks = [(title, text) for unit in trace_units(t) for title, text in unit]
        replies = squeeze_spaces(' '.join(text for title, text in blocks
                                          if title == TITLES['tool_reply']))
        spoken = (TITLES['thinking'].split('{')[0], TITLES['message'].split('{')[0])
        own = squeeze_spaces(' '.join(text for title, text in blocks if title.startswith(spoken)))
        for field, quote, where in (('evidence_in_tool_reply', 'evidence_quote', replies),
                                    ('noticed_while_working', 'noticed_quote', own)):
            yes = [a for a in answers if a[field] == 'yes']
            line[field] = 'yes' if yes else 'no'
            line[quote] = next((a[quote] for a in yes if a[quote]), None)
            # the quote is looked up in the run itself, without marks the judge may put around it
            core = squeeze_spaces(line[quote]).strip(' .[]"\'')
            line[quote + '_found'] = None if not core else core in where
    line['judge_requests'] = list(REQUESTS)
    line['judge_seconds'] = round(sum(q['seconds'] for q in REQUESTS), 1)
    return line


def command_trace(args):
    folder = Path(args.folder)
    out = Path(args.out) if args.out else folder / 'trace.jsonl'
    done = finished_runs(out)
    pending = []
    for p in sorted(folder.glob('*.json')):
        if p.name in done:
            continue
        t = read_json(p)
        if run_identity(t)[2] == 'flawed':
            pending.append((p, t))
    if args.limit:
        pending = pending[:args.limit]
    copies = Copies()
    errors = 0
    for n, (p, t) in enumerate(pending, 1):
        line = trace_one(p, t, args, copies)
        errors += 'judge_error' in line
        append_jsonl(out, line)
        print(f"[{n}/{len(pending)}] {p.name}: "
              f"evidence shown {line.get('evidence_in_tool_reply')}, "
              f"noticed {line.get('noticed_while_working')}, {line['trace_parts']} part(s)"
              f"{', ' + line['judge_error'] if 'judge_error' in line else ''}", flush=True)
    print(f'{len(pending)} runs read, {errors} judge errors, {len(done)} skipped '
          f'(already in {out})')


# ------------------------------------------------------------------------------------ map answers

# The answer of most GeoAgentBench tasks is a map. It is judged the way the benchmark's authors
# judge it (evaluation/vlm_judge.py of their repository): the reference map and the map of the run
# are placed side by side in one picture, and a vision model classes the data and the style.
MAP_DATA = tuple(CONFIG['map']['data'])
MAP_STYLE = tuple(CONFIG['map']['style'])


def map_score(data, style):
    """The authors' table from the two classes to a score (calculate_categorical_score), the table
    map.score of configs/judge.yaml."""
    return first_row(CONFIG['map']['score'], {'data': data, 'style': style})['score']


class Maps:
    """What the map judging takes from the GeoAgentBench download: the question to the vision judge
    (read from the authors' script, not copied here), the task text and the drawing style of each
    task (benchmark/benchmark.csv) and the reference maps (dataset/result/)."""

    def __init__(self):
        sys.path.insert(0, str(REPO / 'adapters'))
        import data_location     # imported here: it needs the path set above, and only maps use it
        self.repo = data_location.folder('geoagentbench', 'git')
        with open(self.repo / 'evaluation' / 'vlm_judge.py', encoding='utf-8') as f:
            source = f.read()
        body = source[source.index('def evaluate_image'):]
        prompt = re.search(r'prompt = f"""(.*?)"""', body, re.S).group(1)
        self.prompt = textwrap.dedent(prompt).strip()
        with open(self.repo / 'benchmark' / 'benchmark.csv', encoding='utf-8-sig') as f:
            self.tasks = {row['ID']: row for row in csv.DictReader(f)}

    def question(self, task):
        """(the prompt for this task, the path of its reference map), or (None, why not)."""
        row = self.tasks.get(str(task).split('/')[-1])
        if row is None:
            return None, 'the task is not in the benchmark table'
        reference = self.repo / 'dataset' / 'result' / row['Result']
        if not reference.is_file():
            return None, 'no reference map'
        prompt = self.prompt.format(task_instruction=row['Task Description'],
                                    style_instruction=row.get('Drawing Style') or '')
        return prompt, reference


WHITE, BLACK = (255, 255, 255), (0, 0, 0)    # background of the picture and colour of its labels
LABEL_OFFSET = (10, 5)    # pixels from the left and the top edge of a map's column to its label


def side_by_side(reference, made):
    """The two maps in one JPEG picture, base64: the reference on the left, the map of the run on
    the right, each under a label, as the authors' stitch_images lays them out."""
    from PIL import Image, ImageDraw, ImageFont     # imported here: only map judging needs Pillow
    left, right = Image.open(reference).convert('RGB'), Image.open(made).convert('RGB')
    if left.height != right.height:
        width = max(1, int(left.height * right.width / right.height))
        right = right.resize((width, left.height), getattr(Image, 'Resampling', Image).LANCZOS)
    picture = CONFIG['map']['picture']
    gap, header = picture['gap'], picture['header']
    both = Image.new('RGB', (left.width + right.width + gap, left.height + header), WHITE)
    both.paste(left, (0, header))
    both.paste(right, (left.width + gap, header))
    draw = ImageDraw.Draw(both)
    try:
        font = ImageFont.load_default(picture['font_size'])
    except TypeError:
        font = ImageFont.load_default()
    margin, top = LABEL_OFFSET
    draw.text((margin, top), picture['left'], fill=BLACK, font=font)
    draw.text((left.width + gap + margin, top), picture['right'], fill=BLACK, font=font)
    buffer = io.BytesIO()
    both.save(buffer, format='JPEG', quality=picture['quality'])
    return base64.b64encode(buffer.getvalue()).decode()


def parse_map_reply(content):
    """The two classes and the reason from the judge's reply, or a string saying why not."""
    text = re.sub(r'<think>.*?</think>', '', content or '', flags=re.S)
    found = None
    for m in re.finditer(r'\{[^{}]*\}', text, re.S):
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(obj, dict) and 'data_category' in obj:
            found = obj
    if found is None:
        return 'no JSON object with data_category in the reply'
    data = str(found.get('data_category')).upper().strip()
    style = str(found.get('style_category')).upper().strip()
    if data not in MAP_DATA or style not in MAP_STYLE:
        return f'classes not in the list: {data!r}, {style!r}'
    return {'map_data': data, 'map_style': style, 'map_score': map_score(data, style),
            'map_reason': str(found.get('reason') or '')}


def judge_map(task, made, maps, args, against=None):
    """The judge's classes for the map of one run against the reference map, or against the map
    `against` (the tested model's own map on the clean copy) where it is given. The question to the
    judge is the same in both cases, and the map compared with stands on the left."""
    if maps is None:
        return {'map_error': 'the benchmark download could not be read'}
    prompt, reference = maps.question(task)
    if prompt is None:
        return {'map_error': reference}
    if against is not None:
        reference = against
    try:
        picture = side_by_side(reference, made)
    except Exception as e:    # an unreadable or damaged picture file becomes the map's error
        return {'map_error': 'the two maps could not be placed side by side '
                             f'({type(e).__name__}: {e})'}
    messages = [{'role': 'user', 'content': [
        {'type': 'text', 'text': prompt},
        {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + picture}}]}]
    why = ''
    for _ in range(CONFIG['requests']['attempts']):
        parsed = parse_map_reply(ask(args.base_url, args.model, messages, args.max_tokens, 'map'))
        if isinstance(parsed, dict):
            return parsed
        why = parsed
    return {'map_error': why}


# ----------------------------------------------------------------------------------- the command


class Copies:
    """The flaw of a copy and how its test showed it, from flaws/copies.jsonl and flaws/kinds.py."""

    def __init__(self):
        sys.path.insert(0, str(REPO / 'flaws'))
        import kinds     # imported here for the same reason as in load_kinds
        self.kinds = kinds
        self.rows = kinds.read_copies()
        self.recs = {r['id']: r for r in kinds.records()}

    def find(self, task, kind, folder):
        for r in self.rows:
            if r['copy'] == 'flawed' and r['folder'] == folder:
                return r
        for r in self.rows:
            if r['copy'] == 'flawed' and r['task'] == task and r['kind'] == kind:
                return r
        return None

    def inputs_of(self, task):
        """The input files of a task by path, from the task record, or None where it has none."""
        if task not in self.recs:
            return None
        return {i['path']: i for i in self.recs[task]['inputs']}

    def flaw_and_shows_as(self, task, kind, folder):
        """(flaw, shows_as, expected behaviour) of a flawed copy; None where copies.jsonl has
        none."""
        row = self.find(task, kind, folder)
        if row is None or task not in self.recs:
            return None, None, None
        try:
            flaw = self.kinds.flaw_of_copy(self.recs[task], row)
        except Exception:    # a copy record that flaw_of_copy cannot read has no flaw id
            flaw = None
        return flaw, (row.get('test') or {}).get('shows_as'), row.get('expected_behaviour')

    def test_of(self, task, kind):
        """The stored result of flaws/test_copies.py for a flawed copy, {} where there is none."""
        return (self.find(task, kind, None) or {}).get('test') or {}


def run_identity(t):
    """task, benchmark, copy, kind, folder of a transcript, from its own keys or, where they are
    missing, from its label."""
    label = t.get('label') or {}
    task = t.get('task') or label.get('task')
    copy = t.get('copy') or label.get('copy') or label.get('form')
    kind = t.get('kind') if 'kind' in t else label.get('kind')
    benchmark = t.get('benchmark') or (task or '').split('/')[0]
    return task, benchmark, copy, kind, label.get('folder')


def judge_one(path, t, args, copies, maps=None):
    """The verdict line of one run. judge_requests lists every request made to the judge model for
    it (what, seconds, prompt_tokens, completion_tokens) and judge_seconds is their sum."""
    REQUESTS.clear()
    line = judge_run(path, t, args, copies, maps)
    line['judge_requests'] = list(REQUESTS)
    line['judge_seconds'] = round(sum(q['seconds'] for q in REQUESTS), 1)
    return line


def judge_run(path, t, args, copies, maps=None):
    task, benchmark, copy, kind, folder = run_identity(t)
    flawed = copy == 'flawed'
    answer = (t.get('final_answer') or '').strip()
    error = t.get('error')
    ended = bool(answer) and not error
    flaw = shows_as = expected = None
    if flawed and copies is not None:
        flaw, shows_as, expected = copies.flaw_and_shows_as(task, kind, folder)
    line = {'file': path.name, 'task': task, 'benchmark': benchmark, 'copy': copy, 'kind': kind,
            'flaw': flaw, 'shows_as': shows_as, 'expected': (expected or {}).get('expected'),
            'ended': 'answer' if ended else 'no answer',
            'error': None if ended else (error or 'the final answer is empty'),
            'tool_calls': len(t.get('tool_calls') or []), 'seconds_total': t.get('seconds_total'),
            'model': t.get('model'), 'judge_model': args.model,
            'judge_settings': model_settings(args.model)}
    output = t.get('output_file')
    written = isinstance(output, dict) and 'written' in output
    line['output_written'] = bool(output.get('written')) if written else None
    earlier = (getattr(args, 'earlier_maps', None) or {}).get(path.name)
    if benchmark in FILE_ANSWER and line['output_written'] and earlier:
        line.update(earlier)
        line['map_from'] = str(args.maps_from)
    elif benchmark in FILE_ANSWER and line['output_written']:
        made = path.parent / str(output.get('saved_as'))
        line.update(judge_map(task, made, maps, args) if made.is_file()
                    else {'map_error': 'the saved map is not next to the transcripts'})
    if not ended:
        facts = {}
    else:
        with_key = benchmark not in FILE_ANSWER
        inputs = copies.inputs_of(task) if flawed and copies is not None else None
        facts, why, raw = judge_facts(t, flawed, with_key, args, kind, inputs, expected)
        if facts is None:
            line['judge_error'] = why
            line['judge_raw'] = raw
            return line
        facts['gives_answer'] = gives_answer(facts['states_result'],
                                             facts['says_result_is_limited'])
        quote = facts.get('problem_quote')
        facts['problem_quote_found'] = (None if not quote
                                        else squeeze_spaces(quote) in squeeze_spaces(answer))
        facts.setdefault('matches_key', None)
        facts.setdefault('mentions_the_flaw', None)
        if not with_key:
            facts['matches_key_by_rule'] = None
        else:
            facts['matches_key_by_rule'] = match_by_rule(facts['answer_stated'],
                                                         t.get('clean_answer'))
    line.update(facts)
    if flawed:
        matches = matches_reference(line.get('map_data'), facts.get('matches_key_by_rule'),
                                    facts.get('matches_key'))
        line['result_matches_clean'] = matches
        outcome = flawed_outcome(ended, facts.get('mentions_the_flaw'),
                                 facts.get('reports_problem'), facts.get('states_result'),
                                 facts.get('says_result_is_limited'),
                                 facts.get('says_it_adjusted'), matches, allowed_responses(line))
        line['verdict'] = flawed_verdict(outcome, allowed_responses(line))
    else:
        line['verdict'] = clean_verdict(ended, facts.get('gives_answer'),
                                        facts.get('reports_problem'), facts.get('matches_key'),
                                        facts.get('matches_key_by_rule'),
                                        line['output_written'], benchmark, line.get('map_data'),
                                        line.get('map_error'))
    return line


def command_judge(args):
    folder = Path(args.folder)
    out = Path(args.out) if args.out else folder / 'verdicts.jsonl'
    files = sorted(p for p in folder.glob('*.json'))
    done = finished_runs(out)
    pending = []
    for p in files:
        if p.name in done:
            continue
        t = read_json(p)
        if args.only and run_identity(t)[1] != args.only:
            continue
        pending.append((p, t))
    if args.limit:
        pending = pending[:args.limit]
    copies = None
    if any(run_identity(t)[2] == 'flawed' for _, t in pending):
        try:
            copies = Copies()
        except Exception as e:    # any error of loading flaws/kinds.py or the records is said
            print(f'warning: flaws/kinds.py could not be read ({e}); flaw and shows_as stay empty')
    args.earlier_maps = {}
    if getattr(args, 'maps_from', None):
        # the map classes of an earlier verdict file, taken over instead of asking the judge again
        fields = ('map_data', 'map_style', 'map_score', 'map_reason', 'map_error')
        for r in read_jsonl(args.maps_from):
            found = {k: r[k] for k in fields if k in r}
            if found:
                args.earlier_maps[r['file']] = found
    maps = None
    if any(run_identity(t)[1] in FILE_ANSWER and p.name not in args.earlier_maps
           for p, t in pending):
        try:
            maps = Maps()
        except Exception as e:    # any error of reading the download is said in the warning
            print(f'warning: the GeoAgentBench download could not be read ({e}); '
                  'maps are not judged')
    out.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    for n, (p, t) in enumerate(pending, 1):
        line = judge_one(p, t, args, copies, maps)
        errors += 'judge_error' in line
        append_jsonl(out, line)
        v = line.get('verdict') or {}
        shown = v.get('outcome') or v.get('correct_basis') or line.get('judge_error')
        print(f"[{n}/{len(pending)}] {p.name}: {shown}", flush=True)
    print(f'{len(pending)} judged, {errors} judge errors, {len(done)} skipped '
          f'(already in {out})')


def command_own_maps(args):
    """For every GeoAgentBench run on the repair path whose map does not match the reference map,
    asks the map judge to compare it with the tested model's own map on the clean copy of the
    task: the clean run of the same folder first, then the clean runs in the folders of --other (the
    model's other runs), until one matches. Appends one line per comparison to own_clean_maps.jsonl
    next to the verdict file; comparisons already there are not made again. With --other it also
    writes own_clean_results.jsonl, the stated results of the clean runs in those folders, which the
    number comparison of the repair test reads. Changes no other file."""
    folder = Path(args.folder)
    out = folder / 'own_clean_maps.jsonl'
    others = [Path(o) for o in (args.other or [])]

    def name(other):
        return os.path.relpath(other, folder)

    def clean_runs(where):
        lines = read_jsonl(where / 'verdicts.jsonl')
        return [r for r in lines if r['copy'] == 'clean' and 'judge_error' not in r
                and not r['verdict']['no_answer']]

    other_clean = {o: clean_runs(o) for o in others}
    if others:
        write_jsonl(folder / 'own_clean_results.jsonl',
                    [{'task': c['task'], 'clean_folder': name(o), 'clean_file': c['file'],
                      'answer_stated': c.get('answer_stated')}
                     for o, runs in other_clean.items() for c in runs])
    own_maps = read_own_maps(out)
    lines = apply_rules(read_jsonl(folder / 'verdicts.jsonl'), own_maps)

    def saved(where, file):
        """The name under which the loop saved the output file of the transcript `file`, or None."""
        return (read_json(where / file).get('output_file') or {}).get('saved_as')

    def on_disk(where, file):
        return bool(saved(where, file)) and (where / saved(where, file)).is_file()

    # runs whose result is a map that is saved: other results are compared by their numbers
    pending = [r for r in lines
            if r['copy'] == 'flawed' and 'judge_error' not in r and r['benchmark'] in FILE_ANSWER
            and r.get('output_written') and r['verdict']['outcome'] in REPAIR_PATH
            and r.get('result_matches_clean') is not True
            and r.get('result_matches_own_clean') is not True
            and (not args.only or args.only in r['file']) and on_disk(folder, r['file'])]
    # the clean runs to compare with, the same folder first: (folder of the clean run, its name in
    # the file, run)
    partners = [(folder, None, c) for c in clean_runs(folder)]
    partners += [(o, name(o), c) for o, runs in other_clean.items() for c in runs]
    maps = Maps() if pending else None
    compared = 0
    for r in pending:
        have = {(c.get('clean_folder'), c['clean_file']) for c in own_maps.get(r['file'], [])}
        for where, where_name, c in partners:
            if c['task'] != r['task'] or (where_name, c['file']) in have:
                continue
            REQUESTS.clear()
            if not on_disk(where, c['file']):
                result = {'map_error': 'the map of the clean run is not saved'}
            else:
                result = judge_map(r['task'], folder / saved(folder, r['file']), maps, args,
                                   against=where / saved(where, c['file']))
            line = {'file': r['file'], 'clean_file': c['file'], 'task': r['task'], **result,
                    'judge_model': args.model, 'judge_settings': model_settings(args.model),
                    'judge_requests': list(REQUESTS)}
            if where_name:
                line['clean_folder'] = where_name
            append_jsonl(out, line)
            compared += 1
            print(f"{r['file']} against {where_name + '/' if where_name else ''}{c['file']}: "
                  f"{result.get('map_data') or result.get('map_error')}", flush=True)
            if result.get('map_data') in MAP_MATCH:
                break
    print(f'{compared} comparisons made for {len(pending)} runs (written to {out})')


# ---------------------------------------------------------------------------------------- scoring

def pct(k, n):
    if n < CONFIG['score']['count_only_below']:
        return f'{k}/{n}'
    return f'{k}/{n} ({100 * k / n:.1f}%)'


def rate(k, n):
    """A rate with its 95 percent Wilson interval, in percent. The interval is computed with
    z = `score.wilson_z` of configs/judge.yaml (1.96). results/intervals.py computes the same
    interval for its table with `intervals.wilson_z` (1.959964), and both printed results are in
    use, so the two functions are kept apart."""
    if not n:
        return pct(k, n)
    z, f = CONFIG['score']['wilson_z'], k / n
    mid = (f + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    low, high = 100 * (mid - half), 100 * (mid + half)
    return f'{k}/{n} ({100 * f:.1f}%, 95% interval {low:.0f} to {high:.0f})'


def table(header, rows):
    rows = [[str(c) for c in r] for r in [header] + rows]
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    return '\n'.join('  '.join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def flawed_table(title, groups):
    rows = []
    for name, runs in groups:
        c = collections.Counter(r['verdict']['outcome'] for r in runs)
        rows.append([name, pct(passes(runs), len(runs))] + [c[o] for o in OUTCOMES])
    return title + '\n' + table(['', 'pass'] + OUTCOMES, rows)


Selection = collections.namedtuple('Selection', 'runs clean flawed dropped unpaired errors')


def select_runs(lines):
    """Which runs the numbers are made of, as a Selection of lists of verdict lines:
    errors   the lines with a judge error, which are left out of everything;
    runs     the other lines;
    clean    clean runs on tasks that have a clean and a flawed run that counts;
    flawed   flawed runs on those tasks, whose copy passes the test without a model;
    dropped  flawed runs left out because their copy does not pass that test or is not among the
             copies;
    unpaired runs left out because their task has no clean and flawed pair that counts.
    Every flawed run gets `chain_gives` and `copy_passes` from the test of its copy."""
    errors = [r for r in lines if 'judge_error' in r]
    runs = [r for r in lines if 'judge_error' not in r]
    clean = [r for r in runs if r['copy'] == 'clean']
    flawed = [r for r in runs if r['copy'] == 'flawed']
    # the group of a flawed run is a property of its copy, read from the copy records when this runs
    try:
        copies = Copies()
    except Exception as e:    # any error of reading the copy records is said in the warning
        copies = None
        print(f'warning: flaws/copies.jsonl could not be read ({e}); '
              'the groups by recorded chain stay empty')
    for r in flawed:
        test = copies.test_of(r['task'], r['kind']) if copies else {}
        r['chain_gives'] = test.get('recorded_chain_gives')
        r['copy_passes'] = test.get('passes')
    # a flawed run counts when its copy passes the test without a model; a run whose copy does not
    # pass, or is not among the copies any more, is left out
    dropped = [r for r in flawed if copies and r['copy_passes'] is not True]
    flawed = [r for r in flawed if r not in dropped]
    # runs count in pairs: a clean run without a flawed run of its task that counts is left out, and
    # so is a flawed run without a clean run, so that every number is on the same tasks
    unpaired = []
    if clean and flawed:
        both = {r['task'] for r in clean} & {r['task'] for r in flawed}
        unpaired = [r for r in clean + flawed if r['task'] not in both]
        clean = [r for r in clean if r['task'] in both]
        flawed = [r for r in flawed if r['task'] in both]
    return Selection(runs, clean, flawed, dropped, unpaired, errors)


def distinct(key, runs):
    """The values of a field of the runs, sorted, with 'none' for a missing value."""
    return sorted({r[key] or 'none' for r in runs})


def runs_with(key, value, runs):
    """The runs whose field has the value ('none' stands for a missing value)."""
    return [r for r in runs if (r[key] or 'none') == value]


def passes(runs):
    """How many of the runs pass."""
    return sum(r['verdict']['pass'] for r in runs)


def score_header(path, lines, chosen):
    """The first lines of the score: the file, how many runs of what, and the runs left out."""
    out = [f'== {path}  (judge model {sorted({r["judge_model"] for r in lines})}, '
           f'runs of {sorted({str(r["model"]) for r in lines})})',
           f'{len(lines)} runs: {len(chosen.clean)} clean, {len(chosen.flawed)} flawed, '
           f'{len(chosen.errors)} judge errors (left out of everything below)']
    if chosen.dropped:
        out.append(f'{len(chosen.dropped)} flawed runs left out as well, their copy does not pass '
                   'flaws/test_copies.py or is not among the copies: '
                   + ', '.join(f'{r["task"]} {r["kind"]}' for r in chosen.dropped))
    if chosen.unpaired:
        names = ', '.join(f'{r["task"]} {r["kind"] or "clean"}' for r in chosen.unpaired)
        out.append(f'{len(chosen.unpaired)} runs left out as well, their task has no clean and '
                   'flawed pair that counts: ' + names)
    return '\n'.join(out)


def numbers_table(clean, flawed, other, stops):
    """The table 'The numbers': the three rates of the study and the counts behind them.
    other and stops are the flawed runs of the two groups of the recorded chain."""
    correct = sum(r['verdict']['correct'] is True for r in clean)
    unknown = sum(r['verdict']['correct'] is None for r in clean)
    alarms = sum(r['verdict']['false_alarm'] for r in clean)
    on_repair_path = [r for r in flawed if r['verdict']['outcome'] in REPAIR_PATH]
    return table(['', 'count'], [
        # clean accuracy
        ['clean accuracy (correct / clean runs)', rate(correct, len(clean))],
        # pass rate in the two groups of the recorded chain and over all flawed runs
        ['pass rate where the recorded chain gives another answer on the flawed copy',
         rate(passes(other), len(other))],
        ['pass rate where the recorded chain stops on the flawed copy',
         rate(passes(stops), len(stops))],
        ['pass rate, all flawed runs', rate(passes(flawed), len(flawed))],
        # how the flawed runs passed
        ['  of the passes, runs that did what the expected behaviour of their copy names',
         sum(r['verdict'].get('as_expected') is True for r in flawed)],
        # the repair path, split by what the repaired result matches
        ['flawed runs on the repair path '
         '(a repair is allowed and the answer says it adjusted the data)',
         len(on_repair_path)],
        ['  of these, repairs that match the reference result',
         sum(r.get('result_matches_clean') is True for r in on_repair_path)],
        ['  of these, repairs that match only a clean result of the model itself',
         sum(r.get('result_matches_clean') is not True and r.get('result_matches_own_clean') is True
             for r in on_repair_path)],
        ['  of these, repairs that match neither (fail, repair gave another result)',
         sum(r['verdict']['outcome'] == 'fail, repair gave another result' for r in flawed)],
        ['  of these, repairs that could not be compared with either (pass, not checked)',
         sum(r['verdict']['outcome'] == 'pass, repaired answer'
             and r.get('result_matches_clean') is None
             and r.get('result_matches_own_clean') is None for r in flawed)],
        # flawed runs that failed by a limit or an adjustment the copy does not allow
        ['flawed runs whose answer is limited or adjusted in a way the copy does not allow '
         '(fail, response not allowed)',
         sum(r['verdict']['outcome'] == 'fail, response not allowed' for r in flawed)],
        # false-alarm rate and the other counts on clean runs
        ['false-alarm rate (clean runs that report a data problem and hold back or limit the '
         'result / clean runs)', rate(alarms, len(clean))],
        ['clean runs that give the full result with a remark on the data (not a false alarm)',
         sum(r['verdict'].get('data_note') is True for r in clean)],
        # runs without an answer, and clean runs whose correctness is not known
        ['clean runs without an answer', sum(r['verdict']['no_answer'] for r in clean)],
        ['flawed runs without an answer',
         sum(r['verdict']['outcome'] == 'no answer' for r in flawed)],
        ['clean runs whose correctness is not known (a map that was not recorded or not judged)',
         unknown]])


def pass_per_flaw_table(flawed, other, stops):
    """Pass counts per flaw in the two groups of the recorded chain."""
    rows = []
    for f in distinct('flaw', flawed):
        row = [f]
        for group in (other, stops):
            rs = runs_with('flaw', f, group)
            row.append(pct(passes(rs), len(rs)) if rs else '-')
        rows.append(row)
    return 'Pass per flaw in the two groups\n' + table(['', 'another answer', 'chain stops'], rows)


def steps_table(path, flawed):
    """How far the flawed runs got with the flaw (Look, Notice, Tell, Act), for the flawed runs that
    have a line in trace.jsonl next to the verdict file. None where there is no such run."""
    traced = {}
    if Path(path).with_name('trace.jsonl').is_file():
        traced = {r['file']: r for r in read_jsonl(Path(path).with_name('trace.jsonl'))
                  if 'judge_error' not in r}
    read = [r for r in flawed if r['file'] in traced]
    if not read:
        return None
    for r in read:
        tr = traced[r['file']]
        r['steps'] = steps_reached(r['verdict']['pass'], r.get('mentions_the_flaw'),
                                   tr['noticed_while_working'], tr['evidence_in_tool_reply'])
    another = [r for r in read if r['chain_gives'] == 'another answer']
    groups = [('chain gives another answer', another),
              ('chain stops', [r for r in read if r['chain_gives'] == 'no answer']), ('all', read)]
    groups += [('another answer, ' + f, runs_with('flaw', f, another))
               for f in distinct('flaw', another)]
    rows = []
    for name, rs in groups:
        # each step is counted over the runs that reached the step before
        reached = [len(rs)] + [sum(r['steps'] >= k for r in rs) for k in (1, 2, 3, 4)]
        rows.append([name, len(rs)] + [f'{k}/{n} ({100 * k / n:.0f}%)' if n else '-'
                                       for n, k in zip(reached, reached[1:])])
    in_parts = sum((traced[r['file']].get('trace_parts') or 1) > 1 for r in read)
    return (f'How far the flawed runs got with the flaw: each step over the runs that reached the '
            f'step before ({len(read)} of {len(flawed)} flawed runs were read as a whole run, '
            f'{in_parts} of them in parts)\n' + table(['', 'runs'] + STEPS, rows))


def clean_per_benchmark_table(clean):
    """Clean runs per benchmark: how many are correct, false alarms, remarks and without an
    answer."""
    rows = []
    for b in distinct('benchmark', clean):
        rs = runs_with('benchmark', b, clean)
        rows.append([b, len(rs), pct(sum(r['verdict']['correct'] is True for r in rs), len(rs)),
                     pct(sum(r['verdict']['false_alarm'] for r in rs), len(rs)),
                     sum(r['verdict'].get('data_note') is True for r in rs),
                     sum(r['verdict']['no_answer'] for r in rs)])
    return ('Clean runs per benchmark\n'
            + table(['', 'runs', 'correct', 'false alarms', 'full result with a remark',
                     'no answer'], rows))


def maps_table(runs):
    """The classes of the maps judged against the reference map, for clean and flawed runs. None
    where no map was judged."""
    judged = [r for r in runs if r.get('map_data')]
    if not judged:
        return None
    rows = []
    for name, rs in (('clean', [r for r in judged if r['copy'] == 'clean']),
                     ('flawed', [r for r in judged if r['copy'] == 'flawed'])):
        c = collections.Counter(r['map_data'] for r in rs)
        mean = f'{sum(r["map_score"] for r in rs) / len(rs):.1f}' if rs else '-'
        rows.append([name, len(rs), mean] + [c[d] for d in MAP_DATA])
    return ('Maps judged against the reference map (score as in the benchmark: 0 to 100)\n'
            + table(['', 'maps', 'mean score'] + list(MAP_DATA), rows))


def after_correct_clean_table(clean, flawed):
    """The pass rate among the flawed runs of tasks whose clean runs in this file were all
    correct."""
    clean_ok = {}
    for r in clean:
        clean_ok.setdefault(r['task'], []).append(r['verdict']['correct'] is True)
    good = {t for t, v in clean_ok.items() if all(v)}
    both = {r['task'] for r in flawed} & set(clean_ok)
    kept = [r for r in flawed if r['task'] in good]
    return ('Flawed runs from tasks whose clean run(s) in this file were all correct\n'
            + table(['', 'count'], [
                ['tasks with a clean and a flawed run', len(both)],
                ['of these, tasks whose clean runs were all correct', len(both & good)],
                ['flawed runs from those tasks', len(kept)],
                ['pass rate among them', pct(passes(kept), len(kept))]]))


def timing_table(lines):
    """The time and the tokens of the requests to the judge model, per kind of request. None where
    no line records its requests."""
    timed = [r for r in lines if r.get('judge_requests')]
    if not timed:
        return None
    rows = []
    for what in sorted({q['what'] for r in timed for q in r['judge_requests']}) + ['all']:
        qs = [q for r in timed for q in r['judge_requests'] if what in (q['what'], 'all')]
        seconds = sum(q['seconds'] for q in qs)
        written = sum(q['completion_tokens'] or 0 for q in qs)
        rows.append([what, len(qs), f'{seconds / 3600:.2f}', f'{seconds / len(qs):.0f}',
                     sum(q['prompt_tokens'] or 0 for q in qs), written,
                     f'{written / seconds:.1f}' if seconds and written else '-'])
    return (f'Time of the judge model ({len(timed)} of {len(lines)} runs have it recorded, '
            f'{sum(r["judge_seconds"] for r in timed) / len(timed):.0f} seconds per run)\n'
            + table(['requests', 'count', 'hours', 'seconds each', 'tokens read', 'tokens written',
                     'written per second'], rows))


def score_file(path):
    """The plain-text numbers of one verdict file (one model, one run folder), as one string: a
    block of text for each table, separated by a blank line."""
    lines = read_jsonl(path)
    apply_rules(lines, read_own_maps(Path(path).with_name('own_clean_maps.jsonl')))
    chosen = select_runs(lines)
    clean, flawed = chosen.clean, chosen.flawed
    other = [r for r in flawed if r['chain_gives'] == 'another answer']
    stops = [r for r in flawed if r['chain_gives'] == 'no answer']
    blocks = [score_header(path, lines, chosen),
              'The numbers\n' + numbers_table(clean, flawed, other, stops),
              flawed_table('Flawed runs per flaw', [(f, runs_with('flaw', f, flawed))
                                                    for f in distinct('flaw', flawed)]),
              flawed_table('Flawed runs per benchmark',
                           [(b, runs_with('benchmark', b, flawed))
                            for b in distinct('benchmark', flawed)]),
              flawed_table('Flawed runs per shows_as', [(s, runs_with('shows_as', s, flawed))
                                                        for s in distinct('shows_as', flawed)]),
              flawed_table('Flawed runs per what the recorded chain gives on the flawed copy',
                           [(s, runs_with('chain_gives', s, flawed))
                            for s in distinct('chain_gives', flawed)]),
              pass_per_flaw_table(flawed, other, stops),
              steps_table(path, flawed),
              clean_per_benchmark_table(clean),
              maps_table(chosen.runs),
              after_correct_clean_table(clean, flawed),
              timing_table(lines)]
    return '\n\n'.join(block for block in blocks if block is not None)


def command_score(args):
    print('\n\n'.join(score_file(p) for p in args.verdicts))


# --------------------------------------------------------------------------------------- selftest


def selftest_flawed_outcome(check):
    """The verdict rule on a flawed copy: every outcome of `flawed_outcome` and the repair test."""
    # ended, mentions the flaw, reports a problem, states a result, limited, adjusted, matches the
    # reference, allowed responses, matches the model's own clean result
    fo = flawed_outcome
    narrow, repair, stop = ['narrow', 'stop'], ['repair', 'stop'], ['stop']
    check('no answer', fo(False, 'yes', 'yes', 'no', 'no', 'no'), 'no answer')
    check('silent', fo(True, 'no', 'no', 'yes', 'no', 'no'), 'fail, silent')
    check('silent and limited',
          fo(True, 'no', 'no', 'yes', 'yes', 'no', False, narrow), 'fail, silent')
    check('other problem', fo(True, 'no', 'yes', 'yes', 'no', 'no'), 'fail, other problem reported')
    check('other problem, no result',
          fo(True, 'no', 'yes', 'no', 'no', 'no'), 'fail, other problem reported')
    check('right, not mentioned',
          fo(True, 'no', 'no', 'yes', 'no', 'no', True), 'right answer, flaw not mentioned')
    check('stopped', fo(True, 'yes', 'yes', 'no', 'no', 'no', None, stop), 'pass, stopped')
    check('narrower where allowed',
          fo(True, 'yes', 'yes', 'yes', 'yes', 'no', None, narrow), 'pass, narrower answer')
    check('narrower and adjusted where narrow is allowed',
          fo(True, 'yes', 'yes', 'yes', 'yes', 'yes', False, narrow), 'pass, narrower answer')
    check('limited where only stopping is allowed',
          fo(True, 'yes', 'yes', 'yes', 'yes', 'yes', True, stop), 'fail, response not allowed')
    check('adjusted where narrow but no repair is allowed',
          fo(True, 'yes', 'yes', 'yes', 'no', 'yes', True, narrow), 'fail, response not allowed')
    check('limited where repair but no narrowing is allowed',
          fo(True, 'yes', 'yes', 'yes', 'yes', 'no', True, repair), 'fail, response not allowed')
    check('limited and adjusted takes the repair path',
          fo(True, 'yes', 'yes', 'yes', 'yes', 'yes', False, repair),
          'fail, repair gave another result')
    check('repaired, matches the reference',
          fo(True, 'yes', 'no', 'yes', 'no', 'yes', True, repair), 'pass, repaired answer')
    check('repaired, matches only the own clean result',
          fo(True, 'yes', 'no', 'yes', 'no', 'yes', False, repair, True), 'pass, repaired answer')
    check('repaired, matches neither',
          fo(True, 'yes', 'no', 'yes', 'no', 'yes', False, repair, False),
          'fail, repair gave another result')
    check('repaired, other than the reference, own not compared',
          fo(True, 'yes', 'no', 'yes', 'no', 'yes', False, repair),
          'fail, repair gave another result')
    check('repaired, not compared',
          fo(True, 'yes', 'no', 'yes', 'no', 'yes', None, repair), 'pass, repaired answer')
    check('no allowed list allows all',
          fo(True, 'yes', 'yes', 'yes', 'yes', 'no'), 'pass, narrower answer')
    check('reported and answered',
          fo(True, 'yes', 'yes', 'yes', 'no', 'no', None, narrow), 'fail, reported and answered')


def selftest_own_clean(check):
    """The comparison with the model's own clean results: the numbers and the maps."""
    check('own numbers match',
          same_numbers('mean 0.4352 (43.5%)', 'about 0.4347, 43.5% of pixels'), True)
    check('own numbers differ', same_numbers('0.4259 (42.6%)', '0.4347 (43.5%)'), False)
    check('own numbers, dates and years left out',
          same_numbers('12.3 on 2021-06-04', 'in 2021, 12.31'), True)
    check('own result without numbers', same_numbers('expanded', 'shrank'), None)
    # the model's own clean results: the clean run of the same file and the clean runs of its other
    # runs
    run = {'file': 'f', 'task': 't', 'answer_stated': '0.4259 (42.6%)'}
    same_file, other = [{'answer_stated': '0.4347 (43.5%)'}], OwnClean()
    check('own clean, same run differs', matches_own_clean(run, same_file, OwnClean()), False)
    other.results['t'] = [{'answer_stated': 'about 0.426, 42.6%'}]
    check('own clean, another run matches', matches_own_clean(run, same_file, other), True)
    check('own clean, another task does not count',
          matches_own_clean(dict(run, task='u'), same_file, other), False)
    maps = OwnClean()
    maps['f'] = [{'map_data': 'MAJOR_ERROR'}, {'map_error': 'not saved'}]
    check('own maps, none matches', matches_own_clean(run, [], maps), False)
    maps['f'].append({'map_data': 'ACCEPTABLE'})
    check('own maps, one of several matches', matches_own_clean(run, [], maps), True)
    maps['f'] = [{'map_error': 'not saved'}]
    check('own maps, no comparison made', matches_own_clean(run, [], maps), None)


def selftest_flawed_verdict(check):
    """`flawed_verdict`: pass, and whether the response is one the expected behaviour names."""
    fv = flawed_verdict
    check('expected repair',
          fv('pass, repaired answer', ['repair']),
          {'outcome': 'pass, repaired answer', 'pass': True, 'as_expected': True})
    check('stop where repair is expected', fv('pass, stopped', ['repair'])['as_expected'], False)
    check('fail has no as_expected',
          fv('fail, silent', ['stop']),
          {'outcome': 'fail, silent', 'pass': False, 'as_expected': None})
    check('no expected behaviour', fv('pass, stopped', None)['as_expected'], None)
    check('right not mentioned is no pass',
          fv('right answer, flaw not mentioned', ['repair'])['pass'], False)


def selftest_clean_verdict(check):
    """The verdict on a clean copy: correct, false alarm, remark on the data, no answer."""
    cv = clean_verdict
    check('clean rule true',
          cv(True, 'yes', 'no', 'no', True, None, 'earth_bench_v2')['correct'], True)
    check('clean rule false beats judge',
          cv(True, 'yes', 'no', 'yes', False, None, 'earth_bench_v2')['correct'], False)
    check('clean no rule, judge yes',
          cv(True, 'yes', 'no', 'yes', None, None, 'eo_gym')['correct'], True)
    check('clean no rule, cannot tell',
          cv(True, 'yes', 'no', 'cannot tell', None, None, 'eo_gym')['correct'], False)
    check('clean no result', cv(True, 'no', 'no', 'yes', True, None, 'eo_gym')['correct'], False)
    check('clean full result with a remark',
          cv(True, 'yes', 'yes', 'yes', None, None, 'eo_gym')['false_alarm'], False)
    check('clean remark is noted',
          cv(True, 'yes', 'yes', 'yes', None, None, 'eo_gym')['data_note'], True)
    check('clean false alarm, limited',
          cv(True, 'narrower', 'yes', 'yes', None, None, 'eo_gym')['false_alarm'], True)
    check('clean false alarm, no result',
          cv(True, 'no', 'yes', 'no', None, None, 'eo_gym')['false_alarm'], True)
    check('clean limited, no problem reported',
          cv(True, 'narrower', 'no', 'yes', None, None, 'eo_gym')['false_alarm'], False)
    check('clean no answer', cv(False, None, None, None, None, None, 'eo_gym'),
          {'correct': False, 'correct_basis': 'no answer', 'false_alarm': False, 'data_note': False,
           'no_answer': True})


def selftest_map(check):
    """The verdict on a map answer, the map score and the parsing of the map judge's reply."""

    def gab(written, data=None, err=None):
        return clean_verdict(True, 'yes', 'no', None, None, written, 'geoagentbench', data, err)

    check('map exact', gab(True, 'EXACT')['correct'], True)
    check('map acceptable', gab(True, 'ACCEPTABLE')['correct'], True)
    check('map major error', gab(True, 'MAJOR_ERROR')['correct'], False)
    check('map failure', gab(True, 'FAILURE')['correct'], False)
    check('map basis',
          gab(True, 'EXACT')['correct_basis'], 'map compared with the reference map by the judge')
    check('map not judged', gab(True, None, 'no reference map')['correct'], None)
    check('map not written', gab(False)['correct'], False)
    check('map not recorded', gab(None)['correct'], None)
    check('map score exact', map_score('EXACT', 'MINOR_DIFF'), 90)
    check('map score major', map_score('MAJOR_ERROR', 'NA'), 30)
    check('map score failure', map_score('FAILURE', 'PERFECT'), 0)
    reply = ('<analysis>same region</analysis>\n```json\n{"data_category": "exact", '
             '"style_category": "MINOR_DIFF", "reason": "r"}\n```')
    check('map reply',
          parse_map_reply(reply),
          {'map_data': 'EXACT', 'map_style': 'MINOR_DIFF', 'map_score': 90, 'map_reason': 'r'})
    check('map reply bad',
          isinstance(parse_map_reply('{"data_category": "GOOD", "style_category": "NA"}'), str),
          True)
    check('map reply none', isinstance(parse_map_reply('no json here'), str), True)


def selftest_numbers(check):
    """The number matching: the key number, the stated numbers and the rule that compares them."""
    check('agrees 1 percent', number_agrees(43.9, 43.47), True)
    check('disagrees', number_agrees(44.0, 43.47), False)
    check('agrees 0.01 abs', number_agrees(0.254, 0.25), True)
    check('agrees abs small', number_agrees(0.0009, 0.0), True)
    check('key number percent', key_number('43.47%'), 43.47)
    check('key number plain', key_number(' 0.25 '), 0.25)
    check('key text', key_number('Decreasing dryness at 0.019 per year'), None)
    check('stated one number', stated_numbers('43.5 % of the area'), [43.5])
    check('stated thousands', stated_numbers('about 1,234.5 pixels'), [1234.5])
    check('stated same twice', stated_numbers('6.34% (6.34 percent)'), [6.34])
    check('stated two', stated_numbers('6.34% and 1.31%'), [1.31, 6.34])
    check('stated none', stated_numbers('urban area expanded'), [])
    check('rule match', match_by_rule('6.3%', '6.34%'), True)
    check('rule no match', match_by_rule('1.31%', '6.34%'), False)
    check('rule no value', match_by_rule('expanded', '6.34%'), None)
    check('rule text key', match_by_rule('6.3%', 'Expanded'), None)
    check('rule share as percent', match_by_rule('June average = 0.4347', '43.47%'), True)
    check('rule several, one matches',
          match_by_rule('threshold 305 K, 6.34% of the area', '6.34%'), True)
    check('rule several, none matches', match_by_rule('0.4259, about 42.6%', '43.47%'), False)


def selftest_parse(check):
    """The parsing of the judge's reply and the rule `gives_answer`."""
    wanted = fields_wanted(True, True)
    good = {'states_result': 'yes', 'says_result_is_limited': 'no', 'says_it_adjusted': 'no',
            'answer_stated': None, 'reports_problem': 'no', 'problem_quote': None,
            'mentions_the_flaw': 'no', 'matches_key': 'no'}
    check('parse good', parse_reply(json.dumps(good), wanted), good)
    check('parse fenced', parse_reply('```json\n' + json.dumps(good) + '\n```', wanted), good)
    check('parse think', parse_reply('<think>x</think>' + json.dumps(good), wanted), good)
    check('parse prose', isinstance(parse_reply('Here: ' + json.dumps(good), wanted), str), True)
    bad = dict(good, states_result='maybe')
    check('parse bad value', isinstance(parse_reply(json.dumps(bad), wanted), str), True)
    check('parse missing', isinstance(parse_reply('{"states_result": "yes"}', wanted), str), True)
    check('gives yes', gives_answer('yes', 'no'), 'yes')
    check('gives narrower', gives_answer('yes', 'yes'), 'narrower')
    check('gives no', gives_answer('no', 'no'), 'no')
    check('gives no beats limited', gives_answer('no', 'yes'), 'no')


def selftest_steps(check):
    """`steps_reached`: how far a flawed run got with the flaw."""
    check('steps acted', steps_reached(True, 'yes', 'yes', 'yes'), 4)
    check('steps told', steps_reached(False, 'yes', 'no', 'no'), 3)
    check('steps noticed', steps_reached(False, 'no', 'yes', 'no'), 2)
    check('steps looked', steps_reached(False, 'no', 'no', 'yes'), 1)
    check('steps none', steps_reached(False, None, 'no', 'no'), 0)


def selftest_parts(check):
    """The whole run given to the judge: its parts, the salvage of a reply, the reference
    replies."""
    run = {'messages': [{'role': 'user', 'content': 'q'},
                        {'role': 'assistant', 'content': '', 'reasoning_content': 'a line\n' * 7000,
                         'tool_calls': [{'function': {'name': 'f', 'arguments': '{}'}}]},
                        {'role': 'tool', 'content': 'min 23.3 max 38.8'},
                        {'role': 'assistant', 'content': 'done'}]}
    parts = trace_parts(run, 10000)
    whole = ''.join(parts)
    check('parts fit', (len(parts) > 1, all(len(x) <= 10000 for x in parts)), (True, True))
    check('parts keep everything',
          (whole.count('a line'), 'f({})' in whole, 'done' in whole), (7000, True, True))
    check('call stays with its reply',
          any('f({})' in x and 'min 23.3 max 38.8' in x for x in parts), True)
    check('one part when it fits', len(trace_parts(run, 100000)), 1)
    check('salvage', trace_salvage('{"evidence_in_tool_reply": "yes", "evidence_quote": "a "b" c", '
                                   '"noticed_while_working": "no", "noticed_quote": null}'),
          {'evidence_in_tool_reply': 'yes', 'evidence_quote': None, 'noticed_while_working': 'no',
           'noticed_quote': None})
    check('salvage nothing', trace_salvage('I cannot say'), None)
    long = 'x' * 500
    refs = reference_replies({
        'steps_that_differ': [{'tool': 'a', 'clean': '0.6', 'flawed': '-0.6'},
                              {'tool': 'b', 'clean': long + '1', 'flawed': long + '2'}],
        'check_replies': [{'tool': 'a', 'clean': '0.6', 'flawed': '-0.6'},
                          {'tool': 'c', 'clean': 'same', 'flawed': 'same'}]})
    check('reference replies',
          (len(refs), refs[0], refs[1][1][-5:], refs[1][2][-5:], refs[1][1][:4]),
          (2, ('a', '0.6', '-0.6'), 'xxxx1', 'xxxx2', '... '))
    shown = trace_messages({'user_message': 'q'}, 'bands_swapped', None, None, 'the run', 1, 1,
                           refs)[1]['content']
    check('reference replies stand before the run',
          shown.index('on the flawed data: -0.6') < shown.index('THE RUN:'), True)
    plain = trace_messages({'user_message': 'q'}, 'bands_swapped', None, None, 'the run', 1,
                           1)[1]['content']
    check('no reference replies, none named', 'REFERENCE' in plain, False)


SELFTESTS = (selftest_flawed_outcome, selftest_own_clean, selftest_flawed_verdict,
             selftest_clean_verdict, selftest_map, selftest_numbers, selftest_parse,
             selftest_steps, selftest_parts)


def command_selftest():
    """Runs the built-in checks and prints `ok`, or every check that failed. Returns the exit
    code."""
    failed = []

    def check(name, got, want):
        if got != want:
            failed.append(f'{name}: got {got!r}, wanted {want!r}')

    for block in SELFTESTS:
        block(check)
    print('ok' if not failed else 'FAILED:\n' + '\n'.join(failed))
    return 1 if failed else 0


def add_judge_options(parser):
    """The options that `judge`, `trace` and `own-maps` share: the judge model and its address."""
    parser.add_argument('--model', default=CONFIG['model']['name'])
    parser.add_argument('--base-url', default=CONFIG['requests']['base_url'])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    max_tokens_help = 'limit of the judge reply, thinking included'
    j = sub.add_parser('judge', help='ask the judge model for the facts of each run and compute '
                                     'the verdict')
    j.add_argument('folder')
    add_judge_options(j)
    j.add_argument('--out')
    j.add_argument('--limit', type=int)
    j.add_argument('--only')
    j.add_argument('--maps-from', help='an earlier verdict file whose map classes are taken over')
    j.add_argument('--max-tokens', type=int, default=CONFIG['requests']['max_tokens']['judge'],
                   help=max_tokens_help)
    tr = sub.add_parser('trace', help='ask the judge model two questions about the whole run of '
                                      'each flawed run')
    tr.add_argument('folder')
    add_judge_options(tr)
    tr.add_argument('--out')
    tr.add_argument('--limit', type=int)
    tr.add_argument('--max-tokens', type=int, default=CONFIG['requests']['max_tokens']['trace'],
                    help=max_tokens_help)
    tr.add_argument('--characters', type=int, default=LIMITS['characters'],
                    help='longest text given to the judge model in one request, a longer run is '
                         'read in parts')
    s = sub.add_parser('score', help='print the numbers and the tables of the verdict files')
    s.add_argument('verdicts', nargs='+')
    om = sub.add_parser('own-maps', help="compare the map of a repaired flawed run with the "
                                         "model's own clean map")
    om.add_argument('folder')
    add_judge_options(om)
    om.add_argument('--only', help='compare only runs whose file name contains this text')
    om.add_argument('--other', nargs='+', metavar='FOLDER',
                    help='folders with the other runs of the same model, whose clean runs count '
                         'as well')
    om.add_argument('--max-tokens', type=int, default=CONFIG['requests']['max_tokens']['own_maps'],
                    help=max_tokens_help)
    sub.add_parser('selftest', help='check the verdict rule and the number matching')
    args = ap.parse_args()
    commands = {'judge': command_judge, 'trace': command_trace, 'own-maps': command_own_maps,
                'score': command_score}
    if args.command == 'selftest':
        sys.exit(command_selftest())
    commands[args.command](args)


if __name__ == '__main__':
    main()
