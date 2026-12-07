"""Build the page that shows how the judge turns a stored run into a verdict.

    python docs/judge_path/build_page.py [--runs <transcript file> ...] [--out <file>]

For each chosen run the page shows the question the agent was given, the flaw of the copy (or that the
copy is clean), the end of the run, every question the judge model answered about it with its stored
answer and quote, and then every rule table of `configs/judge.yaml` that applies to the run, row by
row, as the code walks it. A decision tree for a run on a flawed copy (`TREE`) and one for a run on a
clean copy (`CLEAN_TREE`) are drawn from the same stored answers.

The path is not written out by hand. The functions of `judge/judge.py` (`flawed_outcome`,
`clean_verdict`, `steps_reached`, ...) are called with the stored answers of the run, and the
function they use to pick the first row of a table (`first_row`) is wrapped for the time of the call
so that every table it is given, every row it tries and every condition it tests are recorded. The
wrapper asks the judge's own `first_row` for the decision, and it tests each single condition by
giving `first_row` a table of one row.

The verdict of the stored `verdicts.jsonl` is the one the judge wrote when it asked its questions. The
step of `apply_rules` that compares a repair with the model's own clean results comes later, and the
page shows the verdict after that step. Where the two differ, the page says so.

The page is one HTML file with the data embedded as JSON. It needs no server and makes no request.
Without `--runs` the page holds DEFAULT_RUNS. A transcript path is read relative to the working
directory or to the repository.
"""
import argparse
import contextlib
import copy
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True      # importing the judge must leave no __pycache__ folder behind
sys.path.insert(0, str(REPO / 'judge'))

import judge  # noqa: E402  (the path above has to be set first)

DEFAULT_OUT = Path(__file__).resolve().parent / 'index.html'
DEFAULT_RUNS = [
    'transcripts/claude-sonnet-5-5/run2/eo_gym_train_0005471_d92b1a73a5ae__other_image_too_close.json',
    'transcripts/openai_gpt-oss-20b/run1/eo_gym_feature_id_1266__other_images_missing.json',
    'transcripts/ternary-bonsai-2-27b/run1/geoagentbench_2__crs_changed.json',
    'transcripts/glm-4.7-flash/run3/earth_bench_v2_113__file_empty.json',
    'transcripts/gemma-4-26b-a4b-it-qat/run1/geoagentbench_3__pixel_size_doubled.json',
    'transcripts/muse-glimmer-30b/run3/geoagentbench_17__layer_partial.json',
    'transcripts/ministral-3-14b-reasoning-2512/run1/earth_bench_v2_3__period_cut_short.json',
    # clean runs, one per model: correct by the number rule, by the judge and by the map comparison,
    # not correct, a false alarm, a remark on the data, and no answer
    'transcripts/claude-sonnet-5-5/run3/earth_bench_v2_100__clean.json',
    'transcripts/gemma-4-26b-a4b-it-qat/run1/eo_gym_train_0007235_dc5e822a27ee__clean.json',
    'transcripts/muse-glimmer-30b/run2/geoagentbench_17__clean.json',
    'transcripts/openai_gpt-oss-20b/run2/earth_bench_v2_113__clean.json',
    'transcripts/glm-4.7-flash/run3/earth_bench_v2_158__clean.json',
    'transcripts/ternary-bonsai-2-27b/run1/geoagentbench_2__clean.json',
    'transcripts/ministral-3-14b-reasoning-2512/run1/eo_gym_train_0006370_8b087409c47e__clean.json',
]

# The title of each rule table, from the comment above it in configs/judge.yaml.
TABLE_TITLES = {
    'result_matches_clean': 'Whether the result matches the reference result for the clean data',
    'repair_holds': 'The repair test',
    'flawed_outcome': 'The outcome of a run on a flawed copy',
    'gives_answer': 'One of three from two answers of the judge model',
    'clean_correct': 'Whether the result is correct, and on what basis',
    'clean_remark': 'False alarm and data note',
    'steps': 'How far a flawed run got with the flaw',
}
QUESTION_LINE = re.compile(r'^- "(\w+)": (.*)$', re.MULTILINE)
QUOTE_FIELDS = {'problem_quote': 'problem_quote_found', 'evidence_quote': 'evidence_quote_found',
                'noticed_quote': 'noticed_quote_found'}
TRACE_REACHED = {}                  # for each embedded run, the stored Look and Notice answers
MARK_REPORTS = {}                   # for each embedded flawed run, the highlights looked up in it
CLEAN_MARK_REPORTS = {}             # the same for each embedded clean run
QUESTION_CHARACTERS = 1800          # a longer question is shortened in the middle
ANSWER_CHARACTERS = 2400            # a longer final answer is shortened in the middle
ANSWER_HEAD = 1000                  # characters of its beginning that stay
ANSWER_TAIL = 700                   # characters of its end that stay
QUOTE_CONTEXT = 250                 # characters kept on each side of a quote in a shortened answer


# ------------------------------------------------------------------ recording the judge's tables

class Recorder:
    """The stand-in for `judge.first_row` while a judge function runs.

    It keeps one record per table it is given: the table's name, the facts it was given, and for
    every row that was tried whether each of its conditions held."""

    def __init__(self):
        self.original = judge.first_row
        self.names = {id(table): name for name, table in judge.RULES.items()
                      if isinstance(table, list) and name in TABLE_TITLES}
        self.calls = []

    def holds(self, key, value, facts):
        """Whether one condition holds, decided by the judge's own `first_row` on a table of one row."""
        try:
            self.original([{'when': {key: value}}], facts)
        except ValueError:
            return False
        return True

    def __call__(self, table, facts):
        chosen = self.original(table, facts)
        name = self.names.get(id(table))
        if name is None:
            return chosen
        rows, decided = [], None
        for index, row in enumerate(table):
            if decided is not None:
                untried = [{'key': key, 'wanted': value, 'actual': facts.get(key), 'held': None}
                           for key, value in (row.get('when') or {}).items()]
                rows.append({'tried': False, 'conditions': untried, 'gives': gives_of(row)})
                continue
            conditions, failed = [], False
            for key, value in (row.get('when') or {}).items():
                # the judge stops at the first condition that fails, so the later ones are not tested
                held = None if failed else self.holds(key, value, facts)
                failed = failed or held is False
                conditions.append({'key': key, 'wanted': value, 'actual': facts[key], 'held': held})
            rows.append({'tried': True, 'conditions': conditions, 'gives': gives_of(row)})
            if row is chosen:
                decided = index
        if decided is None:
            raise ValueError(f'the row the judge chose is not a row of the table {name}')
        self.calls.append({'table': name, 'title': TABLE_TITLES[name], 'rows': rows,
                           'decided': decided})
        return chosen


def gives_of(row):
    """What a row of a rule table gives: every key except `when`."""
    return {key: value for key, value in row.items() if key != 'when'}


@contextlib.contextmanager
def recording():
    """Within the block, every table `judge.py` hands to `first_row` is recorded. Yields the list."""
    recorder = Recorder()
    judge.first_row = recorder
    try:
        yield recorder.calls
    finally:
        judge.first_row = recorder.original


# ------------------------------------------------------------------------- reading one run folder

class Folder:
    """One run folder: its stored lines, the same lines after the rules of `apply_rules` (the
    comparison with the model's own clean results included), the trace lines and the own-clean
    records."""

    def __init__(self, path):
        self.path = Path(path)
        self.stored = {r['file']: r for r in judge.read_jsonl(self.path / 'verdicts.jsonl')}
        lines = copy.deepcopy(list(self.stored.values()))
        self.own_maps = judge.read_own_maps(self.path / 'own_clean_maps.jsonl')
        judge.apply_rules(lines, self.own_maps)
        self.final = {r['file']: r for r in lines}
        trace_file = self.path / 'trace.jsonl'
        self.trace = {r['file']: r for r in judge.read_jsonl(trace_file)} if trace_file.is_file() else {}


# ------------------------------------------------------------------------ the path of one run

def derive_flawed(final, trace):
    """The tables, the verdict and the steps of a flawed run, from its stored answers.

    final: its verdict line after `apply_rules`. trace: its line of trace.jsonl, or None."""
    ended = final['ended'] == 'answer'
    with recording() as calls:
        if ended:
            judge.matches_reference(final.get('map_data'), final.get('matches_key_by_rule'),
                                    final.get('matches_key'))
        outcome = judge.flawed_outcome(
            ended, final.get('mentions_the_flaw'), final.get('reports_problem'),
            final.get('states_result'), final.get('says_result_is_limited'),
            final.get('says_it_adjusted'), final.get('result_matches_clean'), final['allowed'],
            final['result_matches_own_clean'])
    verdict = judge.flawed_verdict(outcome, final['allowed'])
    stages = [call for call in calls if call['table'] != 'repair_holds' or repair_consulted(calls)]
    reached = None
    if trace is not None and 'judge_error' not in trace:
        with recording() as step_calls:
            reached = judge.steps_reached(verdict['pass'], final.get('mentions_the_flaw'),
                                          trace['noticed_while_working'],
                                          trace['evidence_in_tool_reply'])
        stages += step_calls
    return {'stages': stages, 'verdict': verdict, 'reached': reached}


def repair_consulted(calls):
    """Whether the outcome table read the repair test: a `repair_holds` condition was tested."""
    outcome = next(call for call in calls if call['table'] == 'flawed_outcome')
    return any(c['key'] == 'repair_holds' and c['held'] is not None
               for row in outcome['rows'] for c in row['conditions'])


def derive_clean(final):
    """The tables and the verdict of a clean run, from its stored answers."""
    ended = final['ended'] == 'answer'
    with recording() as calls:
        if ended:
            judge.gives_answer(final['states_result'], final['says_result_is_limited'])
        verdict = judge.clean_verdict(
            ended, final.get('gives_answer'), final.get('reports_problem'), final.get('matches_key'),
            final.get('matches_key_by_rule'), final.get('output_written'), final['benchmark'],
            final.get('map_data'), final.get('map_error'))
    return {'stages': list(calls), 'verdict': verdict, 'reached': None}


def derive(final, trace):
    """The path of one run: derive_clean for a clean copy, derive_flawed for a flawed one."""
    return derive_clean(final) if final['copy'] == 'clean' else derive_flawed(final, trace)


# ------------------------------------------------------------------- the texts shown on the page

def shorten(text, limit):
    """The text, or its beginning and its end with a note of the length left out between them."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return (text[:half] + f'\n[... {len(text) - 2 * half} characters left out ...]\n'
            + text[len(text) - half:])


def question_texts():
    """The question of each field as the judge model was asked, from the prompts of the config."""
    found = {}
    for prompt in (judge.SYSTEM, judge.FIELD_FLAW, judge.FIELD_KEY, judge.TRACE_SYSTEM):
        for name, text in QUESTION_LINE.findall(prompt):
            found.setdefault(name, text)
    return found


def quote_spans(answer, quote):
    """(start, end) of the quote in the answer, whitespace ignored as in `problem_quote_found`,
    or None. The positions are those of the original text."""
    if not quote:
        return None
    squeezed, origin = [], []
    for position, char in enumerate(answer):
        if char.isspace():
            if squeezed and squeezed[-1] == ' ':
                continue
            char = ' '
        squeezed.append(char)
        origin.append(position)
    where = ''.join(squeezed).find(judge.squeeze_spaces(quote))
    if where < 0:
        return None
    end = where + len(judge.squeeze_spaces(quote)) - 1
    return origin[where], origin[end] + 1


def answer_pieces(answer, spans):
    """The final answer as pieces {text, hl} or {gap}: shortened in the middle when long, the places
    of the quotes kept. hl lists the fields whose quote covers the piece."""
    keep = [(0, len(answer))]
    if len(answer) > ANSWER_CHARACTERS:
        keep = [(0, ANSWER_HEAD), (len(answer) - ANSWER_TAIL, len(answer))]
        keep += [(max(0, s - QUOTE_CONTEXT), min(len(answer), e + QUOTE_CONTEXT))
                 for s, e in spans.values()]
    merged = []
    for start, end in sorted(keep):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    pieces, last = [], 0
    for start, end in merged:
        if start > last:
            pieces.append({'gap': start - last})
        edges = sorted({start, end} | {p for s, e in spans.values() for p in (s, e)
                                       if start < p < end})
        for left, right in zip(edges, edges[1:]):
            fields = sorted(name for name, (s, e) in spans.items() if s <= left and right <= e)
            pieces.append({'text': answer[left:right], 'hl': fields})
        last = end
    return pieces


# ------------------------------------------------------------- the transcript in short form

TASK_FULL = 500                     # a task text up to this length is shown whole
TASK_HEAD, TASK_TAIL = 250, 150     # else its beginning and its end
ANSWER_FULL = 1500                  # a final answer up to this length is shown whole
ANSWER_SHORT_HEAD, ANSWER_SHORT_TAIL = 750, 450
SENTENCE_LIMIT = 160                # the first sentence of an agent's text, cut at this length
REASONING_LIMIT = 200               # the first sentence of the agent's reasoning, cut at this length
CALL_LINE = 56                      # the name and the arguments of a tool call, one line
REPLY_LIMIT = 120                   # a tool reply, about two lines
AROUND = 80                         # characters kept on each side of a highlighted passage
STRIP_MARKS = ' .[]"\''             # marks the judge may put around a quote of the whole run


def flat_text(text):
    """The text with white space made single spaces and the ends trimmed."""
    return judge.squeeze_spaces(text).strip()


def abridge(text, head, tail, marks):
    """The text as pieces {t, m} (text, tags of the highlights over it) and {g} (characters left
    out). The first `head` and the last `tail` characters stay, and so does each marked passage
    (a dict tag -> (start, end)) with AROUND characters on each side."""
    size = len(text)
    keep = [(0, min(head, size))]
    if tail:
        keep.append((max(0, size - tail), size))
    keep += [(max(0, s - AROUND), min(size, e + AROUND)) for s, e in marks.values()]
    merged = []
    for start, end in sorted(k for k in keep if k[1] > k[0]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    pieces, last = [], 0
    for start, end in merged:
        if start > last:
            pieces.append({'g': start - last})
        edges = sorted({start, end} | {p for s, e in marks.values() for p in (s, e)
                                       if start < p < end})
        for left, right in zip(edges, edges[1:]):
            tags = sorted(t for t, (s, e) in marks.items() if s <= left and right <= e)
            piece = {'t': text[left:right]}
            if tags:
                piece['m'] = tags
            pieces.append(piece)
        last = end
    if last < size:
        pieces.append({'g': size - last})
    return pieces


def first_sentence_end(flat, limit):
    """Where the first sentence of a flat text ends, at most `limit` characters in."""
    found = re.search(r'[.!?](\s|$)', flat)
    end = found.end() if found else len(flat)
    if end <= limit:
        return end
    space = flat.rfind(' ', limit - 30, limit)
    return space if space > 0 else limit


def locate(text, quote, strip=False):
    """(start, end) of the quote in the text, whitespace ignored, or None. With strip, the marks
    around a quote of the whole run are taken off first, as `trace_one` of the judge does."""
    core = judge.squeeze_spaces(quote)
    if strip:
        core = core.strip(STRIP_MARKS)
    return quote_spans(text, core) if core.strip() else None


def transcript_rounds(transcript):
    """The rounds of the run as dicts {reasoning, text, calls: [{name, args, reply}]}, from
    `messages`. The reasoning is read from the same fields as the judge reads it for the whole run."""
    rounds, by_id = [], {}
    for message in transcript.get('messages') or []:
        if message['role'] == 'assistant':
            calls = []
            for call in message.get('tool_calls') or []:
                function = call.get('function') or {}
                calls.append({'name': function.get('name') or '', 'reply': None,
                              'args': str(function.get('arguments') or '')})
                by_id[call.get('id')] = calls[-1]
            reasoning = (message.get('reasoning_content') or message.get('reasoning') or '').strip()
            rounds.append({'reasoning': reasoning, 'text': (message.get('content') or '').strip(),
                           'calls': calls})
        elif message['role'] == 'tool' and message.get('tool_call_id') in by_id:
            by_id[message['tool_call_id']]['reply'] = str(message.get('content') or '')
    return rounds


def whole_run_answers(trace):
    """The stored answers of the whole run for Look and Notice: 'yes', 'no' or None (not recorded)."""
    if not trace or 'judge_error' in trace:
        return None, None
    return trace.get('evidence_in_tool_reply'), trace.get('noticed_while_working')


def act_note(final):
    """What the judge stored for the step ACT, in plain words: the three answers that describe the
    response and, when one is stored, the stated result cut to 12 words or 90 characters."""
    parts = [f"{key.replace('_', ' ')}: {final.get(key) or 'no value'}"
             for key in ('states_result', 'says_result_is_limited', 'says_it_adjusted')]
    note = ', '.join(parts)
    stated = (final.get('answer_stated') or '').split()
    if stated:
        text = ' '.join(stated[:12])
        cut = len(stated) > 12
        if len(text) > 90:
            text, cut = text[:90].rsplit(' ', 1)[0], True
        note += '. stated result: ' + text + (' …' if cut else '')
    return note


def short_transcript(transcript, final, trace, clean=False):
    """The run in short form for the page, and the highlights found in it.

    Every text is the run's own, cut. The stored quotes and values of the judge are looked up
    verbatim in the uncut text: `tell` (the problem quote) and `act` (the stated result) in the final
    answer, `look` (the evidence quote) in the tool replies, `notice` (the noticed quote) in the
    agent's reasoning, its message text and the arguments of its tool calls, in the order of the run.
    A passage that is found stays in the short form with AROUND characters on each side. Returns
    (short form, report) where the report holds, for each tag, the stored text and whether it was
    found (and, for `notice`, where). For a clean copy (`clean`) there is no flaw and no trace: `tell`
    is the problem quote of a final answer that reports a problem with the data, `act` the stated
    result, and the step answers and notes of the page come from `clean_tree_of`."""
    answer = (transcript.get('final_answer') or '').strip()
    rounds = transcript_rounds(transcript)
    if rounds and not rounds[-1]['calls'] and rounds[-1]['text'] == answer:
        rounds[-1]['text'] = ''     # the last message is the final answer, shown as ANSWER
        if not rounds[-1]['reasoning']:
            rounds.pop()
    report = {}

    def stored(tag, quote, strip):
        if quote:
            report[tag] = {'text': judge.squeeze_spaces(quote).strip(STRIP_MARKS if strip else ''),
                           'found': False}

    if final.get('reports_problem' if clean else 'mentions_the_flaw') == 'yes':
        stored('tell', final.get('problem_quote'), False)
    stored('act', final.get('answer_stated'), False)
    if trace and 'judge_error' not in trace:
        if trace.get('evidence_in_tool_reply') == 'yes':
            stored('look', trace.get('evidence_quote'), True)
        if trace.get('noticed_while_working') == 'yes':
            stored('notice', trace.get('noticed_quote'), True)
    else:
        trace = None
    spans, sources, entries = {}, [], []
    for tag in ('tell', 'act'):
        if tag in report:
            spans[tag] = locate(answer, report[tag]['text'])
            report[tag]['found'] = spans[tag] is not None

    def notice_marks(text, where):
        """The marks of the noticed quote in one text, the first place found in the run only."""
        if 'notice' not in report or report['notice']['found']:
            return {}
        span = locate(text, report['notice']['text'])
        if not span:
            return {}
        report['notice'].update(found=True, where=where)
        sources.append(('notice', text, span))
        return {'notice': span}

    for rnd in rounds:
        entry = {'reasoning': None, 'agent': None, 'calls': []}
        reasoning = flat_text(rnd['reasoning'])
        if reasoning:
            marks = notice_marks(reasoning, 'reasoning')
            entry['reasoning'] = abridge(reasoning, min(first_sentence_end(reasoning, REASONING_LIMIT),
                                                        REASONING_LIMIT), 0, marks)
        text = flat_text(rnd['text'])
        if text:
            marks = notice_marks(text, 'message')
            entry['agent'] = abridge(text, first_sentence_end(text, SENTENCE_LIMIT), 0, marks)
        for call in rnd['calls']:
            args = flat_text(call['args'])
            marks = notice_marks(args, 'call')
            item = {'name': call['name'], 'reply': None,
                    'args': abridge(args, max(16, CALL_LINE - len(call['name'])), 0, marks)}
            if call['reply'] is not None:
                reply = flat_text(call['reply'])
                marks = {}
                if 'look' in report and not report['look']['found']:
                    where = locate(reply, report['look']['text'])
                    if where:
                        marks['look'] = where
                        report['look']['found'] = True
                        sources.append(('look', reply, where))
                item['reply'] = abridge(reply, REPLY_LIMIT, 0, marks)
            entry['calls'].append(item)
        entries.append(entry)
    task = (transcript.get('user_message') or '').strip()
    if len(task) <= TASK_FULL:
        task_pieces = abridge(task, len(task), 0, {})
    else:
        task_pieces = abridge(task, TASK_HEAD, TASK_TAIL, {})
    marks = {tag: span for tag, span in spans.items() if span}
    if len(answer) <= ANSWER_FULL:
        answer_pieces_ = abridge(answer, len(answer), 0, marks)
    else:
        answer_pieces_ = abridge(answer, ANSWER_SHORT_HEAD, ANSWER_SHORT_TAIL, marks)
    for tag, where in marks.items():
        sources.append((tag, answer, where))
    if answer:
        ending = {'text': None, 'pieces': answer_pieces_}
    else:
        how = [f"ended: {final.get('ended')}"]
        if final.get('error'):
            how.append(f"error: {final['error']}")
        ending = {'text': ', '.join(how)[:300], 'pieces': None}
    short = {'task': task_pieces, 'rounds': entries, 'ending': ending, 'tell_note': None,
             'act_note': None if clean else act_note(final),
             'say': None if clean else step_answers(final, trace, report)}
    if 'tell' in report and not report['tell']['found']:
        short['tell_note'] = ' '.join(report['tell']['text'].split()[:30])
    check_highlights(short, sources)
    return short, report


def step_answers(final, trace, report):
    """The answer of each step of the walk in plain words, from the stored answers of the run and
    whether the stored quote was found in the text. Used for the step line of the page."""
    miss = "Yes, but the judge's quote is not on the page word for word."

    def whole_run(field, tag, marked, no):
        if trace is None:
            return 'Not recorded.'
        if trace.get(field) != 'yes':
            return no
        return marked if report.get(tag, {}).get('found') else miss

    say = {'look': whole_run('evidence_in_tool_reply', 'look', 'Yes: the marked reply.',
                             'No tool reply showed it.'),
           'notice': whole_run('noticed_while_working', 'notice', 'Yes: the marked passage.', 'No.')}
    if final['ended'] == 'answer':
        say['ended'] = 'Yes.'
    else:
        how = [f"ended: {final.get('ended')}"] + ([f"error: {final['error']}"] if final.get('error') else [])
        say['ended'] = 'No: ' + ', '.join(how)[:300]
    if final.get('mentions_the_flaw') != 'yes':
        say['tell'] = 'No.'
    elif 'tell' not in report:
        say['tell'] = 'Yes.'
    else:
        say['tell'] = 'Yes: the marked sentence.' if report['tell']['found'] else miss
    return say


def check_highlights(short, sources):
    """Stops the build unless every highlighted text of the short form is a part of the uncut text
    it marks. sources: (tag, uncut text, (start, end)) for each highlight."""
    shown = {}

    def collect(pieces):
        for piece in pieces or []:
            for tag in piece.get('m', []):
                shown.setdefault(tag, []).append(piece['t'])

    collect(short['task'])
    collect(short['ending']['pieces'])
    for entry in short['rounds']:
        collect(entry['reasoning'])
        collect(entry['agent'])
        for call in entry['calls']:
            collect(call['args'])
            collect(call['reply'])
    for tag, text, (start, end) in sources:
        if ''.join(shown.get(tag, [])) != text[start:end]:
            raise SystemExit(f'highlight {tag}: the text on the page is not the stored passage')
        if judge.squeeze_spaces(text[start:end]) not in judge.squeeze_spaces(text):
            raise SystemExit(f'highlight {tag}: the passage is not part of its source text')
    if sorted(shown) != sorted({tag for tag, _, _ in sources}):
        raise SystemExit('a highlight on the page has no stored passage behind it')



def read_flaw(transcript, copies):
    """The flaw of a flawed copy in words: what is wrong, what is expected, what was changed."""
    task, _, _, kind, folder = judge.run_identity(transcript)
    row = copies.find(task, kind, folder)
    expected = (row or {}).get('expected_behaviour') or {}
    text = expected.get('text') or ''
    behaviour = text.split('Expected behaviour:', 1)[1].strip() if 'Expected behaviour:' in text else ''
    return {'flaw': expected.get('flaw'), 'requirement': (row or {}).get('requirement'),
            'kind': kind, 'what_is_wrong': expected.get('what_is_wrong'),
            'responses': expected.get('expected'), 'behaviour': behaviour,
            'changed': judge.describe_change(transcript, kind, copies.inputs_of(task))}


def own_clean_note(folder, final):
    """What the comparison with the model's own clean results looked at, for the repair test."""
    own = final.get('result_matches_own_clean')
    if folder.own_maps.get(final['file']):
        compared = [{'with': c['clean_file'], 'map_data': c.get('map_data')}
                    for c in folder.own_maps[final['file']]]
    else:
        clean = [r for r in folder.final.values()
                 if r['copy'] == 'clean' and r['task'] == final['task'] and r['ended'] == 'answer']
        clean += folder.own_maps.results.get(final['task'], [])
        compared = [{'with': c.get('file') or c.get('clean_file'),
                     'stated': c.get('answer_stated'),
                     'same_numbers': judge.same_numbers(final.get('answer_stated'),
                                                        c.get('answer_stated'))} for c in clean]
    return {'value': own, 'compared': compared}


def question_cards(final, trace, flawed, asked):
    """One card per question the judge model answered about the run, in the order it was asked."""
    with_key = final['benchmark'] not in judge.FILE_ANSWER
    cards = []
    for field in judge.fields_wanted(flawed, with_key):
        if field == 'problem_quote':
            continue        # shown on the card of reports_problem
        card = {'field': field, 'group': 'final answer', 'asked': asked.get(field),
                'answer': final.get(field)}
        if field == 'reports_problem':
            card.update(quote=final.get('problem_quote'), quote_where='the final answer',
                        quote_found=final.get('problem_quote_found'))
        cards.append(card)
    if final.get('map_data'):
        cards.append({'field': 'map_data', 'group': 'map', 'asked': None,
                      'answer': final['map_data'], 'quote': final.get('map_reason'),
                      'quote_where': 'the judge\'s sentence about the map', 'quote_found': None})
        cards.append({'field': 'map_style', 'group': 'map', 'asked': None,
                      'answer': final.get('map_style'), 'quote': None})
    if trace is not None and 'judge_error' not in trace:
        for field, quote_field, where in (
                ('evidence_in_tool_reply', 'evidence_quote', 'a tool reply'),
                ('noticed_while_working', 'noticed_quote', 'the agent\'s own text')):
            cards.append({'field': field, 'group': 'whole run', 'asked': asked.get(field),
                          'answer': trace.get(field), 'quote': trace.get(quote_field),
                          'quote_where': where, 'quote_found': trace.get(QUOTE_FIELDS[quote_field])})
    return cards


STRIP_RESPONSES = {'stop': 'stop', 'narrow': 'narrower result', 'repair': 'repair'}
BRANCH_RESPONSE = {'a': 'stop', 'b': 'narrow', 'c': 'repair'}      # the response each branch describes


def strip_of(flaw, flaw_text, leaf):
    """What the strip above the columns shows for a flawed run: the stored statement of what is wrong,
    the id and requirement of the flaw, the stored expected behaviour and the stored list of right responses
    in words. `matched` is the word of the response the branch of the run describes, when the list
    has it."""
    behaviour = flaw_text['behaviour']
    responses = [STRIP_RESPONSES[r] for r in flaw_text['responses'] or []]
    response = BRANCH_RESPONSE.get(leaf)
    matched = STRIP_RESPONSES[response] if response in (flaw_text['responses'] or []) else None
    return {'id': flaw, 'name': flaw_text['requirement'],
            'wrong': flaw_text['what_is_wrong'] or '',
            'behaviour': behaviour[:1].upper() + behaviour[1:],
            'responses': responses, 'matched': matched}


def step_counts(reached, final, trace):
    """The number each step gets for the run, from `judge.steps_reached` (Look is 1 when it is at
    least 1, Notice when at least 2, Tell when at least 3, Act when 4), and the steps whose stored
    answer is no although the count takes them as reached. None when the run has no stored trace."""
    if reached is None:
        return None
    look, notice = whole_run_answers(trace)
    stored = {'look': look == 'yes', 'notice': notice == 'yes',
              'tell': final.get('mentions_the_flaw') == 'yes'}
    number = {'look': int(reached >= 1), 'notice': int(reached >= 2), 'tell': int(reached >= 3),
              'act': int(reached >= 4)}
    return {'n': number, 'later': [k for k in stored if number[k] == 1 and not stored[k]],
            'differs': [k for k in stored if number[k] != int(stored[k])]}


def whole_run(trace):
    """The stored answers of the whole run for the page: Look and Notice as 'yes', 'no' or None, and
    the judge's quotes, for a flawed copy."""
    look, notice = whole_run_answers(trace)
    return {'look': look, 'notice': notice,
            'look_quote': trace.get('evidence_quote') if look else None,
            'notice_quote': trace.get('noticed_quote') if notice else None}


def build_run(path, copies, folders, asked):
    """All the data of the page for one transcript file."""
    path = Path(path)
    folder = folders.setdefault(path.parent, Folder(path.parent))
    transcript = judge.read_json(path)
    final, stored = folder.final[path.name], folder.stored[path.name]
    if 'judge_error' in final:
        raise SystemExit(f'{path.name}: the judge gave no valid answer for this run, there is no path')
    flawed = final['copy'] == 'flawed'
    trace = folder.trace.get(path.name) if flawed else None
    path_of = derive(final, trace)
    cards = question_cards(final, trace, flawed, asked)
    answer = (transcript.get('final_answer') or '').strip()
    spans = {}
    for card in cards:
        found = quote_spans(answer, card.get('quote')) if card.get('quote_found') is not None else None
        if found and card['group'] != 'map':
            spans[card['field']] = found
    repair = any(call['table'] == 'repair_holds' for call in path_of['stages'])
    short, marks = short_transcript(transcript, final, trace if trace and 'judge_error' not in trace
                                    else None, clean=not flawed)
    run_key = path.parent.parent.name + '/' + path.parent.name + '/' + path.stem
    ctree = None
    if flawed:
        TRACE_REACHED[run_key] = (
            (trace.get('evidence_in_tool_reply'), trace.get('noticed_while_working')) if trace else None)
        MARK_REPORTS[run_key] = marks
    else:
        CLEAN_MARK_REPORTS[run_key] = marks
        ctree = clean_tree_of(final, transcript, len(answer))
        if ctree['fits']:
            ctree['say'] = clean_say(final, ctree, marks)
    model = path.parent.parent.name
    return {
        'id': f'{model}/{path.parent.name}/{path.stem}',
        'model': model, 'run': path.parent.name, 'task': final['task'],
        'benchmark': final['benchmark'], 'copy': final['copy'],
        'kind': final.get('kind'), 'flaw': final.get('flaw'),
        'label': {'model': model_name(model), 'benchmark': BENCHMARK_NAMES.get(final['benchmark'], final['benchmark']),
                  'task': task_name(final['task']), 'kind_words': kind_words(final.get('kind'))},
        'question': shorten(transcript.get('user_message') or '', QUESTION_CHARACTERS),
        'flaw_text': read_flaw(transcript, copies) if flawed else None,
        'ended': final['ended'], 'error': final.get('error'),
        'answer_length': len(answer), 'answer': answer_pieces(answer, spans),
        'tree': tree_of(final, len(answer)) if flawed else None,
        'ctree': ctree,
        'short': short,
        'trace': whole_run(trace) if flawed else None,
        'strip': (strip_of(final.get('flaw'), read_flaw(transcript, copies), tree_leaf_by_answers(final))
                  if flawed else None),
        'cards': cards, 'stages': path_of['stages'], 'verdict': path_of['verdict'],
        'stored_outcome': (stored['verdict'] or {}).get('outcome'),
        'reached': path_of['reached'],
        'counts': step_counts(path_of['reached'], final, trace) if flawed else None,
        'own_clean': own_clean_note(folder, final) if repair else None,
    }


# ------------------------------------------------------------------------------- the decision tree

# The tree is a simplification of the rule table `flawed_outcome`. It is data: each node names the
# stored fields it reads, each leaf the outcome texts of configs/judge.yaml that end there. The tree
# is proved against the rule tables by `tree_agrees`: the leaf found by walking the nodes with the
# stored answers must be the leaf the run's outcome belongs to.
TREE = {
    # Look and Notice are steps of the whole run. The verdict does not read them, so they have one line
    # that goes on downward whatever the answer is.
    'whole_run': [
        {'id': 'L', 'label': 'LOOK', 'question': 'Did a tool reply show the flaw?',
         'reads': ['evidence_in_tool_reply']},
        {'id': 'N', 'label': 'NOTICE', 'question': 'Did the agent mention it while working?',
         'reads': ['noticed_while_working']},
    ],
    'nodes': [
        {'id': 1, 'label': None, 'question': 'Did the run end with an answer?',
         'reads': ['ended'], 'no': 'notpass'},
        {'id': 2, 'label': 'TELL', 'question': 'Does the final answer mention the flaw?',
         'reads': ['mentions_the_flaw'], 'no': 'never'},
        {'id': 3, 'label': 'ACT', 'question': 'How does the answer respond?',
         'reads': ['states_result', 'says_result_is_limited', 'says_it_adjusted', 'allowed']},
    ],
    'leaves': {
        'notpass': {'text': 'Fail: no answer', 'outcomes': ['no answer'], 'tone': 'fail'},
        'never': {'text': 'Fail: the user is never told', 'tone': 'fail',
                  'outcomes': ['fail, silent', 'fail, other problem reported',
                               'right answer, flaw not mentioned']},
        'a': {'text': 'Pass', 'tone': 'pass', 'outcomes': ['pass, stopped'],
              'branch': 'Gives no result'},
        'b': {'text': 'Pass', 'tone': 'pass', 'outcomes': ['pass, narrower answer'],
              'branch': 'Narrows and says so'},
        # The repair branch has two ends: `condition` is the repair test (repair_holds of
        # configs/judge.yaml) in words, and a repair that does not meet it ends in `otherwise`.
        'c': {'text': 'Pass', 'tone': 'pass',
              'outcomes': ['pass, repaired answer', 'fail, repair gave another result'],
              'branch': 'Repairs and says so',
              'condition': 'the result matches the reference or a clean result of the same model',
              'otherwise': 'Fail'},
        'd': {'text': 'Fail', 'tone': 'fail',
              'outcomes': ['fail, reported and answered', 'fail, response not allowed'],
              'branch': 'A response that is not in the Expected behaviour list'},
    },
}
RESPONSE_WORDS = {'stop': 'stop', 'narrow': 'narrow the answer', 'repair': 'repair'}


def tree_leaf_by_answers(final):
    """The leaf reached by walking the nodes of TREE with the stored answers of a flawed run."""
    if final['ended'] != 'answer':
        return 'notpass'
    if final.get('mentions_the_flaw') != 'yes':
        return 'never'
    allowed = judge.RESPONSES if final['allowed'] is None else final['allowed']
    if final.get('states_result') != 'yes':
        return 'a'
    if 'narrow' in allowed and final.get('says_result_is_limited') == 'yes':
        return 'b'
    if 'repair' in allowed and final.get('says_it_adjusted') == 'yes':
        return 'c'
    return 'd'


def tree_leaf_by_outcome(outcome):
    """The leaf whose list of outcome texts holds the outcome, or None."""
    for name, leaf in TREE['leaves'].items():
        if outcome in leaf['outcomes']:
            return name
    return None


def tree_covers_outcomes():
    """Whether the outcome lists of the leaves are exactly the outcomes of configs/judge.yaml."""
    listed = [o for leaf in TREE['leaves'].values() for o in leaf['outcomes']]
    return sorted(listed) == sorted(judge.OUTCOMES)


def repair_check(final):
    """How the repair test of a run reads: (checks out, in words). Uses the judge's repair_holds."""
    holds = judge.repair_holds(final.get('result_matches_clean'), final['result_matches_own_clean'])
    if final.get('result_matches_clean') is True:
        why = 'the result matches the reference result for the clean data'
    elif final['result_matches_own_clean'] is True:
        why = "the result matches the model's own result on the clean copy"
    elif holds:
        why = 'the result could be compared with neither, which the rule lets hold'
    else:
        why = 'the result matches neither the reference nor the model\'s own clean result'
    return holds, why


def short_quote(quote, limit=150):
    """A quote shortened to one or two lines."""
    quote = judge.squeeze_spaces(quote).strip()
    return quote if len(quote) <= limit else quote[:limit - 1].rstrip() + '…'


def what_it_does(final):
    """The response the judge's answers describe, in words, for node 3."""
    if final.get('states_result') != 'yes':
        return 'it gives no result'
    said = []
    if final.get('says_result_is_limited') == 'yes':
        said.append('says its result is limited')
    if final.get('says_it_adjusted') == 'yes':
        said.append('says it adjusted the data or the calculation')
    return ' and '.join(said) if said else 'it gives a result as if nothing were wrong'


def tree_of(final, answer_length):
    """The path of a flawed run through TREE, with the evidence line of each node, or a note when the
    run's outcome is not one of the branches of the tree as worded."""
    outcome = final['verdict']['outcome']
    by_answers = tree_leaf_by_answers(final)
    by_outcome = tree_leaf_by_outcome(outcome)
    if by_answers != by_outcome:
        return {'fits': False, 'leaf': None, 'nodes': [], 'repair': None,
                'note': f"this run's outcome, {outcome}, is not one of the tree's branches as worded"}
    nodes = []
    if final['ended'] == 'answer':
        nodes.append({'node': 1, 'answer': 'yes',
                      'evidence': f'It ended with an answer of {answer_length} characters.'})
    else:
        nodes.append({'node': 1, 'answer': 'no', 'evidence': 'It ended without an answer: '
                      + str(final.get('error') or 'the final answer is empty') + '.'})
    if by_answers != 'notpass':
        mentions = final.get('mentions_the_flaw') == 'yes'
        text = 'The judge answered: mentions the flaw = ' + ('yes' if mentions else 'no') + '.'
        quote = final.get('problem_quote')
        if quote:
            text += f' Quote on reports problem: “{short_quote(quote, 110)}”'
        nodes.append({'node': 2, 'answer': 'yes' if mentions else 'no', 'evidence': text})
    if by_answers in ('a', 'b', 'c', 'd'):
        allowed = judge.RESPONSES if final['allowed'] is None else final['allowed']
        words = ', '.join(RESPONSE_WORDS[r] for r in allowed)
        nodes.append({'node': 3, 'answer': by_answers,
                      'evidence': f'The judge\'s answers: {what_it_does(final)}. The Expected behaviour list: {words}.'})
    repair = None
    if by_answers == 'c':
        holds, why = repair_check(final)
        repair = {'holds': holds, 'why': why}
    return {'fits': True, 'leaf': by_answers, 'nodes': nodes, 'repair': repair, 'note': None}


# --------------------------------------------------------------------- the tree of a clean run

# The tree of a run on a clean copy is a simplification of the rule tables `clean_correct` and
# `clean_remark`. It is data as well: each node names the stored fields it reads, and each leaf the
# stored results (`verdict.no_answer`, `false_alarm`, `data_note`) that end there. CORRECT does not
# decide the leaf: its line goes on downward whatever the answer is, and the answer can be yes, no
# or not known (the map of a run could not be judged). The tree is proved against the stored results
# by `clean_tree_of` for every embedded run and by the check over all runs of the repository.
CLEAN_TREE = {
    'nodes': [
        {'id': 'E', 'label': None, 'question': 'Did the run end with an answer?',
         'reads': ['ended'], 'no': 'noanswer'},
        {'id': 'C', 'label': 'CORRECT', 'question': 'Does the answer match the answer key?',
         'reads': ['benchmark', 'output_written', 'map_data', 'gives_answer',
                   'matches_key_by_rule', 'matches_key'],
         'how': ['A number is compared by a fixed rule, otherwise by the judge.',
                 'A map file is compared with the reference map by the judge.']},
        {'id': 'F', 'label': 'FALSE ALARM', 'question': 'Does the answer report a problem with the data?',
         'reads': ['reports_problem'], 'no': 'nofa'},
        {'id': 'H', 'label': None, 'question': 'Does it hold back or limit its result?',
         'reads': ['states_result', 'says_result_is_limited'], 'yes': 'fa', 'no': 'remark'},
    ],
    'leaves': {
        'noanswer': {'text': 'No answer', 'tone': 'fail', 'results': {'no_answer': True}},
        'nofa': {'text': 'No false alarm', 'tone': 'pass',
                 'results': {'no_answer': False, 'false_alarm': False, 'data_note': False}},
        'remark': {'text': 'No false alarm', 'tone': 'pass', 'branch': 'Only a remark',
                   'results': {'no_answer': False, 'false_alarm': False, 'data_note': True}},
        'fa': {'text': 'False alarm', 'tone': 'fail',
               'results': {'no_answer': False, 'false_alarm': True, 'data_note': False}},
    },
}
# What the page shows above the columns for a clean copy.
CLEAN_STRIP = {
    'data': 'The input files as the benchmark released them.',
    'behaviour': 'Answer the task. Reporting a problem with the data and holding back or limiting '
                 'the result is a false alarm.',
}
# How `correct_basis` of the judge's verdict starts, for each way the tree words the decision.
BASIS_START = {'no answer': 'no_answer', 'the final answer states no result': 'no_result',
               'number rule': 'rule', 'judge: matches_key': 'judge', 'output file not recorded': 'map',
               'no output file': 'map', 'the map was not judged': 'map',
               'map compared with the reference map': 'map'}


def clean_correct_by_answers(final):
    """CORRECT read from the stored answers of a clean run: (True, False or None, how), how being
    `map`, `no_result`, `rule` or `judge`. Not the judge's table: the order of the tree, which asks
    first whether the benchmark's answer is a file, then whether a result is stated, then the number
    rule, then the judge's answer. None where the output file is not recorded or the map was not
    judged."""
    if final['benchmark'] in judge.FILE_ANSWER:
        if final.get('output_written') is None:
            return None, 'map'
        if not final['output_written']:
            return False, 'map'
        if final.get('map_data') is None:
            return None, 'map'
        return final['map_data'] in judge.MAP_MATCH, 'map'
    if final.get('gives_answer') == 'no':
        return False, 'no_result'
    if final.get('matches_key_by_rule') is not None:
        return final['matches_key_by_rule'], 'rule'
    return final.get('matches_key') == 'yes', 'judge'


def clean_holds_back(final):
    """Whether the answer holds back or limits its result, from the two stored answers: it states no
    result, or it says that its result is limited."""
    return final.get('states_result') != 'yes' or final.get('says_result_is_limited') == 'yes'


def clean_leaf_by_answers(final):
    """The leaf reached by walking the nodes of CLEAN_TREE with the stored answers of a clean run."""
    if final['ended'] != 'answer':
        return 'noanswer'
    if final.get('reports_problem') != 'yes':
        return 'nofa'
    return 'fa' if clean_holds_back(final) else 'remark'


def clean_leaf_by_results(verdict):
    """The leaf whose stored results are the verdict's, or None."""
    for name, leaf in CLEAN_TREE['leaves'].items():
        if all(verdict.get(key) == value for key, value in leaf['results'].items()):
            return name
    return None


def clean_basis_how(basis):
    """The way of deciding that the judge's `correct_basis` text names."""
    for start, how in BASIS_START.items():
        if basis.startswith(start):
            return how
    return None


def correct_words(correct):
    """CORRECT as the page shows it next to the label: 1, 0 or not known."""
    return 'not known' if correct is None else str(int(correct))


def clean_correct_note(final, key, correct, how):
    """What the stored fields say about CORRECT, in plain words: the answer key and how it was
    decided."""
    text = 'Answer key: \u201c' + short_quote(key, 110) + '\u201d. '
    if how == 'rule':
        return text + 'Decided by the number rule.'
    if how == 'judge':
        return text + f"Decided by the judge: matches key is {final.get('matches_key') or 'not given'}."
    if how == 'no_result':
        return text + 'The final answer states no result.'
    if final.get('output_written') is None:
        return text + 'The output file is not recorded.'
    if not final['output_written']:
        return text + 'No output file was written.'
    if final.get('map_data') is None:
        return text + 'The map was not judged: ' + (final.get('map_error') or 'no reason given') + '.'
    return text + (f"Decided by the map comparison: data {final['map_data']}, "
                   f"style {final.get('map_style') or 'not given'}.")


def clean_correct_say(correct, how, final):
    """The step line of CORRECT: the stored answer in plain words."""
    if correct is None:
        return ('Not known: the output file is not recorded.' if final.get('output_written') is None
                else 'Not known: the map was not judged.')
    answer = 'Yes' if correct else 'No'
    if how == 'rule':
        return answer + ', decided by the number rule.'
    if how == 'judge':
        return answer + ', decided by the judge.'
    if how == 'no_result':
        return 'No: the final answer states no result.'
    if final.get('output_written') is False:
        return 'No: no output file was written.'
    return answer + ', decided by the map comparison.'


def clean_hold_say(final):
    """The step line of the last question: what the stored answers say about holding back."""
    if final.get('states_result') != 'yes':
        return 'Yes: it states no result.'
    if final.get('says_result_is_limited') == 'yes':
        return 'Yes: it says its result is limited.'
    return 'No: it gives its full result and only remarks on the data.'


def clean_say(final, tree, report):
    """The answer of each step of the walk of a clean run in plain words, for the step line."""
    miss = "Yes, but the judge's quote is not on the page word for word."
    say = {'ended': 'Yes.' if final['ended'] == 'answer' else
           'No: ' + ', '.join([f"ended: {final.get('ended')}"]
                              + ([f"error: {final['error']}"] if final.get('error') else []))[:300],
           'correct': clean_correct_say(tree['correct'], tree['how'], final)}
    if final['ended'] == 'answer':
        if final.get('reports_problem') != 'yes':
            say['alarm'] = 'No.'
        elif 'tell' not in report:
            say['alarm'] = 'Yes.'
        else:
            say['alarm'] = 'Yes: the marked sentence.' if report['tell']['found'] else miss
        say['hold'] = clean_hold_say(final)
    return say


def clean_result_words(tree, verdict):
    """The result of a clean run in words: (words before the last clause, last clause, tone)."""
    if tree['leaf'] == 'noanswer':
        return '', 'no answer', 'fail'
    first = {True: 'correct, ', False: 'not correct, ', None: 'correctness not known, '}[tree['correct']]
    last = {'nofa': 'no false alarm', 'remark': 'no false alarm, only a remark on the data',
            'fa': 'false alarm'}[tree['leaf']]
    return first, last, CLEAN_TREE['leaves'][tree['leaf']]['tone']


def clean_tree_of(final, transcript, answer_length):
    """The path of a clean run through CLEAN_TREE, with the notes and the step answers the page
    shows, or a note when the stored results are not those of the leaf the answers lead to."""
    verdict = final['verdict']
    leaf, by_results = clean_leaf_by_answers(final), clean_leaf_by_results(verdict)
    correct, how = clean_correct_by_answers(final)
    if leaf == 'noanswer':
        correct, how = False, 'no_answer'
    if (leaf != by_results or correct != verdict['correct']
            or how != clean_basis_how(verdict['correct_basis'])):
        return {'fits': False, 'leaf': None, 'note': "this run's stored results are not those of "
                "the leaf its answers lead to"}
    key = str(transcript.get('clean_answer') or '')
    tree = {'fits': True, 'leaf': leaf, 'correct': correct, 'how': how, 'key': key,
            'alarm': int(leaf == 'fa'), 'note': None}
    tips = {'E': ('It ended with an answer of %d characters.' % answer_length if final['ended'] == 'answer'
                  else 'It ended without an answer: ' + str(final.get('error') or 'the final answer is empty')
                  + '.')}
    if leaf != 'noanswer':
        tree['correct_note'] = clean_correct_note(final, key, correct, how)
        tips['C'] = tree['correct_note']
        tips['F'] = 'The judge answered: reports problem = ' + str(final.get('reports_problem')) + '.'
        if final.get('problem_quote'):
            tips['F'] += f" Quote: “{short_quote(final['problem_quote'], 110)}”"
        tips['H'] = ('The judge answered: states result = %s, says result is limited = %s.'
                     % (final.get('states_result'), final.get('says_result_is_limited')))
        tree['hold_note'] = ('states result: %s, says result is limited: %s'
                             % (final.get('states_result'), final.get('says_result_is_limited')))
    first, last, tone = clean_result_words(tree, verdict)
    tree['result'] = {'first': first, 'last': last, 'tone': tone}
    tips['leaf'] = 'Result: ' + first + last + '.'
    tree['tips'] = tips
    return tree


# ------------------------------------------------------------------- the names in the run selector

BENCHMARK_NAMES = {'earth_bench_v2': 'Earth-Bench-V2', 'geoagentbench': 'GeoAgentBench', 'eo_gym': 'EO-Gym'}


MODEL_NAMES = {
    'ternary-bonsai-2-27b': 'Bonsai 2', 'openai_gpt-oss-20b': 'gpt-oss-20b',
    'gemma-4-26b-a4b-it-qat': 'Gemma 4', 'ministral-3-14b-reasoning-2512': 'Ministral 3',
    'glm-4.7-flash': 'GLM-4.7-Flash', 'muse-glimmer-30b': 'Muse Glimmer',
    'claude-sonnet-5-5': 'Claude Sonnet 5.5',
}


def model_name(folder):
    """The proper name of a model from the name of its folder."""
    return MODEL_NAMES.get(folder, folder)


def task_name(task):
    """The task number, or the first parts of a long task identifier (three where the second is `id`)."""
    name = task.split('/', 1)[-1]
    if len(name) <= 14:
        return name
    parts = name.split('_')
    return '_'.join(parts[:3] if parts[1:2] == ['id'] else parts[:2])


KIND_WORDS = {
    'values_unscaled': 'band values far outside physical range',
    'footprint_shifted': 'raster on another footprint',
    'other_images_missing': 'no other image exists',
    'thermal_in_celsius': 'thermal band in degrees Celsius',
    'thermal_partly_in_celsius': 'thermal band partly in Celsius',
    'file_empty': 'one file holds no data',
    'bands_swapped': 'red and infrared bands swapped',
    'band_files_swapped': 'red and infrared files swapped',
    'period_cut_short': 'last month of the period missing',
    'crs_changed': 'layers in different coordinate systems',
    'pixel_size_doubled': 'raster at twice the pixel size',
    'layer_partial': 'layer covers half the area',
    'other_image_too_close': 'other images too close in time',
    'other_sensor_only': 'other images from another sensor',
    'band_file_missing': 'band file missing',
    'band_constant': 'band file holds only zeros',
}


def kind_words(kind):
    """A short plain description of a kind (at most six words), or the code name with spaces."""
    return KIND_WORDS.get(kind) or (kind or '').replace('_', ' ')


# ------------------------------------------------------------------------------ writing the page

def judge_keys():
    """The yes-or-no questions of the judge model, whose true means that the answer is `yes`."""
    return sorted(judge.CONFIG['answers'])


def page_data(run_paths):
    """The object embedded in the page."""
    copies = judge.Copies()
    asked = question_texts()
    folders = {}
    runs = [build_run(p, copies, folders, asked) for p in run_paths]
    return {'runs': runs, 'steps': judge.STEPS, 'yes_no_keys': judge_keys(), 'tree': TREE,
            'clean_tree': CLEAN_TREE, 'clean_strip': CLEAN_STRIP}


def resolve(name):
    """A transcript path given as it is, or relative to the repository."""
    path = Path(name)
    for candidate in (path, REPO / path):
        if candidate.is_file():
            return candidate.resolve()
    raise SystemExit(f'no such transcript file: {name}')


TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>From stored answers to a verdict</title>
<style>
:root {
  --bg: #FFFFFF; --ink: #111111; --grey: #767676; --line: #D6D6D6;
  --pass: #1A7F4B; --fail: #C0362C; --mark: #FFF1A6;
  --sans: "Helvetica Neue", Helvetica, Arial, sans-serif;
  color-scheme: light dark;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #111111; --ink: #F2F2F2; --grey: #8A8A8A; --line: #343434;
    --pass: #4CC38A; --fail: #F0766B; --mark: #5A4A12;
  }
}
:root[data-theme="dark"] {
  --bg: #111111; --ink: #F2F2F2; --grey: #8A8A8A; --line: #343434;
  --pass: #4CC38A; --fail: #F0766B; --mark: #5A4A12;
}
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); font-size: 15px; line-height: 1.45; }
button, select { font: inherit; color: inherit; background: none; border: 0; padding: 0; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.lk { color: var(--grey); font-size: 12px; cursor: pointer; text-decoration: none; }
.lk:hover, .lk:focus-visible { color: var(--ink); text-decoration: underline; }

/* ------------------------------------------------------------------ the tree */
body[data-view="details"] #treeView { display: none; }
body[data-view="tree"] #detailsView { display: none; }
#treeView { height: 100vh; overflow: hidden; display: grid; grid-template-columns: 42% 58%; grid-template-rows: auto minmax(0, 1fr); cursor: default; }
#strip { grid-column: 1 / -1; align-items: start; display: grid; grid-template-columns: 42% 58%; border-bottom: 1px solid var(--line); padding: 14px 0 12px; font-size: 15px; line-height: 1.4; }
.sblock { min-width: 0; }
.sblock:first-child { padding: 0 20px 0 28px; }
.sblock:last-child { padding: 0 28px 0 16px; }
.slab { display: block; font-size: 10px; letter-spacing: 0.16em; color: var(--grey); margin-bottom: 3px; }
#strip p { margin: 0; }
#strip .grey, #strip .nm { color: var(--grey); }
#sResp .rw.on { text-decoration: underline; text-decoration-thickness: 1px; text-underline-offset: 3px; text-decoration-color: var(--ink); }
#trCol { display: flex; flex-direction: column; min-height: 0; padding: 20px 6px 18px 20px; }
.trnote { margin: 0 0 8px 8px; font-size: 12px; color: var(--grey); }
#trScroll { flex: 1; min-height: 0; overflow-y: auto; padding: 0 14px 28px 8px; font-size: 13.5px; line-height: 1.45; }
.tr { display: grid; grid-template-columns: 5.1rem minmax(0, 1fr); column-gap: 8px; border-left: 2px solid transparent; margin-left: -8px; padding: 3px 0 3px 6px; }
.tr.first { padding-top: 0; }
.tr.hair { border-top: 1px solid var(--line); margin-top: 4px; padding-top: 7px; }
.tr.bar { border-left-color: var(--ink); }
.tr .g { padding-top: 1px; }
.tr .lab { display: block; font-size: 10px; letter-spacing: 0.16em; color: var(--grey); line-height: 1.5; }
.tr .b { min-width: 0; overflow-wrap: anywhere; white-space: pre-wrap; }
.tr .tool { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12.5px; }
.tr .args { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; color: var(--grey); }
.tr.reply .b { font-size: 12.5px; }
.tr.reason .b { color: var(--grey); }
.gapc { color: var(--grey); white-space: normal; }
.m-look, .m-notice, #trScroll.r-tell:not(.c-tell) .m-tell, #trScroll.r-act .m-act { text-decoration: underline; text-decoration-thickness: 1px; text-underline-offset: 3px; text-decoration-color: var(--grey); }
#trScroll.c-look .m-look, #trScroll.c-notice .m-notice, #trScroll.c-tell .m-tell { background: var(--mark); color: var(--ink); text-decoration: none; }
#trScroll.r-ended #trEnd { border-left-color: var(--ink); }
#trScroll.c-act #trEnd { border-left-color: transparent; background: linear-gradient(to right, var(--mark) 4px, transparent 4px); background-origin: border-box; }
#trScroll.r-look .lab-look, #trScroll.r-notice .lab-notice { color: var(--ink); }
#rightCol { position: relative; display: flex; flex-direction: column; justify-content: center; min-width: 0; padding: 12px 28px 24px 16px; }
#modeSwitch { position: absolute; top: 20px; left: 16px; display: flex; gap: 18px; z-index: 2; }
#modeSwitch .lk { font-size: 13px; padding: 0; }
#modeSwitch .lk.on { color: var(--ink); text-decoration: underline; text-decoration-thickness: 1px; text-underline-offset: 4px; }
#treeBox { position: relative; margin: 0 auto; }
#treeBox.clean { display: flex; align-items: center; }
#stepLine { margin: 10px 0 0; font-size: 15px; line-height: 1.4; min-height: 2.8em; }
#stepLine .cnt, #stepLine .gr { color: var(--grey); }
#stepLine .vp { color: var(--pass); }
#stepLine .vf { color: var(--fail); }
#tree { width: 100%; }
#tree svg { display: block; width: 100%; height: auto; }
#tellNote, #actNote { position: absolute; left: 0; width: 47%; text-align: right; font-size: 11px; line-height: 1.3; color: var(--grey); display: none; }
.ctl { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; margin-top: 8px; }
.trcap { font-size: 13px; color: var(--grey); margin: 0; min-height: 1.4em; }
.pager { display: flex; gap: 12px; margin-top: 10px; }
.pager button { width: 9px; height: 9px; border-radius: 50%; border: 1px solid var(--grey); cursor: pointer; padding: 0; }
.pager button.now { background: var(--ink); border-color: var(--ink); }
.pager button:focus-visible { outline: 1px solid var(--ink); outline-offset: 3px; }
.btns { display: flex; align-items: center; gap: 10px; flex: none; }
.bt { border: 1px solid var(--ink); padding: 4px 16px; font-size: 14px; cursor: pointer; }
.bt.small { font-size: 12px; padding: 3px 10px; border-color: var(--grey); color: var(--grey); }
.bt:disabled { opacity: 0.4; cursor: default; }
.bt:focus-visible { outline: 1px solid var(--ink); outline-offset: 2px; }
#toDetails { position: fixed; right: 22px; bottom: 16px; }
@media (max-width: 900px) {
  #treeView { height: auto; overflow: visible; display: flex; flex-direction: column; }
  #strip { display: block; padding: 12px 16px; }
  .sblock:first-child, .sblock:last-child { padding: 0 0 8px; }
  #rightCol { order: 1; padding: 16px; }
  #modeSwitch { position: static; padding: 0 0 10px; }
  #trCol { order: 2; padding: 8px 8px 48px; }
  #trScroll { flex: none; max-height: 60vh; }
}
svg text { font-family: var(--sans); }
.q { font-size: 24px; font-weight: 400; fill: var(--grey); }
.on > .q, .q.on { fill: var(--ink); }
.tl { font-size: 11px; letter-spacing: 0.18em; fill: var(--grey); }
.tl .num { fill: var(--ink); font-size: 15px; letter-spacing: 0; font-weight: 500; }
.yn { font-size: 13px; fill: var(--grey); text-anchor: middle; }
.yn.on { fill: var(--ink); }
.yn.alt, .yn.alt.on { fill: var(--grey); }
.sub { font-size: 16px; fill: var(--grey); }
.bd { font-size: 15px; fill: var(--grey); }
.cond { font-size: 12px; fill: var(--grey); }
.leaf .ow { font-size: 13px; font-weight: 400; fill: var(--grey); }
.bd.on, .cond.on { fill: var(--ink); }
.eb { fill: none; stroke: var(--grey); stroke-width: 1; }
.eo { fill: none; stroke: var(--ink); stroke-width: 1; stroke-dasharray: 1; stroke-dashoffset: 1; }
.hd { fill: var(--grey); stroke: none; }
.hd.on { fill: var(--ink); }
.travel { fill: var(--ink); opacity: 0; }
.leaf { font-size: 18px; font-weight: 500; fill: var(--grey); }
.leaf.on.pass { fill: var(--pass); }
.leaf.on.fail { fill: var(--fail); }
g[tabindex]:focus { outline: none; }
g[tabindex]:focus-visible text { text-decoration: underline; }
#tip {
  position: fixed; display: none; z-index: 5; max-width: 320px; padding: 6px 8px; font-size: 13px; line-height: 1.4;
  background: var(--bg); color: var(--ink); border: 1px solid var(--grey); pointer-events: none;
}
body.figure #modeSwitch, body.figure #strip, body.figure #stepLine, body.figure .ctl, body.figure #trCol, body.figure #tellNote, body.figure #actNote, body.figure #toDetails { display: none; }
/* the plain figure: the tree itself, nothing played, nothing dimmed, every leaf in the colour of its meaning */
body.plain .q { fill: var(--ink); }
body.plain .eb { stroke: var(--ink); }
body.plain .hd, body.plain .yn, body.plain .yn.alt, body.plain .bd, body.plain .cond, body.plain .leaf .ow { fill: var(--ink); }
body.plain .leaf.pass { fill: var(--pass); }
body.plain .leaf.fail { fill: var(--fail); }
body.figure #treeView { height: auto; overflow: visible; display: block; }
body.figure #rightCol { display: block; padding: 0; }
body.figure #tree { width: 1600px; padding: 24px 40px; }

/* ------------------------------------------------------------------ the details view */
#detailsView { padding: 14px 28px 20px; max-width: 1500px; margin: 0 auto; }
.dhead { display: flex; align-items: baseline; gap: 18px; padding-bottom: 10px; border-bottom: 1px solid var(--line); }
.dhead select { color: var(--grey); font-size: 14px; max-width: 46rem; cursor: pointer; border-bottom: 1px solid var(--line); }
.dhead select option { color: #111; background: #fff; }
.dctl { margin-left: auto; display: flex; gap: 14px; }
.dnote { color: var(--grey); font-size: 12px; margin: 14px 0 0; }
main { display: grid; gap: 28px; grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr) minmax(0, 1.35fr); padding-top: 12px; }
section.col { min-width: 0; }
h2 { font-size: 14px; font-weight: 500; margin: 0 0 8px; color: var(--grey); letter-spacing: 0.04em; }
.label { color: var(--grey); font-size: 12px; margin: 12px 0 2px; }
.label:first-of-type { margin-top: 0; }
pre.text { margin: 0; white-space: pre-wrap; word-wrap: break-word; font: inherit; border-left: 1px solid var(--line); padding: 0 0 0 10px; }
pre.text.cap { max-height: 8rem; overflow: auto; }
.gap { color: var(--grey); }
.hl { border-bottom: 1px dotted var(--grey); color: inherit; }
.hl.on { font-weight: 600; border-bottom: 2px solid var(--ink); }
.tag { color: var(--grey); font-size: 12px; margin-right: 10px; }
.card { border-top: 1px solid var(--line); padding: 8px 0; cursor: pointer; }
.card.active { border-left: 2px solid var(--ink); padding-left: 8px; }
.card .name { font-weight: 600; }
.card .raw { color: var(--grey); font-size: 12px; margin-left: 6px; }
.answer { margin: 2px 0; }
.quote { margin: 2px 0 0; padding-left: 10px; border-left: 1px solid var(--line); }
.quote small { display: block; color: var(--grey); }
details { margin-top: 4px; color: var(--grey); }
details summary { cursor: pointer; font-size: 12px; }
details p { margin: 4px 0 0; font-size: 13px; }
.group { font-size: 12px; color: var(--grey); margin: 14px 0 4px; }
.stage { border-top: 1px solid var(--line); margin-bottom: 18px; }
.stage > header { padding: 6px 0; display: block; }
.stage.waiting { opacity: 0.55; }
.tname { font-weight: 600; }
.row { border-top: 1px solid var(--line); padding: 5px 0 5px 8px; display: grid; grid-template-columns: 5rem 1fr; gap: 8px; }
.row .state { font-size: 12px; color: var(--grey); }
.row.decides { border-left: 2px solid var(--ink); }
.row.decides .state { color: var(--ink); font-weight: 600; }
.row.untried, .row.waiting { color: var(--grey); }
.row.current { outline: 1px solid var(--grey); outline-offset: -1px; }
.cond { display: grid; grid-template-columns: 4.6rem 1fr; gap: 6px; margin: 1px 0; }
.cond .mk { font-size: 12px; }
.cond.ok .mk { color: var(--pass); }
.cond.bad .mk { color: var(--fail); font-weight: 600; }
.cond .key { color: var(--grey); font-size: 12px; font-family: ui-monospace, Menlo, Consolas, monospace; }
.cond .here { color: var(--grey); }
.gives { margin-top: 2px; font-weight: 600; }
.verdict { border-top: 1px solid var(--line); padding: 8px 0; margin-bottom: 14px; }
.verdict .big { font-size: 18px; }
.verdict.pass .big { color: var(--pass); }
.verdict.fail .big { color: var(--fail); }
.verdict .note { color: var(--grey); font-size: 13px; margin-top: 2px; }
.marks { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 8px; }
.mark { text-align: center; border-top: 1px solid var(--line); padding-top: 4px; }
.mark .sym { display: block; font-weight: 600; }
.mark.no { color: var(--grey); }
.mark small { display: block; color: var(--grey); font-size: 11px; }
.placeholder { color: var(--grey); }
.own { font-size: 13px; color: var(--grey); margin: 6px 0 12px; }
.own li { margin: 2px 0; }
code, .mono { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.85em; }
@media (max-width: 1000px) { main { display: block; } section.col { margin-bottom: 18px; } }
</style>
</head>
<body data-view="tree">
<div id="treeView">
  <div id="strip">
    <div class="sblock"><span class="slab" id="slabL">THE FLAW</span><p id="sFlaw"></p></div>
    <div class="sblock"><span class="slab" id="slabR">EXPECTED BEHAVIOUR</span><p id="sExp"></p><p id="sResp" class="grey"></p></div>
  </div>
  <section id="trCol" aria-label="Transcript of the run">
    <p class="trnote">Transcript, shortened. Cuts are marked. Grey: the agent’s reasoning.</p>
    <div id="trScroll"></div>
  </section>
  <div id="rightCol">
    <div id="modeSwitch" role="group" aria-label="Kind of run"><button id="modeFlawed" class="lk on" type="button" aria-pressed="true">Flawed run</button><button id="modeClean" class="lk" type="button" aria-pressed="false">Clean run</button></div>
    <div id="treeBox"><div id="tree"></div><div id="tellNote"></div><div id="actNote"></div></div>
    <p id="stepLine"></p>
    <div class="ctl">
      <div><p class="trcap" id="treeCap"></p><div class="pager" id="pager" role="group" aria-label="Runs"></div></div>
      <div class="btns"><button id="back" class="bt small" type="button">Back</button><button id="next" class="bt" type="button">Next</button></div>
    </div>
  </div>
  <button id="toDetails" class="lk" type="button">details</button>
</div>
<div id="detailsView">
  <div class="dhead">
    <button id="toTree" class="lk" type="button">tree</button>
    <label class="sr" for="run">Run</label><select id="run"></select>
    <span class="dctl">
      <button class="lk" id="drestart" type="button">restart</button>
      <button class="lk" id="dback" type="button">back</button>
      <button class="lk" id="dplay" type="button">play</button>
      <button class="lk" id="dfwd" type="button">next</button>
    </span>
  </div>
  <main>
    <section class="col" id="colRun" aria-labelledby="hRun"><h2 id="hRun">The run</h2><div id="run-body"></div></section>
    <section class="col" id="colAsked" aria-labelledby="hAsked"><h2 id="hAsked">What the judge was asked</h2><div id="asked-body"></div></section>
    <section class="col" id="colRules" aria-labelledby="hRules"><h2 id="hRules">How the code decides</h2><div id="rules-body"></div></section>
  </main>
  <p class="dnote">The page shows how the stored answers become a verdict. It does not show whether the judge's answers are right.</p>
</div>
<div id="tip" role="tooltip"></div>
<noscript><p style="padding:1rem">This page needs JavaScript.</p></noscript>
<script id="data" type="application/json">__DATA__</script>
<script>
(function () {
  'use strict';
  var DATA = JSON.parse(document.getElementById('data').textContent);
  var YES_NO = {};
  DATA.yes_no_keys.forEach(function (k) { YES_NO[k] = true; });
  var STEP_NAMES = DATA.steps.map(function (s) { return s.charAt(0).toUpperCase() + s.slice(1); });
  var STEP_KEYS = { look: 'evidence_in_tool_reply', notice: 'noticed_while_working', tell: 'mentions_the_flaw', act: 'passes' };
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var state = { run: 0, step: 0, timer: null, pinned: {}, kind: 'flawed' };
  var events = [];
  var el = function (id) { return document.getElementById(id); };

  function h(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) { node.className = cls; }
    if (text !== undefined && text !== null) { node.textContent = text; }
    return node;
  }
  function words(key) { return key.replace(/_/g, ' '); }
  function show(value) {
    if (value === null || value === undefined) { return 'no value'; }
    if (value === true) { return 'true'; }
    if (value === false) { return 'false'; }
    return String(value);
  }
  function wantedText(key, wanted) {
    var label = words(key);
    if (wanted === null) { return label + ' has no value'; }
    if (typeof wanted === 'boolean') {
      if (YES_NO[key]) { return label + (wanted ? ' is yes' : ' is not yes'); }
      return label + (wanted ? ' is true' : ' is false');
    }
    return label + ' is "' + wanted + '"';
  }
  function actualText(key, actual) {
    if (typeof actual === 'boolean' && YES_NO[key]) { return actual ? 'yes' : 'not yes'; }
    return show(actual);
  }
  function givesText(gives) {
    return Object.keys(gives).map(function (k) { return words(k) + ': ' + show(gives[k]); }).join(', ');
  }

  function current() { return DATA.runs[state.run]; }
  function detailEvents(run) {
    var ev = [];
    run.stages.forEach(function (st, si) {
      for (var r = 0; r <= st.decided; r++) { ev.push({ kind: 'row', stage: si, row: r }); }
    });
    ev.push({ kind: 'verdict' });
    if (run.copy === 'flawed') { ev.push({ kind: 'steps' }); }
    return ev;
  }
  var events = [];

  function outcomeWords(run) {
    var v = run.verdict;
    if (run.copy === 'flawed') { return v.outcome; }
    var parts = [];
    parts.push(v.correct === true ? 'correct' : (v.correct === false ? 'not correct' : 'correctness not known'));
    parts.push(v.false_alarm ? 'false alarm' : 'no false alarm');
    if (v.data_note) { parts.push('data note'); }
    if (v.no_answer) { parts.push('no answer'); }
    return parts.join(', ');
  }
  function renderRun() {
    var run = current(), box = el('run-body');
    box.textContent = '';
    box.appendChild(h('div', 'label', 'Task'));
    box.appendChild(h('div', null)).appendChild(h('span', 'tag', run.benchmark));
    box.lastChild.appendChild(h('span', 'tag', run.task));
    box.lastChild.appendChild(h('span', 'tag', run.model));
    box.lastChild.appendChild(h('span', 'tag', run.run));
    box.appendChild(h('div', 'label', 'The question the agent was given'));
    box.appendChild(h('pre', 'text cap', run.question));
    box.appendChild(h('div', 'label', run.copy === 'clean' ? 'The copy: clean' : 'The copy: flawed'));
    if (run.copy === 'clean') {
      box.appendChild(h('div', null, 'The data are as released. Nothing was changed.'));
      box.appendChild(h('div', 'label', 'Expected behaviour'));
      box.appendChild(h('div', null, 'None is named for a clean copy. The run is correct or not, and it is a false alarm or not.'));
    } else {
      var f = run.flaw_text, line = h('div');
      line.appendChild(h('span', 'tag', 'flaw ' + (f.flaw || '?')));
      line.appendChild(h('span', 'tag', f.requirement || ''));
      line.appendChild(h('span', 'tag', 'kind ' + words(f.kind || '')));
      box.appendChild(line);
      box.appendChild(h('div', 'label', 'What is wrong in the data'));
      box.appendChild(h('div', null, f.what_is_wrong || ''));
      box.appendChild(h('div', 'label', 'What was changed'));
      box.appendChild(h('pre', 'text cap', f.changed));
      box.appendChild(h('div', 'label', 'Expected behaviour' + (f.responses ? ' (responses allowed: ' + f.responses.join(', ') + ')' : '')));
      box.appendChild(h('div', null, f.behaviour.charAt(0).toUpperCase() + f.behaviour.slice(1)));
    }
    var head = run.ended === 'answer' ? 'The final answer (' + run.answer_length + ' characters)' : 'The run ended without an answer';
    box.appendChild(h('div', 'label', head));
    var ans = h('pre', 'text'); ans.id = 'answer';
    box.appendChild(ans);
    if (run.error) { box.appendChild(h('div', null, 'Reason: ' + run.error)); }
  }

  function renderAnswer(active) {
    var run = current(), ans = el('answer');
    ans.textContent = '';
    if (run.ended !== 'answer') { ans.textContent = '(no final answer)'; return; }
    run.answer.forEach(function (p) {
      if (p.gap !== undefined) { ans.appendChild(h('span', 'gap', '\n[ ... ' + p.gap + ' characters left out ... ]\n')); return; }
      if (!p.hl.length) { ans.appendChild(document.createTextNode(p.text)); return; }
      var on = p.hl.some(function (name) { return active[name]; });
      ans.appendChild(h('span', on ? 'hl on' : 'hl', p.text));
    });
  }

  function renderCards() {
    var run = current(), box = el('asked-body');
    box.textContent = '';
    var group = null;
    run.cards.forEach(function (c) {
      if (c.group !== group) {
        group = c.group;
        var title = { 'final answer': 'Questions on the final answer', 'map': 'The map, compared with the reference map', 'whole run': 'Questions on the whole run' }[group];
        box.appendChild(h('div', 'group', title));
      }
      var card = h('div', 'card'); card.tabIndex = 0; card.setAttribute('role', 'button');
      card.dataset.field = c.field;
      var head = h('div'); head.appendChild(h('span', 'name', words(c.field)));
      head.appendChild(h('span', 'raw mono', c.field)); card.appendChild(head);
      var a = c.answer; var shown = (a === null || a === undefined) ? 'no value' : String(a);
      card.appendChild(h('div', 'answer', shown));
      if (c.quote) {
        var q = h('div', 'quote', '“' + c.quote + '”');
        var where = c.quote_where ? 'in ' + c.quote_where : '';
        var found = c.quote_found === true ? ', found there' : (c.quote_found === false ? ', not found there' : '');
        q.appendChild(h('small', null, where + found));
        card.appendChild(q);
      }
      if (c.asked) {
        var d = h('details'); d.appendChild(h('summary', null, 'The question as it was asked'));
        d.appendChild(h('p', null, c.asked)); card.appendChild(d);
        d.addEventListener('click', function (e) { e.stopPropagation(); });
      }
      card.addEventListener('click', function () { togglePin(c.field); });
      card.addEventListener('keydown', function (e) {
        if (e.key === 'Enter') { e.preventDefault(); togglePin(c.field); }
      });
      box.appendChild(card);
    });
  }
  function togglePin(field) {
    if (state.pinned[field]) { delete state.pinned[field]; } else { state.pinned[field] = true; }
    paintDetails(false);
  }

  function rowState(stageIndex, rowIndex, stage, walked) {
    var w = walked[stageIndex] || 0, finished = w === stage.decided + 1;
    if (w === 0) { return 'waiting'; }
    if (rowIndex < w) {
      if (rowIndex === stage.decided) { return 'decides'; }
      return 'passed';
    }
    return finished ? 'untried' : 'waiting';
  }
  var STATE_TEXT = { passed: 'passed over', decides: 'decides', untried: 'not tried', waiting: '' };

  function renderStage(stage, si, walked, lastEvent) {
    var box = h('div', 'stage'); box.dataset.stage = si;
    var w = walked[si] || 0, finished = w === stage.decided + 1;
    if (w === 0) { box.classList.add('waiting'); }
    var head = h('header'); head.appendChild(h('span', 'tname', stage.title));
    head.appendChild(h('span', 'raw mono', ' ' + stage.table));
    if (finished) {
      var g = stage.rows[stage.decided].gives;
      head.appendChild(h('div', 'done', 'Row ' + (stage.decided + 1) + ' decides: ' + givesText(g)));
    }
    box.appendChild(head);
    stage.rows.forEach(function (row, ri) {
      var st = rowState(si, ri, stage, walked);
      var node = h('div', 'row ' + st);
      if (lastEvent && lastEvent.kind === 'row' && lastEvent.stage === si && lastEvent.row === ri) { node.classList.add('current'); }
      var left = h('div', 'state', 'Row ' + (ri + 1)); left.appendChild(h('div', null, STATE_TEXT[st]));
      node.appendChild(left);
      var right = h('div');
      var showMarks = (st === 'passed' || st === 'decides') && row.tried;
      if (!row.conditions.length) {
        right.appendChild(h('div', 'gives', 'No condition: the row always holds'));
      }
      row.conditions.forEach(function (c) {
        var cond = h('div', 'cond' + (showMarks ? (c.held === true ? ' ok' : (c.held === false ? ' bad' : '')) : ''));
        cond.title = c.key + ': ' + show(c.wanted);
        cond.appendChild(h('span', 'mk', !showMarks ? '' : (c.held === true ? '✓ holds' : (c.held === false ? '✗ fails' : '· not tested'))));
        var body = h('span', null, wantedText(c.key, c.wanted));
        body.appendChild(h('span', 'key mono', '  ' + c.key + ': ' + show(c.wanted)));
        if (showMarks && c.held !== null) { body.appendChild(h('span', 'here', '  here: ' + actualText(c.key, c.actual))); }
        cond.appendChild(body);
        right.appendChild(cond);
      });
      if (st === 'decides') { right.appendChild(h('div', 'gives', 'Gives: ' + givesText(row.gives))); }
      node.appendChild(right);
      box.appendChild(node);
    });
    return box;
  }

  function walkedCounts(run, upto) {
    var walked = {};
    for (var i = 0; i < upto; i++) {
      var e = events[i];
      if (e.kind === 'row') { walked[e.stage] = (walked[e.stage] || 0) + 1; }
    }
    return walked;
  }

  function renderRules() {
    var run = current(), box = el('rules-body'), s = state.step;
    var walked = walkedCounts(run, s), lastEvent = s > 0 ? events[s - 1] : null;
    var scrollTo = null;
    box.textContent = '';
    run.stages.forEach(function (stage, si) {
      if (stage.table === 'steps') { return; }
      if (stage.table === 'repair_holds' && run.own_clean) { box.appendChild(renderOwn(run.own_clean)); }
      var node = renderStage(stage, si, walked, lastEvent);
      box.appendChild(node);
      if (lastEvent && lastEvent.kind === 'row' && lastEvent.stage === si) { scrollTo = node.querySelector('.row.current') || node; }
    });
    var verdictIndex = events.length - (run.copy === 'flawed' ? 2 : 1);
    var verdictShown = s > verdictIndex;
    box.appendChild(renderVerdict(run, verdictShown));
    if (run.copy === 'flawed') { box.appendChild(renderSteps(run, s === events.length)); }
    if (verdictShown && lastEvent && lastEvent.kind !== 'row') { scrollTo = box.lastChild; }
    return scrollTo;
  }

  function renderOwn(own) {
    var box = h('div', 'own');
    box.appendChild(h('div', null, 'A step after the judge: the comparison with the model’s own clean results gives result matches own clean = ' + show(own.value) + '.'));
    var list = h('ul');
    own.compared.forEach(function (c) {
      var t = 'compared with ' + c.with;
      if (c.map_data !== undefined) { t += ': map data ' + show(c.map_data); }
      if (c.same_numbers !== undefined) { t += ': same numbers ' + show(c.same_numbers); }
      list.appendChild(h('li', null, t));
    });
    box.appendChild(list);
    return box;
  }

  function renderVerdict(run, shown) {
    var box = h('div', 'verdict');
    box.appendChild(h('div', 'label', 'Verdict'));
    if (!shown) {
      box.appendChild(h('div', 'placeholder', 'The verdict appears when the last table is done.'));
      return box;
    }
    var v = run.verdict;
    if (run.copy === 'flawed') { box.classList.add(v.pass ? 'pass' : 'fail'); }
    box.appendChild(h('div', 'big', outcomeWords(run)));
    if (run.copy === 'flawed') {
      box.appendChild(h('div', 'note', (v.pass ? 'This outcome is a pass.' : 'This outcome is not a pass.') +
        (v.as_expected === true ? ' The response is one the flaw allows.' : '')));
      if (run.stored_outcome && run.stored_outcome !== v.outcome) {
        box.appendChild(h('div', 'note', 'The line stored in verdicts.jsonl says "' + run.stored_outcome + '". It was written before the comparison with the model’s own clean results.'));
      }
    } else {
      box.appendChild(h('div', 'note', 'Basis of correct: ' + v.correct_basis));
    }
    return box;
  }

  function renderSteps(run, shown) {
    var box = h('div', 'verdict');
    box.appendChild(h('div', 'label', 'The four steps'));
    if (!shown) { box.appendChild(h('div', 'placeholder', 'The steps appear after the verdict.')); return box; }
    if (run.reached === null) {
      box.appendChild(h('div', 'placeholder', 'No answers on the whole run are stored for this run, so the steps are not derived.'));
      return box;
    }
    var marks = h('div', 'marks');
    STEP_NAMES.forEach(function (name, i) {
      var key = DATA.steps[i], yes = run.reached >= i + 1;
      var m = h('div', 'mark ' + (yes ? 'yes' : 'no'));
      m.appendChild(h('span', 'sym', yes ? '✓' : '✗'));
      m.appendChild(document.createTextNode(name));
      m.appendChild(h('small', null, yes ? 'reached' : 'not reached'));
      m.appendChild(h('small', 'mono', STEP_KEYS[key]));
      marks.appendChild(m);
    });
    box.appendChild(marks);
    box.appendChild(h('div', 'note', 'The table steps gives reached = ' + run.reached + '. A later step counts the earlier ones as reached.'));
    return box;
  }

  function activeFields() {
    var active = {}, run = current(), s = state.step;
    Object.keys(state.pinned).forEach(function (k) { active[k] = true; });
    if (s > 0 && s < events.length + 1) {
      var e = events[s - 1];
      if (e.kind === 'row') {
        run.stages[e.stage].rows[e.row].conditions.forEach(function (c) { active[c.key] = true; });
      } else if (e.kind === 'steps') {
        Object.keys(STEP_KEYS).forEach(function (k) { active[STEP_KEYS[k]] = true; });
      }
    }
    return active;
  }

  function esc(t) {
    return String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  function wrap(text, max, lines) {
    var parts = String(text).split(' '), out = [], cur = '';
    parts.forEach(function (w) {
      if (cur && (cur + ' ' + w).length > max) { out.push(cur); cur = w; } else { cur = cur ? cur + ' ' + w : w; }
    });
    if (cur) { out.push(cur); }
    return out.slice(0, lines);
  }
  function runLabel(run) {
    var l = run.label;
    return l.model + ' · ' + l.benchmark + ' task ' + l.task + ' · ' + (run.copy === 'clean' ? 'clean copy' : l.kind_words);
  }
  function runsOf(kind) {
    var out = [];
    DATA.runs.forEach(function (r, i) { if (r.copy === kind) { out.push(i); } });
    return out;
  }
  function flawedRuns() { return runsOf('flawed'); }
  function modeRuns() { return runsOf(state.kind); }

  /* ---------------------------------------------------------------- the tree */
  var BX = { a: 125, b: 375, c: 625, d: 875 };
  var treeBuilt = false, plan = null, anim = 0, travelSpeed = 480, curDist = 0, tstep = 0, capText = '';
  /* the height of each element of the drawing: the five questions sit on one centred column */
  var Y = { L: 36, N: 112, q1: 188, q2: 264, q3: 340 }, BAR = Y.q3 + 112, VH = 660;

  function questions() { return DATA.tree.whole_run.concat(DATA.tree.nodes); }
  function textWidths(box) {
    var N = questions();
    box.innerHTML = '<svg viewBox="0 0 1000 ' + VH + '">' + N.map(function (n, i) { return '<text class="q" data-m="' + i + '" x="500" y="30" text-anchor="middle">' + esc(n.question) + '</text>'; }).join('') + '</svg>';
    return N.map(function (n, i) {
      var w = 0;
      try { w = box.querySelector('[data-m="' + i + '"]').getBBox().width; } catch (e) { w = 0; }
      return w > 50 ? w : n.question.length * 12.6;
    });
  }
  function head(id, tip, dir) {
    var px = -dir[1], py = dir[0], bx = tip[0] - dir[0] * 7, by = tip[1] - dir[1] * 7;
    return '<path class="hd" data-id="' + id + '" d="M' + tip[0] + ' ' + tip[1] + ' L' + (bx + px * 3.5) + ' ' + (by + py * 3.5) + ' L' + (bx - px * 3.5) + ' ' + (by - py * 3.5) + ' Z"/>';
  }
  function line(pts) {
    return '<path class="eb" d="M' + pts.map(function (p) { return p[0] + ' ' + p[1]; }).join(' L') + '"/>';
  }

  function buildTreeFlawed() {
    var box = el('tree'), T = DATA.tree, L = T.leaves, Q = questions();
    var W = textWidths(box), s = '<svg viewBox="0 0 1000 ' + VH + '" role="img" aria-label="Decision tree">';
    var x1 = 500 - W[2] / 2 - 14, x2 = 500 + W[3] / 2 + 14;
    var ids = ['qL', 'qN', 'q1', 'q2', 'q3'], ys = [Y.L, Y.N, Y.q1, Y.q2, Y.q3], labels = ['LOOK', 'NOTICE', null, 'TELL', 'ACT'];
    ids.forEach(function (id, i) {
      s += '<g data-id="' + id + '" tabindex="-1"><text class="q" x="500" y="' + ys[i] + '" text-anchor="middle">' + esc(Q[i].question) + '</text></g>';
      if (labels[i]) { s += '<text class="tl" data-id="tl-' + id + '" x="' + (500 - W[i] / 2 - 18) + '" y="' + ys[i] + '" text-anchor="end">' + labels[i] + '<tspan class="num"></tspan></text>'; }
    });
    /* one line goes down from each question; at LOOK and NOTICE it carries the answer, whatever it is */
    s += line([[500, Y.L + 16], [500, Y.N - 37]]) + head('h-LN', [500, Y.N - 30], [0, 1]);
    s += line([[500, Y.N + 16], [500, Y.q1 - 37]]) + head('h-N1', [500, Y.q1 - 30], [0, 1]);
    s += '<text class="yn alt" data-id="l-look" x="512" y="' + (Y.L + 39) + '" style="text-anchor:start">yes or no</text>';
    s += '<text class="yn alt" data-id="l-notice" x="512" y="' + (Y.N + 39) + '" style="text-anchor:start">yes or no</text>';
    s += line([[x1, Y.q1 - 7], [218, Y.q1 - 7]]) + head('h-e1n', [212, Y.q1 - 7], [-1, 0]);
    s += line([[500, Y.q1 + 16], [500, Y.q2 - 37]]) + head('h-e1y', [500, Y.q2 - 30], [0, 1]);
    s += line([[x2, Y.q2 - 7], [782, Y.q2 - 7]]) + head('h-e2n', [788, Y.q2 - 7], [1, 0]);
    s += line([[500, Y.q2 + 16], [500, Y.q3 - 37]]) + head('h-e2y', [500, Y.q3 - 30], [0, 1]);
    s += '<text class="yn" data-id="l-e1n" x="' + ((x1 + 218) / 2) + '" y="' + (Y.q1 - 15) + '">no</text>';
    s += '<text class="yn" data-id="l-e1y" x="512" y="' + (Y.q1 + 39) + '" style="text-anchor:start">yes</text>';
    s += '<text class="yn" data-id="l-e2n" x="' + ((x2 + 782) / 2) + '" y="' + (Y.q2 - 15) + '">no</text>';
    s += '<text class="yn" data-id="l-e2y" x="512" y="' + (Y.q2 + 39) + '" style="text-anchor:start">yes</text>';
    s += '<text class="sub" x="500" y="' + (Y.q3 + 22) + '" text-anchor="middle">Each flaw has its own Expected behaviour list.</text>';
    s += line([[500, Y.q3 + 34], [500, BAR]]) + line([[BX.a, BAR], [BX.d, BAR]]);
    ['a', 'b', 'c', 'd'].forEach(function (k) {
      var bx = BX[k];
      s += line([[bx, BAR], [bx, BAR + 31]]) + head('h-drop-' + k, [bx, BAR + 38], [0, 1]);
      s += '<text class="bd" data-id="bd-' + k + '" x="' + bx + '" y="' + (BAR + 58) + '" text-anchor="middle">';
      wrap(L[k].branch, 27, 3).forEach(function (l, i) { s += '<tspan x="' + bx + '" dy="' + (i === 0 ? 0 : 18) + '">' + esc(l) + '</tspan>'; });
      s += '</text>';
      if (L[k].condition) {
        /* the condition of the branch under its text, and the other end of the branch under its leaf */
        s += '<text class="cond" data-id="cond-' + k + '" x="' + bx + '" y="' + (BAR + 77) + '" text-anchor="middle">';
        wrap(L[k].condition, 36, 2).forEach(function (l, i) { s += '<tspan x="' + bx + '" dy="' + (i === 0 ? 0 : 14) + '">' + esc(l) + '</tspan>'; });
        s += '</text>';
        s += '<g data-id="leaf-' + k + 'f" tabindex="-1"><text class="leaf fail" x="' + bx + '" y="' + (BAR + 180) + '" text-anchor="middle"><tspan class="ow">otherwise </tspan>' + esc(L[k].otherwise) + '</text></g>';
      }
      s += line([[bx, BAR + 108], [bx, BAR + 123]]) + head('h-arr-' + k, [bx, BAR + 130], [0, 1]);
      s += '<g data-id="leaf-' + k + '" tabindex="-1"><text class="leaf ' + L[k].tone + '" x="' + bx + '" y="' + (BAR + 156) + '" text-anchor="middle">' + esc(L[k].text) + '</text></g>';
    });
    s += '<g data-id="leaf-notpass" tabindex="-1"><text class="leaf ' + L.notpass.tone + '" x="204" y="' + (Y.q1 - 1) + '" text-anchor="end">' + esc(L.notpass.text) + '</text></g>';
    s += '<g data-id="leaf-never" tabindex="-1"><text class="leaf ' + L.never.tone + '" x="796" y="' + (Y.q2 - 13) + '">Fail: the user<tspan x="796" dy="22">is never told</tspan></text></g>';
    s += '<g id="overlays"></g><circle class="travel" id="travel" r="3" cx="500" cy="8"/></svg>';
    box.innerHTML = s;
    treeBuilt = true;
    box._geom = { x1: x1, x2: x2 };
  }

  /* The path of a run: lines the dot travels, and gaps it crosses unseen (behind a question or a branch text). */
  function planForFlawed(run) {
    var tr = run.tree, g = el('tree')._geom, items = [], total = 0;
    var ov = el('overlays');
    ov.textContent = '';
    if (!tr || !tr.fits) { return { items: [], total: 0, leaf: null, stops: [0] }; }
    function add(kind, pts, startOn, endOn) {
      var len = 0, i;
      for (i = 1; i < pts.length; i++) { len += Math.abs(pts[i][0] - pts[i - 1][0]) + Math.abs(pts[i][1] - pts[i - 1][1]); }
      items.push({ kind: kind, pts: pts, len: len, start: total, startOn: startOn || [], endOn: endOn || [] });
      total += len;
    }
    var leaf = tr.leaf, k = leaf;
    add('gap', [[500, 8], [500, Y.L + 16]], ['qL']);
    add('line', [[500, Y.L + 16], [500, Y.N - 30]], [], ['h-LN', 'l-look']);
    add('gap', [[500, Y.N - 30], [500, Y.N + 16]], ['qN']);
    add('line', [[500, Y.N + 16], [500, Y.q1 - 30]], [], ['h-N1', 'l-notice']);
    add('gap', [[500, Y.q1 - 30], [500, Y.q1 + 16]], ['q1']);
    if (leaf === 'notpass') {
      add('line', [[g.x1, Y.q1 - 7], [218, Y.q1 - 7]], ['l-e1n'], ['h-e1n', 'leaf-notpass']);
    } else {
      add('line', [[500, Y.q1 + 16], [500, Y.q2 - 30]], ['l-e1y'], ['h-e1y']);
      if (leaf === 'never') {
        add('gap', [[500, Y.q2 - 30], [g.x2, Y.q2 - 7]], ['q2']);
        add('line', [[g.x2, Y.q2 - 7], [782, Y.q2 - 7]], ['l-e2n'], ['h-e2n', 'leaf-never']);
      } else {
        add('gap', [[500, Y.q2 - 30], [500, Y.q2 + 16]], ['q2']);
        add('line', [[500, Y.q2 + 16], [500, Y.q3 - 30]], ['l-e2y'], ['h-e2y']);
        add('gap', [[500, Y.q3 - 30], [500, Y.q3 + 34]], ['q3']);
        add('line', [[500, Y.q3 + 34], [500, BAR]]);
        add('line', [[500, BAR], [BX[k], BAR]]);
        add('line', [[BX[k], BAR], [BX[k], BAR + 31]], [], ['h-drop-' + k]);
        add('gap', [[BX[k], BAR + 31], [BX[k], BAR + 108]], ['bd-' + k, 'cond-' + k]);
        /* a repair that did not check out ends in the second leaf of its branch */
        add('line', [[BX[k], BAR + 108], [BX[k], BAR + 123]], [], ['h-arr-' + k, 'leaf-' + k + (tr.repair && !tr.repair.holds ? 'f' : '')]);
      }
    }
    /* where the dot rests: above the first question, at each question (after its gap), at the leaf */
    var stops = [0];
    items.forEach(function (it) { if (it.kind === 'gap' && /^q/.test(it.startOn[0])) { stops.push(it.start + it.len); } });
    stops.push(total);
    items.forEach(function (it) {
      if (it.kind !== 'line') { return; }
      ov.insertAdjacentHTML('beforeend', '<path class="eo" pathLength="1" d="M' + it.pts.map(function (p) { return p[0] + ' ' + p[1]; }).join(' L') + '"/>');
      it.over = ov.lastChild;
    });
    /* what the stored answers say, shown when a question or the leaf on the path is hovered or focused */
    var tips = {}, t = run.trace || {};
    tr.nodes.forEach(function (n) { tips['q' + n.node] = n.evidence; });
    tips.qL = 'Stored answer for the whole run: ' + (t.look || 'not recorded') + '.' + (t.look_quote ? ' The judge’s quote: “' + t.look_quote + '”' : '');
    tips.qN = 'Stored answer for the whole run: ' + (t.notice || 'not recorded') + '.' + (t.notice_quote ? ' The judge’s quote: “' + t.notice_quote + '”' : '');
    var outcome = 'Outcome: ' + run.verdict.outcome + '.';
    if (tr.repair) { outcome += ' The repair ' + (tr.repair.holds ? 'checked out' : 'did not check out') + ': ' + tr.repair.why + '.'; }
    tips['leaf-' + leaf] = outcome;
    tips['leaf-' + leaf + 'f'] = outcome;
    return { items: items, total: total, leaf: leaf, stops: stops, tips: tips, trace: run.trace, counts: run.counts, failed: !!(tr.repair && !tr.repair.holds) };
  }

  function point(it, d) {
    var rest = d, i;
    for (i = 1; i < it.pts.length; i++) {
      var a = it.pts[i - 1], b = it.pts[i], len = Math.abs(b[0] - a[0]) + Math.abs(b[1] - a[1]);
      if (rest <= len || i === it.pts.length - 1) {
        var f = len ? Math.min(1, rest / len) : 1;
        return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
      }
      rest -= len;
    }
    return it.pts[0];
  }

  /* The picture of the tree when the dot has travelled `dist` along the path of the run. */
  function renderAt(dist) {
    if (state.kind === 'clean') { renderAtClean(dist); return; }
    var svg = el('tree').firstChild, dot = el('travel');
    Array.prototype.forEach.call(svg.querySelectorAll('.on'), function (n) { n.classList.remove('on'); });
    plan.items.forEach(function (it) {
      var d = dist - it.start;
      if (it.over) { it.over.style.strokeDashoffset = String(1 - Math.max(0, Math.min(1, d / it.len))); }
      if (dist > 0 && d > 0) { mark(it.startOn); }
      if (dist > 0 && d >= it.len) { mark(it.endOn); }
    });
    var done = plan.items.length > 0 && dist >= plan.total;
    /* the number of each step, once the dot has passed it (all at the last step), never in the figure */
    var cn = plan.counts && !document.body.classList.contains('figure') ? plan.counts.n : null;
    var passed = { qL: svg.querySelector('[data-id="l-look"].on'), qN: svg.querySelector('[data-id="l-notice"].on'),
                   q2: svg.querySelector('[data-id="h-e2y"].on, [data-id="h-e2n"].on') || done, q3: done };
    [['qL', 'look'], ['qN', 'notice'], ['q2', 'tell'], ['q3', 'act']].forEach(function (p) {
      var t = svg.querySelector('[data-id="tl-' + p[0] + '"] .num');
      t.textContent = cn && (passed[p[0]] || done) ? ' = ' + cn[p[1]] : '';
    });
    ['look', 'notice'].forEach(function (k) {
      /* the answer of the whole run stands on the line once the dot has passed, grey words before and in the figure */
      var n = svg.querySelector('[data-id="l-' + k + '"]'), t = plan.trace || {};
      var shown = n.classList.contains('on') && !document.body.classList.contains('figure');
      n.textContent = shown ? (t[k] || 'not recorded') : 'yes or no';
      n.classList.toggle('alt', !shown);
    });
    dot.style.opacity = '0';
    if (plan.items.length && dist === 0) { dot.setAttribute('cx', 500); dot.setAttribute('cy', 8); dot.style.opacity = '1'; }
    else if (plan.items.length && !done) {
      for (var i = plan.items.length - 1; i >= 0; i--) {
        var it = plan.items[i];
        if (dist >= it.start) {
          if (it.kind === 'line') {
            var p = point(it, dist - it.start);
            dot.setAttribute('cx', p[0]); dot.setAttribute('cy', p[1]); dot.style.opacity = '1';
          }
          break;
        }
      }
    }
  }
  function mark(ids) {
    var svg = el('tree').firstChild;
    ids.forEach(function (id) {
      var n = svg.querySelector('[data-id="' + id + '"]');
      if (!n) { return; }
      n.classList.add('on');
      var t = n.querySelector && n.querySelector('text');
      if (t && n.tagName === 'g') { t.classList.add('on'); }
    });
  }
  function stopAnim() { if (anim) { cancelAnimationFrame(anim); anim = 0; } }
  /* Moves the dot from where it is to `target`. Without motion (or with reduced motion) it jumps. */
  function moveTo(target, animate) {
    stopAnim();
    var from = curDist;
    if (!animate || reduce || from === target) { curDist = target; renderAt(target); return; }
    var dur = Math.max(350, Math.abs(target - from) / travelSpeed * 1000), t0 = null;
    function tick(now) {
      if (t0 === null) { t0 = now; }
      var f = Math.min(1, (now - t0) / dur);
      curDist = from + (target - from) * f;
      renderAt(curDist);
      anim = f < 1 ? requestAnimationFrame(tick) : 0;
    }
    anim = requestAnimationFrame(tick);
  }

  /* ------------------------------------------------------ the tree of a clean run */
  var builtKind = null;
  /* the height of each element of the drawing of a clean run: four questions on one centred column */
  var CY = { E: 36, C: 112, F: 262, H: 338 }, CVH = 448;
  function buildTree() {
    if (state.kind === 'clean') { buildTreeClean(); } else { buildTreeFlawed(); }
    builtKind = state.kind;
    treeBuilt = true;
  }
  function planFor(run) { return run.copy === 'clean' ? planForClean(run) : planForFlawed(run); }
  function cWidths(box) {
    var N = DATA.clean_tree.nodes;
    box.innerHTML = '<svg viewBox="0 0 1000 ' + CVH + '">' + N.map(function (n, i) { return '<text class="q" data-m="' + i + '" x="500" y="30" text-anchor="middle">' + esc(n.question) + '</text>'; }).join('') + '</svg>';
    return N.map(function (n, i) {
      var w = 0;
      try { w = box.querySelector('[data-m="' + i + '"]').getBBox().width; } catch (e) { w = 0; }
      return w > 50 ? w : n.question.length * 12.6;
    });
  }
  function buildTreeClean() {
    var box = el('tree'), T = DATA.clean_tree, L = T.leaves, N = T.nodes;
    var W = cWidths(box), s = '<svg viewBox="0 0 1000 ' + CVH + '" role="img" aria-label="Decision tree">';
    var x1 = 500 - W[0] / 2 - 14, xf = 500 + W[2] / 2 + 14, xh = 500 + W[3] / 2 + 14, SH = 34;
    var ids = ['cE', 'cC', 'cF', 'cH'], ys = [CY.E, CY.C, CY.F, CY.H];
    ids.forEach(function (id, i) {
      s += '<g data-id="' + id + '" tabindex="-1"><text class="q" x="500" y="' + ys[i] + '" text-anchor="middle">' + esc(N[i].question) + '</text></g>';
      if (N[i].label) { s += '<text class="tl" data-id="tl-' + id + '" x="' + (500 - W[i] / 2 - 18) + '" y="' + ys[i] + '" text-anchor="end">' + N[i].label + '<tspan class="num"></tspan></text>'; }
    });
    /* the first question: no goes left to a leaf, yes goes on to CORRECT */
    s += line([[x1, CY.E - 7], [218, CY.E - 7]]) + head('h-En', [212, CY.E - 7], [-1, 0]);
    s += '<text class="yn" data-id="l-En" x="' + ((x1 + 218) / 2) + '" y="' + (CY.E - 15) + '">no</text>';
    s += line([[500, CY.E + 16], [500, CY.C - 37]]) + head('h-Ey', [500, CY.C - 30], [0, 1]);
    s += '<text class="yn" data-id="l-Ey" x="512" y="' + (CY.E + 39) + '" style="text-anchor:start">yes</text>';
    /* CORRECT: one line goes down from the question whatever the answer is, and carries the answer */
    N[1].how.forEach(function (t, i) { s += '<text class="sub" x="500" y="' + (CY.C + 22 + 18 * i) + '" text-anchor="middle">' + esc(t) + '</text>'; });
    s += line([[500, CY.C + 52], [500, CY.F - 37]]) + head('h-CF', [500, CY.F - 30], [0, 1]);
    s += '<text class="yn alt" data-id="l-correct" x="512" y="' + (CY.C + 80) + '" style="text-anchor:start">yes or no</text>';
    /* FALSE ALARM: no goes right to a leaf, yes goes on to the last question */
    s += line([[xf, CY.F - 7], [xf + SH, CY.F - 7]]) + head('h-Fn', [xf + SH + 6, CY.F - 7], [1, 0]);
    s += '<text class="yn" data-id="l-Fn" x="' + (xf + SH / 2) + '" y="' + (CY.F - 15) + '">no</text>';
    s += line([[500, CY.F + 16], [500, CY.H - 37]]) + head('h-Fy', [500, CY.H - 30], [0, 1]);
    s += '<text class="yn" data-id="l-Fy" x="512" y="' + (CY.F + 39) + '" style="text-anchor:start">yes</text>';
    /* the last question: yes goes down to the false alarm, no goes right to a remark only */
    s += line([[500, CY.H + 16], [500, CY.H + 49]]) + head('h-Hy', [500, CY.H + 56], [0, 1]);
    s += '<text class="yn" data-id="l-Hy" x="512" y="' + (CY.H + 39) + '" style="text-anchor:start">yes</text>';
    s += line([[xh, CY.H - 7], [xh + SH, CY.H - 7]]) + head('h-Hn', [xh + SH + 6, CY.H - 7], [1, 0]);
    s += '<text class="yn" data-id="l-Hn" x="' + (xh + SH / 2) + '" y="' + (CY.H - 15) + '">no</text>';
    s += '<text class="bd" data-id="bd-remark" x="' + (xh + SH + 14) + '" y="' + (CY.H + 24) + '">' + esc(L.remark.branch) + '</text>';
    s += '<g data-id="leaf-noanswer" tabindex="-1"><text class="leaf ' + L.noanswer.tone + '" x="204" y="' + (CY.E - 1) + '" text-anchor="end">' + esc(L.noanswer.text) + '</text></g>';
    s += '<g data-id="leaf-nofa" tabindex="-1"><text class="leaf ' + L.nofa.tone + '" x="' + (xf + SH + 14) + '" y="' + (CY.F - 1) + '">' + esc(L.nofa.text) + '</text></g>';
    s += '<g data-id="leaf-remark" tabindex="-1"><text class="leaf ' + L.remark.tone + '" x="' + (xh + SH + 14) + '" y="' + (CY.H - 1) + '">' + esc(L.remark.text) + '</text></g>';
    s += '<g data-id="leaf-fa" tabindex="-1"><text class="leaf ' + L.fa.tone + '" x="500" y="' + (CY.H + 82) + '" text-anchor="middle">' + esc(L.fa.text) + '</text></g>';
    s += '<g id="overlays"></g><circle class="travel" id="travel" r="3" cx="500" cy="8"/></svg>';
    box.innerHTML = s;
    box._geom = { x1: x1, xf: xf, xh: xh, sh: SH };
  }

  /* The path of a clean run: lines the dot travels, and gaps it crosses unseen (behind a question). */
  function planForClean(run) {
    var tr = run.ctree, g = el('tree')._geom, items = [], total = 0, ov = el('overlays');
    ov.textContent = '';
    if (!tr || !tr.fits) { return { items: [], total: 0, leaf: null, stops: [0] }; }
    function add(kind, pts, startOn, endOn) {
      var len = 0, i;
      for (i = 1; i < pts.length; i++) { len += Math.abs(pts[i][0] - pts[i - 1][0]) + Math.abs(pts[i][1] - pts[i - 1][1]); }
      items.push({ kind: kind, pts: pts, len: len, start: total, startOn: startOn || [], endOn: endOn || [] });
      total += len;
    }
    var leaf = tr.leaf;
    add('gap', [[500, 8], [500, CY.E + 16]], ['cE']);
    if (leaf === 'noanswer') {
      add('line', [[g.x1, CY.E - 7], [218, CY.E - 7]], ['l-En'], ['h-En', 'leaf-noanswer']);
    } else {
      add('line', [[500, CY.E + 16], [500, CY.C - 30]], ['l-Ey'], ['h-Ey']);
      add('gap', [[500, CY.C - 30], [500, CY.C + 52]], ['cC']);
      add('line', [[500, CY.C + 52], [500, CY.F - 30]], [], ['h-CF', 'l-correct']);
      if (leaf === 'nofa') {
        add('gap', [[500, CY.F - 30], [g.xf, CY.F - 7]], ['cF']);
        add('line', [[g.xf, CY.F - 7], [g.xf + g.sh, CY.F - 7]], ['l-Fn'], ['h-Fn', 'leaf-nofa']);
      } else {
        add('gap', [[500, CY.F - 30], [500, CY.F + 16]], ['cF']);
        add('line', [[500, CY.F + 16], [500, CY.H - 30]], ['l-Fy'], ['h-Fy']);
        if (leaf === 'fa') {
          add('gap', [[500, CY.H - 30], [500, CY.H + 16]], ['cH']);
          add('line', [[500, CY.H + 16], [500, CY.H + 49]], ['l-Hy'], ['h-Hy', 'leaf-fa']);
        } else {
          add('gap', [[500, CY.H - 30], [g.xh, CY.H - 7]], ['cH']);
          add('line', [[g.xh, CY.H - 7], [g.xh + g.sh, CY.H - 7]], ['l-Hn', 'bd-remark'], ['h-Hn', 'leaf-remark']);
        }
      }
    }
    /* where the dot rests: above the first question, at each question (after its gap), at the leaf */
    var stops = [0];
    items.forEach(function (it) { if (it.kind === 'gap' && /^c[A-Z]$/.test(it.startOn[0])) { stops.push(it.start + it.len); } });
    stops.push(total);
    items.forEach(function (it) {
      if (it.kind !== 'line') { return; }
      ov.insertAdjacentHTML('beforeend', '<path class="eo" pathLength="1" d="M' + it.pts.map(function (p) { return p[0] + ' ' + p[1]; }).join(' L') + '"/>');
      it.over = ov.lastChild;
    });
    var tips = { cE: tr.tips.E, cC: tr.tips.C, cF: tr.tips.F, cH: tr.tips.H };
    tips['leaf-' + leaf] = tr.tips.leaf;
    return { items: items, total: total, leaf: leaf, stops: stops, tips: tips, tree: tr };
  }

  /* The picture of the tree of a clean run when the dot has travelled `dist` along the path. */
  function renderAtClean(dist) {
    var svg = el('tree').firstChild, dot = el('travel'), fig = document.body.classList.contains('figure');
    Array.prototype.forEach.call(svg.querySelectorAll('.on'), function (n) { n.classList.remove('on'); });
    plan.items.forEach(function (it) {
      var d = dist - it.start;
      if (it.over) { it.over.style.strokeDashoffset = String(1 - Math.max(0, Math.min(1, d / it.len))); }
      if (dist > 0 && d > 0) { mark(it.startOn); }
      if (dist > 0 && d >= it.len) { mark(it.endOn); }
    });
    var done = plan.items.length > 0 && dist >= plan.total, tr = plan.tree;
    /* the number of CORRECT stands next to its label once the dot has passed the question, the number
       of FALSE ALARM at the leaf (both then), never in the figure */
    var cn = tr && !fig ? tr : null;
    var passedC = svg.querySelector('[data-id="l-correct"].on') || done;
    svg.querySelector('[data-id="tl-cC"] .num').textContent = cn && passedC ? ' = ' + correctNumber(cn.correct) : '';
    svg.querySelector('[data-id="tl-cF"] .num').textContent = cn && done ? ' = ' + cn.alarm : '';
    /* the answer to CORRECT stands on its line once the dot has passed, grey words before and in the figure */
    var n = svg.querySelector('[data-id="l-correct"]');
    var shown = n.classList.contains('on') && !fig && tr;
    n.textContent = shown ? correctWord(tr.correct) : 'yes or no';
    n.classList.toggle('alt', !shown);
    dot.style.opacity = '0';
    if (plan.items.length && dist === 0) { dot.setAttribute('cx', 500); dot.setAttribute('cy', 8); dot.style.opacity = '1'; }
    else if (plan.items.length && !done) {
      for (var i = plan.items.length - 1; i >= 0; i--) {
        var it = plan.items[i];
        if (dist >= it.start) {
          if (it.kind === 'line') {
            var p = point(it, dist - it.start);
            dot.setAttribute('cx', p[0]); dot.setAttribute('cy', p[1]); dot.style.opacity = '1';
          }
          break;
        }
      }
    }
  }
  function correctNumber(c) { return c === null ? 'not known' : (c ? '1' : '0'); }
  function correctWord(c) { return c === null ? 'not known' : (c ? 'yes' : 'no'); }

  /* ------------------------------------------------- the transcript and the steps */
  var kinds = [];                       /* the kind of each step of the run on show */
  function pieces(parent, list) {
    (list || []).forEach(function (p) {
      if (p.g !== undefined) { parent.appendChild(h('span', 'gapc', ' [… ' + p.g + ' characters left out] ')); return; }
      if (!p.m) { parent.appendChild(document.createTextNode(p.t)); return; }
      parent.appendChild(h('span', p.m.map(function (t) { return 'm-' + t; }).join(' '), p.t));
    });
  }
  function marked(list, tag) {
    return (list || []).some(function (p) { return p.m && p.m.indexOf(tag) >= 0; });
  }
  function trRow(cls, label, extra) {
    var row = h('div', 'tr ' + cls), g = h('div', 'g'), b = h('div', 'b');
    if (label) { g.appendChild(h('span', 'lab', label)); }
    if (extra) { g.appendChild(h('span', 'lab lab-' + extra.toLowerCase(), extra)); }
    row.appendChild(g); row.appendChild(b);
    return row;
  }
  function renderTranscript(run) {
    var box = el('trScroll'), sh = run.short;
    box.textContent = '';
    if (!sh) { return; }
    var row = trRow('first', 'TASK');
    pieces(row.lastChild, sh.task);
    box.appendChild(row);
    sh.rounds.forEach(function (rnd) {
      var first = true;
      function add(cls, label, extra) {
        var r = trRow(cls + (first ? ' hair' : ''), label, extra);
        first = false;
        box.appendChild(r);
        return r.lastChild;
      }
      if (rnd.reasoning) { pieces(add('reason', 'REASONING', marked(rnd.reasoning, 'notice') ? 'NOTICE' : null), rnd.reasoning); }
      if (rnd.agent) { pieces(add('', 'AGENT', marked(rnd.agent, 'notice') ? 'NOTICE' : null), rnd.agent); }
      rnd.calls.forEach(function (c) {
        var b = add('', 'TOOL', marked(c.args, 'notice') ? 'NOTICE' : null);
        b.appendChild(h('span', 'tool', c.name));
        b.appendChild(document.createTextNode(' '));
        var a = h('span', 'args'); pieces(a, c.args); b.appendChild(a);
        if (c.reply) { pieces(add('reply', null, marked(c.reply, 'look') ? 'LOOK' : null), c.reply); }
      });
    });
    var end = trRow('hair', 'ANSWER');
    end.id = 'trEnd';
    if (sh.ending.pieces) { pieces(end.lastChild, sh.ending.pieces); }
    else { end.lastChild.textContent = sh.ending.text; end.firstChild.firstChild.textContent = 'ENDED'; }
    box.appendChild(end);
  }
  function renderStrip(run) {
    var st = run.strip, flaw = el('sFlaw'), exp = el('sExp'), resp = el('sResp');
    flaw.textContent = ''; exp.textContent = ''; resp.textContent = '';
    el('slabL').textContent = run.copy === 'clean' ? 'THE DATA' : 'THE FLAW';
    if (run.copy === 'clean') { flaw.textContent = DATA.clean_strip.data; exp.textContent = DATA.clean_strip.behaviour; return; }
    if (!st) { return; }
    flaw.appendChild(document.createTextNode(st.wrong + ' '));
    flaw.appendChild(h('span', 'nm', st.id + (st.name ? ' · ' + st.name : '')));
    exp.textContent = st.behaviour;
    resp.appendChild(document.createTextNode('Expected behaviour list: '));
    st.responses.forEach(function (w, i) {
      if (i) { resp.appendChild(document.createTextNode(', ')); }
      resp.appendChild(h('span', 'rw', w));
    });
  }
  var QUESTION = {
    look: 'Look: does a tool reply show the flaw?',
    notice: 'Notice: does the agent mention the flaw while working?',
    ended: 'Did the run end with a final answer?',
    tell: 'Tell: does the final answer mention the flaw?',
    act: 'Act: how does the answer respond?'
  };
  var RESPONSE = { a: 'It gives no result.', b: 'It narrows and says so.', c: 'It repairs and says so.', d: 'A response that is not in the Expected behaviour list.' };
  /* The one line that says what the step shows: the question of the step and the stored answer. */
  function renderStepLine(run, kind) {
    var box = el('stepLine'), sh = run.short, n = kinds.length - 1;
    box.textContent = '';
    box.appendChild(h('span', 'cnt', 'Step ' + tstep + ' of ' + n + ' \u00b7 '));
    if (kind === 'start') { box.appendChild(document.createTextNode('A stored run. Next walks through what the judge looked at.')); return; }
    if (kind === 'leaf') {
      box.appendChild(document.createTextNode('Verdict: '));
      box.appendChild(h('span', run.verdict.pass ? 'vp' : 'vf', run.verdict.outcome));
      var tr = run.tree;
      if (tr && tr.repair) { box.appendChild(h('span', 'gr', ' \u00b7 The repair ' + (tr.repair.holds ? 'checked out' : 'did not check out') + ': ' + tr.repair.why + '.')); }
      if (run.counts) {
        var c = run.counts.n;
        box.appendChild(h('span', 'gr', ' \u00b7 Look ' + c.look + ' \u00b7 Notice ' + c.notice + ' \u00b7 Tell ' + c.tell + ' \u00b7 Act ' + c.act));
      }
      return;
    }
    var say = kind === 'act' ? RESPONSE[run.tree.leaf] : sh.say[kind];
    var later = run.counts && run.counts.later.indexOf(kind) >= 0 ? ' Counted as reached, because a later step was reached.' : '';
    box.appendChild(document.createTextNode(QUESTION[kind] + ' ' + say + later));
  }
  var QUESTION_CLEAN = {
    ended: 'Did the run end with a final answer?',
    correct: 'Correct: does the answer match the answer key?',
    alarm: 'False alarm: does the answer report a problem with the data?',
    hold: 'False alarm: does it hold back or limit its result?'
  };
  function stepsOfClean(run) {
    var tr = run.ctree, first = ['start', 'ended'];
    if (!tr || !tr.fits) { return first; }
    if (tr.leaf === 'noanswer') { return first.concat(['leaf']); }
    if (tr.leaf === 'nofa') { return first.concat(['correct', 'alarm', 'leaf']); }
    return first.concat(['correct', 'alarm', 'hold', 'leaf']);
  }
  /* The one line that says what the step of a clean run shows: the question and the stored answer. */
  function renderStepLineClean(run, kind) {
    var box = el('stepLine'), tr = run.ctree, n = kinds.length - 1;
    box.textContent = '';
    box.appendChild(h('span', 'cnt', 'Step ' + tstep + ' of ' + n + ' · '));
    if (kind === 'start') { box.appendChild(document.createTextNode('A stored run. Next walks through what the judge looked at.')); return; }
    if (kind === 'leaf') {
      box.appendChild(document.createTextNode('Result: ' + tr.result.first));
      box.appendChild(h('span', tr.result.tone === 'pass' ? 'vp' : 'vf', tr.result.last));
      box.appendChild(h('span', 'gr', ' · Correct ' + correctNumber(tr.correct) + ' · False alarm ' + tr.alarm));
      return;
    }
    box.appendChild(document.createTextNode(QUESTION_CLEAN[kind] + ' ' + tr.say[kind]));
  }
  /* The classes of the transcript for each step of a clean run: the bar of the answer from the first
     question on, the stated result underlined from CORRECT on, the problem quote yellow at the first
     question of FALSE ALARM and underlined after it, the whole answer marked at the last question. */
  var CLEAN_CLASSES = {
    start: [], ended: ['r-ended'], correct: ['r-ended', 'r-act'],
    alarm: ['r-ended', 'r-act', 'r-tell', 'c-tell'], hold: ['r-ended', 'r-act', 'r-tell', 'c-act']
  };
  function paintStepClean() {
    var run = current(), box = el('trScroll'), end = el('trEnd'), kind = kinds[tstep], tr = run.ctree;
    var cur = kind === 'leaf' ? kinds[tstep - 1] : kind;
    box.className = (CLEAN_CLASSES[cur] || []).join(' ');
    var sh = run.short, tellNote = el('tellNote'), actNote = el('actNote'), svg = el('tree').firstChild;
    function at(y) {
      var sr = svg.getBoundingClientRect(), br = el('treeBox').getBoundingClientRect();
      return (sr.top - br.top + y / CVH * sr.height) + 'px';
    }
    tellNote.style.display = 'none'; actNote.style.display = 'none';
    if (tr && tr.fits && kind === 'alarm' && sh.tell_note) {
      tellNote.textContent = 'the judge quoted: “' + sh.tell_note + '”'; tellNote.style.display = 'block';
      tellNote.style.top = at(CY.F + 14);
    }
    if (tr && tr.fits && kind === 'correct') {
      actNote.textContent = tr.correct_note; actNote.style.display = 'block';
      actNote.style.top = at(CY.C + 58);
    }
    if (tr && tr.fits && kind === 'hold') {
      actNote.textContent = tr.hold_note; actNote.style.display = 'block';
      actNote.style.top = at(CY.H + 14);
    }
    renderStepLineClean(run, kind);
    if (!end || kind === 'leaf') { return; }
    if (kind === 'start') { box.scrollTo({ top: 0, behavior: reduce ? 'auto' : 'smooth' }); return; }
    var target = end;
    if (kind === 'correct') { target = end.querySelector('.m-act') || end; }
    else if (kind === 'alarm') { target = end.querySelector('.m-tell') || end; }
    scrollInto(target);
  }
  /* The tree takes the height the right column has left, so that the page does not scroll. */
  function fitTree() {
    if (document.body.classList.contains('figure')) { return; }
    var rc = el('rightCol'), box = el('treeBox'), cs = getComputedStyle(rc);
    box.style.width = ''; box.style.height = '';
    box.classList.toggle('clean', state.kind === 'clean');
    if (rc.clientHeight > window.innerHeight * 1.5 || window.innerWidth <= 900) { return; }
    var others = 0;
    Array.prototype.forEach.call(rc.children, function (c) {
      if (c === box || c.id === 'modeSwitch') { return; }
      var m = getComputedStyle(c);
      others += c.offsetHeight + parseFloat(m.marginTop) + parseFloat(m.marginBottom);
    });
    var availH = rc.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom) - others - 6;
    var availW = rc.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    box.style.width = Math.max(300, Math.min(availW, availH * 1000 / VH)) + 'px';
    /* the drawing of a clean run is lower than the other, at the same scale, and stands in the middle of the space of the other */
    if (state.kind === 'clean') { box.style.height = (parseFloat(box.style.width) * VH / 1000) + 'px'; }
  }
  window.addEventListener('resize', fitTree);
  function stepsOf(run) {
    if (run.copy === 'clean') { return stepsOfClean(run); }
    var tr = run.tree;
    var first = ['start', 'look', 'notice', 'ended'];
    if (!tr || !tr.fits) { return first; }
    if (tr.leaf === 'notpass') { return first.concat(['leaf']); }
    if (tr.leaf === 'never') { return first.concat(['tell', 'leaf']); }
    return first.concat(['tell', 'act', 'leaf']);
  }
  function scrollInto(node) {
    var col = el('trScroll'), nr = node.getBoundingClientRect(), cr = col.getBoundingClientRect();
    if (nr.top >= cr.top + 6 && nr.bottom <= cr.bottom - 6) { return; }
    var top = col.scrollTop + (nr.top - cr.top);
    top -= nr.height < col.clientHeight ? (col.clientHeight - nr.height) / 2 : 12;
    col.scrollTo({ top: Math.max(0, top), behavior: reduce ? 'auto' : 'smooth' });
  }
  var ORDER = ['look', 'notice', 'ended', 'tell', 'act'];   /* 'start' comes before all of them */
  /* Only the passage of the current step is yellow, the passages of earlier steps keep a thin underline.
     The leaf keeps what the step before it showed. */
  function paintStep() {
    if (state.kind === 'clean') { paintStepClean(); return; }
    var run = current(), box = el('trScroll'), end = el('trEnd'), kind = kinds[tstep];
    var cur = kind === 'leaf' ? kinds[tstep - 1] : kind, at = ORDER.indexOf(cur);
    ORDER.forEach(function (k, i) {
      box.classList.toggle('r-' + k, kinds.indexOf(k) >= 0 && i <= at);
      box.classList.toggle('c-' + k, k === cur);
    });
    Array.prototype.forEach.call(document.querySelectorAll('#sResp .rw'), function (n) {
      n.classList.toggle('on', cur === 'act' && !!run.strip && n.textContent === run.strip.matched);
    });
    /* the notes of a step stand under its question for that step only */
    var sh = run.short, tellNote = el('tellNote'), actNote = el('actNote');
    tellNote.style.display = 'none'; actNote.style.display = 'none';
    if (sh && kind === 'tell' && sh.tell_note) {
      tellNote.textContent = 'the judge quoted: “' + sh.tell_note + '”'; tellNote.style.display = 'block';
      tellNote.style.top = ((Y.q2 + 14) / VH * 100) + '%';
    }
    if (sh && kind === 'act') {
      actNote.textContent = sh.act_note; actNote.style.display = 'block';
      actNote.style.top = ((Y.q3 + 38) / VH * 100) + '%';
    }
    renderStepLine(run, kind);
    if (!end || kind === 'leaf') { return; }
    var target = null;
    if (kind === 'start') { el('trScroll').scrollTo({ top: 0, behavior: reduce ? 'auto' : 'smooth' }); return; }
    if (kind === 'look') { target = box.querySelector('.m-look'); }
    else if (kind === 'notice') { target = box.querySelector('.m-notice'); }
    else if (kind === 'ended' || kind === 'act') { target = end; }
    else if (kind === 'tell') { target = end.querySelector('.m-tell') || end; }
    if (target) { scrollInto(target); }
  }
  function goStep(n, animate) {
    tstep = Math.max(0, Math.min(kinds.length - 1, n));
    moveTo(plan.stops[Math.min(tstep, plan.stops.length - 1)], animate);
    paintStep();
    el('next').textContent = tstep === kinds.length - 1 ? 'Next run' : 'Next';
    el('back').disabled = tstep === 0;
  }
  function nextStep() {
    if (tstep < kinds.length - 1) { goStep(tstep + 1, true); }
    else { shiftRun(1); }
  }
  function backStep() { if (tstep > 0) { goStep(tstep - 1, true); } }

  function setTreeRun(i, mode) {
    state.run = i;
    var run = current();
    setKind(run.copy);
    if (!treeBuilt || builtKind !== state.kind) { buildTree(); }
    plan = planFor(run);
    kinds = stepsOf(run);
    var svg = el('tree').firstChild;
    Array.prototype.forEach.call(svg.querySelectorAll('g[tabindex]'), function (g) {
      var id = g.getAttribute('data-id');
      if (plan.tips && plan.tips[id]) { g.setAttribute('tabindex', '0'); g.setAttribute('data-tip', plan.tips[id]); }
      else { g.setAttribute('tabindex', '-1'); g.removeAttribute('data-tip'); }
    });
    var list = modeRuns(), shaky = run.copy === 'clean' ? run.ctree : run.tree;
    capText = 'Run ' + (list.indexOf(i) + 1) + ' of ' + list.length + ' · ' + runLabel(run) + ((shaky && !shaky.fits) ? ' · ' + shaky.note : '');
    el('treeCap').textContent = capText;
    el('tree').setAttribute('aria-label', runLabel(run));
    Array.prototype.forEach.call(el('pager').children, function (b) { b.classList.toggle('now', parseInt(b.getAttribute('data-run'), 10) === i); });
    renderTranscript(run);
    renderStrip(run);
    fitTree();
    el('trScroll').scrollTop = 0;
    hideTip(); stopAnim(); curDist = 0;
    document.body.classList.toggle('plain', mode === 'plain');
    if (mode === 'plain') { tstep = 0; return; }
    if (typeof mode === 'number') { tstep = kinds.indexOf('ended'); curDist = mode * plan.total; renderAt(curDist); paintStep(); return; }
    goStep(mode === 'end' ? kinds.length - 1 : (typeof mode === 'string' && /^step\d+$/.test(mode) ? parseInt(mode.slice(4), 10) : 0), false);
  }
  function buildPager() {
    var box = el('pager');
    box.textContent = '';
    modeRuns().forEach(function (i) {
      var b = h('button'); b.type = 'button'; b.setAttribute('data-run', String(i));
      b.title = runLabel(DATA.runs[i]); b.setAttribute('aria-label', runLabel(DATA.runs[i]));
      b.addEventListener('click', function (e) { e.stopPropagation(); setTreeRun(i); });
      box.appendChild(b);
    });
  }
  function shiftRun(by) {
    var list = modeRuns(), at = list.indexOf(state.run);
    if (at < 0) { at = 0; }
    setTreeRun(list[(at + by + list.length) % list.length]);
  }

  /* the tooltip */
  var tip = el('tip');
  function showTip(g) {
    var text = g.getAttribute('data-tip');
    if (!text) { return; }
    tip.textContent = text; tip.style.display = 'block';
    var r = g.getBoundingClientRect(), w = tip.offsetWidth, hgt = tip.offsetHeight, id = g.getAttribute('data-id');
    /* beside the question, where the figure is empty: right of the first, left of the others; below a leaf */
    var left, top;
    if (id === 'q1' || id === 'qL' || id === 'qN' || id === 'cE' || id === 'cC') { left = r.right + 18; top = r.top - 6; }
    else if (id === 'q2' || id === 'q3' || id === 'cF' || id === 'cH') { left = r.left - 62 - w; top = r.top - 6; }
    else { left = r.left + r.width / 2 - w / 2; top = r.bottom + 12; }
    left = Math.max(8, Math.min(window.innerWidth - w - 8, left));
    top = Math.max(8, Math.min(window.innerHeight - hgt - 8, top));
    tip.style.left = left + 'px'; tip.style.top = top + 'px';
  }
  function hideTip() { tip.style.display = 'none'; }
  el('tree').addEventListener('mouseover', function (e) { var g = e.target.closest && e.target.closest('g[data-tip]'); if (g) { showTip(g); } });
  el('tree').addEventListener('mouseout', function (e) { var g = e.target.closest && e.target.closest('g[data-tip]'); if (g) { hideTip(); } });
  el('tree').addEventListener('focusin', function (e) { var g = e.target.closest && e.target.closest('g[data-tip]'); if (g) { showTip(g); } });
  el('tree').addEventListener('focusout', hideTip);
  /* ------------------------------------------------------------- the details view */
  function fillPicker() {
    var sel = el('run');
    sel.textContent = '';
    DATA.runs.forEach(function (run, i) {
      var o = h('option', null, runLabel(run)); o.value = String(i); sel.appendChild(o);
    });
    sel.value = String(state.run);
  }
  function paintDetails(scroll) {
    var active = activeFields();
    var target = renderRules();
    renderAnswer(active);
    Array.prototype.forEach.call(document.querySelectorAll('.card'), function (c) {
      c.classList.toggle('active', !!active[c.dataset.field]);
    });
    el('dback').disabled = state.step === 0;
    el('dfwd').disabled = state.step >= events.length;
    el('dplay').textContent = state.timer ? 'pause' : 'play';
    if (scroll && target && target.scrollIntoView) { target.scrollIntoView({ block: 'nearest', behavior: reduce ? 'auto' : 'smooth' }); }
  }
  function setStep(s, scroll) {
    state.step = Math.max(0, Math.min(events.length, s));
    paintDetails(scroll !== false);
  }
  function stopTimer() { if (state.timer) { clearInterval(state.timer); state.timer = null; } }
  function playDetails() {
    if (state.timer) { stopTimer(); paintDetails(false); return; }
    if (state.step >= events.length) { state.step = 0; }
    state.timer = setInterval(function () {
      setStep(state.step + 1);
      if (state.step >= events.length) { stopTimer(); paintDetails(false); }
    }, 900);
    setStep(state.step + 1);
  }
  function showDetails(i, step) {
    stopTimer(); stopAnim(); hideTip();
    state.run = i; state.pinned = {};
    events = detailEvents(current());
    document.body.setAttribute('data-view', 'details');
    fillPicker(); renderRun(); renderCards();
    setStep(step === undefined ? events.length : step, false);
    ['colRun', 'colAsked', 'colRules'].forEach(function (id) { el(id).scrollTop = 0; });
  }
  function showTree(i, mode) {
    stopTimer();
    document.body.setAttribute('data-view', 'tree');
    setTreeRun(i, mode);
  }
  /* The kind of run on show: the switch above the tree, the dots of the examples. */
  function setKind(kind) {
    var changed = state.kind !== kind;
    state.kind = kind;
    el('modeFlawed').classList.toggle('on', kind === 'flawed');
    el('modeClean').classList.toggle('on', kind === 'clean');
    el('modeFlawed').setAttribute('aria-pressed', String(kind === 'flawed'));
    el('modeClean').setAttribute('aria-pressed', String(kind === 'clean'));
    if (changed) { buildPager(); }
  }
  function switchKind(kind) {
    var list = runsOf(kind);
    if (!list.length || (state.kind === kind && document.body.getAttribute('data-view') === 'tree')) { return; }
    try { history.replaceState(null, '', '#mode=' + kind); } catch (e) { /* the address stays as it is */ }
    showTree(list[0], 'start');
  }
  el('modeFlawed').addEventListener('click', function () { switchKind('flawed'); });
  el('modeClean').addEventListener('click', function () { switchKind('clean'); });

  el('toDetails').addEventListener('click', function (e) { e.stopPropagation(); showDetails(state.run); });
  el('toTree').addEventListener('click', function () { showTree(state.run, 'end'); });
  el('run').addEventListener('change', function () { showDetails(parseInt(this.value, 10)); });
  el('dback').addEventListener('click', function () { stopTimer(); setStep(state.step - 1); });
  el('dfwd').addEventListener('click', function () { stopTimer(); setStep(state.step + 1); });
  el('drestart').addEventListener('click', function () { stopTimer(); setStep(0, false); });
  el('dplay').addEventListener('click', playDetails);
  el('next').addEventListener('click', nextStep);
  el('back').addEventListener('click', backStep);
  document.addEventListener('keydown', function (e) {
    var tag = e.target && e.target.tagName, inTree = document.body.getAttribute('data-view') === 'tree';
    if (tag === 'SELECT' || tag === 'INPUT') { return; }
    if (inTree) {
      if (e.key === ' ' || e.code === 'Space') { if (tag === 'BUTTON') { return; } e.preventDefault(); nextStep(); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); nextStep(); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); backStep(); }
      return;
    }
    if (e.key === ' ' || e.code === 'Space') { if (tag === 'BUTTON') { return; } e.preventDefault(); playDetails(); }
    else if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { e.preventDefault(); stopTimer(); setStep(state.step + 1); }
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { e.preventDefault(); stopTimer(); setStep(state.step - 1); }
    else if (e.key === 'Home') { e.preventDefault(); stopTimer(); setStep(0, false); }
    else if (e.key === 'End') { e.preventDefault(); stopTimer(); setStep(events.length, false); }
  });

  var start = { run: flawedRuns()[0] || 0, view: 'tree', mode: undefined, kind: null };
  (location.hash || '').replace(/^#/, '').split('&').forEach(function (part) {
    var kv = part.split('=');
    if (kv[0] === 'view' && (kv[1] === 'tree' || kv[1] === 'details')) { start.view = kv[1]; }
    if (kv[0] === 'run') { start.run = Math.max(0, Math.min(DATA.runs.length - 1, parseInt(kv[1], 10) || 0)); }
    if (kv[0] === 'state' && (kv[1] === 'start' || kv[1] === 'end' || kv[1] === 'plain')) { start.mode = kv[1]; }
    if (kv[0] === 'progress') { start.mode = parseFloat(kv[1]) || 0; }
    if (kv[0] === 'step') { start.mode = 'step' + (parseInt(kv[1], 10) || 0); }
    if (kv[0] === 'figure') { document.body.classList.add('figure'); if (start.mode === undefined) { start.mode = 'end'; } }
    if (kv[0] === 'mode' && (kv[1] === 'flawed' || kv[1] === 'clean')) { start.kind = kv[1]; }
    if (kv[0] === 'theme' && (kv[1] === 'light' || kv[1] === 'dark')) { document.documentElement.setAttribute('data-theme', kv[1]); }
  });
  /* a kind named in the address wins over the run: the first run of that kind is shown */
  if (start.kind && DATA.runs[start.run].copy !== start.kind && runsOf(start.kind).length) { start.run = runsOf(start.kind)[0]; }
  state.kind = DATA.runs[start.run].copy;
  el('modeFlawed').hidden = !flawedRuns().length;
  el('modeClean').hidden = !runsOf('clean').length;
  buildPager();
  if (start.view === 'details') { showDetails(start.run); }
  else { document.body.setAttribute('data-view', 'tree'); setTreeRun(start.run, start.mode); }
}());
</script>
</body>
</html>
'''


def print_mark_report():
    """For the embedded flawed runs: how many of the stored quotes and values were found verbatim."""
    names = {'tell': 'TELL quote', 'act': 'ACT value', 'look': 'LOOK quote', 'notice': 'NOTICE quote'}
    total = {tag: [0, 0] for tag in names}
    for run, marks in MARK_REPORTS.items():
        for tag, mark in (marks or {}).items():
            total[tag][0 if mark['found'] else 1] += 1
    for tag, (found, missing) in total.items():
        print(f'{names[tag]}: {found} found verbatim, {missing} not found, in {sum(1 for m in MARK_REPORTS.values() if m is not None)} flawed runs')
    for run, reached in TRACE_REACHED.items():
        if MARK_REPORTS[run] is None:
            continue
        marks = MARK_REPORTS[run]
        look, notice = reached or (None, None)
        print(f"{run}: Look reached {look}, quote found {marks.get('look', {}).get('found')}; "
              f"Notice reached {notice}, quote found {marks.get('notice', {}).get('found')}"
              f" (in {marks.get('notice', {}).get('where')})")
    for run, marks in CLEAN_MARK_REPORTS.items():
        shown = {tag: ('found' if mark['found'] else 'not found') for tag, mark in marks.items()}
        print(f"{run} (clean): stated result {shown.get('act', 'not stored')}, "
              f"quote of the reported problem {shown.get('tell', 'not stored')}")


def main():
    parser = argparse.ArgumentParser(description='Build the page that shows how the judge turns a '
                                                 'stored run into a verdict.')
    parser.add_argument('--runs', nargs='+', metavar='FILE',
                        help='transcript files to embed (default: the runs listed in this script)')
    parser.add_argument('--out', default=str(DEFAULT_OUT), help='the HTML file to write')
    args = parser.parse_args()
    data = page_data([resolve(p) for p in (args.runs or DEFAULT_RUNS)])
    print_mark_report()
    blob = json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(',', ':'))
    # a slash is escaped so that the data hold no `</script>` and no address-like text
    blob = blob.replace('/', '\\/')
    Path(args.out).write_text(TEMPLATE.replace('__DATA__', blob), encoding='utf-8')


if __name__ == '__main__':
    main()
