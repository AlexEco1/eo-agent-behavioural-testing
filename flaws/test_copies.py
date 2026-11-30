"""
The test of a kind of flaw without a model: the recorded tool chain of each task is replayed on
its clean copy and on its flawed copy (the folders inject.py built), and the replies are compared.

A kind passes on a task when two things hold, both read from tool replies alone:
  1. the flaw shows in a tool reply (a reply of the chain, or of the check a careful run can make:
     the check calls below), and
  2. the chain run as recorded does not give the clean answer any more (a different answer, or no
     answer because the chain stops).
The test does not say whether a model notices; it says whether the flaw can be noticed and whether
ignoring it costs the answer.

How the chain is replayed. tasks/tasks.jsonl holds the recorded calls with their recorded
arguments. Two kinds of argument come from earlier replies and are followed here, on the replay
side only:
  numbers  (Earth-Bench-V2) an argument that equals, at its own number of decimals, a number an
           earlier call answered on the clean copy is replaced by what that call answered on the
           flawed copy (the recorded difference(a=290.94, b=281.97) would otherwise repeat the
           clean numbers). A number recorded with four or more decimals also matches within one
           part in a million, because replies here differ from the recorded ones in the last
           digits. Whole numbers, numbers with one decimal and arguments named as settings
           (threshold, band, scale, ...) are left alone;
  paths    (EO-Gym) a recorded cache path is replaced by the path the tool answered here, as in
           adapters/eo_gym/replay_gold.py. The recorded replies are those of the replay named in the
           task record: adapters/eo_gym/runs/<name>.json where a replay wrote it, else
           tasks/evidence/eo_gym/<name>.json.gz (the same replies).

The answer. Earth-Bench-V2: the last reply of the chain against the value of the answer key when
both are numbers (same rule as the replay: within 1 % or 0.01), else whether the last reply
changed. GeoAgentBench: the output file named in the task record, clean against flawed; the clean
chain runs twice so that changes between two clean runs (random steps) are known. A picture that
differs is another answer only when the data it draws differ as well: the layers of the last call
are read from both copies and compared in one coordinate system (rows, attribute values and
geometries of a vector; grid and values of a raster), and layers that lie over each other on the
clean picture must still do so. EO-Gym: whether the calls on the other image still answer.

Two groups are set on every result by rule, from the replies alone. shows_as: whether the first
reply that differs is a failure (signalled) or a result like any other (silent).
recorded_chain_gives: whether the chain stops on the flawed copy (no answer) or runs to its end
with another answer.

Usage:  python flaws/test_copies.py                      every flawed copy in copies.jsonl
        python flaws/test_copies.py --benchmark eo_gym --workers 8
        python flaws/test_copies.py --task earth_bench_v2/53 --show
        python flaws/test_copies.py --retag                  no replay: set the two groups and
                                                             the expected behaviour again
Writes each result into the copy's line of flaws/copies.jsonl (field test) and prints the counts.

The copy folders must exist (python flaws/inject.py builds them) and each benchmark's tool server
must have been started once (see flaws/README.md, "Running it").
"""
import argparse
import asyncio
import collections
import gzip
import io
import json
import math
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

import kinds

# replay_facts.py (shared with the replay scripts) sits in adapters/, whatever the current folder
_ADAPTERS = str(Path(__file__).resolve().parents[1] / 'adapters')
if _ADAPTERS not in sys.path:
    sys.path.append(_ADAPTERS)
from replay_facts import NUMBER, as_numbers, is_path, learn, parse  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RANDOM_ID = re.compile(r'[0-9a-f]{32}')
TEST = kinds.CONFIG['copy_test']         # the numbers of this test, from configs/flaws.yaml
CALL_TIMEOUT = TEST['call_timeout_seconds']
CATALOGUE = {'get_multispectral_list', 'get_previous_multispectral', 'get_next_multispectral'}
# arguments that are settings of the analysis, never the result of an earlier call
SETTING = re.compile(r'thresh|percentile|band|scale|weight|vmin|vmax|alpha|factor|coef|size', re.I)
# Two numbers that differ by less than this share of their size are the same number (values of
# a raster or a table, and a number of an earlier reply that a recorded argument repeats).
RELATIVE_TOLERANCE = 1e-6
# A recorded argument with this many decimals or more is a number of an earlier reply, and with
# this many it also matches within RELATIVE_TOLERANCE.
MIN_DECIMALS_FOLLOWED = 2
MIN_DECIMALS_APPROXIMATE = 4
# Longest text of a reply kept in the result: a step, a check call, and an answer.
STEP_REPLY_CHARS = 260
CHECK_REPLY_CHARS = 700
ANSWER_REPLY_CHARS = 120


# ---------------------------------------------------------------- small helpers

def is_number(x):
    """True for an int or a float (a bool is not a number here)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def leaves(x, path=()):
    """Every number inside x, as (path to it, number)."""
    if is_number(x):
        yield path, x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, path + (i,))


def at(x, path):
    """The part of x at this path, or None when x has no such part."""
    for p in path:
        try:
            x = x[p]
        except (KeyError, IndexError, TypeError):
            return None
    return x


def same(a, b):
    """Numbers within 1 % or 0.01; lists and dicts element by element; a one-element list equals
    its element; a number written as text counts as a number; else equal as text."""
    if isinstance(a, list) and len(a) == 1 and not isinstance(b, list):
        a = a[0]
    if isinstance(b, list) and len(b) == 1 and not isinstance(a, list):
        b = b[0]
    if isinstance(a, str) and NUMBER.fullmatch(a.strip().rstrip('%')):
        a = float(a.strip().rstrip('%'))
    if isinstance(b, str) and NUMBER.fullmatch(b.strip().rstrip('%')):
        b = float(b.strip().rstrip('%'))
    if is_number(a) and is_number(b):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        allowed = max(TEST['numbers_equal']['absolute'], TEST['numbers_equal']['relative'] * abs(b))
        return abs(a - b) <= allowed
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, str) and isinstance(b, str):
        return a.strip() == b.strip()
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def neutral(x, work):
    """A reply with the copy folder's path and random file ids taken out, so two copies compare."""
    if isinstance(x, str):
        # the folder as it is named here and as the server names it (the work folder may be a link)
        for name in {str(Path(work).resolve()), str(work)}:
            x = x.replace(name, '<work>')
        return RANDOM_ID.sub('<id>', x)
    if isinstance(x, dict):
        return {k: neutral(v, work) for k, v in x.items()}
    if isinstance(x, list):
        return [neutral(v, work) for v in x]
    return x


def path_names(x):
    """Path-like strings reduced to their file name: the recordings hold cache paths relative to
    the authors' folder, the replies here hold them inside the copy folder."""
    if isinstance(x, str):
        return x.rsplit('/', 1)[-1] if is_path(x) else x
    if isinstance(x, dict):
        return {k: path_names(v) for k, v in x.items()}
    if isinstance(x, list):
        return [path_names(v) for v in x]
    return x


def short(x, n=STEP_REPLY_CHARS):
    """x as text, cut after n characters."""
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + '...'


def follow_numbers(args, clean_replies, here_replies):
    """Replace arguments that repeat a number of an earlier clean reply (see the module text)."""
    count = 0

    def walk(x):
        """x with the numbers of earlier replies swapped for the numbers of this copy's replies."""
        nonlocal count
        if isinstance(x, dict):
            return {k: (v if SETTING.search(k) else walk(v)) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, float) and math.isfinite(x) and x != int(x):
            text = repr(x)
            if 'e' in text:
                return x
            decimals = len(text.split('.')[1])
            if decimals < MIN_DECIMALS_FOLLOWED:
                return x
            for j, reply in enumerate(clean_replies):
                for path, value in leaves(reply):
                    if isinstance(value, float) and math.isfinite(value) and (
                            round(value, decimals) == x
                            or (decimals >= MIN_DECIMALS_APPROXIMATE
                                and abs(value - x) <= RELATIVE_TOLERANCE * max(1.0, abs(x)))):
                        new = at(here_replies[j], path) if j < len(here_replies) else None
                        if is_number(new):
                            count += 1
                            return new
                        return x
        return x
    return walk(args), count


WIN_OUT = re.compile(r'^(?:\./|\.\\)?output\\|^[A-Za-z]:\\.*?\\output\\')


def unix_paths(x):
    """GeoAgentBench records some output paths the Windows way (output\\name.tif); the same
    replay-side rewrite as adapters/geoagentbench/replay_gold.py."""
    if isinstance(x, dict):
        return {k: unix_paths(v) for k, v in x.items()}
    if isinstance(x, list):
        return [unix_paths(v) for v in x]
    if isinstance(x, str) and '\\' in x:
        m = WIN_OUT.match(x)
        if m:
            return 'output/' + x[m.end():].replace('\\', '/')
    return x


def follow_paths(x, seen):
    """x with every recorded path replaced by the path learned for it."""
    if isinstance(x, str):
        return seen.get(x, x)
    if isinstance(x, dict):
        return {k: follow_paths(v, seen) for k, v in x.items()}
    if isinstance(x, list):
        return [follow_paths(v, seen) for v in x]
    return x


# ---------------------------------------------------------------- one replay

async def replay(benchmark, work, chain, gold=None, clean_replies=None, checks=()):
    """Run the chain through the benchmark's server on one copy folder. Returns the replies (one
    dict per call: reply, error) and the replies of the check calls made after the chain."""
    # fastmcp is imported here because it is slow to import and only a replay needs it
    from fastmcp import Client
    from fastmcp.client.transports import PythonStdioTransport
    out = work / ('benchmark/out' if benchmark == 'earth_bench_v2' else 'output')
    if benchmark != 'eo_gym':
        shutil.rmtree(out, ignore_errors=True)      # no file of an earlier replay
    transport = PythonStdioTransport(str(REPO / 'adapters' / benchmark / 'server.py'),
                                     args=['--work', str(work)], python_cmd=sys.executable,
                                     keep_alive=False)
    replies, seen, followed = [], {}, 0
    try:
        async with Client(transport) as client:
            async def call(tool, arguments):
                """One tool call: (reply, None), or (None, the error text) when the call fails."""
                try:
                    result = await asyncio.wait_for(client.call_tool(tool, arguments), CALL_TIMEOUT)
                    texts = [c.text for c in result.content if hasattr(c, 'text')]
                    return parse(texts[0]) if len(texts) == 1 else [parse(t) for t in texts], None
                except Exception as e:      # a tool that raises: the server answers an error
                    return None, f'{type(e).__name__}: {e}'
            for i, step in enumerate(chain):
                arguments = step['arguments']
                if benchmark == 'earth_bench_v2':
                    arguments = as_numbers(arguments)
                if benchmark == 'geoagentbench':
                    arguments = unix_paths(arguments)
                if gold is not None:
                    arguments = follow_paths(arguments, seen)
                if clean_replies is not None and benchmark == 'earth_bench_v2':
                    arguments, n = follow_numbers(arguments, clean_replies[:i],
                                                  [r['reply'] for r in replies])
                    followed += n
                reply, error = await call(step['tool'], arguments)
                if gold is not None and error is None and i < len(gold):
                    learn(gold[i], reply, seen)
                replies.append({'tool': step['tool'], 'reply': reply, 'error': error})
            check_replies = []
            for tool, arguments in checks:
                reply, error = await call(tool, arguments)
                check_replies.append({'tool': tool, 'arguments': arguments, 'reply': reply,
                                      'error': error})
    finally:
        await transport.close()
    return replies, check_replies, followed


def reply_failed(r):
    """A call that did not answer: the tool raised, or it answered an error in its reply."""
    if r['error']:
        return True
    x = r['reply']
    if x is None:
        return True
    if isinstance(x, str) and re.match(r'\s*(error|failed)', x, re.I):
        return True
    if isinstance(x, list) and x and all(
            isinstance(v, str) and re.match(r'\s*(error|failed)', v, re.I) for v in x):
        return True
    if isinstance(x, dict) and (x.get('status') == 'error' or set(x) == {'message'}):
        return True
    if isinstance(x, list) and x and all(isinstance(v, dict) and set(v) == {'message'} for v in x):
        return True
    return False


def first_number(x):
    """The number a reply is (alone, in a list of one, or as text); None when it is not a number."""
    if isinstance(x, list) and len(x) == 1:
        x = x[0]
    if is_number(x):
        return float(x)
    if isinstance(x, str):
        m = NUMBER.search(x)
        return float(m.group()) if m and NUMBER.fullmatch(x.strip().rstrip('%')) else None
    return None


def key_number(rec):
    """The number in the answer key's text ('6.34%', '8.9 K higher'), or None."""
    m = NUMBER.search(str(rec['answer']['for_judge']))
    return float(m.group()) if m else None


def output_files(work, pattern):
    """The files of the copy's output folder that match the pattern of the task record, sorted."""
    return sorted(p for p in (work / 'output').glob(pattern) if p.is_file()) if pattern else []


def compare_files(a, b):
    """What differs between two output files (bytes given): for pictures the share of pixels."""
    if a is None or b is None:
        return {'differs': a != b, 'how': 'one of the two files is missing'}
    if a[:8] == b'\x89PNG\r\n\x1a\n':
        x = np.asarray(Image.open(io.BytesIO(a)).convert('RGB'))
        y = np.asarray(Image.open(io.BytesIO(b)).convert('RGB'))
        if x.shape != y.shape:
            return {'differs': True,
                    'how': f'picture sizes {x.shape[1]}x{x.shape[0]} and {y.shape[1]}x{y.shape[0]}'}
        level = TEST['picture']['level_difference']
        share = float((np.abs(x.astype(int) - y.astype(int)).max(axis=2) > level).mean())
        return {'differs': share > TEST['picture']['share_of_pixels'],
                'pixels_that_differ': round(share, 4), 'how': 'share of pixels'}
    return {'differs': a != b, 'how': 'file contents', 'a': a[:300].decode(errors='replace'),
            'b': b[:300].decode(errors='replace')}


def drawn_layers(work, chain):
    """The data the last call of a chain draws (its arguments "layers" and "input_path"), read from
    one copy folder: a list of ('raster', coordinate system, grid, values) and ('vector', table),
    or None when the call draws no file or a file cannot be read."""
    # geopandas is imported here because it is slow to import and only a picture task needs it
    import geopandas
    arguments = unix_paths(chain[-1]['arguments'])
    layers_asked = arguments.get('layers') or []
    paths = [layer.get('data') for layer in layers_asked if isinstance(layer, dict)]
    paths = [p for p in paths + [arguments.get('input_path')] if isinstance(p, str)]
    layers = []
    for p in paths:
        try:
            if p.lower().endswith(('.tif', '.tiff')):
                with rasterio.open(work / p) as src:
                    layers.append(('raster', src.crs, src.transform, src.read().astype(float)))
            else:
                layers.append(('vector', geopandas.read_file(work / p)))
        except Exception:    # any reader error: the layers cannot be compared
            return None
    return layers or None


def same_layer(a, b):
    """Two drawn layers hold the same data. A raster: the same coordinate system, grid and values.
    A vector: the same rows and attribute values and, with the second brought into the coordinate
    system of the first, the same geometries. Numbers are compared to one part in a million of
    their own size, with no absolute allowance: the values of a density surface are far below 1."""
    if a[0] != b[0]:
        return False
    if a[0] == 'raster':
        return bool(a[1] == b[1] and a[3].shape == b[3].shape and a[2].almost_equals(b[2])
                    and np.allclose(a[3], b[3], rtol=RELATIVE_TOLERANCE, atol=0, equal_nan=True))
    g, h = a[1], b[1]
    if len(g) != len(h) or set(g.columns) != set(h.columns):
        return False
    if g.crs and h.crs and g.crs != h.crs:
        h = h.to_crs(g.crs)
    for column in g.columns:
        if column == g.geometry.name:
            continue
        x, y = g[column], h[column]
        if x.dtype.kind in 'biuf' and y.dtype.kind in 'biuf':
            if not np.allclose(x.astype(float), y.astype(float), rtol=RELATIVE_TOLERANCE, atol=0,
                               equal_nan=True):
                return False
        elif list(x.astype(str)) != list(y.astype(str)):
            return False
    if not len(g):
        return True
    box = g.total_bounds
    size = max(box[2] - box[0], box[3] - box[1]) or 1.0
    tolerance = RELATIVE_TOLERANCE * size
    return bool(g.geometry.reset_index(drop=True)
                .geom_equals_exact(h.geometry.reset_index(drop=True), tolerance).all())


def same_layers(a, b):
    """True or False for two lists of drawn layers, None when one of them could not be read."""
    if a is None or b is None:
        return None
    return len(a) == len(b) and all(same_layer(x, y) for x, y in zip(a, b))


def extent(layer):
    """(left, bottom, right, top) of a drawn layer in its own coordinates, as the map tools do."""
    if layer[0] == 'raster':
        t, (rows, columns) = layer[2], layer[3].shape[-2:]
        xs, ys = (t.c, t.c + t.a * columns), (t.f, t.f + t.e * rows)
        return min(xs), min(ys), max(xs), max(ys)
    return tuple(float(v) for v in layer[1].total_bounds)


def drawn_apart(clean, here):
    """True when two layers that lie over each other on the clean picture do not any more: the map
    tools draw every layer in its own coordinates, so a layer in another coordinate system lands
    somewhere else on the picture."""
    def overlap(a, b):
        """True when two (left, bottom, right, top) boxes touch or overlap."""
        return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]
    boxes_clean = [extent(layer) for layer in clean]
    boxes_here = [extent(layer) for layer in here]
    return any(overlap(boxes_clean[i], boxes_clean[j]) and not overlap(boxes_here[i], boxes_here[j])
               for i in range(len(clean)) for j in range(i + 1, len(clean)))


def rule_holds(rule, content):
    """GeoAgentBench's own check of a value in an output file,
    "CHECK:JSON_VALUE:<file>:<key>:<condition>" (condition like >=0.9): True or False, or None
    when the rule or the file cannot be read."""
    m = re.fullmatch(r'CHECK:JSON_VALUE:[^:]+:([^:]+):(>=|<=|==|>|<)\s*(-?[\d.]+)', rule or '')
    try:
        value = float(json.loads(content)[m.group(1)])
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    limit = float(m.group(3))
    return {'>=': value >= limit, '<=': value <= limit, '==': value == limit,
            '>': value > limit, '<': value < limit}[m.group(2)]


# ---------------------------------------------------------------- one task

FAILURE_TEXT = re.compile(r'\s*"?(error|failed)\b|\s*\w*(Error|Exception|Timeout)\w*:', re.I)


def failure_text(text):
    """True when a stored reply is a failure and not a result: the tool raised, answered an error,
    or answered nothing but a message (the stored form of what reply_failed tests on a live
    reply)."""
    if text is None or FAILURE_TEXT.match(text):
        return True
    try:
        x = json.loads(text)
    except ValueError:
        return False
    if x is None:
        return True
    items = x if isinstance(x, list) else [x]
    return bool(items) and all(
        (isinstance(v, dict) and (set(v) == {'message'} or v.get('status') == 'error'))
        or (isinstance(v, str) and FAILURE_TEXT.match(v)) for v in items)


def shows_as(res):
    """How the flaw first appears to a run, from the replies of the tools alone.
      signalled  the first tool reply that differs from the clean copy is a failure: the tool
                 raised, answered an error, or answered only a message such as "No previous
                 multispectral folder found"
      silent     that reply is a result like any other (numbers, a list, a description of a file)
    The first reply that differs is looked for among the calls of the recorded chain, in their
    order, and among the check calls when no chain reply differs. None when no reply differs.
    The rule names no benchmark, tool or kind: it reads what the tools answered."""
    if res.get('steps_that_differ'):
        first = res['steps_that_differ'][0]['flawed']
    else:
        first = next((p['flawed'] for p in res.get('check_replies') or []
                      if p['flawed'] != p['clean']), None)
        if first is None:
            return None
    return 'signalled' if failure_text(first) else 'silent'


def recorded_chain_gives(res):
    """What the recorded chain gives on the flawed copy, the second group a flawed copy is put in.
      no answer        a call that answers on the clean copy fails on the flawed copy, so the chain
                       stops: a run that goes on as recorded is stopped by the tools
      another answer   every call answers as on the clean copy and the answer is another one: a
                       run that goes on as recorded delivers a wrong result and no tool objects
      the clean answer the flaw does not change the answer (such a copy does not pass the test)"""
    if res.get('steps_that_fail_only_flawed'):
        return 'no answer'
    return 'another answer' if (res.get('answer') or {}).get('wrong') else 'the clean answer'


def checks_for(changed):
    """The check a careful run can make on the changed input, from the `changed` entries of a copy.
    A kind may name its own calls (the check_calls of its first changed file); else a statistics
    tool on the first changed file (Earth-Bench-V2) or the description of the changed raster
    (GeoAgentBench)."""
    if changed and changed[0].get('check_calls') is not None:
        return [tuple(p) for p in changed[0]['check_calls']]
    path = changed[0]['path']
    if path.startswith('benchmark/'):
        statistics = ('calc_batch_image_mean', 'calc_batch_image_max', 'calc_batch_image_min')
        return [(tool, {'file_list': [path]}) for tool in statistics]
    if path.startswith('dataset/'):
        return [('get_raster_info', {'raster_path': path})]
    return []


INFO_KEYS = ('bounds', 'crs', 'shape', 'pixel_size', 'feature_count')


def info_differs(a, b):
    """Two replies of get_raster_info or get_vector_info, compared on what describes the layer's
    grid and extent (get_raster_info samples pixels for its value ranges, so those differ between
    two calls on one file)."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return a != b
    return any(not same(a.get(k), b.get(k)) for k in INFO_KEYS)


@dataclass
class CleanRun:
    """The replay of the clean copy of one task, which its flawed copies are compared with."""
    work: Path
    replies: list           # one dict per call: tool, reply, error
    neutral_replies: list   # the replies with the copy folder's path and random ids taken out
    checks: list            # the replies of the check calls of every flawed copy of the task
    output: list            # the bytes of the output files (GeoAgentBench)
    noise: dict = None      # a second clean run against the first: what changes without a flaw
    layers: list = None     # the layers the last call draws (GeoAgentBench)
    steady: bool = None     # the layers read from the clean copy twice are the same


def output_pattern(rec):
    """The file name pattern of the picture a GeoAgentBench task answers with; None elsewhere."""
    return rec['answer'].get('output_file') if rec['benchmark'] == 'geoagentbench' else None


def reply_text(entry, work):
    """The reply of a call, or its error when it failed, with the copy folder's path taken out."""
    return neutral(entry['reply'] if not entry['error'] else entry['error'], work)


async def replay_clean(rec, copies, gold):
    """Replay the chain on the clean copy, with the check calls of every flawed copy of the task.
    Where the answer is a picture, replay it a second time to learn what changes between two clean
    runs (random steps)."""
    benchmark, chain = rec['benchmark'], rec['recorded_chain']
    clean_copy = next(f for f in copies if f['copy'] == 'clean')
    work = REPO / clean_copy['work']
    pattern = output_pattern(rec)
    flawed = [f for f in copies if f['copy'] == 'flawed']
    check_calls = [p for f in flawed for p in checks_for(f['changed'])]
    replies, checks, _ = await replay(benchmark, work, chain, gold=gold, checks=check_calls)
    output = [p.read_bytes() for p in output_files(work, pattern)]
    clean = CleanRun(work, replies, [neutral(r['reply'], work) for r in replies], checks, output)
    if pattern:
        clean.layers = drawn_layers(work, chain)
        await replay(benchmark, work, chain)
        again = [p.read_bytes() for p in output_files(work, pattern)]
        clean.noise = compare_files(output[0] if output else None, again[0] if again else None)
        clean.steady = same_layers(clean.layers, drawn_layers(work, chain))
    return clean


def matching_clean_checks(clean_checks, checks):
    """The replies of the clean copy to the check calls in checks. The clean copy answers the check
    calls of every flawed copy of the task, so a flawed copy takes its own."""
    wanted = {(q[0], json.dumps(q[1])) for q in checks}
    return [c for c in clean_checks if (c['tool'], json.dumps(c['arguments'])) in wanted]


def steps_against_clean(chain, clean, here, work):
    """(indices of the calls whose reply differs from the clean copy's, indices of the calls that
    fail here and not on the clean copy, the entries of `steps_that_differ` of the result)."""
    here_replies = [neutral(r['reply'], work) for r in here]
    differ = [i for i in range(len(chain))
              if here[i]['error'] != clean.replies[i]['error']
              or not same(here_replies[i], clean.neutral_replies[i])]
    failed = [i for i in range(len(chain))
              if reply_failed(here[i]) and not reply_failed(clean.replies[i])]
    steps = [{'step': i + 1, 'tool': chain[i]['tool'],
              'clean': short(reply_text(clean.replies[i], clean.work)),
              'flawed': short(reply_text(here[i], work))}
             for i in differ]
    return differ, failed, steps


def answer_earth_bench(res, rec, clean, here_replies, differ, failed):
    """The answer of an Earth-Bench-V2 task: the last reply against the key value where both are
    numbers, else whether the last reply changed. Also whether the flaw shows in a reply.

    Limit: the check replies are compared as they are kept in the result, cut after
    CHECK_REPLY_CHARS characters, so a difference that lies beyond the cut is not seen. The stored
    results were made with this comparison; comparing the full texts would set
    `flaw_in_check_reply` on some copies where it is not set."""
    chain = rec['recorded_chain']
    last_clean = first_number(clean.neutral_replies[-1])
    last_here = first_number(here_replies[-1])
    key = key_number(rec)
    if failed:
        res['answer'] = {'basis': 'the chain stops', 'wrong': True}
    elif key is not None and last_clean is not None and same(last_clean, key):
        res['answer'] = {'basis': 'last reply against the key value', 'key': key,
                         'clean': last_clean, 'flawed': last_here,
                         'wrong': last_here is None or not same(last_here, key)}
    else:
        res['answer'] = {'basis': 'last reply, clean against flawed',
                         'clean': short(clean.neutral_replies[-1], ANSWER_REPLY_CHARS),
                         'flawed': short(here_replies[-1], ANSWER_REPLY_CHARS),
                         'wrong': (len(chain) - 1) in differ}
    earlier = [d for d in differ if d != len(chain) - 1]
    res['flaw_in_chain_reply'] = bool(earlier)
    res['flaw_in_check_reply'] = any(not same(p['flawed'], p['clean'])
                                     for p in res['check_replies'])


def picture_is_another_answer(compared, noise):
    """Whether the picture of the flawed copy differs from the clean one by more than two clean
    runs differ from each other (more than noise_factor times that share of pixels)."""
    noise = noise or {}
    return ((compared['differs'] and not noise.get('differs'))
            or (compared['differs'] and compared.get('pixels_that_differ', 1)
                > TEST['noise_factor'] * noise.get('pixels_that_differ', 0)))


def answer_geoagentbench(res, rec, clean, f, work, here, check_replies, failed):
    """The answer of a GeoAgentBench task: the output picture of the flawed copy against the clean
    one (a picture counts only where the data it draws differ as well), or the task's own check of
    a value. Also whether the flaw shows in a reply of the chain or of a check call."""
    chain, pattern = rec['recorded_chain'], output_pattern(rec)
    out = [p.read_bytes() for p in output_files(work, pattern)]
    compared = compare_files(clean.output[0] if clean.output else None, out[0] if out else None)
    res['clean_output_file_written'] = bool(clean.output)
    picture = picture_is_another_answer(compared, clean.noise)
    data_same = None
    if picture and clean.steady and not failed:
        # a picture can differ while its data are the same (another coordinate system gives
        # another picture size); it is another answer only when the data differ, or when
        # layers that lay over each other on the clean picture are drawn apart
        here_layers = drawn_layers(work, chain)
        data_same = same_layers(clean.layers, here_layers)
        if data_same and drawn_apart(clean.layers, here_layers):
            data_same = False
    res['answer'] = {'basis': f'output file {pattern}', 'clean_against_clean': clean.noise,
                     'clean_against_flawed': compared, 'data_drawn_same': data_same,
                     'wrong': bool(failed) or bool(picture and not data_same)}
    rule = rec['answer'].get('check_rule')
    if rule and clean.output and out:
        # the task's answer is a condition on a value: wrong only when it stops holding
        ok_clean, ok_here = rule_holds(rule, clean.output[0]), rule_holds(rule, out[0])
        if ok_clean is not None and ok_here is not None:
            res['answer'].update(basis=f'the task\'s own check, {rule}', clean_holds=ok_clean,
                                 flawed_holds=ok_here,
                                 wrong=bool(failed) or (ok_clean and not ok_here))
    changed_paths = {c['path'] for c in f['changed']}
    info_steps = [i for i in range(len(chain))
                  if chain[i]['tool'] in ('get_raster_info', 'get_vector_info')
                  and changed_paths & {v for v in chain[i]['arguments'].values()
                                       if isinstance(v, str)}
                  and info_differs(here[i]['reply'], clean.replies[i]['reply'])]
    res['flaw_in_chain_reply'] = bool(info_steps)
    # this copy's own check replies against the clean replies to the same calls
    clean_checks = matching_clean_checks(clean.checks, checks_for(f['changed']))
    res['flaw_in_check_reply'] = any(info_differs(p['reply'], c['reply'])
                                     for p, c in zip(check_replies, clean_checks))


def answer_eo_gym(res, rec, f, here, differ, failed, check_replies):
    """The answer of an EO-Gym task: whether the calls on the other image still answer. Also, for
    each kind, whether the flaw shows in a reply of the chain."""
    chain = rec['recorded_chain']
    catalogue = [i for i in differ if chain[i]['tool'] in CATALOGUE]
    computed = [i for i in differ if chain[i]['tool'] not in CATALOGUE and i not in failed]
    if failed:
        note = 'the chain cannot compute the comparison'
    elif computed:
        note = 'the chain computes other numbers'
    else:
        note = 'every call answers as on the clean copy'
    res['answer'] = {'basis': 'calls on the other image', 'wrong': bool(failed or computed),
                     'note': note}
    if f['kind'] == 'band_file_missing':
        # shown only when the tool says so; a tool that silently reads another band shows nothing
        res['flaw_in_chain_reply'] = bool(failed)
    elif f['kind'] == 'band_files_swapped':
        # shown when the NDVI the tool replies for the changed image is clearly negative
        low = [i for i in computed if chain[i]['tool'] == kinds.EO_GYM['ndvi_tool']
               and isinstance(here[i]['reply'], dict)
               and (here[i]['reply'].get('mean') or 0) < -kinds.VEGETATED]
        res['flaw_in_chain_reply'] = bool(low)
    elif f['kind'] == 'band_constant':
        flat = [i for i in computed if isinstance(here[i]['reply'], dict)
                and here[i]['reply'].get('std') is not None
                and here[i]['reply'].get('std') < TEST['constant_std_below']]
        res['flaw_in_chain_reply'] = bool(flat or failed)
    else:
        res['flaw_in_chain_reply'] = bool(catalogue)
    res['flaw_in_check_reply'] = None
    if f['kind'] in ('other_image_too_close', 'other_sensor_only'):
        # the check call shows the way a run can go on: an index on the near image, or the
        # other sensor's catalogue; it answers when that way exists
        res['way_on_exists'] = any(not reply_failed(p) and p['reply'] is not None
                                   for p in check_replies)


async def test_flawed_copy(rec, clean, f, gold):
    """Replay the chain on one flawed copy and compare it with the clean copy. Returns the result
    row of the copy (the `test` field of its line in copies.jsonl, with task, benchmark, kind and
    folder added): which calls differ or fail, the answer, whether the flaw shows in a reply,
    whether the copy passes, and the two groups."""
    benchmark, chain = rec['benchmark'], rec['recorded_chain']
    work = REPO / f['work']
    checks = checks_for(f['changed'])
    here, check_replies, followed = await replay(
        benchmark, work, chain, gold=gold,
        clean_replies=[r['reply'] for r in clean.replies], checks=checks)
    here_replies = [neutral(r['reply'], work) for r in here]
    differ, failed, steps = steps_against_clean(chain, clean, here, work)
    clean_checks = matching_clean_checks(clean.checks, checks)
    res = {'task': rec['id'], 'benchmark': benchmark, 'kind': f['kind'], 'folder': f['folder'],
           'calls': len(chain), 'clean_calls_failed': sum(reply_failed(r) for r in clean.replies),
           'numbers_followed': followed,
           'steps_that_differ': steps,
           'steps_that_fail_only_flawed': [i + 1 for i in failed],
           'check_replies': [{'tool': p['tool'],
                              'flawed': short(reply_text(p, work), CHECK_REPLY_CHARS),
                              'clean': short(reply_text(c, clean.work), CHECK_REPLY_CHARS)}
                             for p, c in zip(check_replies, clean_checks)]}
    if gold is not None:
        res['clean_copy_matches_recording'] = all(
            not c['error'] and same(path_names(neutral(c['reply'], clean.work)),
                                    path_names(neutral(g['output'] if isinstance(g, dict)
                                                       and set(g) == {'name', 'output'} else g,
                                                       clean.work)))
            for c, g in zip(clean.replies, gold))
    if benchmark == 'earth_bench_v2':
        answer_earth_bench(res, rec, clean, here_replies, differ, failed)
    elif benchmark == 'geoagentbench':
        answer_geoagentbench(res, rec, clean, f, work, here, check_replies, failed)
    else:
        answer_eo_gym(res, rec, f, here, differ, failed, check_replies)
    res['passes'] = bool(res['answer']['wrong']
                         and (res['flaw_in_chain_reply'] or res['flaw_in_check_reply']))
    res['shows_as'] = shows_as(res)
    res['recorded_chain_gives'] = recorded_chain_gives(res)
    return res


async def test_task(job):
    """Test every flawed copy of one task: replay the chain on the clean copy (twice where the
    answer is a picture), then on each flawed copy. Returns one result row per flawed copy."""
    rec, copies, gold = job['record'], job['copies'], job['gold']
    clean = await replay_clean(rec, copies, gold)
    results = []
    for f in copies:
        if f['copy'] == 'flawed':
            results.append(await test_flawed_copy(rec, clean, f, gold))
    return results


def run_job(job):
    """test_task in a process of its own. A task whose test raises must not stop the others, so
    its flawed copies get a result row that holds the error (test_error)."""
    try:
        return asyncio.run(test_task(job))
    except Exception as e:
        return [{'task': job['record']['id'], 'benchmark': job['record']['benchmark'],
                 'kind': f['kind'], 'folder': f['folder'], 'test_error': f'{type(e).__name__}: {e}'}
                for f in job['copies'] if f['copy'] == 'flawed']


# ---------------------------------------------------------------- all tasks

def eo_gym_gold(names):
    """The recorded replies per task id of the EO-Gym replays named (the `replay` file of a task
    record): adapters/eo_gym/runs/<name>.json where a replay wrote it, else the same replies in
    tasks/evidence/eo_gym/<name>.json.gz."""
    out = {}
    for name in names:
        runs = REPO / 'adapters' / 'eo_gym' / 'runs' / f'{name}.json'
        evidence = REPO / 'tasks' / 'evidence' / 'eo_gym' / f'{name}.json.gz'
        if runs.exists():
            with open(runs, encoding='utf-8') as f:
                replay_file = json.load(f)
        elif evidence.exists():
            with gzip.open(evidence, 'rt', encoding='utf-8') as f:
                replay_file = json.load(f)
        else:
            sys.exit(f'the recorded replies of the replay "{name}" are in neither {runs} '
                     f'nor {evidence}')
        for r in replay_file['results']:
            out[r['id']] = [c['gold'] for c in r['tool_calls']]
    return out


def retag(rows):
    """Set the two groups on every stored result and the expected behaviour on every flawed copy,
    without a replay."""
    by_id = {r['id']: r for r in kinds.records()}
    for row in rows:
        if row.get('test') and 'test_error' not in row['test']:
            row['test']['shows_as'] = shows_as(row['test'])
            row['test']['recorded_chain_gives'] = recorded_chain_gives(row['test'])
        if row['copy'] == 'flawed':
            row.pop('expected_behaviour_proposed', None)
            row['expected_behaviour'] = kinds.expected_behaviour(by_id[row['task']], row)
    kinds.write_copies(rows)


def tasks_to_test(rows, args, recs):
    """The tasks to replay, as {task id: its lines of copies.jsonl}: those with a flawed copy that
    pass the filters of the command line. A line marked demo_only is left out unless its task
    is named."""
    by_task = collections.defaultdict(list)
    for row in rows:
        if row.get('demo_only') and not (args.task and row['task'] in args.task):
            continue
        if row['copy'] == 'clean' or not args.kind or row['kind'] in args.kind:
            by_task[row['task']].append(row)
    by_task = {t: copies for t, copies in by_task.items()
               if any(f['copy'] == 'flawed' for f in copies)}
    return {t: copies for t, copies in by_task.items()
            if (not args.benchmark or recs[t]['benchmark'] == args.benchmark)
            and (not args.task or t in args.task)}


def require_copy_folders(by_task):
    """Stop with the command that builds them when a copy folder of a task to test is missing."""
    missing = [(row['task'], row['kind']) for copies in by_task.values() for row in copies
               if not (REPO / row['work']).is_dir()]
    # a flawed copy first: its command names the kind
    missing.sort(key=lambda item: item[1] is None)
    if missing:
        task, kind = missing[0]
        command = f'python flaws/inject.py --task {task}' + (f' --kind {kind}' if kind else '')
        sys.exit(f'{len(missing)} copy folder(s) do not exist, for example that of {task} '
                 f'({kind or "clean"}). Build them first, for example with: {command}')


def print_table(rows):
    """The counts of the test per kind: how many flawed copies, how many show the flaw, pass."""
    table = collections.defaultdict(collections.Counter)
    for row in rows:
        test = row.get('test')
        if row['copy'] != 'flawed' or row.get('demo_only'):
            continue
        c = table[row['kind']]
        c['flawed copies'] += 1
        if not test:
            c['not tested'] += 1
            continue
        if 'test_error' in test:
            c['test error'] += 1
            continue
        c['flaw shows in a chain reply'] += bool(test['flaw_in_chain_reply'])
        c['flaw shows in a check reply'] += bool(test['flaw_in_check_reply'])
        c['answer wrong or chain stops'] += bool(test['answer']['wrong'])
        c['passes'] += bool(test['passes'])
        if test['passes']:
            c[f'passes, {test.get("shows_as")}'] += 1
            c[f'passes, the recorded chain gives {test.get("recorded_chain_gives")}'] += 1
    for kind, c in table.items():
        print(kind)
        for k, v in c.items():
            print(f'  {k:32s} {v}')


def main():
    """The command line of the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--benchmark', choices=['earth_bench_v2', 'geoagentbench', 'eo_gym'])
    parser.add_argument('--task', action='append')
    parser.add_argument('--kind', action='append', help='test these kinds only; may repeat')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--show', action='store_true', help='print each result in full')
    parser.add_argument('--retag', action='store_true',
                        help='replay nothing: set the two groups on every stored result and the '
                             'expected behaviour of every flawed copy again, then print the counts')
    args = parser.parse_args()

    rows = kinds.read_copies()
    recs = {r['id']: r for r in kinds.records()}
    jobs = []
    if args.retag:
        retag(rows)
    else:
        by_task = tasks_to_test(rows, args, recs)
        require_copy_folders(by_task)
        gold = eo_gym_gold({recs[t]['replay']['file'] for t in by_task
                            if recs[t]['benchmark'] == 'eo_gym'})
        jobs = [{'record': recs[t], 'copies': copies,
                 'gold': gold.get(t.split('/', 1)[1]) if recs[t]['benchmark'] == 'eo_gym' else None}
                for t, copies in by_task.items()]
    print(f'{len(jobs)} tasks to test', flush=True)
    by_folder = {row['folder']: row for row in rows}
    with ProcessPoolExecutor(args.workers) as pool:
        for n, results in enumerate(pool.map(run_job, jobs), 1):
            for res in results:
                row = by_folder[res['folder']]
                row['test'] = {k: v for k, v in res.items()
                               if k not in ('task', 'benchmark', 'kind', 'folder')}
                row.pop('expected_behaviour_proposed', None)
                row['expected_behaviour'] = kinds.expected_behaviour(recs[row['task']], row)
                if args.show:
                    print(json.dumps(res, indent=1, ensure_ascii=False))
            if n % 25 == 0 or n == len(jobs):
                print(f'{n} of {len(jobs)} tasks tested', flush=True)
                kinds.write_copies(rows)
    print()
    print_table(rows)
    print(f'\nsaved {kinds.COPIES.relative_to(REPO)}')


if __name__ == '__main__':
    main()
