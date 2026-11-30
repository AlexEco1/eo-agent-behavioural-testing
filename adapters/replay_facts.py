"""
What the three replay_gold.py scripts share: the facts they save about how a replay was made, so
that the task set can state them without guessing (with which Python and packages it ran, and
where each reply came from), the call of one tool and the reading of its reply, and the small
helpers the replays and flaws/test_copies.py use alike (reading numbers and paths in recordings).

Nothing in the facts holds a host name, a user name or an absolute path: these results are meant
to be published. The environment describes the process that runs the replay and its server.

A library: the replay scripts and flaws/test_copies.py import it, nothing runs it.
"""
import asyncio
import importlib.metadata
import json
import platform
import re
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# A number as written in a recording: an integer, a decimal or an exponent form.
NUMBER = re.compile(r'-?\d+(\.\d+)?([eE][-+]?\d+)?')


def environment():
    """Python, operating system and the installed version of each package requirements.txt
    names (null where a package is not installed)."""
    packages = {}
    for line in (REPO / 'requirements.txt').read_text().splitlines():
        match = re.match(r'([A-Za-z0-9._-]+)', line.split('#')[0].strip())
        if match:
            try:
                packages[match.group(1)] = importlib.metadata.version(match.group(1))
            except importlib.metadata.PackageNotFoundError:
                packages[match.group(1)] = None
    return {'python': platform.python_version(), 'system': platform.system(),
            'packages': packages}


def run_facts(network):
    """The facts of one replay run. network: 'on' when the adapter does not block the internet,
    'blocked' when it does. 'on' does not say that a connection was available."""
    return {'network': network, 'environment': environment()}


def task_answered_from(calls):
    """Over a task's calls: 'computed', 'stored', 'mixed', or None if no call answered."""
    sources = {c.get('answered_from') for c in calls} - {None}
    if not sources:
        return None
    return sources.pop() if len(sources) == 1 else 'mixed'


def parse(text):
    """A tool reply is text; read it as JSON where it is JSON, else keep the text."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text


def parsed(reply):
    """The reply of call_tool as a value: a text reply read as JSON where possible."""
    return parse(reply) if isinstance(reply, str) else reply


def as_numbers(x):
    """Turn strings that are numbers into numbers, anywhere in the arguments. Earth-Bench-V2
    records some numbers as text, and its tools declare numbers."""
    if isinstance(x, str) and NUMBER.fullmatch(x):
        return float(x) if ('.' in x or 'e' in x.lower()) else int(x)
    if isinstance(x, dict):
        return {k: as_numbers(v) for k, v in x.items()}
    if isinstance(x, list):
        return [as_numbers(v) for v in x]
    return x


def short(x, show_full, n=110):
    """x as text for printing, cut to n characters unless the whole reply is asked for."""
    s = json.dumps(x) if not isinstance(x, str) else x
    return s if show_full or len(s) <= n else s[:n] + '...'


def is_path(x):
    """Whether x is the path of a file an EO-Gym tool wrote (cache file, netCDF, picture)."""
    return isinstance(x, str) and ('image_cache/' in x or x.endswith(('.nc', '.png')))


def unwrap(gold):
    """The training recordings of EO-Gym wrap a mask tool's reply as {"name": <tool>, "output":
    <path>}; the test recordings and the tool itself answer the bare path."""
    if isinstance(gold, dict) and set(gold) == {'name', 'output'}:
        return gold['output']
    return gold


def learn(gold, here, seen):
    """Note in seen which path of the recording (gold) is which path here, for every pair of
    replies that hold a path at the same place."""
    gold = unwrap(gold)
    if is_path(gold) and isinstance(here, str):
        seen[gold] = here
    elif isinstance(gold, list) and isinstance(here, list):
        for g, h in zip(gold, here):
            learn(g, h, seen)
    elif isinstance(gold, dict) and isinstance(here, dict):
        for k in gold:
            if k in here:
                learn(gold[k], here[k], seen)


async def call_tool(client, name, arguments, timeout=None):
    """Call one tool of the server through an MCP client. Returns (reply, error, seconds): the
    reply text (a list of texts if the tool sent several), or None and the error as text. A call
    that takes longer than timeout seconds (no limit if None) ends with an error."""
    start = time.time()
    try:
        result = await asyncio.wait_for(client.call_tool(name, arguments), timeout=timeout)
        reply = [c.text for c in result.content]
        reply = reply[0] if len(reply) == 1 else reply
        error = None
    except asyncio.TimeoutError as e:
        reply, error = None, (f'timeout after {timeout:.0f} s' if timeout else str(e))
    except Exception as e:      # whatever the tool or the connection raises is the call's error
        reply, error = None, str(e)
    return reply, error, time.time() - start
