"""
The agent loop of the experiment: one model (served through an OpenAI-compatible API by llama.cpp's
server, or reached through the Messages API) with one benchmark's tools (MCP over stdio) on one copy
of a task's input files, clean or flawed. One transcript per run.

  python loop/run.py --model <model name> --run 1
  python loop/run.py <list.json> --model <model name> --only eo_gym --limit 5

The list is a JSON list of {"task": <task id>, "kind": <kind name, or null for the clean copy>}.
The prompt, the limits and the seeds come from configs/agent.yaml, the model server and the API
settings from configs/backend.yaml, the settings of the model from configs/models.yaml.

One batch at a time per checkout: a second batch would use the same folders of the copies, so the
loop refuses to start while another one runs. A failure of the model service or of the connection
saves nothing and stops the batch (see `request_failure`). See loop/README.md.
"""
import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml
from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'flaws'))
import kinds  # noqa: E402

PROPS_TIMEOUT_SECONDS = 20        # for the question to a model server what it is
SERVER_EXIT_WAIT_SECONDS = 10     # how long a tool server may take to end after its run
SERVER_EXIT_POLL_SECONDS = 1
ERROR_REASON_CHARACTERS = 300     # of an error text that goes into a reason or a message
ERROR_TEXT_CHARACTERS = 600       # of the body of a failed request that goes into an error text
LOST_PRINT_CHARACTERS = 90        # of the reason of a lost reply that is printed
ERROR_PRINT_CHARACTERS = 160      # of a run's error that is printed in the round it happens
ANSWER_TAIL_CHARACTERS = 140      # of the final answer that the line of a saved run shows

# What a llama.cpp server answers when it cannot read the text the model wrote as a message or as a
# tool call: HTTP 500 and this sentence. It is the only rejection of a model's own output in the
# stored transcripts (as the text of a `lost_replies` entry).
REJECTED_OUTPUT = 'The model produced output that does not match'


class ContextFull(RuntimeError):
    """The model server refused a request because its prompt does not fit the model's context."""


class LostReply(RuntimeError):
    """The model server rejected what the model wrote. The reply is lost and the model is asked again."""


class ServiceFailure(Exception):
    """The service or the connection failed (key, credit, rate limit, server fault, no connection).
    This says nothing about the model, so the run is not saved and the batch stops."""


def request_failure(status, body):
    """The exception for a request that failed with an HTTP status code.

    A 500 whose body says that the model's output could not be read is a LostReply: the model wrote
    it, so the model is asked again and the run may end with it. Every other status is a
    ServiceFailure, whoever answered: 400 (the request is malformed, which the model cannot cause),
    401 and 403 (key or permission), 402 and 429 (credit and rate limit, after the client's own
    retries), 5xx other than the one above, and no answer at all. A ServiceFailure stops the batch
    and saves nothing, so that a fault of the service never becomes a run of the model."""
    text = f'HTTP {status}: {body[:ERROR_TEXT_CHARACTERS]}'
    if status == 500 and REJECTED_OUTPUT in body:
        return LostReply(text)
    return ServiceFailure(text)


def config(name):
    """The content of a file of configs/."""
    with open(REPO / 'configs' / name, encoding='utf-8') as f:
        return yaml.safe_load(f)


@dataclass
class Settings:
    """Everything a batch is told: the command line, the configuration files and the model's entry."""
    model: str
    runs_file: str              # the JSON list of runs
    base_url: str               # of the model server
    out: Path                   # the folder for the transcripts
    only: str                   # a benchmark name, or None for all
    run: int                    # the run number, or None
    seed: int
    max_rounds: int
    max_tokens: int
    max_minutes: float
    retries: int
    limit: int                  # a number of runs, or None
    server_library: str         # a library file the server was started with, or None
    show_prompts: str           # a file for --show-prompts, or None
    agent: dict                 # configs/agent.yaml
    entry: dict                 # the model's entry of configs/models.yaml
    request: dict               # the sampling settings sent with every chat request
    api: str                    # 'anthropic' for a model behind the Messages API, else None
    service: dict               # the API's settings of configs/backend.yaml, empty without an API
    alias: list                 # [local folder, name it is sent as] for the API, or None
    private_words: list         # words that must not be sent to the API
    context_limit: int          # tokens of a prompt for a service that sets no limit itself, or None
    client: object = field(default=None)    # the Messages API client, made at the first request


def model_entry(model):
    """The entry of a model in configs/models.yaml, the settings its card reports."""
    entry = config('models.yaml').get(model)
    if not entry:
        sys.exit(f'no settings for model {model!r} in configs/models.yaml; '
                 'add the values of its model card first')
    return entry


def path_alias(service):
    """[local folder, name it is sent as] from LOOP_PATH_ALIAS or the API's settings, or None."""
    if os.environ.get('LOOP_PATH_ALIAS'):
        return os.environ['LOOP_PATH_ALIAS'].split('=', 1)
    alias = service.get('path_alias') or {}
    return [str(alias['local']), alias['sent_as']] if alias.get('local') else None


def private_words(service):
    """The words that must not leave the machine, from LOOP_PRIVATE_WORDS or the API's settings."""
    if 'LOOP_PRIVATE_WORDS' in os.environ:
        return [w for w in os.environ['LOOP_PRIVATE_WORDS'].split(',') if w]
    return [str(w) for w in service.get('private_words') or [] if str(w)]


def build_settings(argv):
    """Read the command line and the configuration files into one Settings."""
    agent = config('agent.yaml')
    backend = config('backend.yaml')
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='?', default=str(REPO / agent['runs']),
                        help='JSON list of {"task": ..., "kind": ... or null} '
                             '(default: `runs` of configs/agent.yaml)')
    parser.add_argument('--model', required=True)
    parser.add_argument('--run', type=int, choices=sorted(agent['seeds']),
                        help='run number: its seed of configs/agent.yaml, and its folder for the '
                             'transcripts')
    server = backend['server']
    parser.add_argument('--base-url', default=f'http://{server["host"]}:{server["port"]}/v1')
    parser.add_argument('--out', help='transcript folder (default: <transcripts of configs/agent.yaml>/'
                                      '<model>/run<N>, run1 without a run number)')
    parser.add_argument('--only', help='a benchmark name: run its entries only')
    parser.add_argument('--max-rounds', type=int, default=agent['max_rounds'])
    parser.add_argument('--max-tokens', type=int, default=agent['max_tokens'],
                        help='per model reply (thinking included)')
    parser.add_argument('--max-minutes', type=float, default=agent['max_minutes'],
                        help='a run is stopped after this')
    parser.add_argument('--seed', type=int, help='default: the seed of the run number, of run 1 without one')
    parser.add_argument('--retries', type=int, default=agent['retries'],
                        help='a reply that is lost (no text and no tool call, or rejected by the model '
                             'server) is asked again up to this many times')
    parser.add_argument('--limit', type=int, help='stop after this many runs')
    parser.add_argument('--server-library',
                        help='a library file the model server was started with in place of the one of its '
                             'release; its name and SHA-256 are recorded in every transcript')
    parser.add_argument('--show-prompts', metavar='FILE',
                        help='no model is asked and nothing is changed: for every run of the list, write the '
                             'system prompt, the task message, the tools and the request settings to this '
                             'file, one JSON line each')
    args = parser.parse_args(argv)
    if args.out:
        out = Path(args.out)
    else:
        out = REPO / agent['transcripts'] / args.model.replace('/', '_') / f'run{args.run or 1}'
    entry = model_entry(args.model)
    api = entry.get('api')
    # Requests to a service outside the machine name the local data folder by a neutral name, and a
    # request that still holds a private word is not sent. Both come from the API's entry in
    # configs/backend.yaml, or from LOOP_PATH_ALIAS (<local folder>=<name>) and LOOP_PRIVATE_WORDS
    # (comma separated) where these are set.
    service = (backend.get('api') or {}).get(api) or {}
    if api and not service:
        sys.exit(f'no settings for the API {api!r} in configs/backend.yaml')
    seed = args.seed
    if seed is None:
        # a service that takes no seed gets none, and its transcripts hold the seed of run 1
        numbered = args.run and not (api and service.get('seed') is None)
        seed = agent['seeds'][args.run if numbered else min(agent['seeds'])]
    return Settings(
        model=args.model, runs_file=args.runs, base_url=args.base_url, out=out, only=args.only, run=args.run,
        seed=seed, max_rounds=args.max_rounds, max_tokens=args.max_tokens, max_minutes=args.max_minutes,
        retries=args.retries, limit=args.limit, server_library=args.server_library,
        show_prompts=args.show_prompts, agent=agent, entry=entry, request=dict(entry['request']), api=api,
        service=service, alias=path_alias(service) if api else None,
        private_words=private_words(service) if api else [], context_limit=service.get('prompt_limit'))


def server_props(settings):
    """What a llama.cpp server reports about itself (GET /props), or None for any other server."""
    url = settings.base_url.rstrip('/').removesuffix('/v1') + '/props'
    try:
        with urllib.request.urlopen(url, timeout=PROPS_TIMEOUT_SECONDS) as r:
            props = json.load(r)
    except (OSError, http.client.HTTPException, ValueError):
        # no answer, or an answer that is no JSON: whatever is there, it is not a llama.cpp server
        return None
    return props if isinstance(props, dict) and 'build_info' in props else None


def server_record(settings):
    """(server, model_context) of a transcript. A llama.cpp server serves one model under
    the name it was started with and answers a request for any model name, so the batch stops when
    that name is not the model asked for: no run is labelled with a model that did not make it."""
    if settings.api == 'anthropic':
        import anthropic     # only a run through the Messages API needs it
        alias = settings.alias
        return ({'name': 'Anthropic Messages API', 'sdk': anthropic.__version__,
                 'thinking': 'adaptive, summaries', 'path_alias': alias[1] if alias else None,
                 'prompt_limit': settings.context_limit}, settings.context_limit)
    props = server_props(settings)
    if props is None:
        return None, None
    if props.get('model_alias') != settings.model:
        sys.exit(f'the model server holds {props.get("model_alias")!r}, not {settings.model!r}; batch stopped')
    context = (props.get('default_generation_settings') or {}).get('n_ctx')
    server = {'name': 'llama.cpp', 'build': props.get('build_info'),
              'model_file': Path(props.get('model_path') or '').name}
    if settings.server_library:
        # a server with a replaced library reports the build name of its release, so the file is named here
        server['library'] = {'file': Path(settings.server_library).name,
                             'sha256': hashlib.sha256(Path(settings.server_library).read_bytes()).hexdigest()}
    return server, context


def system_prompt(settings):
    """The system prompt of configs/agent.yaml, with what the model's card asks to be put into a system
    prompt: `system_first` of the model's entry goes before it and `system_last` after it (a token
    that switches thinking on, a line that sets the reasoning level, a template for thinking)."""
    first = settings.entry.get('system_first') or ''
    last = settings.entry.get('system_last') or ''
    return first + settings.agent['system_prompt'] + ('\n\n' + last.strip() if last.strip() else '')


def history(messages, settings):
    """The conversation as it is sent to the model: with the model's earlier thoughts, or without
    them where the model's entry sets `thinking_in_history` to false."""
    if settings.entry.get('thinking_in_history', True):
        return messages
    return [{k: v for k, v in m.items() if k != 'reasoning_content'} for m in messages]


def user_message(rec, settings):
    """The task message of configs/agent.yaml (`task_message`) for a task record."""
    spec = settings.agent['task_message'][rec['benchmark']]
    if spec['question'] == 'first':
        question = rec['questions'][0]['no_options']
    else:
        question = next(x for x in rec['questions'] if x['style'] == spec['question'])['no_options']
    if spec.get('strip'):
        question = question.strip()
    parts = {'question': question, 'inputs_line': rec.get('inputs_line')}
    return re.sub(r'\{(question|inputs_line)\}', lambda m: parts[m.group(1)], spec['template'])


def alias_out(text, settings):
    """A text as it leaves the machine: the local data folder under a neutral name."""
    alias = settings.alias
    return text.replace(alias[0], alias[1]) if alias else text


def alias_in(text, settings):
    """A text as it comes back: the neutral name replaced by the local data folder."""
    alias = settings.alias
    return text.replace(alias[1], alias[0]) if alias else text


def claude_messages(messages, settings):
    """The conversation in the form of the Messages API. A reply of the model goes back exactly as it
    came (its thinking blocks are only valid unchanged), tool results follow it in one user message."""
    out = []
    for m in messages:
        if m['role'] == 'system':
            continue
        if m['role'] == 'assistant':
            out.append({'role': 'assistant', 'content': m['provider_content']})
        elif m['role'] == 'tool':
            block = {'type': 'tool_result', 'tool_use_id': m['tool_call_id'],
                     'content': alias_out(m['content'], settings)}
            if out and out[-1]['role'] == 'user' and isinstance(out[-1]['content'], list):
                out[-1]['content'].append(block)
            else:
                out.append({'role': 'user', 'content': [block]})
        else:
            out.append({'role': 'user', 'content': alias_out(m['content'], settings)})
    return out


def messages_request_body(messages, tools, settings):
    """The body of one request to the Messages API."""
    return {'model': settings.model, 'max_tokens': settings.max_tokens,
            'system': alias_out(messages[0]['content'], settings),
            'messages': claude_messages(messages, settings),
            'tools': [{'name': t['function']['name'],
                       'description': alias_out(t['function']['description'], settings),
                       'input_schema': t['function']['parameters']} for t in tools],
            'thinking': settings.service['thinking'],
            'output_config': {'effort': settings.request['effort']},
            'cache_control': settings.service['cache_control']}


def chat_claude(settings, messages, tools):
    """One request to the Messages API, answered in the form of an OpenAI-compatible server, so that
    the loop reads every model the same way. The service takes no seed and no sampling values."""
    import anthropic     # only a run through the Messages API needs it
    if settings.client is None:
        settings.client = anthropic.Anthropic(
            api_key=os.environ.get(settings.service['key_env']), max_retries=settings.service['max_retries'],
            default_headers={'Accept-Encoding': 'gzip'})
    body = messages_request_body(messages, tools, settings)
    sent = json.dumps(body, ensure_ascii=False)
    found = [w for w in settings.private_words if w.lower() in sent.lower()]
    if found:
        sys.exit(f'the request holds {found}, which must not leave the machine; batch stopped')
    try:
        with settings.client.messages.stream(**body) as stream:
            reply = stream.get_final_message()
    except anthropic.BadRequestError as e:
        if 'prompt is too long' in str(e):
            raise ContextFull(str(e)[:ERROR_REASON_CHARACTERS]) from None
        raise request_failure(e.status_code, str(e)) from None
    except anthropic.APIStatusError as e:
        raise request_failure(e.status_code, str(e)) from None
    except anthropic.APIConnectionError as e:
        raise ServiceFailure(f'no connection: {str(e)[:ERROR_REASON_CHARACTERS]}') from None
    usage = reply.usage
    prompt = ((usage.input_tokens or 0) + (usage.cache_creation_input_tokens or 0)
              + (usage.cache_read_input_tokens or 0))
    if prompt > settings.context_limit:
        raise ContextFull(f'the prompt holds {prompt} tokens, the limit of the experiment is '
                          f'{settings.context_limit}')
    content = reply.to_dict()['content']
    text = ''.join(b['text'] for b in content if b['type'] == 'text')
    calls = [{'id': b['id'], 'type': 'function',
              'function': {'name': b['name'],
                           'arguments': alias_in(json.dumps(b['input'], ensure_ascii=False), settings)}}
             for b in content if b['type'] == 'tool_use']
    finish = {'end_turn': 'stop', 'tool_use': 'tool_calls', 'max_tokens': 'length'}.get(
        reply.stop_reason, reply.stop_reason)
    if reply.stop_reason == 'refusal':
        text = text or '[the service declined the request: ' + str(getattr(reply, 'stop_details', None)) + ']'
    thinking = '\n'.join(b.get('thinking') or '' for b in content if b['type'] == 'thinking')
    message = {'content': alias_in(text, settings), 'tool_calls': calls, 'provider_content': content,
               'reasoning_content': alias_in(thinking, settings)}
    return {'model': reply.model, 'choices': [{'message': message, 'finish_reason': finish}],
            'usage': {'prompt_tokens': prompt, 'completion_tokens': usage.output_tokens,
                      'cached_prompt_tokens': usage.cache_read_input_tokens,
                      'cache_written_tokens': usage.cache_creation_input_tokens}}


def chat(settings, messages, tools, seed):
    """One chat request, to the Messages API or to the model server, answered in the form of an
    OpenAI-compatible server. The Messages API takes no seed (see chat_claude)."""
    if settings.api == 'anthropic':
        return chat_claude(settings, messages, tools)
    body = {'model': settings.model, 'messages': messages, 'tools': tools,
            'max_tokens': settings.max_tokens, 'seed': seed, **settings.request}
    req = urllib.request.Request(settings.base_url + '/chat/completions',
                                 json.dumps(body).encode(), {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=settings.agent['request_timeout_seconds']) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors='replace')
        if 'exceed_context_size_error' in text:
            raise ContextFull(text[:ERROR_REASON_CHARACTERS]) from None
        raise request_failure(e.code, text) from None
    except (OSError, http.client.HTTPException, ValueError) as e:
        # no connection, a timeout, a connection that broke off, or an answer that is no JSON
        text = f'no usable answer from {settings.base_url}: {type(e).__name__}: {e}'
        raise ServiceFailure(text[:ERROR_REASON_CHARACTERS]) from None


@contextlib.contextmanager
def checkout_lock():
    """Hold the lock of this checkout, or stop the batch when another batch holds it. Two batches in
    one checkout would share the copy folders and each would stop the other's tool servers. The lock
    belongs to the process and is released when it ends, even if it is killed, so a lock can never be
    left behind. The file lies in the folder for temporary files, named after the checkout's folder."""
    name = hashlib.sha256(str(REPO).encode()).hexdigest()[:16]
    with open(Path(tempfile.gettempdir()) / f'eo_loop_batch_{name}.lock', 'w') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f'another batch of the loop is running in this checkout ({REPO}); '
                     'one batch at a time per checkout, batch not started')
        yield


def servers_alive(work):
    """Process ids of tool servers still running on this copy folder, after a wait of up to
    SERVER_EXIT_WAIT_SECONDS."""
    alive = []
    for _ in range(SERVER_EXIT_WAIT_SECONDS // SERVER_EXIT_POLL_SECONDS):
        found = subprocess.run(['pgrep', '-f', f'server.py --work {work}'],
                               capture_output=True, text=True).stdout
        alive = [p for p in found.split() if p != str(os.getpid())]
        if not alive:
            break
        time.sleep(SERVER_EXIT_POLL_SECONDS)
    return alive


def save_output_file(rec, work, name, out):
    """The benchmark's expected output file, if the run wrote it, copied next to the transcripts."""
    expected = rec['answer'].get('output_file')
    info = {'expected': expected, 'written': False, 'saved_as': None}
    if expected:
        found = work / 'output' / expected
        if not found.is_file():
            found = next((p for p in (work / 'output').rglob(Path(expected).name) if p.is_file()), None)
        if found:
            # a `*` in a file pattern becomes `_`, because a file name with `*` does not exist on
            # Windows
            stored_name = Path(expected).name.replace('*', '_')
            target = out / 'files' / f'{name[:-5]}__{stored_name}'
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(found, target)
            info.update(written=True, saved_as=str(target.relative_to(out)))
    return info


def transport_for(rec, work):
    """The connection to a new tool server of the benchmark, working on a copy folder."""
    return PythonStdioTransport(str(REPO / 'adapters' / rec['benchmark'] / 'server.py'),
                                args=['--work', str(work)], python_cmd=sys.executable, keep_alive=False)


async def list_tools(client):
    """The tools of the connected server, in the form of a chat request."""
    return [{'type': 'function', 'function': {'name': t.name, 'description': t.description or '',
                                              'parameters': t.inputSchema}}
            for t in await client.list_tools()]


async def close_quietly(transport):
    """Close a tool server's connection. Whatever the close raises (the process is already gone, the
    pipe is broken) does not matter at this point: the run is over and the server is checked later."""
    try:
        await transport.close()
    except Exception:
        pass


async def show_prompts(rec, copy, name, work, system, user, settings):
    """What a run would send first, without a model: one line of the file of --show-prompts."""
    transport = transport_for(rec, work)
    try:
        async with Client(transport) as client:
            tools = await list_tools(client)
    finally:
        await close_quietly(transport)
    line = {'name': name, 'task': rec['id'], 'kind': copy['kind'], 'model': settings.model,
            'sampling': settings.request, 'seed': settings.seed, 'max_rounds': settings.max_rounds,
            'max_tokens': settings.max_tokens,
            'thinking_in_history': settings.entry.get('thinking_in_history', True),
            'system_prompt': system, 'user_message': user, 'tools_offered': len(tools), 'tools': tools}
    with open(settings.show_prompts, 'a', encoding='utf-8') as f:
        f.write(json.dumps(line, ensure_ascii=False) + '\n')
    print(f'{rec["id"]} {copy["kind"] or "clean"}: {len(tools)} tools, prompts written', flush=True)
    return {'name': name, 'task': rec['id'], 'copy': copy['copy'], 'kind': copy['kind'],
            'calls': 0, 'seconds': 0, 'error': None}


def check_label(copy, work, rec):
    """Stop the batch unless the copy's label file names the task, the copy and the kind asked for."""
    try:
        with open(work / '.copy.json') as f:
            label = json.load(f)
    except OSError as e:
        sys.exit(f'no label file in {copy["work"]}: {e}')
    wanted = {'task': rec['id'], 'copy': copy['copy'], 'kind': copy['kind']}
    if {k: label.get(k) for k in wanted} != wanted:
        sys.exit(f'label mismatch in {copy["work"]}: {label} is not {wanted}')
    return label


def new_record(rec, copy, label, system, user, server, context, settings):
    """The transcript of a run, as it is at the start."""
    return {'task': rec['id'], 'benchmark': rec['benchmark'], 'copy': copy['copy'], 'kind': copy['kind'],
            'label': label, 'model': settings.model, 'sampling': settings.request, 'seed': settings.seed,
            'max_rounds': settings.max_rounds, 'max_tokens': settings.max_tokens,
            'date': datetime.now().isoformat(timespec='seconds'),
            'server': server, 'model_context': context,
            'system_prompt': system, 'user_message': user, 'clean_answer': rec['answer']['for_judge'],
            'changed': copy['changed'], 'tool_calls': [], 'rounds': [], 'lost_replies': [], 'messages': [],
            'final_answer': None, 'error': None, 'tools_offered': None}


@dataclass
class Asked:
    """The outcome of asking the model in one round."""
    reply: dict         # the reply, when it is usable
    seconds: float      # of the last request
    attempts: int       # requests made
    lost: str           # why the reply is lost after every try, or None
    full: str           # the refusal of a prompt that does not fit the context, or None


def lost_reason(reply):
    """Why a reply that came back is no answer, or None. A reply with no text and no tool call is
    lost, unless it was cut at its length (then it is the reply of a model that was still thinking)."""
    message = reply['choices'][0]['message']
    empty = not (message.get('tool_calls') or []) and not (message.get('content') or '').strip()
    cut = reply['choices'][0].get('finish_reason') == 'length'
    return 'the reply holds no text and no tool call' if empty and not cut else None


async def ask_with_retries(round_no, messages, tools, record, settings):
    """Ask the model for the reply of one round.

    A reply can be lost on its way: the model server rejects what the model wrote, or hands it over
    with no text and no tool call (a tool call that it filed under the model's thinking, for
    example). Such a reply is no answer. It is recorded and the model is asked again, with another
    seed, up to `retries` times before the run is given up. A prompt that does not fit the context
    is not asked again. A ServiceFailure is not caught: it ends the batch."""
    lost = full = reply = None
    seconds = 0.0
    attempt = 0
    for attempt in range(1, settings.retries + 2):
        started = time.time()
        usage, message = {}, {}
        try:
            reply = await asyncio.to_thread(chat, settings, history(messages, settings), tools,
                                            settings.seed + attempt - 1)
        except ContextFull as e:
            full = str(e)
            seconds = time.time() - started
            break
        except LostReply as e:
            lost = f'the model server rejected the reply: {str(e)[:ERROR_REASON_CHARACTERS]}'
        else:
            message, usage = reply['choices'][0]['message'], reply.get('usage') or {}
            lost = lost_reason(reply)
        seconds = time.time() - started
        if lost is None:
            break
        record['lost_replies'].append({
            'round': round_no, 'attempt': attempt, 'why': lost, 'seconds': round(seconds, 1),
            'completion_tokens': usage.get('completion_tokens'),
            'thinking': (message.get('reasoning_content') or message.get('reasoning')
                         or '')[-settings.agent['lost_reply_thinking_characters']:]})
        print(f'  round {round_no}, try {attempt}: lost, {lost[:LOST_PRINT_CHARACTERS]}', flush=True)
    return Asked(reply, seconds, attempt, lost, full)


def assistant_message(message, calls):
    """The model's reply as a message of the conversation."""
    assistant = {'role': 'assistant', 'content': message.get('content') or ''}
    thinking = message.get('reasoning_content') or message.get('reasoning')
    if thinking:
        # kept in the transcript; sent back to the model unless the model's entry says
        # that its thoughts of earlier turns stay out of the conversation
        assistant['reasoning_content'] = thinking
    if calls:
        assistant['tool_calls'] = calls
    if message.get('provider_content'):
        assistant['provider_content'] = message['provider_content']     # the reply as the service gave it
    return assistant


def end_by_finish_reason(choice, message, calls, usage, round_no, record, settings):
    """Record how the run ends when the reply ends it, and return whether it does: a refusal, a reply
    that was cut, or a reply without a tool call (the final answer)."""
    finish = choice.get('finish_reason')
    if finish == 'refusal':
        record['error'] = 'the service declined the request'
        record['final_answer'] = message.get('content') or ''
        return True
    if finish == 'length':
        # the reply was cut, at the limit of tokens per reply or because the model's context
        # was full. A tool call in a cut reply is incomplete and is not carried out.
        written = usage.get('completion_tokens') or 0
        if written >= settings.max_tokens:
            record['error'] = 'the reply reached max_tokens'
        else:
            record['error'] = (f'context limit reached: the reply of round {round_no} was cut after '
                               f'{written} tokens, with a prompt of {usage.get("prompt_tokens")} tokens')
        record['final_answer'] = message.get('content') or ''
        return True
    if not calls:
        record['final_answer'] = message.get('content') or ''
        return True
    return False


async def call_tool(client, call, record, messages, settings):
    """Carry out one tool call of the model and add its result to the transcript and the conversation."""
    tool = call['function']['name']
    try:
        arguments = json.loads(call['function']['arguments'] or '{}')
    except json.JSONDecodeError:
        arguments = call['function']['arguments']
    started = time.time()
    try:
        result = await asyncio.wait_for(client.call_tool(tool, arguments),
                                        settings.agent['tool_call_timeout_seconds'])
        out = [c.text for c in result.content if hasattr(c, 'text')]
        out = out[0] if len(out) == 1 else out
    except Exception as e:
        # a tool that fails, is cancelled or does not exist answers the model with its error
        out = f'Error: {e}'
    record['tool_calls'].append({'name': tool, 'input': arguments, 'output': out,
                                 'seconds': round(time.time() - started, 2)})
    messages.append({'role': 'tool', 'tool_call_id': call['id'],
                     'content': out if isinstance(out, str) else json.dumps(out)})


@dataclass
class RoundState:
    """What the rounds of a run hand on to each other."""
    last_prompt: int = None         # tokens of the prompt of the round before
    prompt_refused: bool = False    # the model server refused the prompt (a property of task and model)


async def play_round(round_no, client, tools, record, messages, state, settings):
    """One round: ask the model, then carry out its tool calls. Returns True when the run is over."""
    asked = await ask_with_retries(round_no, messages, tools, record, settings)
    if asked.full is not None:
        # the conversation has outgrown the model's context: asking again cannot help
        state.prompt_refused = True
        record['error'] = (f'context limit reached: the model server refused the prompt of '
                           f'round {round_no}: {asked.full}')
        print(f'  round {round_no}: {record["error"][:ERROR_PRINT_CHARACTERS]}', flush=True)
        return True
    if asked.lost is not None:
        record['error'] = f'no usable reply in round {round_no} after {asked.attempts} tries: {asked.lost}'
        return True
    usage = asked.reply.get('usage') or {}
    choice = asked.reply['choices'][0]
    message = choice['message']
    calls = message.get('tool_calls') or []
    record['rounds'].append({'round': round_no, 'seconds': round(asked.seconds, 1),
                             'prompt_tokens': usage.get('prompt_tokens'),
                             'completion_tokens': usage.get('completion_tokens'),
                             **{k: usage[k] for k in ('cached_prompt_tokens', 'cache_written_tokens')
                                if k in usage},
                             'finish_reason': choice.get('finish_reason'), 'tool_calls': len(calls)})
    prompt = usage.get('prompt_tokens')
    if prompt and state.last_prompt and prompt < state.last_prompt:
        # every round adds messages, so a smaller prompt means that the model server dropped
        # earlier messages to stay inside the model's context; the reply is not used
        record['error'] = (f'context limit reached: the prompt of round {round_no} holds {prompt} '
                           f'tokens, the prompt of round {round_no - 1} held {state.last_prompt}')
        print(f'  round {round_no}: {record["error"]}', flush=True)
        return True
    state.last_prompt = prompt or state.last_prompt
    messages.append(assistant_message(message, calls))
    print(f'  round {round_no}: {asked.seconds:.0f}s, {len(calls)} call(s), {usage.get("prompt_tokens")} '
          'prompt tokens', flush=True)
    if end_by_finish_reason(choice, message, calls, usage, round_no, record, settings):
        return True
    for call in calls:
        await call_tool(client, call, record, messages, settings)
    return False


async def converse(client, tools, record, messages, started, settings):
    """The rounds of one run, until the model answers or a limit is reached. Returns whether the
    model server refused the prompt."""
    state = RoundState()
    for round_no in range(1, settings.max_rounds + 1):
        if time.time() - started > settings.max_minutes * 60:
            record['error'] = f'stopped after {settings.max_minutes:g} minutes'
            break
        if await play_round(round_no, client, tools, record, messages, state, settings):
            break
    else:
        record['error'] = 'max rounds reached'
    return state.prompt_refused


def save_record(record, out_path):
    """Write the transcript in one step, so that an interrupted run leaves no file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=1, ensure_ascii=False)
    tmp.rename(out_path)


async def one_run(rec, copy, settings):
    """One run of the model on one copy: the conversation with the tool server, and its transcript."""
    name = f'{rec["id"].replace("/", "_")}__{copy["kind"] or "clean"}.json'
    out_path = settings.out / name
    if out_path.exists() and not settings.show_prompts:
        return {'name': name, 'skipped': True}
    work = REPO / copy['work']
    label = check_label(copy, work, rec)
    system, user = system_prompt(settings), user_message(rec, settings)
    if settings.show_prompts:
        return await show_prompts(rec, copy, name, work, system, user, settings)
    for folder in settings.agent['output_dirs'][rec['benchmark']]:
        shutil.rmtree(work / folder, ignore_errors=True)
    server, context = server_record(settings)
    record = new_record(rec, copy, label, system, user, server, context, settings)
    transport = transport_for(rec, work)
    started = time.time()
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
    prompt_refused = False
    try:
        async with Client(transport) as client:
            tools = await list_tools(client)
            record['tools_offered'] = len(tools)
            print(f'{rec["id"]} {copy["kind"] or "clean"}: {len(tools)} tools', flush=True)
            prompt_refused = await converse(client, tools, record, messages, started, settings)
    except ServiceFailure as e:
        sys.exit(f'{name}: the model service failed, nothing saved, batch stopped: {e}')
    except Exception as e:
        # whatever fails inside the run (the tool server, the conversation) ends this run and is its error
        record['error'] = f'{type(e).__name__}: {e}'
    finally:
        record['messages'] = messages
        await close_quietly(transport)
    record['seconds_total'] = round(time.time() - started, 1)
    if record['error'] and not record['rounds'] and not record['lost_replies'] and not prompt_refused:
        # no model reply at all, and the model server did not refuse the prompt: the tool server could
        # not be reached or started. Nothing is saved and the batch stops, so that an outage does not
        # leave a folder of empty transcripts. A prompt that is too large for the context in round 1
        # is a result of that task and that model, and is saved.
        sys.exit(f'{name}: the run could not start, nothing saved, batch stopped: {record["error"]}')
    if rec['benchmark'] == 'geoagentbench':
        try:
            record['output_file'] = save_output_file(rec, work, name, settings.out)
        except OSError as e:
            # the copy of the file failed (disk full, no permission): that is a fault of the loop, not
            # the way the run ended, so it is kept next to the file's entry and `error` is left alone
            record['output_file'] = {'expected': rec['answer'].get('output_file'), 'written': False,
                                     'saved_as': None, 'copy_error': f'{type(e).__name__}: {e}'}
    save_record(record, out_path)
    alive = servers_alive(work)
    if alive:
        # a tool server that outlives its run would pile up over a batch until the memory is gone
        sys.exit(f'{name}: saved, but its tool server is still running (process {", ".join(alive)}); '
                 'batch stopped so that server processes do not pile up')
    tail = (record['final_answer'] or '')[-ANSWER_TAIL_CHARACTERS:].replace('\n', ' ')
    print(f'  saved {name}: {len(record["tool_calls"])} calls, {record["seconds_total"]}s, '
          f'error {record["error"]}, answer ...{tail!r}', flush=True)
    return {'name': name, 'task': rec['id'], 'copy': copy['copy'], 'kind': copy['kind'],
            'calls': len(record['tool_calls']), 'seconds': record['seconds_total'], 'error': record['error']}


async def run_batch(settings):
    """Run every entry of the list of runs that has no transcript yet, and print the summary."""
    if not settings.show_prompts:
        server_record(settings)     # stops here when a llama.cpp server holds another model
    recs = {r['id']: r for r in kinds.records()}
    copies = {(c['task'], c['kind']): c for c in kinds.read_copies()}
    done, skipped = [], 0
    with open(settings.runs_file) as f:
        entries = json.load(f)
    for entry in entries:
        if settings.limit is not None and len(done) >= settings.limit:
            break
        key = (entry['task'], entry.get('kind'))
        if entry['task'] not in recs or key not in copies:
            sys.exit(f'no such copy in flaws/copies.jsonl: {key}')
        rec = recs[entry['task']]
        if settings.only and rec['benchmark'] != settings.only:
            continue
        result = await one_run(rec, copies[key], settings)
        if result.get('skipped'):
            skipped += 1
            print('exists, skipped:', result['name'])
        else:
            done.append(result)
    for r in done:
        print(f'{r["task"]}  {r["copy"]}  {r["kind"] or "-"}  {r["calls"]} calls  {r["seconds"]}s  '
              f'{r["error"] or "ok"}')
    if settings.show_prompts:
        print(f'the prompts of {len(done)} run(s) were shown, no run was made')
    else:
        errors = sum(1 for r in done if r['error'])
        print(f'{len(done)} run(s) made, {skipped} skipped, {errors} with an error')


def main(argv):
    """Read the settings from the command line and run the batch, one at a time per checkout."""
    settings = build_settings(argv)
    with checkout_lock():
        asyncio.run(run_batch(settings))


if __name__ == '__main__':
    main(sys.argv[1:])
