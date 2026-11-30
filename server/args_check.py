"""Did the arguments of the tool calls arrive in a type their declaration allows? For every call of every
run in the folders given, every argument is compared with the parameter's declaration in the tool's schema
(listed from the three benchmarks' tool servers, adapters/<benchmark>/server.py). Counted per folder:
  - values of a type the declaration does not allow,
  - texts that hold JSON of another type the declaration allows (a list written into "text or list" that
    arrived as text), the sign of a reply read wrongly by the model server,
  - arguments the tool does not have.

  python server/args_check.py <transcript folder> ...
  python server/args_check.py --schemas <file.json> <transcript folder> ...

With --schemas the tool declarations are read from that file, or listed from the tool servers and written
to it when it does not exist. Listing them starts the tool servers of all three benchmarks, so
it needs the downloads and the work folders of all three (see server/README.md). A server that
does not start stops the check with a message that names its benchmark."""
import asyncio
import collections
import glob
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
USAGE = 'usage: python server/args_check.py [--schemas <file.json>] <transcript folder> ...'
BENCHMARKS = ('earth_bench_v2', 'geoagentbench', 'eo_gym')
ALL_TYPES = {'null', 'boolean', 'number', 'integer', 'string', 'array', 'object'}
EXAMPLES_WRONG = 4          # examples of a wrong type that are printed at most
EXAMPLES_ALL = 8            # examples of both kinds together that are printed at most
EXAMPLE_VALUE_CHARACTERS = 90
COMMON_KINDS = 6            # kinds of a fault that are named in a folder's line at most


def list_schemas():
    """{benchmark: {tool name: declared parameters}}, as each tool server declares them."""
    from fastmcp import Client  # slow to import, and only needed when the declarations are not in a file
    from fastmcp.client.transports import PythonStdioTransport

    async def tools_of(benchmark):
        transport = PythonStdioTransport(str(REPO / 'adapters' / benchmark / 'server.py'),
                                         args=['--work', str(REPO / 'adapters' / benchmark / 'work')],
                                         python_cmd=sys.executable, keep_alive=False)
        async with Client(transport) as client:
            return {tool.name: tool.inputSchema for tool in await client.list_tools()}

    schemas = {}
    for benchmark in BENCHMARKS:
        try:
            schemas[benchmark] = asyncio.run(tools_of(benchmark))
        except Exception as error:     # a server that does not start is reported in many ways
            sys.exit(f'the tool server of {benchmark} did not start '
                     f'({type(error).__name__}: {error}). Prepare it with: '
                     f'python adapters/fetch_data.py --only {benchmark}, then '
                     f'python adapters/{benchmark}/server.py < /dev/null. '
                     'The check lists the tools of all three benchmarks, '
                     'so all three have to start.')
    return schemas


def type_of(value):
    """The JSON type name of a Python value read from JSON."""
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, int):
        return 'integer'
    if isinstance(value, float):
        return 'number'
    if isinstance(value, str):
        return 'string'
    return 'array' if isinstance(value, list) else 'object'


def allowed_types(declaration, definitions):
    """The set of JSON type names a parameter's declaration allows."""
    if '$ref' in declaration:
        return allowed_types(definitions.get(declaration['$ref'].split('/')[-1], {}), definitions)
    allowed = set()
    for key in ('anyOf', 'oneOf'):
        for option in declaration.get(key, []):
            allowed |= allowed_types(option, definitions)
    declared = declaration.get('type')
    if isinstance(declared, list):
        allowed |= set(declared)
    elif declared:
        allowed.add(declared)
    if 'enum' in declaration:
        allowed |= {type_of(value) for value in declaration['enum']}
    if 'const' in declaration:
        allowed.add(type_of(declaration['const']))
    return allowed or set(ALL_TYPES)    # no declared type: everything is allowed


def fits(value_type, allowed):
    """Whether a value of this type is allowed. An integer is also a number."""
    return value_type in allowed or (value_type == 'integer' and 'number' in allowed)


def is_error(output):
    """Whether a tool's output reports an error (a text, or a list of texts, that starts with `Error`)."""
    return str(output).lstrip('["').startswith('Error')


def text_holding_json(value, allowed):
    """The JSON type that a text argument holds, when the declaration allows that type.

    A parameter that allows more than text may be given a value that is text but reads as JSON of an
    allowed type (a list, a number). Then the model wrote that type and the model server handed it
    over as text. The result is None when the value is not text, when the parameter allows text only,
    when the text is plain text, or when it reads as a type that the declaration does not allow."""
    if type_of(value) != 'string' or allowed == {'string'}:
        return None
    try:
        inner = type_of(json.loads(value))
    except (ValueError, RecursionError):
        return None
    return inner if inner != 'string' and fits(inner, allowed) else None


def check_folder(folder, schemas):
    """Count and print the faults of the arguments of every tool call in the runs of one folder."""
    files = sorted(glob.glob(folder + '/*__*.json'))
    calls = values = 0
    wrong = collections.Counter()
    hidden = collections.Counter()
    unknown = collections.Counter()
    runs_hidden, runs_wrong = set(), set()
    calls_with_error = 0
    examples = []
    for path in files:
        with open(path) as f:
            transcript = json.load(f)
        tools = schemas[transcript['benchmark']]
        for call in transcript['tool_calls']:
            calls += 1
            schema = tools.get(call['name'])
            if schema is None or not isinstance(call.get('input'), dict):
                continue
            definitions = schema.get('$defs', {})
            call_has_hidden = False
            for name, value in call['input'].items():
                declaration = schema.get('properties', {}).get(name)
                if declaration is None:
                    unknown[call['name'], name] += 1
                    continue
                values += 1
                allowed = allowed_types(declaration, definitions)
                value_type = type_of(value)
                if not fits(value_type, allowed):
                    wrong[f'{value_type} where {sorted(allowed)} is declared'] += 1
                    runs_wrong.add(path)
                    if len(examples) < EXAMPLES_WRONG:
                        examples.append(('WRONG TYPE', os.path.basename(path), call['name'], name,
                                         str(value)[:EXAMPLE_VALUE_CHARACTERS]))
                    continue
                inner = text_holding_json(value, allowed)
                if inner:
                    hidden[f'{inner} as text where {sorted(allowed)} is declared'] += 1
                    runs_hidden.add(path)
                    call_has_hidden = True
                    if len(examples) < EXAMPLES_ALL:
                        examples.append(('JSON AS TEXT', os.path.basename(path), call['name'], name,
                                         value[:EXAMPLE_VALUE_CHARACTERS]))
            calls_with_error += call_has_hidden and is_error(call.get('output'))
    print(f'{folder}: {len(files)} runs, {calls} calls, {values} argument values')
    print(f'  values of a type the declaration does not allow: {sum(wrong.values())} in {len(runs_wrong)} runs '
          f'{dict(wrong.most_common(COMMON_KINDS))}')
    print(f'  texts holding JSON of another allowed type: {sum(hidden.values())} in {len(runs_hidden)} runs, '
          f'{calls_with_error} of these calls answered with an error {dict(hidden.most_common(COMMON_KINDS))}')
    print(f'  arguments the tool does not have: {sum(unknown.values())}')
    for example in examples:
        print('   ', example)


def main(arguments):
    """Check the folders named in the arguments, as the module's docstring says."""
    stored = None
    if arguments[:1] == ['--schemas']:
        if len(arguments) < 2:
            sys.exit(USAGE)
        stored, arguments = Path(arguments[1]), arguments[2:]
    if not arguments:
        sys.exit(USAGE)
    if stored and stored.exists():
        with open(stored) as f:
            schemas = json.load(f)
    else:
        schemas = list_schemas()
        if stored:
            with open(stored, 'w') as f:
                json.dump(schemas, f)
    for folder in arguments:
        check_folder(folder, schemas)


if __name__ == '__main__':
    main(sys.argv[1:])
