"""
What scripts/run_agents.sh needs for one model and one run number, read from configs/backend.yaml,
configs/agent.yaml and configs/models.yaml and printed as shell assignments:

  python scripts/run_agents_config.py <model> <run number> [<list of runs>]

The list of runs is `runs` of configs/agent.yaml, or the JSON file named as the third argument (a
list in the format of configs/pairs.json). The number of its entries is what the script counts
transcripts against.

The folders of the model server and of the model files come from configs/backend.yaml, or from the
environment variables LLAMA_SERVER_DIR, LLAMA_PATCHED_SERVER_DIR and MODELS_DIR where these are set.
The model file may lie in a subfolder of the models folder (see `model_file` in shell_config.py).
"""
import json
import os
import sys
from pathlib import Path

from shell_config import REPO, array, config, model_file, value


def number_of_runs(runs_file):
    """How many runs the list of runs holds, or an empty text where the list is not there."""
    runs_file = REPO / runs_file
    if not runs_file.exists():
        return ''
    with open(runs_file) as f:
        return len(json.load(f))


def server_lines(model, backend, loop):
    """The assignments for a model that a local server serves. Adds `--server-library` to `loop`
    for a model served from the folder with the replaced library file."""
    entry = (backend.get('models') or {}).get(model)
    if not entry:
        sys.exit(f'no file for model {model!r} in configs/backend.yaml')
    server = backend['server']
    part = backend['patched'] if entry.get('patched') else server
    folder_variable = 'LLAMA_PATCHED_SERVER_DIR' if entry.get('patched') else 'LLAMA_SERVER_DIR'
    folder = os.environ.get(folder_variable) or part['folder']
    models_dir = os.environ.get('MODELS_DIR') or backend['models_dir']
    fill = {'folder': folder, 'model_file': model_file(models_dir, entry['file']), 'model': model,
            'context': entry.get('context', server['context']), 'host': server['host'], 'port': server['port']}
    if entry.get('patched'):
        loop += ['--server-library', str(Path(folder) / part['library']['file'])]
    return [array('SERVER_CMD', [str(w).format(**fill) for w in server['command']]),
            value('SERVER_LIBRARY_PATH', ':'.join(p.format(**fill) for p in server['library_path'])),
            value('SERVER_FOLDER', folder), value('MODEL_FILE', fill['model_file']),
            value('LIBRARY_FILE', part['library']['file']), value('LIBRARY_SHA256', part['library']['sha256']),
            value('CONTEXT', fill['context']), value('BASE', f'http://{server["host"]}:{server["port"]}'),
            value('START_WAIT', server['start_wait_seconds'])]


def main(arguments):
    """Print the shell assignments for the model and the run number in the arguments."""
    if len(arguments) not in (2, 3):
        sys.exit(__doc__)
    model, run = arguments[0], int(arguments[1])
    agent, backend, models = config('agent.yaml'), config('backend.yaml'), config('models.yaml')
    if model not in models:
        sys.exit(f'no settings for model {model!r} in configs/models.yaml')
    if run not in agent['seeds']:
        sys.exit(f'no seed for run {run} in configs/agent.yaml')
    api = models[model].get('api')
    out = Path(agent['transcripts']) / model.replace('/', '_') / f'run{run}'
    runs = arguments[2] if len(arguments) == 3 else agent['runs']
    if len(arguments) == 3 and not (REPO / runs).is_file():
        sys.exit(f'no list of runs {runs}')
    loop = ['loop/run.py', runs, '--model', model, '--run', run]
    lines = [value('API', api or ''), value('OUT', out), value('RUNS', runs),
             value('WANT', number_of_runs(runs))]
    if api:
        service = (backend.get('api') or {}).get(api)
        if not service:
            sys.exit(f'no settings for the API {api!r} in configs/backend.yaml')
        lines += [value('KEY_ENV', service['key_env']),
                  value('PRIVATE_WORDS', ','.join(str(w) for w in service.get('private_words') or []))]
    else:
        lines += server_lines(model, backend, loop)
    lines.append(array('LOOP_CMD', loop))
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1:])
