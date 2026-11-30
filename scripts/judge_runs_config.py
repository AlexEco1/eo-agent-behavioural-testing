"""
What scripts/judge_runs.sh needs to start the judge model, read from configs/judge.yaml and
configs/backend.yaml and printed as shell assignments:

  python scripts/judge_runs_config.py

The command line of the server is the one of configs/backend.yaml with the context of the judge and
the further options of configs/judge.yaml (the picture projector and the draft head). The folders of
the model server and of the model files come from configs/backend.yaml, or from the environment
variables LLAMA_SERVER_DIR and MODELS_DIR where these are set.
"""
import os

from shell_config import array, config, model_file, value


def main():
    """Print the shell assignments for starting the judge model's server."""
    judge, backend = config('judge.yaml'), config('backend.yaml')
    model, server = judge['model'], backend['server']
    folder = os.environ.get('LLAMA_SERVER_DIR') or server['folder']
    models_dir = os.environ.get('MODELS_DIR') or backend['models_dir']
    fill = {'folder': folder, 'model_file': model_file(models_dir, model['file']),
            'projector': model_file(models_dir, model['projector']), 'model': model['name'],
            'context': judge['server']['context'], 'host': server['host'], 'port': server['port']}
    command = [str(w).format(**fill) for w in list(server['command']) + list(judge['server']['options'])]
    print('\n'.join([
        value('JUDGE', model['name']), array('SERVER_CMD', command),
        value('SERVER_LIBRARY_PATH', ':'.join(p.format(**fill) for p in server['library_path'])),
        value('SERVER_FOLDER', folder), value('MODEL_FILE', fill['model_file']),
        value('PROJECTOR_FILE', fill['projector']),
        value('LIBRARY_FILE', server['library']['file']), value('LIBRARY_SHA256', server['library']['sha256']),
        value('CONTEXT', fill['context']), value('BASE', f'http://{server["host"]}:{server["port"]}'),
        value('START_WAIT', server['start_wait_seconds']),
        value('MAX_JUDGE_ERRORS_DEFAULT', judge['script']['max_judge_errors'])]))


if __name__ == '__main__':
    main()
