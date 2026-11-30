"""
What scripts/run_agents_config.py and scripts/judge_runs_config.py share: reading a file of
configs/, finding a model file in the models folder, and writing a value as a line of shell
assignment, quoted so that the shell reads back exactly the text. A library: those two scripts
import it, nothing runs it.
"""
import os
import shlex
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def config(name):
    """The content of a file of configs/."""
    with open(REPO / 'configs' / name, encoding='utf-8') as f:
        return yaml.safe_load(f)


def model_file(models_dir, name):
    """The path of the model file `name` in the folder `models_dir`.

    A file that lies directly in the folder is used as it is. Otherwise the folder is searched
    for a file of exactly that name below it, because a download tool lays the files out in
    subfolders (<publisher>/<repository>/<file>). The search stops the script with a message when
    there is no such file, or when there are several. A folder that does not exist (a placeholder
    not yet filled in) is not searched: the path is returned and the caller reports it.
    """
    direct = Path(models_dir) / name
    if direct.is_file() or not Path(models_dir).is_dir():
        return str(direct)
    found = sorted(Path(root) / name for root, _, files in os.walk(models_dir) if name in files)
    if not found:
        sys.exit(f'no file named {name} in the models folder {models_dir} or in a folder below it')
    if len(found) > 1:
        sys.exit(f'several files named {name} below the models folder {models_dir}, '
                 'keep one of them:\n' + '\n'.join(f'  {path}' for path in found))
    return str(found[0])


def array(name, words):
    """A shell array assignment, every word quoted."""
    return f'{name}=({" ".join(shlex.quote(str(w)) for w in words)})'


def value(name, text):
    """A shell assignment of one quoted value."""
    return f'{name}={shlex.quote(str(text))}'
