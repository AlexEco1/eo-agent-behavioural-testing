"""
Download the benchmarks at their pinned versions and check them. configs/datasets.yaml says where
they come from and where they are saved (data_dir). A file already there is checked and kept, and a
Git clone that was stopped is made again, so a stopped download can be started again.

Also made, next to the downloads: each benchmark's work folder (tool output), linked from
adapters/<benchmark>/work; and EO-Gym's work/EO_GYM_DATA, the band files of EO_GYM_DATA.zip
(1.4 GB of content, about 3.7 GB of disk).

With --prepare-only, nothing is downloaded and no network request is made: the work folders are
made and EO-Gym's band files are unpacked from downloads that are already in place, and a download
that is missing stops the script with a message that names it.

Usage: python adapters/fetch_data.py
       python adapters/fetch_data.py --only geoagentbench
       python adapters/fetch_data.py --prepare-only [--only eo_gym]
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

import data_location as loc

HERE = Path(__file__).resolve().parent
HUB = 'https://huggingface.co'
CHUNK = 1 << 20
ATTEMPTS = 6           # tries of one request, with a longer wait after each failure
LFS_POINTER = b'version https://git-lfs.github.com/spec/v1'
HEADERS = {}
if os.environ.get('HF_TOKEN'):
    HEADERS['Authorization'] = f'Bearer {os.environ["HF_TOKEN"]}'


def get(url, **kwargs):
    """A GET that waits when the server asks and tries again when the connection fails."""
    for attempt in range(ATTEMPTS):
        try:
            reply = requests.get(url, timeout=120, **kwargs)
        except requests.RequestException:
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(2 ** attempt)
            continue
        if reply.status_code == 429 or reply.status_code >= 500:
            reply.close()
            if attempt == ATTEMPTS - 1:
                reply.raise_for_status()
            time.sleep(int(reply.headers.get('Retry-After', 2 ** attempt)))
            continue
        reply.raise_for_status()
        return reply


def file_hash(path, name, prefix=b''):
    """The hash of a file, as a hex string. name is the algorithm; prefix is hashed first."""
    digest = hashlib.new(name, prefix)
    with open(path, 'rb') as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, path, size, check, headers=None):
    """Save url at path, unless the file there already passes check. check(path) is True if good."""
    if path.exists() and path.stat().st_size == size and check(path):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    with get(url, stream=True, headers=headers) as reply, open(part, 'wb') as f:
        for chunk in reply.iter_content(CHUNK):
            f.write(chunk)
    if part.stat().st_size != size or not check(part):
        part.unlink()
        raise SystemExit(f'{path}: the download does not match its pinned hash')
    part.replace(path)
    return True


def hub_files(source):
    """The files of a pinned Hugging Face dataset, with sizes and hashes, as the Hub lists them."""
    url = f'{HUB}/api/datasets/{source["huggingface"]}/tree/{source["revision"]}'
    wanted = source.get('files')
    found, params = [], {'recursive': 'true'}
    while url:
        reply = get(url, params=params, headers=HEADERS)
        found += [f for f in reply.json() if f['type'] == 'file']
        url, params = reply.links.get('next', {}).get('url'), None
    if wanted:
        found = [f for f in found
                 if any(f['path'] == w or (w.endswith('/') and f['path'].startswith(w))
                        for w in wanted)]
    return found


def hub_check(entry):
    """Large files are named by their SHA-256, small ones by their git blob hash."""
    if entry.get('lfs'):
        return lambda path: file_hash(path, 'sha256') == entry['lfs']['oid']
    return lambda path: file_hash(path, 'sha1', f'blob {entry["size"]}\0'.encode()) == entry['oid']


def fetch_hub(source, workers):
    """Download the files of a pinned Hugging Face dataset into its folder, workers at a time, and
    check each against the hash the Hub lists. A file that is there and passes is kept."""
    target = loc.DATA_DIR / source['folder']
    files = hub_files(source)
    needed = sum(f['size'] for f in files if not (target / f['path']).exists())
    target.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(target).free
    if needed > free:
        sys.exit(f'{target}: {needed / 1e9:.1f} GB to download and {free / 1e9:.1f} GB free')
    print(f'{source["huggingface"]}: {len(files)} files, {needed / 1e9:.1f} GB to download',
          flush=True)

    def one(entry):
        """Download one file of the dataset; True if it was not there already."""
        url = f'{HUB}/datasets/{source["huggingface"]}/resolve/{source["revision"]}/{entry["path"]}'
        return download(url, target / entry['path'], entry['size'], hub_check(entry), HEADERS)

    with ThreadPoolExecutor(workers) as pool:
        got = sum(pool.map(one, files))
    print(f'{source["huggingface"]}: {got} downloaded, {len(files) - got} already there, '
          f'all checked', flush=True)


def git(folder, *command, env=None):
    """Run git in a folder and return its output. A failure stops with git's own message."""
    done = subprocess.run(['git', '-C', str(folder), *command], capture_output=True, text=True,
                          env=env)
    if done.returncode != 0:
        sys.exit(f'git {" ".join(command)} failed in {folder}:\n{done.stderr.strip()}')
    return done.stdout.strip()


def clone_pinned(source, target):
    """Make target a clone of the source at its pinned commit. This also finishes a clone that
    was stopped: init, adding the remote and fetching all do nothing twice, and the checkout
    that ends it is what gives the clone a HEAD."""
    target.mkdir(parents=True, exist_ok=True)
    # LFS files stay pointers here: fetch_lfs brings them, with no need of git-lfs
    env = {**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'}
    git(target, 'init', '--quiet')
    if 'origin' not in git(target, 'remote').split():
        git(target, 'remote', 'add', 'origin', source['git'])
    git(target, 'fetch', '--quiet', '--depth', '1', 'origin', source['commit'], env=env)
    git(target, 'checkout', '--quiet', '--force', 'FETCH_HEAD', env=env)


def fetch_git(source):
    """Clone a pinned Git repository into its folder if there is no finished clone, and stop if
    the folder is at another commit. Then bring the Git LFS files if the source has them."""
    target = loc.DATA_DIR / source['folder']
    has_head = (target / '.git').exists() and subprocess.run(
        ['git', '-C', str(target), 'rev-parse', '--verify', '--quiet', 'HEAD'],
        capture_output=True).returncode == 0
    if not has_head:
        clone_pinned(source, target)
    head = git(target, 'rev-parse', 'HEAD')
    if head != source['commit']:
        sys.exit(f'{target} is at {head}, not at the pinned {source["commit"]}')
    print(f'{source["git"]}: at {head[:7]}', flush=True)
    if source.get('lfs'):
        fetch_lfs(source, target)


def fetch_lfs(source, target):
    """Replace each Git LFS pointer by its file, through the server's batch API."""
    pointers = {}
    for name in git(target, 'ls-files').splitlines():
        path = target / name
        if path.is_file() and path.stat().st_size < 1024:
            lines = path.read_bytes().splitlines()
            if lines and lines[0] == LFS_POINTER:
                oid = lines[1].split(b':')[1].decode()
                pointers[oid] = (path, int(lines[2].split()[1]))
    print(f'{source["git"]}: {len(pointers)} Git LFS files to download', flush=True)
    oids = list(pointers)
    for start in range(0, len(oids), 100):
        batch = oids[start:start + 100]
        reply = requests.post(source['git'] + '.git/info/lfs/objects/batch', timeout=120,
                              headers={'Accept': 'application/vnd.git-lfs+json',
                                       'Content-Type': 'application/vnd.git-lfs+json'},
                              json={'operation': 'download', 'transfers': ['basic'],
                                    'objects': [{'oid': o, 'size': pointers[o][1]} for o in batch]})
        reply.raise_for_status()
        for entry in reply.json()['objects']:
            oid = entry['oid']
            path, size = pointers[oid]
            action = entry.get('actions', {}).get('download')
            if action is None:     # the server answers an object it cannot give with an error
                message = entry.get('error', {}).get('message', 'no download offered')
                sys.exit(f'{source["git"]}: no download for {path.name} (object {oid[:12]}): '
                         f'{message}')
            part = path.with_name(path.name + '.lfs')
            download(action['href'], part, size, lambda p, o=oid: file_hash(p, 'sha256') == o,
                     action.get('header'))
            part.replace(path)


def link_work(benchmark):
    """adapters/<benchmark>/work, a link to a folder next to the downloads, unless it is already
    there. A link whose folder is gone is replaced."""
    link = HERE / benchmark / 'work'
    if link.is_symlink() and not link.exists():
        link.unlink()
    if not link.exists():
        folder = loc.DATA_DIR / 'work' / benchmark
        folder.mkdir(parents=True, exist_ok=True)
        link.symlink_to(folder)


def prepare_eo_gym():
    """The work folder's EO_GYM_DATA/: the band files (*.tif) of EO_GYM_DATA.zip, 759,359 files,
    1.4 GB of content (about 3.7 GB of disk). The pictures in the archive belong to the other task
    sources and stay packed."""
    work = HERE / 'eo_gym' / 'work'
    with zipfile.ZipFile(loc.folder('eo_gym', 'huggingface') / 'EO_GYM_DATA.zip') as archive:
        names = [n for n in archive.namelist() if n.endswith('.tif')]
        missing = [n for n in names if not (work / n).exists()]
        print(f'EO_GYM_DATA.zip: {len(names)} band files, {len(missing)} to unpack', flush=True)
        archive.extractall(work, missing)


def require_downloads(name):
    """Stop with a message that names the first download of the benchmark that is not in place:
    each source's folder and, for EO-Gym, the file EO_GYM_DATA.zip."""
    wanted = [loc.DATA_DIR / source['folder'] for source in loc.CONFIG['benchmarks'][name]]
    if name == 'eo_gym':
        wanted.append(loc.folder('eo_gym', 'huggingface') / 'EO_GYM_DATA.zip')
    for path in wanted:
        if not path.exists():
            sys.exit(f'{path} is missing: --prepare-only needs the download of {name} in place '
                     f'(python adapters/fetch_data.py without --prepare-only downloads it)')


def main():
    """Download every benchmark of configs/datasets.yaml (or the one --only names), link its work
    folder and, for EO-Gym, unpack the band files. With --prepare-only, do the last two steps on
    the downloads that are there and download nothing."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    names = list(loc.CONFIG['benchmarks'])
    parser.add_argument('--only', choices=names, default=None)
    parser.add_argument('--workers', type=int, default=8,
                        help='files downloaded at once from Hugging Face')
    parser.add_argument('--prepare-only', action='store_true',
                        help='make the work folders and unpack the EO-Gym band files from '
                             'downloads that are already in place, with no network request')
    args = parser.parse_args()
    print(f'saving in {loc.DATA_DIR}', flush=True)
    selected = [args.only] if args.only else names
    if args.prepare_only:
        for name in selected:
            require_downloads(name)
    for name in selected:
        if not args.prepare_only:
            for source in loc.CONFIG['benchmarks'][name]:
                if 'huggingface' in source:
                    fetch_hub(source, args.workers)
                else:
                    fetch_git(source)
        link_work(name)
        if name == 'eo_gym':
            prepare_eo_gym()
    print('done. Next: python adapters/build_tasks.py')


if __name__ == '__main__':
    main()
