"""
What the three benchmark readers (adapters/<benchmark>/read_tasks.py) share: the flags of the
common task record, the facts read from an input file, and the saved replay results.

Each flag starts at not_checked, and only a check that ran changes it. Nothing here judges a task
or leaves one out; choosing tasks is a filter over the flags.

This is a library: adapters/build_tasks.py and the readers import it, nothing runs it. It is
imported from the adapters folder, so the scripts that use it put that folder on sys.path.
"""
import ast
import getpass
import gzip
import hashlib
import json
import re
import socket
from pathlib import Path

import numpy as np

import data_location

# rasterio, fiona and netCDF4 are imported inside the functions that open a file. They are slow to
# load, and they read PROJ_DATA and GDAL_DATA when they load, which gdal_env.py has to set first.

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / 'tasks' / 'evidence'
SHA_CACHE = data_location.DATA_DIR / '.sha256_cache.json'

FLAGS = ['calls_stored_table_tool', 'calls_tool_with_stored_answers', 'needs_account_or_key',
         'calls_vision_model_tool', 'recorded_chain_runs', 'recorded_replies_reproduced',
         'tool_broken_as_shipped', 'recording_has_error', 'inputs_released',
         'task_text_names_wrong_file', 'georeferenced_input_without_crs',
         'question_year_not_in_inputs', 'question_not_english', 'question_refers_to_options']

INPUT_KEYS = ['path', 'sha256', 'companions', 'kind', 'used_as', 'sensor', 'product', 'band',
              'date', 'crs', 'pixel_size', 'extent', 'band_values', 'feature_count',
              'geometry_type', 'known_from', 'not_known']

# question_refers_to_options: one fixed list, so that anyone gets the same result
OPTION_WORDS = re.compile(r'\b(?:options?|choices?|choose|select|which of)\b', re.I)
CJK = re.compile(r'[一-鿿]')
YEAR = re.compile(r'\b(19\d\d|20\d\d)\b')

RASTER, VECTOR, NETCDF = 'raster', 'vector', 'netcdf'
KINDS = {'.tif': RASTER, '.tiff': RASTER, '.shp': VECTOR, '.geojson': VECTOR, '.gpkg': VECTOR,
         '.nc': NETCDF, '.png': 'image', '.jpg': 'image', '.jpeg': 'image', '.csv': 'table',
         '.xlsx': 'table', '.graphml': 'graph', '.pkl': 'pickle', '.json': 'json'}


def new_flags():
    """A flag dictionary with every flag at not_checked."""
    return {flag: 'not_checked' for flag in FLAGS}


def yes_no(value):
    """'yes' if value is true, else 'no'."""
    return 'yes' if value else 'no'


def walk(x):
    """Every string inside nested arguments."""
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk(v)


def string_constant(path, name):
    """A module-level string of the authors' code, read without importing that code."""
    for node in ast.parse(Path(path).read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name
                                                for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f'{name} not in {path}')


def function_names(files):
    """The top-level functions of the authors' code, read without importing that code."""
    return {node.name for f in files
            for node in ast.parse(Path(f).read_text(encoding='utf-8')).body
            if isinstance(node, ast.FunctionDef)}


# ---- what a benchmark's tools tell a model about a file, and which of them change data --------
# Each reader declares its benchmark's list by hand, from the tool definitions its server
# serves; these are the words the lists use.
TOOL_REPLIES = ['file listing', 'dates', 'sensor', 'band names', 'extent', 'coordinate system',
                'pixel size', 'data type', 'no-data value', 'no-data share', 'value statistics',
                'threshold count', 'feature count', 'geometry type', 'unit']
TOOL_CHANGES = ['reproject', 'align or resample', 'convert', 'mask', 'download']


def tool_facts(source, replies, changes, notes, tools):
    """The tool_facts key of a benchmark's entry in configs/benchmarks.yaml. replies and changes
    map a tool to (words, what it does in a sentence). The words no tool of the benchmark uses
    are listed too, so that a missing word reads as "no tool", not as "not looked at"."""
    unknown = sorted((set(replies) | set(changes)) - set(tools))
    assert not unknown, f'tool facts name tools the server does not serve: {unknown}'
    out = {'read_from': source}
    for key, word, table, words in (('replies', 'facts', replies, TOOL_REPLIES),
                                    ('changes', 'does', changes, TOOL_CHANGES)):
        used = {w for ws, _ in table.values() for w in ws}
        assert used <= set(words), f'not among the words for {key}: {sorted(used - set(words))}'
        out[key] = {tool: {word: list(ws), 'what': what} for tool, (ws, what) in table.items()}
        out[f'no_tool_{key}'] = [w for w in words if w not in used]
    out['notes'] = notes
    return out


# ---- hashes --------------------------------------------------------------------------------
_sha = json.loads(SHA_CACHE.read_text()) if SHA_CACHE.exists() else {}
# A cache entry is a list of three: the file's size and time, its hash, what the file holds.
STAMP, DIGEST, HOLDS = range(3)


def _cached(path, layer=None):
    """The cache entry of a file, or of one layer of it: [size and time, hash, what the file
    holds]. An entry made for another size or time of the file is dropped."""
    path = Path(path).resolve()
    stat = path.stat()
    stamp = [stat.st_size, stat.st_mtime]
    key = str(path) if layer is None else f'{path}#{layer}'
    entry = _sha.get(key)
    if not entry or entry[STAMP] != stamp:
        entry = _sha[key] = [stamp, None, None]
    while len(entry) < 3:       # an entry that holds the hash only is filled up
        entry.append(None)
    return entry


def sha256(path):
    """The hash of a file; a local cache, keyed on size and time, avoids reading it twice."""
    entry = _cached(path)
    if entry[DIGEST] is None:
        digest = hashlib.sha256()
        with open(path, 'rb') as f:
            while block := f.read(1 << 20):
                digest.update(block)
        entry[DIGEST] = digest.hexdigest()
    return entry[DIGEST]


def save_sha_cache():
    """Write the hash cache next to the downloads."""
    SHA_CACHE.parent.mkdir(parents=True, exist_ok=True)
    SHA_CACHE.write_text(json.dumps(_sha))


def input_set(inputs):
    """The same hash for tasks with identical input files."""
    hashes = sorted(i['sha256'] or i['path'] for i in inputs)
    return hashlib.sha256('\n'.join(hashes).encode()).hexdigest()


# ---- facts a file states about itself -------------------------------------------------------
def kind_of(name):
    """The kind of a file from its name's suffix: raster, vector, table and so on."""
    return KINDS.get(Path(name).suffix.lower(), Path(name).suffix.lower().lstrip('.') or 'other')


# What each file stated when it was opened, kept for the run: several tasks read the same file.
_raster, _vector, _netcdf = {}, {}, {}


def raster_facts(path):
    """Coordinate system, pixel size and tags of a raster. opened=False if it does not open."""
    path = str(path)
    if path not in _raster:
        import rasterio
        try:
            with rasterio.open(path) as src:
                _raster[path] = {'opened': True, 'crs': str(src.crs) if src.crs else None,
                                 'pixel_size': [round(abs(src.res[0]), 6),
                                                round(abs(src.res[1]), 6)],
                                 'tags': src.tags(),
                                 'descriptions': [d for d in src.descriptions if d]}
        except Exception:       # any failure to open, whatever the driver says, is "not opened"
            _raster[path] = {'opened': False, 'crs': None, 'pixel_size': None, 'tags': {},
                             'descriptions': []}
    return _raster[path]


def vector_facts(path, layer=None):
    """Coordinate system of a vector file or layer. opened=False if it does not open."""
    key = (str(path), layer)
    if key not in _vector:
        import fiona
        try:
            with fiona.open(str(path), layer=layer) as src:
                _vector[key] = {'opened': True, 'crs': str(src.crs) if src.crs else None}
        except Exception:       # as for a raster: any failure to open means "not opened"
            _vector[key] = {'opened': False, 'crs': None}
    return _vector[key]


def netcdf_facts(path):
    """A NetCDF states its coordinates as a CF grid mapping or as lat/lon variables."""
    path = str(path)
    if path not in _netcdf:
        import netCDF4
        crs = None
        try:
            with netCDF4.Dataset(path) as nc:
                for var in nc.variables.values():
                    if 'grid_mapping' in var.ncattrs():
                        mapping = nc.variables.get(var.getncattr('grid_mapping'))
                        crs = getattr(mapping, 'grid_mapping_name', var.getncattr('grid_mapping'))
                        break
                names = {n.lower() for n in nc.variables}
                if crs is None and names & {'lat', 'latitude'} and names & {'lon', 'longitude'}:
                    crs = 'lat/lon coordinates'
            _netcdf[path] = {'opened': True, 'crs': crs}
        except Exception:       # as for a raster: any failure to open means "not opened"
            _netcdf[path] = {'opened': False, 'crs': None}
    return _netcdf[path]


# ---- what a file holds ------------------------------------------------------------------------
# Read once per file and kept in the cache of the hashes, since reading every pixel of every
# input takes minutes.
def _number(x, digits=7):
    """A number as JSON can hold it: an integer where the value is one, nan, inf or -inf as
    text, and otherwise rounded to seven significant digits (what a 32-bit float carries)."""
    x = float(x)
    if x != x or x in (float('inf'), float('-inf')):
        return str(x)
    if x == int(x) and abs(x) < 1e15:
        return int(x)
    return float(f'{x:.{digits}g}') if digits else x


def _raster_holds(path):
    """Extent and, per band, data type, no-data value, share of valid pixels, range of the valid
    values and unit. A pixel is valid if it is not the file's no-data value, not masked out by
    the file's mask or alpha band, and a finite number."""
    import rasterio
    with rasterio.open(path) as src:
        bands = []
        for b in range(1, src.count + 1):
            values = src.read(b)
            valid = src.read_masks(b) > 0
            if values.dtype.kind == 'f':
                valid &= np.isfinite(values)
            values = values[valid]
            nodata = src.nodatavals[b - 1]
            band = {'band': b, 'data_type': src.dtypes[b - 1],
                    'nodata': None if nodata is None else _number(nodata, digits=None),
                    'valid_share': round(values.size / valid.size, 6) if valid.size else None,
                    'min': None, 'max': None, 'p01': None, 'p99': None,
                    'unit': src.units[b - 1] or None}
            if values.size:
                exact = None if values.dtype.kind in 'iu' else 7
                p01, p99 = np.percentile(values, [1, 99])
                band.update(min=_number(values.min(), exact), max=_number(values.max(), exact),
                            p01=_number(p01), p99=_number(p99))
            bands.append(band)
        # a file with no georeferencing reports its pixel grid as bounds: not an extent
        extent = None if src.transform.is_identity else [round(v, 8) for v in src.bounds]
        return {'extent': extent, 'band_values': bands}


def _vector_holds(path, layer):
    """Extent, number of features and the geometry types of the features."""
    import fiona
    with fiona.open(str(path), layer=layer) as src:
        types = {(feature['geometry'] or {'type': None})['type'] for feature in src}
        count = len(src)
        return {'extent': [round(v, 8) for v in src.bounds] if types - {None} else None,
                'feature_count': count, 'geometry_type': sorted(t for t in types if t) or None}


REASONS = {'extent': {RASTER: 'the file has no georeferencing',
                      VECTOR: 'no feature has a geometry'},
           'geometry_type': {VECTOR: 'no feature has a geometry'},
           'unit': {RASTER: 'the file states no unit'}}


def describe(entry, path, read_as=None, layer=None):
    """Fill the keys of an input that say what its file holds: extent, band_values (with the
    unit of each band), feature_count and geometry_type. known_from names the source of each
    one that is filled; not_known gives the reason for each one that applies to the kind of
    file and is empty. read_as says how to open a file whose kind does not say it (a GeoPackage
    layer)."""
    read_as = read_as or entry['kind']
    entry.update(extent=None, band_values=None, feature_count=None, geometry_type=None,
                 not_known={})
    keys = {RASTER: ['extent', 'band_values', 'unit'],
            VECTOR: ['extent', 'feature_count', 'geometry_type']}.get(read_as)
    if keys is None:
        if read_as in (NETCDF, 'image'):        # these hold a grid of values, which is not read
            entry['not_known'] = {key: 'not read for this kind of file'
                                  for key in ('extent', 'band_values')}
        return entry
    if path is None or not Path(path).exists():
        entry['not_known'] = {key: 'the file is not released' for key in keys}
        return entry
    cached = _cached(path, layer)
    if cached[HOLDS] is None:
        try:
            cached[HOLDS] = (_raster_holds(path) if read_as == RASTER
                             else _vector_holds(path, layer))
        except Exception as error:      # the error's name is kept as the reason, whatever it is
            cached[HOLDS] = {'error': type(error).__name__}
    holds = cached[HOLDS]
    if 'error' in holds:
        entry['not_known'] = {key: f'the file does not open ({holds["error"]})' for key in keys}
        return entry
    for key in keys:
        if key == 'unit':       # held per band, inside band_values
            known = any(band['unit'] for band in holds['band_values'])
        else:
            entry[key] = holds[key]
            known = holds[key] is not None
        if known:
            entry['known_from'][key] = 'file'
        else:
            entry['not_known'][key] = REASONS[key][read_as]
    return entry


# ---- saying once what repeats in every input ------------------------------------------------
def _filled(entry, key):
    """Whether the input's key holds a value (for 'unit', whether any band states one)."""
    if key == 'unit':       # held per band, inside band_values
        return any(band['unit'] for band in entry['band_values'] or [])
    return entry[key] is not None


def whole(entry, table, usual):
    """known_from or not_known of an input in full, from its short form and the usual texts of
    its benchmark and kind of input (configs/benchmarks.yaml, usual_known_from and
    usual_not_known). known_from speaks of the keys that are filled, not_known of the empty ones;
    such a key with no entry of its own has the usual text, and an entry of null says that
    it has none."""
    speaks_of_filled = table == 'known_from'
    out = {key: text for key, text in usual.get(entry['kind'], {}).items()
           if key not in entry[table] and _filled(entry, key) == speaks_of_filled}
    out.update({key: text for key, text in entry[table].items() if text is not None})
    return out


def shorten(records, table):
    """Take out of every input's known_from (or not_known) the entries that say what is usual
    for its kind of input, and return the usual texts, {kind: {key: text}}: the text most
    inputs of that kind carry for the key. whole() gives the full form back; this is checked
    here for every input."""
    speaks_of_filled = table == 'known_from'
    counts = {}
    for r in records:
        for i in r['inputs']:
            for key, text in i[table].items():
                if _filled(i, key) == speaks_of_filled:
                    by_text = counts.setdefault(i['kind'], {}).setdefault(key, {})
                    by_text[text] = by_text.get(text, 0) + 1
    usual = {kind: {key: max(sorted(by_text), key=by_text.get) for key, by_text in keys.items()}
             for kind, keys in counts.items()}
    for r in records:
        for i in r['inputs']:
            full = i[table]
            short = {key: text for key, text in full.items()
                     if not (_filled(i, key) == speaks_of_filled
                             and usual[i['kind']].get(key) == text)}
            short.update({key: None for key in usual.get(i['kind'], {})
                          if key not in full and _filled(i, key) == speaks_of_filled})
            i[table] = short
            assert whole(i, table, usual) == full, f'{r["id"]} {i["path"]}: {table} lost an entry'
    return usual


def without_crs(geo_files):
    """The flag georeferenced_input_without_crs, from (kind, opened, crs) of a task's files."""
    geo = [(opened, crs) for kind, opened, crs in geo_files if kind in (RASTER, VECTOR, NETCDF)]
    if not geo:
        return 'not_applicable'
    return yes_no(any(opened and not crs for opened, crs in geo))


def options_flag(questions, has_options):
    """question_refers_to_options and its note: per style, the styles whose wording matches."""
    if not has_options:
        return 'not_applicable', None
    styles = [q['style'] for q in questions if OPTION_WORDS.search(q['text'])]
    return yes_no(styles), ('matches in ' + ', '.join(styles)) if styles else None


# ---- keeping the name of this machine out of the outputs ------------------------------------
# Words that also occur in ordinary text. A user or host name that is one of them is a leak only
# where it is a part of a path or an e-mail address, so a build is not stopped by the word "user"
# in a tool description. Any other name is a leak wherever it occurs.
ORDINARY_WORDS = {'user', 'admin', 'test', 'data', 'work', 'linux', 'server', 'root', 'ubuntu',
                  'debian', 'host', 'localhost', 'guest', 'main', 'laptop', 'desktop', 'default',
                  'local', 'home', 'build', 'study', 'demo', 'cloud', 'docker', 'worker', 'node'}


def machine_names():
    """The user name and the host name of this machine, and the host name's first part."""
    host = socket.gethostname()
    return {getpass.getuser(), host, host.split('.')[0]}


def leaks_name(text, name):
    """Whether text holds the name in a way that gives the machine away: any occurrence of a
    name that is no ordinary word, otherwise only as a part of a path or in an e-mail address.
    Names of three characters or fewer are not looked for."""
    if len(name) <= 3:
        return False
    word = re.escape(name)
    if name.lower() not in ORDINARY_WORDS:
        return re.search(word, text, re.I) is not None
    as_path_part = rf'[/\\]{word}(?=[/\\\s\'"\]),;:]|$)'
    in_address = rf'(?<![\w.]){word}@|@{word}(?![\w-])'
    return re.search(as_path_part + '|' + in_address, text, re.I | re.M) is not None


def check_no_machine_details(text, where):
    """The outputs are published: stop if this machine's user or host name is in text."""
    for name in sorted(machine_names()):
        if leaks_name(text, name):
            raise SystemExit(f'{where} holds the local name "{name}"; nothing should carry it')


# ---- the saved replay results ---------------------------------------------------------------
def _local_path_pattern():
    """The pattern of an absolute local path: any path under a home, mount, temporary or user
    folder, under this repository or under the folder of the downloads, wherever those are."""
    roots = ['/home', '/mnt', '/tmp', '/media', '/Users', '/root']
    roots += [str(REPO), str(data_location.DATA_DIR)]
    alternatives = '|'.join(re.escape(root.rstrip('/')) for root in dict.fromkeys(roots))
    return re.compile(rf"(?<![\w./-])(?:{alternatives})/[^\s'\"\],;:)]+")


LOCAL_PATH = _local_path_pattern()


def scrub(x):
    """Replace local absolute paths by their last component."""
    if isinstance(x, str):
        return LOCAL_PATH.sub(lambda m: '<local>/' + Path(m.group(0)).name, x)
    if isinstance(x, dict):
        return {scrub(k): scrub(v) for k, v in x.items()}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    return x


def _stored_results_not_in(benchmark, stem, new_results, task_of):
    """The results of tasks/evidence/<benchmark>/<stem>.json.gz for the tasks that new_results
    does not hold, in their stored order. Empty where no such file is stored, and for a replay of
    all tasks."""
    stored = EVIDENCE / benchmark / (stem + '.json.gz')
    if not stored.exists():
        return []
    with gzip.open(stored, 'rt', encoding='utf-8') as f:
        old_results = json.load(f)['results']
    replayed = {task_of(r) for r in new_results}
    return [r for r in old_results if task_of(r) not in replayed]


def pack_evidence(benchmark, files, task_of):
    """Write the replay results into tasks/evidence/<benchmark>/, paths removed and compressed.
    files are in order; of a task that two files hold, only the later result is kept.

    A file written here replaces the evidence file of the same name, except that the results the
    stored file holds for tasks the new file does not hold are kept. The repository ships the
    results of 71 tasks only, so a replay of some tasks must not shrink them. The other evidence
    files of the benchmark stay: EO-Gym's two splits are replayed one at a time, and replaying one
    split must not delete the evidence of the other."""
    loaded = []
    for f in files:
        with open(f, encoding='utf-8') as handle:
            loaded.append((Path(f), json.load(handle)))
    newest = {}
    for path, data in loaded:
        for result in data.get('results', []):
            newest[task_of(result)] = path.name
    texts = {}
    for path, data in loaded:
        data['results'] = [r for r in data.get('results', [])
                           if newest[task_of(r)] == path.name]
        if data['results']:
            data['results'] += _stored_results_not_in(benchmark, path.stem, data['results'],
                                                      task_of)
            texts[path.stem + '.json.gz'] = json.dumps(scrub(data), ensure_ascii=False,
                                                       sort_keys=True)
    for name, text in texts.items():       # nothing is replaced before every text has passed
        check_no_machine_details(text, name)
    folder = EVIDENCE / benchmark
    folder.mkdir(parents=True, exist_ok=True)
    for path, _ in loaded:
        (folder / (path.stem + '.json.gz')).unlink(missing_ok=True)
    for name, text in texts.items():
        # mtime=0 and no name in the header: the same results give the same bytes
        with open(folder / name, 'wb') as raw:
            with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
                gz.write(text.encode())


def load_evidence(benchmark, task_of):
    """task id -> (its replay result, the facts of its run), from tasks/evidence/. Where two
    files hold the same task, the one that sorts last by name wins."""
    out = {}
    for path in sorted((EVIDENCE / benchmark).glob('*.json.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            data = json.load(f)
        facts = {'file': path.name[:-len('.json.gz')],
                 'network': data.get('network'), 'environment': data.get('environment')}
        for result in data['results']:
            out[task_of(result)] = (result, facts)
    return out


def replay_block(facts=None, cause=None, repaired_args=None, compared_how=None, answered_from=None):
    """The record's replay key. Its facts are empty where the replay did not save them; results
    from before the scripts saved them have no environment or answered_from."""
    if facts is None:
        return {'file': None, 'network': None, 'environment': None, 'cause': None,
                'repaired_args': None, 'compared_how': None, 'answered_from': None}
    network = facts['network']
    if isinstance(network, bool):
        network = 'on' if network else 'blocked'
    environment = facts['environment']
    if environment:         # the package versions stay in the evidence file
        environment = {k: environment.get(k) for k in ('python', 'system')}
    return {'file': facts['file'], 'network': network, 'environment': environment,
            'cause': cause, 'repaired_args': repaired_args, 'compared_how': compared_how,
            'answered_from': answered_from}


def record(*, id, benchmark, group, source, questions, inputs_line, task_args, inputs, chain,
           answer, flags, notes, replay):
    """One line of tasks/tasks.jsonl, with its keys in the order of the design."""
    assert list(flags) == FLAGS, f'{id}: flags out of order'
    inputs = [{key: i[key] for key in INPUT_KEYS if key in i} for i in inputs]
    return {'id': id, 'benchmark': benchmark, 'group': group, 'source': source,
            'questions': questions, 'inputs_line': inputs_line, 'task_args': task_args,
            'inputs': inputs, 'input_set': input_set(inputs), 'recorded_chain': chain,
            'answer': answer, 'flags': flags, 'flag_notes': notes, 'replay': replay}
