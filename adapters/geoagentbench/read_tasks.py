"""
GeoAgentBench tasks as common task records (adapters/build_tasks.py runs this).

Everything comes from benchmark/benchmark.csv. The question is the text the authors' runner sends
(runners/run_benchmark.py): the task description, "Data: ..." and "Drawing Style: ...". The inputs
of a task are the dataset files its recorded chain reads and those its data description names.
"""
import json
import re
from pathlib import Path

import pandas as pd

import data_location
import task_record as tr

HERE = Path(__file__).resolve().parent
REPO = data_location.folder('geoagentbench', 'git')
DATASET = REPO / 'dataset'
BENCHMARK = 'geoagentbench'
TASK_COUNT = 57        # the tasks of benchmark.csv: a full replay has this many results

# Causes read from the tool source after the replay
TOOL_BUGS = {
    27: 'tune_model_hyperparameters (GeoAI.py line 171) imports pandas inside the function after '
        'using it at line 134',
    35: 'csv_to_points (Data.py line 969) uses pandas.read_csv, the file imports pandas only as pd',
    37: 'calculate_area_above_threshold (Spatial.py line 977) calls box() without importing it',
    38: 'classify_hotspots (Spatial.py line 365) returns numpy.int64 counts the server cannot '
        'serialise; the file is written and the map is drawn',
}
RECORDING_ERRORS = {
    55: 'the last call passes legend_kwds "shrink" as the text "0.5"',
    56: 'the chains of tasks 56 and 57 are swapped: this chain writes the Result of task 57',
    57: 'the chains of tasks 56 and 57 are swapped: this chain writes the Result of task 56',
}
OTHER_CAUSES = {32: 'file-name case: the chain reads Before_Storm.tif and After_Storm.tif, the '
                    'released files are Before_storm.tif and After_storm.tif'}
SIDECARS = {'.dbf', '.shx', '.prj', '.cpg', '.sbn', '.sbx', '.qix'}
SENSORS = ['Landsat 5', 'Landsat 7', 'Landsat 8', 'Landsat 9', 'Landsat', 'Sentinel-2', 'Sentinel',
           'MODIS']
# What the 133 served tools tell a model about a file, and which of them change data: read from
# the tool definitions (the repository's toolbox/*.py). One line per tool that
# does one of these things; the other tools compute a product and reply its path.
TOOL_REPLIES = {
    'get_raster_info': (['extent', 'coordinate system', 'pixel size', 'data type', 'no-data value',
                         'no-data share', 'value statistics'],
                        'shape, number of bands, data types, coordinate system and whether it is '
                        'geographic or projected, bounds, pixel size, and per band the no-data '
                        'value, the percentage of no-data pixels and the minimum and maximum '
                        '(from a sample where the band is large)'),
    'get_vector_info': (['extent', 'coordinate system', 'feature count', 'geometry type'],
                        'number of features, geometry types, coordinate system and whether it is '
                        'geographic or projected, bounds, area of the bounds, number of empty '
                        'geometries, and per column its type, empty values and distinct values'),
    'get_nc_info': (['data type', 'no-data value', 'value statistics', 'unit'],
                    'per variable its dimensions, shape, data type, and where the file states '
                    'them its unit, long name and fill value; minimum, maximum and mean (from a '
                    'sample where the variable is large); the global attributes'),
    'get_csv_info': (['value statistics'],
                     'number of rows, columns with their types and empty values, a summary of '
                     'the numeric columns, whether coordinate columns seem present'),
    'get_graphml_info': (['extent', 'coordinate system'],
                         'numbers of nodes and edges, coordinate system, attribute names, bounds '
                         'of the node coordinates'),
    'get_pkl_info': (['coordinate system'],
                     'type and size of the stored object, its keys, its coordinate system if it '
                     'has one'),
    'calculate_raster_difference': (['value statistics'],
                                    'minimum, maximum and mean of the difference it writes, and '
                                    'its number of valid pixels; an error if the two shapes '
                                    'differ'),
    'calculate_savi': (['value statistics'],
                       'minimum, maximum and mean of the index it writes, and its number of '
                       'valid pixels'),
    'threshold_raster': (['threshold count'], 'number of pixels that pass the threshold'),
    'build_graph_from_road_shp': (['coordinate system'], 'of the graph it writes'),
    'dissolve_polygons': (['coordinate system'], 'of the layer it writes'),
    'generate_random_points': (['coordinate system'], 'of the layer it writes'),
}
TOOL_CHANGES = {
    'reproject_vector': (['reproject'], 'writes a vector layer in the coordinate system asked for'),
    'reproject_raster': (['reproject'], 'writes a raster in the coordinate system asked for'),
    'align_raster_to_reference': (['align or resample'],
                                  'writes a raster on the grid of a reference raster (nearest, '
                                  'bilinear or cubic)'),
    'set_geojson_crs': (['convert'],
                        'writes a GeoJSON with another coordinate system named in it; the '
                        'coordinates are not changed'),
    'apply_mask_to_raster': (['mask'],
                             'writes a raster with no-data where a mask raster does not hold '
                             'the value to keep'),
    'clip_by_attribute': (['mask'], 'writes a vector layer cut to the area of another layer'),
    'export_nc_var': (['convert'], 'writes a NetCDF variable as a one-band GeoTIFF'),
    'csv_to_points': (['convert'], 'writes a table with coordinate columns as a point layer'),
    'export_vector_to_geojson': (['convert'], 'writes a vector layer as GeoJSON'),
    'raster_to_polygons': (['convert'], 'writes the non-zero pixels of a band as polygons'),
    'convert_mask_to_polygons': (['convert'], 'writes a mask raster as polygons'),
    'rasterize_polygons': (['convert', 'align or resample'],
                           'writes polygons as a raster on the grid of a reference raster'),
    'normalize_raster_values': (['convert'], 'writes a band rescaled to a range given in the call'),
    'invert_dem_values': (['convert'], 'writes a band with the sign of its values turned'),
}
TOOL_NOTES = [
    'A tool that writes a file replies its path under output/; most replies hold nothing else.',
    'weighted_sum_rasters and overlay_weighted_rasters state in their description that their '
    'inputs must be on one grid.',
]
NAMED_IN_DESCRIPTION = re.compile(r'dataset/([\w\.\-]+\.\w+)')


def task_of(result):
    """The task id of a replay result."""
    return result['task']


def replay_files():
    """The replay of all 57 tasks, with the arguments rewritten as usual."""
    file = HERE / 'runs' / 'gold_replay_default.json'
    if not file.exists():
        return []
    with open(file) as f:
        return [file] if len(json.load(f).get('results', [])) == TASK_COUNT else []


def question_text(row):
    """The text the authors' runner sends: the task description, then 'Data: ...' and
    'Drawing Style: ...' where the row has them."""
    parts = [str(row['Task Description']).strip()]
    for label, col in (('Data', 'Data Description'), ('Drawing Style', 'Drawing Style')):
        value = row[col]
        if isinstance(value, str) and value.strip():
            parts.append(f'{label}: {value.strip()}')
    return '\n'.join(parts)


def input_entry(name, chain, description):
    """name is relative to dataset/."""
    path = DATASET / name
    kind = tr.kind_of(name)
    exists = path.exists()
    used_as = []
    for call in chain:
        for arg, value in call['arguments'].items():
            if 'dataset/' + name in tr.walk(value):
                use = {'tool': call['tool'], 'arg': arg}
                bands = {k: v for k, v in call['arguments'].items()
                         if 'band' in k and k != 'bandwidth'}
                if bands:
                    use['bands'] = bands
                if use not in used_as:
                    used_as.append(use)
    companions = []
    if exists and path.suffix.lower() == '.shp':
        companions = sorted('dataset/' + p.name for p in DATASET.glob(path.stem + '.*')
                            if p.suffix.lower() in SIDECARS)
    entry = {'path': 'dataset/' + name,
             'sha256': tr.sha256(path) if exists else None, 'companions': companions, 'kind': kind,
             'used_as': used_as, 'sensor': None, 'product': None, 'band': None, 'date': None,
             'crs': None, 'pixel_size': None, 'known_from': {}}
    known = entry['known_from']
    line = next((ln for ln in str(description).splitlines() if 'dataset/' + name in ln), '')
    sensor = next((s for s in SENSORS if s.lower() in line.lower()), None)
    if sensor:
        entry['sensor'] = sensor
        known['sensor'] = 'question text'
    years = tr.YEAR.findall(line)
    if len(years) == 1:
        entry['date'] = years[0]
        known['date'] = 'question text'
    opened = False
    if exists:
        if kind == tr.RASTER:
            facts = tr.raster_facts(path)
            entry['pixel_size'] = facts['pixel_size']
            if facts['pixel_size']:
                known['pixel_size'] = 'file'
        elif kind == tr.VECTOR:
            facts = tr.vector_facts(path)
        elif kind == tr.NETCDF:
            facts = tr.netcdf_facts(path)
        else:
            facts = {'opened': False, 'crs': None}
        opened, entry['crs'] = facts['opened'], facts['crs']
        if facts['crs']:
            known['crs'] = 'file'
    tr.describe(entry, path)
    return entry, (kind, opened, entry['crs'])


def answer_of(row):
    """The answer of a task from the row's Result column: a value check, a map or a table, with
    the stored reference files that exist."""
    result = str(row['Result']).strip()
    if result.startswith('CHECK:'):
        pattern = result.split(':')[2]
        matches = sorted(p.name for p in (DATASET / 'result').glob(pattern))
        return {'kind': 'value_check', 'options': None, 'key': result, 'gold_file_key': None,
                'for_judge': result, 'reference_files': ['dataset/result/' + m for m in matches],
                'output_file': pattern, 'check_rule': result}
    is_map = result.lower().endswith('.png')
    reference = DATASET / 'result' / result
    return {'kind': 'map' if is_map else 'table', 'options': None, 'key': result,
            'gold_file_key': None,
            'for_judge': 'the reference map' if is_map else 'the reference table',
            'reference_files': ['dataset/result/' + result] if reference.exists() else [],
            'output_file': result, 'check_rule': None}


def compared_how(check):
    """One line that says what a replay's result check compared and found."""
    if check.get('kind') == 'check_rule':
        state = 'passed' if check.get('passed') else 'failed'
        return (f'rule {state}: {check.get("value_here")} here, '
                f'{check.get("value_reference")} stored')
    if check.get('kind') == 'png':
        here, ref = check['size_here'], check['size_reference']
        return f'map {here[0]}x{here[1]} against reference {ref[0]}x{ref[1]}'
    if check.get('kind') == 'csv':
        return f'table {check.get("value_here")} here, {check.get("value_reference")} stored'
    return f'{check.get("result")} ' + ('produced' if check.get('exists') else 'not produced')


def flags_of(chain_names, named, text, pairs):
    """The flags that do not depend on a replay, with the notes that go with them.
    chain_names are the dataset files the chain reads, named those the data description names,
    and pairs the (input, facts for the crs flag) of every input. Returns (flags, notes)."""
    flags, notes = tr.new_flags(), {}
    flags['calls_stored_table_tool'] = 'no'
    flags['calls_tool_with_stored_answers'] = 'no'
    flags['needs_account_or_key'] = 'no'
    flags['calls_vision_model_tool'] = 'no'
    flags['inputs_released'] = tr.yes_no(all((DATASET / n).exists() for n in chain_names))
    wrong = [n for n in named if not (DATASET / n).exists()]
    flags['task_text_names_wrong_file'] = tr.yes_no(wrong)
    if wrong:
        notes['task_text_names_wrong_file'] = ', '.join(wrong)
    flags['georeferenced_input_without_crs'] = tr.without_crs(p[1] for p in pairs)
    flags['question_not_english'] = tr.yes_no(tr.CJK.search(text))
    flags['question_refers_to_options'] = 'not_applicable'
    return flags, notes


def replay_of(tid, result, facts, flags, notes):
    """The replay flags of a task, set in flags and notes from its saved replay result, and the
    record's replay block."""
    runs = result['errors'] == 0
    flags['recorded_chain_runs'] = tr.yes_no(runs)
    flags['recorded_replies_reproduced'] = 'not_applicable'     # no replies are recorded
    broken = tid in TOOL_BUGS and not runs
    produced = result['result_check'].get('exists') or result['result_check'].get('passed')
    recording = tid in RECORDING_ERRORS and (not runs or not produced)
    flags['tool_broken_as_shipped'] = tr.yes_no(broken)
    flags['recording_has_error'] = tr.yes_no(recording)
    if broken:
        notes['tool_broken_as_shipped'] = TOOL_BUGS[tid]
    if recording:
        notes['recording_has_error'] = RECORDING_ERRORS[tid]
    cause = ('tool bug' if broken else 'recording error' if recording else
             OTHER_CAUSES[tid] if tid in OTHER_CAUSES and not runs else
             'error' if not runs else None)
    return tr.replay_block(
        facts, cause=cause,
        repaired_args=tr.yes_no(any(c['rewritten'] for c in result['tool_calls'])),
        compared_how=compared_how(result['result_check']),
        answered_from=result.get('answered_from'))


def record_of(row, evidence):
    """The common record of one row of benchmark.csv."""
    tid = int(row['ID'])
    chain = [{'tool': c['tool'], 'arguments': c.get('arguments', {})}
             for c in json.loads(row['Toolchain JSON'])]
    text = question_text(row)
    questions = [{'style': 'as released', 'text': text, 'no_options': text}]
    chain_names = []
    for call in chain:
        for value in tr.walk(call['arguments']):
            if value.startswith('dataset/') and value[8:] not in chain_names:
                chain_names.append(value[8:])
    named = list(dict.fromkeys(NAMED_IN_DESCRIPTION.findall(str(row['Data Description']))))
    names = chain_names + [n for n in named if n not in chain_names]
    pairs = [input_entry(n, chain, row['Data Description']) for n in names]
    flags, notes = flags_of(chain_names, named, text, pairs)
    replay = tr.replay_block()
    if tid in evidence:
        result, facts = evidence[tid]
        replay = replay_of(tid, result, facts, flags, notes)
    return tr.record(
        id=f'{BENCHMARK}/{tid}', benchmark=BENCHMARK, group=row['Domain'],
        source={'file': 'repo/benchmark/benchmark.csv', 'key': str(tid)}, questions=questions,
        inputs_line='', task_args=[], inputs=[p[0] for p in pairs], chain=chain,
        answer=answer_of(row), flags=flags, notes=notes, replay=replay)


def read_tasks(evidence):
    """Every task of benchmark.csv as a common record. evidence maps a task id to its saved
    replay result and the facts of its run (task_record.load_evidence)."""
    if not DATASET.exists():
        raise SystemExit(f'no dataset at {DATASET}: run adapters/fetch_data.py first')
    bench = pd.read_csv(REPO / 'benchmark' / 'benchmark.csv')
    return [record_of(row, evidence) for _, row in bench.iterrows()]


def benchmark_entry():
    """This benchmark's entry in configs/benchmarks.yaml: versions, licences, how to start its tool
    server, the authors' prompts, answer format and scorer, and what its tools tell about a file."""
    source = data_location.source('geoagentbench', 'git')
    return {
        'versions': {'questions': source['commit'], 'data': source['commit'],
                     'code': source['commit']},
        'licence': {'questions': None, 'data': None, 'code': None},
        'server': {'interpreter': 'python',
                   'arguments': ['adapters/geoagentbench/server.py'], 'worker_phase': None},
        'tool_needs': {'all tools': 'run in the server process, on CPU'},
        'system_prompt': tr.string_constant(REPO / 'prompts' / 'react.py', 'react_prompt'),
        'user_message': '{question}',
        'answer_format': 'Final Answer: a summary of what was accomplished; the files named in '
                         'the task are written to the output folder',
        'scorer': 'repo/evaluation/vlm_judge.py',
        'judge_rules': None,
        'group_source': 'benchmark.csv, column Domain',
        # an input's path, as the tools read it, starts with the first; in the download the
        # file is under the second (an input with no sha256 is not in the download)
        'path_in_download': {'dataset/': 'repo/dataset/'},
        'tool_facts': tr.tool_facts(
            'repo/toolbox/*.py, served by adapters/geoagentbench/server.py through the '
            "authors' core/mcp_server.py",
            TOOL_REPLIES, TOOL_CHANGES, TOOL_NOTES,
            tr.function_names(sorted((REPO / 'toolbox').glob('*.py')))),
    }
