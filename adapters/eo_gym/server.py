"""
EO-Gym's multispectral tools as one MCP server over stdio, for any MCP client.

The benchmark (Hugging Face dataset paperuploadacount/EO-Gym) ships its 35 tools as Python classes
in src/eo_gym/runtime/rs_tools/ and serves them through a FastAPI server over HTTP
(src/eo_gym/server/app.py). An MCP client that starts its server as a child process talks to it
over stdin/stdout, so this file imports the tool classes and serves them over stdio with fastmcp.
Nothing in the authors' code is changed.

Served tools: the 15 the authors recommend for the multispectral tasks
(DATASET_TOOL_RECOMMENDATIONS["fair1m_ms"] in src/eo_gym/runtime/registry/Tools.py). All of them
run on the CPU and make no network call: four index tools, three mask tools, the crop tool, the
three catalogue tools, the calculator, the two mask and box comparisons and the theme lookup.
--only narrows the list. The 20 other tools (vision models, stored object boxes, picture crops
for the other task sources) are not served. Tool names, argument names and descriptions are the
authors' own: the description is the class docstring, which is what their evaluation sends to
the model (eo-gym-evaluation/src/eo_gym_evaluation/tool_schema.py).

Paths. The tools read the band folders EO_GYM_DATA/<hash>/<hash>/B4.tif relative to the process's
working folder, write crops and masks to an image cache, and look folders up in an index CSV, all
set in a TOML configuration. This server works in a work folder (default: ./work next to this
file; adapters/fetch_data.py unpacks the band files there) and writes its configuration there:

  work/EO_GYM_DATA/                         the band folders (EO_GYM_DATA.zip, *.tif only)
  work/image_cache/                         what the crop and mask tools write
  work/index/masking_eo_gym_fair1m_ms.csv   the released index, capture_time as an ISO date
  work/eo_gym_paths.toml                    the configuration the authors' loader reads

The index: the released index_files/masking_eo_gym_fair1m_ms.csv writes capture_time as
day/month/year ("5/10/2020") and the authors' code parses it with pandas.to_datetime with no
format, which reads month first where both readings are possible. The folder_name column carries
the same date as eight digits (..._20201005), and the recorded tool replies show ISO dates. This
server writes a copy with capture_time in ISO form from folder_name; the authors' code then
reads every date as recorded. The released file is not touched.

Two stand-ins for the environment (the authors require Python 3.11; this runs under 3.10):
tomli is registered as tomllib, and the package eo_gym.runtime.rs_tools.tools is registered
without running its __init__.py, which imports the vision-model modules (torch, transformers)
that the served tools do not use.

Usage:
  python server.py                                    the 15 multispectral tools
  python server.py --only compute_ndvi_by_multispectral,get_multispectral_list
  python server.py --dataset <EO-Gym snapshot folder> --work <folder>
"""
import argparse
import builtins
import csv
import importlib
import inspect
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The adapters' scripts import each other by file name, so the adapters folder goes on sys.path.
sys.path.insert(0, str(HERE.parent))
import data_location as loc  # noqa: E402

# name -> (module, class), in the authors' recommendation order
TOOLS = {
    'get_multispectral_list': ('eo_gym.runtime.rs_tools.datasets.fair1m_ms',
                               'GetMultispectralList'),
    'get_previous_multispectral': ('eo_gym.runtime.rs_tools.datasets.fair1m_ms',
                                   'GetPreviousMultispectral'),
    'get_next_multispectral': ('eo_gym.runtime.rs_tools.datasets.fair1m_ms',
                               'GetNextMultispectral'),
    'crop_multispectral_image': (
        'eo_gym.runtime.rs_tools.tools.load_multispectral_image_with_crop',
        'CropMultispectralImage'),
    'compute_ndvi_by_multispectral': (
        'eo_gym.runtime.rs_tools.tools.compute_index_zonal_stats', 'ComputeNDVIByMultispectral'),
    'compute_ndwi_by_multispectral': (
        'eo_gym.runtime.rs_tools.tools.compute_index_zonal_stats', 'ComputeNDWIByMultispectral'),
    'compute_ndbi_by_multispectral': (
        'eo_gym.runtime.rs_tools.tools.compute_index_zonal_stats', 'ComputeNDBIByMultispectral'),
    'compute_ndsi_by_multispectral': (
        'eo_gym.runtime.rs_tools.tools.compute_index_zonal_stats', 'ComputeNDSIByMultispectral'),
    'compute_water_mask_by_multispectral': ('eo_gym.runtime.rs_tools.tools.compute_water_mask',
                                            'ComputeWaterMaskByMultispectral'),
    'compute_vegetation_mask_by_multispectral': (
        'eo_gym.runtime.rs_tools.tools.compute_vegetation_mask',
        'ComputeVegetationMaskByMultispectral'),
    'compute_urban_mask_by_multispectral': ('eo_gym.runtime.rs_tools.tools.compute_urban_mask',
                                            'ComputeUrbanMaskByMultispectral'),
    'get_bbox_geospatial_relationship': ('eo_gym.runtime.rs_tools.tools.basic_python_tools',
                                         'GetBboxGeospatialRelationship'),
    'basic_calculator': ('eo_gym.runtime.rs_tools.tools.basic_python_tools', 'BasicCalculator'),
    'get_mask_geospatial_relationship': ('eo_gym.runtime.rs_tools.tools.basic_python_tools',
                                         'GetMaskGeospatialRelationship'),
    'theme_index_lookup': ('eo_gym.runtime.rs_tools.tools.theme_index_lookup', 'ThemeIndexLookup'),
}

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--dataset', default=str(loc.folder('eo_gym', 'huggingface')),
                    help='the EO-Gym snapshot (holds src/, datasets/, index_files/, config/)')
parser.add_argument('--work', default=str(HERE / 'work'),
                    help='work folder holding EO_GYM_DATA/; image_cache/, index/ and the '
                         'configuration are created inside it')
parser.add_argument('--only', default=None,
                    help='comma-separated tool names to expose; default: all 15')
args = parser.parse_args()

dataset = Path(args.dataset).resolve()
src = dataset / 'src'
if not (src / 'eo_gym').is_dir():
    sys.exit(f'no src/eo_gym at {dataset}; pass --dataset')
work = Path(args.work).resolve()
bands = work / 'EO_GYM_DATA'
if not bands.is_dir():
    sys.exit(f'no band folders at {bands}: run "python adapters/fetch_data.py --only eo_gym" first '
             f'(it unpacks the *.tif files of EO_GYM_DATA.zip there)')
(work / 'image_cache').mkdir(parents=True, exist_ok=True)
(work / 'VQA_outputs').mkdir(exist_ok=True)

# 1. The index with ISO dates, from the released one.
index_src = dataset / 'index_files' / 'masking_eo_gym_fair1m_ms.csv'
index = work / 'index' / 'masking_eo_gym_fair1m_ms.csv'
if not index.exists() or index.stat().st_mtime < index_src.stat().st_mtime:
    index.parent.mkdir(exist_ok=True)
    disagree = 0
    with open(index_src, newline='', encoding='utf-8') as f_in, \
            open(index, 'w', newline='', encoding='utf-8') as f_out:
        reader = csv.DictReader(f_in)
        writer = csv.DictWriter(f_out, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            digits = row['folder_name'].rsplit('_', 1)[-1]
            iso = f'{digits[:4]}-{digits[4:6]}-{digits[6:8]}'
            day, month, year = row['capture_time'].split('/')
            released = (int(year), int(month), int(day))
            if released != (int(digits[:4]), int(digits[4:6]), int(digits[6:8])):
                disagree += 1
            row['capture_time'] = iso
            writer.writerow(row)
    print(f'eo_gym: wrote {index} with ISO dates from folder_name; {disagree} rows where the '
          f'released day/month/year disagrees with folder_name', file=sys.stderr)

# 2. The configuration the authors' loader reads (config_loader.py, env EO_GYM_CONFIG_FILE).
toml = work / 'eo_gym_paths.toml'
toml.write_text(f'''# written by adapters/eo_gym/server.py; the keys are those of the authors' config/paths.toml
[paths]
data_dir = "{work}"
local_data_root = "{work}"
image_cache_dir = "{work / 'image_cache'}"
vqa_outputs_dir = "{work / 'VQA_outputs'}"
vqa_mask_mapping_dir = "{dataset / 'index_files'}"
eo_gym_fair1m_ms_csv = "{index}"

[server]
device = "cpu"
preload_models = []
''')
os.environ['EO_GYM_CONFIG_FILE'] = str(toml)
os.chdir(work)                   # the tools read EO_GYM_DATA/... relative to the working folder
sys.dont_write_bytecode = True   # no __pycache__ under the dataset

# 3. The two stand-ins (see the module docstring).
import tomli  # noqa: E402
sys.modules.setdefault('tomllib', tomli)
sys.path.insert(0, str(src))
rs_tools = importlib.import_module('eo_gym.runtime.rs_tools')      # its __init__ is lazy
tools_pkg = types.ModuleType('eo_gym.runtime.rs_tools.tools')
tools_pkg.__path__ = [str(src / 'eo_gym' / 'runtime' / 'rs_tools' / 'tools')]
tools_pkg.__package__ = 'eo_gym.runtime.rs_tools.tools'
sys.modules['eo_gym.runtime.rs_tools.tools'] = tools_pkg
rs_tools.tools = tools_pkg

# 4. Over stdio, anything printed to stdout would corrupt the protocol: send prints to stderr.
_print = builtins.print


def _print_to_stderr(*a, **k):
    """print, to stderr unless a file is given."""
    k.setdefault('file', sys.stderr)
    _print(*a, **k)


builtins.print = _print_to_stderr

from fastmcp import FastMCP  # noqa: E402

server = FastMCP('eo_gym')
wanted = set(args.only.split(',')) if args.only else set(TOOLS)
unknown = wanted - set(TOOLS)
if unknown:
    sys.exit(f'unknown tools: {sorted(unknown)}')
for name, (module, class_name) in TOOLS.items():
    if name in wanted:
        klass = getattr(importlib.import_module(module), class_name)
        instance = klass(device='cpu')
        # output_schema=None: no check of a reply against the return annotation. Two annotations
        # are wrong in the authors' code (crop_multispectral_image says List[str] and returns a
        # list of dicts; the mask tools say str and answer an error message as text), and their
        # own server sends every reply as text without checking it.
        server.tool(instance.__call__, name=name, description=inspect.getdoc(klass),
                    output_schema=None)
_print(f'eo_gym MCP server: {len(wanted)} tools, working in {work}', file=sys.stderr)

if __name__ == '__main__':
    server.run(transport='stdio', show_banner=False)
