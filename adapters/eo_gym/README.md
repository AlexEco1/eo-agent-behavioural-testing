# EO-Gym multispectral tasks: the authors' tools over MCP

Nothing in the authors' code or data is changed.

EO-Gym is one Hugging Face dataset, `paperuploadacount/EO-Gym`: test and training tasks from nine data
sources, 35 tools, the tool server and the evaluation code. Only the `fair1m_ms` source is used here: its
328 test tasks and 1,346 training tasks ask about folders of Sentinel-2 and Landsat band files with a
stated capture date and pixel size, and the tools they call compute spectral indices and masks from those
files. The other eight sources are RGB and SAR pictures whose tools are vision models or stored object
boxes. They are not served.

| file | what it does |
| --- | --- |
| `server.py` | one MCP server (stdio) with the 15 tools the authors recommend for the multispectral tasks |
| `replay_gold.py` | replays the recorded chain of one task or of `--all` 328 test tasks through `server.py` with no model and writes `runs/gold_replay_test.json` with the facts of the run (`../replay_facts.py`). `--split train` does the same for the 1,346 training tasks, to `runs/gold_replay_train.json` |
| `read_tasks.py` | turns the 1,674 tasks of both splits into common task records (`adapters/build_tasks.py` runs it) |
| `work/` | `EO_GYM_DATA/` (the band files), `image_cache/` (what the crop and mask tools write), `index/` and the configuration the server writes. Ignored by git |

## How the pieces fit

The tools are Python classes in `src/eo_gym/runtime/rs_tools/` of the dataset, one `__call__` each,
registered by name in `src/eo_gym/runtime/registry/Tools.py` and served by the authors through a FastAPI
server over HTTP (`src/eo_gym/server/app.py`). `server.py` imports the 15 classes the authors list for the
multispectral source (`DATASET_TOOL_RECOMMENDATIONS["fair1m_ms"]`) and registers each with fastmcp under
its name, with the class docstring as the description, which is what the authors' evaluation sends to the
model (`eo-gym-evaluation/src/eo_gym_evaluation/tool_schema.py`). The 15 tools run on the CPU and make no
network call. The list of the 15 is `TOOLS` in `server.py`.

What the tools read and write. A band folder `EO_GYM_DATA/<hash>/<hash>/` holds one GeoTIFF per band
(`B1.tif` to `B12.tif`, `B8A`, `SCL`, `MSK_CLDPRB` for Sentinel-2, `SR_B1` to `SR_B7` and `ST_B10` for
Landsat). The index and mask tools open the bands they need with rasterio and read the pixel array only.
They ignore the coordinate system, pixel size and tags, and answer statistics of the index (shape, min,
max, mean, std, five percentiles) or the path of a mask picture. The three catalogue tools read an index
CSV (`index_files/masking_eo_gym_fair1m_ms.csv`, with region, sensor and capture date per folder) and
answer the folders of the same region in a date range, or the one before or after a date. The crop tool
cuts a window from every band and writes a NetCDF that the index tools also accept. Paths are relative
to the process's working folder, so `server.py` works in `work/`, where `fetch_data.py` unpacks the band
files. `--work <folder>` serves from another folder that holds `EO_GYM_DATA/`.

Three things `server.py` adds on the adapter side, none of them a change to the authors' files:

- **An index with ISO dates.** The released index writes `capture_time` as day/month/year (`5/10/2020`),
  and the authors' code parses it with `pandas.to_datetime` and no format, which reads month first
  wherever both readings are possible. The `folder_name` column carries the same date as eight digits
  (`train_10003_LS8_20201005`), and the recorded tool replies show ISO dates. The server writes
  `work/index/masking_eo_gym_fair1m_ms.csv` with `capture_time` rewritten from `folder_name` and points
  the configuration at it.
- **A configuration file**, `work/eo_gym_paths.toml`, with the keys of the authors' `config/paths.toml`,
  so that the data folder, the image cache and the index are those of the work folder.
- **Two stand-ins for the environment.** The authors require Python 3.11. Under Python 3.10 `tomli` is
  registered as `tomllib`, and the package `eo_gym.runtime.rs_tools.tools` is registered without running
  its `__init__.py`, which imports the vision-model modules that the served tools do not use. Tools are
  registered without an output schema, because two return annotations in the authors' code do not match
  what the tools return, and the authors' own server sends every reply as text without checking it.

The band arrays are cached in memory per folder path for the life of the process (`lru_cache` in the
authors' `multispectral_shared.py`), so one server process must not serve two different copies of the
same path.

## Set-up

1. **Data and code.** `python adapters/fetch_data.py --only eo_gym` downloads from the Hugging Face dataset
   at the pinned revision (`configs/datasets.yaml`): the two task files, the index, `src/`, `config/` and
   `EO_GYM_DATA.zip` (22 GB), then unpacks the band files of the archive (`*.tif`, 1.4 GB of content and
   about 3.7 GB of disk) into `work/EO_GYM_DATA/`.
2. **Python packages.** The repository's `requirements.txt` lists what the 15 tools import.
3. **Check the tools without a model:**

   ```
   python adapters/eo_gym/replay_gold.py 1004
   python adapters/eo_gym/replay_gold.py --all
   python adapters/eo_gym/replay_gold.py --all --split train
   ```

   The first command replays the recorded calls of task `feature_id_1004` and prints what each tool
   answers next to the recording. The other two replay every task of a split and write the summaries
   that the build reads (the full summary of each split).

## What the replay changes on its side

The crop and mask tools write files named with a fresh random id and answer their paths. The recordings
hold the authors' paths, and later calls pass them on. The replay passes the path answered in the replay
instead, and such calls are marked `substituted`. A reply that is a path is compared with the recorded one
after the random id is removed.

## The task records

`read_tasks.py` writes one record per task of both splits. A record's `source` names the split's file,
and the ids of the training tasks start with `train_`. Its inputs are the band folder the question names,
every band folder the recorded chain reads (file by file, with band, sensor, date from the index,
coordinate system and pixel size from the file) and the index CSV. The answer is `gt_answer`, free text,
and the group is `question_type`. The system message and the form of the user message are in
`configs/benchmarks.yaml` (`eo_gym`).
