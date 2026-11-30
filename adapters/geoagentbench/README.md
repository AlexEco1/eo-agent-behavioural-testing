# GeoAgentBench: the authors' tools over MCP

Nothing in the authors' code or data is changed.

| file | what it does |
| --- | --- |
| `server.py` | starts the authors' MCP server (`core/mcp_server.py`, all 133 tools) over stdio from a work folder, so the tools read `dataset/` and write `output/` there |
| `replay_gold.py` | replays the recorded chain of one task, of `--tasks 32,33` or of `--all` through `server.py` with no model, checks what the chain leaves against `dataset/result/` and writes `runs/gold_replay_<mode>.json` for `--all` (a new replay replaces the file) and `runs/gold_replay_<mode>_part.json` for `--tasks`, so that a run of a few tasks does not replace the result of all 57. Each saved file states whether the adapter blocked the internet (`network`) and its `environment` (`../replay_facts.py`), and each call and task states `answered_from` |
| `read_tasks.py` | turns the 57 tasks into common task records (`adapters/build_tasks.py` runs it) |
| `work/` | `dataset` (a link to the released data), `output/` (the tools write here), `outputs/task_<id>/` (what each replayed task left). Ignored by git |

## How the pieces fit

The benchmark is the GitHub repository `GeoX-Lab/GABench`. It ships its tools as seven Python files in
`toolbox/` (`Data.py`, `GeoAI.py`, `Network.py`, `Raster.py`, `Spatial.py`, `Vector.py`, `Visual.py`) and
one server, `core/mcp_server.py`, that imports the seven files and registers every public function as an
MCP tool. With the shipped setting `mode: stdio` of `config.yaml` that server already talks over
stdin/stdout. So `server.py` does not rebuild anything: it loads the authors' file as a module and runs
the FastMCP object it creates.

What `server.py` adds is the working folder. The tools take paths relative to the process's working
folder: inputs `dataset/<file>`, outputs `output/<name>` (every tool joins `output_name` to `./output` and
refuses to overwrite an existing file). `server.py` makes `work/dataset` a link to the released data,
creates `work/output/`, changes into `work/` and serves from there. It also sends `print()` to stderr
(stdout is the protocol) and sets `PROJ_DATA` and `GDAL_DATA` to the interpreter's `share/` folders where they hold the data (`../gdal_env.py`).
`--work <folder>` serves from another folder, and `--only <names>` serves a smaller tool list, which is
not the benchmark's setting.

The authors' agents parse an `Action: {"name": ..., "arguments": ...}` line from the model's text. With
this server a model makes native tool calls. That is a difference in the loop, not in the tools.

## Set-up

1. **Data and code.** `python adapters/fetch_data.py --only geoagentbench` downloads the GABench
   repository with its Git LFS data (`dataset/`, `benchmark/benchmark.csv`, `toolbox/`, `core/`,
   `config.yaml`) to `geoagentbench/repo/`, under the `data_dir` of `configs/datasets.yaml`. It does not
   need git-lfs.
2. **Python packages.** The repository's `requirements.txt` lists what the toolbox imports. Two versions
   differ from the authors' pins, which need Python 3.11 or later: esda 2.7.0 (authors 2.8.0) and netCDF4
   1.7.4 (authors 1.7.3). The three NetCDF tasks need GDAL's NetCDF driver.
3. **Check the tools without a model:**

   ```
   python adapters/geoagentbench/replay_gold.py 6
   python adapters/geoagentbench/replay_gold.py --all
   ```

   The first command replays the recorded calls of task 6 and prints each reply. The map the chain draws
   is in `work/outputs/task_6/`. The second replays every task and writes the summary that the build reads.

## What the replay checks

The recorded chain (column `Toolchain JSON` of `benchmark/benchmark.csv`) holds the calls with their
arguments but no replies, so there is nothing to compare call by call. `replay_gold.py` sends every call
to `server.py` in order and then looks at what the chain left behind:

- the `Result` file: for a `.png`, its pixel size against the reference map in `dataset/result/` and,
  when the sizes are equal, the mean absolute RGB difference. For the `.csv`, the numbers. For a
  `CHECK:JSON_VALUE:<file>:<key>:<condition>` rule, the rule applied as `evaluate_value_metric` in the
  authors' `evaluation/vlm_judge.py` does (copied, because importing that file needs an API key), next to
  the value stored in `dataset/result/`,
- the `Layers` files (the intermediate outputs the task names).

Two rewrites happen on the replay side, never in the tools or the recorded file:

- **Windows paths.** Recorded arguments that write the output folder as `./output\`, `.\output\` or with a
  drive letter are rewritten to `output/<name>`. `--literal` sends them as written.
- **File-name case.** `--fix-case` replaces a dataset path that does not exist by the released file whose
  name matches ignoring case (task 32).

Each task starts with an empty `output/`. Afterwards the folder is moved to `work/outputs/task_<id>/`.
A call that exceeds `--timeout` ends its task, but the tool may still be running in the server and may
write into `output/` while the next task runs, so the tasks after a timeout are not reliable.

## The task records

The task text joins three columns of `benchmark.csv`, as the authors' runner does:
`<Task Description>\nData: <Data Description>\nDrawing Style: <Drawing Style>`. The answer is a file in
`output/` whose name the column `Result` fixes: a map, a table, or a JSON file holding one value that a
`CHECK:` rule scores. The authors score a map with a vision model against `dataset/result/<Result>`
(`evaluation/vlm_judge.py`). That scorer is not run here.
