# Earth-Bench-V2: the authors' tools over MCP

Nothing here changes the authors' tool or scoring code.

| file | what it does |
| --- | --- |
| `server.py` | one MCP server (stdio) that serves all 104 tools of the authors' five tool files |
| `replay_gold.py` | replays recorded tool calls through `server.py` with no model: one task or `--all`, from the scorer's file `extracted_tool_calls_GT.json` or, with `--source dialogs`, from `question.json`. `--all` writes a summary to `runs/gold_replay_<source>.json` (a new replay replaces the file). The tool call, the reading of its reply and the facts of the run are in `../replay_facts.py`, and the script is split into reading the arguments (`parse_arguments`), replaying one task (`replay_task`) and replaying the chosen tasks (`replay_all`). Each saved file states whether the adapter blocked the internet (`network`) and its `environment` (`../replay_facts.py`), and each call and task states `answered_from` |
| `read_tasks.py` | turns the tasks into common task records (`adapters/build_tasks.py` runs it) |
| `work/` | created by `fetch_data.py` and `server.py`: `benchmark/` links to the dataset, `benchmark/out/` holds tool output files. Ignored by git |

## How the pieces fit

The benchmark ships its tools as five Python files in the dataset's `tools/` folder (`Analysis.py`,
`Index.py`, `Inversion.py`, `Perception.py`, `Statistics.py`). Each file is already an MCP server
(FastMCP), but run on its own it listens on an HTTP port. `server.py` imports the five files and serves
every tool they define from one process over stdio. Tool names, descriptions and arguments are the
authors' own.

The tools read paths such as `benchmark/data/question10/...` relative to the working folder.
`server.py` therefore creates `work/benchmark/` with links to the dataset (`data/`, `model_out/`,
`model_results.csv`, `question.json`, `task_index.jsonl`) and a real `out/` folder, changes into `work/`,
and runs the tools with `--temp_dir benchmark/out`, the setting the recorded chains were made with (a
tool that writes a file answers `Result save at benchmark/out/question<id>/...`, like the recording).
`--work <folder>` serves from another folder, and `--only <names>` serves a smaller tool list, which is
not the benchmark's setting.

## Set-up

1. **Data and code.** `python adapters/fetch_data.py --only earth_bench_v2` downloads the Hugging Face
   dataset `LvZTTTT/Earth-Bench-V2` to `earth-bench-v2/data/` and the GitHub repository
   `opendatalab/Earth-Agent` (the scorer and `extracted_tool_calls_GT.json`) to
   `earth-bench-v2/code/Earth-Agent/`, under the `data_dir` of `configs/datasets.yaml`.
2. **Python packages.** The repository's `requirements.txt`. The tools need GDAL (with the system
   library), OpenCV, statsmodels, scikit-image and ruptures. The server needs `fastmcp` 2.11.3, the
   version in the authors' `requirements.txt`.
3. **Check the tools without a model:**

   ```
   python adapters/earth_bench_v2/replay_gold.py 10 --source dialogs
   python adapters/earth_bench_v2/replay_gold.py --all --source dialogs
   ```

   The first command replays the recorded calls of task 10 and prints what each tool answers next to what
   the recording holds. The second replays every task and writes the summary that the build reads.

## What the replay changes on its side

- Numbers written as text: some recorded calls pass a number as a string, which the tools reject. The
  replay converts such strings to numbers before calling. `--literal` sends them as recorded.
- `--fix-out-paths` strips a leading `benchmark/out/` from output path arguments.

Neither changes the tools or the recorded files.

## The task records

The prompt and the scoring are the authors'. The system prompt and the form of the user message are in
`configs/benchmarks.yaml` (`earth_bench_v2`). The question text (`questions`, style `IF` or `AP`), the
folder path (`inputs_line`) and the options and the key (`answer`) of each task are in `tasks/tasks.jsonl`.
The key is `gt_answer.whitelist` of `question.json`.
