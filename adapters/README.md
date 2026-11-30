# Adapters

The adapter reads the three benchmarks (Earth-Bench-V2, GeoAgentBench and the multispectral tasks of
EO-Gym) and writes all their tasks in one common format, with flags next to each task. It keeps every
task and judges none. Choosing tasks is a filter over the flags.

This repository ships the records and the replay results of the 71 tasks of the experiment only
(`tasks/README.md`). The second command below writes the records of all tasks of the benchmarks, 1,979
of them, and replaces the shipped `tasks/tasks.jsonl` with them.

```
python adapters/fetch_data.py
python adapters/build_tasks.py
```

The first command downloads the benchmarks at their pinned versions and checks their hashes.
`configs/datasets.yaml` says where they come from and, in `data_dir`, where they are saved. A stopped
download can be started again, and so can a Git clone that was stopped. The work folders go next to the
downloads, and `adapters/<benchmark>/work` is a link to each (a link whose folder is gone is made again).
EO-Gym's band files unpacked into its work folder are 1.4 GB of content and take about 3.7 GB of disk,
being 759,359 small files. It needs `git`. Setting `HF_TOKEN` helps if Hugging Face limits the download.

`python adapters/fetch_data.py --prepare-only` does only the preparing, on downloads that are
already in place: it links the work folders and unpacks EO-Gym's band files from `EO_GYM_DATA.zip`.
It makes no network request and no `git` call, does not check hashes or versions, and stops with a
message that names the folder or the file that is missing. `--only <benchmark>` limits it to one
benchmark. [The guide](../docs/reproduce.md#using-downloads-that-already-exist) says how to link
downloads that exist elsewhere so that nothing is written into them.

The second command writes `tasks/tasks.jsonl` and `configs/benchmarks.yaml` (which begins with a comment
that says it is written by the build). It runs no tool and no model. The replay flags of a task come
from `tasks/evidence/`. A task with no stored result, which is every task but the 71 of the
experiment until `run_replays.py` has run, has its flags at `not_checked` and an empty `replay` key. Before it writes anything, it
checks that the outputs and the saved replay results do not hold the user or host name of the machine
(as a part of a path or of an e-mail address where the name is an ordinary word such as `user`, anywhere
otherwise). It reads every input file once (its hash, its extent, its values) and keeps what it read in
`.sha256_cache.json` inside `data_dir`, so a later build reads only the files that changed.

| file | what it does |
| --- | --- |
| `fetch_data.py` | the first command above, and with `--prepare-only` the preparing alone |
| `build_tasks.py` | the second command above |
| `data_location.py` | where the downloads are, from `configs/datasets.yaml`. Every script asks here |
| `task_record.py` | what the readers share: the flags, the facts read from a file, the replay evidence, the check for the name of the machine |
| `gdal_env.py` | sets `PROJ_DATA` and `GDAL_DATA` from the Python environment's `share/` folder where it holds the data (a conda environment), and leaves them alone where it does not (a pip environment, whose wheels carry their own data) |
| `run_replays.py` | runs every replay in turn, with a limit on memory |
| `replay_facts.py` | what each replay saves about how it was made, and what the replays share: the call of a tool, the reading of its reply, and the small helpers for numbers and paths in recordings (`flaws/test_copies.py` uses them too) |
| `<benchmark>/read_tasks.py` | turns that benchmark's tasks into records |
| `<benchmark>/replay_gold.py` | sends the benchmark's recorded tool calls through its tools, with no model |
| `<benchmark>/server.py` | serves the benchmark's tools over MCP (stdio) |

## The check on the task set

Each benchmark records, for every task, the chain of tool calls that solves it. A replay sends that
recorded chain through the tool server with no model and compares what the tools answer with what the
benchmark recorded. The replay flags of a task (`recorded_chain_runs`, `recorded_replies_reproduced`
and the causes next to them) are read from the saved result.

```
python adapters/run_replays.py
python adapters/build_tasks.py
```

`run_replays.py` writes one result file per replay into `adapters/<benchmark>/runs/`. If result files are
there, the build packs them into `tasks/evidence/<benchmark>/` first (local paths removed, compressed).
If not, it reads the evidence files that are in `tasks/evidence/`. So the task set can be built again
without replaying. A packed result file replaces the evidence file of the same name, except that
the results it does not hold for a task stay, so that the stored results of the 71 tasks are never
removed. The other evidence files stay too: EO-Gym's two splits are replayed one at a time, and
replaying one split leaves the evidence of the other.

Each benchmark's folder has its own README with its set-up.
