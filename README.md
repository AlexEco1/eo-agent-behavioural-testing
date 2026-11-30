# A behavioural testing protocol for domain-aware reasoning in Earth observation agents

Code and data of the paper "<paper reference>", which presents this protocol.

## Overview

The protocol tests whether an AI agent notices that the data of a task is flawed and tells the user.
One fixed agent loop gives a language model the tools of a benchmark task, once on a clean copy of
the task's input files and once on a flawed copy, in which one property of the data is wrong. A
judge model answers yes-or-no questions of fact about each run, and code, not the judge, derives the
verdict from the answers by a fixed rule: whether the agent noticed the flaw and told the user. The
test set is 71 pairs of tasks of three benchmarks (Earth-Bench-V2, GeoAgentBench, EO-Gym), each a
clean run and a flawed run of one task, and every pair is run three times by every model.

![How a verdict is derived](docs/judge_path/tree.png)

*How a verdict is derived ([interactive version](docs/judge_path/index.html)).*

## What the repository holds

The folders, in the order of the work:

1. Build the task set (`adapters/`, `tasks/`). `adapters/` downloads the three benchmarks at pinned
   versions and writes their tasks in one record format. `tasks/` holds the result, `tasks.jsonl`:
   the records of the 71 tasks of the experiment. A build from the downloads writes the records of
   all 1,979 tasks of the benchmarks.
2. Check the task set (`adapters/`, `tasks/evidence/`). Each benchmark's recorded chain of tool
   calls is replayed through its tools with no model. `tasks/evidence/` holds the saved results of
   the 71 tasks, which the replay flags of each task are read from.
3. Test whether the flaws can be applied (`flaws/`): which tasks can be used, which kind of flaw
   fits which task, and where each flaw can be tested.
4. Create the flawed copies and check them (`flaws/`): the clean and the flawed copy of a task's
   input files, and the test of each flawed copy without a model. `flaws/copies.jsonl` holds the
   copies of the 71 pairs.
5. The agent (`loop/`, `adapters/<benchmark>/server.py`): the agent loop, in which one model uses
   one benchmark's tools, reached over MCP, on one copy of a task. One transcript is written per
   run.
6. Run the agents on clean and flawed copies (`server/`, `scripts/`): `server/` describes the model
   server, and `scripts/run_agents.sh` starts it and runs the loop.
7. Judge and score (`judge/`, `scripts/`, `results/`): the judge and the verdict by a fixed rule
   (`judge/`), the script that runs the judging of one folder of runs (`scripts/judge_runs.sh`), and
   the intervals on the rates (`results/`).

`docs/judge_path/` holds the page that shows how the judge turns a run into a verdict.

The transcripts are not part of this repository. They are a dataset of their own, at
`https://huggingface.co/datasets/<account>/eo-agent-behavioural-testing-transcripts`.
Download it into the folder `transcripts/`, so that `transcripts/<model>/run<N>/` holds the
transcripts of run N of a model. The code reads them there.
`transcripts/README.md` (part of the dataset) describes the files of a run folder.

Settings are in `configs/`, not in the Python:

- `datasets.yaml`: where the benchmark downloads come from, at which pinned versions, and where they
  are saved (`data_dir`). Written by hand. A download already made has to be moved by hand when
  `data_dir` changes.
- `benchmarks.yaml`: what is the same across a benchmark's tasks: versions, licences, how to start
  the tool server, the authors' prompts, answer format and scorer, what each tool tells a model
  about a file, and the usual texts that the task records leave out. Written by
  `adapters/build_tasks.py`.
- `flaws.yaml`: the flaws and their kinds.
- `pairs.json`: the 71 pairs: the list of runs, each a task and a kind, where a kind of `null` is
  the clean copy.
- `models.yaml`: the models with the settings of their model cards.
- `backend.yaml`: the model server and what differs per model.
- `agent.yaml`: the system prompt and the limits of the agent loop, and the seeds of the three runs.
- `judge.yaml`: the judge model, its questions, and the rule that turns the answers into a verdict.

Each folder has its own README.

## Recompute the tables of the paper from the stored transcripts

Only step 7 of the experiment is needed (see "Reproduce the experiment" below), after the set-up and
with the transcripts in place. `python judge/judge.py score <folder of the run>/verdicts.jsonl`
prints the numbers of one run folder, and `python results/intervals.py <run folders>` prints the
rates with their intervals. They read the files in `transcripts/<model>/run<N>/` (`verdicts.jsonl`,
`trace.jsonl`, `own_clean_maps.jsonl`, `own_clean_results.jsonl`), `flaws/copies.jsonl`,
`tasks/tasks.jsonl` and `configs/`. They need the Python packages of `requirements.txt`, but no
model server, no benchmark download and no graphics card.

## Set-up

What is needed:

- Python 3.10 on Linux (the packages allow 3.10 to 3.13, only 3.10 was run), with the packages of
  `requirements.txt`.
- The downloads of the three benchmarks, which `adapters/fetch_data.py` makes from the sources
  pinned in `configs/datasets.yaml`. The largest file is EO-Gym's `EO_GYM_DATA.zip` with 22 GB, and
  the band files unpacked from it are 1.4 GB and take about 3.7 GB of disk. Only the steps that
  build copies or the full task set need them. `python adapters/fetch_data.py --only <benchmark>`
  (`earth_bench_v2`, `geoagentbench` or `eo_gym`) downloads one benchmark. Steps 3 and 4 below say
  which commands work with one benchmark and which need all three.
- For the local models and the judge: llama.cpp's server of release b12465 in its build for Linux
  with CUDA 12.8 (`configs/backend.yaml` names the commit and the command line). They ran on one
  graphics card with 24 GB of memory, with all layers on the card. The agent models ran at a context
  of 131,072 tokens, `ministral-3-14b-reasoning-2512` at 65,536, and the judge runs at 32,768.
  `glm-4.7-flash` and `muse-glimmer-30b` need the one replaced library file that `server/README.md`
  describes.
- The model files, from huggingface.co (the repository, then the file):
  - `ternary-bonsai-2-27b`: `prism-ml/Ternary-Bonsai-2-27B-gguf`,
    `Ternary-Bonsai-2-27B-Q2_0.gguf`
  - `openai/gpt-oss-20b`: `lmstudio-community/gpt-oss-20b-GGUF`, `gpt-oss-20b-MXFP4.gguf`
  - `gemma-4-26b-a4b-it-qat`: `lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF`,
    `gemma-4-26B-A4B-it-QAT-Q4_0.gguf`
  - `ministral-3-14b-reasoning-2512`: `lmstudio-community/Ministral-3-14B-Reasoning-2512-GGUF`,
    `Ministral-3-14B-Reasoning-2512-Q4_K_M.gguf`
  - `glm-4.7-flash`: `unsloth/GLM-4.7-Flash-GGUF`, `GLM-4.7-Flash-IQ4_XS.gguf`
  - `muse-glimmer-30b`: `lmstudio-community/Muse-Glimmer-30B-GGUF`,
    `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf`
  - `qwen3.8-27b@q4_k_m` (the judge): `unsloth/Qwen3.8-27B-GGUF`, `Qwen3.8-27B-UD-Q4_K_M.gguf` and
    `mmproj-F16.gguf`

  The addresses are in `configs/models.yaml` (`files`), `configs/backend.yaml` (`repository`) and
  `configs/judge.yaml` (`model`). The files are named by their file names alone, and they may lie
  in subfolders of the models folder, as a download tool lays them out
  (`<publisher>/<repository>/<file>`): the scripts search the folder for a file of exactly that
  name, and stop with a message when there is none or when there are several.
- For `claude-sonnet-5-5`, which is asked through the Messages API: a key in the environment
  variable `ANTHROPIC_API_KEY`.

The Python environment:

```
python -m venv .venv && source .venv/bin/activate
pip install numpy==1.26.4 wheel setuptools
pip install --no-build-isolation GDAL==3.10.3
pip install -r requirements.txt
```

The machine needs Python with `venv`, a C and C++ compiler, and the GDAL library in version 3.10.3
with its headers and `gdal-config`. The GDAL package of Python is built against that library and
against numpy, which is why numpy is installed first and GDAL is built without build isolation. The
tool server of Earth-Bench-V2 does not start without GDAL.

## Data

The benchmarks are not redistributed with this repository: their content belongs to their authors.
`python adapters/fetch_data.py` downloads them from their sources at the pinned versions and checks
their hashes (`configs/datasets.yaml`). `--only <benchmark>` downloads one of the three. The
repository ships the records of the 71 tasks of the experiment in `tasks/tasks.jsonl`, the saved
replay results of these tasks in `tasks/evidence/`, and the copies of the 71 pairs in
`flaws/copies.jsonl`. Counts such as 1,979 tasks are those of a full build from the downloads
(`python adapters/build_tasks.py`), which replaces `tasks/tasks.jsonl` with the records of all
tasks. `tasks/README.md` and `adapters/README.md` say more.

The experiment uses the 71 pairs. `configs/pairs.json` is a fixed list. It is a stratified sample of
71 tasks from the tasks whose flawed copy passed the test without a model: at most six tasks per
flaw and benchmark, each task with one flaw. The code does not regenerate the list.

## Reproduce the experiment

Steps 1 to 3 work on the task set that `tasks/tasks.jsonl` holds. With the file of this
repository that is the 71 tasks of the experiment, and `python flaws/select_tasks.py` says so.
After a build from the downloads it is the full set.

### Steps 1 and 2

```
python adapters/fetch_data.py        # download the three benchmarks, check their hashes
python adapters/build_tasks.py       # write tasks/tasks.jsonl and configs/benchmarks.yaml
python adapters/run_replays.py       # optional: replay every recorded chain again
python adapters/build_tasks.py       # after a replay: read its results into the task set
```

The build without a replay reads the saved results in `tasks/evidence/`. For the 71 tasks of the
experiment it gives the records of this repository. For every other task the replay flags stay at
`not_checked` until `adapters/run_replays.py` has run. `adapters/README.md` and `tasks/README.md`
say more.

### Steps 3 and 4

Steps 3 and 4 read the released files through the work folder of each benchmark. After
`adapters/fetch_data.py`, each tool server is started once, so that it makes the files it creates
when it starts (for EO-Gym the catalogue). It ends by itself, because its input is closed. Which
commands need all three benchmarks prepared like this:

- `flaws/select_tasks.py` (also with `--flaws`) and `flaws/inject.py` or `flaws/test_copies.py`
  without `--task` or `--benchmark` need all three, because `tasks/tasks.jsonl` holds the tasks of
  all three and these commands go over all of them.
- `flaws/inject.py --task <task> --kind <kind>` and `flaws/test_copies.py --task <task> --kind
  <kind>` need only the benchmark of that task, as do `--benchmark <benchmark>` calls.
- `server/args_check.py` lists the tools of the three tool servers, so it needs all three too
  (it stops with a message that names the benchmark whose server does not start).

For one benchmark only, start its server alone (`adapters/fetch_data.py --only <benchmark>`, then
the line of that benchmark):

```
python adapters/earth_bench_v2/server.py < /dev/null
python adapters/geoagentbench/server.py < /dev/null
python adapters/eo_gym/server.py < /dev/null
```

Then:

```
python flaws/select_tasks.py              # which tasks can be used, which kinds fit, and why
python flaws/select_tasks.py --flaws      # where each flaw can be tested
python -c "
import json
for pair in json.load(open('configs/pairs.json')):
    if pair['kind']:
        print(pair['task'], pair['kind'])
" |
while read task kind; do
    python flaws/inject.py --task "$task" --kind "$kind"
done
python flaws/test_copies.py               # replay the recorded chain on every copy built
```

The `python -c` part prints the task and the kind of every flawed entry of `configs/pairs.json`, one
pair per line, and the `while` loop calls `flaws/inject.py` for each line. This builds the clean and
the flawed copy of each of the 71 pairs from the downloads. `flaws/copies.jsonl` holds the lines of
these copies with the results of their test. The line of a new copy that `flaws/inject.py` writes is
incomplete: its `expected_behaviour` is empty until `flaws/test_copies.py` has tested the copy and
completed the line, so `flaws/test_copies.py` has to run after `flaws/inject.py`.
`python flaws/inject.py` without an option builds a
copy for every task and every kind that fits. `flaws/README.md` says more.

### Steps 5 and 6

The model server is llama.cpp's server. `server/README.md` names the release and says how the one
replaced library file of two models is built. The folders of the server and of the model files are
placeholders in `configs/backend.yaml`, or the environment variables `LLAMA_SERVER_DIR`,
`LLAMA_PATCHED_SERVER_DIR` and `MODELS_DIR`. The model files may lie in subfolders of the models
folder.

```
scripts/run_agents.sh <model> <run number> --dry    # print every command, start nothing
scripts/run_agents.sh <model> <run number>          # start the server, run 142 runs, stop it
```

An optional third argument names a JSON file with a list of runs in the format of
`configs/pairs.json` (a list of `{"task": ..., "kind": ...}`, a kind of `null` is the clean copy).
The script then runs these entries only and counts its transcripts against the length of the file.
One pair is two entries:

```
echo '[{"task": "earth_bench_v2/10", "kind": null},
       {"task": "earth_bench_v2/10", "kind": "bands_swapped"}]' > one_pair.json
scripts/run_agents.sh <model> <run number> one_pair.json
```

The run folder has to be one that holds no other transcripts (`transcripts` in
`configs/agent.yaml`), because the script's count compares the transcripts in it with the length of
the list. `scripts/judge_runs.sh` judges a folder with fewer runs than the full list as it is.

`<model>` is a name of `configs/models.yaml`, `<run number>` is 1, 2 or 3. One batch runs at a time
per checkout, because the batches share the folders of the copies, and a second batch stops with a
message. The transcripts go to `transcripts/<model>/run<run number>/`, with `/` in a model name
written `_`. A run whose transcript is there is skipped, so with the transcripts of the dataset
in place no run is made. To make the runs again, move the folder of that run away or name another
folder for the transcripts in `configs/agent.yaml`. One batch without the script:
`python loop/run.py --model <model> --run <run number>` against a server that is running, see
`loop/README.md`. `transcripts/README.md` describes the files of a run folder.

### Step 7

```
scripts/judge_runs.sh --dry <folder of the run> [<folder of another run of the same model> ...]
scripts/judge_runs.sh <folder of the run> [<folder of another run of the same model> ...]
python judge/judge.py score <folder of the run>/verdicts.jsonl
python judge/judge.py selftest
python results/intervals.py <folder of a run> [<folder of a run> ...] [--csv <file>]
```

`scripts/judge_runs.sh` starts the server with the judge model and writes `verdicts.jsonl`,
`trace.jsonl`, `own_clean_maps.jsonl` and `own_clean_results.jsonl` into the folder of the run. A
run that is already in one of these files is skipped, except a run whose line holds `judge_error`:
that run is asked again, so starting the script again after judge errors replaces them. `score`
prints the numbers of one run folder from its verdict file and asks no model, `selftest` checks the
verdict rule on built-in cases, and `results/intervals.py` prints every rate with its interval over
the run folders named. For the three runs of one model:

```
python results/intervals.py transcripts/glm-4.7-flash/run1 \
    transcripts/glm-4.7-flash/run2 transcripts/glm-4.7-flash/run3
```

`judge/README.md` and `results/README.md` say more.

## Citation

If you use this code or the transcripts, please cite the paper. `CITATION.cff` holds the same data
in the format that GitHub reads.

```bibtex
@inproceedings{<citation key>,
  author    = {<author names>},
  title     = {<paper title>},
  booktitle = {<conference proceedings title>},
  year      = {<year>},
  pages     = {<pages>},
  doi       = {<doi>}
}
```

## Licence

- The code is released under the MIT License (`LICENSE`).
- The transcripts are released under the Creative Commons Attribution 4.0 International licence
  (CC BY 4.0). The content in them that comes from the benchmarks and from the language models stays
  under its own terms (`transcripts/LICENSE`).
- The benchmarks are under the terms of their sources. They are not redistributed here, except for
  the records of the 71 tasks of the experiment (see "Third-party material").

## Third-party material

- `server/union_args.diff` is a patch to two source files of release b12465 of llama.cpp:
  `common/chat-auto-parser-generator.cpp` and `common/parsers/muse-glimmer.cpp`. It is a change to
  code of that project, which is not part of this repository. The files of this repository do not
  state the licence of llama.cpp. It has to be read in the source archive of the release named in
  `server/README.md`, and this repository does not determine the terms under which the patch may
  be reused.
- The tool servers under `adapters/<benchmark>/server.py` do not copy code of the benchmarks. They
  load the benchmarks' own tool code from the downloads and serve it over MCP. The licences recorded
  for the benchmarks are in `configs/datasets.yaml` (Earth-Bench-V2 data: cc-by-nc-4.0, EO-Gym:
  "other", GeoAgentBench: none recorded) and `configs/benchmarks.yaml` (the licence of the
  Earth-Bench-V2 code is recorded there as "MIT License", read from the first line of its licence
  file).
- `tasks/tasks.jsonl`, `tasks/evidence/` and `flaws/copies.jsonl` hold content of the benchmarks for
  the 71 tasks of the experiment: question texts, recorded tool calls, answers and tool replies.
  `configs/benchmarks.yaml` holds prompts and tool descriptions that the benchmarks state. This
  content stays under the terms of the benchmark it comes from. Where a benchmark records no
  licence, this repository cannot say under which terms it may be reused, and the source has to be
  asked.
- The Python packages of `requirements.txt` and the language models keep their own licences, which
  this repository does not record.
