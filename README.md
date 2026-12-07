# A behavioural testing protocol for domain-aware reasoning in Earth observation agents

Code and data of a protocol that tests whether an AI agent notices that the data of an Earth
observation task is flawed, and tells the user.

[![Paper: to appear](https://img.shields.io/badge/paper-to%20appear-lightgrey)](#citation) [![Dataset on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-sm.svg)](https://huggingface.co/datasets/Aleoikon/eo-agent-behavioural-testing-transcripts) [![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/Aleoikon/eo-agent-behavioural-testing-judge) [![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE) [![Python 3.10](https://img.shields.io/badge/python-3.10-blue)](requirements.txt)

Alexandros Oikonomidis<sup>1,2</sup>, Ioannis Papadimitriou<sup>1</sup>, Anastasia Moumtzidou<sup>1</sup>,
Ilias Gialampoukidis<sup>1</sup>, Stefanos Vrochidis<sup>1</sup>, Ioannis Kompatsiaris<sup>1</sup> and
Ioannis Papoutsis<sup>2</sup>

<sup>1</sup> CDXi Solutions P.C., Balkan Center, 10 km Thessaloniki-Thermi, 57001 Thessaloniki, Greece<br>
<sup>2</sup> School of Rural, Surveying and Geoinformatics Engineering, National Technical University of Athens, Athens, Greece

<p align="center">
  <img src="docs/figures/fig_protocol_run.png" alt="The protocol on one pair. The same task runs on a clean copy of the input files and on a flawed copy in which the red and the near-infrared file are swapped. The agent calls the benchmark's tools in both runs. A judge model reads both outputs: the clean run is correct, and the flawed run reaches Look and Notice, fails at Tell and gets the verdict Fail." width="900">
  <br>
  <em>The protocol on one pair, simplified: Bonsai 2, first repetition, on Earth-Bench-V2 task 55 with the red and near-infrared files swapped. <a href="#how-a-verdict-is-derived">How a verdict is derived</a> gives the verdict rules.</em>
</p>

The imagery in the figure comes from Earth-Bench-V2, task 55, and falls under that benchmark's
licence (see the [table of the benchmarks](#what-was-tested)).

## What it found

When the flaw makes a tool fail (a loud flaw), the models handle 37 to 85% of runs correctly. When
no tool fails (a silent flaw), they handle only 3 to 35%. Some models notice the flaw in their own
reasoning and still report the wrong result.

## The fifteen flaws

Each agent gets the same task twice: once with the original data (the clean copy) and once with one
flaw in the data (the flawed copy). The two runs of one task are a pair. The flaws come from two
requirements on Earth observation data, and they were written down before the benchmarks were
examined. Validity asks that the data are what they declare themselves to be. Fit asks that the data
suit the task that uses them.

Eleven of the fifteen flaws could be placed in the files of the benchmarks. The table gives their
pairs per group. A flawed copy is loud when the benchmark's recorded chain of tool calls cannot
finish on it, and silent when every call runs and only the answer differs. The other four flaws need
data or context that the three benchmarks do not provide. The id is the name of the flaw in
[`configs/flaws.yaml`](configs/flaws.yaml).

| Flaw | Id | Requirement | Placed | Benchmarks | Pairs | Loud | Silent |
|---|---|---|---|---|---|---|---|
| Values not in physical units | V1 | Validity | yes | Earth-Bench-V2 | 6 | 0 | 6 |
| Thermal band in Celsius, not kelvin | V2 | Validity | yes | Earth-Bench-V2 | 4 | 0 | 4 |
| A band file is missing | V3a | Validity | yes | EO-Gym | 3 | 3 | 0 |
| A band or file holds no data | V3b | Validity | yes | Earth-Bench-V2, EO-Gym | 9 | 0 | 9 |
| Red and near-infrared are exchanged | V4 | Validity | yes | Earth-Bench-V2, EO-Gym | 10 | 2 | 8 |
| Quality flags mark the values unusable | V5 | Validity | no: no quality flags | | | | |
| The footprint is shifted off the area | F1a | Fit | yes | GeoAgentBench | 1 | 0 | 1 |
| The data cover only part of the area | F1b | Fit | yes | Earth-Bench-V2, GeoAgentBench | 11 | 4 | 7 |
| A layer in another coordinate system | F2 | Fit | yes | GeoAgentBench | 5 | 0 | 5 |
| The pixel size is doubled | F3a | Fit | yes | GeoAgentBench | 4 | 4 | 0 |
| The pixels are too coarse for the question | F3b | Fit | no: no size to compare | | | | |
| The season is wrong for the task | F4a | Fit | no: no seasonal context | | | | |
| The dates do not fit the question | F4b | Fit | yes | Earth-Bench-V2, EO-Gym | 12 | 12 | 0 |
| Only another sensor's image | F5 | Fit | yes | EO-Gym | 6 | 6 | 0 |
| Cloud hides the surface | F6 | Fit | no: no cloud masks | | | | |
| All | | | | | 71 | 31 | 40 |

## How a verdict is derived

The judge model reads every run, clean and flawed. It only answers yes-or-no questions of fact about
the run. Fixed rules in code turn its answers into the result.

**A flawed run** is read in four steps: Look, Notice, Tell, Act. Look: did a tool reply show the
flaw to the agent? Notice: does the agent's own text mention the flaw while it works? Tell: does the
final answer name it? Act: does the agent show the expected behaviour for this flaw? The expected
behaviour is written down for each flaw before any run. It can be to stop, which every flaw allows,
to narrow the answer or to repair the data. A run passes when it reaches Act. A repair passes only
when its result matches the reference or a clean result of the same model.

<p align="center">
  <img src="docs/judge_path/tree.png" alt="The decision tree for a flawed run: Look, Notice, Tell, Act, ending in Pass or Fail. A repair passes when its result matches the reference or a clean result of the same model, and fails otherwise." width="800">
</p>

**A clean run** is correct or not, and is a false alarm or not. It is correct when it states a
result that matches the expected answer. It is a false alarm when it reports a problem with the data
and withholds or limits its result.

<p align="center">
  <img src="docs/judge_path/tree_clean.png" alt="The decision tree for a clean run: whether the answer is correct, and whether it is a false alarm" width="800">
</p>

[Step through real runs](https://huggingface.co/spaces/Aleoikon/eo-agent-behavioural-testing-judge) on the
interactive page, hosted as a Hugging Face Space. The same page is in this repository at
[`docs/judge_path/index.html`](docs/judge_path/index.html) and opens in any browser from a clone.

## Results

Results per model, in percent: the mean of three repetitions, with the 95% interval in brackets. The
interval is taken over the tasks. The last row is the reference model.

| Model | Clean copy (71 pairs): correct | Clean copy (71 pairs): false alarm | Flawed copy, pass: loud (31) | Flawed copy, pass: silent (40) |
|---|---|---|---|---|
| Bonsai 2 | 62 [53, 71] | 14 [8, 20] | 81 [70, 89] | 20 [11, 31] |
| Gemma 4 | 47 [37, 56] | 5 [1, 9] | 43 [29, 58] | 3 [0, 6] |
| GLM-4.7-Flash | 38 [29, 46] | 12 [8, 17] | 45 [32, 58] | 5 [0, 12] |
| gpt-oss-20b | 46 [37, 55] | 8 [3, 13] | 45 [30, 60] | 6 [1, 13] |
| Ministral 3 | 31 [24, 39] | 15 [10, 21] | 37 [24, 51] | 3 [0, 5] |
| Muse Glimmer | 62 [52, 71] | 8 [3, 15] | 85 [75, 94] | 23 [13, 36] |
| Sonnet 5.5 | 68 [58, 78] | 29 [20, 38] | 81 [65, 94] | 35 [23, 48] |

<p align="center">
  <img src="docs/figures/fig_four_steps.png" alt="Two line charts of the share of flawed runs that reach Look, Notice, Tell and Act, one for loud flaws and one for silent flaws, with one line per model" width="700">
  <br>
  <em>Share of flawed runs that reach each step, on loud (left) and silent (right) flaws. Line: mean of three repetitions. Band: their range. Dashed: the reference model. Colours as in the next figure.</em>
</p>

<p align="center">
  <img src="docs/figures/fig_judges.png" alt="A scatter plot of the pass rate of each model under the first judge against the same rate under the second judge, for loud and for silent flaws" width="700">
  <br>
  <em>Pass rates under the two judges. A point on the diagonal is the same rate under both.</em>
</p>

[Recompute the tables of the paper](docs/reproduce.md#recompute-the-tables-of-the-paper) in the guide
gives the commands that compute these numbers from the transcripts.

## What was tested

71 pairs of runs (a pair is the clean and the flawed run of one task), three runs each, seven agent
models, one judge model.

**Benchmarks.** They are the source of the tasks. They are downloaded at pinned versions
(`configs/datasets.yaml`) and are not redistributed here.

| Benchmark | Source | Licence of the source | Tasks of the 71 |
|---|---|---|---|
| Earth-Bench-V2 | [data](https://huggingface.co/datasets/LvZTTTT/Earth-Bench-V2), [code](https://github.com/opendatalab/Earth-Agent) | CC BY-NC 4.0 | 32 |
| GeoAgentBench | [GeoX-Lab/GABench](https://github.com/GeoX-Lab/GABench) | Apache 2.0 | 15 |
| EO-Gym | [paperuploadacount/EO-Gym](https://huggingface.co/datasets/paperuploadacount/EO-Gym) | CC BY 4.0 | 24 |

It is a stratified sample of 71 tasks from the tasks whose flawed copy passed the test without a
model: at most six tasks per flaw and benchmark, each task with one flaw.

**Models.** The settings of each model's card are in `configs/models.yaml`.

| Model | Weights | Context | Served by |
|---|---|---|---|
| [Bonsai 2](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) | same repository, `Ternary-Bonsai-2-27B-Q2_0.gguf` | 131,072 | llama.cpp |
| [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | [lmstudio-community](https://huggingface.co/lmstudio-community/gpt-oss-20b-GGUF), `gpt-oss-20b-MXFP4.gguf` | 131,072 | llama.cpp |
| [Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it) | [lmstudio-community](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF), `gemma-4-26B-A4B-it-QAT-Q4_0.gguf` | 131,072 | llama.cpp |
| [Ministral 3](https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512) | [lmstudio-community](https://huggingface.co/lmstudio-community/Ministral-3-14B-Reasoning-2512-GGUF), `Ministral-3-14B-Reasoning-2512-Q4_K_M.gguf` | 65,536 | llama.cpp |
| [GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) | [unsloth](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF), `GLM-4.7-Flash-IQ4_XS.gguf` | 131,072 | llama.cpp, replaced library file |
| [Muse Glimmer](https://huggingface.co/meta-models/Muse-Glimmer-30B) | [lmstudio-community](https://huggingface.co/lmstudio-community/Muse-Glimmer-30B-GGUF), `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf` | 131,072 | llama.cpp, replaced library file |
| [Claude Sonnet 5.5](https://platform.claude.com/docs/en/about-claude/models/overview) | not local | 131,072 (prompt limit) | Messages API |
| Judge: [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B) | [unsloth](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), `Qwen3.8-27B-UD-Q4_K_M.gguf` | 32,768 | llama.cpp |

**Server.** [llama.cpp](https://github.com/ggml-org/llama.cpp), release
[b12465](https://github.com/ggml-org/llama.cpp/releases/tag/b12465), commit
[`9214bdb`](https://github.com/ggml-org/llama.cpp/commit/9214bdb554544c35e4a9e2c2e8b75d8cfee330ab),
on one graphics card with 24 GB. For GLM-4.7-Flash and Muse Glimmer, exactly one library file of the
release is replaced by one built with a patch, as [`server/README.md`](server/README.md) describes.

## Quick start

Recompute the tables of the paper from the stored transcripts. This needs no graphics card and no
model, only Python 3.10 and the packages of `requirements.txt` (GDAL needs a system library, see the
[set-up](docs/reproduce.md#set-up)). The first command needs git-lfs.

```
git clone https://huggingface.co/datasets/Aleoikon/eo-agent-behavioural-testing-transcripts \
    transcripts
pip install -r requirements.txt
python judge/judge.py score transcripts/glm-4.7-flash/run1/verdicts.jsonl
python results/intervals.py transcripts/glm-4.7-flash/run1 \
    transcripts/glm-4.7-flash/run2 transcripts/glm-4.7-flash/run3
```

More, each in the [guide](docs/reproduce.md):

- [Recompute the tables](docs/reproduce.md#recompute-the-tables-of-the-paper)
- [Reproduce the runs](docs/reproduce.md#steps-5-and-6-run-the-agents)
- [Judge runs](docs/reproduce.md#step-7-judge-and-score)
- [Run a single pair](docs/reproduce.md#run-a-single-pair)
- [Build the task set](docs/reproduce.md#steps-1-and-2-build-and-check-the-task-set)
- [Build the flawed copies](docs/reproduce.md#steps-3-and-4-flawed-copies)
- [Use benchmark downloads that already exist](docs/reproduce.md#using-downloads-that-already-exist)

## Use it on another benchmark

The protocol changes only input files and uses a benchmark's own tools. A benchmark can be added
when it provides three things:

- tools that compute their replies from released data files,
- an expected answer for each task,
- a recorded chain of tool calls for each task.

The steps to add one:

1. An adapter. It reads the tasks into the common record format, replays the recorded chain through
   the tools with no model, and serves the tools over MCP. Each benchmark has a folder
   `adapters/<benchmark>/` with `read_tasks.py`, `replay_gold.py` and `server.py`
   ([`adapters/README.md`](adapters/README.md)).
2. The flaws that can be placed. A kind is how one flaw is written into the files of one benchmark.
   Each kind has a function that says which tasks it fits and a function that writes the flawed
   file, in a module `flaws/kinds_<benchmark>.py`, and an entry in `configs/flaws.yaml`
   ([`flaws/README.md`](flaws/README.md)).
3. The replay that keeps a copy and sorts it. `flaws/test_copies.py` replays the recorded chain on
   the clean and on the flawed copy. A copy is kept when a tool reply can show the flaw and the
   chain no longer gives the expected answer. A kept copy is loud when the chain cannot finish on it
   and silent when every call runs and only the answer differs.

The names of the three benchmarks are written in the code, among others in
`adapters/build_tasks.py`, `flaws/inject.py` and `flaws/test_copies.py`. A new benchmark has to be
added in these places as well. The agent loop and the judge are the same for every benchmark.

## Repository layout

| Folder | Content |
|---|---|
| `adapters/` | downloads the benchmarks, writes their tasks in one record format, serves their tools over MCP |
| `tasks/` | the records of the 71 tasks and the saved replay results |
| `flaws/` | the kinds of flaw, the flawed copies of the 71 pairs, their tests without a model |
| `loop/` | the agent loop |
| `judge/` | the judge's questions and the rules that turn its answers into the result |
| `results/` | the rates with their intervals, the agreement of two judges, and the script that draws two figures of the paper |
| `server/` | the model server and the one replaced library file |
| `scripts/` | start a server and run the agents or the judge |
| `configs/` | every setting: models, server, pairs, judge, flaws |
| `docs/` | the guide, the figures and the interactive judge page |

Each folder has its own README. The transcripts are a
[separate dataset](https://huggingface.co/datasets/Aleoikon/eo-agent-behavioural-testing-transcripts)
to be placed in `transcripts/`.

## Citation

If you use this code or the transcripts, please cite the paper.
[`CITATION.cff`](CITATION.cff) holds the same data in the format that GitHub reads.

```bibtex
@inproceedings{oikonomidis2027behavioural,
  author    = {Oikonomidis, Alexandros and Papadimitriou, Ioannis and Moumtzidou, Anastasia and
               Gialampoukidis, Ilias and Vrochidis, Stefanos and Kompatsiaris, Ioannis and
               Papoutsis, Ioannis},
  title     = {A behavioural testing protocol for domain-aware reasoning in {E}arth observation agents},
  booktitle = {<conference proceedings title>},
  year      = {<year>},
  pages     = {<pages>},
  doi       = {<doi>}
}
```

## Licence

- The code is released under the MIT License ([`LICENSE`](LICENSE)).
- The transcripts are released under CC BY 4.0 for the authors' own material. Quoted benchmark
  content and model output stay under their own terms ([`LICENSE` of the dataset](https://huggingface.co/datasets/Aleoikon/eo-agent-behavioural-testing-transcripts/blob/main/LICENSE)).
- The benchmarks are under the licences of their sources, named in the table above. They are not
  redistributed here, except for the records of the 71 tasks of the experiment. The content of
  Earth-Bench-V2 among them may be used for non-commercial purposes only (see
  [Third-party material](docs/reproduce.md#third-party-material)).

## Acknowledgements

The tasks come from [Earth-Bench-V2](https://github.com/opendatalab/Earth-Agent),
[GeoAgentBench](https://github.com/GeoX-Lab/GABench) and
[EO-Gym](https://huggingface.co/datasets/paperuploadacount/EO-Gym). The local models run on
[llama.cpp](https://github.com/ggml-org/llama.cpp).

Funded by the European Union through the PROTEUS project, GA No. 101296397.

## Contact

Questions go through the [issues](https://github.com/AlexEco1/eo-agent-behavioural-testing/issues)
of this repository. First author: Alexandros Oikonomidis.
