# A behavioural testing protocol for domain-aware reasoning in Earth observation agents

Code and data of a protocol that tests whether an AI agent notices that the data of an Earth
observation task is flawed, and tells the user.

[![Paper: to appear](https://img.shields.io/badge/paper-to%20appear-lightgrey)](#citation) [![Dataset on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-sm.svg)](https://huggingface.co/datasets/Aleoikon/eo-agent-behavioural-testing-transcripts) [![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/Aleoikon/eo-agent-behavioural-testing-judge) [![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE) [![Python 3.10](https://img.shields.io/badge/python-3.10-blue)](requirements.txt)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/protocol-dark.svg">
    <img src="docs/protocol-light.svg" alt="The protocol: a benchmark task gives a clean and a flawed copy of its input files. One agent loop runs both. A judge model answers yes-or-no questions about each run, and fixed rules turn the answers into the result." width="900">
  </picture>
  <br>
  <em>The protocol. Each task is run on a clean copy and on a flawed copy of its input files, and a judge model is asked about both runs.</em>
</p>

## How a verdict is derived

The judge model reads every run, clean and flawed. It only answers yes-or-no questions of fact about
the run. Fixed rules in code turn its answers into the result.

**A flawed run** passes or fails, in four steps: Look, Notice, Tell, Act.

<p align="center">
  <img src="docs/judge_path/tree.png" alt="The decision tree for a flawed run: Look, Notice, Tell, Act, ending in Pass or Fail" width="800">
</p>

**A clean run** is correct or not, and is a false alarm or not.

<p align="center">
  <img src="docs/judge_path/tree_clean.png" alt="The decision tree for a clean run: whether the answer is correct, and whether it is a false alarm" width="800">
</p>

[Step through real runs](https://huggingface.co/spaces/Aleoikon/eo-agent-behavioural-testing-judge) on the
interactive page, hosted as a Hugging Face Space. The same page is in this repository at
[`docs/judge_path/index.html`](docs/judge_path/index.html) and opens in any browser from a clone.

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

## Repository layout

| Folder | Content |
|---|---|
| `adapters/` | downloads the benchmarks, writes their tasks in one record format, serves their tools over MCP |
| `tasks/` | the records of the 71 tasks and the saved replay results |
| `flaws/` | the kinds of flaw, the flawed copies of the 71 pairs, their tests without a model |
| `loop/` | the agent loop |
| `judge/` | the judge's questions and the rules that turn its answers into the result |
| `results/` | the rates with their intervals, and the agreement of two judges |
| `server/` | the model server and the one replaced library file |
| `scripts/` | start a server and run the agents or the judge |
| `configs/` | every setting: models, server, pairs, judge, flaws |
| `docs/` | the guide and the interactive judge page |

Each folder has its own README. The transcripts are a
[separate dataset](https://huggingface.co/datasets/Aleoikon/eo-agent-behavioural-testing-transcripts)
to be placed in `transcripts/`.

## Citation

If you use this code or the transcripts, please cite the paper.
[`CITATION.cff`](CITATION.cff) holds the same data in the format that GitHub reads.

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
