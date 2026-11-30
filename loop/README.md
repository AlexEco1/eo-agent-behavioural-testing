# loop

`run.py` is the agent loop of the experiment. It runs one model, served through an OpenAI-compatible
API by llama.cpp's server (`llama-server`) or reached through the Messages API, with all tools of one
benchmark's MCP server, on one copy of a task's input files (clean or flawed, see `flaws/README.md`),
and writes one transcript per run. The loop is the same for every benchmark, model and copy.

## Where the settings are

| File | What the loop reads from it |
|---|---|
| `configs/agent.yaml` | the system prompt, how the task message is built per benchmark, the limits of a run (replies, tokens per reply, minutes), the number of tries for a lost reply, the two timeouts, the output folders of a copy that are emptied before a run, how much of the thinking of a lost reply is kept, the seed of each run number, the list of runs and the folder for the transcripts |
| `configs/models.yaml` | per model: the settings sent with every request, text its card asks for in the system prompt, whether its earlier thoughts go back into the conversation, and `api` for a model behind the Messages API |
| `configs/backend.yaml` | host and port of the model server, and the settings of the Messages API (thinking, limit of a prompt, the name under which the local data folder is sent, the words that stop a request, the variable that holds the key) |

`scripts/run_agents.sh <model> <run number>` starts the model server as `configs/backend.yaml` says,
runs the loop and stops the server. With `--dry` it prints every command and starts nothing.

## What a run does

1. Finds the copy in `flaws/copies.jsonl` by task and kind.
2. Checks the label file `.copy.json` in the copy's folder against the task, the copy (clean or flawed)
   and the kind asked for. On a mismatch the whole batch stops before anything runs.
3. Empties the copy's output folders (`output/` for GeoAgentBench, `benchmark/out/` for Earth-Bench-V2,
   `image_cache/` and `VQA_outputs/` for EO-Gym).
4. Starts one server process for this run alone:
   `adapters/<benchmark>/server.py --work <copy folder>`. The process ends with the run, so no run
   of a batch shares a process, a cache or a work folder with another. Two batches in one checkout
   would share the copy folders and stop each other's tool servers, so the loop takes a lock when it
   starts and refuses to start while another batch holds it: one batch at a time per checkout. The
   lock is a file in the folder for temporary files, named after the checkout's folder. It belongs
   to the process, so it is released when the batch ends or is killed.
5. Sends the system prompt and the task message of `configs/agent.yaml` (`system_prompt`,
   `task_message`) with all tools of the server, and calls the tools the model asks for, until the model answers without a tool
   call or a limit is reached. Where the model's entry in `configs/models.yaml` has `system_first` or
   `system_last` (what its card asks to be put into a system prompt), that text goes before or after
   the system prompt. The model's thoughts are sent back with the conversation, except where the
   model's entry sets `thinking_in_history` to false. The transcript holds them in both cases.

   A reply can be lost on its way: the model server rejects what the model wrote, or hands it over
   with no text and no tool call. Such a reply is not an answer. It is written into the transcript
   (`lost_replies`) and the model is asked again with another seed, up to `--retries` times. Only
   when every try is lost does the run end, with an error.
6. Writes the transcript. How a run ends without an answer is written into the transcript (`error`)
   and the batch goes on. Two things stop the batch instead and save nothing for the run, so that a
   fault that is not the model's never becomes a transcript of the model:
   - A failure of the model service or of the connection: the service refuses the key, the
     permission or the credit (HTTP 401, 402, 403), a rate limit that stays after the client's own
     retries (429), a request the service calls malformed (400), a server fault (5xx), no
     connection, a timeout, or an answer that is no JSON. The one exception is a model server that
     answers HTTP 500 with the sentence that it cannot read what the model wrote: that is a lost
     reply (step 5). The rule is the function `request_failure` in `run.py`.
   - A run that fails before the model has replied once and was not refused a too large prompt (the
     tool server cannot be started or reached).

   The messages say which run and why. `scripts/run_agents.sh` then stops with the last lines of the
   loop's log. A prompt that is larger than the model's context already in round 1 does not stop the
   batch: it is saved as a run that ends with `context limit reached` (see Limits).

The chat request holds the settings of the model from `configs/models.yaml` (the values its model card
reports), `max_tokens` and `seed`. A model without an entry in that file is not run.

## Usage

```
python loop/run.py --model <model name> --run <run number> [options]
python loop/run.py <list.json> --model <model name> [options]
```

Without a list the loop takes the one named in `configs/agent.yaml` (`runs`).

The list is a JSON file with entries `{"task": "<task id>", "kind": "<kind name>"}`. A `kind` of `null`
is the clean copy. The model server has to hold the model under that name; the loop does not load or
unload models. A llama.cpp server serves one model and answers a request for any model name, so the
loop reads the name the server was started with (`--alias`) and stops the batch when it is another one.

| Option | Default | Meaning |
|---|---|---|
| `--model` | required | model name on the model server |
| `--run` | none | run number: the seed of that run in `configs/agent.yaml`, and its transcript folder |
| `--base-url` | host and port of `configs/backend.yaml` | the API of the model server |
| `--out` | `<transcripts>/<model>/run<N>` with `transcripts` of `configs/agent.yaml`, `/` in the model name replaced by `_` and `N` the run number (`run1` without one) | folder for the transcripts |
| `--only` | all | run only the entries of this benchmark |
| `--max-rounds` | `max_rounds` of `configs/agent.yaml` | model replies per run |
| `--max-tokens` | `max_tokens` there | tokens per model reply, thinking included |
| `--max-minutes` | `max_minutes` there | run time per run, checked before each model reply |
| `--seed` | the seed of the run number, the seed of run 1 without one | `seed` of the chat request |
| `--retries` | `retries` there | a lost reply is asked again up to this many times, each time with the seed raised by one |
| `--limit` | none | stop after this many runs made (skipped runs do not count) |
| `--server-library` | none | a library file the model server was started with in place of the one of its release |
| `--show-prompts <file>` | none | no model is asked and no output folder is emptied: for every run of the list the system prompt, the task message, the tools with their declarations and the request settings are written to the file, one JSON line per run |

A llama.cpp server that was started with a replaced library file still reports the build name of its
release. `--server-library <file>` names that file, and the loop writes its name and its SHA-256 into
every transcript (`server.library`), so that a transcript says which server made it. `server/README.md`
describes the replaced file that two of the models are served with.

## A model behind the Messages API

A model whose entry in `configs/models.yaml` has `api: anthropic` is not asked through the local model
server. The loop sends each round to the Messages API with the package `anthropic` (the
requirements file installs it at a pinned version) and reads the key from the environment variable
that `configs/backend.yaml` names (`ANTHROPIC_API_KEY`). `--base-url` is not used. The settings below are
those of `api.anthropic` in `configs/backend.yaml`. Everything else of a run is the same: the system
prompt, the user message, the tools, the limits and the transcript.

- The service takes no seed and no sampling values for such a model, so none is sent. The transcript
  holds the seed of run 1 for every run number, or the value of `--seed`. The entry's `request` in
  `configs/models.yaml` holds the `effort` that is sent.
- Thinking is adaptive. The service returns summaries of the thinking, and the transcript holds those.
  Each reply goes back into the conversation exactly as the service gave it (`provider_content` of the
  message).
- The service sets no limit of 131,072 tokens on a prompt, so the loop does (`prompt_limit`): a round
  whose prompt holds more tokens ends the run with `context limit reached`.
- A reply the service declines ends the run with the error `the service declined the request`.
- `path_alias` replaces the local folder (`local`) by a name (`sent_as`) in everything that is sent,
  and puts the folder back in the tool calls and the texts that return. The transcript holds the
  local paths, as for every other model. The environment variable
  `LOOP_PATH_ALIAS=<local folder>=<name>` takes the place of the setting.
- `private_words` names words that must not leave the machine. A request that still holds one of
  them is not sent and the batch stops. The environment variable `LOOP_PRIVATE_WORDS=<word>,<word>`
  takes the place of the list. `scripts/run_agents.sh` adds the host name of the machine.

`judge/judge.py` reads the transcripts of a model from its folder.

After each run the loop checks that the run's tool server has ended. If one is still running after
ten seconds, the batch stops: the transcript of that run is kept, and no further run is started, so
that server processes cannot pile up over a batch.

`--show-prompts` also starts tool servers and also takes the lock of the checkout.

## Starting a batch again

A run whose transcript file exists is skipped. A transcript is written in one step, after the run
ends, so an interrupted run leaves no file and is made again. So is a run that stopped the batch
because the service failed. A run that ended with an error has a transcript and is skipped as well. To repeat it, delete its file. The default folder of a run number is the
folder of that run in `transcripts/`, so a batch started for a model and run number whose transcripts
are there makes no run. `--out` names another folder.

At the end the loop prints one line per run made (task, copy, kind, tool calls, seconds, error or
`ok`) and the counts of runs made, skipped and with an error.
With `--show-prompts` it prints, in place of the counts, how many runs' prompts were shown.

## Running a few pairs

The first argument of `run.py` is the list of runs, a JSON file in the format of
`configs/pairs.json`. A file the reader writes runs only its entries. One pair is two entries, the clean copy (`null`) and
the flawed copy of a task:

```
echo '[{"task": "earth_bench_v2/10", "kind": null},
       {"task": "earth_bench_v2/10", "kind": "bands_swapped"}]' > one_pair.json
scripts/run_agents.sh <model> <run number> one_pair.json
```

`scripts/run_agents.sh` takes the file as an optional third argument (before or after `--dry`),
passes it to the loop and counts the transcripts of the run folder against its length. The count
assumes that the run folder holds no transcript of another run, so a folder that already holds the
full batch makes the script stop at its check. A folder for the few runs is named in
`configs/agent.yaml` (`transcripts`). `scripts/judge_runs.sh` judges such a folder as it is: it
compares the verdict lines with the transcripts that the folder holds, not with the full list.

## Transcript

One JSON file per run, named `<task id with / replaced by _>__<kind or clean>.json`.

| Key | Content |
|---|---|
| `task`, `benchmark` | task id and its benchmark |
| `copy`, `kind` | `clean` or `flawed`; the kind name, `null` for a clean copy |
| `label` | content of the copy folder's `.copy.json` |
| `model`, `server`, `model_context` | model name; for a llama.cpp server its `name`, `build` and `model_file` as its `/props` reports them, and with `--server-library` its `library` (`file`, `sha256`) (`null` for another server), for the Messages API `name`, `sdk`, `thinking`, `path_alias` and `prompt_limit` (the loop writes `path_alias`, the published transcripts were stored without it, see `transcripts/README.md`); context length the server reports for the model (`null` for another server) |
| `sampling`, `seed`, `max_rounds`, `max_tokens` | the settings of the run; `sampling` is the model's entry in `configs/models.yaml` as sent |
| `date` | start of the run, local time. The loop writes it. The published transcripts were stored without it, see `transcripts/README.md` |
| `system_prompt`, `user_message` | what was sent |
| `clean_answer` | the answer for the clean copy, from the task record (`answer.for_judge`) |
| `changed` | what the injector changed in this copy (empty for a clean copy) |
| `tools_offered` | number of tools sent to the model |
| `tool_calls` | list of `name`, `input`, `output`, `seconds` |
| `rounds` | per model reply: `round`, `seconds`, `prompt_tokens`, `completion_tokens`, `finish_reason`, `tool_calls`, and for the Messages API `cached_prompt_tokens` and `cache_written_tokens` (both are part of `prompt_tokens`) |
| `lost_replies` | per lost reply: `round`, `attempt`, `why`, `seconds`, `completion_tokens` and the end of the model's thinking (`thinking`) |
| `messages` | the whole conversation, including the model's reasoning (`reasoning_content`) when the model server returns it, and for the Messages API each reply as the service gave it (`provider_content`) |
| `final_answer` | text of the last model reply, `null` if the run ended before one |
| `error` | `null` or the reason the run did not end normally |
| `seconds_total` | duration of the run |
| `output_file` | GeoAgentBench only: `expected` (the task record's `answer.output_file`), `written` (the file exists under the copy's `output/`), `saved_as` (path relative to `--out`, or `null`), and `copy_error` only when copying the file next to the transcripts failed (the failure of the loop's own copy, which is not how the run ended and not in `error`) |

If the expected GeoAgentBench output file exists after the run, it is copied to
`<out>/files/<transcript name without .json>__<file name>`.

## Limits

`error` is one of:

- `null`: the model answered without a tool call.
- `max rounds reached`: the model was still calling tools after `--max-rounds` replies. `final_answer` is `null`.
- `stopped after N minutes`: `--max-minutes` had passed before the next model reply. `final_answer` is `null`.
- `the reply reached max_tokens`: the last reply was cut at `--max-tokens`. `final_answer` holds the
  cut text, and it can be empty when the model was still thinking.
- `context limit reached: ...`: the conversation no longer fits the model's context. The run ends there.
  It shows in one of three ways. The model server refuses the prompt of a round (`final_answer` is
  `null`). This can already be round 1: the first prompt is larger than the context, which is a
  result of the task and the model, and the run is saved with `rounds` empty. The model server cuts a reply before `--max-tokens` because the context is full
  (`final_answer` holds the cut text, and a tool call in the cut reply is not carried out). Or the
  prompt of a round holds fewer tokens than the prompt of the round before: every round adds messages,
  so a smaller prompt means that the model server dropped earlier messages (the reply of that round is
  not used and `final_answer` is `null`). `rounds` holds the token counts.
- `no usable reply in round N after K tries: ...`: every try of that round was lost. `lost_replies`
  holds each of them.
- `the service declined the request`: the Messages API gave a refusal in place of a reply.
  `final_answer` holds the text of that reply.
- `<exception name>: <text>`: something failed inside the run after the model had replied at least
  once, for example the tool server ended. The transcript holds what happened before. A failure of
  the model service or the connection is not among them: it stops the batch and saves nothing
  (step 6 of What a run does).

A tool call that fails is not a run error. Its `output` is `Error: ...` and the model sees it.
A tool call is cancelled after 15 minutes (`tool_call_timeout_seconds`).

The tool replies are written to the transcript as the tools returned them. Replies of the
GeoAgentBench tools contain the path of the copy's work folder, and so do the replies of some EO-Gym
tools (cache paths of cropped images and masks). The transcript keeps these paths, and also where the
model repeats them in its messages and its final answer. The paths written by the loop itself are
relative to the repository or to `--out`.

The loop makes one request at a time. A reply that is lost is asked again (`--retries`), a request
that fails is not: its failure ends the batch (step 6). The Messages API client retries a request
the service did not take, as many times as `max_retries` of `configs/backend.yaml` says.
