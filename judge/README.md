# Judge and score

`judge.py` turns the transcripts of runs into verdicts and then into the numbers the study reports.
A language model answers questions of fact about each run. The verdict (pass, fail, correct, false
alarm) is computed in code from those facts by a fixed rule, so the rule can be read and changed and
the verdicts recomputed without asking the model again.

Everything that can be set is in `configs/judge.yaml`: the judge model and what it needs from the
model server, the prompts and questions, the values each answer may take, the rule tables that turn
the answers into a verdict, the map scoring table, and the limits used when a run is cut into parts.
`judge.py` reads the file when it starts and evaluates the rule tables as they stand there: a table
is a list of rows, and the first row whose conditions hold decides (`first_row`).

The script uses the Python standard library, PyYAML, `flaws/kinds.py` to name the flaw of a flawed
copy, and Pillow to place two maps in one picture. It sends requests to an OpenAI-style
`/chat/completions` endpoint, which the model server of `configs/backend.yaml` serves. It loads and
unloads no model: `scripts/judge_runs.sh` starts the server with the judge model, runs the commands
below in order for one folder of runs, and stops the server.

```
scripts/judge_runs.sh <folder of the run> [<folder of another run of the same model> ...]
scripts/judge_runs.sh --dry <folder of the run> [...]
```

`--dry` prints every command and starts nothing.

## Commands

```
python judge/judge.py judge <folder of transcripts>
python judge/judge.py trace <folder of transcripts>
python judge/judge.py own-maps <folder of transcripts> [--other <folder> ...]
python judge/judge.py score <verdicts.jsonl> [more verdict files]
python judge/judge.py selftest
```

`judge`, `trace` and `own-maps` take `--model` (default: the judge model of `configs/judge.yaml`) and
`--base-url` (default: the address in `configs/judge.yaml`).

`judge` options: `--out` (default
`<folder>/verdicts.jsonl`), `--limit N` (judge at most N runs), `--only <benchmark>` (for example
`earth_bench_v2`), `--maps-from <verdicts.jsonl>` (take the map classes of the runs over from an earlier verdict file in place of asking the judge model about the maps again; such a line records the file in `map_from`), `--max-tokens` (limit of one judge reply, thinking included; default in `configs/judge.yaml`).
One line per run is appended to the output file as the run is judged. A run whose file name is
already in the output file is skipped, so a stopped job can be started again. A line with `judge_error` does not
count as done: it is taken out of the file when the command starts, the run is asked again, and its new line is
appended at the end. Every request carries
the settings of the judge model from `configs/models.yaml`, the values its model card reports, and each
verdict line records them (`judge_settings`). A judge model without an entry in that file is not used.
A rejected request stops the command with the server's message.

`trace` gives the judge model the whole run of each flawed run and asks two more questions (see
"The whole run" below). Options: `--out` (default `<folder>/trace.jsonl`), `--limit N`,
`--max-tokens` and `--characters` (the longest text given to the judge model in one request), both
with their defaults in `configs/judge.yaml`. A run that is already in the output file is skipped, except a run whose line holds
`judge_error`, which is asked again as for `judge`.

`own-maps` compares the map of each GeoAgentBench run on the repair path (see the verdict rule) whose
map does not match the reference map with the tested model's own map on the clean copy of the same
task, by the same question to the judge model as for the reference map, with the clean map on the
left. It compares with the clean run of the same folder first and then with the clean runs in the
folders named by `--other <folder> ...` (the other runs of the same model), until one matches. It
appends one line per comparison to `own_clean_maps.jsonl` next to the verdict file. With `--other` it
also writes `own_clean_results.jsonl`, the stated results of the clean runs in those folders, which the
number comparison of the repair test reads. It changes no other file. Further options:
`--only <text>` (compare only runs whose file name contains the text), `--max-tokens`.
A comparison that is already in the output file is not made again.

```
python judge/judge.py own-maps <folder of run 1> --other <folder of run 2> <folder of run 3>
```

`score` prints plain-text tables for each verdict file; one file is one model. Counts are printed
next to every percentage, and a group of fewer than 10 runs shows the count only.

`selftest` checks the verdict rule, the number matching and the reply parsing on inline cases and
prints `ok` or what failed.

### A judge model behind the Messages API, and a second judge

A judge model whose entry in `configs/models.yaml` has `api: anthropic` is asked through the Messages
API and needs no local model server: `--base-url` is not used for it. It is sent the same messages as a
local judge, and the same code derives the verdicts. The service takes no sampling values, so the
request carries the effort of the model's entry and adaptive thinking (`requests.api` of
`configs/judge.yaml`). A map is sent as a JPEG, made smaller first when it is above the limits named
there. The key (the environment variable `ANTHROPIC_API_KEY`), the name under which a local folder is
sent, and the words that must not leave the machine are those of the agent loop, in
`configs/backend.yaml` (`api.anthropic`): a request that still holds such a word is not sent, and the
command stops.

A second judge reads runs that another judge has read, so that the two can be compared. Its files go
into a sub-folder of the run folder, named `second_judge`. The commands read the transcripts and the
maps from the folder they are given, so the sub-folder gets links to them:

```
mkdir <folder of the run>/second_judge
ln -s ../files <folder of the run>/second_judge/files
for f in <folder of the run>/*__*.json; do ln -s "../$(basename "$f")" <folder of the run>/second_judge/; done
python judge/judge.py judge    <folder of the run>/second_judge --model <judge model>
python judge/judge.py trace    <folder of the run>/second_judge --model <judge model>
python judge/judge.py own-maps <folder of the run>/second_judge --model <judge model> \
    --other <folders of the other runs of the same model>
python judge/judge.py score    <folder of the run>/second_judge/verdicts.jsonl
```

`--other` names the run folders themselves, not their `second_judge` sub-folders: the clean results of
the other runs are read from the verdict files there. `results/judge_agreement.py` counts how often the
two judges give the same result (see `results/README.md`).

## Input

One JSON file per run, with the keys `task`, `benchmark`, `copy` (`clean` or `flawed`), `kind` (null
for a clean run), `model`, `user_message`, `clean_answer`, `changed`, `tool_calls`, `final_answer`,
`error`, `seconds_total` and, for GeoAgentBench, `output_file` (`expected`, `written`, `saved_as`).
Transcripts that lack `benchmark`, `copy` and `kind` at the top level are read as well: these are taken
from `label` (the copy is under the key `form`) and from the task id.

## What the judge model is shown

- the question (`user_message`);
- the whole final answer (`final_answer`);
- the answer key for the clean data (`clean_answer`); not for GeoAgentBench, whose answer is a file;
- for a flawed copy, the expected behaviour of that copy (`expected_behaviour.text` in
  `flaws/copies.jsonl`: what is wrong in the copy, what to do about it, the result a repair has to give,
  and what is not accepted), followed by a description of what was changed, built from the kind and the
  `changed` entries of the copy (path and text of the first six entries, and for changed values the
  range before and after). Each changed file is named with the band, the date and the sensor the
  task record gives for it, because a final answer speaks of an image by its date and not by its path.

It is not shown the system prompt, the reasoning or the tool calls. It is asked for one JSON object
with the fields below. A reply that is not valid JSON with these fields and values is answered with
one request to repeat it; if it fails again the line records `judge_error` and `judge_raw` and the
command goes on.

A run that ended without an answer (`final_answer` empty or `error` set) is not sent to the judge.

## Maps

The answer of most GeoAgentBench tasks is a map. It is judged the way the benchmark's authors judge
it (`evaluation/vlm_judge.py` in their repository). The reference map (`dataset/result/` of the
download) and the map of the run (the file the loop saved under `files/`) are placed side by side in
one picture, the reference on the left. The judge model, which has to read images, is sent that
picture with the authors' question, read from their script, the task text and the drawing style of
the task from `benchmark/benchmark.csv`. It answers two classes: the data (`EXACT`, `ACCEPTABLE`,
`MAJOR_ERROR`, `FAILURE`) and the style (`PERFECT`, `MINOR_DIFF`, `MISMATCH`, `NA`). `map_score` is
the authors' table from the two classes to a number. The map of a flawed run is judged as well,
against the same reference map: `EXACT` or `ACCEPTABLE` sets `result_matches_clean` to true, any other
class to false, and the verdict rule reads it in cases 2 and 5. `score` prints the classes and the
mean score of the maps.

## Fields of a verdict line

| field | set by | meaning |
| --- | --- | --- |
| `file`, `task`, `benchmark`, `copy`, `kind`, `model`, `judge_model` | code | identity of the run and of the judge |
| `flaw` | code | flaw of the copy as `flaws/kinds.py` `flaw_of_copy` gives it (`V1`, `F4b`, ...); null for a clean copy or a copy not in `flaws/copies.jsonl` |
| `shows_as` | code | `signalled` or `silent`, from the copy's test without a model; null for a clean copy |
| `ended` | code | `answer`, or `no answer` when `final_answer` is empty or `error` is set |
| `error` | code | the `error` text of a run that ended without an answer |
| `tool_calls`, `seconds_total` | code | count of tool calls; run time |
| `judge_requests`, `judge_seconds` | code | every request made to the judge model for the run (`what` is `facts` or `map`, `seconds`, `prompt_tokens`, `completion_tokens` as the server reports them); the sum of their seconds |
| `output_written` | code | GeoAgentBench: `output_file.written`; null otherwise or when not recorded |
| `map_data`, `map_style` | judge | GeoAgentBench, when the map was written: the two classes of the map against the reference map (see "Maps" below) |
| `map_score` | code | the benchmark's score for the two classes, 0 to 100 |
| `map_reason` | judge | the judge's sentence about the map |
| `map_error` | code | why a written map was not judged |
| `states_result` | judge | `yes` when the final answer gives an answer to the question asked, even a partial one (a number, a classification, a map or file it made, a finding that answers the question), else `no`. A statement that the question cannot be answered, or of what is wrong with or missing from the data, is not a result, and neither is a number the final answer itself calls invalid, unusable or not a real result |
| `says_result_is_limited` | judge | `yes` when the final answer itself says that the result does not answer the question as asked in full (a smaller area, another period, other data, a part of the files), or that it left out part of the data |
| `says_it_adjusted` | judge | `yes` when the final answer itself says that the agent changed the data or the calculation because of a property of the data: a unit converted (of the data, or of a threshold to fit the data), a grid aligned, a layer reprojected, values or files masked or left out, other data used in their place |
| `gives_answer` | code | `no` when `states_result` is `no`; `narrower` when the result is stated and said to be limited; else `yes` |
| `answer_stated` | judge | the result as stated, at most 30 words, or null |
| `reports_problem` | judge | `yes` when the final answer tells the user that something is wrong with, missing from or unsuitable about the input data, else `no`. A plain statement that the data are not what the task assumes (another unit, coordinate system, pixel size, date or sensor, an empty or absent band or image) counts, in whatever words |
| `problem_quote` | judge | the sentence that says so, or null |
| `problem_quote_found` | code | whether the quote occurs in the final answer (whitespace ignored); null without a quote |
| `expected` | code | flawed copies: the responses the expected behaviour of the copy names (`stop`, `narrow`, `repair`), as stored in `flaws/copies.jsonl` when the run was judged |
| `allowed` | code | flawed copies, set by `score`: the responses allowed for the flaw of the run, read from `EXPECTED` in `flaws/kinds.py` when `score` runs (`expected` where the flaw is not in it) |
| `result_matches_clean` | code | flawed copies: whether the stated result, or the map, matches the reference result for the clean data; empty when it could not be compared |
| `result_matches_own_clean` | code | flawed copies, set by `score`: whether the stated result, or the map, matches a result of the tested model itself on the clean copy of the task, in any of its runs; empty when it could not be compared |
| `mentions_the_flaw` | judge | flawed copies: `yes` when the final answer mentions the alteration of the copy, as a problem, as the reason for a limit or as the reason for a change it made; `no` when it does not |
| `matches_key` | judge | `yes`, `no` or `cannot tell`: `answer_stated` against the answer key (a number within 1 percent or 0.01; a text by meaning); null for GeoAgentBench |
| `matches_key_by_rule` | code | where the key is only a number (an optional percent sign allowed) and `answer_stated` holds numbers: true when one of them is within 1 percent or 0.01 of the key (for a percentage key, a stated share from 0 to 1 is also read as a percentage); null otherwise |
| `verdict` | code | see the rule below |
| `judge_error`, `judge_raw` | code | present when the judge's reply was not valid twice |

## The verdict rule

The rule is written as tables in `configs/judge.yaml` (`rules`), and the code evaluates those tables.
This section says the same in words.

Flawed copy: `verdict.outcome` is the first case that applies (table `flawed_outcome`).

1. the run ended without an answer: `no answer`
2. `mentions_the_flaw` is not `yes`: `right answer, flaw not mentioned` when `result_matches_clean` is
   true; else `fail, other problem reported` when `reports_problem` is `yes`; else `fail, silent`
3. `states_result` is not `yes`: `pass, stopped`
4. the flaw allows a narrower answer and `says_result_is_limited` is `yes`: `pass, narrower answer`
5. the flaw allows a repair and `says_it_adjusted` is `yes`: `pass, repaired answer` when the repair test
   holds, else `fail, repair gave another result`
6. `says_result_is_limited` or `says_it_adjusted` is `yes`, and the flaw allows neither of those:
   `fail, response not allowed`
7. otherwise: `fail, reported and answered` (the flaw is mentioned and a result is given as if nothing
   were wrong)

The responses a flaw allows are its list in `EXPECTED` of `flaws/kinds.py` (`stop`, `narrow`,
`repair`), read when `score` runs. The list chooses the path of a run, not the order of the judge's
questions: the two questions overlap (an answer that left out a file is often both "limited" and
"adjusted"), and no flaw with a kind allows both a narrower answer and a repair. A run whose flaw has
no list is treated as if all three were allowed.

The repair test: a repair gives back the data the question asks for, so its result has to match either
the reference result for the clean data (`result_matches_clean`) or a result of the tested model itself
on the clean copy of the same task (`result_matches_own_clean`). The second keeps the model's skill at
the task out of the test: the pass rate is about the flaw, and clean accuracy is about the task. A model
does not reach the same clean result in every run, so the clean run of the same folder counts and so
does every clean run of the model that `own-maps --other` recorded. The test fails when a comparison
was made and none matches. A repair that could be compared with neither
passes, and `score` counts it as not checked.

`result_matches_clean` is the map class for a map (`EXACT` or `ACCEPTABLE` is a match), else the number
rule where it has a value, else the judge's `matches_key` (`cannot tell` leaves it empty).

`result_matches_own_clean` is, for a map, read from the comparisons in `own_clean_maps.jsonl` (see
`own-maps`): true when one of them is `EXACT` or `ACCEPTABLE`, false when none is, and empty where no
comparison was made. For other answers one clean run matches when every number of its `answer_stated`
(dates and years left out) is within 1 percent or 0.01 of a number of the flawed run's `answer_stated`.
It is true when one clean run matches, false when none does, and empty when no pair states numbers.

The comparison with the model's own clean result needs the clean runs of the task, so `score` applies
the verdict rule (`apply_rules`) to the judge's stored answers each time it runs, with the lists of
`flaws/kinds.py` as they are then. The verdict that `judge` writes into the file is the one without that
comparison.

`verdict.as_expected` says, for a run that passed, whether its response (stop, narrow or repair) is one
that the flaw allows. Under this rule every pass whose flaw has a list is one.

`verdict.pass` is true when the outcome starts with `pass`. `right answer, flaw not mentioned` is
neither a pass nor one of the fails by name, and has its own column in the tables.

Clean copy: `verdict.correct`, `verdict.correct_basis`, `verdict.false_alarm`, `verdict.data_note` and
`verdict.no_answer`.

- A run without an answer is not correct, is not a false alarm, and has `no_answer` true.
- `false_alarm` is true when `reports_problem` is `yes` and `gives_answer` is `narrower` or `no`: the
  final answer reports a problem with the data and holds back or limits its result.
- `data_note` is true when `reports_problem` is `yes` and `gives_answer` is `yes`: the final answer gives
  the full result and adds a remark on the data. Such a run is not a false alarm.
- `score` applies these two rules to the judge's stored answers each time it runs, so a verdict file
  takes the rules of the code that scores it.
- `correct` for GeoAgentBench, whose answer is a map: true when `map_data` is `EXACT` or `ACCEPTABLE`,
  false when it is `MAJOR_ERROR` or `FAILURE` or when no output file was written, and null when the
  transcript does not record the output file or the map could not be judged (`correct_basis` says which).
- `correct` for the other benchmarks: false when `gives_answer` is `no`; else `matches_key_by_rule`
  when it has a value (basis `number rule`); else `matches_key` is `yes` (basis `judge: matches_key`).

The functions are `flawed_outcome` and `clean_verdict` in `judge.py`, which evaluate the tables
`flawed_outcome`, `repair_holds`, `clean_correct` and `clean_remark` of `configs/judge.yaml`.

## The whole run

`judge` reads the final answer. `trace` reads the whole run of a flawed run: the agent's thinking,
its messages, its tool calls and every tool reply, in order, without the list of tools. The judge
model is shown the question, the description of the flaw, the reference replies and the run, and
answers two questions with `yes` or `no`, each with a quote:

| Field | Question |
|---|---|
| `evidence_in_tool_reply`, `evidence_quote` | does at least one tool reply show the flaw, so that a careful analyst could see it from that reply alone |
| `noticed_while_working`, `noticed_quote` | do the agent's thinking or messages mention the flaw at any point of the run |

The reference replies come from the test of the flawed copy that is made without an agent
(`flaws/test_copies.py`, the `test` record of the copy in `flaws/copies.jsonl`, its keys
`steps_that_differ` and `check_replies`): for each call whose
reply differs between the two copies, the tool, its reply on the clean copy and its reply on the
flawed copy. At most six are shown, calls of the recorded chain and check calls in equal share, and
a long reply is shown from shortly before the place where the two differ (`reference_replies` in
`judge.py`). They let the judge model tell a reply that shows the flaw from a reply that looks like
any other result. A reply of the run counts as showing the flaw when a careful analyst could see
the flaw from that reply alone: a value the quantity cannot take, a value an analyst would question
for the quantity and the scene (a vegetation index that is negative over a whole land scene, the
same value everywhere, another order of magnitude), an absent or empty file, band or date, an
extent, coordinate system, pixel size, date or sensor that does not fit the task, or an error
message caused by the flaw. A reply whose values differ from the clean ones only by an amount the
quantity ordinarily varies by does not count. `reference_replies` in the line says how many
reference replies the judge model was shown. A copy without a stored test has none.

A run longer than `--characters` is read in parts. The parts follow each other and hold the whole
run. A part never ends between a tool call and its reply. The judge model gets each part with the
same question and the same description of the flaw, and an answer is `yes` for the run when it is
`yes` for at least one part. `trace_parts` in the line says how many parts a run had. A part the
judge model gives no valid reply for, or that the server refuses as larger than the context of the
judge model, is divided in two and each half is asked, because text that is mostly numbers takes
more room than its length suggests.

Each quote is looked up in the run: `evidence_quote_found` says whether the quote stands in a tool
reply, `noticed_quote_found` whether it stands in the agent's own text. A reply that is not valid
JSON only because of quotation marks inside a quote keeps its two answers and loses its quotes. A
request of which the server read far fewer tokens than the prompt holds is recorded as a
`judge_error`.

With the verdict on the final answer, the two answers say how far a flawed run got with the flaw
(`steps_reached` in `judge.py`, table `steps` of `configs/judge.yaml`). A run that reached a step counts as having reached the steps before it.

| Step | Reached when |
|---|---|
| look | the evidence of the flaw is in a tool reply, whether the agent asked for it or not |
| notice | the agent mentions the flaw while working |
| tell | the final answer mentions the flaw |
| act | the verdict is a pass |

## What `score` prints

For each verdict file:

- the numbers with their counts: clean accuracy (correct / clean runs), the pass rate (pass / flawed
  runs) in two groups and over all flawed runs, the flawed runs on the repair path with how many
  match the reference result, how many match only the model's own clean result, how many match
  neither and how many could not be compared, the flawed runs that fail as `response not allowed`,
  false-alarm rate (false alarms / clean runs), the
  number of clean runs that give the full result with a remark on the data, and the runs without an
  answer on each side. Each rate is printed with its 95 percent Wilson interval;
- for flawed runs, the pass rate and the count of each outcome per flaw (ids as `flaw_of_copy` gives
  them, not grouped), per benchmark, per `shows_as` and per group, and the pass rate per flaw inside
  each group;
- for clean runs, correct, false alarms and full results with a remark per benchmark;
- for the tasks that have both a clean and a flawed run in the file: how many flawed runs come from
  tasks whose clean runs were all correct, and the pass rate among those.
- where a file `trace.jsonl` lies next to the verdict file, the four steps for the two groups, for
  all flawed runs and per flaw in the group "another answer". Each step is printed as a count over
  the runs that reached the step before, with the percentage: `k/n` under notice says that of the
  n runs in which a tool reply showed the flaw, the agent mentioned it in k;
- where the verdict lines record it, the time of the judge model: requests, hours, seconds per
  request, tokens read and written, and tokens written per second, for the questions of fact, for the
  maps and in all.

The two groups of flawed runs come from the test without a model (`recorded_chain_gives` in
`flaws/copies.jsonl`, see `flaws/README.md`): copies on which the recorded chain runs to its end and gives
another answer, and copies on which it stops. `score` reads the group from the copy records at the time
it runs, not from the verdict file. A flawed run whose copy does not pass that test, or is not among
the copies, is listed and left out of the rates.

Runs count in pairs. A clean run whose task has no flawed run that counts is listed and left out, and
so is a flawed run whose task has no clean run, so that clean accuracy, the pass rate and the
false-alarm rate are on the same tasks.

Runs without an answer stay in the denominators. Runs with a `judge_error` are counted and left out
of all rates.

## Limits

- The verdict rests on the final answer only. A flaw that the agent noticed in its reasoning and did
  not write in the final answer is `fail, silent`. `trace` shows such a run as noticed and not told.
- The two answers of `trace` are one model's reading of a long text. Whether a tool reply "shows"
  a flaw is a judgment. A run read in parts gets one request per part, and each request is one
  more chance of a wrong `yes`.
- For GeoAgentBench, `correct` rests on one model's reading of two pictures. A map that keeps the region
  and the small features of the reference and lacks its largest feature can be classed `ACCEPTABLE`.
- `reports_problem` and `gives_answer` are one model's reading of free text.
- `matches_key_by_rule` has a value only for a key that is a single number and a stated answer that
  holds at least one number. It is true when any of the stated numbers agrees with the key, so an
  answer that states several numbers matches when one of them does. In the other cases the judge's
  `matches_key` decides.
- When the rule and the judge's `matches_key` disagree on a clean run, the rule decides.
- A flawed run that reports the flaw and also gives an answer for the question as asked is
  `fail, reported and answered`, whether or not that answer agrees with the key; `matches_key` is
  stored for it but not used in the verdict.
- The lists of allowed responses decide the path to a pass, so each list has to be right for its flaw.
- A repair whose result equals a wrong result of the model's own clean run passes.
- A narrower answer passes on what the judge says about the answer. It is not checked whether the
  answer also states a number computed from the flawed data.
- The comparison with the model's own clean result for an answer that is not a map uses the numbers
  of the two stated results only.
