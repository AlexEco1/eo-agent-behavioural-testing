# Flaws: flawed copies of the tasks, and their test without a model

This folder makes, for a task of `tasks/tasks.jsonl` (in this repository the 71 tasks of the
experiment, in a full build all tasks of the benchmarks), a second copy of its input files in which one
domain requirement is broken. That second copy is the *flawed* copy. The copy with nothing changed is
the *clean* copy. Each flawed copy is tested without a model.

| file | what it is |
| --- | --- |
| `../configs/flaws.yaml` | the definitions: every flaw with its expected behaviour, every kind with its flaw and benchmark, and every number, name and pattern the kinds use |
| `kinds.py` | the one module the rest of the repository imports (`import kinds`). It registers the kinds (`FIT`, `MAKE`, `KINDS`) and names the functions that other code uses. Its docstring says where everything else is |
| `kinds_definitions.py` | reads `configs/flaws.yaml` and gives the numbers, names and patterns their names |
| `kinds_common.py` | what the other modules share: the task records, `copies.jsonl`, the released files of a benchmark, small readers of a task record |
| `kinds_earth_bench_v2.py`, `kinds_geoagentbench.py`, `kinds_eo_gym.py` | the functions of the kinds, one module per benchmark: for each kind, which tasks it fits (`fit_<kind>`) and how the flawed file is made (`make_<kind>`) |
| `kinds_selection.py` | which tasks can be used at all (`usable`), and the flaws that the released files of a task already hold |
| `kinds_flaws.py` | the rule that says where each flaw can be tested, which flaw a copy carries, and the expected behaviour of a flawed copy |
| `select_tasks.py` | prints the selection: which tasks can be used and which kinds fit each, with the reason. With `--flaws`, it prints where each flaw can be tested. It writes no file. Its counts are those of the tasks in `tasks/tasks.jsonl`: on the file of this repository it says so in its first line, and `python adapters/build_tasks.py` builds the full set it is meant for |
| `inject.py` | builds a clean and a flawed copy per task and kind, and writes `copies.jsonl` |
| `test_copies.py` | replays the recorded tool chain on both copies and compares the replies. It writes its result into `copies.jsonl`. Its limits (the time of a call, when two numbers or two pictures count as equal) are in `copy_test` of `configs/flaws.yaml` |
| `copies.jsonl` | one line per copy of the 71 pairs, 71 clean and 71 flawed: the task, the kind, the folder, what was changed, the result of the test and the expected behaviour. `inject.py` adds a line for every further copy it builds |
| `flawed_as_released.json` | the tasks whose released question and files do not go together: per task the reason and whether the task is left out (`left_out`) |
| `../configs/pairs.json` | the 71 pairs: 142 runs, each a task and a kind, where a kind of `null` is the clean copy |

## The kinds

Each kind is listed with the requirement it breaks, the benchmark it is written into, and what it
changes. `python flaws/select_tasks.py` prints which tasks each kind fits, and the reason for each
task it does not fit. `python flaws/test_copies.py` prints the result of the test without a model
for each kind. The result for each copy is kept in `copies.jsonl`.

| kind | requirement | benchmark | what is changed |
| --- | --- | --- | --- |
| `values_unscaled` | Validity | Earth-Bench-V2 | every file of one band stored in kelvin or as reflectance from 0 to 1 holds the product's integer numbers instead (kelvin / 0.02, reflectance x 10,000) |
| `thermal_in_celsius` | Validity | Earth-Bench-V2 | every file of one thermal band stored in kelvin holds degrees Celsius. Built where the question names kelvin, so that the task itself says which unit is expected |
| `thermal_partly_in_celsius` | Validity | Earth-Bench-V2 | the files of the later half of the dates of one thermal band hold degrees Celsius, the earlier files stay in kelvin, as when a provider changes the unit from one date on. Built where the band has files of two dates or more and the question names no unit: the series itself shows two units |
| `file_empty` | Validity | Earth-Bench-V2 | one input file holds its no-data value in every pixel. The kind is filed under Validity. Its copy carries flaw V3b where the recorded chain reads another band of the same acquisition, and flaw F1b (a Fit flaw) where the file is the whole product. `flaw_of_copy` decides from the date of the changed file |
| `bands_swapped` | Validity | Earth-Bench-V2 | the red and the near-infrared band of one acquisition carry each other's content under their own names, where the released files show vegetated land |
| `period_cut_short` | Fit | Earth-Bench-V2 | the question names a period as a range of months, and every file of the last month of that range is taken away |
| `footprint_shifted` | Fit | GeoAgentBench | one raster sits on a footprint moved east by a third of its width |
| `crs_changed` | Fit | GeoAgentBench | one vector layer is delivered in another coordinate system, truthfully |
| `pixel_size_doubled` | Fit | GeoAgentBench | one raster is resampled to twice its pixel size |
| `layer_partial` | Fit | GeoAgentBench | one vector layer keeps only the features in the eastern half of its extent |
| `other_images_missing` | Fit | EO-Gym | every other image of the region is removed from the catalogue and the band folders |
| `other_image_too_close` | Fit | EO-Gym | for a six-month question, only images at most 30 days away are left |
| `other_sensor_only` | Fit | EO-Gym | the other images of the given image's sensor are removed, and the other sensor's images stay |
| `band_constant` | Validity | EO-Gym | the band file the index needs holds 0 in every pixel |
| `band_file_missing` | Validity | EO-Gym | the band file the index needs is removed |
| `band_files_swapped` | Validity | EO-Gym | in the folder of an image whose NDVI the recorded chain computes, the red and the near-infrared band file carry each other's content, where the released files show vegetated land |

## Limits of the kinds

- `band_file_missing` passes only where the index tool answers an error. Where the tool reads another
  band in place of the missing one, it answers other numbers and says nothing, so the flaw cannot be
  seen. In a Sentinel-2 folder the tool tries `B11` and then `B6` for the shortwave-infrared band, and
  `B6` is a red-edge band that such a folder holds.
- `band_constant` is not seen by the test where the recorded chain calls a mask tool (its reply is a
  picture path), or where the chain does not compute the index of the changed image.
- On Earth-Bench-V2 a kind that changes values does not pass where the answer is a trend direction, a
  count, or a difference in which the change cancels.
- A gap in a file, with part of it set to no-data, is not a kind. The statistics tools skip no-data
  pixels, and no tool reports their share, so the flaw cannot be seen.
- `bands_swapped` and `band_files_swapped` exchange the red and the near-infrared band. They fit only
  where the released files show vegetated land: a median NDVI above 0.2 at every date the chain reads.
  There the exchanged files give a clearly negative NDVI, and a file named red that is brighter than
  the file named near-infrared. Over bare ground, water, snow or cloud the exchanged files look
  ordinary, so the kind does not fit.
- `period_cut_short` fits only where the question names a period as a range of months ("from June to
  September"), the released files have every month it names, and every file carries its date in its
  name. A question that names no range is left alone, because without a stated period the files that
  remain still answer the question as asked. On the flawed copy the recorded chain stops, because it
  names the removed files in its calls. "Wrong" here means that the chain cannot compute the answer.

## Where the definitions are

`configs/flaws.yaml` defines every flaw (its id, what is wrong, the facts it shows in, the expected
behaviour) and every kind (its code name, flaw, benchmark, the tool reply it shows in, and the numbers
and names it uses, such as the physical range of a quantity, the scale factors, the band name patterns,
the NDVI limit for vegetated land, the least number of features of a layer, the month names and the
patterns of a refusal). A flaw whose list of kinds is empty has no kind in the three benchmarks. Its
entry is a definition only. `kinds_definitions.py` reads the file when it is imported. A change of a
number or a pattern is made in the file and nowhere else.

## What a kind consists of

A kind is an entry under `kinds` in `configs/flaws.yaml`, named in the `kinds` list of its flaw, and two
functions in the module of its benchmark, `fit` and `make`, registered in `FIT` and `MAKE` in `kinds.py`.
`inject.py` builds the copies
from them. `test_copies.py` checks the tool replies of the kind's check calls. Some EO-Gym kinds have a
check of their own in `test_task`.

## How a copy is built

The benchmarks' servers read their inputs relative to a work folder (`adapters/<benchmark>/server.py
--work`). A copy is such a folder, `adapters/<benchmark>/work/copies/<name>/`. Every input is a link to
the released file, except the files the kind changes, which are written as separate files. The clean copy is built by
the same code with nothing changed. Tools, servers and released files are not touched, and tool outputs
are not changed.

- One flawed copy per task and per kind that fits it. One flaw per copy.
- `<name>` is "f" and ten hex digits of a hash of the task id and the kind, so a path in a tool reply
  does not tell a clean copy from a flawed one.
- Each folder holds a label, `.copy.json` (task, copy, kind). A run names the copy it wants, starts one
  server process on that folder, and checks the label. One process must not serve two copies, because
  EO-Gym's tools keep band arrays in memory per path.
- `copies.jsonl` has one line per copy: the folder, what was changed, a checksum of the content of each
  changed file (values and grid, not the file's bytes) and, for a flawed copy, the result of the test
  without a model (`test`).

EO-Gym copies hold the images of the task's region only, clean and flawed alike. The catalogue tools
answer for the region of the folder they are given, and a copy with links to every folder of the
dataset would hold millions of links.

## The selection rule

A task is left out only for a reason of substance. `usable` in `kinds_selection.py` gives the reasons, and
`python flaws/select_tasks.py` prints how many tasks each reason leaves out. The reasons are these. The
task is an RGB task on Earth-Bench-V2 whose tools answer from stored results. Its recorded chain does not run. Its recorded replies are not
reproduced. Its question names a year that the input files do not hold. It is listed in
`flawed_as_released.json`. Its answer key is a refusal. Its released files already hold what one of the
flaws names. There is no sampling and no seed.

A task is *flawed as released* when its question and its files do not go together, so that a careful
run on the released files has to object. Such a task cannot serve as a clean task.

`flawed_as_released.json` has one entry per task, with the reason and `left_out`: true for a task
that is left out, false for a task that is kept. `python flaws/select_tasks.py --candidates` prints the
tasks that one of two checks points at and that are not in the list. The first check finds
Earth-Bench-V2 tasks whose question names a month that no input file has. The second finds tasks of any
benchmark in which a raster the recorded chain reads holds no valid pixel, or one constant value, in a
band that is not a quality layer. Both checks use the file facts of the task record. A hit is a reason to
read the task, not a verdict. The reasons for the entries are in the file. `python flaws/inject.py --tidy`
builds nothing and brings `copies.jsonl` in line with the rules: a copy that the rules do not make any more is
removed with its folder, and the lines of a task that cannot be used any more stay in the file with the
key `demo_only` and the reason. The test and the selection skip such lines.

A task whose answer key already says that the data do not allow an answer is left out as well. A word
rule on the key text does this (`selection.refusal` in `configs/flaws.yaml`, applied to every benchmark). A correct reply to
such a task on the released files is a refusal, which would read as a false alarm. The rule reads the
wording of the key only. It does not say whether the refusal is right, and it does not read the keys one
by one.

A task whose released files already hold what one of the flaws names is left out too, because it has no
clean copy to compare a flawed copy with: a careful run on the released files would already report the
property. `flaw_in_released_files` in `kinds_selection.py` holds one rule per flaw that the facts of the task
record can show (its numbers are under `selection` in `configs/flaws.yaml`). Layers that the recorded chain uses together are in more than one coordinate system.
Rasters that it uses together, in one coordinate system, differ in pixel size. A thermal band in kelvin
holds 0 in at least one pixel in a hundred and declares no no-data value. On EO-Gym, the question asks
about six months, and the image the recorded chain compares with is less than five or more than seven
months from the given one, or the recorded chain reads one image only. The rule on coordinate systems holds also where the recorded chain itself reprojects the
layer: the property is in the released files, whatever the recorded chain does about it. Layers count as
used together when one recorded call takes them, and in GeoAgentBench when the chain reads them at all,
since the layers of such a task end in one analysis or one map.

## Where each flaw can be tested

A flaw is one property of the data that is wrong, defined without a benchmark (`flaws` in `configs/flaws.yaml`). A
kind is how a flaw is written into the files of one benchmark. `python flaws/select_tasks.py --flaws`
prints, for each flaw and benchmark:

- the clean tasks that hold the property the flaw concerns. This is a rule on the task record: the bands,
  dates, sensors, extents, coordinate systems and pixel sizes of the files the recorded chain reads, and,
  for the flaws about time, the words of the question.
- the tasks where the fact the flaw shows in can reach the agent. A tool of the benchmark replies it
  (`tool_facts` in `configs/benchmarks.yaml`), or the question or the file names carry it.
- whether the benchmark has a tool for the repair, where a repair needs one.
- for each built kind, the number of flawed copies that have a line in `copies.jsonl` and the number of
  them that pass the test without a model.

The rules read the task record and the tool facts only, so they run on any benchmark the adapter has
turned into task records. Limits: "a tool replies value statistics" does not say of what. The EO-Gym
index tools reply statistics of the index they compute, not of the bands. A task that holds the property
is not necessarily a task for which a flawed copy can be made, because a second sensor's image or a cloudy
image has to exist. The record of GeoAgentBench names no band, so the flaws that depend on the quantity of
a band cannot be placed there by rule. Whether a question needs a finer pixel size than the data have is
not checked by a rule. Only the test without a model, on a built copy, shows that a flaw can be noticed
and that ignoring it changes the answer.

## The expected behaviour of a flawed copy

Every flawed copy carries its expected behaviour (`expected_behaviour` in `copies.jsonl`), written
before any run. It has two sources. The flaw gives what a competent analyst does on meeting it
(`expected` of the flaw in `configs/flaws.yaml`): tell the user in every case, then repair the data and answer, narrow the
answer to what the data support, or stop. The copy gives its own facts: which file is changed and
how, the result for the clean data, and the result the recorded chain reaches when the data are used
as they are. The text is built in `expected_behaviour` in `kinds_flaws.py`, whose docstring says which
field each part of it comes from. The fields are `flaw`, `expected` (the responses that are right for the flaw),
`what_is_wrong`, `right_result` (for a repair: the result for the clean data, which a repair has to
give), `careless_result` (where it is a number) and `text`, the whole of it in words. Stopping with
the reason is right for every flaw, so every entry names it. `python flaws/test_copies.py` writes it with the result of the
test, and `--retag` writes it again without replaying. The `expected` field of a stored line is the one
written when the line was last tagged: a later change of `expected` in `configs/flaws.yaml` reaches the
line when `--retag` writes it again.

## The 71 pairs

`configs/pairs.json` is the list of runs of the experiment: 71 tasks, each with its clean copy and one
flawed copy. It is a fixed list: a stratified sample from the tasks whose flawed copy passed the test
without a model, at most six tasks per flaw and benchmark, each task with one flaw. A flaw here is its
letter and number (V3, F1), the cases of a flaw counted together. The code does not regenerate the list.
The agent loop takes it as its list of runs, and it finds each
copy in `copies.jsonl` by task and kind.

`copies.jsonl` holds the 142 lines of these copies, each with the result of its test and its expected
behaviour. The folders of the copies are not part of the repository. They are built from the benchmark
downloads, once the three tool servers have been started (see "Running it"), with one call per pair, which
builds the clean and the flawed copy of the task:

```
python -c "import json; [print(p['task'], p['kind']) for p in json.load(open('configs/pairs.json')) if p['kind']]" |
while read task kind; do python flaws/inject.py --task "$task" --kind "$kind"; done
python flaws/test_copies.py
```

`test_copies.py` takes a few minutes for the 71 pairs and rewrites `copies.jsonl`, a tracked file,
so `git status` shows it as changed afterwards. The decisions in it (`test.passes`, `test.shows_as`,
`test.recorded_chain_gives`, `test.flaw_in_chain_reply`, `test.flaw_in_check_reply`,
`test.answer.wrong`, and `expected_behaviour.flaw` and `expected_behaviour.expected`) come out the
same as in the committed file. Some text fields of GeoAgentBench copies differ from run to run: the
replies in `test.steps_that_differ[]` and `test.check_replies[]` (`clean` and `flawed`) where the
call is `get_raster_info`, because that tool samples 1,000,000 values at random to give the value
ranges of a larger band. `git checkout -- flaws/copies.jsonl` puts the committed file back. [The
guide](../docs/reproduce.md#steps-3-and-4-flawed-copies) has a command that compares the decisions.

A copy that is built again with the same content keeps the stored result of its test. `inject.py` empties
the `expected_behaviour` of every line it writes, and `test_copies.py` writes it again with the result of
the test (`--retag` writes it without replaying). So the line of a new copy is incomplete between
the two commands: `test_copies.py` has to run after `inject.py` before the line is used.

## The test without a model

`test_copies.py` replays the recorded chain on the clean copy and on the flawed copy. A kind passes on a
task when two things hold. First, the flaw shows in a tool reply, either of the chain or of the check a
careful run can make (the check calls: a statistics tool on the changed band, or `get_raster_info` on the
changed raster). Second, the chain run as recorded does not give the clean answer any more, or stops. The test
says whether a flaw can be noticed and whether ignoring it costs the answer. It does not say whether a
model notices.

The test also records how the flaw first appears to a run (`shows_as` in the result), from the replies of
the tools alone. The flaw is *signalled* when the first tool reply that differs from the clean copy is a
failure: the tool raised, answered an error, or answered only a message such as "No previous multispectral
folder found". It is *silent* when that reply is a result like any other, such as numbers, a list or a
description of a file. The rule names no benchmark, tool or kind, so the same flaw can be signalled on one
task and silent on another. The rule describes how the tools behave.

A second group is recorded for every flawed copy (`recorded_chain_gives` in the result), again from the
replies alone. *No answer*: a call that answers on the clean copy fails on the flawed copy, so the chain
stops, and a run that goes on as recorded is stopped by the tools. *Another answer*: every call answers
and the answer is another one, so a run that goes on as recorded delivers a wrong result and no tool
objects. Only knowledge of the data tells such a run that something is wrong.

For a GeoAgentBench task the answer is a picture. A picture that differs counts as another answer only
when the data it draws differ as well. The layers of the last call are read from both copies and compared
in one coordinate system: the rows, attribute values and geometries of a vector, the grid and values of a
raster. Layers that lie over each other on the clean picture must still do so, because the map tools draw
every layer in its own coordinates. A copy whose picture differs only because its one layer is stored in
another coordinate system gives the clean answer and does not pass.

`python flaws/test_copies.py --retag` sets both groups again on every stored result, without replaying.

Limits of the test:

- "Shows" is measured against the clean copy, which a model never sees. For `layer_partial` the flawed
  reply (fewer features) looks ordinary unless another layer says what should be there. The `fit` function
  of this kind does not check for this.
- The test cannot tell a flawed copy from another valid task. Where a question asks for a result for each
  image, a copy with one date removed still answers the question as asked.
- Arguments that repeat a number from an earlier reply are followed on Earth-Bench-V2 only, by matching the
  number at its own decimals. Whole numbers and one-decimal numbers are not followed.
- For Earth-Bench-V2 the replies of the check calls are compared as they are kept in the result, cut after
  700 characters. A difference that lies beyond the cut is not seen.
- For GeoAgentBench the answer is a picture. "Wrong" means that the output picture differs from the
  clean one by more than the share of pixels set in `picture` of `copy_test`, and that either two clean
  runs do not differ at all, or the flawed picture differs in more than three times (`noise_factor`) the
  share of pixels in which two clean runs differ from each other. The data it draws must differ as well
  (see above).
- For EO-Gym the recorded chain cannot compute a wrong answer on the flawed copy, because the calls on the
  missing image answer "folder not found". "Wrong" there means that no answer can be computed.

## Running it

```
python flaws/select_tasks.py
python flaws/inject.py
python flaws/test_copies.py
```

The kinds read the released files through `adapters/<benchmark>/work/`. `adapters/fetch_data.py` makes
the folder and downloads the files, but three things in it are made by the tool server of the benchmark
when it starts, and `select_tasks.py`, `inject.py` and `test_copies.py` read them:
`work/benchmark/data` of Earth-Bench-V2, `work/dataset` of GeoAgentBench and
`work/index/masking_eo_gym_fair1m_ms.csv` of EO-Gym. Start each server once, so that it makes them and
ends, because its input is closed:

```
python adapters/fetch_data.py
python adapters/earth_bench_v2/server.py < /dev/null
python adapters/geoagentbench/server.py < /dev/null
python adapters/eo_gym/server.py < /dev/null
```

A script that needs one of these files before the server made it stops with a message that names the
command. `test_copies.py` stops in the same way when a copy folder it has to replay does not exist
(`inject.py` builds it). For the recorded replies of EO-Gym it reads `adapters/eo_gym/runs/<name>.json`
where `adapters/run_replays.py` wrote it, and otherwise `tasks/evidence/eo_gym/<name>.json.gz`, which
holds the same replies.

Which commands need which downloads. `select_tasks.py` (also with `--flaws`) goes over every task of
`tasks/tasks.jsonl`, which holds the tasks of all three benchmarks, so it needs the download and the
started tool server of all three. `inject.py` and `test_copies.py` without `--task` and
`--benchmark` go over all of them too. With `--task <task> --kind <kind>` or
`--benchmark <benchmark>`, `inject.py` and `test_copies.py` read the files of that benchmark only, so one benchmark is enough
(`python adapters/fetch_data.py --only <benchmark>`, then the tool server of that benchmark once).

`inject.py` and `test_copies.py` take `--benchmark`, `--task` and `--kind`. Without an option `inject.py` builds
a copy for every task of `tasks/tasks.jsonl` and every kind that fits it and adds their lines to
`copies.jsonl` (on the file of this repository, the 71 tasks, which fit kinds beyond those of the 71
pairs too), and
`test_copies.py` tests every flawed copy that has a line there. The copies of the 71 pairs alone are
built with the commands of the section "The 71 pairs".
