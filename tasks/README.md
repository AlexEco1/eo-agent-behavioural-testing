# Task set

`adapters/build_tasks.py` writes the task set of the three benchmarks. This repository ships the part of
it that the experiment uses: the records and the saved replay results of the 71 tasks of
`configs/pairs.json`. The content of the benchmarks belongs to their authors, so the rest is not
redistributed. `python adapters/fetch_data.py` and `python adapters/build_tasks.py` build the full set
from the benchmarks' own downloads.

- `tasks.jsonl`: one record per task. The file of this repository holds 71 records (32 Earth-Bench-V2, 15 GeoAgentBench, 24 EO-Gym), each one as the build writes it. A full build writes a record for every task of the benchmarks and replaces the file: 1,979 records (248 Earth-Bench-V2, 57 GeoAgentBench, 1,674 EO-Gym: 328 test and 1,346 training tasks of its multispectral source).
- `evidence/<benchmark>/`: the saved replay results the replay flags are read from, one compressed JSON file per replay, with local paths replaced by `<local>/<file name>`. A file's name tells which recording or split was replayed, and the file states the Python version, the operating system and the package versions of the replay and whether the internet was blocked. The files of this repository hold the `results` of the 71 tasks only. The other fields of a file, such as the counts of calls and errors, describe the whole replay it was cut from.

A build with no replay result of its own reads these files. It gives the replay flags and the `replay` key of the 71 tasks as they are in the shipped records, and leaves those of every other task at `not_checked` and empty, because nothing is stored for them. `python adapters/run_replays.py` replays every recorded chain and gives the other tasks their flags. A build never removes the stored results of the 71 tasks.

Each record holds:

| key | holds |
| --- | --- |
| `id`, `benchmark`, `group`, `source` | which task this is and where it comes from |
| `questions` | the question per style, as released and with its options hidden |
| `inputs_line`, `task_args` | how the authors' prompt names the data, and the server's arguments |
| `inputs`, `input_set` | the input files with what is known about them, and a hash of the set |
| `recorded_chain` | the authors' recorded tool calls |
| `answer` | the answer and what a judge compares with |
| `flags`, `flag_notes` | facts about the task and its files, with a line of evidence where useful |
| `replay` | how the replay behind the replay flags was made and what it found |

Each entry of `inputs` is one file (or one layer of a GeoPackage):

| key | holds |
| --- | --- |
| `path`, `sha256`, `companions` | the path the tools read, the file's hash, the files that belong to it. Where the file is in the download follows from `path`: `path_in_download` in `configs/benchmarks.yaml` gives the start of `path` and what replaces it |
| `kind`, `used_as` | raster, vector, table and so on; the recorded calls that read the file |
| `sensor`, `product`, `band`, `date` | what the file, its name or the benchmark says about it |
| `crs`, `pixel_size` | the coordinate system and pixel size the file states |
| `extent` | rasters and vectors: left, bottom, right and top in the file's own coordinate system |
| `band_values` | rasters: per band of the file its `data_type`, the `nodata` value the file declares, `valid_share` (the share of valid pixels), `min`, `max`, `p01` and `p99` of the valid values, and the `unit` if the file states one |
| `feature_count`, `geometry_type` | vectors: the number of features and the geometry types found among them |
| `known_from` | where each filled key was read: the file, its tags, its name, an index file, the question text |
| `not_known` | for `extent`, `band_values`, `unit`, `feature_count` and `geometry_type`: why one that applies to the kind of file is empty |

`known_from` and `not_known` are written in a short form. What is usual for a
benchmark and a kind of input is said once, in `configs/benchmarks.yaml` (`usual_known_from` and
`usual_not_known`: kind, key, text), and an input carries only what differs. So for a key that is filled,
`known_from` is the input's own entry if it has one, else the usual text for its kind; an entry of `null` says
that no source is recorded. `not_known` reads the same way for a key that is empty. `whole()` in
`adapters/task_record.py` gives the full form.

A pixel is valid if it is not the file's no-data value, not masked out by the file's mask or alpha band, and a
finite number. Values are rounded to seven significant digits; integers and no-data values are exact; a number
JSON cannot hold is written as text (`"nan"`, `"-inf"`). The keys from `extent` to `geometry_type` are read for
rasters and vectors only; they are empty for the other kinds of file, and `not_known` says "not read" for
pictures and NetCDF files.

Each flag is `yes`, `no`, `not_checked` or `not_applicable`.

| flag | `yes` means |
| --- | --- |
| `calls_stored_table_tool` | the recorded chain calls a tool whose only answer is a stored table |
| `calls_tool_with_stored_answers` | it calls a tool with live code that answers from stored results first |
| `needs_account_or_key` | it calls a tool that needs an account or key |
| `calls_vision_model_tool` | it calls a tool that runs a vision model |
| `recorded_chain_runs` | every recorded call ran with no error, or with the same message its recording holds |
| `recorded_replies_reproduced` | the replies matched the recorded ones |
| `tool_broken_as_shipped` | a bug in the shipped tool stops the chain or its reply |
| `recording_has_error` | the recording's own mistake stopped the chain or made it do another task |
| `inputs_released` | every file the recorded chain reads exists under its exact name |
| `task_text_names_wrong_file` | the question names a file that is not there |
| `georeferenced_input_without_crs` | a raster or vector has no coordinate system, or a NetCDF has no coordinates |
| `question_year_not_in_inputs` | the question names a year no input carries |
| `question_not_english` | the question is not in English |
| `question_refers_to_options` | the wording contains: option, choice, choose, select, which of. `not_applicable` where a task has no options (GeoAgentBench has none). EO-Gym's questions have no options either, but its reader looks at their wording all the same, so its value is `yes` or `no` |
