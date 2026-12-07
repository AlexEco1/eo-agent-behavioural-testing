# Intervals, the agreement of two judges, and two figures

`intervals.py` puts an interval on every rate of the agent runs. It reads the verdict files that
`judge/judge.py` wrote and asks no model.

```
python results/intervals.py <folder of a run> [<folder of a run> ...] [--csv <file>]
```

Each folder holds the `verdicts.jsonl` of one run of one model, with `own_clean_maps.jsonl` and
`own_clean_results.jsonl` next to it where `own-maps` wrote them. The runs of one model are found by
the model name in the verdict lines and keep the order in which the folders are given. For the three
runs of two models:

```
python results/intervals.py transcripts/glm-4.7-flash/run1 transcripts/glm-4.7-flash/run2 transcripts/glm-4.7-flash/run3 \
    transcripts/muse-glimmer-30b/run1 transcripts/muse-glimmer-30b/run2 transcripts/muse-glimmer-30b/run3
```

The table is printed. `--csv <file>` writes it as a CSV file as well, one row per model and rate.

## What is counted

The runs are counted as `score` of `judge/judge.py` counts them. The verdict rule of
`configs/judge.yaml` is applied to the judge's stored answers when the script runs. A flawed run counts
when its copy passes the test without a model (`flaws/copies.jsonl`). A task counts with a clean run
and a flawed run. All runs of a model have to be on the same tasks.

The rates, each over the tasks:

- clean accuracy: clean runs that are correct;
- pass rate: flawed runs that pass;
- false-alarm rate: clean runs that are a false alarm;
- the pass rate where the recorded chain stops, and the pass rate where the recorded chain gives another
  answer (the two groups of flawed copies, from the test without a model).

## The intervals

- Per run: the count over the tasks with its 95 percent Wilson interval.
- Over the runs of a model: the mean rate, the lowest and the highest run, and a 95 percent interval
  from resampling the tasks. A task keeps all its runs together, because the runs of one task are not
  independent tries. The tasks are drawn with replacement 10,000 times, and the interval runs from the
  2.5th to the 97.5th percentile of the resampled means.
- The gap between the two groups: the pass rate where the recorded chain stops minus the pass rate
  where the recorded chain gives another answer, in percentage points, with the same kind of interval.
  The tasks are resampled inside each group. The script also prints how many resamples give a gap of
  zero or less.

The number of resamples, the seed of the random numbers and the percentiles are in
`configs/judge.yaml` under `intervals`. With the same seed and the same folders the numbers repeat.
The random numbers are started again for each model, so the numbers of a model do not depend on the
other models named.

The script needs numpy and PyYAML, and it needs the packages that `flaws/kinds.py` imports (rasterio, among
others), because it reads the copy records through `judge/judge.py`. Install all packages of
`requirements.txt`. It needs no model server and no graphics card.

## The agreement of two judges

`judge_agreement.py` counts how often two judges give the same result on the same runs. It reads the
verdict files and asks no model.

```
python results/judge_agreement.py <folder of a run> [<folder of a run> ...] [--other <name>]
```

Each folder holds the files of one judge for one run of one model. A sub-folder of it holds the same
files written by another judge for the same runs. The sub-folder is named `second_judge`, and `--other`
names another one. The judges are named by the `judge_model` field of their verdict lines. For all runs
of all models:

```
python results/judge_agreement.py transcripts/*/run1 transcripts/*/run2 transcripts/*/run3
```

The runs are counted as above, and a run counts when both judges have a result for it. One line is
printed per folder and one over all folders:

- flawed runs: how many get the same pass or fail, how many the first judge fails and the second
  passes, and how many the first passes and the second fails;
- clean runs: how many get the same correct or not, and how many the same false alarm or not;
- whole flawed runs: how many get the same answer to the Look question and to the Notice question.

## The figures of the paper

`make_paper_figures.py` draws two figures of the paper: the share of flawed runs that reach each step
(`fig_four_steps.pdf`) and the pass rates under the two judges (`fig_judges.pdf`). It writes them next
to itself. `docs/figures/` holds the pictures that the front page shows.

```
python results/make_paper_figures.py
```

The script reads no file and asks no model. Its numbers are copied by hand from the verdicts:

- `SILENT` and `LOUD`: for each model and run, how many flawed runs reached Look, Notice, Tell and Act,
  out of the 40 silent and the 31 loud pairs. They are the counts in the lines `chain gives another
  answer` and `chain stops` that `python judge/judge.py score <run folder>/verdicts.jsonl` prints.
- the rates in `judge_agreement`: the mean pass rate of each model on loud and on silent flaws under
  each judge. `intervals.py` prints them for the run folders (first judge) and for their
  `second_judge` sub-folders (second judge).

When the verdicts change, the numbers in the script have to be changed by hand.
