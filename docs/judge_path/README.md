# Judge path

`index.html` is a page that shows, step by step, how the judge of the study turns a stored run into a
verdict. `build_page.py` writes it.

## What the page shows

Open `index.html` in a browser. It needs no server and makes no request.

**Tree** (the first view) has two columns. The right column is a decision tree drawn as plain text and thin
lines. Five questions stand in one column: LOOK (did a tool reply show the flaw), NOTICE (did the agent mention
it while working), did the run end with an answer, TELL (does the final answer mention the flaw), and ACT (how
does the answer respond, with the grey line "Each flaw has its own Expected behaviour list."). Under ACT four branches
say what the answer does: `Gives no result`, `Narrows and says so`, `Repairs and says so` and
`A response that is not in the Expected behaviour list`. The tree ends in one of six leaves: `Not a pass`,
`Fail: the user is never told`, and under four branches `Pass`, `Pass`, `Pass` and `Fail`. The third `Pass`
reads `Fail` in red for a run whose repair did not check out. LOOK and NOTICE do not decide the verdict, so each
has one line that goes on downward whatever the answer is. The words `yes or no` stand on that line in the
still tree and in `#figure`. For a run the stored answer of `trace.jsonl` (`yes`, `no`, or `not recorded`)
stands there once the dot has passed. The rest of the tree is a short form of the rule tables and is defined in
`TREE` of `build_page.py`: for each node the stored fields it reads, and for each leaf the outcome texts of
`configs/judge.yaml` that end there. The script walks the tree with the stored answers, maps the outcome of the
run to a leaf separately, and shows a note instead of a path when the two differ or the outcome is not one of
the tree's branches. Only flawed runs are shown here. A caption names the run and one dot per embedded run
switches between them. Hovering or focusing a question or the leaf on the path shows what the stored answers
say there.

Above the two columns a strip gives, for the run that is shown, what is wrong in the data of its copy (the
statement of `flaws/copies.jsonl` that the judge is given, with the id and the requirement of the flaw in grey,
for example `F2 · Fit`) and the expected behaviour of the copy with the stored list of right responses, headed `Expected behaviour list:` (`stop`,
`narrower result`, `repair`). Both texts are shown in full and the strip takes the height they need, and the
tree takes the height that is left. At the ACT step the word of the list that matches the branch of the run is underlined. `#figure` does not show
the strip.

The left column is the transcript of the run in short form, made by `build_page.py` from the stored transcript
with fixed rules and no added wording: the task as the agent was given it (cut in the middle above 500
characters), for each round the first sentence of the agent's reasoning (grey, 200 characters at most) and of
its own text (160 characters at most), each tool call with its name and arguments on one line, the tool reply
in two lines at most, and the final answer (cut in the middle above 1,500 characters), or for a run without an
answer the stored `ended` and `error` values. Every cut is marked `[... N characters left out]`.

One line above the buttons says what the step shows: a grey counter (`Step 3 of 6`), then the question of the
step and the stored answer in plain words (for example `Look: does a tool reply show the flaw? Yes: the marked
reply.`). The count is the number of steps the run has: a run that leaves the tree early has fewer. At the last
step the line reads `Verdict: ` and the judge's outcome text for the run in the colour of the leaf, and for the
repair branch, in grey, whether the repair checked out and against what. The caption under it names the run
(`Run 3 of 7`, the model, the task and the kind of the copy).

Beside each step label in the tree (LOOK, NOTICE, TELL, ACT) the number the step gets for the run is shown once
the dot has passed the step, and all four at the last step: `LOOK = 1`. The numbers are the count of
`judge.steps_reached` for the run (Look is 1 when the count is at least 1, Notice when at least 2, Tell when at
least 3, Act when 4), so a step whose stored answer is no is still 1 when a later step was reached, and the step
line then says so. The last step line ends with the four numbers. `#figure` shows the labels without numbers.

The button `Next` moves the walk one step. The dot starts above LOOK. The steps are Look, Notice, the answer
block, TELL, ACT, and the leaf. At each step the dot moves to the question, the question turns from grey to the
text colour, and the column scrolls to what the judge's stored answers point to. Only the passage of the
current step is yellow, the passages of earlier steps keep a thin grey underline, and the leaf keeps what the
step before it showed.

- Look: the quote of `trace.jsonl` (`evidence_quote`) in a tool reply, with the label LOOK in the gutter.
- Notice: the quote of `trace.jsonl` (`noticed_quote`) in the agent's reasoning, its message text or the
  arguments of a tool call (the first place found, in the order of the run), with the label NOTICE. The judge
  reads the reasoning and the message text of each round, and the page searches the call arguments as well.
- Answer block: a dark bar at its left edge, from this step on.
- TELL: the `problem_quote` of the verdict line in the final answer. When the judge answered yes and the quote
  is not found word for word, the page shows it in a grey note under the question.
- ACT: the whole final answer is marked by a yellow bar of 4 pixels at the left edge of the answer block,
  because the judge read the whole answer. A grey note under the question gives the stored answers about the
  response (states result, says result is limited, says it adjusted) and the stored stated result cut to 12
  words. The stated result is underlined in the answer when it occurs there word for word.

A step of the whole run whose stored answer is no or not recorded, or whose quote is not found word for word in
the text, is still taken, with no highlight, and the step line says so. A passage is marked
only when the stored quote or value occurs word for word (white space ignored) in the uncut text, and a passage
that is marked is never cut away: it stays with 80 characters on each side. The build stops when a marked text
on the page is not a part of the source text it marks, and it prints for the embedded runs how many stored
quotes were found and not found, and the stored Look and Notice answers of each run with the place where the
Notice quote was found.

Controls: `Next` (also the right arrow and the space key) and `Back` (also the left arrow). After the leaf,
`Next` reads `Next run`. A dot jumps to its run at the start. The run does not play by itself. With
`prefers-reduced-motion` the dot does not travel and the state just changes. The page follows
`prefers-color-scheme`. In a window narrower than 900 pixels the transcript is shown under the tree. The link
`details` opens the second view for the same run, and `tree` goes back.

**Details** (the second view) shows the rule tables themselves:

- **The run**: the question the agent was given, the flaw of the copy in words (or that a clean copy is as
  released), the expected behaviour, and the final answer, shortened in the middle when it is very long.
- **What the judge was asked**: one entry for each question the judge model answered about the run, with its
  stored answer and its quote. The question as it was asked is behind each entry. Where a quote stands in
  the final answer it is marked there, and it is highlighted while its entry is active. An entry is active
  while the code reads its answer, and a click on it keeps it active.
- **How the code decides**: every rule table of `configs/judge.yaml` that applies to the run, as a list of
  rows. The code tries the rows from the top. A row with a condition that does not hold is passed over,
  and the failing condition is marked. The first row whose conditions all hold decides and shows what it
  gives. The verdict follows, in the words of the judge (for example `pass, stopped`), and for a flawed
  run the four steps Look, Notice, Tell and Act.

The buttons `restart`, `back`, `play` and `next` step through the tables, and the arrow keys and space do
the same. The address of the page may end in `#view=tree` or `#view=details`, `&run=<number>`,
`&state=start` or `&state=end`, and for the tree `&step=<number>` (the number of the step of the walk) or
`&progress=<0 to 1>` to open a view and a run in a given state. `#figure` shows the tree alone, without the
transcript, the buttons, the caption and the link, and `tree.png` is the figure made from the page that
way: the first embedded run in its final state.

The page shows how the stored answers become a verdict. It does not show whether the judge's answers are
right.

## How the path is taken

`build_page.py` does not write the rules out again. It calls the functions of `judge/judge.py`
(`matches_reference`, `gives_answer`, `flawed_outcome`, `clean_verdict`, `steps_reached`) with the stored
answers of the run, and replaces `judge.first_row`, the function that picks the first row of a table, by a
recorder for the time of each call. The recorder asks the judge's own `first_row` for the decision. It
records the table, the facts it was given and, for each row tried, whether each condition held, which it
finds by giving `first_row` a table of one row. The conditions of a row after the first one that fails are
not tested by the code and are shown as not tested.

The stored `verdicts.jsonl` holds the verdict the judge wrote when it asked its questions. The comparison of
a repair with the model's own clean results (`apply_rules`, the step `score` takes) comes after it, and the
page shows the verdict after that step. Where it changes the outcome of the stored line, the page says so.

## Build the page again

```
python docs/judge_path/build_page.py
python docs/judge_path/build_page.py --runs <transcript file> [<transcript file> ...] [--out <file>]
```

Without `--runs` the page holds the runs listed in `DEFAULT_RUNS` of the script. A transcript file is
`transcripts/<model>/run<N>/<task>__<copy>.json`, read as given or relative to the repository. Its folder
must hold `verdicts.jsonl`, and a flawed run needs `trace.jsonl` for the four steps. The default output is
`docs/judge_path/index.html`. The script needs what `judge/judge.py` needs, including the packages of
`flaws/kinds.py`. Building twice gives the same file.
