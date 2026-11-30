#!/bin/bash
# The judging of one folder of runs (one run of one model): starts the judge model on the model
# server, then
#   1. judge      the questions on the final answer of every run          -> verdicts.jsonl
#   2. trace      the questions on the whole run of every flawed run      -> trace.jsonl
#   3. own-maps   repaired maps against the model's own clean maps        -> own_clean_maps.jsonl,
#                 of this folder and of the other run folders of the          own_clean_results.jsonl
#                 same model, which then get this folder as a partner as well
#   4. score      the numbers of this folder and, again, of the other folders
# and stops the server. A run that is already in an output file is skipped, so the script can be
# started again. A run whose stored line holds a judge error is asked again.
#
#   scripts/judge_runs.sh <folder of the run> [<folder of another run of the same model> ...]
#   scripts/judge_runs.sh --dry <folder of the run> [...]      prints every command, starts nothing
#
# for example: scripts/judge_runs.sh transcripts/glm-4.7-flash/run2 transcripts/glm-4.7-flash/run1 transcripts/glm-4.7-flash/run3
# Another run folder counts when it holds a verdicts.jsonl (it was judged before).
# A folder may hold fewer runs than the full list (for example the output of run_agents.sh with a
# list of its own): the check at the end compares the files of verdicts with the transcripts that
# the folder holds, not with the length of configs/pairs.json.
#
# The judge model and what it needs from the server are in configs/judge.yaml, the server in
# configs/backend.yaml. The folders of the model server and of the model files are placeholders
# there: fill them in or set LLAMA_SERVER_DIR and MODELS_DIR. PYTHON names the interpreter (default:
# python), LOG_DIR the folder for the logs and the score files (default: judge_logs),
# MAX_JUDGE_ERRORS how many replies of the judge model that stayed invalid are accepted per file
# (default: `script.max_judge_errors` of configs/judge.yaml).
#
# The model server of the judge listens on the one port of configs/backend.yaml: no other model
# server (scripts/run_agents.sh) can run at the same time.
#
# `set -e` is left out on purpose. Several commands here are expected to fail (`kill` of a process
# that has ended, a `[ ... ]` that is a test), and every step that must not fail is tested by hand
# and ends the script through `halt`, which also stops the model server.
set -u
cd "$(dirname "$0")/.."
source scripts/server_common.sh
SCORE_WIDTH=240       # characters of a line of the score that are printed at the end
DRY=; [ "${1:-}" = --dry ] && { DRY=1; shift; }
[ $# -ge 1 ] || { echo "usage: scripts/judge_runs.sh [--dry] <folder of the run> [<folder of another run of the same model> ...]"; exit 1; }
D=${1%/}; shift
PY=${PYTHON:-python}; LOG_DIR=${LOG_DIR:-judge_logs}
SETTINGS=$("$PY" scripts/judge_runs_config.py) || exit 1
# The text printed by judge_runs_config.py is shell assignments in which every value is quoted
# with Python's shlex.quote, so evaluating it cannot run anything but those assignments.
eval "$SETTINGS"
MAX_JUDGE_ERRORS=${MAX_JUDGE_ERRORS:-$MAX_JUDGE_ERRORS_DEFAULT}
name_of() { echo "${1%/}" | sed 's#^\./##; s#/#_#g'; }
NAME=$(name_of "$D")
OTHERS=()
for O in "$@"; do O=${O%/}; [ "$O" != "$D" ] && [ -s "$O/verdicts.jsonl" ] && OTHERS+=("$O"); done
ALL=("$D" ${OTHERS[@]+"${OTHERS[@]}"})
trap stop_server EXIT
JUDGE_CMD=("$PY" -u judge/judge.py judge "$D" --model "$JUDGE" --base-url "$BASE/v1")
TRACE_CMD=("$PY" -u judge/judge.py trace "$D" --model "$JUDGE" --base-url "$BASE/v1")
own_maps_cmd() {   # folder: the command that compares its repaired maps, the other folders as partners
  local P REST=()
  for P in "${ALL[@]}"; do [ "$P" != "$1" ] && REST+=("$P"); done
  OWN_CMD=("$PY" -u judge/judge.py own-maps "$1" --model "$JUDGE" --base-url "$BASE/v1" ${REST[@]+--other "${REST[@]}"})
}

if [ -n "$DRY" ]; then
  echo "# runs in $D, other runs of the same model: ${OTHERS[*]:-none}, logs in $LOG_DIR"
  echo "# 1. the model server with the judge model (log: $LOG_DIR/server_judge_$NAME.log)"
  echo -n "LD_LIBRARY_PATH=$SERVER_LIBRARY_PATH "; show "${SERVER_CMD[@]}"
  echo "# 2. wait until the server answers, at most $START_WAIT seconds"
  show curl -s -o /dev/null -w '%{http_code}' "$BASE/health"
  echo "# 3. the server process must have loaded $LIBRARY_FILE of $SERVER_FOLDER with this SHA-256"
  echo "echo '$LIBRARY_SHA256  $SERVER_FOLDER/$LIBRARY_FILE' | sha256sum -c"
  echo "# 4. the server must hold $JUDGE at a context of $CONTEXT in one slot"
  show curl -s "$BASE/props"
  echo "# 5. the questions on the final answers (log: $LOG_DIR/judge_$NAME.log)"
  show "${JUDGE_CMD[@]}"
  echo "# 6. the questions on the whole flawed runs (log: $LOG_DIR/trace_$NAME.log)"
  show "${TRACE_CMD[@]}"
  echo "# 7. every run has a verdict line and every flawed run a trace line, at most $MAX_JUDGE_ERRORS judge errors in each file"
  echo "# 8. repaired maps against the model's own clean maps (log: $LOG_DIR/own_maps_$NAME.log)"
  own_maps_cmd "$D"; show "${OWN_CMD[@]}"
  for O in ${OTHERS[@]+"${OTHERS[@]}"}; do
    own_maps_cmd "$O"; show "${OWN_CMD[@]}"
    echo -n "$(show "$PY" judge/judge.py score "$O/verdicts.jsonl")"; echo "> $LOG_DIR/score_$(name_of "$O")_again.txt"
  done
  echo "# 9. the score"
  echo -n "$(show "$PY" judge/judge.py score "$D/verdicts.jsonl")"; echo "> $LOG_DIR/score_$NAME.txt"
  echo "# 10. stop the model server"
  echo 'kill <process id of the server>'
  exit 0
fi

[ -d "$D" ] || halt "no folder $D"
case "$SERVER_FOLDER$MODEL_FILE" in *'<'*) halt "configs/backend.yaml still holds a placeholder for the server folder or the model folder";; esac
[ -f "$MODEL_FILE" ] || halt "no model file $MODEL_FILE"
[ -f "$PROJECTOR_FILE" ] || halt "no projector file $PROJECTOR_FILE"
mkdir -p "$LOG_DIR"
say "== starting the model server with the judge model =="
start_server "$LOG_DIR/server_judge_$NAME.log"
check_library
check_props "$JUDGE" "$CONTEXT"

say "== judging the final answers of $D =="
"${JUDGE_CMD[@]}" > "$LOG_DIR/judge_$NAME.log" 2>&1 \
  || halt "the judging ended with an error: $(last_lines "$LOG_DIR/judge_$NAME.log")"
tail -1 "$LOG_DIR/judge_$NAME.log"
say "== reading the whole flawed runs of $D =="
"${TRACE_CMD[@]}" > "$LOG_DIR/trace_$NAME.log" 2>&1 \
  || halt "the reading of the whole runs ended with an error: $(last_lines "$LOG_DIR/trace_$NAME.log")"
tail -1 "$LOG_DIR/trace_$NAME.log"
curl -s "$BASE/slots" | "$PY" scripts/server_props_check.py slots \
  || halt "the settings of the judge request could not be read from $BASE/slots"
"$PY" - "$D" "$MAX_JUDGE_ERRORS" <<'PYEOF' || halt "the verdict files of $D are not complete"
import json, sys, glob
d, most = sys.argv[1], int(sys.argv[2])
runs = len(glob.glob(d + '/*__*.json'))
v = [json.loads(x) for x in open(d + '/verdicts.jsonl') if x.strip()]
t = [json.loads(x) for x in open(d + '/trace.jsonl') if x.strip()]
flawed = sum(1 for r in v if r.get('copy') == 'flawed')
ve, te = sum('judge_error' in r for r in v), sum('judge_error' in r for r in t)
print(f'verdict lines {len(v)} for {runs} runs ({ve} judge errors), trace lines {len(t)} for {flawed} flawed runs ({te} judge errors)')
sys.exit(0 if len(v) == runs and len(t) == flawed and ve <= most and te <= most else 1)
PYEOF

say "== comparing the repaired maps of $D with the model's own clean maps, other runs: ${OTHERS[*]:-none} =="
own_maps_cmd "$D"
"${OWN_CMD[@]}" > "$LOG_DIR/own_maps_$NAME.log" 2>&1 \
  || halt "the comparison of the repaired maps ended with an error: $(last_lines "$LOG_DIR/own_maps_$NAME.log")"
tail -1 "$LOG_DIR/own_maps_$NAME.log"
for O in ${OTHERS[@]+"${OTHERS[@]}"}; do
  echo "== $O ==" >> "$LOG_DIR/own_maps_$NAME.log"
  own_maps_cmd "$O"
  "${OWN_CMD[@]}" >> "$LOG_DIR/own_maps_$NAME.log" 2>&1 \
    || halt "the comparison of the repaired maps of $O ended with an error: $(last_lines "$LOG_DIR/own_maps_$NAME.log")"
  SCORE_FILE="$LOG_DIR/score_$(name_of "$O")_again.txt"
  "$PY" judge/judge.py score "$O/verdicts.jsonl" > "$SCORE_FILE" 2>&1 \
    || halt "the score of $O could not be made: $(last_lines "$SCORE_FILE")"
  say "$O: $(tail -1 "$LOG_DIR/own_maps_$NAME.log")"
done
SCORE_FILE="$LOG_DIR/score_$NAME.txt"
"$PY" judge/judge.py score "$D/verdicts.jsonl" > "$SCORE_FILE" 2>&1 \
  || halt "the score of $D could not be made: $(last_lines "$SCORE_FILE")"
sed -n '/^== /p; /^The numbers/,/^$/p; /How far the flawed/,/^$/p' "$SCORE_FILE" | cut -c1-"$SCORE_WIDTH"
stop_server
say "== $D: the judging is done, the score is in $LOG_DIR/score_$NAME.txt =="
