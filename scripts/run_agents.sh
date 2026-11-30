#!/bin/bash
# The runs of one model for one run number: starts the model server as configs/backend.yaml says,
# runs the agent loop over the list of runs of configs/agent.yaml with the seed of that run number,
# and stops the server. A run whose transcript exists is skipped, so the script can be started again.
#
#   scripts/run_agents.sh <model> <run number>          for example: scripts/run_agents.sh glm-4.7-flash 2
#   scripts/run_agents.sh <model> <run number> --dry    prints every command and how many transcripts
#                                                       of that run exist already, starts nothing
#   scripts/run_agents.sh <model> <run number> <list of runs> [--dry]
#
# The third form runs the entries of a JSON file in place of the whole list of configs/agent.yaml.
# The file is a list in the format of configs/pairs.json: {"task": <task id>, "kind": <kind name,
# or null for the clean copy>} per run. The script passes it to the loop and counts the transcripts
# of the run folder against the length of this file, so a run folder that holds transcripts of
# other runs makes the count differ: name another folder for the transcripts in configs/agent.yaml.
#
# The transcripts go to <transcripts of configs/agent.yaml>/<model>/run<run number>/.
#
# The folders of the model server and of the model files are placeholders in configs/backend.yaml:
# fill them in there or set LLAMA_SERVER_DIR, LLAMA_PATCHED_SERVER_DIR and MODELS_DIR.
# PYTHON names the interpreter (default: python), LOG_DIR the folder for the logs (default: run_logs).
# A model behind the Messages API needs no server: its key is read from the environment variable
# that configs/backend.yaml names.
#
# One batch at a time per checkout: the loop refuses to start while another batch of the loop runs
# in the same checkout, because the batches would share the folders of the copies. Two models cannot
# be served at the same time on the one port of configs/backend.yaml either.
#
# `set -e` is left out on purpose. Several commands here are expected to fail (`kill` of a process
# that has ended, a `grep` or `[ ... ]` that is a test), and every step that must not fail is tested
# by hand and ends the script through `halt`, which also stops the model server.
set -u
if [ $# -lt 2 ]; then
  echo "usage: scripts/run_agents.sh <model> <run number> [<list of runs>] [--dry]"
  exit 1
fi
MODEL=$1; RUN=$2; shift 2
DRY=; LIST=()
for ARG in "$@"; do
  # the list is made absolute here, because the script changes into the repository folder next
  if [ "$ARG" = --dry ]; then DRY=--dry; else LIST=("$(realpath -m "$ARG")"); fi
done
cd "$(dirname "$0")/.."
source scripts/server_common.sh
PY=${PYTHON:-python}; LOG_DIR=${LOG_DIR:-run_logs}
SETTINGS=$("$PY" scripts/run_agents_config.py "$MODEL" "$RUN" ${LIST[@]+"${LIST[@]}"}) || exit 1
# The text printed by run_agents_config.py is shell assignments in which every value is quoted
# with Python's shlex.quote, so evaluating it cannot run anything but those assignments.
eval "$SETTINGS"
NAME=$(echo "$MODEL" | tr '/' '_')
LOOP_LOG=$LOG_DIR/loop_${NAME}_run$RUN.log
SERVER_LOG=$LOG_DIR/server_${NAME}_run$RUN.log
trap stop_server EXIT
made() { ls "$OUT"/*__*.json 2>/dev/null | wc -l; }

if [ "$DRY" = --dry ]; then
  echo "# model $MODEL, run $RUN, transcripts in $OUT, ${WANT:-all} runs of $RUNS"
  echo "# $(made) transcripts are already in $OUT: a run whose transcript exists is skipped"
  if [ -z "$API" ]; then
    echo "# 1. the model server (log: $SERVER_LOG)"
    echo -n "LD_LIBRARY_PATH=$SERVER_LIBRARY_PATH "; show "${SERVER_CMD[@]}"
    echo "# 2. wait until the server answers, at most $START_WAIT seconds"
    show curl -s -o /dev/null -w '%{http_code}' "$BASE/health"
    echo "# 3. the server process must have loaded $LIBRARY_FILE of $SERVER_FOLDER with this SHA-256"
    echo "echo '$LIBRARY_SHA256  $SERVER_FOLDER/$LIBRARY_FILE' | sha256sum -c"
    echo "# 4. the server must hold $MODEL at a context of $CONTEXT in one slot"
    show curl -s "$BASE/props"
    echo "# 5. the agent loop (log: $LOOP_LOG)"
    show "$PY" -u "${LOOP_CMD[@]}"
    echo "# 6. stop the model server"
    echo 'kill <process id of the server>'
  else
    echo "# no model server: the model is asked through an API, the key is read from \$$KEY_ENV"
    echo "# 1. the agent loop (log: $LOOP_LOG)"
    echo -n "LOOP_PRIVATE_WORDS=${LOOP_PRIVATE_WORDS-${PRIVATE_WORDS:+$PRIVATE_WORDS,}<host name>} "; show "$PY" -u "${LOOP_CMD[@]}"
  fi
  exit 0
fi

[ -n "$WANT" ] || halt "the list of runs $RUNS is not there"
mkdir -p "$LOG_DIR"
if [ "$(made)" -eq "$WANT" ]; then say "$MODEL, run $RUN: the $WANT runs are already made"; exit 0; fi

if [ -n "$API" ]; then
  [ -n "${!KEY_ENV:-}" ] || halt "the environment variable $KEY_ENV holds no key"
  # words that must not leave the machine: those of configs/backend.yaml and the host name
  export LOOP_PRIVATE_WORDS=${LOOP_PRIVATE_WORDS-${PRIVATE_WORDS:+$PRIVATE_WORDS,}$(hostname)}
else
  case "$SERVER_FOLDER$MODEL_FILE" in *'<'*) halt "configs/backend.yaml still holds a placeholder for the server folder or the model folder";; esac
  [ -f "$MODEL_FILE" ] || halt "no model file $MODEL_FILE"
  say "== $MODEL: starting the model server =="
  start_server "$SERVER_LOG"
  check_library
  check_props "$MODEL" "$CONTEXT"
fi

say "== $MODEL, run $RUN: the runs =="
"$PY" -u "${LOOP_CMD[@]}" >> "$LOOP_LOG" 2>&1 \
  || halt "the loop ended with an error: $(last_lines "$LOOP_LOG")"
tail -1 "$LOOP_LOG"
[ "$(made)" -eq "$WANT" ] || halt "$(made) transcripts instead of $WANT"
stop_server
say "== $MODEL, run $RUN: the $WANT runs are made =="
