# Shared by scripts/run_agents.sh and scripts/judge_runs.sh, which read it with `source` after they
# have changed into the repository folder. It holds what both do with a model server: print a line
# with the time, start the server and wait for it, check the library file and the model it holds,
# and stop it. The calling script sets SERVER_CMD, SERVER_LIBRARY_PATH, BASE, START_WAIT,
# LIBRARY_FILE, LIBRARY_SHA256, SERVER_FOLDER and PY before it calls these functions.
#
# SPID is the process id of the server the script has started (empty when none is running).
SPID=
STOP_PAUSE_SECONDS=4      # after the server ended: time for its graphics card memory to be freed
POLL_SECONDS=2            # between two asks whether the server answers
MESSAGE_WIDTH=300         # characters of a log line that go into a stop message

say() { echo "$(date +'%F %H:%M:%S') $*"; }

# show <word> ...: print the command as one line that the shell reads back to the same words
show() { printf '%q ' "$@"; echo; }

stop_server() {
  if [ -n "$SPID" ]; then
    kill "$SPID" 2>/dev/null
    wait "$SPID" 2>/dev/null
    SPID=
    sleep "$STOP_PAUSE_SECONDS"
  fi
}

# halt <message>: print why the script stops, stop the server and end the script with status 1
halt() { say "STOPPED: $*"; stop_server; exit 1; }

# last_lines <file>: the last two lines of a log, cut to one message
last_lines() { tail -2 "$1" | cut -c1-"$MESSAGE_WIDTH"; }

# start_server <log file>: start the model server in the background and wait until it answers
# /health, for at most START_WAIT seconds
start_server() {
  LD_LIBRARY_PATH=$SERVER_LIBRARY_PATH "${SERVER_CMD[@]}" > "$1" 2>&1 &
  SPID=$!
  for _ in $(seq 1 $((START_WAIT / POLL_SECONDS))); do
    sleep "$POLL_SECONDS"
    kill -0 "$SPID" 2>/dev/null || { SPID=; halt "the model server ended while starting, see $1"; }
    [ "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/health")" = 200 ] && break
  done
}

# library_in_maps <maps file>: the path of every file of the library that the maps file lists, one
# per line, without repeats. A line of /proc/<pid>/maps is five fields, then spaces, then the path,
# which can hold spaces itself, so the path is everything from the first slash to the end of the line.
# A mark such as " (deleted)" after the file name is dropped.
library_in_maps() {
  sed -n "s#^[^/]*\(/.*${LIBRARY_FILE%%.so*}[^ ]*\).*\$#\1#p" "$1" | sort -u
}

# check_library: the server process must have loaded exactly one library file of that name, the
# one whose SHA-256 is expected for its folder
check_library() {
  local lib
  lib=$(library_in_maps "/proc/$SPID/maps")
  if [ "$(echo "$lib" | wc -l)" != 1 ] || [ "$(sha256sum "$lib" | cut -d' ' -f1)" != "$LIBRARY_SHA256" ]; then
    halt "the server loaded $lib, which is not the library expected for $SERVER_FOLDER"
  fi
  say "library loaded $lib, sha256 $LIBRARY_SHA256"
}

# check_props <model> <context>: the server must hold exactly this model at exactly this context
# in one slot
check_props() {
  curl -s "$BASE/props" | "$PY" scripts/server_props_check.py props "$1" "$2" \
    || halt "the server does not hold $1 at a context of $2 in one slot"
}
