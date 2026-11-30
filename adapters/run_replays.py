"""
Run every replay in one go, with the internet on: Earth-Bench-V2, GeoAgentBench, then EO-Gym (its
test tasks, then its training tasks).

Each step runs in its own process group. If the machine's available memory falls under
--memory-floor-gb, the run stops everything it started. Start it inside a memory limit as well, so
that the kernel stops only this run if it overflows:

    systemd-run --user --scope -p MemoryMax=90G python adapters/run_replays.py

A step that fails does not stop the others. Afterwards, adapters/build_tasks.py reads the results.

Usage: python adapters/run_replays.py
       python adapters/run_replays.py --steps geoagentbench,eo_gym
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WHOLE = {'earth_bench_v2': ['--all', '--source', 'dialogs'], 'geoagentbench': ['--all'],
         'eo_gym': ['--all'], 'eo_gym_train': ['--all', '--split', 'train']}
FOLDER = {'eo_gym_train': 'eo_gym'}       # a step whose scripts are in another step's folder
STEPS = list(WHOLE)


def parse_arguments():
    """Read the command line. Returns (args, steps); stops on a step that does not exist."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--steps', default=','.join(STEPS),
                        help='comma-separated, from: ' + ', '.join(STEPS))
    parser.add_argument('--memory-floor-gb', type=float, default=12.0)
    parser.add_argument('--step-hours', type=float, default=8.0, help='time limit of one step')
    args = parser.parse_args()
    steps = args.steps.split(',')
    if set(steps) - set(STEPS):
        sys.exit(f'unknown steps: {sorted(set(steps) - set(STEPS))}')
    return args, steps


class MemoryFloor(Exception):
    """The machine is short of memory: stop everything."""


def say(text):
    """Print a line with the time of day."""
    print(time.strftime('%H:%M:%S'), text, flush=True)


def available_gb():
    """The memory available to start programs, in GB, from /proc/meminfo."""
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1024 ** 2
    return float('inf')


def check_memory(floor_gb):
    """Raise MemoryFloor if less than floor_gb of memory is available."""
    if available_gb() < floor_gb:
        raise MemoryFloor(f'{available_gb():.1f} GB available, under the floor')


def descendants(root):
    """root and every process under it, from /proc."""
    children = {}
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            try:
                ppid = int((p / 'stat').read_text().rsplit(')', 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            children.setdefault(ppid, []).append(int(p.name))
    found, stack = [], [root]
    while stack:
        pid = stack.pop()
        found.append(pid)
        stack += children.get(pid, [])
    return found


def stop(process, grace=60):
    """Stop a process and everything it started: interrupt, wait, then kill what is left."""
    if process is None:
        return
    tree = descendants(process.pid)
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
    for pid in tree:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if process.poll() is None:
        process.wait(timeout=30)


def run(command, log, args):
    """Run one replay to its end, watching memory. Returns its exit code, or 'time limit'."""
    with open(log, 'w') as out:
        process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    started = time.time()
    try:
        while process.poll() is None:
            check_memory(args.memory_floor_gb)
            if time.time() - started > args.step_hours * 3600:
                stop(process)
                return 'time limit'
            time.sleep(5)
    except MemoryFloor:
        stop(process, grace=10)
        raise
    return process.returncode


def whole_step(step, args):
    """Replay all tasks of one step in its own process, with its output in work/replay_<step>.log.
    Returns the exit code of the replay, or 'time limit'."""
    folder = HERE / FOLDER.get(step, step)
    log = folder / 'work' / f'replay_{step}.log'
    return run([sys.executable, str(folder / 'replay_gold.py'), *WHOLE[step]], log, args)


def main():
    """Run the steps one after the other and exit with 0 if every step ended with 0."""
    args, steps = parse_arguments()
    results = {}
    say(f'steps {steps}; {available_gb():.0f} GB available, floor {args.memory_floor_gb:.0f} GB')
    try:
        for step in steps:
            started = time.time()
            say(f'{step}: start')
            results[step] = whole_step(step, args)
            say(f'{step}: {results[step]} after {(time.time() - started) / 60:.0f} min; '
                f'{available_gb():.0f} GB available')
    except MemoryFloor as e:
        say(f'stopped: {e}')
        results['stopped'] = str(e)
    say('results: ' + json.dumps(results))
    sys.exit(0 if all(v == 0 for v in results.values()) else 1)


if __name__ == '__main__':
    main()
