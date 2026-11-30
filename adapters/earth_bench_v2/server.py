"""
Earth-Bench-V2 tools as one MCP server over stdio, for any MCP client.

The benchmark ships its tools as five FastMCP servers in <dataset>/tools/
(Analysis.py, Index.py, Inversion.py, Perception.py, Statistics.py). Run on their
own, each opens an HTTP port (20000-20004). An MCP client that starts its server as a
child process talks to it over stdin/stdout ("stdio"), so this file imports
the five modules and serves every tool they define from one process over stdio.

Nothing in the authors' tool code is changed. Tool names and arguments stay as in
the gold trajectories (extracted_tool_calls_GT.json), and the tools run with
--temp_dir benchmark/out, so a tool that writes a file answers
"Result save at benchmark/out/question<id>/..." exactly as the gold does.

Paths: the authors' tools read "benchmark/data/question<id>/..." relative to the
working directory. This server builds a work folder (default: ./work next to this
file) holding benchmark/ with links to the dataset and a real out/ folder, and
changes into it before serving.

Usage:
  python server.py                      all tools (the benchmark setting)
  python server.py --only get_filelist,lst_single_channel   a smaller tool list
  python server.py --dataset <path to the Earth-Bench-V2 folder> --work <folder>
"""
import argparse
import asyncio
import builtins
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The adapters' scripts import each other by file name, so the adapters folder goes on sys.path.
sys.path.insert(0, str(HERE.parent))
import data_location as loc  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--dataset', default=str(loc.folder('earth_bench_v2', 'huggingface')),
                    help='the Earth-Bench-V2 dataset folder (holds data/, tools/, '
                         'model_results.csv, question.json)')
parser.add_argument('--work', default=str(HERE / 'work'),
                    help='work folder; benchmark/ is created inside it')
parser.add_argument('--only', default=None,
                    help='comma-separated tool names to expose; default: all of them')
args = parser.parse_args()

dataset = Path(args.dataset).resolve()
tools_dir = dataset / 'tools'
if not tools_dir.is_dir():
    sys.exit(f'no tools folder at {tools_dir}; pass --dataset')

# 1. The work folder: benchmark/ = links to the dataset + a real out/ folder.
work = Path(args.work).resolve()
bench = work / 'benchmark'
(bench / 'out').mkdir(parents=True, exist_ok=True)
for name in ('data', 'model_out', 'model_results.csv', 'question.json', 'task_index.jsonl'):
    link = bench / name
    if link.is_symlink() and not link.exists():
        link.unlink()       # a link whose target is gone is made again
    if not link.exists() and (dataset / name).exists():
        link.symlink_to(dataset / name)
os.chdir(work)

# 2. The authors' modules read sys.argv at import time (--temp_dir). Give them the
#    value the gold trajectories were made with.
sys.argv = [sys.argv[0], '--temp_dir', 'benchmark/out']
sys.path.insert(0, str(tools_dir))

# 3. Over stdio, anything printed to stdout would corrupt the protocol. Some tools
#    print progress lines, so send every print to stderr instead.
_print = builtins.print


def _print_to_stderr(*a, **k):
    """print, to stderr unless a file is given."""
    k.setdefault('file', sys.stderr)
    _print(*a, **k)


builtins.print = _print_to_stderr

import Analysis, Index, Inversion, Perception, Statistics  # noqa: E402  (the authors' files)
from fastmcp import FastMCP  # noqa: E402

MODULES = [Analysis, Index, Inversion, Perception, Statistics]
server = FastMCP('earth_bench_v2')


async def collect():
    """Copy every tool of the five authors' servers into this one."""
    wanted = set(args.only.split(',')) if args.only else None
    count = 0
    for module in MODULES:
        tools = await module.mcp.get_tools()
        for name, tool in tools.items():
            if wanted is None or name in wanted:
                server.add_tool(tool)
                count += 1
    return count


n = asyncio.run(collect())
_print(f'earth_bench_v2 MCP server: {n} tools from {len(MODULES)} files, '
       f'working in {work}', file=sys.stderr)

if __name__ == '__main__':
    server.run(transport='stdio', show_banner=False)
