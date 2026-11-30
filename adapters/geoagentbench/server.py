"""
GeoAgentBench's own MCP server, started over stdio from a work folder.

The benchmark ships its tool server as core/mcp_server.py: it imports the seven files
of toolbox/ and registers every public function as a tool (133 of them), and with
config.yaml's "mode: stdio" it already talks over stdin/stdout, the way an MCP client
starts a server as a child process. So this file does not rebuild the server; it loads the authors'
file and runs the FastMCP object it creates. Nothing under data/ is changed.

Why a wrapper at all: the tools read and write paths relative to the working folder
(inputs "dataset/<file>", outputs "./output" from config.yaml's output_dir), and the
authors' runner starts the server inside the repository, so tool outputs would land in
data/geoagentbench/repo/output/. This file builds a work folder (default: ./work next
to this file) with a link "dataset" to the released data and a real "output/" folder,
changes into it, and serves from there. A tool that writes a file answers with a path
inside work/output/. Anything printed to stdout would corrupt the stdio protocol, so
print() is sent to stderr.

Usage:
  python server.py                      all 133 tools (the benchmark setting)
  python server.py --only get_vector_info,buffer_vector   a smaller tool list (not the benchmark)
  python server.py --repo <path to the GABench repository> --work <folder>
"""
import argparse
import asyncio
import builtins
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The adapters' scripts import each other by file name, so the adapters folder goes on sys.path.
sys.path.insert(0, str(HERE.parent))
import data_location as loc  # noqa: E402
import gdal_env  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--repo', default=str(loc.folder('geoagentbench', 'git')),
                    help='the GABench repository (holds core/, toolbox/, dataset/, config.yaml)')
parser.add_argument('--work', default=str(HERE / 'work'),
                    help='work folder; dataset (link) and output/ are created inside it')
parser.add_argument('--only', default=None,
                    help='comma-separated tool names to expose; default: all of them')
args = parser.parse_args()

repo = Path(args.repo).resolve()
authors_server = repo / 'core' / 'mcp_server.py'
if not authors_server.is_file():
    sys.exit(f'no core/mcp_server.py at {repo}; pass --repo')

# 1. The work folder: dataset = link to the released data, output/ = a real folder.
work = Path(args.work).resolve()
work.mkdir(parents=True, exist_ok=True)
link = work / 'dataset'
if link.is_symlink() and not link.exists():
    link.unlink()       # a link whose target is gone is made again
if not link.exists():
    link.symlink_to(repo / 'dataset')
(work / 'output').mkdir(exist_ok=True)
os.chdir(work)

# 2. Over stdio, anything printed to stdout would corrupt the protocol.
_print = builtins.print


def _print_to_stderr(*a, **k):
    """print, to stderr unless a file is given."""
    k.setdefault('file', sys.stderr)
    _print(*a, **k)


builtins.print = _print_to_stderr
os.environ.setdefault('MPLBACKEND', 'Agg')   # the plotting tools, with no display
# This server is started by its interpreter path, so a conda environment has not set PROJ_DATA and
# GDAL_DATA; gdal_env.py sets them where the environment holds the data. Without PROJ_DATA, GDAL
# (fiona, pyogrio) cannot look up an EPSG code by number.
gdal_env.set_data_folders()

# 3. Load the authors' server file as a module: it imports toolbox/*.py and registers
#    every public function on its FastMCP object "mcp" (its __main__ block does not run).
#    No bytecode cache is written next to the authors' files (nothing under data/ changes).
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('gabench_mcp_server', authors_server)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
server = module.mcp

if args.only:
    wanted = set(args.only.split(','))

    async def trim():
        """Remove every tool that --only does not name."""
        for name in list((await server.get_tools()).keys()):
            if name not in wanted:
                server.remove_tool(name)
    asyncio.run(trim())

if __name__ == '__main__':
    n = len(asyncio.run(server.get_tools()))
    _print(f'geoagentbench MCP server: {n} tools from {repo / "toolbox"}, working in {work}',
           file=sys.stderr)
    server.run(transport='stdio', show_banner=False)
