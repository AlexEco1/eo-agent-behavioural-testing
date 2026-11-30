"""
Points PROJ and GDAL at the data folders of the Python environment, where the environment has
them. build_tasks.py and geoagentbench/server.py call it before they load a library that reads
coordinate systems.

A conda environment with the proj and gdal packages keeps those folders under share/ and sets the
variables only when it is activated, which a script started by its interpreter path does not do.
Without PROJ_DATA, GDAL cannot look up an EPSG code, and every coordinate system is written out as
a long text. A pip environment has no such folders (its wheels carry their own data), and then the
variables stay as they are.
"""
import os
import sys
from pathlib import Path

# The folder and a file it holds, which says that the folder holds the data and not nothing.
DATA_FOLDERS = {'PROJ_DATA': ('proj', 'proj.db'), 'GDAL_DATA': ('gdal', 'gdalvrt.xsd')}


def set_data_folders():
    """Set PROJ_DATA and GDAL_DATA from the environment's share/ folder, each only if it is not
    set already and the folder holds the data."""
    share = Path(sys.prefix) / 'share'
    for variable, (folder, marker) in DATA_FOLDERS.items():
        if (share / folder / marker).is_file():
            os.environ.setdefault(variable, str(share / folder))
