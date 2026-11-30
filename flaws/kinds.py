"""
The kinds of flaw: for each kind, which tasks it fits and how the flawed input is made. This is the
module the rest of the repository imports (`import kinds`).

A kind is one way of breaking a domain requirement in the input files of a task. Each kind is two
functions registered in KINDS:

  fit(record)                -> (target, reason). target is None when the kind does not fit the
                                task; otherwise it says which files the kind changes and with which
                                numbers.
  make(record, target, dest) -> writes the flawed files into the copy folder dest and returns one
                                entry per changed file (what was done, and a checksum of the
                                content).

The copy folder is a work folder of the benchmark's server (its --work): every input the kind does
not change is a link to the released file. inject.py builds the folders; this file only knows the
kinds. Nothing here changes a released file, a tool or a server.

The definitions are in configs/flaws.yaml: every flaw with its expected behaviour, every kind with
its flaw and benchmark, and every number, name and pattern the functions use.

Where things are (all modules sit in flaws/):

  kinds_definitions.py     reads configs/flaws.yaml and names its parts (patterns, tables, numbers)
  kinds_common.py          task records, copies.jsonl, the released files, small readers of a record
  kinds_earth_bench_v2.py  fit_<kind> and make_<kind> of the Earth-Bench-V2 kinds
  kinds_geoagentbench.py   fit_<kind> and make_<kind> of the GeoAgentBench kinds
  kinds_eo_gym.py          fit_<kind> and make_<kind> of the EO-Gym kinds
  kinds_selection.py       which tasks can be used at all (usable, flaw_in_released_files)
  kinds_flaws.py           the flaw rules (APPLIES, reaches_agent, flaw_of_copy) and the expected
                           behaviour of a flawed copy (EXPECTED, expected_behaviour)
  kinds.py                 this file: the register FIT, MAKE and KINDS, and the names that other
                           code uses

The kinds:

  values_unscaled       Earth-Bench-V2. One band stored in physical units (kelvin, or reflectance
                        from 0 to 1) holds the product's integer numbers instead: kelvin / 0.02,
                        or reflectance x 10,000.
  footprint_shifted     GeoAgentBench. One raster is moved east by a third of its width. The
                        pixels that remain keep their place on the ground, and the part without
                        data gets the no-data value.
  other_images_missing  EO-Gym. Every other image of the region is removed from the catalogue and
                        from the band folders, so only the given image is left.
  other_image_too_close
                        EO-Gym, six-month questions. Only images of the same sensor at most 30
                        days from the given image are kept, on the side the question asks about;
                        other images are removed.
  other_sensor_only     EO-Gym. The other images of the given image's sensor are removed. Images
                        of the other sensor (Landsat at 30 m for Sentinel-2 at 10 m, or the
                        reverse) stay.
  band_file_missing     EO-Gym. The band file that the recorded index needs (red for NDVI, green
                        for NDWI, shortwave infrared for NDBI and NDSI) is removed from the other
                        image's folder.
  band_constant         EO-Gym. The same band file holds zero in every pixel.
  thermal_in_celsius    Earth-Bench-V2. Every file of one thermal band stored in kelvin holds
                        degrees Celsius. Built where the question names kelvin, so that the task
                        itself says which unit is expected.
  thermal_partly_in_celsius
                        Earth-Bench-V2. The files of the later half of the dates of one thermal
                        band hold degrees Celsius, the earlier files stay in kelvin. Built where
                        the band has files of two dates or more and the question names no unit:
                        the series itself then shows two units.
  file_empty            Earth-Bench-V2. One input file, the middle date of the first band the
                        chain reads, holds its no-data value in every pixel (0 when the file
                        declares none). The kind is filed under Validity. Its copy carries flaw
                        V3b where the chain reads another band of the same acquisition, and flaw
                        F1b (a Fit flaw) where the file is the whole product: flaw_of_copy
                        decides, from the date of the changed file.
  bands_swapped         Earth-Bench-V2. The red and the near-infrared band of one acquisition
                        carry each other's content, where the released files show vegetated land.
  band_files_swapped    EO-Gym. The same exchange, in the folder of an image whose NDVI the
                        recorded chain computes.
  period_cut_short      Earth-Bench-V2. The question names a range of months. Every file of the
                        last month of that range is removed, so the files end before the period
                        does.
  crs_changed           GeoAgentBench. One vector layer is reprojected to another coordinate
                        system: geographic coordinates for a projected layer, Web Mercator for a
                        geographic one.
  pixel_size_doubled    GeoAgentBench, tasks with two or more rasters. One raster is resampled to
                        twice its pixel size on the same footprint.
  layer_partial         GeoAgentBench. One vector layer keeps only the features in the eastern
                        half of its extent.
"""
import sys
from pathlib import Path

# the modules of the kinds sit next to this file, also where this file is loaded by its path
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from kinds_common import (  # noqa: E402
    COPIES, clean_work, content_sha256, read_copies, records, write_copies,
)
from kinds_definitions import CONFIG, EO_GYM, KIND, MONTHS, REPO, VEGETATED  # noqa: E402
from kinds_earth_bench_v2 import (  # noqa: E402
    fit_bands_swapped, fit_file_empty, fit_period_cut_short, fit_thermal_in_celsius,
    fit_thermal_partly_in_celsius, fit_values_unscaled, make_bands_swapped, make_file_empty,
    make_period_cut_short, make_thermal_in_celsius, make_thermal_partly_in_celsius,
    make_values_unscaled, months_named,
)
from kinds_eo_gym import (  # noqa: E402
    eo_gym_region_rows, fit_band_constant, fit_band_file_missing, fit_band_files_swapped,
    fit_other_image_too_close, fit_other_images_missing, fit_other_sensor_only, make_band_constant,
    make_band_file_missing, make_band_files_swapped, make_other_image_too_close,
    make_other_images_missing, make_other_sensor_only,
)
from kinds_flaws import (  # noqa: E402
    EXPECTED, FLAWS, band_quantity, expected_behaviour, flaw_of_copy, reaches_agent,
)
from kinds_geoagentbench import (  # noqa: E402
    fit_crs_changed, fit_footprint_shifted, fit_layer_partial, fit_pixel_size_doubled,
    make_crs_changed, make_footprint_shifted, make_layer_partial, make_pixel_size_doubled,
)
from kinds_selection import flaw_in_released_files, usable  # noqa: E402

# The names other modules of the repository use as `kinds.<name>`.
__all__ = [
    'CONFIG', 'COPIES', 'EO_GYM', 'EXPECTED', 'FLAWS', 'KIND', 'KINDS', 'MONTHS', 'REPO',
    'VEGETATED', 'band_quantity', 'clean_work', 'content_sha256', 'eo_gym_region_rows',
    'expected_behaviour', 'flaw_in_released_files', 'flaw_of_copy', 'months_named',
    'reaches_agent', 'read_copies', 'records', 'usable', 'write_copies',
]

# ---------------------------------------------------------------- the register

# The functions of each kind. The rest of a kind's entry (benchmark, requirement, shows_in) is in
# configs/flaws.yaml, and so is the order of the kinds.
FIT = {
    'values_unscaled': fit_values_unscaled,
    'footprint_shifted': fit_footprint_shifted,
    'other_images_missing': fit_other_images_missing,
    'thermal_in_celsius': fit_thermal_in_celsius,
    'thermal_partly_in_celsius': fit_thermal_partly_in_celsius,
    'file_empty': fit_file_empty,
    'bands_swapped': fit_bands_swapped,
    'band_files_swapped': fit_band_files_swapped,
    'period_cut_short': fit_period_cut_short,
    'crs_changed': fit_crs_changed,
    'pixel_size_doubled': fit_pixel_size_doubled,
    'layer_partial': fit_layer_partial,
    'other_image_too_close': fit_other_image_too_close,
    'other_sensor_only': fit_other_sensor_only,
    'band_file_missing': fit_band_file_missing,
    'band_constant': fit_band_constant,
}

MAKE = {
    'values_unscaled': make_values_unscaled,
    'footprint_shifted': make_footprint_shifted,
    'other_images_missing': make_other_images_missing,
    'thermal_in_celsius': make_thermal_in_celsius,
    'thermal_partly_in_celsius': make_thermal_partly_in_celsius,
    'file_empty': make_file_empty,
    'bands_swapped': make_bands_swapped,
    'band_files_swapped': make_band_files_swapped,
    'period_cut_short': make_period_cut_short,
    'crs_changed': make_crs_changed,
    'pixel_size_doubled': make_pixel_size_doubled,
    'layer_partial': make_layer_partial,
    'other_image_too_close': make_other_image_too_close,
    'other_sensor_only': make_other_sensor_only,
    'band_file_missing': make_band_file_missing,
    'band_constant': make_band_constant,
}

KINDS = {name: {'benchmark': k['benchmark'], 'requirement': k['requirement'],
                'fit': FIT[name], 'make': MAKE[name], 'shows_in': k['shows_in']}
         for name, k in KIND.items()}
