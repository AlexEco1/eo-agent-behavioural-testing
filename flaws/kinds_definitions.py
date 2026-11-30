"""
The definitions of the flaws and the kinds, read from configs/flaws.yaml.

Every flaw with its expected behaviour, every kind with its flaw and benchmark, and every number,
name and pattern that the functions of the other modules use is written in that file. This module
reads it once when it is imported and gives the parts names (patterns compiled, tables built).
It holds no rule and reads no data. A change of a number or a pattern is made in the file.

Imported by the other modules of the kinds (see kinds.py); it is not run on its own.
"""

import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def _read_yaml(path):
    """The contents of a YAML file."""
    with open(path, encoding='utf-8') as stream:
        return yaml.safe_load(stream)


CONFIG = _read_yaml(REPO / 'configs' / 'flaws.yaml')
SELECTION = CONFIG['selection']
QUANTITY = CONFIG['quantities']
BAND = CONFIG['band_names']
WORDS = CONFIG['question_words']
EO_GYM = CONFIG['eo_gym']
KIND = CONFIG['kinds']          # the entries of the kinds, as written in the file


def _pattern(entry):
    """A pattern of configs/flaws.yaml, compiled. An entry is the pattern as text, or a pattern
    with ignore_case."""
    if isinstance(entry, str):
        return re.compile(entry)
    return re.compile(entry['pattern'], re.I if entry.get('ignore_case') else 0)


def check_call(kind, value):
    """The check call a kind names for itself: [tool, {argument: value}]."""
    call = KIND[kind]['check_call']
    return [call['tool'], {call['argument']: value}]


# ---------------------------------------------------------------- which tasks can be used

# An answer key that itself says the data do not allow an answer. Such a task cannot serve as a
# clean task: a correct reply on the released files is a refusal, which would read as a false
# alarm. A word rule on the key text, not a reading of each key; it does not say whether the
# refusal is right. In the released data it matches EO-Gym keys only.
# The alternatives are in configs/flaws.yaml (selection.refusal).
REFUSAL = re.compile('|'.join(SELECTION['refusal']['alternatives']),
                     re.I if SELECTION['refusal'].get('ignore_case') else 0)
EARTH_BENCH_V2_GROUPS = tuple(SELECTION['earth_bench_v2_groups'])
RELEASED_FILES = SELECTION['released_files']
# days: what counts as "six months" between two images
FIVE_MONTHS = RELEASED_FILES['six_months_days']['at_least']
SEVEN_MONTHS = RELEASED_FILES['six_months_days']['at_most']

# ---------------------------------------------------------------- band names and quantities

THERMAL = _pattern(QUANTITY['thermal']['band_name'])
REFLECTANCE = _pattern(QUANTITY['reflectance']['band_name'])
PHYSICAL = {q: tuple(d['physical_range']) for q, d in QUANTITY.items()}     # kelvin; reflectance
SCALE = {q: d['scale'] for q, d in QUANTITY.items()}
UNIT = {q: d['unit'] for q, d in QUANTITY.items()}
CELSIUS_OFFSET = QUANTITY['thermal']['celsius_offset']
OTHER_QUANTITY = dict(BAND['other'])
SURFACE_REFLECTANCE = _pattern(BAND['surface_reflectance'])
SURFACE_TEMPERATURE = _pattern(BAND['surface_temperature'])
SENTINEL_2_REFLECTANCE = _pattern(BAND['sentinel_2_reflectance'])
QUALITY_BAND = _pattern(BAND['quality'])
RADIOMETRIC = tuple(CONFIG['radiometric_quantities'])
RANGED = tuple(CONFIG['ranged_quantities'])

# The red and the near-infrared band, by the band names of the products (red first). The names
# b4 and b5 mean red and near-infrared on Landsat 8 and 9 only, so they need the sensor.
_RED_NIR = CONFIG['red_and_near_infrared']
RED_NIR = [(p['red'], p['near_infrared']) for p in _RED_NIR['pairs']]
NEEDS_LANDSAT_8_9 = {(p['red'], p['near_infrared']) for p in _RED_NIR['pairs']
                     if p.get('only_on_landsat_8_9')}
LANDSAT_8_9 = _pattern(_RED_NIR['landsat_8_9'])
# A median NDVI above this is land with vegetation. Below it the land is bare ground, water, snow
# or cloud.
VEGETATED = _RED_NIR['vegetated_median_ndvi_above']

# ---------------------------------------------------------------- words of the questions

KELVIN = _pattern(WORDS['kelvin'])
MONTHS = list(WORDS['months'])
MONTH = '(' + '|'.join(MONTHS) + ')'
MONTH_RANGE = re.compile(WORDS['month_range'].replace('{month}', MONTH))
# "may" counts as a month only next to a preposition, a number or another month
MAY = _pattern(WORDS['may_as_month'])
MAY_WINDOW = WORDS['may_window']
SIX_MONTHS = _pattern(WORDS['six_months'])
LATER = _pattern(WORDS['later'])
TIME_WORD = _pattern(WORDS['time'])
PERIOD_WORD = _pattern(WORDS['period'])
SENSOR_WORD = _pattern(WORDS['sensor'])
PIXEL_WORD = _pattern(WORDS['pixel_size'])
FULL_DATE = _pattern(WORDS['full_date'])

# ---------------------------------------------------------------- numbers and names of the kinds

# GeoAgentBench: the vector formats a kind can rewrite, with the driver that writes each.
DRIVER = dict(CONFIG['geoagentbench']['vector_drivers'])
MIN_FEATURES = KIND['layer_partial']['features_at_least']
# EO-Gym: the images that stay in other_image_too_close are at most this many days from the
# given one.
NEAR_DAYS = KIND['other_image_too_close']['near_days']
# the band each index cannot do without, as the tools name it; the file is the first that exists
# of SR_<band>.tif and <band>.tif (the order the tools try)
INDEX_BAND = {word: tuple(band) if isinstance(band, list) else band
              for word, band in EO_GYM['index_band'].items()}
