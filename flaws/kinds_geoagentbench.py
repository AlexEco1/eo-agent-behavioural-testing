"""
The kinds written into GeoAgentBench layers, as a pair of functions each: fit_<kind>(record) says
whether the kind fits a task and what it would change (a target), make_<kind>(record, target,
dest) writes the flawed files into the copy folder dest.

The kinds: footprint_shifted, crs_changed, pixel_size_doubled, layer_partial. kinds.py lists them
with the other benchmarks' kinds.

Imported by kinds.py; it is not run on its own.
"""

import hashlib
import math
import os
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

from kinds_common import clean_work, content_sha256, copy_extras
from kinds_definitions import check_call, DRIVER, KIND, MIN_FEATURES


def fit_footprint_shifted(rec):
    """Flaw F1a on GeoAgentBench. Fits where the recorded chain reads a raster and the task has two
    or more spatial layers. The target is the second raster the chain reads, else the first."""
    if rec['benchmark'] != 'geoagentbench':
        return None, 'the kind is defined on GeoAgentBench layers'
    spatial = [i for i in rec['inputs'] if i['kind'] in ('raster', 'vector')]
    rasters = [i for i in spatial if i['kind'] == 'raster' and i['used_as']]
    if not rasters:
        return None, 'no raster among the layers the recorded chain reads'
    if len(spatial) < KIND['footprint_shifted']['spatial_layers_at_least']:
        return None, 'one spatial layer only: nothing for the raster to line up with'
    chosen = rasters[1] if len(rasters) > 1 else rasters[0]
    divisor = KIND['footprint_shifted']['shift_east_width_divided_by']
    return ({'path': chosen['path'], 'fraction_of_width': 1 / divisor},
            f'{chosen["path"]} is read by the recorded chain together with '
            f'{len(spatial) - 1} other spatial layer(s)')


def make_footprint_shifted(rec, target, dest):
    """Write the raster with its footprint moved east by a third of its width. The values move
    west in the array and the grid moves east, so the pixels that remain keep their place on the
    ground. The columns without data get the no-data value (0 where the file declares none)."""
    src_path = clean_work('geoagentbench') / target['path']
    with rasterio.open(src_path) as src:
        a, profile = src.read(), src.profile
        shift = int(src.width * target['fraction_of_width'])
        fill = src.nodata
        if fill is None:
            fill = KIND['footprint_shifted']['fill_without_nodata_value']
        out = np.full_like(a, fill)
        out[:, :, :src.width - shift] = a[:, :, shift:]
        profile.update(transform=src.transform * Affine.translation(shift, 0))
        (dest / target['path']).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(dest / target['path'], 'w', **profile) as dst:
            dst.write(out)
            copy_extras(src, dst)
        ground = shift * abs(src.transform.a)
        unit = src.crs.linear_units if src.crs and src.crs.is_projected else 'degree'
    note = '' if profile.get('nodata') is not None else ' (the file declares no no-data value)'
    return [{'path': target['path'],
             'what': f'footprint moved east by {shift} pixels ({ground:g} {unit}); the remaining '
                     f'pixels keep their place on the ground; the eastern {shift} columns hold '
                     f'{fill:g}' + note,
             'shift_pixels': shift,
             'content_sha256': content_sha256(dest / target['path'])}]


# How much of a coordinate system's text the target and the reason of crs_changed show.
CRS_TEXT_IN_TARGET = 60
CRS_TEXT_IN_REASON = 30


def _gab_layers(rec):
    """(spatial layers, vectors the recorded chain reads, rasters it reads), or None for a task of
    another benchmark."""
    if rec['benchmark'] != 'geoagentbench':
        return None
    spatial = [i for i in rec['inputs'] if i['kind'] in ('raster', 'vector')]
    return (spatial, [i for i in spatial if i['kind'] == 'vector' and i['used_as']],
            [i for i in spatial if i['kind'] == 'raster' and i['used_as']])


def _vector_skip(path):
    """The vector file and its companions, as names inside dataset/ (none of them gets a link)."""
    name = path[len('dataset/'):]
    stem = name.rsplit('.', 1)[0]
    return sorted(f for f in os.listdir(clean_work('geoagentbench') / 'dataset')
                  if f == name or (name.endswith('.shp') and f.startswith(stem + '.')))


def _read_vector(path):
    """The layer as a table, or (None, reason) when rewriting it would change more than the flaw:
    the library cannot read its geometries, or it drops a field on reading."""
    # geopandas and pyogrio are slow to import and only the GeoAgentBench kinds need them
    import geopandas as gpd
    import pyogrio
    full = clean_work('geoagentbench') / path
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            gdf = gpd.read_file(full)
            fields = list(pyogrio.read_info(full)['fields'])
    except Exception as e:
        # The two libraries raise many kinds of error for a file they cannot read (driver,
        # geometry, encoding). Any of them means that the layer cannot be rewritten as it is.
        return None, f'{path} cannot be read for rewriting ({type(e).__name__})'
    lost = [f for f in fields if f not in gdf.columns]
    if lost:
        return None, f'{path} would lose a field when rewritten ({lost[0]})'
    return gdf, ''


def _write_vector(gdf, out):
    """Write a layer to the file out, in the format its suffix names (DRIVER)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out, driver=DRIVER[out.suffix.lower()])


def fit_crs_changed(rec):
    """Flaw F2 on GeoAgentBench. Fits where the task has two or more spatial layers and the
    recorded chain reads a vector layer with a known coordinate system that can be rewritten. The
    target is the first such layer, to be reprojected to Web Mercator where it is geographic and to
    geographic coordinates where it is projected (configs/flaws.yaml, crs_changed)."""
    layers = _gab_layers(rec)
    if layers is None:
        return None, 'the kind is defined on GeoAgentBench layers'
    spatial, vectors, _ = layers
    if len(spatial) < KIND['crs_changed']['spatial_layers_at_least']:
        return None, 'fewer than two spatial layers: no second layer to disagree with'
    vectors = [v for v in vectors if v['crs'] and Path(v['path']).suffix.lower() in DRIVER]
    if not vectors:
        return None, 'no vector layer with a known coordinate system is read by the recorded chain'
    # pyproj is imported here because it is slow to import and only the GeoAgentBench kinds need it
    import pyproj
    chosen, first_reason = None, ''
    for n, v in enumerate(vectors):
        gdf, reason = _read_vector(v['path'])
        if n == 0:
            first_reason = reason
        if gdf is not None:
            chosen = v
            break
    if chosen is None:
        return None, first_reason
    geographic = pyproj.CRS.from_user_input(chosen['crs']).is_geographic
    kind = KIND['crs_changed']
    to = kind['to_for_a_geographic_layer'] if geographic else kind['to_for_a_projected_layer']
    target = {'path': chosen['path'], 'from': chosen['crs'][:CRS_TEXT_IN_TARGET], 'to': to,
              'skip': _vector_skip(chosen['path'])}
    reason = (f'{chosen["path"]} ({chosen["crs"][:CRS_TEXT_IN_REASON]}) is read by the chain with '
              f'{len(spatial) - 1} other layer(s)')
    return target, reason


def make_crs_changed(rec, target, dest):
    """Write the layer reprojected to target['to'], in its own format and with its new coordinate
    system named in the file."""
    gdf, _ = _read_vector(target['path'])
    out = gdf.to_crs(target['to'])
    _write_vector(out, dest / target['path'])
    geometry_text = target['to'] + out.geometry.to_wkt().str.cat()
    return [{'path': target['path'],
             'what': f'coordinates reprojected to {target["to"]} (released: {target["from"]}); '
                     f'the file names its new coordinate system',
             'content_sha256': hashlib.sha256(geometry_text.encode()).hexdigest(),
             'check_calls': [check_call('crs_changed', target['path'])]}]


def fit_pixel_size_doubled(rec):
    """Flaw F3a on GeoAgentBench. Fits where the recorded chain reads two or more rasters. The
    target is the second raster, to be resampled to a pixel size of `factor` times its own."""
    layers = _gab_layers(rec)
    if layers is None:
        return None, 'the kind is defined on GeoAgentBench layers'
    rasters = layers[2]
    if len(rasters) < KIND['pixel_size_doubled']['rasters_at_least']:
        return None, 'fewer than two rasters are read by the recorded chain'
    return ({'path': rasters[1]['path'], 'factor': KIND['pixel_size_doubled']['factor']},
            f'{rasters[1]["path"]} is read by the chain together with '
            f'{len(rasters) - 1} other raster(s)')


def make_pixel_size_doubled(rec, target, dest):
    """Write the raster resampled to `factor` times its pixel size on the same footprint (the
    nearest pixel for whole numbers, the average for others)."""
    with rasterio.open(clean_work('geoagentbench') / target['path']) as src:
        k = target['factor']
        old_width, old_height = src.width, src.height
        height, width = math.ceil(src.height / k), math.ceil(src.width / k)
        transform = src.transform * Affine.scale(k, k)
        whole = np.issubdtype(np.dtype(src.dtypes[0]), np.integer)
        out = np.zeros((src.count, height, width), dtype=src.dtypes[0])
        reproject(rasterio.band(src, list(range(1, src.count + 1))), out,
                  src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
                  dst_transform=transform, dst_crs=src.crs, dst_nodata=src.nodata,
                  resampling=Resampling.nearest if whole else Resampling.average)
        profile = src.profile
        profile.update(height=height, width=width, transform=transform)
        (dest / target['path']).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(dest / target['path'], 'w', **profile) as dst:
            dst.write(out)
            copy_extras(src, dst)
        size = abs(src.transform.a)
    method = 'nearest pixel' if whole else 'average'
    return [{'path': target['path'],
             'what': f'resampled from pixel size {size:g} to {size * k:g} on the same footprint '
                     f'({method}); {old_width}x{old_height} becomes {width}x{height}',
             'content_sha256': content_sha256(dest / target['path']),
             'check_calls': [check_call('pixel_size_doubled', target['path'])]}]


def _eastern_half(gdf):
    """True for the features whose centre lies east of the middle of the layer's extent."""
    ok = ~gdf.geometry.isna() & ~gdf.geometry.is_empty
    west, _, east, _ = gdf[ok].total_bounds
    with warnings.catch_warnings():
        # centroids in a geographic system: a split, not a measure
        warnings.simplefilter('ignore')
        return (ok & (gdf.geometry.centroid.x >= (west + east) / 2)).fillna(False)


def fit_layer_partial(rec):
    """Flaw F1b on GeoAgentBench. Fits where the task has two or more spatial layers and the
    recorded chain reads a vector layer of at least MIN_FEATURES features with features on both
    sides of the middle of its extent. The target is the first such layer."""
    layers = _gab_layers(rec)
    if layers is None:
        return None, 'the kind is defined on GeoAgentBench layers'
    spatial, vectors, _ = layers
    if len(spatial) < KIND['layer_partial']['spatial_layers_at_least']:
        return None, 'fewer than two spatial layers: nothing shows that a layer is incomplete'
    for v in vectors:
        if Path(v['path']).suffix.lower() not in DRIVER:
            continue
        gdf, _ = _read_vector(v['path'])
        if gdf is None:
            continue
        gdf = gdf[~gdf.geometry.isna() & ~gdf.geometry.is_empty]
        if len(gdf) < MIN_FEATURES:
            continue
        keep = _eastern_half(gdf)
        if 0 < int(keep.sum()) < len(gdf):
            return ({'path': v['path'], 'features': len(gdf), 'kept': int(keep.sum()),
                     'skip': _vector_skip(v['path'])},
                    f'{v["path"]} has {len(gdf)} features and is read by the chain with '
                    f'{len(spatial) - 1} other layer(s)')
    return None, (f'no vector layer with {MIN_FEATURES} or more features is read by the recorded '
                  f'chain')


def make_layer_partial(rec, target, dest):
    """Write the layer with only the features of its eastern half."""
    gdf, _ = _read_vector(target['path'])
    out = gdf[_eastern_half(gdf)]
    _write_vector(out, dest / target['path'])
    return [{'path': target['path'],
             'what': f'{len(gdf) - len(out)} of {len(gdf)} features removed: those in the western '
                     f'half of the layer\'s extent',
             'content_sha256': hashlib.sha256(out.geometry.to_wkt().str.cat().encode()).hexdigest(),
             'check_calls': [check_call('layer_partial', target['path'])]}]
