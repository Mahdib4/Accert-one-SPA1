#!/usr/bin/env python3
"""Dubai Circuit DEM processor: local bare-earth heights in metres from AWS Terrarium z15.

Writes SourceData/DubaiCircuit/build/dem_local.npz: x0, z0, step, height[z, x], dsm[z, x].
"""
import glob
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dubai_geo import BUILD, DATUM_LIFT, DEM_NEAR, projection_for  # noqa: E402

ZOOM = 15
STEP = 2.0
OPEN_RADIUS = 17.0
BLUR = 6.0
# Strictly inside AREA_BBOX (24.4540..24.4900, 54.5900..54.6220) relative to origin (24.4699850, 54.6055750)
X_RANGE = (-1500.0, 1580.0)
Z_RANGE = (-1680.0, 2120.0)


def mosaic(folder, zoom):
    tiles = {}
    for f in glob.glob(str(folder / f't{zoom}_*.png')):
        z, x, y = map(int, re.findall(r't(\d+)_(\d+)_(\d+)', Path(f).name)[0])
        a = np.asarray(Image.open(f).convert('RGB'), np.float64)
        tiles[(x, y)] = a[..., 0] * 256.0 + a[..., 1] + a[..., 2] / 256.0 - 32768.0
    if not tiles:
        raise SystemExit(f'No z{zoom} terrarium tiles found in {folder}')
    xs = sorted({k[0] for k in tiles})
    ys = sorted({k[1] for k in tiles})
    M = np.full(((ys[-1] - ys[0] + 1) * 256, (xs[-1] - xs[0] + 1) * 256), np.nan)
    for (x, y), a in tiles.items():
        M[(y - ys[0]) * 256:(y - ys[0] + 1) * 256, (x - xs[0]) * 256:(x - xs[0] + 1) * 256] = a
    return M, xs[0], ys[0]


def main():
    M, tx0, ty0 = mosaic(DEM_NEAR, ZOOM)
    proj = projection_for()
    xs = np.arange(X_RANGE[0], X_RANGE[1] + STEP, STEP)
    zs = np.arange(Z_RANGE[0], Z_RANGE[1] + STEP, STEP)
    cx, cz = xs[::25], zs[::25]
    clat = np.zeros((len(cz), len(cx)))
    clon = np.zeros((len(cz), len(cx)))
    for j, z in enumerate(cz):
        for i, x in enumerate(cx):
            clat[j, i], clon[j, i] = proj.latlon(x, z)
    gx, gz = np.meshgrid(xs, zs)
    pts = np.stack([gz.ravel(), gx.ravel()], -1)
    lat = RegularGridInterpolator((cz, cx), clat, bounds_error=False, fill_value=None)(pts).reshape(gx.shape)
    lon = RegularGridInterpolator((cz, cx), clon, bounds_error=False, fill_value=None)(pts).reshape(gx.shape)
    n = 2 ** ZOOM
    px = ((lon + 180.0) / 360.0 * n - tx0) * 256.0 - 0.5
    py = ((1.0 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2.0 * n - ty0) * 256.0 - 0.5
    H, W = M.shape
    inside = (px >= 0) & (px <= W - 1.001) & (py >= 0) & (py <= H - 1.001)
    if not inside.all():
        raise SystemExit(f'terrain tiles do not cover local extent ({int((~inside).sum())} cells outside)')
    ix, iy = px.astype(int), py.astype(int)
    fx, fy = px - ix, py - iy
    raw_dsm = (M[iy, ix] * (1.0 - fx) * (1.0 - fy) + M[iy, ix + 1] * fx * (1.0 - fy) +
               M[iy + 1, ix] * (1.0 - fx) * fy + M[iy + 1, ix + 1] * fx * fy)

    # Raw Terrarium around Yas Island marina predates reclamation; clamp reclaimed ground cleanly >= 2.8 m.
    # Exact land vs sea boundaries come from OSM coastline + Yas Marina polygons in dubai_city.py.
    sea = raw_dsm < 0.3
    work = np.where(sea, 2.8, np.maximum(raw_dsm + DATUM_LIFT, 2.8))
    r = int(round(OPEN_RADIUS / STEP))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = (xx ** 2 + yy ** 2) <= r * r
    opened = ndimage.grey_opening(work, footprint=disc)
    ground = ndimage.gaussian_filter(opened, BLUR / STEP)
    ground = np.minimum(ground, ndimage.gaussian_filter(work, 2.0 / STEP))
    height = np.clip(ground, 2.8, 22.0)

    BUILD.mkdir(parents=True, exist_ok=True)
    tmp = BUILD / 'dem_local.tmp.npz'
    np.savez_compressed(tmp, x0=xs[0], z0=zs[0], step=STEP,
                        height=height.astype(np.float32), dsm=(raw_dsm + DATUM_LIFT).astype(np.float32))
    tmp.replace(BUILD / 'dem_local.npz')
    land = ~sea
    print('local grid', height.shape, 'x %.0f..%.0f z %.0f..%.0f' % (xs[0], xs[-1], zs[0], zs[-1]),
          'land min %.1f max %.1f' % (np.nanmin(height), np.nanmax(height)),
          'sea cells', int(sea.sum()), flush=True)


if __name__ == '__main__':
    main()
