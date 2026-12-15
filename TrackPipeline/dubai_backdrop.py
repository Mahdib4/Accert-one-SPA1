"""Dubai Circuit (Abu Dhabi / Yas Marina GP) distant Arabian Gulf & desert island backdrop.

Stitched cleanly (0 m vertical step) to the near SCENE perimeter from Terrarium z12 elevation tiles,
chunked on a <= 350 m grid so zero triangle edges exceed 400 m.
"""
import math
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Point, box as sbox

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dubai_city import SCENE  # noqa: E402
from dubai_dem import mosaic  # noqa: E402
from dubai_geo import DATUM_LIFT, DEM_FAR  # noqa: E402
from monaco_mesh_oct10 import Bucket, polygon_flat  # noqa: E402

CENTRE = (40.0, 220.0)
R_SEA = 8200.0
GRID_STEP = 260.0


def build_backdrop(city, proj, log=print):
    bucket = Bucket(tile=1400.0)
    M, tx0, ty0 = mosaic(DEM_FAR, 12)
    xmin, zmin, xmax, zmax = SCENE

    n_z = 2 ** 12
    H, W = M.shape

    def sample_far(x_arr, z_arr):
        out = np.full(len(x_arr), -2.0)
        for idx, (x, z) in enumerate(zip(x_arr, z_arr)):
            lat, lon = proj.latlon(float(x), float(z))
            px = ((lon + 180.0) / 360.0 * n_z - tx0) * 256.0 - 0.5
            py = ((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n_z - ty0) * 256.0 - 0.5
            if 0 <= px <= W - 1.001 and 0 <= py <= H - 1.001:
                ix, iy = int(px), int(py)
                fx, fy = px - ix, py - iy
                out[idx] = (M[iy, ix] * (1 - fx) * (1 - fy) + M[iy, ix + 1] * fx * (1 - fy) +
                            M[iy + 1, ix] * (1 - fx) * fy + M[iy + 1, ix + 1] * fx * fy)
        return out

    # Build uniform GRID_STEP x GRID_STEP quad mesh outside SCENE up to R_SEA, keeping edges <= 350 m
    xs = np.arange(CENTRE[0] - R_SEA, CENTRE[0] + R_SEA + GRID_STEP * 0.5, GRID_STEP)
    zs = np.arange(CENTRE[1] - R_SEA, CENTRE[1] + R_SEA + GRID_STEP * 0.5, GRID_STEP)
    # Snap grid lines onto SCENE boundary so inner perimeter stitches seamlessly
    xs = np.unique(np.sort(np.concatenate([xs, [xmin, xmax]])))
    zs = np.unique(np.sort(np.concatenate([zs, [zmin, zmax]])))
    # Subdivide any interval > 260 m (diagonal <= 368 m < 400 m)
    def refine(arr):
        out = [arr[0]]
        for a, b in zip(arr[:-1], arr[1:]):
            n_sub = max(1, int(math.ceil((b - a) / 260.0)))
            out.extend(np.linspace(a, b, n_sub + 1)[1:])
        return np.array(out)
    xs = refine(xs)
    zs = refine(zs)

    gx, gz = np.meshgrid(xs, zs, indexing='ij')
    raw_h = sample_far(gx.ravel(), gz.ravel()).reshape(gx.shape)
    land_mask = raw_h >= 0.4
    Y = np.where(land_mask, np.clip(raw_h + DATUM_LIFT, 2.2, 36.0), 0.0)
    # Stitch SCENE edge height cleanly
    on_edge = (np.abs(gx - xmin) < 1.0) | (np.abs(gx - xmax) < 1.0) | (np.abs(gz - zmin) < 1.0) | (np.abs(gz - zmax) < 1.0)
    Y = np.where(on_edge & land_mask, 2.5, Y)

    nx, nz = gx.shape
    cx = 0.25 * (gx[:-1, :-1] + gx[1:, :-1] + gx[1:, 1:] + gx[:-1, 1:])
    cz = 0.25 * (gz[:-1, :-1] + gz[1:, :-1] + gz[1:, 1:] + gz[:-1, 1:])
    in_scene = (cx > xmin + 0.5) & (cx < xmax - 0.5) & (cz > zmin + 0.5) & (cz < zmax - 0.5)
    in_disc = ((cx - CENTRE[0]) ** 2 + (cz - CENTRE[1]) ** 2) <= (R_SEA ** 2)

    sea_pos, sea_nrm, sea_uv, sea_idx = [], [], [], []
    ter_pos, ter_nrm, ter_uv, ter_idx = [], [], [], []
    for i in range(nx - 1):
        for j in range(nz - 1):
            if in_scene[i, j] or not in_disc[i, j]:
                continue
            pts = [
                (gx[i, j], Y[i, j], gz[i, j]),
                (gx[i + 1, j], Y[i + 1, j], gz[i + 1, j]),
                (gx[i + 1, j + 1], Y[i + 1, j + 1], gz[i + 1, j + 1]),
                (gx[i, j + 1], Y[i, j + 1], gz[i, j + 1]),
            ]
            is_land = any(p[1] > 0.2 for p in pts)
            if is_land:
                base = len(ter_pos)
                for px, py, pz in pts:
                    ter_pos.append([px, py, pz])
                    ter_nrm.append([0.0, 1.0, 0.0])
                    ter_uv.append([px / 60.0, pz / 60.0])
                ter_idx.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
            else:
                base = len(sea_pos)
                for px, _, pz in pts:
                    sea_pos.append([px, 0.0, pz])
                    sea_nrm.append([0.0, 1.0, 0.0])
                    sea_uv.append([px / 24.0, pz / 24.0])
                sea_idx.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])

    if ter_pos:
        bucket.add('Dubai_BackdropTerrain', ter_pos, ter_nrm, ter_uv, ter_idx, center=np.array([CENTRE[0], 0.0, CENTRE[1]]))
    if sea_pos:
        bucket.add('Dubai_Sea', sea_pos, sea_nrm, sea_uv, sea_idx, center=np.array([CENTRE[0], 0.0, CENTRE[1]]))

    stats = {'backdrop_tris': int(bucket.triangle_count())}
    log('backdrop built:', stats)
    return bucket, stats
