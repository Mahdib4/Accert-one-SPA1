"""Spa-Francorchamps Circuit (SpaCircuit, Belgium) distant Ardennes mountain valley backdrop.

Stitched cleanly (0 m vertical seam) to the near SCENE perimeter via city.terrain_height(),
extending 8.2 km across Terrarium z12 elevation tiles on a <= 260 m grid (max edge < 400 m).
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spa_city import SCENE  # noqa: E402
from spa_dem import mosaic  # noqa: E402
from spa_geo import DEM_FAR, ELEV_OFFSET  # noqa: E402
from monaco_mesh_oct10 import Bucket  # noqa: E402

CENTRE = (240.0, -680.0)
R_VALLEY = 8000.0
GRID_STEP = 260.0


def build_backdrop(city, proj, log=print):
    bucket = Bucket(tile=1400.0)
    M, tx0, ty0 = mosaic(DEM_FAR, 12)
    xmin, zmin, xmax, zmax = SCENE

    n_z = 2 ** 12
    H, W = M.shape

    def sample_far(x_arr, z_arr):
        out = np.full(len(x_arr), 45.0)
        for idx, (x, z) in enumerate(zip(x_arr, z_arr)):
            lat, lon = proj.latlon(float(x), float(z))
            px = ((lon + 180.0) / 360.0 * n_z - tx0) * 256.0 - 0.5
            py = ((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n_z - ty0) * 256.0 - 0.5
            if 0 <= px <= W - 1.001 and 0 <= py <= H - 1.001:
                ix, iy = int(px), int(py)
                fx, fy = px - ix, py - iy
                asl = (M[iy, ix] * (1 - fx) * (1 - fy) + M[iy, ix + 1] * fx * (1 - fy) +
                       M[iy + 1, ix] * (1 - fx) * fy + M[iy + 1, ix + 1] * fx * fy)
                out[idx] = asl - ELEV_OFFSET
        return np.clip(out, 2.0, 240.0)

    xs = np.arange(CENTRE[0] - R_VALLEY, CENTRE[0] + R_VALLEY + GRID_STEP * 0.5, GRID_STEP)
    zs = np.arange(CENTRE[1] - R_VALLEY, CENTRE[1] + R_VALLEY + GRID_STEP * 0.5, GRID_STEP)
    xs = np.unique(np.sort(np.concatenate([xs, [xmin, xmax]])))
    zs = np.unique(np.sort(np.concatenate([zs, [zmin, zmax]])))

    def refine(arr):
        out = [arr[0]]
        for a, b in zip(arr[:-1], arr[1:]):
            n_sub = max(1, int(math.ceil((b - a) / 260.0)))
            out.extend(np.linspace(a, b, n_sub + 1)[1:])
        return np.array(out)

    xs = refine(xs)
    zs = refine(zs)
    gx, gz = np.meshgrid(xs, zs, indexing='ij')
    Y = sample_far(gx.ravel(), gz.ravel()).reshape(gx.shape)

    # Smoothly stitch SCENE boundary ring directly to near terrain_height() -> 0 m cliff seams!
    on_edge = (np.abs(gx - xmin) < 2.0) | (np.abs(gx - xmax) < 2.0) | (np.abs(gz - zmin) < 2.0) | (np.abs(gz - zmax) < 2.0)
    if on_edge.any():
        Y[on_edge] = city.terrain_height(gx[on_edge], gz[on_edge])

    nx, nz = gx.shape
    # Compute smooth finite-difference normals for Ardennes ridges
    hx = np.gradient(Y, axis=0) / np.maximum(np.gradient(xs)[:, None], 1.0)
    hz = np.gradient(Y, axis=1) / np.maximum(np.gradient(zs)[None, :], 1.0)
    N = np.stack([-hx, np.ones_like(Y), -hz], -1)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)

    cx = 0.25 * (gx[:-1, :-1] + gx[1:, :-1] + gx[1:, 1:] + gx[:-1, 1:])
    cz = 0.25 * (gz[:-1, :-1] + gz[1:, :-1] + gz[1:, 1:] + gz[:-1, 1:])
    in_scene = (cx > xmin + 0.5) & (cx < xmax - 0.5) & (cz > zmin + 0.5) & (cz < zmax - 0.5)
    in_disc = ((cx - CENTRE[0]) ** 2 + (cz - CENTRE[1]) ** 2) <= (R_VALLEY ** 2)

    ter_pos, ter_nrm, ter_uv, ter_idx = [], [], [], []
    for i in range(nx - 1):
        for j in range(nz - 1):
            if in_scene[i, j] or not in_disc[i, j]:
                continue
            pts = [
                (gx[i, j], Y[i, j], gz[i, j], N[i, j]),
                (gx[i + 1, j], Y[i + 1, j], gz[i + 1, j], N[i + 1, j]),
                (gx[i + 1, j + 1], Y[i + 1, j + 1], gz[i + 1, j + 1], N[i + 1, j + 1]),
                (gx[i, j + 1], Y[i, j + 1], gz[i, j + 1], N[i, j + 1]),
            ]
            base = len(ter_pos)
            for px, py, pz, pn in pts:
                ter_pos.append([px, py, pz])
                ter_nrm.append(pn)
                ter_uv.append([px / 65.0, pz / 65.0])
            ter_idx.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])

    if ter_pos:
        bucket.add('Spa_BackdropTerrain', ter_pos, ter_nrm, ter_uv, ter_idx,
                   center=np.array([CENTRE[0], 45.0, CENTRE[1]]))

    stats = {'backdrop_tris': int(bucket.triangle_count())}
    log('backdrop built:', stats)
    return bucket, stats
