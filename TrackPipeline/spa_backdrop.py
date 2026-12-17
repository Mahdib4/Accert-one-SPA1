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
R_VALLEY = 11500.0
GRID_STEP = 220.0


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

    xs_in = np.arange(xmin - 2400.0, xmax + 2400.0 + 1.0, 140.0)
    zs_in = np.arange(zmin - 2400.0, zmax + 2400.0 + 1.0, 140.0)
    xs_out = np.arange(CENTRE[0] - R_VALLEY, CENTRE[0] + R_VALLEY + GRID_STEP * 0.5, GRID_STEP)
    zs_out = np.arange(CENTRE[1] - R_VALLEY, CENTRE[1] + R_VALLEY + GRID_STEP * 0.5, GRID_STEP)
    xs = np.unique(np.sort(np.concatenate([xs_out, xs_in, [xmin, xmax]])))
    zs = np.unique(np.sort(np.concatenate([zs_out, zs_in, [zmin, zmax]])))

    def refine(arr, lo_in, hi_in):
        out = [arr[0]]
        for a, b in zip(arr[:-1], arr[1:]):
            mid = 0.5 * (a + b)
            step = 140.0 if (lo_in <= mid <= hi_in) else 220.0
            n_sub = max(1, int(math.ceil((b - a) / step)))
            out.extend(np.linspace(a, b, n_sub + 1)[1:])
        return np.array(out)

    xs = refine(xs, xmin - 2400.0, xmax + 2400.0)
    zs = refine(zs, zmin - 2400.0, zmax + 2400.0)
    gx, gz = np.meshgrid(xs, zs, indexing='ij')
    Y_far = sample_far(gx.ravel(), gz.ravel()).reshape(gx.shape)

    # Signed outside distance from SCENE rectangle -> 0 m seam + smooth valley transition + sculpted Ardennes ridges
    dx_sc = np.maximum(0.0, np.maximum(xmin - gx, gx - xmax))
    dz_sc = np.maximum(0.0, np.maximum(zmin - gz, gz - zmax))
    d_scene = np.hypot(dx_sc, dz_sc)
    edge_blend = np.clip(d_scene / 380.0, 0.0, 1.0)
    edge_blend = edge_blend * edge_blend * (3.0 - 2.0 * edge_blend)

    Y_near = city.terrain_height(gx, gz)
    near_band = d_scene < 420.0
    Y = Y_far.copy()
    if near_band.any():
        Y[near_band] = Y_near[near_band] * (1.0 - edge_blend[near_band]) + Y_far[near_band] * edge_blend[near_band]

    on_edge = (np.abs(gx - xmin) < 2.0) | (np.abs(gx - xmax) < 2.0) | (np.abs(gz - zmin) < 2.0) | (np.abs(gz - zmax) < 2.0)
    if on_edge.any():
        Y[on_edge] = city.terrain_height(gx[on_edge], gz[on_edge])

    ridge_t = np.clip((d_scene - 380.0) / 1400.0, 0.0, 1.0)
    ridge_t = ridge_t * ridge_t * (3.0 - 2.0 * ridge_t)
    undul = 0.5 + 0.5 * np.sin(gx / 950.0 + 0.7) * np.cos(gz / 1050.0 - 0.4)
    Y = np.clip(Y + (0.58 * np.maximum(Y - 38.0, 0.0) + 38.0 * undul) * ridge_t, 2.0, 360.0)

    nx, nz = gx.shape
    hx = np.gradient(Y, axis=0) / np.maximum(np.gradient(xs)[:, None], 1.0)
    hz = np.gradient(Y, axis=1) / np.maximum(np.gradient(zs)[None, :], 1.0)
    N = np.stack([-hx, np.ones_like(Y), -hz], -1)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)

    # Seamless SCENE perimeter green -> deep Ardennes evergreen slopes -> misty blue-slate mountain ridges
    h_norm = np.clip((Y - 36.0) / 190.0, 0.0, 1.0)
    c_edge = np.array([0.86, 0.98, 0.78])
    c_spruce = np.array([0.68, 0.84, 0.62])
    c_ridge = np.array([0.58, 0.72, 0.82])
    w_mid = np.clip(h_norm * 1.35, 0.0, 1.0)[..., None]
    w_hi = np.clip((h_norm - 0.52) / 0.48, 0.0, 1.0)[..., None]
    C = c_edge * (1.0 - w_mid) + c_spruce * w_mid
    C = C * (1.0 - w_hi * 0.65) + c_ridge * (w_hi * 0.65)
    edge_col_t = np.clip(d_scene / 550.0, 0.0, 1.0)
    edge_col_t = (edge_col_t * edge_col_t * (3.0 - 2.0 * edge_col_t))[..., None]
    C = c_edge * (1.0 - edge_col_t) + C * edge_col_t

    sun_dir = np.array([-0.55, 0.55, 0.62])
    sun_dir /= np.linalg.norm(sun_dir)
    aspect = np.clip(np.sum(N * sun_dir, axis=-1), -1.0, 1.0)
    C *= (0.90 + 0.12 * aspect)[..., None]
    far_haze = np.clip((np.hypot(gx - CENTRE[0], gz - CENTRE[1]) - 5500.0) / 5500.0, 0.0, 1.0)[..., None]
    C = np.clip(C * (1.0 - 0.30 * far_haze) + np.array([0.66, 0.78, 0.88]) * (0.30 * far_haze), 0.35, 1.20)
    C_rgba = np.concatenate([C, np.ones((*Y.shape, 1), float)], axis=-1)

    cx = 0.25 * (gx[:-1, :-1] + gx[1:, :-1] + gx[1:, 1:] + gx[:-1, 1:])
    cz = 0.25 * (gz[:-1, :-1] + gz[1:, :-1] + gz[1:, 1:] + gz[:-1, 1:])
    in_scene = (cx > xmin + 0.5) & (cx < xmax - 0.5) & (cz > zmin + 0.5) & (cz < zmax - 0.5)
    in_disc = ((cx - CENTRE[0]) ** 2 + (cz - CENTRE[1]) ** 2) <= (R_VALLEY ** 2)

    ter_pos, ter_nrm, ter_uv, ter_col, ter_idx = [], [], [], [], []
    for i in range(nx - 1):
        for j in range(nz - 1):
            if in_scene[i, j] or not in_disc[i, j]:
                continue
            pts = [
                (gx[i, j], Y[i, j], gz[i, j], N[i, j], C_rgba[i, j]),
                (gx[i + 1, j], Y[i + 1, j], gz[i + 1, j], N[i + 1, j], C_rgba[i + 1, j]),
                (gx[i + 1, j + 1], Y[i + 1, j + 1], gz[i + 1, j + 1], N[i + 1, j + 1], C_rgba[i + 1, j + 1]),
                (gx[i, j + 1], Y[i, j + 1], gz[i, j + 1], N[i, j + 1], C_rgba[i, j + 1]),
            ]
            base = len(ter_pos)
            for px, py, pz, pn, pc in pts:
                ter_pos.append([px, py, pz])
                ter_nrm.append(pn)
                ter_uv.append([px / 65.0, pz / 65.0])
                ter_col.append(pc)
            ter_idx.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])

    if ter_pos:
        bucket.add('Spa_BackdropTerrain', ter_pos, ter_nrm, ter_uv, ter_idx,
                   center=np.array([CENTRE[0], 45.0, CENTRE[1]]), col=np.array(ter_col, float))

    stats = {'backdrop_tris': int(bucket.triangle_count())}
    log('backdrop built:', stats)
    return bucket, stats
