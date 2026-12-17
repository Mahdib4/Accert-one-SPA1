"""Suzuka Circuit (SuzukaCircuit, Japan) trackside geometry:

  - Continuous Suzuka_Asphalt (ROAD_COLS=4) with positive banking in Dunlop, Hairpin, Spoon, 130R
  - 14 mm beveled Japanese Red-White Suzuka_Kerb on all 18 corners (clamped against inner-corner folding)
  - Flush dark tarmac Suzuka_RunOff + signature Japanese green astroturf strips (Suzuka_RunOffStripe)
  - Authentic light-tan raked Suzuka_Gravel beds in outside runoff traps
  - Figure-8 Overpass Concrete Box-Girder Deck (+0.85 m soffit, side fascia, deck-flush parapets, 4 abutment piers)
    + Underpass Tunnel Concrete Retaining Walls keeping >= 7.5 m vertical clearance!
  - Triple-beam Suzuka_Armco + steel I-posts, Suzuka_ConcreteBarrier, -1.2 m barrier foundation skirts,
    Suzuka_Tyres walls, cranked catchfences, upright single-sided Suzuka_Banner + steel backing
  - Start/Finish checkered strip + 20 starting grid slots + 2 DRS lines (Main & West Straight) + braking skids
"""
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy.ndimage import maximum_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
import suzuka_pit as pit  # noqa: E402
from suzuka_track import FENCE_TOP, KERB_W, STEP, gauss_circ  # noqa: E402
from monaco_mesh_oct10 import box, grid_surface, ribbon  # noqa: E402

ROAD_COLS = 4
BANNER_ROWS = 8
BANNER_LEN = 6.0
WALL_H = 1.0
WALL_T = 0.52
BANNER_CLEAR = 9.0
POLE_BEHIND_LINE = 6.0
GRID_HALF = 2.3


def banner_mask(track):
    k = np.abs(gauss_circ(track.kappa, 3.0)) > 1.0 / 48.0
    near = gauss_circ(k.astype(float), BANNER_CLEAR / STEP) > 1e-3
    return ~near


def surface_normals(track, idx):
    g = (np.roll(track.y, -1) - np.roll(track.y, 1))[idx] / (2 * STEP)
    f = track.fwd[idx]
    l = track.left[idx]
    b = track.bank[idx]
    sb = np.sin(b)
    cb = np.cos(b)
    n = np.stack([
        -g * f[:, 0] + sb * l[:, 0],
        cb,
        -g * f[:, 1] + sb * l[:, 1],
    ], -1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def linear_runs(mask):
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))


def ribbon_vertical(bucket, material, base, height, normal, u, v_bottom, v_top):
    base = np.asarray(base, float)
    top = base + [0, height, 0]
    n = len(base)
    for a in range(0, n - 1, 120):
        b = min(n, a + 121)
        k = b - a
        pos = np.concatenate([base[a:b], top[a:b]])
        nrm = np.concatenate([np.broadcast_to(normal, base.shape)[a:b]] * 2)
        uv = np.concatenate([np.stack([u[a:b], np.full(k, v_bottom)], -1),
                             np.stack([u[a:b], np.full(k, v_top)], -1)])
        i = np.arange(k - 1)
        idx = np.concatenate([np.stack([i, i + 1, k + i], -1), np.stack([i + 1, k + i + 1, k + i], -1)])
        bucket.add(material, pos, nrm, uv, idx)


def ribbon_vertical_vary(bucket, material, base, top, normal, u, v_bottom=1.0, v_top=0.0):
    base = np.asarray(base, float)
    top = np.asarray(top, float)
    n = len(base)
    for a in range(0, n - 1, 120):
        b = min(n, a + 121)
        k = b - a
        pos = np.concatenate([base[a:b], top[a:b]])
        nrm = np.concatenate([np.broadcast_to(normal, base.shape)[a:b]] * 2)
        uv = np.concatenate([np.stack([u[a:b], np.full(k, v_bottom)], -1),
                             np.stack([u[a:b], np.full(k, v_top)], -1)])
        i = np.arange(k - 1)
        idx = np.concatenate([np.stack([i, i + 1, k + i], -1), np.stack([i + 1, k + i + 1, k + i], -1)])
        bucket.add(material, pos, nrm, uv, idx)


def ribbon_planar(bucket, material, A, B, N, tile, chunk=120):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    n = len(A)
    Nn = np.broadcast_to(np.asarray(N, float), A.shape) if np.asarray(N).shape[0] != n else np.asarray(N, float)
    for a in range(0, n - 1, chunk):
        b = min(n, a + chunk + 1)
        k = b - a
        pos = np.concatenate([A[a:b], B[a:b]])
        nrm = np.concatenate([Nn[a:b], Nn[a:b]])
        uv = np.stack([pos[:, 0] / tile, pos[:, 2] / tile], -1)
        i = np.arange(k - 1)
        idx = np.concatenate([np.stack([i, i + 1, k + i], -1), np.stack([i + 1, k + i + 1, k + i], -1)])
        bucket.add(material, pos, nrm, uv, idx)


def _add_grid_and_skids(track, bucket):
    """Paint 20 F1 Starting Grid slots, 2 DRS lines (Main & West Straight), and braking rubber skids."""
    n = track.n
    start = (track.length2d - POLE_BEHIND_LINE) % track.length2d
    for slot in range(20):
        s_pos = (start - slot * 8.0) % track.length2d
        i = int(round(s_pos)) % n
        f = np.array([track.fwd[i, 0], 0.0, track.fwd[i, 1]])
        l = np.array([track.left[i, 0], 0.0, track.left[i, 1]])
        r = -l
        lat_side = -GRID_HALF if (slot % 2 == 0) else GRID_HALF
        c = np.array([track.xz[i, 0] + l[0] * lat_side, track.y[i] + 0.009, track.xz[i, 1] + l[2] * lat_side])
        p_rl = c - f * 2.1 - r * 1.15
        p_rr = c - f * 2.1 + r * 1.15
        p_fr = c + f * 2.1 + r * 1.15
        p_fl = c + f * 2.1 - r * 1.15
        u0, u1 = (0.5, 1.0) if slot == 0 else (0.0, 0.5)
        bucket.add('Suzuka_PropGridMarks', [p_rl, p_rr, p_fr, p_fl], [[0, 1, 0]] * 4,
                   [(u0, 0.5), (u0, 0.0), (u1, 0.0), (u1, 0.5)], [(0, 1, 2), (0, 2, 3)])

    # 2 Official DRS Activation Lines (Main Straight & West Straight before Overpass/130R)
    for s_drs in (45, 4250):
        i = s_drs % n
        f = np.array([track.fwd[i, 0], 0.0, track.fwd[i, 1]])
        l = np.array([track.left[i, 0], 0.0, track.left[i, 1]])
        hw = track.width[i] * 0.5 - 0.35
        c = np.array([track.xz[i, 0], track.y[i] + 0.008, track.xz[i, 1]])
        corners = [c - l * hw - f * 0.22, c + l * hw - f * 0.22, c + l * hw + f * 0.22, c - l * hw + f * 0.22]
        bucket.add('Suzuka_PropGridMarks', corners, [[0, 1, 0]] * 4,
                   [(0.5, 1.0), (1.0, 1.0), (1.0, 0.5), (0.5, 0.5)], [(0, 1, 2), (0, 2, 3)])

    # Heavy braking rubber skids into T1, Degner 1, Hairpin, Spoon, 130R exit, Casio Chicane
    for s_apex, entry_side in [(495, +1.0), (2072, +1.0), (2716, -1.0), (3605, -1.0), (4785, -1.0), (5181, +1.0)]:
        pts_a, pts_b = [], []
        for ds in range(-72, -10, 4):
            i = (s_apex + ds) % n
            lat_c = entry_side * (track.width[i] * 0.24)
            r = -track.left[i]
            y_s = track.y[i] - lat_c * math.sin(track.bank[i]) + 0.007
            cx, cz = track.xz[i, 0] + track.left[i, 0] * lat_c, track.xz[i, 1] + track.left[i, 1] * lat_c
            pts_a.append([cx - r[0] * 1.45, y_s, cz - r[1] * 1.45])
            pts_b.append([cx + r[0] * 1.45, y_s, cz + r[1] * 1.45])
        A = np.asarray(pts_a, float)
        B = np.asarray(pts_b, float)
        k = len(A)
        u_arr = np.linspace(0.0, 0.5, k)
        pos = np.concatenate([A, B])
        nrm = np.broadcast_to(np.array([0.0, 1.0, 0.0]), pos.shape)
        uv = np.concatenate([np.stack([u_arr, np.full(k, 1.0)], -1), np.stack([u_arr, np.full(k, 0.5)], -1)])
        idx_s = np.arange(k - 1)
        idx = np.concatenate([np.stack([idx_s, idx_s + 1, k + idx_s], -1), np.stack([idx_s + 1, k + idx_s + 1, k + idx_s], -1)])
        bucket.add('Suzuka_PropGridMarks', pos, nrm, uv, idx)


def _build_figure8_structure(track, bucket, city):
    """Build Figure-8 Overpass Concrete Box-Girder Deck, Soffit, Abutment Piers, & Underpass Retaining Walls."""
    n = track.n
    br_ext = maximum_filter1d(track.bridge.astype(float), size=5, mode='wrap') > 0.5
    deck_thick = 0.85

    # 1. Overpass Concrete Box-Girder Deck (soffit, side fascia, approach end caps)
    for a, b in track.runs(br_ext):
        kk = track.adaptive(np.arange(a, b + 2), max_step=2.5)
        idx = kk % n
        hw_l = track.barrier_left[idx] + WALL_T + 0.06
        hw_r = track.barrier_right[idx] + WALL_T + 0.06
        y_top = track.y[idx] - 0.015
        y_bot = y_top - deck_thick
        L_top = np.stack([track.xz[idx, 0] + track.left[idx, 0] * hw_l, y_top, track.xz[idx, 1] + track.left[idx, 1] * hw_l], -1)
        R_top = np.stack([track.xz[idx, 0] - track.left[idx, 0] * hw_r, y_top, track.xz[idx, 1] - track.left[idx, 1] * hw_r], -1)
        L_bot = L_top - [0.0, deck_thick, 0.0]
        R_bot = R_top - [0.0, deck_thick, 0.0]
        seglen = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(track.xz[idx], axis=0), axis=1))])
        u_seg = seglen / 4.0

        # Downward-facing underside bridge soffit (headroom ceiling above underpass)
        ribbon(bucket, 'Suzuka_Concrete', L_bot, R_bot, [0, -1, 0], [0, -1, 0], 0.0, 2.5, u_seg)
        # Outer deck shoulder extensions beyond barrier inner face
        ribbon(bucket, 'Suzuka_Concrete', L_top, R_top, [0, 1, 0], [0, 1, 0], 0.0, 2.5, u_seg)
        # Side concrete fascia girders
        n_left = np.stack([track.left[idx, 0], np.zeros(len(idx)), track.left[idx, 1]], -1)
        ribbon_vertical(bucket, 'Suzuka_Concrete', L_bot, deck_thick, n_left, u_seg, 1.0, 0.0)
        ribbon_vertical(bucket, 'Suzuka_Concrete', R_bot, deck_thick, -n_left, u_seg, 1.0, 0.0)

    # Iconic Double-Sided Overpass Bridge Sponsor Fascia Boards over the Underpass (d_o <= 18 m)
    d_o = np.minimum(np.abs(track.s - track.s[track.s_over]), track.length2d - np.abs(track.s - track.s[track.s_over]))
    for a, b in track.runs(d_o <= 18.0):
        idx = track.adaptive(np.arange(a, b + 2), max_step=2.0) % n
        if len(idx) < 2:
            continue
        seglen = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(track.xz[idx], axis=0), axis=1))])
        u_ban = seglen / max(float(seglen[-1]), 1.0)
        n_left = np.stack([track.left[idx, 0], np.zeros(len(idx)), track.left[idx, 1]], -1)
        for side_s, n_face, u_dir, r_row in ((+1.0, n_left, 1.0 - u_ban, 0), (-1.0, -n_left, u_ban, 3)):
            bar_w = (track.barrier_left if side_s > 0 else track.barrier_right)[idx] + WALL_T + 0.14
            B_ban = np.stack([
                track.xz[idx, 0] + track.left[idx, 0] * (side_s * bar_w),
                track.y[idx] - deck_thick + 0.04,
                track.xz[idx, 1] + track.left[idx, 1] * (side_s * bar_w),
            ], -1)
            ribbon_vertical(bucket, 'Suzuka_BridgeBanner', B_ban, 1.12, n_face, u_dir, (r_row + 1) / 4.0, r_row / 4.0)

    # 2. Underpass Concrete Tunnel Retaining Walls + 4 Engineered Abutment Piers straddling underpass
    y_over_deck = float(track.y[track.s_over])
    soffit_ceil = y_over_deck - deck_thick - 0.05
    for a, b in track.runs(track.covered):
        kk = track.adaptive(np.arange(a, b + 2), max_step=2.5)
        idx = kk % n
        seglen = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(track.xz[idx], axis=0), axis=1))])
        u_seg = seglen / 4.0
        for side in (+1, -1):
            bar_w = (track.barrier_left if side > 0 else track.barrier_right)[idx] + 0.55
            toward = np.stack([-track.left[idx, 0] * side, np.zeros(len(idx)), -track.left[idx, 1] * side], -1)
            W_b = np.stack([
                track.xz[idx, 0] + track.left[idx, 0] * (side * bar_w),
                track.y[idx] - 1.2,
                track.xz[idx, 1] + track.left[idx, 1] * (side * bar_w),
            ], -1)
            if city is not None:
                y_ter = city.terrain_height(W_b[:, 0], W_b[:, 2])
                top_h = np.minimum(soffit_ceil, np.maximum(track.y[idx] + 3.2, y_ter + 0.65))
            else:
                top_h = np.minimum(soffit_ceil, track.y[idx] + 3.8)
            W_t = W_b.copy()
            W_t[:, 1] = top_h
            ribbon_vertical_vary(bucket, 'Suzuka_TunnelWall', W_b, W_t, toward, u_seg, 1.0, 0.0)
            W_back = W_t.copy()
            W_back[:, 0] -= toward[:, 0] * 0.65
            W_back[:, 2] -= toward[:, 2] * 0.65
            ribbon(bucket, 'Suzuka_Concrete', W_t, W_back, [0, 1, 0], [0, 1, 0], 0.0, 0.15, u_seg)

    # 4 Solid Concrete Bridge Abutment Piers positioned strictly outside underpass walls supporting overpass deck
    iu = track.s_under
    f_u = np.array([track.fwd[iu, 0], 0.0, track.fwd[iu, 1]])
    l_u = np.array([track.left[iu, 0], 0.0, track.left[iu, 1]])
    yaw_u = math.atan2(f_u[0], f_u[2])
    y_u_base = float(track.y[iu]) - 2.0
    pier_h = max(6.0, (y_over_deck - deck_thick + 0.08) - y_u_base)
    for ds_u in (-6.5, +6.5):
        for side_u in (+1.0, -1.0):
            lat_u = side_u * ((track.barrier_left[iu] if side_u > 0 else track.barrier_right[iu]) + 1.85)
            p_pier = track.xz[iu] + track.left[iu] * lat_u + track.fwd[iu] * ds_u
            box(bucket, 'Suzuka_TunnelWall', (p_pier[0], y_u_base, p_pier[1]), (1.6, pier_h, 3.2),
                yaw=yaw_u, faces='no_bottom')


def build(track, bucket, dem, city=None, boxes=None):
    stats = {}
    n = track.n
    kerb_flags = (track.kerb_left.astype(float), track.kerb_right.astype(float),
                  track.bridge.astype(float), track.covered.astype(float))
    rows_k = track.adaptive(np.arange(n + 1), extra=kerb_flags)
    rows = rows_k % n
    v_road = rows_k * STEP / 8.0
    N = surface_normals(track, rows)

    # --- 1. Main Racing Asphalt ---
    lat_f = np.linspace(0.5, -0.5, ROAD_COLS)
    pts = np.zeros((len(rows), ROAD_COLS, 3))
    for j, f in enumerate(lat_f):
        L = track.width[rows] * f
        pts[:, j, 0] = track.xz[rows, 0] + track.left[rows, 0] * L
        pts[:, j, 2] = track.xz[rows, 1] + track.left[rows, 1] * L
        pts[:, j, 1] = track.y[rows] - L * np.sin(track.bank[rows])
    grid_surface(bucket, 'Suzuka_Asphalt', pts, np.repeat(N[:, None, :], ROAD_COLS, 1),
                 np.linspace(0, 1, ROAD_COLS), v_road, chunk=120)

    # --- 2. Suzuka Red-White Kerbs (14 mm beveled) ---
    _dl = np.roll(track.left, -1, 0) - np.roll(track.left, 1, 0)
    _k_mesh = -np.sum(_dl * track.fwd, axis=1) / (2.0 * STEP)
    _k_in = {s: maximum_filter1d(np.maximum(np.maximum(s * _k_mesh, s * track.kappa), 0.0), size=5, mode='wrap')
             for s in (+1, -1)}
    kw = {+1: KERB_W * np.clip(gauss_circ(track.kerb_left.astype(float), 1.8) * 1.48 - 0.24, 0, 1),
          -1: KERB_W * np.clip(gauss_circ(track.kerb_right.astype(float), 1.8) * 1.48 - 0.24, 0, 1)}
    k_inner, k_outer = {}, {}
    for side in (+1, -1):
        hw = track.width / 2.0
        safe_off = np.where(_k_in[side] > 1e-4, 0.72 / np.maximum(_k_in[side], 1e-4), 1e9)
        k_outer[side] = np.minimum(hw + kw[side], safe_off)
        k_w_eff = np.minimum(kw[side], np.maximum(0.45, k_outer[side] - np.maximum(3.6, hw - 0.85)))
        k_inner[side] = np.minimum(hw, k_outer[side] - k_w_eff)
        kw[side] = np.where(kw[side] > 0.01, k_outer[side] - k_inner[side], 0.0)
    track.kerb_width = kw
    for side in (+1, -1):
        for a, b in track.runs(kw[side] > 0.01):
            kk = track.adaptive(np.arange(a, b + 2), max_step=2.0, ang=2.0, extra=(kw[side],), dwidth=0.1)
            idx = kk % n
            prof = [(0.0, 0.0), (0.20, 0.018), (0.72, 0.042), (1.0, 0.010)]
            rws = np.zeros((len(idx), len(prof), 3))
            base_dy = np.where(k_inner[side][idx] < track.width[idx] / 2.0 - 0.01, 0.002, 0.0)
            for j, (fr, dy) in enumerate(prof):
                off = side * (k_inner[side][idx] + kw[side][idx] * fr)
                rws[:, j, 0] = track.xz[idx, 0] + track.left[idx, 0] * off
                rws[:, j, 2] = track.xz[idx, 1] + track.left[idx, 1] * off
                rws[:, j, 1] = (track.y[idx] - off * np.sin(track.bank[idx]) +
                                base_dy + dy * np.clip(kw[side][idx] / KERB_W, 0, 1))
            nn = surface_normals(track, idx)
            grid_surface(bucket, 'Suzuka_Kerb', rws, np.repeat(nn[:, None, :], len(prof), 1),
                         np.array([0.0, 0.26, 0.74, 1.0]), kk * STEP / 2.0, chunk=80)
    stats['kerb_m'] = float((kw[1] > 0.01).sum() + (kw[-1] > 0.01).sum()) * STEP

    # Raised 65 mm Anti-Cut Sausage Kerbs + Flexible Casio Apex Bollards
    for s0, s1, side in [
        (905, 960, +1), (995, 1045, -1), (1135, 1190, +1),   # S-Curves apexes
        (2235, 2275, +1),                                    # Degner 2 exit
        (5172, 5202, -1), (5222, 5260, +1),                  # Casio Triangle Chicane
    ]:
        idx = track.adaptive(np.arange(s0, s1 + 1), max_step=2.0) % n
        s_prof = [(0.0, 0.0), (0.28, 0.055), (0.72, 0.055), (1.0, 0.0)]
        rws_s = np.zeros((len(idx), len(s_prof), 3))
        off_base = k_inner[side][idx] + np.maximum(0.45, kw[side][idx]) + 0.12
        for j, (fr, dy) in enumerate(s_prof):
            off = side * (off_base + fr * 0.42)
            rws_s[:, j, 0] = track.xz[idx, 0] + track.left[idx, 0] * off
            rws_s[:, j, 2] = track.xz[idx, 1] + track.left[idx, 1] * off
            rws_s[:, j, 1] = track.y[idx] - off * np.sin(track.bank[idx]) + 0.008 + dy
        nn_s = surface_normals(track, idx)
        grid_surface(bucket, 'Suzuka_SausageKerb', rws_s, np.repeat(nn_s[:, None, :], len(s_prof), 1),
                     np.array([0.0, 0.28, 0.72, 1.0]), idx * STEP / 1.5, chunk=60)

    for s_bol, side_b in [(5180, -1), (5188, -1), (5196, -1), (5228, +1), (5236, +1), (5244, +1)]:
        ib = s_bol % n
        off_b = side_b * (k_inner[side_b][ib] + kw[side_b][ib] + 0.52)
        p_bol = track.point(ib, off_b, 0.01)
        box(bucket, 'Suzuka_LmRedAccent', (p_bol[0], p_bol[1], p_bol[2]), (0.14, 0.72, 0.14), yaw=0.0, faces='no_bottom')

    # --- 3. Real Suzuka Grass Verges vs Paved Runoff + Astroturf + Gravel ---
    grav_mask = (city.gravel_u.buffer(0.15)
                 if (city is not None and getattr(city, 'gravel_u', None) is not None and not city.gravel_u.is_empty)
                 else None)
    is_br_row = track.bridge[rows]
    for side in (+1, -1):
        inner_off = side * (k_inner[side][rows] + kw[side][rows])
        bar_off = (track.barrier_left if side > 0 else track.barrier_right)[rows]
        pad_out = np.where(is_br_row, -0.05, 0.85)
        tight = (_k_in[side][rows] * (bar_off + 0.85) > 0.88) & (~is_br_row)
        outer_off = side * np.where(tight, bar_off + 0.42, bar_off + pad_out)
        if side == -1:
            pit_exit_gap = (rows >= 175) & (rows <= 255)
            outer_off = np.where(pit_exit_gap, -(k_inner[side][rows] + kw[side][rows] + 0.6), outer_off)
        is_paved = (track.paved_runoff_left if side > 0 else track.paved_runoff_right)[rows]
        for flag, mat_verge, n_cols in ((True, 'Suzuka_RunOff', 3), (False, 'Suzuka_Grass', 9)):
            cols = []
            for j, f in enumerate(np.linspace(0.0, 1.0, n_cols)):
                off_j = inner_off * (1.0 - f) + outer_off * f
                x_j = track.xz[rows, 0] + track.left[rows, 0] * off_j
                z_j = track.xz[rows, 1] + track.left[rows, 1] * off_j
                y_j = track.y[rows] - off_j * np.sin(track.bank[rows]) - 0.004 * f
                if not flag and j >= 1 and grav_mask is not None:
                    under_g = shapely.contains_xy(grav_mask, x_j, z_j)
                    y_j = np.where(under_g, y_j - 0.12, y_j)
                cols.append(np.stack([x_j, y_j, z_j], -1))
            for ra, rb in linear_runs(is_paved == flag):
                if rb - ra < 1:
                    continue
                ra2 = max(0, ra - 1)
                rb2 = min(len(rows) - 1, rb + 1)
                for j in range(n_cols - 1):
                    ribbon_planar(bucket, mat_verge, cols[j][ra2:rb2 + 1], cols[j + 1][ra2:rb2 + 1], N[ra2:rb2 + 1], 8.0, chunk=120)

    # Signature Suzuka green astroturf strips (outside curbs in T1-T2, S-Curves, Dunlop, Degner, Hairpin, Spoon, 130R, Chicane)
    for s0, s1, side in [
        (460, 710, +1), (875, 1200, +1), (955, 1410, -1), (1500, 1810, -1),
        (2045, 2135, +1), (2215, 2275, +1), (2675, 2775, -1), (3585, 3845, -1),
        (4760, 4950, -1), (5160, 5265, +1),
    ]:
        idx = track.adaptive(np.arange(s0, s1 + 1), max_step=3.0) % n
        bar_s = (track.barrier_left if side > 0 else track.barrier_right)[idx]
        hw_s = k_inner[side][idx] + kw[side][idx]
        ok = ((bar_s - hw_s) >= 2.8) & (~track.bridge[idx]) & (~track.covered[idx])
        for a, b in linear_runs(ok):
            if b - a < 2:
                continue
            ii = idx[a:b + 1]
            lat_in = side * (hw_s[a:b + 1] + 0.12)
            lat_out = side * np.minimum(bar_s[a:b + 1] - 0.65, hw_s[a:b + 1] + 2.2)
            A_s = np.stack([
                track.xz[ii, 0] + track.left[ii, 0] * lat_in,
                track.y[ii] - lat_in * np.sin(track.bank[ii]) + 0.006,
                track.xz[ii, 1] + track.left[ii, 1] * lat_in,
            ], -1)
            B_s = np.stack([
                track.xz[ii, 0] + track.left[ii, 0] * lat_out,
                track.y[ii] - lat_out * np.sin(track.bank[ii]) + 0.005,
                track.xz[ii, 1] + track.left[ii, 1] * lat_out,
            ], -1)
            ribbon_planar(bucket, 'Suzuka_RunOffStripe', A_s, B_s, surface_normals(track, ii), 4.0, chunk=80)

    # Hairpin & Spoon outer gravel fallback pockets (all 18 OSM natural=sand polygons are built cleanly in suzuka_city!)
    for s0, s1, side in [(2665, 2785, -1), (3575, 3855, -1)]:
        idx = track.adaptive(np.arange(s0, s1 + 1), max_step=3.0) % n
        bar_s = (track.barrier_left if side > 0 else track.barrier_right)[idx]
        hw_s = k_inner[side][idx] + kw[side][idx]
        room = bar_s - hw_s
        ok = (room >= 5.0) & (~track.bridge[idx]) & (~track.covered[idx])
        for ra, rb in linear_runs(ok):
            if rb - ra < 2:
                continue
            ii = idx[ra:rb + 1]
            lat_in = side * np.maximum(hw_s[ra:rb + 1] + 2.8, bar_s[ra:rb + 1] - room[ra:rb + 1] * 0.66)
            lat_out = side * (bar_s[ra:rb + 1] - 0.55)
            Ag = np.stack([
                track.xz[ii, 0] + track.left[ii, 0] * lat_in,
                track.y[ii] - lat_in * np.sin(track.bank[ii]) + 0.014,
                track.xz[ii, 1] + track.left[ii, 1] * lat_in,
            ], -1)
            Bg = np.stack([
                track.xz[ii, 0] + track.left[ii, 0] * lat_out,
                track.y[ii] - lat_out * np.sin(track.bank[ii]) + 0.012,
                track.xz[ii, 1] + track.left[ii, 1] * lat_out,
            ], -1)
            ribbon_planar(bucket, 'Suzuka_Gravel', Ag, Bg, surface_normals(track, ii), 6.0, chunk=80)

    # --- 4. Figure-8 Overpass Box-Girder Deck & Underpass Retaining Walls ---
    _build_figure8_structure(track, bucket, city)

    # --- 5. Armco Guardrails + Concrete Barriers + Catchfences + Banners + Tyre Walls ---
    banner_mask_ = banner_mask(track)
    tyre_masks = {+1: track.tyre_left, -1: track.tyre_right}
    stats['tyre_walls'] = len(track.runs(track.tyre_left)) + len(track.runs(track.tyre_right))
    banner_count = 0

    ex_r, bar_r = pit.right_barrier_spec(track)
    ex_l, bar_l = pit.left_barrier_spec(track)
    pit_w_m = pit.pit_wall_mask(track)

    for side in (+1, -1):
        specs = [(ex_r, bar_r), (pit_w_m, track.barrier_right)] if side == -1 else [(ex_l, bar_l)]

        for run_mask, bar in specs:
            for a, b in track.runs(run_mask):
                kk = track.adaptive(np.arange(a, b + 2),
                                    extra=(banner_mask_.astype(float), tyre_masks[side].astype(float),
                                           bar, track.bridge.astype(float)))
                idx = kk % n
                lat = side * bar[idx]
                P = np.stack([
                    track.xz[idx, 0] + track.left[idx, 0] * lat,
                    track.y[idx] - lat * np.sin(track.bank[idx]),
                    track.xz[idx, 1] + track.left[idx, 1] * lat,
                ], -1)
                toward = np.stack([-track.left[idx, 0] * side, np.zeros(len(idx)), -track.left[idx, 1] * side], -1)
                seglen = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, [0, 2]], axis=0), axis=1))])
                u = seglen / 4.0

                is_main_pitwall = (side == -1) & np.all(pit_w_m[idx])
                has_bridge = bool(np.any(track.bridge[idx]))
                use_concrete = (is_main_pitwall or (int(idx[0]) <= 320) or (int(idx[-1]) >= 5150) or
                                bool(np.any(track.covered[idx])) or has_bridge)
                # Keep overpass barrier skirts deck-flush (-0.015 m) so nothing projects into underpass clearance!
                skirt_arr = np.where(track.bridge[idx], 0.015, 1.2)

                if use_concrete:
                    toe = P + toward * 0.11
                    toe_top = P + [0, 0.24, 0]
                    top_f = P + [0, WALL_H, 0]
                    back_bot = P - toward * WALL_T - np.column_stack([np.zeros(len(idx)), skirt_arr, np.zeros(len(idx))])
                    back_top = P - toward * WALL_T + [0, WALL_H, 0]
                    ribbon(bucket, 'Suzuka_ConcreteBarrier', toe, toe_top, toward, toward, 0.0, 0.28, u)
                    ribbon(bucket, 'Suzuka_ConcreteBarrier', toe_top, top_f, toward, toward, 0.28, 1.0, u)
                    ribbon_vertical_vary(bucket, 'Suzuka_ConcreteBarrier', back_bot, back_top, -toward, u, 1, 0)
                    ribbon(bucket, 'Suzuka_Concrete', top_f, back_top, [0, 1, 0], [0, 1, 0], 0, 0.08, u)
                else:
                    plinth_bot = P - toward * 0.35 + [0, -1.2, 0]
                    plinth_top = P + [0, 0.15, 0]
                    ribbon(bucket, 'Suzuka_Concrete', plinth_bot, plinth_top, toward, toward, 0.0, 1.0, u)
                    rail_bot = P + [0, 0.12, 0]
                    rail_top = P + [0, 0.92, 0]
                    ribbon_vertical(bucket, 'Suzuka_Armco', rail_bot, 0.80, toward, seglen / 2.2, 1, 0)
                    ribbon_vertical(bucket, 'Suzuka_Armco', P - toward * 0.12 + [0, -0.35, 0], 1.27, -toward, seglen / 2.2, 1, 0)
                    ribbon(bucket, 'Suzuka_Armco', rail_top, P - toward * 0.12 + [0, 0.92, 0], [0, 1, 0], [0, 1, 0], 0, 0.1, u)
                    for k_p in np.arange(0, seglen[-1], 4.0):
                        p_k = np.array([np.interp(k_p, seglen, P[:, dim]) for dim in range(3)])
                        t_k = np.array([np.interp(k_p, seglen, toward[:, dim]) for dim in range(3)])
                        t_k /= max(float(np.linalg.norm(t_k)), 1e-9)
                        box(bucket, 'Suzuka_BarrierPost', p_k - t_k * 0.16 + [0, -0.2, 0], (0.12, 1.15, 0.12),
                            yaw=math.atan2(t_k[0], t_k[2]), faces='sides')

                # Catchfences & cranked stanchions (skip main pit wall alongside pit boxes)
                if not is_main_pitwall:
                    fence_base = P - toward * 0.25 + [0, WALL_H, 0]
                    ribbon_vertical(bucket, 'Suzuka_Fence', fence_base, FENCE_TOP - WALL_H, toward, seglen / 2.5, 1, 0)
                    last_post_k = -1e9
                    for k in np.arange(0, seglen[-1], 6.0):
                        if k - last_post_k < 4.0:
                            continue
                        last_post_k = k
                        p_k = np.array([np.interp(k, seglen, P[:, dim]) for dim in range(3)])
                        t_k = np.array([np.interp(k, seglen, toward[:, dim]) for dim in range(3)])
                        t_k /= max(float(np.linalg.norm(t_k)), 1e-9)
                        yaw = math.atan2(t_k[0], t_k[2])
                        post_p = p_k - t_k * 0.28 + [0, WALL_H, 0]
                        box(bucket, 'Suzuka_FencePost', post_p, (0.09, FENCE_TOP - WALL_H, 0.09), yaw=yaw, faces='sides')
                        box(bucket, 'Suzuka_FencePost', post_p + t_k * 0.28 + [0, FENCE_TOP - WALL_H - 0.1, 0],
                            (0.08, 0.12, 0.62), yaw=yaw, faces='all')

                # Trackside Sponsor Banners (SINGLE-SIDED, upright ApexFormula branding)
                k = 0.0
                row = (0 if side > 0 else 4)
                while k + BANNER_LEN <= seglen[-1]:
                    ia = min(int(np.searchsorted(seglen, k)), len(idx) - 1)
                    ib = min(int(np.searchsorted(seglen, k + BANNER_LEN)), len(idx) - 1)
                    has_tyre = bool(tyre_masks[side][idx[ia]] or tyre_masks[side][idx[ib]])
                    if banner_mask_[idx[ia]] and banner_mask_[idx[ib]]:
                        d = np.concatenate([[k], seglen[(seglen > k) & (seglen < k + BANNER_LEN)], [k + BANNER_LEN]])
                        bp = np.stack([np.interp(d, seglen, P[:, c]) for c in range(3)], -1)
                        bt = np.stack([np.interp(d, seglen, toward[:, c]) for c in range(3)], -1)
                        bt /= np.maximum(np.linalg.norm(bt, axis=1, keepdims=True), 1e-9)
                        r = (row + banner_count) % BANNER_ROWS
                        uu = (d - k) / BANNER_LEN if side > 0 else 1.0 - (d - k) / BANNER_LEN
                        if has_tyre:
                            base_b = bp + bt * 0.02 + [0, 1.06, 0]
                            ribbon_vertical(bucket, 'Suzuka_Banner', base_b, 0.70, bt, uu,
                                            (r + 1) / BANNER_ROWS, r / BANNER_ROWS)
                            ribbon_vertical(bucket, 'Suzuka_BannerBack', base_b - bt * 0.03, 0.70, -bt, uu, 1, 0)
                        else:
                            base_b = bp + bt * 0.06 + [0, 0.22, 0]
                            ribbon_vertical(bucket, 'Suzuka_Banner', base_b, 0.72, bt, uu,
                                            (r + 1) / BANNER_ROWS, r / BANNER_ROWS)
                        banner_count += 1
                    k += BANNER_LEN + (0.0 if banner_count % 4 else 1.5)

                # Upper Catchfence Sponsor Boards on Main Pit Wall & West Straight DRS Zone
                is_drs_zone = is_main_pitwall or (3950 <= int(idx[0]) <= 4620)
                if is_drs_zone:
                    k_u = 12.0
                    while k_u + BANNER_LEN <= seglen[-1] - 12.0:
                        d = np.concatenate([[k_u], seglen[(seglen > k_u) & (seglen < k_u + BANNER_LEN)], [k_u + BANNER_LEN]])
                        bp = np.stack([np.interp(d, seglen, P[:, c]) for c in range(3)], -1)
                        bt = np.stack([np.interp(d, seglen, toward[:, c]) for c in range(3)], -1)
                        bt /= np.maximum(np.linalg.norm(bt, axis=1, keepdims=True), 1e-9)
                        r = (2 + banner_count) % BANNER_ROWS
                        uu = (d - k_u) / BANNER_LEN if side > 0 else 1.0 - (d - k_u) / BANNER_LEN
                        y_up = 1.15 if is_main_pitwall else 2.15
                        base_up = bp - bt * 0.18 + [0, y_up, 0]
                        ribbon_vertical(bucket, 'Suzuka_Banner', base_up, 0.75, bt, uu,
                                        (r + 1) / BANNER_ROWS, r / BANNER_ROWS)
                        ribbon_vertical(bucket, 'Suzuka_BannerBack', base_up - bt * 0.03, 0.75, -bt, uu, 1, 0)
                        banner_count += 1
                        k_u += BANNER_LEN * 3.0

                # Tyre impact walls
                tm = tyre_masks[side][idx]
                for ta, tb in linear_runs(tm):
                    ti = np.arange(ta, min(tb + 2, len(idx)))
                    if len(ti) < 3:
                        continue
                    F = P[ti] + toward[ti] * 0.75
                    tl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(F[:, [0, 2]], axis=0), axis=1))])
                    ribbon_vertical(bucket, 'Suzuka_Tyres', F, 1.0, toward[ti], tl / 2.4, 1, 0)
                    ribbon(bucket, 'Suzuka_Tyres', F + [0, 1.0, 0], P[ti] + [0, 1.0, 0],
                           [0, 1, 0], [0, 1, 0], 0, 0.1, tl / 2.4)

    stats['banners'] = banner_count

    # --- 6. Start/Finish Strip + 20 Grid Boxes + 2 DRS Lines + Braking Skids ---
    i0 = 0
    f = np.array([track.fwd[i0, 0], 0, track.fwd[i0, 1]])
    l = np.array([track.left[i0, 0], 0, track.left[i0, 1]])
    c = np.array([track.xz[i0, 0], track.y[i0] + 0.008, track.xz[i0, 1]])
    hw = track.width[i0] / 2.0 - 0.18
    corners = [c + l * hw - f * 0.5, c - l * hw - f * 0.5, c - l * hw + f * 0.5, c + l * hw + f * 0.5]
    bucket.add('Suzuka_StartLine', corners, [[0, 1, 0]] * 4, [(0, 1), (1, 1), (1, 0), (0, 0)], [(0, 1, 2), (0, 2, 3)])
    _add_grid_and_skids(track, bucket)

    # --- 7. Open-Air F1 Pit Complex Apron & Pit Portal Gantries ---
    stats['pit'] = pit.build_pit_geometry(track, bucket, city=city, boxes=boxes)
    return stats
