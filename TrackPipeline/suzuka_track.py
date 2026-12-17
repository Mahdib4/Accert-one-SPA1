"""Suzuka Circuit (SuzukaCircuit, Japan) 3D track geometry profile, Figure-8 split, banking, kerbs, gravel, barriers.

Figure-8 5.81 km 18-turn Suzuka International Racing Course from OSM relation 284570:
  - True Figure-8 Crossover: West Straight -> 130R overpass bridge (s_over=4711, +4.6 m) crossing
    +8.5 m directly above Degner 2 -> Hairpin underpass tunnel (s_under=2331, -3.9 m), giving >= 7.5 m headroom.
  - Gentle 0.85% Main Straight grade (s=5310..5808..310) so all 20 starting grid slots and 12 pit boxes stay flat.
  - Authentic Red-White 14 mm beveled kerbs, green astroturf runoff strips, and wide Japanese gravel traps.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
from suzuka_geo import BUILD  # noqa: E402
from track_profile_sanitize_nov26 import sanitize  # noqa: E402

STEP = 1.0
HEIGHT_SIGMA = 20.0
ENVELOPE_WINDOW = 90.0
MAX_GRADE = 0.12
KERB_W = 1.2
BARRIER_GAP = 0.8
ARMCO_H = 0.85
CONCRETE_H = 1.0
FENCE_TOP = 4.2
SIDEWALK = 0.8
TYRE_DEPTH = 0.75
TYRE_CLEAR = 0.50

# Exact 18 Suzuka corners in race order (s=0 Main Straight Start/Finish)
CORNER_HINT_S = [
    (495, -1, 'T01'),   # First Turn (Right entry)
    (645, -1, 'T02'),   # Second Turn (Right exit)
    (932, +1, 'T03'),   # S Curve 1 (Left)
    (1020, -1, 'T04'),  # S Curve 2 (Right)
    (1165, +1, 'T05'),  # S Curve 3 (Left)
    (1285, -1, 'T06'),  # Gyaku / Reverse (Right sweep -> S exit)
    (1545, +1, 'T07'),  # Dunlop Curve (Uphill Left)
    (2072, -1, 'T08'),  # Degner 1 (Fast Right)
    (2239, -1, 'T09'),  # Degner 2 (90 deg Right before underpass)
    (2610, -1, 'T10'),  # Kink before Hairpin
    (2716, +1, 'T11'),  # Hairpin (180 deg Left)
    (3065, -1, 'T12'),  # 200R Sweep (Right)
    (3605, +1, 'T13'),  # Spoon Entry (Left)
    (3788, +1, 'T14'),  # Spoon Exit (Left onto West Straight)
    (4785, +1, 'T15'),  # 130R (Flat-out Left after Overpass)
    (5181, -1, 'T16'),  # Casio Triangle Chicane Entry (Right)
    (5235, +1, 'T17'),  # Casio Triangle Chicane Mid (Left)
    (5365, -1, 'T18'),  # Last Curve onto Main Straight (Right)
]


def gauss_circ(a, sigma):
    """Circular Gaussian smoothing along axis 0 (sigma in samples)."""
    if sigma <= 0:
        return a.copy()
    r = int(math.ceil(sigma * 3))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    n = len(a)
    pad = np.concatenate([a[-r:], a, a[:r]], axis=0)
    if a.ndim == 1:
        return np.convolve(pad, k, mode='valid')
    return np.stack([np.convolve(pad[:, j], k, mode='valid') for j in range(a.shape[1])], -1)[:n]


class DEM:
    def __init__(self):
        g = np.load(BUILD / 'dem_local.npz')
        self.h = g['height'].astype(np.float64)
        self.x0, self.z0, self.st = float(g['x0']), float(g['z0']), float(g['step'])

    def sample(self, x, z):
        x = np.asarray(x, np.float64)
        z = np.asarray(z, np.float64)
        fx = np.clip((x - self.x0) / self.st, 0, self.h.shape[1] - 1.001)
        fz = np.clip((z - self.z0) / self.st, 0, self.h.shape[0] - 1.001)
        i, j = fx.astype(int), fz.astype(int)
        a, b = fx - i, fz - j
        H = self.h
        return (H[j, i] * (1 - a) * (1 - b) + H[j, i + 1] * a * (1 - b) +
                H[j + 1, i] * (1 - a) * b + H[j + 1, i + 1] * a * b)


class Track:
    def __init__(self, dem):
        cl = json.loads((BUILD / 'centreline_osm.json').read_text(encoding='utf-8'))
        corridor = json.loads((BUILD / 'corridor.json').read_text(encoding='utf-8'))
        pts = cl['points']
        P = np.array([[q['x'], q['z']] for q in pts])
        closed = np.vstack([P, P[:1]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        s_osm = np.concatenate([[0], np.cumsum(seg)])
        self.osm_length = float(s_osm[-1])
        n = int(round(self.osm_length / STEP))
        ss = np.linspace(0, self.osm_length, n, endpoint=False)
        xy = np.stack([np.interp(ss, s_osm, closed[:, 0]), np.interp(ss, s_osm, closed[:, 1])], -1)
        seg_idx = np.clip(np.searchsorted(s_osm, ss, side='right') - 1, 0, len(pts) - 1)

        # Gently smooth OSM polyline and clamp tightest Hairpin / Chicane apexes for clean inner barriers
        xy = gauss_circ(xy, 3.0 / STEP)
        for _ in range(28):
            d_xy = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
            f_xy = d_xy / np.maximum(np.linalg.norm(d_xy, axis=1, keepdims=True), 1e-9)
            k_xy = np.abs(f_xy[:, 0] * np.roll(f_xy, -1, 0)[:, 1] - f_xy[:, 1] * np.roll(f_xy, -1, 0)[:, 0]) / STEP
            if k_xy.max() <= 0.068:
                break
            w_tight = np.clip(gauss_circ((k_xy > 0.060).astype(float), 10.0 / STEP) * 2.5, 0.0, 1.0)[:, None]
            xy = xy * (1.0 - w_tight) + gauss_circ(xy, 8.5 / STEP) * w_tight

        # Anchor s=0 cleanly onto Main Straight (0, 0)
        i0 = int(np.argmin(np.linalg.norm(xy, axis=1)))
        xy = np.roll(xy, -i0, axis=0)
        seg_idx = np.roll(seg_idx, -i0)

        cl2 = np.vstack([xy, xy[:1]])
        s2 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(cl2, axis=0), axis=1))])
        self.length2d = float(s2[-1])
        n = int(round(self.length2d / STEP))
        self.s = np.linspace(0, self.length2d, n, endpoint=False)
        self.xz = np.stack([np.interp(self.s, s2, cl2[:, 0]), np.interp(self.s, s2, cl2[:, 1])], -1)
        self.n = len(self.s)
        pick = np.clip(np.round(self.s / self.length2d * len(seg_idx)).astype(int), 0, len(seg_idx) - 1)
        w_pts = np.array([float(q.get('w', 12.0)) for q in pts], float)
        raw_widths = w_pts[seg_idx[pick]]
        self.shared_side = np.zeros(self.n, int)

        d = np.roll(self.xz, -1, 0) - np.roll(self.xz, 1, 0)
        self.fwd = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.left = np.stack([-self.fwd[:, 1], self.fwd[:, 0]], -1)
        fs = gauss_circ(self.fwd, 4.0 / STEP)
        fs /= np.linalg.norm(fs, axis=1, keepdims=True)
        fn = np.roll(fs, -1, 0)
        self.kappa = (fs[:, 0] * fn[:, 1] - fs[:, 1] * fn[:, 0]) / STEP

        # --- Detect exact Figure-8 Crossover station pair (s_under, s_over) ---
        iu = np.arange(2150, 2600) % self.n
        io = np.arange(4550, 4850) % self.n
        dmat = np.hypot(self.xz[iu, 0:1] - self.xz[None, io, 0], self.xz[iu, 1:2] - self.xz[None, io, 1])
        bi, bj = np.unravel_index(np.argmin(dmat), dmat.shape)
        self.s_under = int(iu[bi])
        self.s_over = int(io[bj])

        d_u = np.minimum(np.abs(self.s - self.s[self.s_under]), self.length2d - np.abs(self.s - self.s[self.s_under]))
        d_o = np.minimum(np.abs(self.s - self.s[self.s_over]), self.length2d - np.abs(self.s - self.s[self.s_over]))
        self.covered = d_u <= 42.0
        self.bridge = d_o <= 34.0

        # --- Authentic Suzuka DEM elevation (real ~45 m relief + authentic downhill Main Straight) ---
        raw = dem.sample(self.xz[:, 0], self.xz[:, 1])
        raw = np.clip(np.where(np.isfinite(raw), raw, 25.0), 1.5, 120.0)
        win = int(ENVELOPE_WINDOW / STEP) | 1
        opened = ndimage.maximum_filter1d(ndimage.minimum_filter1d(raw, win, mode='wrap'), win, mode='wrap')
        fit = 0.55 * gauss_circ(raw, HEIGHT_SIGMA / STEP) + 0.45 * gauss_circ(opened, HEIGHT_SIGMA / STEP)

        # Authentic smooth downhill Main Straight & Pit Zone grade (5420 .. n + 200) matching real DEM relief
        n_tr = len(fit)
        u_pit_a, u_pit_b = 5420, n_tr + 200
        y_pa = float(fit[u_pit_a % n_tr])
        y_pb = y_pa + float(np.clip(float(fit[u_pit_b % n_tr]) - y_pa,
                                    -(u_pit_b - u_pit_a) * 0.038,
                                    +(u_pit_b - u_pit_a) * 0.038))
        for u in range(u_pit_a, u_pit_b + 1):
            fit[u % n_tr] = y_pa + (y_pb - y_pa) * ((u - u_pit_a) / float(u_pit_b - u_pit_a))
        for k_t in range(1, 81):
            t_s = k_t / 80.0
            sm = t_s * t_s * (3.0 - 2.0 * t_s)
            i_b = (u_pit_a - k_t) % n_tr
            i_a = (u_pit_b + k_t) % n_tr
            fit[i_b] = y_pa * (1.0 - sm) + float(fit[i_b]) * sm
            fit[i_a] = y_pb * (1.0 - sm) + float(fit[i_a]) * sm

        fit = gauss_circ(fit, 10.0 / STEP)
        for u in range(u_pit_a + 10, u_pit_b - 10):
            fit[u % n_tr] = y_pa + (y_pb - y_pa) * ((u - u_pit_a) / float(u_pit_b - u_pit_a))

        # Figure-8 Crossover Vertical Split (-4.1 m under, +4.9 m over -> >= 8.7 m vertical delta)
        y_cross = 0.5 * (float(fit[self.s_under]) + float(fit[self.s_over]))
        w_u = np.clip(1.0 - d_u / 145.0, 0.0, 1.0)
        w_u = w_u * w_u * (3.0 - 2.0 * w_u)
        w_o = np.clip(1.0 - d_o / 145.0, 0.0, 1.0)
        w_o = w_o * w_o * (3.0 - 2.0 * w_o)
        fit = fit * (1.0 - np.maximum(w_u, w_o)) + y_cross * np.maximum(w_u, w_o)
        fit = fit - 4.1 * w_u + 4.9 * w_o

        for _ in range(30):
            g = np.abs(np.roll(fit, -1) - np.roll(fit, 1)) / (2 * STEP)
            if g.max() <= MAX_GRADE:
                break
            hot = gauss_circ((g > MAX_GRADE).astype(float), 10.0) > 1e-3
            fit = np.where(hot, gauss_circ(fit, 5.0), fit)

        # --- Exact per-way OSM Track Widths (11.0 m S-Curves .. 15.0 m Main Straight) ---
        self.width = gauss_circ(raw_widths, 8.0 / STEP)

        self.y_unsanitized = fit.copy()
        self.y = sanitize(fit, STEP, self.kappa, self.width / 2.0 + 0.5 * KERB_W,
                          name='SuzukaCircuit', xz=self.xz, left=self.left)

        delta_cross = float(self.y[self.s_over] - self.y[self.s_under])
        if delta_cross < 8.7:
            need = 8.7 - delta_cross
            self.y += (0.55 * need) * w_o - (0.45 * need) * w_u

        # --- Real Suzuka Corner Camber & Banking (including Gyaku Reverse Bank & Hairpin +4.2 deg) ---
        bank = np.zeros(self.n, float)
        for s0, s1, deg in [
            (440, 545, -1.2),     # T01 First Turn subtle off-camber entry
            (560, 700, +0.8),     # T02 gentle inside camber
            (870, 975, +1.6),     # T03 S-Curve 1 (Left)
            (980, 1085, -1.6),    # T04 S-Curve 2 (Right)
            (1115, 1215, +1.6),   # T05 S-Curve 3 (Left)
            (1245, 1385, +2.2),   # T06 Gyaku Curve ("Reverse Bank" - authentic outward off-camber!)
            (1480, 1820, +2.8),   # T07 Dunlop Curve uphill left camber
            (2040, 2130, -2.0),   # T08 Degner 1 slight inside right camber
            (2665, 2775, +4.2),   # T11 Hairpin authentic positive banking
            (3570, 3860, +2.4),   # T13-T14 Spoon Curve positive camber
            (4740, 4950, +2.6),   # T15 130R positive left camber
        ]:
            m = np.clip((self.s - s0) / 30.0, 0.0, 1.0) * np.clip((s1 - self.s) / 30.0, 0.0, 1.0)
            m = m * m * (3.0 - 2.0 * m)
            bank += np.radians(deg) * m
        flat_mask = ((self.s >= 5340.0) | (self.s <= 350.0) |
                     (d_o <= 55.0) | (d_u <= 55.0) |
                     ((self.s >= 5150.0) & (self.s <= 5320.0)))
        bank = np.where(flat_mask, 0.0, bank)
        self.bank = gauss_circ(bank, 8.0 / STEP)

        # --- Corridor caps & real OSM Barrier / Gravel Setbacks ---
        cs = corridor['samples']
        cs_s = np.array([q['s'] for q in cs]) / corridor['total'] * self.length2d
        cap_l = np.interp(self.s, cs_s, np.array([q['left'] for q in cs]), period=self.length2d)
        cap_r = np.interp(self.s, cs_s, np.array([q['right'] for q in cs]), period=self.length2d)
        bar_osm_l = np.interp(self.s, cs_s, np.array([q.get('barLeft', 0.0) for q in cs]), period=self.length2d)
        bar_osm_r = np.interp(self.s, cs_s, np.array([q.get('barRight', 0.0) for q in cs]), period=self.length2d)
        grav_osm_l = np.interp(self.s, cs_s, np.array([q.get('gravLeft', 0.0) for q in cs]), period=self.length2d)
        grav_osm_r = np.interp(self.s, cs_s, np.array([q.get('gravRight', 0.0) for q in cs]), period=self.length2d)
        self.cap_left, self.cap_right = cap_l, cap_r
        self.grav_osm_left, self.grav_osm_right = grav_osm_l, grav_osm_r

        # --- Authentic Suzuka Red-White Kerbs across all 18 corners ---
        self.kerb_left = np.zeros(self.n, bool)
        self.kerb_right = np.zeros(self.n, bool)
        k = self.kappa
        for a, b in self.runs(np.abs(k) > 1.0 / 120.0):
            if b - a < 10:
                continue
            seg_k = k[np.arange(a, b + 1) % self.n]
            kmax = np.abs(seg_k).max()
            left_turn = seg_k.mean() > 0
            inner = self.kerb_left if left_turn else self.kerb_right
            outer = self.kerb_right if left_turn else self.kerb_left
            for i in range(a - 5, b + 6):
                inner[i % self.n] = True
            if kmax > 1.0 / 95.0:
                start = a + int((b - a) * 0.40)
                for i in range(start, b + 14):
                    outer[i % self.n] = True
        for s0, s1, side in [
            (432, 712, -1), (615, 750, +1),                      # T1-T2 (continuous inside kerb)
            (856, 980, +1), (950, 1070, -1),                     # S Curves 1-2
            (1110, 1225, +1), (1255, 1430, -1),                  # S Curves 3-Gyaku
            (1475, 1815, +1),                                    # Dunlop Curve
            (2040, 2120, -1), (2065, 2115, +1),                  # Degner 1
            (2205, 2280, -1), (2230, 2300, +1),                  # Degner 2
            (2660, 2770, +1), (2695, 2820, -1),                  # Hairpin
            (2920, 3155, -1),                                    # 200R
            (3550, 3875, +1), (3755, 3895, -1),                  # Spoon
            (4725, 4950, +1), (4890, 4995, -1),                  # 130R
            (5150, 5208, -1), (5170, 5345, +1), (5225, 5480, -1),  # Casio Chicane & Final Curve
        ]:
            arr = self.kerb_left if side > 0 else self.kerb_right
            arr[np.arange(s0, s1 + 1) % self.n] = True
        for arr, capside in ((self.kerb_left, cap_l), (self.kerb_right, cap_r)):
            ok_cap = (capside - SIDEWALK - 0.3 - self.width / 2.0) > KERB_W + 0.35
            arr &= ok_cap
            # Fill short same-side gaps (<= 35 m) where corridor clearance permits, and prune orphan micro-stubs (< 20 m)
            runs = self.runs(arr)
            for rk, (ra, rb) in enumerate(runs):
                nxt_a = runs[(rk + 1) % len(runs)][0]
                gap = (nxt_a - rb - 1) % self.n
                if 1 <= gap <= 35:
                    g_idx = (np.arange(rb + 1, rb + 1 + gap)) % self.n
                    if np.all(ok_cap[g_idx]):
                        arr[g_idx] = True
            for ra, rb in self.runs(arr):
                if (rb - ra + 1) < 20:
                    arr[np.arange(ra, rb + 1) % self.n] = False

        # --- Real Suzuka Barriers & Wide Grass/Gravel Runoff Setbacks ---
        # Default Suzuka verge = half-width + 4.8 m, expanded smoothly up to real mapped OSM barrier/gravel edges
        verge_min_l = self.width / 2.0 + np.where(self.kerb_left, KERB_W, 0.0) + 4.6
        verge_min_r = self.width / 2.0 + np.where(self.kerb_right, KERB_W, 0.0) + 4.6

        # Supplement OSM gravel outer setbacks at corners where gravel traps sit wide on outside
        pocket_l = np.zeros(self.n, float)
        pocket_r = np.zeros(self.n, float)
        for s0, s1, depth, side in [
            (450, 725, 22.0, +1),    # T1-T2 wide outer gravel bed
            (880, 1210, 12.0, +1),   # S-Curves left gravel/verge
            (950, 1430, 12.0, -1),   # S-Curves / Gyaku right gravel
            (1500, 1820, 14.0, -1),  # Dunlop outer gravel
            (2040, 2140, 18.0, +1),  # Degner 1 outer gravel
            (2210, 2290, 16.0, +1),  # Degner 2 outer gravel
            (2670, 2790, 18.0, -1),  # Hairpin outer gravel
            (3580, 3860, 18.0, -1),  # Spoon outer gravel
            (4740, 4980, 22.0, -1),  # 130R huge outer tarmac + gravel
            (5155, 5265, 16.0, +1),  # Final Chicane outer gravel
        ]:
            m = np.clip((self.s - s0) / 14.0, 0.0, 1.0) * np.clip((s1 - self.s) / 14.0, 0.0, 1.0)
            m = m * m * (3.0 - 2.0 * m)
            if side > 0:
                pocket_l = np.maximum(pocket_l, depth * m)
            else:
                pocket_r = np.maximum(pocket_r, depth * m)

        osm_target_l = np.maximum(bar_osm_l, np.where(grav_osm_l > 0.0, grav_osm_l + 1.2, 0.0))
        osm_target_r = np.maximum(bar_osm_r, np.where(grav_osm_r > 0.0, grav_osm_r + 1.2, 0.0))
        osm_target_l = maximum_filter1d(osm_target_l, size=9, mode='wrap')
        osm_target_r = maximum_filter1d(osm_target_r, size=9, mode='wrap')

        MAX_BARRIER_HALF = 46.0
        pit_wall_core = (self.s >= 5435.0) | (self.s <= 145.0)
        pit_wall_pad = (self.s >= 5415.0) | (self.s <= 170.0)
        pocket_r = np.where(pit_wall_pad | self.bridge | self.covered, 0.0, pocket_r)
        pocket_l = np.where(self.bridge | self.covered, 0.0, pocket_l)

        cap_r_max = np.minimum(cap_r - SIDEWALK - 1.2, MAX_BARRIER_HALF)
        cap_l_max = np.minimum(cap_l - SIDEWALK - 1.2, MAX_BARRIER_HALF)

        raw_bar_l = np.maximum(verge_min_l + pocket_l, osm_target_l)
        raw_bar_r = np.maximum(verge_min_r + pocket_r, osm_target_r)

        # Keep real Main Straight front barrier at OSM ~13.5 m (leaving crisp verge before V1 stand)
        ms_left = (self.s >= 5420.0) | (self.s <= 320.0)
        raw_bar_l = np.where(ms_left, np.minimum(raw_bar_l, 13.6), raw_bar_l)

        self.barrier_left = np.minimum(raw_bar_l, np.maximum(self.width / 2.0 + 3.0, cap_l_max))
        self.barrier_right = np.minimum(raw_bar_r, np.maximum(self.width / 2.0 + 3.0, cap_r_max))

        # Exact OSM Pit Wall position on Main Straight right (9.4 m from centerline)
        self.barrier_right = np.where(pit_wall_core, 9.40, self.barrier_right)

        # Compact engineered overpass deck & underpass tunnel walls
        self.barrier_left = np.where(self.bridge | self.covered, self.width / 2.0 + 1.65, self.barrier_left)
        self.barrier_right = np.where(self.bridge | self.covered, self.width / 2.0 + 1.65, self.barrier_right)

        # Paved asphalt runoff masks (True ONLY where real Suzuka has tarmac runoff; elsewhere Grass + Gravel!)
        self.paved_runoff_left = (
            ((self.s >= 5380.0) | (self.s <= 380.0)) |
            self.bridge | self.covered |
            ((self.s >= 5150.0) & (self.s <= 5320.0))
        )
        self.paved_runoff_right = (
            ((self.s >= 5380.0) | (self.s <= 380.0)) |
            self.bridge | self.covered |
            ((self.s >= 4740.0) & (self.s <= 5000.0)) |
            ((self.s >= 5150.0) & (self.s <= 5320.0))
        )

        # Height-aware separation cap: skip Figure-8 overpass/underpass vertical separation (|y_i - y_j| > 4.5 m)
        _tree = cKDTree(self.xz)
        sep_cap_l = np.full(self.n, MAX_BARRIER_HALF, float)
        sep_cap_r = np.full(self.n, MAX_BARRIER_HALF, float)
        for i_s, cand in enumerate(_tree.query_ball_point(self.xz, 52.0)):
            if not cand:
                continue
            j_arr = np.asarray(cand, int)
            along = np.abs(self.s[j_arr] - self.s[i_s])
            along = np.minimum(along, self.length2d - along)
            same_lvl = np.abs(self.y[j_arr] - self.y[i_s]) < 4.5
            j_arr = j_arr[(along > 65.0) & same_lvl]
            if len(j_arr) == 0:
                continue
            vecs = self.xz[j_arr] - self.xz[i_s]
            dists = np.linalg.norm(vecs, axis=1)
            dots = np.sum((vecs / np.maximum(dists[:, None], 1e-6)) * self.left[i_s], axis=1)
            for _side, _cap_arr in ((+1.0, sep_cap_l), (-1.0, sep_cap_r)):
                m_side = _side * dots > 0.25
                if m_side.any():
                    lim_s = float(np.min(np.maximum(self.width[i_s] / 2.0 + 0.85, dists[m_side] * 0.5 - 1.5)))
                    if lim_s < _cap_arr[i_s]:
                        _cap_arr[i_s] = lim_s
        self.barrier_left = np.minimum(gauss_circ(self.barrier_left, 2.0), sep_cap_l)
        self.barrier_right = np.minimum(gauss_circ(self.barrier_right, 2.0), sep_cap_r)

        _dl = np.roll(self.left, -1, 0) - np.roll(self.left, 1, 0)
        _k_mesh = -np.sum(_dl * self.fwd, axis=1) / (2.0 * STEP)
        for _side, _attr, _sep in ((+1, 'barrier_left', sep_cap_l), (-1, 'barrier_right', sep_cap_r)):
            _kin = maximum_filter1d(np.maximum(np.maximum(_side * _k_mesh, _side * self.kappa), 0.0), size=5, mode='wrap')
            _bar = getattr(self, _attr)
            _lim = np.maximum(5.0, 0.84 / np.maximum(_kin, 1e-4))
            _bar = np.minimum(_bar, _lim)
            _bar = np.minimum(gauss_circ(_bar, 1.0), np.minimum(np.maximum(5.0, 0.86 / np.maximum(_kin, 1e-4)), _sep))
            setattr(self, _attr, np.minimum(_bar, MAX_BARRIER_HALF))

        self._tyre_and_gravel_walls()
        self.barrier_left = np.minimum(self.barrier_left, sep_cap_l)
        self.barrier_right = np.minimum(self.barrier_right, sep_cap_r)
        self.barrier_override = {}
        self.barrier_override_n = {}
        self.length3d = float(np.sum(np.sqrt(np.sum(np.diff(np.vstack([self.xz, self.xz[:1]]), axis=0) ** 2, 1) +
                                             np.diff(np.concatenate([self.y, self.y[:1]])) ** 2)))

    def _tyre_and_gravel_walls(self):
        self.tyre_left = np.zeros(self.n, bool)
        self.tyre_right = np.zeros(self.n, bool)
        self.gravel_left = np.zeros(self.n, bool)
        self.gravel_right = np.zeros(self.n, bool)

        for s0, s1 in [(450, 725), (880, 1210), (2040, 2140), (2210, 2285), (5155, 5265)]:
            ok = (self.barrier_left - self.width / 2.0 - np.where(self.kerb_left, KERB_W, 0.0)) >= TYRE_DEPTH + 0.5
            m = (self.s >= s0) & (self.s <= s1) & ok & (~self.bridge) & (~self.covered)
            self.tyre_left |= m
            self.gravel_left |= m

        for s0, s1 in [(950, 1410), (1500, 1820), (2670, 2790), (3580, 3860), (4750, 4960)]:
            ok = (self.barrier_right - self.width / 2.0 - np.where(self.kerb_right, KERB_W, 0.0)) >= TYRE_DEPTH + 0.5
            m = (self.s >= s0) & (self.s <= s1) & ok & (~self.bridge) & (~self.covered)
            self.tyre_right |= m
            self.gravel_right |= m

        # Also add tyre impact walls wherever wide OSM gravel traps exist on either side
        self.tyre_left |= (self.grav_osm_left > 14.0) & (~self.bridge) & (~self.covered)
        self.tyre_right |= (self.grav_osm_right > 14.0) & (~self.bridge) & (~self.covered)
        self.tyre_right &= ~((self.s >= 5420.0) | (self.s <= 170.0))

    def dy_bank(self, lat):
        return -lat * np.sin(self.bank)

    def height_at(self, i, lat):
        return self.y[i] + self.dy_bank(lat)

    def runs(self, mask):
        m = np.asarray(mask, bool)
        n = len(m)
        if m.all():
            return [(0, n - 1)]
        if not m.any():
            return []
        start = int(np.argmin(m))
        out, i = [], 0
        while i < n:
            if m[(start + i) % n]:
                a = start + i
                while i < n and m[(start + i) % n]:
                    i += 1
                b = start + i - 1
                out.append((a % n, a % n + (b - a)))
            else:
                i += 1
        return out

    def adaptive(self, idx, max_step=12.0, ang=2.5, dgrade=0.015, dwidth=0.25, extra=()):
        idx = np.asarray(idx, int)
        g = (np.roll(self.y, -1) - np.roll(self.y, 1)) / (2 * STEP)
        arrays = [self.width, self.barrier_left, self.barrier_right, self.bank] + list(extra)
        keep = [idx[0]]
        last = idx[0]
        for k in idx[1:-1]:
            i, j = k % self.n, last % self.n
            if ((k - last) * STEP >= max_step or
                    math.degrees(math.acos(max(-1.0, min(1.0, float(self.fwd[i] @ self.fwd[j]))))) >= ang or
                    abs(g[i] - g[j]) >= dgrade or any(abs(float(a[i]) - float(a[j])) >= dwidth for a in arrays)):
                keep.append(k)
                last = k
        keep.append(idx[-1])
        return np.array(keep)

    def point(self, i, lateral, dy=0.0):
        i %= self.n
        p = self.xz[i] + self.left[i] * lateral
        return np.array([p[0], self.y[i] - float(lateral) * math.sin(float(self.bank[i])) + dy, p[1]])

    def edge(self, side, extra=0.0):
        return (self.width / 2.0 + extra)[:, None] * self.left * side + self.xz

    def barrier_xy(self, side, idx=None, extra=0.0):
        if idx is None:
            idx = np.arange(self.n)
        else:
            idx = np.asarray(idx, int) % self.n
        bar = self.barrier_left if side > 0 else self.barrier_right
        inward = -self.left[idx] * side
        xy = self.xz[idx] - inward * (bar[idx] + extra)[:, None]
        ov = self.barrier_override.get(side)
        ovn = self.barrier_override_n.get(side)
        if ov:
            for k, i in enumerate(idx):
                ii = int(i)
                if ii in ov:
                    n2 = ovn[ii]
                    inward[k] = n2
                    xy[k] = ov[ii] - n2 * extra
        return xy, inward

    def barrier_pts(self, side, idx, extra=0.0):
        idx = np.asarray(idx, int) % self.n
        xz, inward = self.barrier_xy(side, idx, extra)
        off = (self.barrier_left[idx] if side > 0 else self.barrier_right[idx]) + extra
        y = self.y[idx] + self.dy_bank(side * off)[idx]
        return np.stack([xz[:, 0], y, xz[:, 1]], -1), inward

    def footprint(self, upto='barrier', extra=0.0, skip_bridge=False):
        import shapely
        if upto == 'road':
            lo = self.width / 2.0 + extra
            ro = self.width / 2.0 + extra
            L = self.xz + self.left * lo[:, None]
            R = self.xz - self.left * ro[:, None]
        elif upto in ('kerb', 'surface'):
            lo = self.width / 2.0 + np.where(self.kerb_left, KERB_W, 0.0) + extra
            ro = self.width / 2.0 + np.where(self.kerb_right, KERB_W, 0.0) + extra
            L = self.xz + self.left * lo[:, None]
            R = self.xz - self.left * ro[:, None]
        else:
            all_i = np.arange(self.n)
            L, _ = self.barrier_xy(+1, all_i, extra)
            R, _ = self.barrier_xy(-1, all_i, extra)
        L2, R2 = np.roll(L, -1, 0), np.roll(R, -1, 0)
        quads = shapely.polygons(np.stack([L, L2, R2, R, L], 1))
        if skip_bridge:
            keep = ~(self.bridge | np.roll(self.bridge, -1))
            quads = quads[keep]
        quads = shapely.make_valid(quads)
        return shapely.union_all(quads).buffer(0)

    def route_points(self, spacing=8.0, start_s=0.0):
        m = int(round(self.length2d / spacing))
        ss = (start_s + np.linspace(0.0, self.length2d, m, endpoint=False)) % self.length2d
        x = np.interp(ss, self.s, self.xz[:, 0], period=self.length2d)
        z = np.interp(ss, self.s, self.xz[:, 1], period=self.length2d)
        y = np.interp(ss, self.s, self.y, period=self.length2d)
        return np.stack([x, y, z], -1)

    def turn_apexes(self):
        k = np.abs(gauss_circ(self.kappa, 3.0))
        scale = self.length2d / 5807.7
        out = []
        for s_hint, sgn, label in CORNER_HINT_S:
            sc = int(round(s_hint * scale))
            lo, hi = sc - 30, sc + 30
            win = np.arange(lo, hi + 1) % self.n
            directional = np.maximum(0.0, sgn * self.kappa[win])
            if directional.max() > 0.002:
                i = int(win[np.argmax(directional)])
            else:
                i = int(win[np.argmax(k[win])])
            out.append({
                'x': round(float(self.xz[i, 0]), 3),
                'y': round(float(self.y[i]), 3),
                'z': round(float(self.xz[i, 1]), 3),
                's': int(i),
                'label': label,
            })
        return out


if __name__ == '__main__':
    dem = DEM()
    tr = Track(dem)
    print(f'SuzukaTrack n={tr.n} length2d={tr.length2d:.1f}m length3d={tr.length3d:.1f}m '
          f'Y {tr.y.min():.2f}..{tr.y.max():.2f}m | s_under={tr.s_under} y={tr.y[tr.s_under]:.2f}m | '
          f's_over={tr.s_over} y={tr.y[tr.s_over]:.2f}m | headroom={tr.y[tr.s_over]-tr.y[tr.s_under]-0.85:.2f}m')
