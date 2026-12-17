"""Spa-Francorchamps Circuit (SpaCircuit, Belgium) 3D track geometry profile, banking, kerbs, runoff, gravel, and barriers.

Clockwise 7.00 km 19-turn Ardennes GP layout from OSM relation 284560 with ~107 m elevation relief
(Stavelot ASL 364 m -> Les Combes/Malmedy ASL 471 m), iconic Eau Rouge / Raidillon 40 m compression-climb,
smooth corner apex radii, Belgian Red-Yellow 14 mm beveled kerbs, gravel beds, and F1 pit-wall corridor.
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
from spa_geo import BUILD  # noqa: E402
from track_profile_sanitize_nov26 import sanitize  # noqa: E402

STEP = 1.0
HEIGHT_SIGMA = 22.0
ENVELOPE_WINDOW = 95.0
MAX_GRADE = 0.14
KERB_W = 1.2
BARRIER_GAP = 0.8
ARMCO_H = 0.85
CONCRETE_H = 1.0
FENCE_TOP = 4.2
SIDEWALK = 0.8
TYRE_DEPTH = 0.75
TYRE_CLEAR = 0.50

# Exact 19 Spa-Francorchamps corners in race order (clockwise, s=0 Start/Finish)
CORNER_HINT_S = [
    (276, -1, 'T01'),   # La Source Hairpin (Right)
    (938, +1, 'T02'),   # Eau Rouge (Left compression)
    (1026, -1, 'T03'),  # Raidillon (Right uphill sweep)
    (1164, +1, 'T04'),  # Raidillon Crest (Left onto Kemmel)
    (2336, -1, 'T05'),  # Les Combes 1 (Right)
    (2401, +1, 'T06'),  # Les Combes 2 (Left)
    (2527, -1, 'T07'),  # Malmedy (Right)
    (2887, -1, 'T08'),  # Bruxelles (Right downhill hairpin)
    (3210, +1, 'T09'),  # Speaker's Corner / No Name (Left)
    (3677, +1, 'T10'),  # Pouhon Entry (Left)
    (3946, +1, 'T11'),  # Pouhon Exit (Left)
    (4425, -1, 'T12'),  # Fagnes 1 (Right)
    (4599, +1, 'T13'),  # Fagnes 2 (Left)
    (4867, -1, 'T14'),  # Campus / Stavelot 1 (Right)
    (5007, -1, 'T15'),  # Courbe Paul Frere / Stavelot 2 (Right)
    (5804, +1, 'T16'),  # Blanchimont 1 (Left)
    (6107, +1, 'T17'),  # Blanchimont 2 (Left)
    (6633, -1, 'T18'),  # Bus Stop Chicane Entry (Right)
    (6684, +1, 'T19'),  # Bus Stop Chicane Exit (Left onto Main Straight)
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
        v = (H[j, i] * (1 - a) * (1 - b) + H[j, i + 1] * a * (1 - b) +
             H[j + 1, i] * (1 - a) * b + H[j + 1, i + 1] * a * b)
        return v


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

        # Gently smooth OSM polyline and clamp ultra-tight hairpins (La Source & Bus Stop)
        # so R >= ~13.8 m and inner kerbs/barriers never self-intersect.
        xy = gauss_circ(xy, 3.0 / STEP)
        for _ in range(28):
            d_xy = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
            f_xy = d_xy / np.maximum(np.linalg.norm(d_xy, axis=1, keepdims=True), 1e-9)
            k_xy = np.abs(f_xy[:, 0] * np.roll(f_xy, -1, 0)[:, 1] - f_xy[:, 1] * np.roll(f_xy, -1, 0)[:, 0]) / STEP
            if k_xy.max() <= 0.072:
                break
            w_tight = np.clip(gauss_circ((k_xy > 0.064).astype(float), 10.0 / STEP) * 2.5, 0.0, 1.0)[:, None]
            xy = xy * (1.0 - w_tight) + gauss_circ(xy, 8.5 / STEP) * w_tight

        # Roll so s=0 stays anchored at Start/Finish (0, 0)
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
        self.bridge = np.array([bool(pts[seg_idx[k]].get('bridge', False)) for k in pick])
        self.covered = np.array([bool(pts[seg_idx[k]].get('covered', False)) for k in pick])
        self.shared_side = np.zeros(self.n, int)

        d = np.roll(self.xz, -1, 0) - np.roll(self.xz, 1, 0)
        self.fwd = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.left = np.stack([-self.fwd[:, 1], self.fwd[:, 0]], -1)
        fs = gauss_circ(self.fwd, 4.0 / STEP)
        fs /= np.linalg.norm(fs, axis=1, keepdims=True)
        fn = np.roll(fs, -1, 0)
        self.kappa = (fs[:, 0] * fn[:, 1] - fs[:, 1] * fn[:, 0]) / STEP

        # --- Authentic Spa-Francorchamps Ardennes elevation profile ---
        raw = dem.sample(self.xz[:, 0], self.xz[:, 1])
        raw = np.clip(np.where(np.isfinite(raw), raw, 50.0), 3.0, 180.0)
        win = int(ENVELOPE_WINDOW / STEP) | 1
        opened = ndimage.maximum_filter1d(ndimage.minimum_filter1d(raw, win, mode='wrap'), win, mode='wrap')
        fit = 0.55 * gauss_circ(raw, HEIGHT_SIGMA / STEP) + 0.45 * gauss_circ(opened, HEIGHT_SIGMA / STEP)
        # Keep Main F1 Pit Straight + Bus Stop Pit Entry (s = 6650..n+175) on a clean gentle <=2.2%
        # linear climb anchored at Bus Stop exit so pit zone, entry road & La Source transition pass cleanly.
        n_tr = len(fit)
        u_pit_a, u_pit_b = 6650, n_tr + 175
        y_pa = float(fit[u_pit_a % n_tr])
        y_pb = y_pa + float(np.clip(float(fit[u_pit_b % n_tr]) - y_pa,
                                    -(u_pit_b - u_pit_a) * 0.022,
                                    +(u_pit_b - u_pit_a) * 0.022))
        for u in range(u_pit_a, u_pit_b + 1):
            fit[u % n_tr] = y_pa + (y_pb - y_pa) * ((u - u_pit_a) / float(u_pit_b - u_pit_a))
        # Smooth transition 130 m before u_pit_a and 110 m after u_pit_b (La Source climb)
        for k_t in range(1, 131):
            t_s = k_t / 130.0
            sm = t_s * t_s * (3.0 - 2.0 * t_s)
            i_b = (u_pit_a - k_t) % n_tr
            fit[i_b] = y_pa * (1.0 - sm) + float(fit[i_b]) * sm
        for k_t in range(1, 111):
            t_s = k_t / 110.0
            sm = t_s * t_s * (3.0 - 2.0 * t_s)
            i_a = (u_pit_b + k_t) % n_tr
            fit[i_a] = y_pb * (1.0 - sm) + float(fit[i_a]) * sm

        fit = gauss_circ(fit, 14.0 / STEP)
        # Re-lock pit straight linearity lightly so curve has zero dips
        for u in range(u_pit_a + 15, u_pit_b - 15):
            fit[u % n_tr] = y_pa + (y_pb - y_pa) * ((u - u_pit_a) / float(u_pit_b - u_pit_a))
        pit_zone_mask = (self.s >= 6550.0) | (self.s <= 500.0)
        for _ in range(40):
            g = np.abs(np.roll(fit, -1) - np.roll(fit, 1)) / (2 * STEP)
            over = (g > MAX_GRADE) | (pit_zone_mask & (g > 0.095))
            if not over.any():
                break
            hot = gauss_circ(over.astype(float), 10.0) > 1e-3
            fit = np.where(hot, gauss_circ(fit, 5.0), fit)

        # --- Track widths ---
        w = np.full(self.n, 13.4, float)
        w = np.where((self.s <= 310.0) | (self.s >= 6690.0), 15.0, w)     # Wide F1 Start/Finish & La Source
        w = np.where((self.s >= 900.0) & (self.s <= 1300.0), 14.4, w)    # Eau Rouge / Raidillon
        w = np.where((self.s >= 2290.0) & (self.s <= 2580.0), 13.8, w)   # Les Combes / Malmedy
        self.width = gauss_circ(w, 16.0 / STEP)

        self.y_unsanitized = fit.copy()
        self.y = sanitize(fit, STEP, self.kappa, self.width / 2.0 + 0.5 * KERB_W,
                          name='SpaCircuit', xz=self.xz, left=self.left)

        # --- Positive corner banking at Eau Rouge/Raidillon (right -1 / left +1 transitions), Pouhon, Blanchimont ---
        bank = np.zeros(self.n, float)
        for s0, s1, deg in [
            (910, 1140, 3.2),     # Eau Rouge / Raidillon compression camber
            (2830, 3030, -3.5),   # Bruxelles right hairpin positive inner tilt
            (3660, 4010, +4.0),   # Pouhon double-left positive camber
            (5760, 6160, +2.8),   # Blanchimont high-speed left camber
        ]:
            m = np.clip((self.s - s0) / 45.0, 0.0, 1.0) * np.clip((s1 - self.s) / 45.0, 0.0, 1.0)
            m = m * m * (3.0 - 2.0 * m)
            bank += np.radians(deg) * m
        # Keep Main Straight + Pit zone strictly zero cross-slope (0.0 %)
        pit_flat = (self.s >= 6710.0) | (self.s <= 210.0)
        bank = np.where(pit_flat, 0.0, bank)
        self.bank = gauss_circ(bank, 10.0 / STEP)

        # --- Corridor caps ---
        cs = corridor['samples']
        cs_s = np.array([q['s'] for q in cs]) / corridor['total'] * self.length2d
        cap_l = np.interp(self.s, cs_s, np.array([q['left'] for q in cs]), period=self.length2d)
        cap_r = np.interp(self.s, cs_s, np.array([q['right'] for q in cs]), period=self.length2d)
        self.cap_left, self.cap_right = cap_l, cap_r

        # --- Belgian Red-Yellow Kerbs on all 19 corners ---
        self.kerb_left = np.zeros(self.n, bool)
        self.kerb_right = np.zeros(self.n, bool)
        k = self.kappa
        for a, b in self.runs(np.abs(k) > 1.0 / 160.0):
            if b - a < 4:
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
            (245, 315, -1), (290, 355, +1),     # T01 La Source
            (905, 965, +1), (985, 1075, -1),    # T02 Eau Rouge -> T03 Raidillon
            (1135, 1215, +1), (1185, 1255, -1), # T04 Raidillon crest
            (2305, 2365, -1), (2375, 2440, +1), # T05-T06 Les Combes
            (2495, 2575, -1), (2545, 2610, +1), # T07 Malmedy
            (2850, 3030, -1), (3010, 3075, +1), # T08 Bruxelles
            (3165, 3255, +1), (3230, 3295, -1), # T09 Speaker's Corner
            (3660, 4010, +1), (3970, 4055, -1), # T10-T11 Pouhon
            (4375, 4475, -1), (4550, 4645, +1), # T12-T13 Fagnes
            (4825, 4910, -1), (4980, 5130, -1), # T14 Campus -> T15 Paul Frere
            (5770, 5845, +1), (6050, 6160, +1), # T16-T17 Blanchimont
            (6600, 6655, -1), (6660, 6725, +1), # T18-T19 Bus Stop Chicane
        ]:
            arr = self.kerb_left if side > 0 else self.kerb_right
            arr[np.arange(s0, s1 + 1) % self.n] = True
        for arr, capside in ((self.kerb_left, cap_l), (self.kerb_right, cap_r)):
            arr &= (capside - SIDEWALK - 0.3 - self.width / 2.0) > KERB_W + 0.35

        # Circular morphological gap-closing (<= 35 m) & micro-stub pruning (< 20 m) for continuous RR3 kerbs
        def _clean_kerb_mask(arr, capside):
            n_m = len(arr)
            # First drop isolated micro-stubs (< 20 m)
            for a, b in self.runs(arr):
                if (b - a + 1) < 20:
                    arr[a:b + 1] = False
            # Close circular gaps <= 35 m across same-side kerb runs
            runs = self.runs(arr)
            if len(runs) >= 2:
                for k_r in range(len(runs)):
                    _, b1 = runs[k_r]
                    a2, _ = runs[(k_r + 1) % len(runs)]
                    gap = (a2 - b1 - 1) if (k_r + 1 < len(runs)) else (n_m - b1 - 1 + a2)
                    if 0 < gap <= 35:
                        idx_g = np.arange(b1 + 1, b1 + 1 + gap) % n_m
                        arr[idx_g] = True
            # Re-enforce corridor cap and re-prune any remaining stub < 20 m
            arr &= (capside - SIDEWALK - 0.3 - self.width / 2.0) > KERB_W + 0.35
            for a, b in self.runs(arr):
                if (b - a + 1) < 20:
                    arr[a:b + 1] = False
            return arr

        self.kerb_left = _clean_kerb_mask(self.kerb_left, cap_l)
        self.kerb_right = _clean_kerb_mask(self.kerb_right, cap_r)

        # --- Spa runoff, gravel pockets & barrier offsets ---
        gap_l = np.full(self.n, 3.8, float)
        gap_r = np.full(self.n, 3.8, float)

        # Keep Pit Straight right side (-1) tight at 0.90 m so the F1 Pit Wall separates track & Pit Fast Lane
        pit_wall_core = (self.s >= 6715.0) | (self.s <= 175.0)
        pit_wall_pad = (self.s >= 6695.0) | (self.s <= 195.0)
        gap_r = np.where(pit_wall_pad, 0.90, gap_r)

        # Keep inside of La Source -> Eau Rouge downhill where F1 Pit Exit & Support Pit sit (s=240..840)
        pit_exit_side = (self.s >= 220.0) & (self.s <= 860.0)
        gap_r = np.where(pit_exit_side, 2.3, gap_r)

        gap_l = gauss_circ(gap_l, 8.0)
        gap_r = gauss_circ(gap_r, 8.0)
        gap_r = np.where(pit_wall_core, np.minimum(gap_r, 0.90), gap_r)

        MAX_BARRIER_HALF = 26.0
        self.barrier_left = np.minimum(
            self.width / 2.0 + np.where(self.kerb_left, KERB_W, 0.0) + gap_l,
            np.minimum(cap_l - SIDEWALK, MAX_BARRIER_HALF),
        )
        self.barrier_right = np.minimum(
            self.width / 2.0 + np.where(self.kerb_right, KERB_W, 0.0) + gap_r,
            np.minimum(cap_r - SIDEWALK, MAX_BARRIER_HALF),
        )
        self.barrier_left = np.maximum(self.barrier_left, self.width / 2.0 + np.where(self.kerb_left, KERB_W, 0.0) + 0.45)
        self.barrier_right = np.maximum(self.barrier_right, self.width / 2.0 + np.where(self.kerb_right, KERB_W, 0.0) + 0.45)

        # Outside corner asphalt + gravel trap bays
        pocket_l = np.zeros(self.n)
        for s_c, extra_m, sig_m in (
            (276.0, 14.0, 22.0),   # T01 La Source outside asphalt + gravel
            (1030.0, 11.0, 32.0),  # T03 Raidillon outside paved runoff
            (2336.0, 12.0, 24.0),  # T05 Les Combes outside gravel
            (2527.0, 10.0, 22.0),  # T07 Malmedy outside
            (2915.0, 15.0, 40.0),  # T08 Bruxelles classic wide gravel bowl
            (4425.0, 14.0, 26.0),  # T12 Fagnes outside gravel
            (4870.0, 13.0, 26.0),  # T14 Campus outside gravel
            (5040.0, 13.0, 36.0),  # T15 Stavelot / Paul Frere outside
            (6625.0, 12.0, 20.0),  # T18 Bus Stop braking runoff
        ):
            ds = np.abs(self.s - s_c)
            ds = np.minimum(ds, self.length2d - ds)
            pocket_l = np.maximum(pocket_l, extra_m * np.exp(-0.5 * (ds / sig_m) ** 2))

        pocket_r = np.zeros(self.n)
        for s_c, extra_m, sig_m in (
            (1165.0, 9.0, 25.0),   # T04 Raidillon crest right
            (2401.0, 10.0, 20.0),  # T06 Les Combes left outside
            (3210.0, 11.0, 24.0),  # T09 Speaker's Corner outside
            (3810.0, 15.0, 60.0),  # T10-T11 Pouhon massive runoff + gravel
            (4599.0, 11.0, 24.0),  # T13 Fagnes exit outside
            (5980.0, 13.0, 55.0),  # T16-T17 Blanchimont wide outside
        ):
            ds = np.abs(self.s - s_c)
            ds = np.minimum(ds, self.length2d - ds)
            pocket_r = np.maximum(pocket_r, extra_m * np.exp(-0.5 * (ds / sig_m) ** 2))
        pocket_r = np.where(pit_wall_pad | pit_exit_side, 0.0, pocket_r)

        cap_r_max = np.minimum(cap_r - SIDEWALK - 0.3, MAX_BARRIER_HALF)
        cap_l_max = np.minimum(cap_l - SIDEWALK - 0.3, MAX_BARRIER_HALF)
        self.barrier_right = np.minimum(self.barrier_right + pocket_r, np.maximum(self.barrier_right, cap_r_max))
        self.barrier_left = np.minimum(self.barrier_left + pocket_l, np.maximum(self.barrier_left, cap_l_max))
        self.barrier_right = np.where(pit_wall_core, np.minimum(self.barrier_right, self.width / 2.0 + 0.90), self.barrier_right)

        # Prevent adjacent track segments (e.g., inside Les Combes / Bus Stop) from intersecting
        _tree = cKDTree(self.xz)
        sep_cap_l = np.full(self.n, MAX_BARRIER_HALF, float)
        sep_cap_r = np.full(self.n, MAX_BARRIER_HALF, float)
        for i_s, cand in enumerate(_tree.query_ball_point(self.xz, 52.0)):
            if not cand:
                continue
            j_arr = np.asarray(cand, int)
            along = np.abs(self.s[j_arr] - self.s[i_s])
            along = np.minimum(along, self.length2d - along)
            j_arr = j_arr[along > 65.0]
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

        # Clamp inner-bend barrier radius to avoid inner perimeter folding on tight hairpins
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
        """Mark Tecpro / tyre walls and authentic Spa gravel trap strips outside corners."""
        self.tyre_left = np.zeros(self.n, bool)
        self.tyre_right = np.zeros(self.n, bool)
        self.gravel_left = np.zeros(self.n, bool)
        self.gravel_right = np.zeros(self.n, bool)

        # Left-side outer protection & gravel traps (La Source, Raidillon, Les Combes, Malmedy, Bruxelles, Fagnes, Stavelot, Bus Stop)
        for s0, s1 in [(245, 325), (990, 1110), (2300, 2370), (2500, 2575), (2845, 3035), (4380, 4480), (4840, 5110), (6600, 6665)]:
            ok = (self.barrier_left - self.width / 2.0 - np.where(self.kerb_left, KERB_W, 0.0)) >= TYRE_DEPTH + 0.5
            m = (self.s >= s0) & (self.s <= s1) & ok
            self.tyre_left |= m
            if (s0, s1) in [(245, 325), (2300, 2370), (2500, 2575), (2845, 3035), (4380, 4480), (4840, 5110)]:
                self.gravel_left |= m

        # Right-side outer protection & gravel traps (Raidillon crest, Les Combes 2, Speaker's Corner, Pouhon, Fagnes 2, Blanchimont)
        for s0, s1 in [(1140, 1210), (2375, 2435), (3170, 3255), (3680, 4000), (4560, 4640), (5780, 6140)]:
            ok = (self.barrier_right - self.width / 2.0 - np.where(self.kerb_right, KERB_W, 0.0)) >= TYRE_DEPTH + 0.5
            m = (self.s >= s0) & (self.s <= s1) & ok
            self.tyre_right |= m
            if (s0, s1) in [(3170, 3255), (3680, 4000), (4560, 4640), (5780, 6140)]:
                self.gravel_right |= m

    def dy_bank(self, lat):
        """Vertical offset (m) from centerline at lateral distance lat (+left, -right) due to corner banking."""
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

    def adaptive(self, idx, max_step=4.0, ang=1.5, dgrade=0.012, dwidth=0.06, extra=()):
        idx = [int(k) for k in idx]
        if len(idx) <= 2:
            return np.array(idx)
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

    def footprint(self, upto='barrier', extra=0.0):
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
        scale = self.length2d / 7004.0
        out = []
        for s_hint, sgn, label in CORNER_HINT_S:
            sc = int(round(s_hint * scale))
            lo, hi = sc - 35, sc + 35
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
