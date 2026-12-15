"""Dubai Circuit (Abu Dhabi / Yas Marina GP) 3D track geometry profile, banking, kerbs, runoff, and barriers.

Counter-clockwise 5.28 km 16-turn layout from OSM relation 19882715 with smooth F1 apex radii,
Turn 9 Marsa Corner positive banking (4.5 deg), 14 mm beveled kerbs on all 16 corners, Yas Blue
painted asphalt runoffs, and tight pit-wall corridor along the main straight.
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
from dubai_geo import BUILD  # noqa: E402
from track_profile_sanitize_nov26 import sanitize  # noqa: E402

STEP = 1.0
HEIGHT_SIGMA = 25.0
ENVELOPE_WINDOW = 151.0
MAX_GRADE = 0.06
KERB_W = 1.2
BARRIER_GAP = 0.8
ARMCO_H = 0.75
CONCRETE_H = 1.0
FENCE_TOP = 4.2
SIDEWALK = 0.8
TYRE_DEPTH = 0.75
TYRE_CLEAR = 0.50

# Official 16 Yas Marina corners approximate s stations (metres along s=0 Start/Finish CCW loop)
# Used to snap exact curvature-peak turnApexes in race order T1..T16
CORNER_HINT_S = [
    (255, +1, 'T01'),   # Left onto uphill sweep
    (491, +1, 'T02'),   # Left fast sweep
    (715, -1, 'T03'),   # Right uphill crest (pit exit merges here)
    (882, +1, 'T04'),   # Left kink before hairpin
    (1295, +1, 'T05'),  # Left North Hairpin
    (2512, +1, 'T06'),  # Left chicane entry
    (2582, -1, 'T07'),  # Right chicane exit onto 2nd DRS straight
    (2726, +1, 'T08'),  # Left fast kink
    (3600, +1, 'T09'),  # Left Marsa Corner (banked continuous sweeper)
    (3969, -1, 'T10'),  # Right Marina approach
    (4098, -1, 'T11'),  # Right Marina
    (4233, -1, 'T12'),  # Right Marina hairpin
    (4355, +1, 'T13'),  # Left entering Hotel Bridge
    (4466, +1, 'T14'),  # Left under Hotel Canopy
    (4768, -1, 'T15'),  # Right sweeping around Yas Marina
    (4988, -1, 'T16'),  # Right final corner onto Main Straight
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

        # Smooth OSM polyline slightly (3.2 m) and locally relax ultra-tight hairpins (T6/T7, T12)
        # so R >= ~12.5 m everywhere and inner kerbs/barriers never fold.
        xy = gauss_circ(xy, 3.2 / STEP)
        for _ in range(24):
            d_xy = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
            f_xy = d_xy / np.maximum(np.linalg.norm(d_xy, axis=1, keepdims=True), 1e-9)
            k_xy = np.abs(f_xy[:, 0] * np.roll(f_xy, -1, 0)[:, 1] - f_xy[:, 1] * np.roll(f_xy, -1, 0)[:, 0]) / STEP
            if k_xy.max() <= 0.078:
                break
            w_tight = np.clip(gauss_circ((k_xy > 0.068).astype(float), 10.0 / STEP) * 2.5, 0.0, 1.0)[:, None]
            xy = xy * (1.0 - w_tight) + gauss_circ(xy, 9.0 / STEP) * w_tight

        # Roll so s=0 stays closest to world origin (0, 0) on the Main Straight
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

        # --- Authentic Yas Marina elevation profile ---
        # Flat Start/Finish & Marina (~3.0 m), smooth rise through Turn 1-3 ridge (~5.5 m,
        # which also provides clean vertical separation above the Turn 1 Pit Exit Tunnel at y=-3.7 m),
        # gentle Abu Dhabi Hill & back-straight undulation (~3.4..5.2 m).
        raw = dem.sample(self.xz[:, 0], self.xz[:, 1])
        raw = np.clip(np.where(np.isfinite(raw), raw, 3.2), 2.8, 8.0)
        win = int(ENVELOPE_WINDOW / STEP) | 1
        opened = ndimage.maximum_filter1d(ndimage.minimum_filter1d(raw, win, mode='wrap'), win, mode='wrap')
        fit = gauss_circ(opened, HEIGHT_SIGMA / STEP)
        # Blend subtle real-world Turn 2-3 hill climb (+2.4 m peak around s=560 m) & Turn 1 bridge lift (+0.4 m)
        t23_hill = 2.4 * np.exp(-0.5 * ((self.s - 560.0) / 160.0) ** 2)
        t1_overpass = 0.55 * np.exp(-0.5 * ((self.s - 275.0) / 55.0) ** 2)
        t7_hill = 1.1 * np.exp(-0.5 * ((self.s - 2950.0) / 200.0) ** 2)
        fit = np.maximum(fit, 3.0) + t23_hill + t1_overpass + t7_hill
        # Keep main straight + pit zone flat near 3.0 m (from s=4880 through s=180)
        pit_flat_w = np.maximum(
            np.exp(-0.5 * (np.maximum(0.0, self.s - 180.0) / 35.0) ** 2) * (self.s < 400.0),
            np.exp(-0.5 * (np.maximum(0.0, 4880.0 - self.s) / 35.0) ** 2) * (self.s > 4600.0),
        )
        pit_flat_w = np.where((self.s <= 180.0) | (self.s >= 4880.0), 1.0, pit_flat_w)
        fit = fit * (1.0 - pit_flat_w) + 3.0 * pit_flat_w
        fit = gauss_circ(fit, 14.0 / STEP)
        for _ in range(30):
            g = np.abs(np.roll(fit, -1) - np.roll(fit, 1)) / (2 * STEP)
            if g.max() <= MAX_GRADE:
                break
            hot = gauss_circ((g > MAX_GRADE).astype(float), 8.0) > 1e-3
            fit = np.where(hot, gauss_circ(fit, 4.0), fit)

        # --- Track widths ---
        w = np.full(self.n, 13.8, float)
        w = np.where((self.s <= 320.0) | (self.s >= 4920.0), 15.0, w)     # Wide FIA Grade 1 Start/Finish straight
        w = np.where((self.s >= 1220.0) & (self.s <= 1380.0), 14.5, w)   # North Hairpin T5 overtaking width
        w = np.where((self.s >= 3920.0) & (self.s <= 4880.0), 13.0, w)   # Marina & Hotel technical sector
        self.width = gauss_circ(w, 16.0 / STEP)

        self.y_unsanitized = fit.copy()
        self.y = sanitize(fit, STEP, self.kappa, self.width / 2.0 + 0.5 * KERB_W,
                          name='DubaiCircuit', xz=self.xz, left=self.left)

        # --- Turn 9 Marsa Corner positive banking (smooth 0 -> 4.5 deg -> 0) ---
        # Positive bank_rad tilts LEFT (inner) edge down and RIGHT (outer) edge up: dy(lat) = -lat * sin(bank)
        t9_mask = np.clip((self.s - 3400.0) / 70.0, 0.0, 1.0) * np.clip((3800.0 - self.s) / 70.0, 0.0, 1.0)
        # Smoothstep
        t9_mask = t9_mask * t9_mask * (3.0 - 2.0 * t9_mask)
        self.bank = np.radians(4.5) * t9_mask  # radians

        # --- Corridor caps ---
        cs = corridor['samples']
        cs_s = np.array([q['s'] for q in cs]) / corridor['total'] * self.length2d
        cap_l = np.interp(self.s, cs_s, np.array([q['left'] for q in cs]), period=self.length2d)
        cap_r = np.interp(self.s, cs_s, np.array([q['right'] for q in cs]), period=self.length2d)
        self.cap_left, self.cap_right = cap_l, cap_r

        # --- Kerbs on ALL 16 corners (inner apex + exit kerbs) ---
        self.kerb_left = np.zeros(self.n, bool)
        self.kerb_right = np.zeros(self.n, bool)
        k = self.kappa
        for a, b in self.runs(np.abs(k) > 1.0 / 150.0):
            if b - a < 4:
                continue
            seg_k = k[np.arange(a, b + 1) % self.n]
            kmax = np.abs(seg_k).max()
            left_turn = seg_k.mean() > 0
            inner = self.kerb_left if left_turn else self.kerb_right
            outer = self.kerb_right if left_turn else self.kerb_left
            for i in range(a - 5, b + 6):
                inner[i % self.n] = True
            if kmax > 1.0 / 85.0:
                start = a + int((b - a) * 0.45)
                for i in range(start, b + 14):
                    outer[i % self.n] = True
        # Ensure Turn 9 Marsa long apex has continuous inside + exit kerbs and Turn 4/8 kinks have apex kerbs
        for s0, s1, side in [
            (225, 295, +1), (265, 325, -1),    # T1
            (460, 530, +1),                     # T2
            (685, 765, -1), (730, 800, +1),    # T3
            (860, 915, +1),                     # T4
            (1245, 1345, +1), (1310, 1390, -1),# T5 North Hairpin
            (2485, 2540, +1), (2555, 2615, -1),# T6-T7 Chicane
            (2700, 2765, +1),                   # T8
            (3490, 3750, +1), (3690, 3785, -1),# T9 Marsa Corner
            (3940, 4010, -1),                   # T10
            (4065, 4135, -1),                   # T11
            (4205, 4265, -1), (4245, 4305, +1),# T12
            (4325, 4390, +1),                   # T13
            (4435, 4505, +1), (4480, 4545, -1),# T14 Hotel exit
            (4735, 4805, -1), (4785, 4845, +1),# T15 Marina sweep
            (4960, 5025, -1), (5005, 5065, +1),# T16 Final corner
        ]:
            arr = self.kerb_left if side > 0 else self.kerb_right
            arr[np.arange(s0, s1 + 1) % self.n] = True
        for arr, capside in ((self.kerb_left, cap_l), (self.kerb_right, cap_r)):
            arr &= (capside - SIDEWALK - 0.3 - self.width / 2.0) > KERB_W + 0.35

        # --- Yas Marina runoff & barrier offsets ---
        # Default blue painted asphalt runoff margin beside track: 3.5 m on straights, wider at heavy braking corners
        gap_l = np.full(self.n, 3.6, float)
        gap_r = np.full(self.n, 3.6, float)

        # Keep right side (pit wall side, -1) tight along Pit Straight (s >= 4845 or s <= 210)
        # so the Pit Wall separates the track and Pit Lane cleanly without touching pit lane!
        pit_wall_core = (self.s >= 4855.0) | (self.s <= 205.0)
        pit_wall_pad = (self.s >= 4835.0) | (self.s <= 220.0)
        gap_r = np.where(pit_wall_pad, 0.90, gap_r)

        # Keep Marina & Hotel section (s=4300..4840) compact so Hotel towers and Marina yachts sit close to track
        hotel_marina = (self.s >= 4310.0) & (self.s <= 4835.0)
        gap_l = np.where(hotel_marina, 2.2, gap_l)
        gap_r = np.where(hotel_marina, 2.2, gap_r)

        # Keep inside of Turn 2-3 (left side s=270..735) bounded so the pit exit road can climb alongside
        pit_exit_side = (self.s >= 275.0) & (self.s <= 725.0)
        gap_l = np.where(pit_exit_side, 2.4, gap_l)

        gap_l = gauss_circ(gap_l, 8.0)
        gap_r = gauss_circ(gap_r, 8.0)
        gap_r = np.where(pit_wall_core, np.minimum(gap_r, 0.90), gap_r)

        MAX_BARRIER_HALF = 26.0

        def offs(kerb, gap_arr):
            o = self.width / 2.0 + np.where(kerb, KERB_W, 0.0) + gap_arr
            o = np.minimum(o, np.minimum(np.maximum(cap_l, self.width / 2.0 + 2.0), MAX_BARRIER_HALF))
            return o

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

        # Signature wide Yas Blue corner runoff bays on outside of major braking zones
        pocket_r = np.zeros(self.n)
        for s_c, extra_m, sig_m in (
            (265.0, 14.0, 22.0),   # T1 braking & apex runoff (north-east)
            (490.0, 6.0, 18.0),    # T2 outside runoff
            (1295.0, 15.0, 26.0),  # T5 North Hairpin giant Yas Blue bowl
            (2512.0, 14.0, 22.0),  # T6 heavy braking runoff (end of 1.2 km DRS straight)
            (3590.0, 12.5, 55.0),  # T9 Marsa Corner wide sweeping Yas Blue runoff
            (4360.0, 3.5, 16.0),   # T13 Hotel entry outside
            (4470.0, 4.5, 16.0),   # T14 Hotel exit outside
        ):
            ds = np.abs(self.s - s_c)
            ds = np.minimum(ds, self.length2d - ds)
            pocket_r = np.maximum(pocket_r, extra_m * np.exp(-0.5 * (ds / sig_m) ** 2))
        pocket_r = np.where(pit_wall_pad, 0.0, pocket_r)

        pocket_l = np.zeros(self.n)
        for s_c, extra_m, sig_m in (
            (725.0, 8.0, 22.0),    # T3 outside runoff
            (2582.0, 9.0, 20.0),   # T7 chicane exit outside
            (3975.0, 8.0, 22.0),   # T10 Marina outside
            (4233.0, 10.5, 20.0),  # T12 Marina braking runoff
            (4770.0, 7.0, 20.0),   # T15 Marina outside
            (4990.0, 10.0, 22.0),  # T16 Final corner braking runoff
        ):
            ds = np.abs(self.s - s_c)
            ds = np.minimum(ds, self.length2d - ds)
            pocket_l = np.maximum(pocket_l, extra_m * np.exp(-0.5 * (ds / sig_m) ** 2))
        pocket_l = np.where(pit_exit_side, 0.0, pocket_l)

        cap_r_max = np.minimum(cap_r - SIDEWALK - 0.3, MAX_BARRIER_HALF)
        cap_l_max = np.minimum(cap_l - SIDEWALK - 0.3, MAX_BARRIER_HALF)
        self.barrier_right = np.minimum(self.barrier_right + pocket_r, np.maximum(self.barrier_right, cap_r_max))
        self.barrier_left = np.minimum(self.barrier_left + pocket_l, np.maximum(self.barrier_left, cap_l_max))
        self.barrier_right = np.where(pit_wall_core, np.minimum(self.barrier_right, self.width / 2.0 + 0.90), self.barrier_right)

        # Global non-adjacent centerline separation clamp (e.g. T6-T7 / T12-T13 / back-to-back sections)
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

        # Clamp inner-bend barrier radius to avoid inner perimeter folding on tight corners
        _dl = np.roll(self.left, -1, 0) - np.roll(self.left, 1, 0)
        _k_mesh = -np.sum(_dl * self.fwd, axis=1) / (2.0 * STEP)
        for _side, _attr, _sep in ((+1, 'barrier_left', sep_cap_l), (-1, 'barrier_right', sep_cap_r)):
            _kin = maximum_filter1d(np.maximum(np.maximum(_side * _k_mesh, _side * self.kappa), 0.0), size=5, mode='wrap')
            _bar = getattr(self, _attr)
            _lim = np.maximum(5.0, 0.84 / np.maximum(_kin, 1e-4))
            _bar = np.minimum(_bar, _lim)
            _bar = np.minimum(gauss_circ(_bar, 1.0), np.minimum(np.maximum(5.0, 0.86 / np.maximum(_kin, 1e-4)), _sep))
            setattr(self, _attr, np.minimum(_bar, MAX_BARRIER_HALF))

        self._tyre_walls()
        self.barrier_left = np.minimum(self.barrier_left, sep_cap_l)
        self.barrier_right = np.minimum(self.barrier_right, sep_cap_r)
        self.barrier_override = {}
        self.barrier_override_n = {}
        self.length3d = float(np.sum(np.sqrt(np.sum(np.diff(np.vstack([self.xz, self.xz[:1]]), axis=0) ** 2, 1) +
                                             np.diff(np.concatenate([self.y, self.y[:1]])) ** 2)))

    def _tyre_walls(self):
        """Mark Tecpro / tyre barrier segments on outsides of braking/high-speed corners."""
        self.tyre_left = np.zeros(self.n, bool)
        self.tyre_right = np.zeros(self.n, bool)
        # Right-side tyre/Tecpro zones (outside of left turns T1, T5, T6, T9, T13/T14)
        for s0, s1 in [(230, 310), (1245, 1365), (2490, 2555), (3480, 3740), (4345, 4495)]:
            ok = (self.barrier_right - self.width / 2.0 - np.where(self.kerb_right, KERB_W, 0.0)) >= TYRE_DEPTH + 0.4
            m = (self.s >= s0) & (self.s <= s1) & ok
            self.tyre_right |= m
        # Left-side tyre/Tecpro zones (outside of right turns T3, T7, T12, T16)
        for s0, s1 in [(700, 770), (2565, 2615), (4205, 4270), (4960, 5040)]:
            ok = (self.barrier_left - self.width / 2.0 - np.where(self.kerb_left, KERB_W, 0.0)) >= TYRE_DEPTH + 0.4
            m = (self.s >= s0) & (self.s <= s1) & ok
            self.tyre_left |= m

    def dy_bank(self, lat):
        """Vertical offset (m) from centerline at lateral distance lat (+left, -right) due to Turn 9 banking."""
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
        ov = self.barrier_override.get(side)
        if ov:
            for k, i in enumerate(idx):
                ii = int(i)
                if ii in ov:
                    # barrier_override stores 2D xz; evaluate height smoothly
                    pass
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
        idx = np.arange(self.n)
        x = np.interp(ss, self.s, self.xz[:, 0], period=self.length2d)
        z = np.interp(ss, self.s, self.xz[:, 1], period=self.length2d)
        y = np.interp(ss, self.s, self.y, period=self.length2d)
        return np.stack([x, y, z], -1)

    def turn_apexes(self):
        k = np.abs(gauss_circ(self.kappa, 3.0))
        scale = self.length2d / 5283.6
        out = []
        for s_hint, sgn, label in CORNER_HINT_S:
            sc = int(round(s_hint * scale))
            lo, hi = sc - 35, sc + 35
            win = np.arange(lo, hi + 1) % self.n
            # Prefer matching turn direction peak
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
