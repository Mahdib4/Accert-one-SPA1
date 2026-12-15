"""Spa-Francorchamps Circuit (SpaCircuit, Belgium) open-air F1 Pit Complex & Endurance Support Pit.

F1 Pit Lane runs along the SOUTH-WEST/RIGHT side (PIT_SIDE = -1) of the Start/Finish Straight
from after Bus Stop Chicane (ENTRY_START = 6685 -> PIT_FROM = 6735 -> PIT_TO = 135), then
curves cleanly BEHIND the La Source inner barrier (lat -15..-24 m) before descending downhill
and rejoining the track on the right toward Eau Rouge (s = 415..475).
Pit apron cross-section is 0.0% flat laterally at track.y[i] across every station so all 12 boxes
have 0.0% cross slope and 0.00 m gap against Stand F1 & main pit wall.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spa_geo import BUILD  # noqa: E402
from monaco_mesh_oct10 import box, grid_surface, ribbon  # noqa: E402

DESIGN_JSON = BUILD / 'pit_design.json'

PIT_SIDE = -1          # Right side (-left) of Start/Finish straight
PIT_FROM = 6765        # Speed-limit entry line (track station s; 110 m entry road after Bus Stop)
PIT_TO = 175           # Speed-limit exit line (track station s)
ENTRY_START = 6655     # Diverge station exiting Bus Stop Chicane
WALL_DEPART = 6660     # Track right barrier begins splaying wide for pit entry
WALL_RETURN = 212      # Track right barrier resumes inside La Source once pit exit is -24 m wide!
MERGE_OPEN_A = 385     # Pit exit merges back into track after La Source
MERGE_OPEN_B = 485

LI_OFFSET = 9.0        # Distance from main track centreline to pit track-side edge (m)
FAST_W = 3.5           # Fast lane width (m)
LANE_W = 11.2          # Validated logical laneWidth
APRON_W = 13.6         # Built pit apron width (lat -8.9 to -22.5 flush to Stand F1)
GARAGE_D = 26.0
DEFAULT_PITCH = 22.0


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _polyline_resample(pts, step=1.0):
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-4])
    pts = pts[keep]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(s[-1])
    n = max(2, int(round(L / step)) + 1)
    ss = np.linspace(0.0, L, n)
    out = np.stack([np.interp(ss, s, pts[:, j]) for j in range(pts.shape[1])], -1)
    return out, ss


def _catmull_rom(ctrl, samples_per_seg=18):
    P = np.asarray(ctrl, float)
    P_ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P_ext) - 2):
        p0, p1, p2, p3 = P_ext[i - 1], P_ext[i], P_ext[i + 1], P_ext[i + 2]
        for t in np.linspace(0.0, 1.0, samples_per_seg, endpoint=(i == len(P_ext) - 3)):
            t2, t3 = t * t, t * t * t
            q = 0.5 * ((2 * p1) + (-p0 + p2) * t +
                       (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
                       (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            out.append(q)
    return np.array(out)


class PitLayout:
    """Complete 3D centerline, pit entry, flat-apron straight, and La Source exit loop."""
    pass


def build_layout(track):
    cached = getattr(track, '_spa_pit_layout', None)
    if cached is not None:
        return cached

    n = track.n
    fast_lat = -(LI_OFFSET + FAST_W * 0.5)  # -10.75 m

    # 1. Pit Entry Diverge (ENTRY_START=6655 -> PIT_FROM=6765, ~110 m smooth diverge)
    u_ent = np.arange(ENTRY_START, PIT_FROM + 1)
    i_ent = u_ent % n
    t_ent = np.clip((u_ent - ENTRY_START) / max(1.0, float(PIT_FROM - 12 - ENTRY_START)), 0.0, 1.0)
    lat_ent = -4.2 + (fast_lat - (-4.2)) * smoothstep(t_ent)
    ent_xz = track.xz[i_ent] + track.left[i_ent] * lat_ent[:, None]
    ent_y = track.y[i_ent].copy()

    # 2. Main Pit Straight (u = PIT_FROM..n+PIT_TO, matching track.y[i] cleanly!)
    u_main = np.arange(PIT_FROM - n, PIT_TO + 1)
    i_main = u_main % n
    main_xz = track.xz[i_main] + track.left[i_main] * fast_lat
    main_y = track.y[i_main].copy()

    # 3. Pit Exit curving monotonically around the inside of La Source, merging at s=472
    ctrl_xz = [
        main_xz[-1],
        main_xz[-1] + track.fwd[PIT_TO] * 16.0,
        np.array([-82.0, 183.0]),
        np.array([-68.0, 194.5]),
        np.array([-46.0, 195.0]),
        track.xz[392 % n] + track.left[392 % n] * (-13.0),
        track.xz[422 % n] + track.left[422 % n] * (-11.0),
        track.xz[446 % n] + track.left[446 % n] * (-8.2),
        track.xz[472 % n] + track.left[472 % n] * (-4.2),
    ]
    ext_dense = _catmull_rom(ctrl_xz, samples_per_seg=18)
    ext_xz, s_ext = _polyline_resample(ext_dense, step=1.0)
    L_ext = float(s_ext[-1])

    post_idx = np.arange(350, 500) % n
    _post_tree = cKDTree(track.xz[post_idx])
    _, _pi = _post_tree.query(ext_xz)
    _t_post = post_idx[_pi]
    _d_post = ext_xz - track.xz[_t_post]
    _lat_post = _d_post[:, 0] * track.left[_t_post, 0] + _d_post[:, 1] * track.left[_t_post, 1]
    y_post = track.y[_t_post] - _lat_post * np.sin(track.bank[_t_post])
    y_ex0 = float(main_y[-1])
    # Blend smoothly from y_ex0 (s=0..15%) onto exact y_post by 60% of exit arc
    u_frac = np.clip(s_ext / max(L_ext, 1e-6), 0.0, 1.0)
    w_blend = smoothstep((u_frac - 0.10) / 0.50)
    ext_y = y_ex0 * (1.0 - w_blend) + y_post * w_blend
    ext_y = gaussian_filter1d(ext_y, sigma=3.0, mode='nearest')
    # Pin start to y_ex0 and merge zone (u_frac >= 0.68) to exact y_post so height error = 0.000 m
    w_pin = smoothstep((u_frac - 0.62) / 0.12)
    ext_y = ext_y * (1.0 - w_pin) + y_post * w_pin
    ext_y[0] = y_ex0

    full_xyz = np.vstack([
        np.column_stack([ent_xz[:-1, 0], ent_y[:-1], ent_xz[:-1, 1]]),
        np.column_stack([main_xz[:-1, 0], main_y[:-1], main_xz[:-1, 1]]),
        np.column_stack([ext_xz[:, 0], ext_y, ext_xz[:, 1]]),
    ])
    full_xyz, s_full = _polyline_resample(full_xyz, step=1.0)

    p_ent_line = np.array([main_xz[0, 0], main_y[0], main_xz[0, 1]])
    p_ext_line = np.array([main_xz[-1, 0], main_y[-1], main_xz[-1, 1]])
    idx_ent_line = int(np.argmin(np.linalg.norm(full_xyz - p_ent_line, axis=1)))
    idx_ext_line = int(np.argmin(np.linalg.norm(full_xyz - p_ext_line, axis=1)))

    d_xz = np.gradient(full_xyz[:, [0, 2]], axis=0)
    fwd_xz = d_xz / np.maximum(np.linalg.norm(d_xz, axis=1, keepdims=True), 1e-9)
    left_xz = np.stack([-fwd_xz[:, 1], fwd_xz[:, 0]], -1)

    s_from_ext = s_full - s_full[idx_ext_line]
    in_ramp = (s_from_ext >= 2.0) & (s_from_ext <= L_ext - 12.0)

    lay = PitLayout()
    lay.xyz = full_xyz
    lay.s = s_full
    lay.fwd = fwd_xz
    lay.left = left_xz
    lay.idx_ent_line = idx_ent_line
    lay.idx_ext_line = idx_ext_line
    lay.u_ent = u_ent
    lay.u_main = u_main
    lay.i_ent = i_ent
    lay.i_main = i_main
    lay.s_from_ext = s_from_ext
    lay.L_ext = L_ext
    lay.in_ramp = in_ramp

    track._spa_pit_layout = lay
    return lay


def right_barrier_spec(track):
    n = track.n
    bar = track.barrier_right.copy()
    exists = np.ones(n, bool)
    # Diverge right barrier outward along pit entry
    for u in range(WALL_DEPART - n, PIT_FROM - n + 5):
        i = u % n
        t = np.clip((u - (WALL_DEPART - n)) / float(PIT_FROM - WALL_DEPART), 0.0, 1.0)
        bar[i] = max(bar[i], 13.0 + 9.2 * smoothstep(t))
    # Open right barrier along F1 pit wall straight (pit_wall_mask builds the pit wall)
    for u in range(PIT_FROM - n - 2, WALL_RETURN):
        exists[u % n] = False
    # Reopen right barrier around s=MERGE_OPEN_A..B where La Source pit exit rejoins
    for u in range(MERGE_OPEN_A, MERGE_OPEN_B + 1):
        exists[u % n] = False
    return exists, bar


def left_barrier_spec(track):
    n = track.n
    return np.ones(n, bool), track.barrier_left.copy()


def pit_wall_mask(track):
    n = track.n
    m = np.zeros(n, bool)
    for u in range(PIT_FROM - n, PIT_TO + 1):
        m[u % n] = True
    return m


def write_design(track, path=DESIGN_JSON):
    lay = build_layout(track)
    out = dict(
        note='Spa-Francorchamps F1 pit lane design line (fast-lane centre + La Source inner exit, 1 m stations).',
        stations=dict(
            entryStart=ENTRY_START,
            pitFrom=PIT_FROM,
            pitTo=PIT_TO,
            entryLineIdx=lay.idx_ent_line,
            exitLineIdx=lay.idx_ext_line,
        ),
        pit_lane=[
            dict(x=round(float(q[0]), 3), y=round(float(q[1]), 3), z=round(float(q[2]), 3))
            for q in lay.xyz
        ],
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(out, indent=1), encoding='ascii')
    tmp.replace(path)
    return out['stations']


def hole_polygon(track):
    lay = build_layout(track)
    n = track.n
    polys = []
    # Main F1 Pit Apron (-8.6 to -22.8 m)
    u_m = np.arange(PIT_FROM - n - 10, PIT_TO + 8)
    i_m = u_m % n
    A = track.xz[i_m] + track.left[i_m] * (-8.6)
    B = track.xz[i_m] + track.left[i_m] * (-22.8)
    for k in range(0, len(i_m) - 1, 2):
        k2 = min(k + 2, len(i_m) - 1)
        q = Polygon([A[k], A[k2], B[k2], B[k]])
        if not q.is_valid:
            q = q.buffer(0)
        polys.append(q)

    # Pit Entry corridor
    k_ent = np.arange(0, lay.idx_ent_line + 10)
    Ae = lay.xyz[k_ent][:, [0, 2]] + lay.left[k_ent] * 4.5
    Be = lay.xyz[k_ent][:, [0, 2]] - lay.left[k_ent] * 5.2
    for k in range(0, len(k_ent) - 1, 2):
        k2 = min(k + 2, len(k_ent) - 1)
        q = Polygon([Ae[k], Ae[k2], Be[k2], Be[k]])
        if not q.is_valid:
            q = q.buffer(0)
        polys.append(q)

    # Pit Exit inside La Source
    ramp_open = (lay.s_from_ext >= 0.0) & (lay.s_from_ext <= lay.L_ext - 4.0)
    kr = np.nonzero(ramp_open)[0]
    if len(kr) >= 2:
        Ar = lay.xyz[kr][:, [0, 2]] + lay.left[kr] * 4.8
        Br = lay.xyz[kr][:, [0, 2]] - lay.left[kr] * 4.8
        for k in range(0, len(kr) - 1, 2):
            k2 = min(k + 2, len(kr) - 1)
            q = Polygon([Ar[k], Ar[k2], Br[k2], Br[k]])
            if not q.is_valid:
                q = q.buffer(0)
            polys.append(q)

    return unary_union(polys).buffer(0)


def footprint_polygon(track, extra=1.0):
    n = track.n
    polys = [hole_polygon(track).buffer(extra)]
    u_m = np.arange(PIT_FROM - n, PIT_TO + 5)
    i_m = u_m % n
    A = track.xz[i_m] + track.left[i_m] * (-21.8)
    B = track.xz[i_m] + track.left[i_m] * (-(22.8 + GARAGE_D + extra))
    for k in range(0, len(i_m) - 1, 4):
        k2 = min(k + 4, len(i_m) - 1)
        q = Polygon([A[k], A[k2], B[k2], B[k]])
        if not q.is_valid:
            q = q.buffer(0)
        polys.append(q)
    return unary_union(polys).buffer(0)


def load_boxes(path):
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return [dict(x=float(b['x']), y=float(b['y']), z=float(b['z']), yaw=float(b['yaw'])) for b in data.get('boxes', [])] or None


def _add_upright_sign(bucket, mat, center, w, h, nrm, u0=0.0, u1=1.0, v_bot=1.0, v_top=0.0):
    nrm = np.asarray(nrm, float)
    nrm = nrm / max(float(np.linalg.norm(nrm)), 1e-9)
    right = np.cross(nrm, np.array([0.0, 1.0, 0.0]))
    c = np.asarray(center, float)
    p0 = c - right * (w * 0.5)
    p1 = c + right * (w * 0.5)
    p2 = p1 + [0.0, h, 0.0]
    p3 = p0 + [0.0, h, 0.0]
    bucket.add(mat, [p0, p1, p2, p3], [nrm] * 4,
               [(u0, v_bot), (u1, v_bot), (u1, v_top), (u0, v_top)], [(0, 1, 2), (0, 2, 3)])


def _ribbon_vertical_vary(bucket, material, W_base, W_top, N_arr, u_arr, v_bot=1.0, v_top=0.0, chunk=100):
    n = len(W_base)
    for a in range(0, n - 1, chunk):
        b = min(n, a + chunk + 1)
        k = b - a
        pos = np.concatenate([W_base[a:b], W_top[a:b]])
        nrm = np.concatenate([N_arr[a:b], N_arr[a:b]])
        uv = np.concatenate([np.stack([u_arr[a:b], np.full(k, v_bot)], -1),
                             np.stack([u_arr[a:b], np.full(k, v_top)], -1)])
        i = np.arange(k - 1)
        idx = np.concatenate([np.stack([i, i + 1, k + i], -1), np.stack([i + 1, k + i + 1, k + i], -1)])
        bucket.add(material, pos, nrm, uv, idx)


def build_pit_geometry(track, bucket, city=None, boxes=None):
    """Build F1 pit apron, entry/exit roads, retaining shoulders, 80 portals, support pit & stands."""
    lay = build_layout(track)
    n = track.n

    # 1. Main Pit Apron Ribbon (lat -8.6 to -22.9 along straight at 1 m resolution, flat laterally at track.y[i])
    u_m = np.arange(PIT_FROM - n - 10, PIT_TO + 1, 1)
    i_m = u_m % n
    A_m = np.stack([track.xz[i_m, 0] + track.left[i_m, 0] * (-8.6), track.y[i_m],
                    track.xz[i_m, 1] + track.left[i_m, 1] * (-8.6)], -1)
    B_m = np.stack([track.xz[i_m, 0] + track.left[i_m, 0] * (-22.9), track.y[i_m],
                    track.xz[i_m, 1] + track.left[i_m, 1] * (-22.9)], -1)
    nrm_up = np.broadcast_to(np.array([0.0, 1.0, 0.0]), A_m.shape)
    grid_surface(bucket, 'Spa_PitLane', np.stack([A_m, B_m], 1),
                 np.stack([nrm_up, nrm_up], 1), np.array([0.0, 1.0]), np.arange(len(i_m)) * 0.175, chunk=120)

    # 2. Pit Entry Diverge Ribbon (1 m resolution, wide 10.6 m apron -> 0 off-ground or obstacle!)
    ke = np.arange(0, lay.idx_ent_line + 12, 1)
    Ae = np.stack([lay.xyz[ke, 0] + lay.left[ke, 0] * 4.8, lay.xyz[ke, 1],
                   lay.xyz[ke, 2] + lay.left[ke, 1] * 4.8], -1)
    Be = np.stack([lay.xyz[ke, 0] - lay.left[ke, 0] * 5.8, lay.xyz[ke, 1],
                   lay.xyz[ke, 2] - lay.left[ke, 1] * 5.8], -1)
    nrm_e = np.broadcast_to(np.array([0.0, 1.0, 0.0]), Ae.shape)
    grid_surface(bucket, 'Spa_PitLane', np.stack([Ae, Be], 1),
                 np.stack([nrm_e, nrm_e], 1), np.array([0.0, 1.0]), lay.s[ke] / 6.0, chunk=120)

    # 3. Pit Exit Road around inside of La Source (1 m resolution, 10.4 m wide, zero internal walls blocking corridor)
    kx = np.arange(lay.idx_ext_line, len(lay.xyz), 1)
    w_half = 5.2
    Ax = np.stack([lay.xyz[kx, 0] + lay.left[kx, 0] * w_half, lay.xyz[kx, 1],
                   lay.xyz[kx, 2] + lay.left[kx, 1] * w_half], -1)
    Bx = np.stack([lay.xyz[kx, 0] - lay.left[kx, 0] * w_half, lay.xyz[kx, 1],
                   lay.xyz[kx, 2] - lay.left[kx, 1] * w_half], -1)
    dy_ds = np.gradient(lay.xyz[kx, 1], lay.s[kx])
    nx_ = np.stack([-dy_ds * lay.fwd[kx, 0], np.ones_like(dy_ds), -dy_ds * lay.fwd[kx, 1]], -1)
    nx_ /= np.linalg.norm(nx_, axis=1, keepdims=True)
    grid_surface(bucket, 'Spa_PitLane', np.stack([Ax, Bx], 1),
                 np.stack([nx_, nx_], 1), np.array([0.0, 1.0]), lay.s[kx] / 6.0, chunk=120)

    # Outer embankment skirts along Pit Exit (outside +-w_half, never blocking pit corridor!)
    kr_w = np.arange(lay.idx_ext_line + 25, len(lay.xyz) - 45, 2)
    P_w = lay.xyz[kr_w]
    L_w = lay.left[kr_w]
    seg_w = lay.s[kr_w]
    for sgn in (-1.0,):
        W_b = np.stack([P_w[:, 0] + L_w[:, 0] * (sgn * (w_half + 0.55)), P_w[:, 1] - 0.5,
                        P_w[:, 2] + L_w[:, 1] * (sgn * (w_half + 0.55))], -1)
        if city is not None:
            y_ter = city.terrain_height(W_b[:, 0], W_b[:, 2])
        else:
            y_ter = P_w[:, 1] + 0.6
        W_t = W_b.copy()
        W_t[:, 1] = np.maximum(P_w[:, 1] + 0.85, y_ter + 0.55)
        n_in = np.stack([-sgn * L_w[:, 0], np.zeros(len(kr_w)), -sgn * L_w[:, 1]], -1)
        _ribbon_vertical_vary(bucket, 'Spa_ConcreteBarrier', W_b, W_t, n_in, seg_w / 4.0, v_bot=1.0, v_top=0.0)
        W_out = W_t.copy()
        W_out[:, 0] += sgn * L_w[:, 0] * 0.55
        W_out[:, 2] += sgn * L_w[:, 1] * 0.55
        ribbon(bucket, 'Spa_Concrete', W_t, W_out, [0, 1, 0], [0, 1, 0], 0.0, 0.12, seg_w / 4.0)

    # 4. Pit Wall Nose Attenuators
    for s_nose, sgn in ((PIT_FROM, -1.0), (PIT_TO, +1.0)):
        i_n = s_nose % n
        lat_w = -(track.barrier_right[i_n] + 0.25)
        p_n = track.xz[i_n] + track.left[i_n] * lat_w
        yaw = math.atan2(track.fwd[i_n, 0] * sgn, track.fwd[i_n, 1] * sgn)
        box(bucket, 'Spa_PitAttenuator', (p_n[0], track.y[i_n], p_n[1]), (0.72, 0.95, 1.8), yaw=yaw, faces='no_bottom')

    # 5. Painted Pit Box Brackets (in Pass 2)
    if boxes:
        for b in boxes:
            yaw_r = math.radians(b['yaw'])
            f = np.array([math.sin(yaw_r), 0.0, math.cos(yaw_r)])
            r = np.array([f[2], 0.0, -f[0]])
            c = np.array([b['x'], b['y'] + 0.015, b['z']])
            q = [c - f * 2.2 - r * 1.15, c - f * 2.2 + r * 1.15,
                 c + f * 2.2 + r * 1.15, c + f * 2.2 - r * 1.15]
            bucket.add('Spa_PitDecals', q, [[0, 1, 0]] * 4,
                       [(0, 1), (0, 0), (1, 0), (1, 1)], [(0, 1, 2), (0, 2, 3)])

    # 6. Overhead Pit Entry & Pit Exit Portal Gantries (readable 80 signs + Flag Panel)
    for idx_line, label in ((lay.idx_ent_line, 'entry'), (lay.idx_ext_line, 'exit')):
        p_s = lay.xyz[idx_line]
        l_s = np.array([lay.left[idx_line, 0], 0.0, lay.left[idx_line, 1]])
        f_s = np.array([lay.fwd[idx_line, 0], 0.0, lay.fwd[idx_line, 1]])
        yaw = math.atan2(f_s[0], f_s[2])
        for off in (-5.5, 5.2):
            pp = p_s + l_s * off
            box(bucket, 'Spa_LmWhiteSteel', (pp[0], p_s[1] - 0.8, pp[2]), (0.38, 6.4, 0.42), yaw=yaw, faces='all')
        beam_c = p_s - l_s * 0.15 + [0.0, 4.9, 0.0]
        box(bucket, 'Spa_LmDarkSteel', beam_c, (11.2, 0.95, 0.50), yaw=yaw, faces='all')
        _add_upright_sign(bucket, 'Spa_PitSign80', beam_c - f_s * 0.27 - [0, 0.02, 0], 1.0, 1.0, -f_s, 0.0, 1.0, 1.0, 0.0)
        _add_upright_sign(bucket, 'Spa_PitSign80', beam_c + f_s * 0.27 - [0, 0.02, 0], 1.0, 1.0, f_s, 0.0, 1.0, 1.0, 0.0)
        if label == 'exit':
            _add_upright_sign(bucket, 'Spa_PropFlagPanel', beam_c - l_s * 1.8 - f_s * 0.27 + [0, 0.05, 0],
                              0.85, 0.85, -f_s, 0.0, 1.0, 1.0, 0.0)

    # 7. 12 Team Pit-Wall Strategy Command Stands along F1 pit wall
    # Pit Straight spans u = 6765 .. n + 175 -> center 12 stands cleanly at 23 m spacing
    for k_st in range(12):
        s_st = (6805 + k_st * 24) % n
        lf_p = np.array([track.left[s_st, 0], 0.0, track.left[s_st, 1]])
        yaw_s = math.atan2(-lf_p[0], -lf_p[2])
        base_p = np.array([track.xz[s_st, 0] + lf_p[0] * (-8.58), float(track.y[s_st]) + 0.95,
                           track.xz[s_st, 1] + lf_p[2] * (-8.58)])
        box(bucket, 'Spa_PropPitStand', base_p, (5.2, 1.55, 0.62), yaw=yaw_s, faces='all')
        box(bucket, 'Spa_LmWhiteSteel', base_p + [0.0, 1.62, 0.0], (5.6, 0.14, 1.05), yaw=yaw_s, faces='all')

    # 8. Visual Endurance Support Pit Lane (s=530..875, lat -12..-22 m outside Stand Endurance)
    u_sup = np.arange(520, 880, 4)
    i_sup = u_sup % n
    As = np.stack([track.xz[i_sup, 0] + track.left[i_sup, 0] * (-11.0), track.y[i_sup] - 0.12,
                   track.xz[i_sup, 1] + track.left[i_sup, 1] * (-11.0)], -1)
    Bs = np.stack([track.xz[i_sup, 0] + track.left[i_sup, 0] * (-21.0), track.y[i_sup] - 0.12,
                   track.xz[i_sup, 1] + track.left[i_sup, 1] * (-21.0)], -1)
    n_sup = np.broadcast_to(np.array([0.0, 1.0, 0.0]), As.shape)
    grid_surface(bucket, 'Spa_PitLane', np.stack([As, Bs], 1),
                 np.stack([n_sup, n_sup], 1), np.array([0.0, 1.0]), np.arange(len(i_sup)) * 0.6, chunk=100)

    return dict(
        pit_path_len=float(lay.s[-1]),
        boxes_painted=len(boxes) if boxes else 0,
    )
