"""Dubai Circuit (Abu Dhabi / Yas Marina GP) pit complex + underground Pit Exit Tunnel.

Pit lane runs along the SOUTH/RIGHT side (PIT_SIDE = -1) of the Main Straight from Turn 16 exit
through a dead-flat 361 m pit-box straight, then dives underground through a concrete Pit Exit
Tunnel passing directly beneath Turn 1 (7.7 m vertical separation) and climbs inside Turn 2 to
merge smoothly on the LEFT side approaching Turn 3.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import Polygon
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dubai_geo import BUILD  # noqa: E402
from monaco_mesh_oct10 import box, grid_surface, ribbon  # noqa: E402

DESIGN_JSON = BUILD / 'pit_design.json'

PIT_SIDE = -1          # South/Right side of Main Straight
PIT_FROM = 5095        # Speed-limit entry line (track station s)
PIT_TO = 140           # Speed-limit exit line (track station s)
ENTRY_START = 4990     # Diverge station before T16 exit (~105 m entry road)
WALL_DEPART = 4995     # Where main track right barrier begins splaying for pit entry
WALL_RETURN = 232      # Where main track right barrier returns over tunnel portal

LI_OFFSET = 9.0        # Distance from main track centreline to pit track-side asphalt edge (m)
FAST_W = 3.5           # Fast lane width (m)
LANE_W = 11.2          # Validated logical laneWidth (boxLateral=4.2 + 1.3 <= 11.2 - 1.75)
APRON_W = 14.2         # Built flat pit apron width (lat -9.0 to -23.2 flush to Pit Building)
GARAGE_D = 26.0        # Pit Building depth (lat -23.2 to -49.2)
GARAGE_H = 5.2
TUNNEL_HALF_W = 4.6    # Tunnel interior half-width (9.2 m clear width; wall inner faces at +-4.6 m)
TUNNEL_H = 5.8         # Tunnel clear ceiling height above floor (m)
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
    """Complete 3D centerline, open ramps, underground tunnel, and main pit apron geometry."""
    pass


def build_layout(track):
    cached = getattr(track, '_dubai_pit_layout', None)
    if cached is not None:
        return cached

    n = track.n
    u_ent = np.arange(ENTRY_START, PIT_FROM + 1)
    i_ent = u_ent % n
    t_ent = np.clip((u_ent - ENTRY_START) / max(1.0, float(PIT_FROM - 15 - ENTRY_START)), 0.0, 1.0)
    fast_lat = -(LI_OFFSET + FAST_W * 0.5)  # -10.75 m (right of track)
    lat_ent = -4.2 + (fast_lat - (-4.2)) * smoothstep(t_ent)
    ent_xz = track.xz[i_ent] + track.left[i_ent] * lat_ent[:, None]
    ent_y = track.y[i_ent].copy()

    u_main = np.arange(PIT_FROM - n, PIT_TO + 1)
    i_main = u_main % n
    main_xz = track.xz[i_main] + track.left[i_main] * fast_lat
    main_y = np.full(len(u_main), 3.00, float)

    p_exit_line = main_xz[-1]
    f0 = track.fwd[PIT_TO]
    l0 = track.left[PIT_TO]
    p_merge_start = track.xz[645] + track.left[645] * (track.barrier_left[645] + 4.0)
    p_merge_mid = track.xz[685] + track.left[685] * 6.2
    p_merge_end = track.xz[722] + track.left[722] * 3.8
    ctrl_xz = np.array([
        p_exit_line,
        p_exit_line + f0 * 35.0,
        p_exit_line + f0 * 78.0 - l0 * 2.0,
        [264.0, 26.5],
        [270.0, 39.5],    # Turning north before Turn 1
        [265.0, 53.0],    # Crossing UNDER Turn 1 (~255, 58)
        [249.5, 65.5],    # Emerging under Turn 1 inner shoulder
        [235.5, 82.0],    # Inside Turn 2 tunnel exit portal
        [220.0, 128.0],   # Climbing inside Turn 2
        [204.0, 195.0],
        [182.0, 250.0],
        [142.0, 282.0],
        p_merge_start,
        p_merge_mid,
        p_merge_end,
    ], float)
    ext_dense = _catmull_rom(ctrl_xz, samples_per_seg=20)
    ext_xz, s_ext = _polyline_resample(ext_dense, step=1.0)
    L_ext = float(s_ext[-1])

    from scipy.spatial import cKDTree
    _tr_tree = cKDTree(track.xz)
    _, _ext_tidx = _tr_tree.query(ext_xz)
    s_merge0 = float(np.linalg.norm(ext_xz - p_merge_start, axis=1).argmin())
    s_merge0 = float(s_ext[int(s_merge0)])

    y_start = 3.00
    y_bot = -4.20
    y_merge0 = float(track.y[645])
    s_bot0, s_bot1 = 115.0, 208.0
    ext_y = np.zeros(len(s_ext), float)
    for k, sv in enumerate(s_ext):
        if sv <= s_bot0:
            ext_y[k] = y_start + (y_bot - y_start) * smoothstep(sv / s_bot0)
        elif sv <= s_bot1:
            ext_y[k] = y_bot
        elif sv <= s_merge0:
            ext_y[k] = y_bot + (y_merge0 - y_bot) * smoothstep((sv - s_bot1) / max(1.0, s_merge0 - s_bot1))
        else:
            ext_y[k] = float(track.y[_ext_tidx[k]])
    ext_y = gaussian_filter1d(ext_y, 3.0, mode='nearest')
    w_m = np.clip((s_ext - (s_merge0 - 10.0)) / 25.0, 0.0, 1.0)
    w_m = w_m * w_m * (3.0 - 2.0 * w_m)
    ext_y = ext_y * (1.0 - w_m) + track.y[_ext_tidx] * w_m
    ext_y[0] = y_start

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
    in_tunnel = (s_from_ext >= 104.0) & (s_from_ext <= 216.0)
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
    lay.in_tunnel = in_tunnel
    lay.in_ramp = in_ramp
    lay.s_from_ext = s_from_ext
    lay.L_ext = L_ext

    track._dubai_pit_layout = lay
    return lay


def right_barrier_spec(track):
    n = track.n
    bar = track.barrier_right.copy()
    exists = np.ones(n, bool)
    for u in range(WALL_DEPART - n, PIT_FROM - n + 5):
        i = u % n
        t = np.clip((u - (WALL_DEPART - n)) / float(PIT_FROM - WALL_DEPART), 0.0, 1.0)
        bar[i] = max(bar[i], 14.5 + 8.7 * smoothstep(t))
    for u in range(PIT_FROM - n - 2, PIT_TO):
        exists[u % n] = False
    for u in range(PIT_TO, WALL_RETURN + 1):
        i = u % n
        t = (u - PIT_TO) / float(WALL_RETURN - PIT_TO)
        if t < 0.72:
            exists[i] = False
        else:
            bar[i] = max(bar[i], 14.0 - 4.0 * ((t - 0.72) / 0.28))
    return exists, bar


def left_barrier_spec(track):
    n = track.n
    bar = track.barrier_left.copy()
    exists = np.ones(n, bool)
    for u in range(620, 735):
        exists[u % n] = False
    return exists, bar


def pit_wall_mask(track):
    n = track.n
    m = np.zeros(n, bool)
    for u in range(PIT_FROM - n, PIT_TO + 1):
        m[u % n] = True
    return m


def write_design(track, path=DESIGN_JSON):
    lay = build_layout(track)
    out = dict(
        note='Dubai Circuit pit lane design line (fast-lane centre + underground T1 pit exit tunnel, 1 m stations).',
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
    u_m = np.arange(5050 - n, PIT_TO + 10)
    i_m = u_m % n
    A = track.xz[i_m] + track.left[i_m] * (-8.6)
    B = track.xz[i_m] + track.left[i_m] * (-23.4)
    for k in range(0, len(i_m) - 1, 2):
        k2 = min(k + 2, len(i_m) - 1)
        q = Polygon([A[k], A[k2], B[k2], B[k]])
        if not q.is_valid:
            q = q.buffer(0)
        polys.append(q)

    k_ent = np.arange(0, lay.idx_ent_line + 10)
    Ae = lay.xyz[k_ent][:, [0, 2]] + lay.left[k_ent] * 4.5
    Be = lay.xyz[k_ent][:, [0, 2]] - lay.left[k_ent] * 5.2
    for k in range(0, len(k_ent) - 1, 2):
        k2 = min(k + 2, len(k_ent) - 1)
        q = Polygon([Ae[k], Ae[k2], Be[k2], Be[k]])
        if not q.is_valid:
            q = q.buffer(0)
        polys.append(q)

    ramp_open = (lay.s_from_ext >= 0.0) & (~lay.in_tunnel) & (lay.s_from_ext <= lay.L_ext - 4.0)
    kr = np.nonzero(ramp_open)[0]
    for run in np.split(kr, np.nonzero(np.diff(kr) > 1)[0] + 1):
        if len(run) < 2:
            continue
        Ar = lay.xyz[run][:, [0, 2]] + lay.left[run] * 4.8
        Br = lay.xyz[run][:, [0, 2]] - lay.left[run] * 4.8
        for k in range(0, len(run) - 1, 2):
            k2 = min(k + 2, len(run) - 1)
            q = Polygon([Ar[k], Ar[k2], Br[k2], Br[k]])
            if not q.is_valid:
                q = q.buffer(0)
            polys.append(q)

    return unary_union(polys).buffer(0)


def footprint_polygon(track, extra=1.0):
    n = track.n
    polys = [hole_polygon(track).buffer(extra)]
    u_m = np.arange(5070 - n, PIT_TO + 5)
    i_m = u_m % n
    A = track.xz[i_m] + track.left[i_m] * (-22.0)
    B = track.xz[i_m] + track.left[i_m] * (-(23.2 + GARAGE_D + extra))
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
    # In Unity left-handed coords (+X east, +Y up, +Z north), viewer looking along -nrm has right = cross(nrm, UP)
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
    """Build pit lane surface, grounded retaining ramp walls, tunnel, overhead 80 portals, and pit stands."""
    lay = build_layout(track)
    n = track.n

    # 1. Main Pit Apron Ribbon (lat -8.9 to -23.3 along straight, y=3.00 m flat)
    u_m = np.arange(5070 - n, PIT_TO + 1, 2)
    i_m = u_m % n
    A_m = np.stack([track.xz[i_m, 0] + track.left[i_m, 0] * (-8.9), np.full(len(i_m), 3.00),
                    track.xz[i_m, 1] + track.left[i_m, 1] * (-8.9)], -1)
    B_m = np.stack([track.xz[i_m, 0] + track.left[i_m, 0] * (-23.3), np.full(len(i_m), 3.00),
                    track.xz[i_m, 1] + track.left[i_m, 1] * (-23.3)], -1)
    nrm_up = np.broadcast_to(np.array([0.0, 1.0, 0.0]), A_m.shape)
    grid_surface(bucket, 'Dubai_PitLane', np.stack([A_m, B_m], 1),
                 np.stack([nrm_up, nrm_up], 1), np.array([0.0, 1.0]), np.arange(len(i_m)) * 0.35, chunk=120)

    # 2. Pit Entry Diverge Ribbon
    ke = np.arange(0, lay.idx_ent_line + 12, 2)
    Ae = np.stack([lay.xyz[ke, 0] + lay.left[ke, 0] * 3.8, lay.xyz[ke, 1],
                   lay.xyz[ke, 2] + lay.left[ke, 1] * 3.8], -1)
    Be = np.stack([lay.xyz[ke, 0] - lay.left[ke, 0] * 4.8, lay.xyz[ke, 1],
                   lay.xyz[ke, 2] - lay.left[ke, 1] * 4.8], -1)
    nrm_e = np.broadcast_to(np.array([0.0, 1.0, 0.0]), Ae.shape)
    grid_surface(bucket, 'Dubai_PitLane', np.stack([Ae, Be], 1),
                 np.stack([nrm_e, nrm_e], 1), np.array([0.0, 1.0]), lay.s[ke] / 6.0, chunk=120)

    # 3. Pit Exit + Underground Tunnel Road Ribbon
    kx = np.arange(lay.idx_ext_line - 6, len(lay.xyz), 2)
    if kx[-1] != len(lay.xyz) - 1:
        kx = np.append(kx, len(lay.xyz) - 1)
    w_half = np.where(lay.s_from_ext[kx] < 40.0,
                      5.5 - 0.9 * smoothstep(lay.s_from_ext[kx] / 40.0),
                      TUNNEL_HALF_W)
    Ax = np.stack([lay.xyz[kx, 0] + lay.left[kx, 0] * w_half, lay.xyz[kx, 1],
                   lay.xyz[kx, 2] + lay.left[kx, 1] * w_half], -1)
    Bx = np.stack([lay.xyz[kx, 0] - lay.left[kx, 0] * w_half, lay.xyz[kx, 1],
                   lay.xyz[kx, 2] - lay.left[kx, 1] * w_half], -1)
    dy_ds = np.gradient(lay.xyz[kx, 1], lay.s[kx])
    nx_ = np.stack([-dy_ds * lay.fwd[kx, 0], np.ones_like(dy_ds), -dy_ds * lay.fwd[kx, 1]], -1)
    nx_ /= np.linalg.norm(nx_, axis=1, keepdims=True)
    grid_surface(bucket, 'Dubai_PitLane', np.stack([Ax, Bx], 1),
                 np.stack([nx_, nx_], 1), np.array([0.0, 1.0]), lay.s[kx] / 6.0, chunk=120)

    # 4. Pit Exit Tunnel Walls + Full-Height Grounded Retaining Walls (NO 5.72 m open soil chasm!)
    kr_wall = np.arange(lay.idx_ext_line + 25, len(lay.xyz) - 95, 2)
    P_c = lay.xyz[kr_wall]
    L_c = lay.left[kr_wall]
    is_tun = lay.in_tunnel[kr_wall]
    seglen = lay.s[kr_wall]
    for sgn in (+1.0, -1.0):
        W_base = np.stack([P_c[:, 0] + L_c[:, 0] * (sgn * TUNNEL_HALF_W), P_c[:, 1],
                           P_c[:, 2] + L_c[:, 1] * (sgn * TUNNEL_HALF_W)], -1)
        if city is not None:
            y_ter = city.terrain_height(W_base[:, 0], W_base[:, 2])
        else:
            y_ter = np.full(len(W_base), 3.6)
        # Open ramp retaining walls climb cleanly above surrounding terrain height (+1.05 m safety parapet),
        # while inside tunnel they meet the exact ceiling slab at +TUNNEL_H.
        y_top_open = np.maximum(W_base[:, 1] + 1.25, y_ter + 1.05)
        y_top = np.where(is_tun, W_base[:, 1] + TUNNEL_H, y_top_open)
        W_top = W_base.copy()
        W_top[:, 1] = y_top
        n_in = np.stack([-sgn * L_c[:, 0], np.zeros(len(kr_wall)), -sgn * L_c[:, 1]], -1)
        # Fixed upright UV: U along length, V vertical (1.0 bottom -> 0.0 top)
        _ribbon_vertical_vary(bucket, 'Dubai_TunnelWall', W_base, W_top, n_in, seglen / 6.0, v_bot=1.0, v_top=0.0)

        # Outward coping slab on open retaining walls closing soil edge cleanly
        open_idx = np.nonzero(~is_tun)[0]
        if len(open_idx) > 2:
            for run in np.split(open_idx, np.nonzero(np.diff(open_idx) > 1)[0] + 1):
                if len(run) < 2:
                    continue
                C_in = W_top[run]
                C_out = C_in.copy()
                C_out[:, 0] += sgn * L_c[run, 0] * 0.65
                C_out[:, 2] += sgn * L_c[run, 1] * 0.65
                ribbon(bucket, 'Dubai_Concrete', C_in, C_out, [0, 1, 0], [0, 1, 0], 0.0, 0.15, seglen[run] / 4.0)
                # Outer lip dropping back into terrain so zero gaps exist on the outside
                C_drop = C_out.copy()
                C_drop[:, 1] -= 1.6
                _ribbon_vertical_vary(bucket, 'Dubai_ConcreteBarrier', C_drop, C_out, -n_in[run], seglen[run] / 4.0)

    # Tunnel covered concrete ceiling + portal lintels + LED light strip
    kt = np.nonzero(lay.in_tunnel)[0]
    if len(kt) > 2:
        kt_s = kt[::2]
        if kt_s[-1] != kt[-1]:
            kt_s = np.append(kt_s, kt[-1])
        Pt = lay.xyz[kt_s]
        Lt = lay.left[kt_s]
        C_l = np.stack([Pt[:, 0] + Lt[:, 0] * TUNNEL_HALF_W, Pt[:, 1] + TUNNEL_H,
                        Pt[:, 2] + Lt[:, 1] * TUNNEL_HALF_W], -1)
        C_r = np.stack([Pt[:, 0] - Lt[:, 0] * TUNNEL_HALF_W, Pt[:, 1] + TUNNEL_H,
                        Pt[:, 2] - Lt[:, 1] * TUNNEL_HALF_W], -1)
        n_dn = np.broadcast_to(np.array([0.0, -1.0, 0.0]), C_l.shape)
        n_up = np.broadcast_to(np.array([0.0, 1.0, 0.0]), C_l.shape)
        ribbon(bucket, 'Dubai_TunnelCeiling', C_r, C_l, n_dn, n_dn, 0.0, 1.0, lay.s[kt_s] / 6.0, chunk=100)
        ribbon(bucket, 'Dubai_Concrete', C_l + [0, 0.45, 0], C_r + [0, 0.45, 0], n_up, n_up, 0.0, 1.0, lay.s[kt_s] / 6.0, chunk=100)
        L_l = np.stack([Pt[:, 0] + Lt[:, 0] * 0.48, Pt[:, 1] + TUNNEL_H - 0.08,
                        Pt[:, 2] + Lt[:, 1] * 0.48], -1)
        L_r = np.stack([Pt[:, 0] - Lt[:, 0] * 0.48, Pt[:, 1] + TUNNEL_H - 0.08,
                        Pt[:, 2] - Lt[:, 1] * 0.48], -1)
        ribbon(bucket, 'Dubai_LampHead', L_r, L_l, n_dn, n_dn, 0.0, 1.0, lay.s[kt_s] / 4.0, chunk=100)

        for pidx, sgn in ((kt_s[0], -1.0), (kt_s[-1], +1.0)):
            p_mid = lay.xyz[pidx]
            f_dir = np.array([lay.fwd[pidx, 0], 0.0, lay.fwd[pidx, 1]]) * sgn
            yaw = math.atan2(f_dir[0], f_dir[2])
            box(bucket, 'Dubai_ConcreteBarrier', p_mid + [0, TUNNEL_H, 0], (TUNNEL_HALF_W * 2.15, 0.95, 0.9), yaw=yaw, faces='all')

    # 5. Pit Wall Nose Attenuators
    for s_nose, sgn in ((PIT_FROM, -1.0), (PIT_TO, +1.0)):
        i_n = s_nose % n
        lat_w = -(track.barrier_right[i_n] + 0.25)
        p_n = track.xz[i_n] + track.left[i_n] * lat_w
        yaw = math.atan2(track.fwd[i_n, 0] * sgn, track.fwd[i_n, 1] * sgn)
        box(bucket, 'Dubai_PitAttenuator', (p_n[0], track.y[i_n], p_n[1]), (0.72, 0.95, 1.8), yaw=yaw, faces='no_bottom')

    # 6. Painted Pit Box Brackets (in Pass 2 when boxes provided)
    if boxes:
        for b in boxes:
            yaw_r = math.radians(b['yaw'])
            f = np.array([math.sin(yaw_r), 0.0, math.cos(yaw_r)])
            r = np.array([f[2], 0.0, -f[0]])
            c = np.array([b['x'], b['y'] + 0.015, b['z']])
            q = [c - f * 2.2 - r * 1.15, c - f * 2.2 + r * 1.15,
                 c + f * 2.2 + r * 1.15, c + f * 2.2 - r * 1.15]
            bucket.add('Dubai_PitDecals', q, [[0, 1, 0]] * 4,
                       [(0, 1), (0, 0), (1, 0), (1, 1)], [(0, 1, 2), (0, 2, 3)])

    # 7. Sleek Overhead Pit Entry & Pit Exit Portal Gantries (with readable 80 signs + FIA exit light!)
    for idx_line, label in ((lay.idx_ent_line, 'entry'), (lay.idx_ext_line, 'exit')):
        p_s = lay.xyz[idx_line]
        l_s = np.array([lay.left[idx_line, 0], 0.0, lay.left[idx_line, 1]])
        f_s = np.array([lay.fwd[idx_line, 0], 0.0, lay.fwd[idx_line, 1]])
        yaw = math.atan2(f_s[0], f_s[2])
        # Grounded portal posts at -4.8 m and +4.6 m relative to fast lane
        for off in (-4.8, 4.5):
            pp = p_s + l_s * off
            box(bucket, 'Dubai_LmWhiteSteel', (pp[0], p_s[1] - 0.6, pp[2]), (0.38, 6.2, 0.42), yaw=yaw, faces='all')
        beam_c = p_s - l_s * 0.15 + [0.0, 4.9, 0.0]
        box(bucket, 'Dubai_LmDarkSteel', beam_c, (9.8, 0.95, 0.50), yaw=yaw, faces='all')
        # Upright 1.0x1.0 m '80' sign on approaching front & rear faces (0..1 full texture, 100% readable!)
        _add_upright_sign(bucket, 'Dubai_PitSign80', beam_c - f_s * 0.27 - [0, 0.02, 0], 1.0, 1.0, -f_s, 0.0, 1.0, 1.0, 0.0)
        _add_upright_sign(bucket, 'Dubai_PitSign80', beam_c + f_s * 0.27 - [0, 0.02, 0], 1.0, 1.0, f_s, 0.0, 1.0, 1.0, 0.0)
        if label == 'exit':
            _add_upright_sign(bucket, 'Dubai_PropFlagPanel', beam_c - l_s * 1.8 - f_s * 0.27 + [0, 0.05, 0],
                              0.85, 0.85, -f_s, 0.0, 1.0, 1.0, 0.0)

    # 8. 12 Team Pit-Wall Strategy Command Stands along main straight pit wall
    # Pit wall runs at lat ≈ -8.4..-8.9; fast lane center is -10.75 (half-width 1.75 -> -9.00 edge).
    # Keep stands tightly nestled on TOP / edge of pit wall (-8.65 m, y=+1.0..+2.8 m) so 0 fast-lane intrusion!
    for k_st in range(12):
        s_st = (5135 + k_st * 22) % n
        fw_p = np.array([track.fwd[s_st, 0], 0.0, track.fwd[s_st, 1]])
        lf_p = np.array([track.left[s_st, 0], 0.0, track.left[s_st, 1]])
        yaw_s = math.atan2(-lf_p[0], -lf_p[2])  # face pit lane (-left)
        base_p = np.array([track.xz[s_st, 0] + lf_p[0] * (-8.58), 3.00 + 0.95, track.xz[s_st, 1] + lf_p[2] * (-8.58)])
        # Strategy stand desk body (0.65 m deep, 5.2 m long, 1.65 m tall above wall) + overhead sun canopy
        box(bucket, 'Dubai_PropPitStand', base_p, (5.2, 1.55, 0.62), yaw=yaw_s, faces='all')
        box(bucket, 'Dubai_LmWhiteSteel', base_p + [0.0, 1.62, 0.0], (5.6, 0.14, 1.05), yaw=yaw_s, faces='all')

    return dict(
        pit_path_len=float(lay.s[-1]),
        tunnel_len=float(lay.s[kt[-1]] - lay.s[kt[0]]) if len(kt) else 0.0,
        boxes_painted=len(boxes) if boxes else 0,
    )
