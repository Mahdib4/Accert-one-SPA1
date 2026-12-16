"""Suzuka Circuit (SuzukaCircuit, Japan) open-air F1 Pit Complex along Main Straight.

F1 Pit Lane runs along the right/west side (PIT_SIDE = -1) of Main Straight
(ENTRY_START = 5315 -> PIT_FROM = 5435 -> PIT_TO = 135 -> merge at 275 m well before Turn 1).
Pit apron cross-section is 0.0% flat laterally at track.y[i] so all 12 boxes stay level with 0.00 m gap.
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
from suzuka_geo import BUILD  # noqa: E402
from monaco_mesh_oct10 import box, grid_surface, ribbon  # noqa: E402

DESIGN_JSON = BUILD / 'pit_design.json'

PIT_SIDE = -1          # Right side (-left) of Main Straight
ENTRY_START = 5315     # Diverge right after Final Chicane exit
PIT_FROM = 5435        # Speed-limit entry line (120 m entry road)
PIT_TO = 135           # Speed-limit exit line (~502 m zone)
EXIT_END = 278         # Straight pit exit merge onto Main Straight right edge
WALL_DEPART = 5320
WALL_RETURN = 285

LI_OFFSET = 11.0
FAST_W = 3.5
LANE_W = 11.2
APRON_W = 14.2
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


class PitLayout:
    """Complete 3D centerline: straight entry, flat-apron F1 pit lane, and Turn 1 approach merge."""
    pass


def build_layout(track):
    cached = getattr(track, '_suzuka_pit_layout', None)
    if cached is not None:
        return cached

    n = track.n
    fast_lat = -(LI_OFFSET + FAST_W * 0.5)  # -10.75 m

    # 1. Pit Entry Diverge (5315 -> 5435, 120 m smooth taper)
    u_ent = np.arange(ENTRY_START, PIT_FROM + 1)
    i_ent = u_ent % n
    t_ent = np.clip((u_ent - ENTRY_START) / max(1.0, float(PIT_FROM - 12 - ENTRY_START)), 0.0, 1.0)
    lat_ent = -4.2 + (fast_lat - (-4.2)) * smoothstep(t_ent)
    ent_xz = track.xz[i_ent] + track.left[i_ent] * lat_ent[:, None]
    ent_y = track.y[i_ent].copy()

    # 2. Main Pit Straight (5435 .. n + 135)
    u_main = np.arange(PIT_FROM - n, PIT_TO + 1)
    i_main = u_main % n
    main_xz = track.xz[i_main] + track.left[i_main] * fast_lat
    main_y = track.y[i_main].copy()

    # 3. Pit Exit Road parallel -> smoothly tapers onto right edge of Main Straight at EXIT_END (278 m)
    u_ext = np.arange(PIT_TO, EXIT_END + 1)
    i_ext = u_ext % n
    t_ext = np.clip((u_ext - (PIT_TO + 8)) / max(1.0, float(EXIT_END - (PIT_TO + 8))), 0.0, 1.0)
    lat_ext = fast_lat + ((-4.2) - fast_lat) * smoothstep(t_ext)
    ext_xz = track.xz[i_ext] + track.left[i_ext] * lat_ext[:, None]
    ext_y = track.y[i_ext] - lat_ext * np.sin(track.bank[i_ext])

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
    L_ext = float(s_full[-1] - s_full[idx_ext_line])

    lay = PitLayout()
    lay.xyz = full_xyz
    lay.s = s_full
    lay.fwd = fwd_xz
    lay.left = left_xz
    lay.idx_ent_line = idx_ent_line
    lay.idx_ext_line = idx_ext_line
    lay.s_from_ext = s_from_ext
    lay.L_ext = L_ext

    track._suzuka_pit_layout = lay
    return lay


def right_barrier_spec(track):
    n = track.n
    bar = track.barrier_right.copy()
    exists = np.ones(n, bool)
    for u in range(WALL_DEPART - n, PIT_FROM - n - 4):
        i = u % n
        t = np.clip((u - (WALL_DEPART - n)) / max(1.0, float(PIT_FROM - 18 - WALL_DEPART)), 0.0, 1.0)
        bar[i] = max(bar[i], 15.0 + 11.0 * smoothstep(t))
    for u in range(PIT_FROM - n - 8, WALL_RETURN):
        exists[u % n] = False
    return exists, bar


def left_barrier_spec(track):
    return np.ones(track.n, bool), track.barrier_left.copy()


def pit_wall_mask(track):
    n = track.n
    m = np.zeros(n, bool)
    for u in range(PIT_FROM - n, PIT_TO + 1):
        m[u % n] = True
    return m


def write_design(track, path=DESIGN_JSON):
    lay = build_layout(track)
    out = dict(
        note='Suzuka Circuit F1 pit lane design line (Main Straight right side, 1 m stations).',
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
    u_m = np.arange(PIT_FROM - n - 10, PIT_TO + 1)
    i_m = u_m % n
    A = track.xz[i_m] + track.left[i_m] * (-9.6)
    B = track.xz[i_m] + track.left[i_m] * (-24.1)
    for k in range(0, len(i_m) - 1, 2):
        k2 = min(k + 2, len(i_m) - 1)
        q = Polygon([A[k], A[k2], B[k2], B[k]])
        polys.append(q if q.is_valid else q.buffer(0))

    for indices in (np.arange(0, lay.idx_ent_line + 10),
                    np.arange(lay.idx_ext_line, len(lay.xyz))):
        A_s = lay.xyz[indices][:, [0, 2]] + lay.left[indices] * 4.8
        B_s = lay.xyz[indices][:, [0, 2]] - lay.left[indices] * 5.0
        for k in range(0, len(indices) - 1, 2):
            k2 = min(k + 2, len(indices) - 1)
            q = Polygon([A_s[k], A_s[k2], B_s[k2], B_s[k]])
            polys.append(q if q.is_valid else q.buffer(0))

    return unary_union(polys).buffer(0)


def footprint_polygon(track, extra=1.0):
    n = track.n
    polys = [hole_polygon(track).buffer(extra)]
    u_m = np.arange(PIT_FROM - n, PIT_TO + 5)
    i_m = u_m % n
    A = track.xz[i_m] + track.left[i_m] * (-23.1)
    B = track.xz[i_m] + track.left[i_m] * (-(24.2 + GARAGE_D + extra))
    for k in range(0, len(i_m) - 1, 4):
        k2 = min(k + 4, len(i_m) - 1)
        q = Polygon([A[k], A[k2], B[k2], B[k]])
        polys.append(q if q.is_valid else q.buffer(0))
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
    p0, p1 = c - right * (w * 0.5), c + right * (w * 0.5)
    p2, p3 = p1 + [0.0, h, 0.0], p0 + [0.0, h, 0.0]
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
    lay = build_layout(track)
    n = track.n

    # 1. Main Pit Apron Ribbon (1 m resolution, flush behind 9.40 m pit wall -> -9.9..-25.2 m)
    u_m = np.arange(PIT_FROM - n - 10, PIT_TO + 1, 1)
    i_m = u_m % n
    A_m = np.stack([track.xz[i_m, 0] + track.left[i_m, 0] * (-9.9), track.y[i_m],
                    track.xz[i_m, 1] + track.left[i_m, 1] * (-9.9)], -1)
    B_m = np.stack([track.xz[i_m, 0] + track.left[i_m, 0] * (-25.2), track.y[i_m],
                    track.xz[i_m, 1] + track.left[i_m, 1] * (-25.2)], -1)
    nrm_up = np.broadcast_to(np.array([0.0, 1.0, 0.0]), A_m.shape)
    grid_surface(bucket, 'Suzuka_PitLane', np.stack([A_m, B_m], 1),
                 np.stack([nrm_up, nrm_up], 1), np.array([0.0, 1.0]), np.arange(len(i_m)) * 0.175, chunk=120)

    # 2. Pit Entry & Exit Ribbons (1 m resolution)
    ke = np.arange(0, lay.idx_ent_line + 12, 1)
    Ae = np.stack([lay.xyz[ke, 0] + lay.left[ke, 0] * 4.8, lay.xyz[ke, 1],
                   lay.xyz[ke, 2] + lay.left[ke, 1] * 4.8], -1)
    Be = np.stack([lay.xyz[ke, 0] - lay.left[ke, 0] * 5.8, lay.xyz[ke, 1],
                   lay.xyz[ke, 2] - lay.left[ke, 1] * 5.8], -1)
    nrm_e = np.broadcast_to(np.array([0.0, 1.0, 0.0]), Ae.shape)
    grid_surface(bucket, 'Suzuka_PitLane', np.stack([Ae, Be], 1),
                 np.stack([nrm_e, nrm_e], 1), np.array([0.0, 1.0]), lay.s[ke] / 6.0, chunk=120)

    kx = np.arange(lay.idx_ext_line, len(lay.xyz), 1)
    w_half = 5.2
    Ax = np.stack([lay.xyz[kx, 0] + lay.left[kx, 0] * w_half, lay.xyz[kx, 1],
                   lay.xyz[kx, 2] + lay.left[kx, 1] * w_half], -1)
    Bx = np.stack([lay.xyz[kx, 0] - lay.left[kx, 0] * w_half, lay.xyz[kx, 1],
                   lay.xyz[kx, 2] - lay.left[kx, 1] * w_half], -1)
    dy_ds = np.gradient(lay.xyz[kx, 1], lay.s[kx])
    nx_ = np.stack([-dy_ds * lay.fwd[kx, 0], np.ones_like(dy_ds), -dy_ds * lay.fwd[kx, 1]], -1)
    nx_ /= np.linalg.norm(nx_, axis=1, keepdims=True)
    grid_surface(bucket, 'Suzuka_PitLane', np.stack([Ax, Bx], 1),
                 np.stack([nx_, nx_], 1), np.array([0.0, 1.0]), lay.s[kx] / 6.0, chunk=120)

    # Outer pit-exit concrete safety wall (-w_half - 0.55 m, strictly outside driving corridor)
    kr_w = np.arange(lay.idx_ext_line + 18, len(lay.xyz) - 35, 2)
    if len(kr_w) >= 2:
        P_w = lay.xyz[kr_w]
        L_w = lay.left[kr_w]
        seg_w = lay.s[kr_w]
        W_b = np.stack([P_w[:, 0] - L_w[:, 0] * (w_half + 0.55), P_w[:, 1] - 0.5,
                        P_w[:, 2] - L_w[:, 1] * (w_half + 0.55)], -1)
        y_ter = city.terrain_height(W_b[:, 0], W_b[:, 2]) if city is not None else P_w[:, 1] + 0.6
        W_t = W_b.copy()
        W_t[:, 1] = np.maximum(P_w[:, 1] + 0.85, y_ter + 0.55)
        n_in = np.stack([L_w[:, 0], np.zeros(len(kr_w)), L_w[:, 1]], -1)
        _ribbon_vertical_vary(bucket, 'Suzuka_ConcreteBarrier', W_b, W_t, n_in, seg_w / 4.0)
        W_out = W_t.copy()
        W_out[:, 0] -= L_w[:, 0] * 0.55
        W_out[:, 2] -= L_w[:, 1] * 0.55
        ribbon(bucket, 'Suzuka_Concrete', W_t, W_out, [0, 1, 0], [0, 1, 0], 0.0, 0.12, seg_w / 4.0)

    # 3. Pit Wall Nose Attenuators (mounted on track edge of 9.40 m pit wall so fast lane stays 100% clear)
    for s_nose, sgn in ((PIT_FROM, -1.0), (PIT_TO, +1.0)):
        i_n = s_nose % n
        lat_w = -(track.barrier_right[i_n] - 0.10)
        p_n = track.xz[i_n] + track.left[i_n] * lat_w
        yaw = math.atan2(track.fwd[i_n, 0] * sgn, track.fwd[i_n, 1] * sgn)
        box(bucket, 'Suzuka_PitAttenuator', (p_n[0], track.y[i_n], p_n[1]), (0.68, 0.95, 1.8), yaw=yaw, faces='no_bottom')

    # 4. Painted Pit Box Brackets (in Pass 2)
    if boxes:
        for b in boxes:
            yaw_r = math.radians(b['yaw'])
            f = np.array([math.sin(yaw_r), 0.0, math.cos(yaw_r)])
            r = np.array([f[2], 0.0, -f[0]])
            c = np.array([b['x'], b['y'] + 0.015, b['z']])
            q = [c - f * 2.2 - r * 1.15, c - f * 2.2 + r * 1.15,
                 c + f * 2.2 + r * 1.15, c + f * 2.2 - r * 1.15]
            bucket.add('Suzuka_PitDecals', q, [[0, 1, 0]] * 4,
                       [(0, 1), (0, 0), (1, 0), (1, 1)], [(0, 1, 2), (0, 2, 3)])

    # 5. Overhead 80 Pit Entry/Exit Gantries (posts clear at -5.5 / +5.2)
    for idx_line, label in ((lay.idx_ent_line, 'entry'), (lay.idx_ext_line, 'exit')):
        p_s = lay.xyz[idx_line]
        l_s = np.array([lay.left[idx_line, 0], 0.0, lay.left[idx_line, 1]])
        f_s = np.array([lay.fwd[idx_line, 0], 0.0, lay.fwd[idx_line, 1]])
        yaw = math.atan2(f_s[0], f_s[2])
        for off in (-5.5, 5.2):
            pp = p_s + l_s * off
            box(bucket, 'Suzuka_LmWhiteSteel', (pp[0], p_s[1] - 0.8, pp[2]), (0.38, 6.4, 0.42), yaw=yaw, faces='all')
        beam_c = p_s - l_s * 0.15 + [0.0, 4.9, 0.0]
        box(bucket, 'Suzuka_LmDarkSteel', beam_c, (11.2, 0.95, 0.50), yaw=yaw, faces='all')
        _add_upright_sign(bucket, 'Suzuka_PitSign80', beam_c - f_s * 0.27 - [0, 0.02, 0], 1.0, 1.0, -f_s, 0.0, 1.0, 1.0, 0.0)
        _add_upright_sign(bucket, 'Suzuka_PitSign80', beam_c + f_s * 0.27 - [0, 0.02, 0], 1.0, 1.0, f_s, 0.0, 1.0, 1.0, 0.0)
        if label == 'exit':
            _add_upright_sign(bucket, 'Suzuka_PropFlagPanel', beam_c - l_s * 1.8 - f_s * 0.27 + [0, 0.05, 0],
                              0.85, 0.85, -f_s, 0.0, 1.0, 1.0, 0.0)

    # 6. 12 Team Pit-Wall Strategy Stands
    for k_st in range(12):
        s_st = (5475 + k_st * 26) % n
        lf_p = np.array([track.left[s_st, 0], 0.0, track.left[s_st, 1]])
        yaw_s = math.atan2(-lf_p[0], -lf_p[2])
        base_p = np.array([track.xz[s_st, 0] + lf_p[0] * (-9.58), float(track.y[s_st]) + 0.95,
                           track.xz[s_st, 1] + lf_p[2] * (-9.58)])
        box(bucket, 'Suzuka_PropPitStand', base_p, (5.2, 1.55, 0.62), yaw=yaw_s, faces='all')
        box(bucket, 'Suzuka_LmWhiteSteel', base_p + [0.0, 1.62, 0.0], (5.6, 0.14, 1.05), yaw=yaw_s, faces='all')

    return dict(
        pit_path_len=float(lay.s[-1]),
        boxes_painted=len(boxes) if boxes else 0,
    )
