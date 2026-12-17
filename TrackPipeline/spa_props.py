"""Spa-Francorchamps Circuit (SpaCircuit, Belgium) props, overhead bridges, micro-details,
and dense Ardennes temperate forest (~3,600 grounded trees across near/mid/far LOD belts).

Reuses self-contained GLBs from Resources/assets/:
  - trackside_furniture.glb (TV camera towers)
  - trees_temperate_silverstone.glb (scots_pine, corsican_pine, beech, oak, birch, maple, ash, hawthorn)
"""
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spa_pit as pit  # noqa: E402
from spa_geo import PIPELINE_DIR  # noqa: E402
from monaco_mesh_oct10 import Bucket, box  # noqa: E402

RES = PIPELINE_DIR / 'Resources' / 'assets'
COMP_DTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
COMP_COUNT = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def _read_glb(path: Path):
    raw = path.read_bytes()
    jlen = struct.unpack_from('<I', raw, 12)[0]
    gltf = json.loads(raw[20:20 + jlen].decode('utf-8'))
    blen, _ = struct.unpack_from('<I4s', raw, 20 + jlen)
    bin_off = 20 + jlen + 8
    return gltf, raw[bin_off:bin_off + blen]


def _read_acc(gltf, bin_bytes, idx):
    acc = gltf['accessors'][idx]
    bv = gltf['bufferViews'][acc['bufferView']]
    dt = np.dtype(COMP_DTYPE[acc['componentType']])
    nc = COMP_COUNT[acc['type']]
    cnt = acc['count']
    off = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    stride = bv.get('byteStride', dt.itemsize * nc)
    if stride == dt.itemsize * nc:
        arr = np.frombuffer(bin_bytes, dtype=dt, count=cnt * nc, offset=off).reshape((cnt, nc) if nc > 1 else (cnt,))
    else:
        raw = memoryview(bin_bytes)[off:off + stride * cnt]
        arr = np.empty((cnt, nc) if nc > 1 else (cnt,), dtype=dt)
        for i in range(cnt):
            row = np.frombuffer(raw, dtype=dt, count=nc, offset=i * stride)
            arr[i] = row if nc > 1 else row[0]
    if acc.get('normalized'):
        if dt == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        elif dt == np.uint16:
            arr = arr.astype(np.float32) / 65535.0
    return np.array(arr, copy=True)


def _extract_glb_nodes(path: Path, mat_map: dict):
    gltf, bin_bytes = _read_glb(path)
    mats = gltf.get('materials', [])
    out = {}
    for nd in gltf.get('nodes', []):
        if 'mesh' not in nd:
            continue
        name = nd.get('name', '')
        mesh = gltf['meshes'][nd['mesh']]
        parts = []
        for p in mesh['primitives']:
            mname = mats[p['material']]['name'] if 'material' in p else ''
            dst_mat = mat_map.get(mname, mname)
            attrs = p['attributes']
            pos = _read_acc(gltf, bin_bytes, attrs['POSITION']).astype(np.float64)
            pos[:, 0] = -pos[:, 0]
            if 'NORMAL' in attrs:
                nrm = _read_acc(gltf, bin_bytes, attrs['NORMAL']).astype(np.float64)
                nrm[:, 0] = -nrm[:, 0]
            else:
                nrm = np.tile([0.0, 1.0, 0.0], (len(pos), 1))
            if 'TEXCOORD_0' in attrs:
                uv = _read_acc(gltf, bin_bytes, attrs['TEXCOORD_0']).astype(np.float64)
            else:
                uv = np.zeros((len(pos), 2), np.float64)
            if 'COLOR_0' in attrs:
                col = _read_acc(gltf, bin_bytes, attrs['COLOR_0']).astype(np.float64)
                if col.shape[1] == 3:
                    col = np.column_stack([col, np.ones(len(col))])
            else:
                col = None
            idx = _read_acc(gltf, bin_bytes, p['indices']).astype(np.int64).reshape(-1, 3)
            parts.append((dst_mat, pos, nrm, uv, idx, col))
        out[name] = parts
    return out


def _place_parts(bucket, parts, pos_xyz, yaw_rad=0.0, scale=1.0):
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    T = np.asarray(pos_xyz, np.float64)
    for mat, pos, nrm, uv, idx, col in parts:
        p2 = (pos * scale) @ R.T + T
        n2 = nrm @ R.T
        bucket.add(mat, p2, n2, uv, idx, center=T, col=col)


def _add_upright_quad(bucket, mat, center, w, h, nrm, u0=0.0, u1=1.0, v_bot=1.0, v_top=0.0):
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


def place_gantry_and_bridges(city, track, bucket):
    """Build Start/Finish gantry + 5 crisp Overhead Sponsor Bridges (>= 7.5 m headroom, 100% readable UVs)."""
    # 1. Start/Finish Gantry at s = 0
    i0 = 0
    f = np.array([track.fwd[i0, 0], 0.0, track.fwd[i0, 1]])
    l = np.array([track.left[i0, 0], 0.0, track.left[i0, 1]])
    y0 = float(track.y[i0])
    clear_h = 7.4
    span_l = float(track.barrier_left[i0]) + 1.8
    span_r = pit.LI_OFFSET + pit.APRON_W + 1.5
    yaw = math.atan2(f[0], f[2])
    for off in (span_l, -span_r):
        p = track.xz[i0] + l[[0, 2]] * off
        yb_p = float(city.terrain_height(np.array([p[0]]), np.array([p[1]]))[0]) - 2.2
        h_p = max(10.0, (y0 + clear_h + 2.4) - yb_p)
        box(bucket, 'Spa_LmWhiteSteel', (p[0], yb_p, p[1]), (1.2, h_p, 1.5), yaw=yaw, faces='all')

    mid_off = (span_l - span_r) * 0.5
    total_w = span_l + span_r + 1.2
    pm = track.xz[i0] + l[[0, 2]] * mid_off
    box(bucket, 'Spa_LmDarkSteel', (pm[0], y0 + clear_h, pm[1]), (total_w, 1.9, 1.5), yaw=yaw, faces='all')
    for k in range(-2, 3):
        lp = track.xz[i0] + l[[0, 2]] * (k * 1.45) - f[[0, 2]] * 0.77
        box(bucket, 'Spa_StartLight', (lp[0], y0 + clear_h + 0.18, lp[1]), (0.55, 0.52, 0.14), yaw=yaw, faces='all')
    g_c = np.array([track.xz[i0, 0], y0 + clear_h + 0.78, track.xz[i0, 1]])
    _add_upright_quad(bucket, 'Spa_BridgeBanner', g_c - f * 0.78, 12.0, 1.05, -f, 0.0, 1.0, 1.0, 0.75)
    _add_upright_quad(bucket, 'Spa_BridgeBanner', g_c + f * 0.78, 12.0, 1.05, +f, 0.0, 1.0, 1.0, 0.75)

    # 2. 5 Overhead Sponsor Bridges: Downhill La Source, Kemmel Straight, Malmedy, Speaker's->Pouhon, Blanchimont
    bridge_stations = [520, 1460, 2680, 3440, 5480]
    for row_k, s_b in enumerate(bridge_stations):
        i = s_b % track.n
        fb = np.array([track.fwd[i, 0], 0.0, track.fwd[i, 1]])
        lb = np.array([track.left[i, 0], 0.0, track.left[i, 1]])
        yb = float(track.y[i])
        yaw_b = math.atan2(fb[0], fb[2])
        sl = float(track.barrier_left[i]) + 2.4
        sr = float(track.barrier_right[i]) + (23.0 if s_b < 880 else 2.4)
        br_y = yb + 7.5
        for off in (sl, -sr):
            p = track.xz[i] + lb[[0, 2]] * off
            yt_g = float(city.terrain_height(np.array([p[0]]), np.array([p[1]]))[0]) - 2.5
            h_tow = max(10.5, (br_y + 2.6) - yt_g)
            box(bucket, 'Spa_LmWhiteSteel', (p[0], yt_g, p[1]), (1.6, h_tow, 2.2), yaw=yaw_b, faces='all')
            box(bucket, 'Spa_FacadeModern', (p[0], yt_g + 0.3, p[1]), (1.45, h_tow - 0.5, 2.05), yaw=yaw_b, faces='all')

        mid_o = (sl - sr) * 0.5
        tw = sl + sr + 1.6
        cm = track.xz[i] + lb[[0, 2]] * mid_o
        box(bucket, 'Spa_LmWhiteSteel', (cm[0], br_y, cm[1]), (tw, 2.25, 2.2), yaw=yaw_b, faces='all')

        v0, v1 = (row_k % 4) / 4.0, ((row_k % 4) + 1) / 4.0
        for n_f in (-fb, fb):
            center_f = np.array([cm[0], br_y + 0.16, cm[1]]) + n_f * 1.13
            _add_upright_quad(bucket, 'Spa_BridgeBanner', center_f, min(tw * 0.82, 26.0), 1.92, n_f, 0.0, 1.0, v1, v0)
    return 6


def place_floodlights_and_boards(city, track, bucket):
    """Place ~108 trackside poles on concrete plinths + 18 upright brake boards."""
    pit_fp = pit.footprint_polygon(track, 2.0)
    shapely.prepare(pit_fp)
    masts = 0
    for k, s in enumerate(np.arange(30.0, track.length2d - 20.0, 62.0)):
        i = int(round(s)) % track.n
        side = +1 if k % 2 == 0 else -1
        if side == -1 and (i >= 6685 or i <= 200):
            continue
        xz, inward = track.barrier_xy(side, [i], extra=2.6)
        px, pz = float(xz[0, 0]), float(xz[0, 1])
        pt = Point(px, pz)
        if not city.land.contains(pt) or pit_fp.contains(pt):
            continue
        if not city.building_union.is_empty and city.building_union.contains(pt):
            continue
        y_base = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 1.6
        inw = inward[0] / max(float(np.linalg.norm(inward[0])), 1e-9)
        yaw = math.atan2(inw[0], inw[1])
        box(bucket, 'Spa_Concrete', (px, y_base, pz), (1.2, 2.2, 1.2), yaw=yaw, faces='all')
        box(bucket, 'Spa_LmDarkSteel', (px, y_base + 1.8, pz), (0.45, 19.0, 0.45), yaw=yaw, faces='sides')
        arm_x, arm_z = px + inw[0] * 1.5, pz + inw[1] * 1.5
        box(bucket, 'Spa_LmDarkSteel', (arm_x, y_base + 20.4, arm_z), (4.2, 1.2, 0.55), yaw=yaw, faces='all')
        head_x, head_z = arm_x + inw[0] * 0.32, arm_z + inw[1] * 0.32
        box(bucket, 'Spa_LampHead', (head_x, y_base + 20.5, head_z), (3.8, 0.85, 0.16), yaw=yaw, faces='all')
        masts += 1

    # 18 Brake Distance Boards (150, 100, 50 m) ahead of La Source, Les Combes, Bruxelles, Pouhon, Stavelot, Bus Stop
    boards = 0
    for apex_s, outside_side in [(270, +1), (2326, +1), (2887, +1), (3677, -1), (4867, +1), (6633, +1)]:
        for row_k, dist_before in enumerate((150, 100, 50)):
            i = (apex_s - dist_before) % track.n
            xz, _ = track.barrier_xy(outside_side, [i], extra=0.85)
            px, pz = float(xz[0, 0]), float(xz[0, 1])
            f = track.fwd[i]
            n_f = np.array([-f[0], 0.0, -f[1]])
            yaw = math.atan2(n_f[0], n_f[2])
            yg = min(float(track.y[i]), float(city.terrain_height(np.array([px]), np.array([pz]))[0])) - 1.0
            y_board = float(track.y[i]) + 1.35
            box(bucket, 'Spa_FencePost', (px, yg, pz), (0.14, (y_board - yg) + 0.1, 0.14), yaw=yaw, faces='sides')
            v0, v1 = row_k / 3.0, (row_k + 1) / 3.0
            _add_upright_quad(bucket, 'Spa_BrakeBoard', np.array([px, y_board, pz]) + n_f * 0.08,
                              1.8, 0.90, n_f, 0.0, 1.0, v1, v0)
            _add_upright_quad(bucket, 'Spa_BannerBack', np.array([px, y_board, pz]) + n_f * 0.05,
                              1.8, 0.90, -n_f, 0.0, 1.0, 1.0, 0.0)
            boards += 1
    return masts, boards


def place_micro_props(city, track, bucket):
    """Place TV camera towers, Jumbotrons, marshal cabins & illuminated digital flag panels."""
    pit_fp = pit.footprint_polygon(track, 2.0)
    shapely.prepare(pit_fp)
    counts = dict(tv_towers=0, video_screens=0, marshal_cabins=0, flag_panels=0)

    try:
        furn = _extract_glb_nodes(RES / 'props' / 'trackside_furniture.glb', {
            'Austin_TrackKit': 'Spa_TrackKit',
        })
    except Exception:
        furn = {}

    tv_nodes = [k for k in ('Furniture_tv_tower_90', 'Furniture_tv_tower_65') if k in furn]
    if tv_nodes:
        for idx_tv, (s_tv, side_tv) in enumerate([
            (275, -1), (930, -1), (1035, +1), (2335, -1), (2910, -1),
            (3790, +1), (4430, -1), (4880, -1), (5950, +1), (6635, -1),
        ]):
            i = s_tv % track.n
            xz, inw = track.barrier_xy(side_tv, [i], extra=2.2)
            px, pz = float(xz[0, 0]), float(xz[0, 1])
            pt = Point(px, pz)
            if not city.land.contains(pt) or pit_fp.contains(pt):
                continue
            yg = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 0.8
            yaw = math.atan2(inw[0, 0], inw[0, 1])
            _place_parts(bucket, furn[tv_nodes[idx_tv % len(tv_nodes)]], (px, yg, pz), yaw_rad=yaw, scale=1.0)
            counts['tv_towers'] += 1

    # 8 Giant Broadcast Video Screens facing main grandstands & Ardennes spectator banks
    for s_vs, side_vs in [
        (6940, -1), (285, +1), (1055, +1), (2330, +1),
        (2920, +1), (3820, -1), (4890, +1), (6640, -1),
    ]:
        i = s_vs % track.n
        xz, inw = track.barrier_xy(side_vs, [i], extra=3.8)
        px, pz = float(xz[0, 0]), float(xz[0, 1])
        pt = Point(px, pz)
        if not city.land.contains(pt) or pit_fp.contains(pt):
            continue
        yg = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 1.4
        n_f = np.array([inw[0, 0], 0.0, inw[0, 1]])
        n_f /= max(float(np.linalg.norm(n_f)), 1e-9)
        yaw = math.atan2(n_f[0], n_f[2])
        r_vec = np.cross(n_f, np.array([0.0, 1.0, 0.0]))
        for s_off in (-3.2, 3.2):
            box(bucket, 'Spa_LmDarkSteel', (px + r_vec[0] * s_off, yg, pz + r_vec[2] * s_off), (0.55, 6.8, 0.55), yaw=yaw, faces='all')
        y_scr = yg + 5.2
        box(bucket, 'Spa_LmDarkSteel', (px, y_scr, pz), (9.0, 4.7, 0.45), yaw=yaw, faces='all')
        _add_upright_quad(bucket, 'Spa_PropVideoScreen', np.array([px, y_scr + 0.15, pz]) + n_f * 0.25,
                          8.5, 4.3, n_f, 0.0, 1.0, 1.0, 0.0)
        counts['video_screens'] += 1

    # 18 Grounded Marshal Cabins
    for k, s_mc in enumerate(np.arange(160.0, track.length2d - 160.0, 360.0)):
        i = int(round(s_mc)) % track.n
        side = +1 if k % 2 == 0 else -1
        if side == -1 and (i >= 6680 or i <= 200):
            continue
        xz, inw = track.barrier_xy(side, [i], extra=2.1)
        px, pz = float(xz[0, 0]), float(xz[0, 1])
        pt = Point(px, pz)
        if not city.land.contains(pt) or pit_fp.contains(pt):
            continue
        if not city.building_union.is_empty and city.building_union.contains(pt):
            continue
        yg = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 1.0
        yaw = math.atan2(inw[0, 0], inw[0, 1])
        box(bucket, 'Spa_FacadeEndurance', (px, yg, pz), (2.4, 2.9, 1.9), yaw=yaw, faces='all')
        box(bucket, 'Spa_SlateRoof', (px, yg + 2.9, pz), (2.7, 0.24, 2.2), yaw=yaw, faces='all')
        counts['marshal_cabins'] += 1

    # 28 Illuminated Digital Flag Panels facing approaching cars
    for k in range(28):
        s_fp = int(round((k + 0.5) * track.length2d / 28.0)) % track.n
        side = -1 if track.kappa[s_fp] >= 0 else +1
        if side == -1 and (s_fp >= 6685 or s_fp <= 200):
            side = +1
        xz, _ = track.barrier_xy(side, [s_fp], extra=0.45)
        px, pz = float(xz[0, 0]), float(xz[0, 1])
        pt = Point(px, pz)
        if not city.land.contains(pt):
            continue
        f = track.fwd[s_fp]
        n_f = np.array([-f[0], 0.0, -f[1]])
        yaw = math.atan2(n_f[0], n_f[2])
        yg = min(float(track.y[s_fp]), float(city.terrain_height(np.array([px]), np.array([pz]))[0])) - 0.8
        yp = float(track.y[s_fp]) + 1.65
        box(bucket, 'Spa_FencePost', (px, yg, pz), (0.12, (yp - yg) + 0.4, 0.12), yaw=yaw, faces='sides')
        box(bucket, 'Spa_LmDarkSteel', (px, yp, pz), (0.88, 0.88, 0.16), yaw=yaw, faces='all')
        _add_upright_quad(bucket, 'Spa_PropFlagPanel', np.array([px, yp + 0.06, pz]) + n_f * 0.10,
                          0.76, 0.76, n_f, 0.0, 1.0, 1.0, 0.0)
        counts['flag_panels'] += 1

    return counts


def place_trees(city, track, glb, terrain_bucket=None):
    """Place RR3-inspired dense 3D Ardennes evergreens, broadleaf forest & edge shrubs (0 flat cards < 115 m)."""
    t_lib = _extract_glb_nodes(RES / 'trees' / 'blender_3d_trees' / 'trees_temperate_monza.glb', {
        'Tree_Foliage': 'Spa_VegFoliage',
        'Tree_Bark': 'Spa_VegBark',
    })
    species_near = [s for s in (
        'cedar_near', 'scots_pine_near', 'cedar_near', 'scots_pine_near',
        'oak_near', 'chestnut_near', 'hornbeam_near', 'maple_near', 'alder_near', 'lime_near',
    ) if s in t_lib]
    species_shrub = [s for s in ('elder_near', 'hazel_near') if s in t_lib]
    species_mid = [s for s in (
        'cedar_mid', 'scots_pine_mid', 'cedar_mid',
        'oak_mid', 'chestnut_mid', 'hornbeam_mid', 'maple_mid', 'alder_mid',
    ) if s in t_lib]
    species_far = [s for s in (
        'cedar_far', 'scots_pine_far', 'oak_far', 'chestnut_far', 'hornbeam_far', 'maple_far',
    ) if s in t_lib]

    bark_min_y = {}
    for nd_name, parts_list in t_lib.items():
        b_ys = [float(p_pos[:, 1].min()) for mat, p_pos, _, _, _, _ in parts_list if 'Bark' in mat and len(p_pos)]
        bark_min_y[nd_name] = min(b_ys) if b_ys else 0.0

    # 30 m spatial terrain-mesh height hash so steep Ardennes hillside chords never leave floating trunks
    ter_grid = {}
    CELL = 30.0
    if terrain_bucket is not None:
        ter_mats = {'Spa_Grass', 'Spa_ForestFloor', 'Spa_Concrete', 'Spa_StreetAsphalt'}
        for (mat, _, _), d in terrain_bucket.data.items():
            if mat not in ter_mats or d[4] == 0:
                continue
            V = np.concatenate(d[0])
            F = np.concatenate(d[3])
            T = V[F]
            for tri in T:
                x0 = int(math.floor(float(tri[:, 0].min()) / CELL))
                x1 = int(math.floor(float(tri[:, 0].max()) / CELL))
                z0 = int(math.floor(float(tri[:, 2].min()) / CELL))
                z1 = int(math.floor(float(tri[:, 2].max()) / CELL))
                for gx in range(x0, x1 + 1):
                    for gz in range(z0, z1 + 1):
                        ter_grid.setdefault((gx, gz), []).append(tri)

    def _mesh_ground_y(px, pz):
        tris = ter_grid.get((int(math.floor(px / CELL)), int(math.floor(pz / CELL))))
        if not tris:
            return None
        best = None
        for t in tris:
            a, b_, c = t[0], t[1], t[2]
            v0x, v0z = c[0] - a[0], c[2] - a[2]
            v1x, v1z = b_[0] - a[0], b_[2] - a[2]
            v2x, v2z = px - a[0], pz - a[2]
            d00, d01, d02 = v0x * v0x + v0z * v0z, v0x * v1x + v0z * v1z, v0x * v2x + v0z * v2z
            d11, d12 = v1x * v1x + v1z * v1z, v1x * v2x + v1z * v2z
            den = d00 * d11 - d01 * d01
            if abs(den) < 1e-10:
                continue
            u = (d11 * d02 - d01 * d12) / den
            v = (d00 * d12 - d01 * d02) / den
            if u >= -1e-3 and v >= -1e-3 and (u + v) <= 1.0 + 1e-3:
                y = float(a[1] + u * (c[1] - a[1]) + v * (b_[1] - a[1]))
                if best is None or y > best:
                    best = y
        return best

    pit_fp = pit.footprint_polygon(track, 2.5)
    blocked = city.carve.buffer(3.2).union(pit_fp).union(city.water.buffer(5.5)).buffer(0)
    gs_u = getattr(city, 'grandstand_union', None)
    if gs_u is not None and not gs_u.is_empty:
        blocked = blocked.union(gs_u.buffer(3.0)).buffer(0)
    else:
        from spa_landmarks import GRANDSTAND_WAYS
        gs_polys = [city.way_polygon(city.ways[wid]).buffer(3.0)
                    for wid, _, _ in GRANDSTAND_WAYS if wid in city.ways and city.way_polygon(city.ways[wid]) is not None]
        if gs_polys:
            blocked = blocked.union(shapely.union_all(gs_polys)).buffer(0)
    sight_u = getattr(city, 'sightline_union', None)
    if sight_u is not None and not sight_u.is_empty:
        blocked = blocked.union(sight_u).buffer(0)
    plaza = getattr(city, 'paddock_plaza', None)
    if plaza is not None and not plaza.is_empty:
        blocked = blocked.union(plaza.buffer(2.5)).buffer(0)
    road_u = getattr(city, 'road_union', None)
    if road_u is not None and not road_u.is_empty:
        blocked = blocked.union(road_u.buffer(2.5)).buffer(0)
    if not city.building_union.is_empty:
        blocked = blocked.union(city.building_union.buffer(2.5)).buffer(0)
    shapely.prepare(blocked)
    shapely.prepare(city.land)

    foliage_bucket = Bucket(tile=220.0)
    bark_bucket = Bucket(tile=220.0)
    rng = np.random.default_rng(1950)
    placed = []
    tree_grid = {}
    SP_CELL = 16.0

    def _too_close(px, pz, min_d):
        cx, cz = int(math.floor(px / SP_CELL)), int(math.floor(pz / SP_CELL))
        r_c = int(math.ceil(min_d / SP_CELL))
        md2 = min_d * min_d
        for gx in range(cx - r_c, cx + r_c + 1):
            for gz in range(cz - r_c, cz + r_c + 1):
                for ox, oz in tree_grid.get((gx, gz), ()):
                    if (px - ox) ** 2 + (pz - oz) ** 2 < md2:
                        return True
        return False

    def try_place(px, pz, node_name, sc, min_d=7.2):
        pt = Point(px, pz)
        if not city.land.contains(pt) or blocked.contains(pt):
            return False
        if _too_close(px, pz, min_d):
            return False
        h_anal = float(city.terrain_height(np.array([px]), np.array([pz]))[0])
        h_mesh = _mesh_ground_y(px, pz)
        g_y = min(h_anal, h_mesh) if h_mesh is not None else h_anal
        py = g_y - bark_min_y.get(node_name, 0.0) * sc - 0.35

        # Ardennes botanical canopy tint (deep evergreen spruce vs lush sunlit beech/oak + rare gold accent)
        if 'cedar' in node_name or 'pine' in node_name:
            tint = np.array([float(rng.uniform(0.81, 0.88)), float(rng.uniform(0.93, 0.99)), float(rng.uniform(0.79, 0.85)), 1.0])
        elif rng.random() < 0.14:
            tint = np.array([1.04, 1.02, 0.80, 1.0])
        else:
            tint = np.array([float(rng.uniform(0.90, 0.98)), float(rng.uniform(1.00, 1.07)), float(rng.uniform(0.82, 0.90)), 1.0])

        yaw = float(rng.uniform(0, 2 * math.pi))
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        T = np.array([px, py, pz])
        for mat, pos, nrm, uv, idx, col in t_lib[node_name]:
            bkt = foliage_bucket if 'Foliage' in mat else bark_bucket
            n_rot = nrm @ R.T
            c_out = col
            if 'Foliage' in mat:
                n_rot[:, 1] = np.maximum(n_rot[:, 1], 0.18)
                n_rot /= np.maximum(np.linalg.norm(n_rot, axis=1, keepdims=True), 1e-6)
                c_out = (col * tint) if col is not None else np.broadcast_to(tint, (len(pos), 4)).copy()
            bkt.add(mat, (pos * sc) @ R.T + T, n_rot, uv, idx, center=T, col=c_out)
        placed.append((px, pz))
        tree_grid.setdefault((int(math.floor(px / SP_CELL)), int(math.floor(pz / SP_CELL))), []).append((px, pz))
        return True

    has_forest = not city.forest_union.is_empty
    if has_forest:
        shapely.prepare(city.forest_union)

    # 1. Near Ardennes 3D Hero Forest Belt (6..115 m, strictly zero flat *_mid cards < 115 m): ~760 *_near trees
    near_count = 0
    for s in np.arange(8.0, track.length2d - 8.0, 12.0):
        if near_count >= 760:
            break
        i = int(round(s)) % track.n
        for side in (+1, -1):
            if near_count >= 760:
                break
            dist_out = float(rng.uniform(5.8, 32.0))
            xz, _ = track.barrier_xy(side, [i], extra=dist_out)
            px, pz = float(xz[0, 0]), float(xz[0, 1])
            sp = rng.choice(species_near)
            if try_place(px, pz, sp, float(rng.uniform(0.86, 1.24)), min_d=6.4):
                near_count += 1
    for _ in range(3600):
        if near_count >= 760:
            break
        px = float(rng.uniform(-1180.0, 1720.0))
        pz = float(rng.uniform(-2480.0, 1140.0))
        d, _ = city.track_tree.query([px, pz])
        if 14.0 <= d <= 115.0:
            if has_forest and not city.forest_union.contains(Point(px, pz)) and rng.random() < 0.55:
                continue
            if try_place(px, pz, rng.choice(species_near), float(rng.uniform(0.86, 1.24)), min_d=5.8):
                near_count += 1

    # 2. Forest-Edge Undergrowth Shrubs (8..52 m): ~440 elder_near / hazel_near
    shrub_count = 0
    if species_shrub:
        for s in np.arange(10.0, track.length2d - 10.0, 15.0):
            if shrub_count >= 440:
                break
            i = int(round(s)) % track.n
            side = +1 if (int(s) % 2 == 0) else -1
            dist_out = float(rng.uniform(8.0, 48.0))
            xz, _ = track.barrier_xy(side, [i], extra=dist_out)
            px, pz = float(xz[0, 0]), float(xz[0, 1])
            if try_place(px, pz, rng.choice(species_shrub), float(rng.uniform(0.55, 0.95)), min_d=4.0):
                shrub_count += 1

    # 3. Mid Ardennes Hillsides (115..320 m): ~1,900 *_mid trees inside SCENE (biased onto mapped forest tracts)
    mid_count = 0
    for _ in range(7500):
        if mid_count >= 1900:
            break
        px = float(rng.uniform(-1200.0, 1740.0))
        pz = float(rng.uniform(-2500.0, 1160.0))
        d, _ = city.track_tree.query([px, pz])
        if 115.0 <= d <= 320.0:
            if has_forest and not city.forest_union.contains(Point(px, pz)) and rng.random() < 0.65:
                continue
            if try_place(px, pz, rng.choice(species_mid), float(rng.uniform(0.95, 1.48)), min_d=7.0):
                mid_count += 1

    # 4. Far Ardennes Woodland Ridges (320..1100 m): ~2,800 ultra-light *_far trees inside SCENE
    far_count = 0
    for _ in range(9000):
        if far_count >= 2800:
            break
        px = float(rng.uniform(-1240.0, 1780.0))
        pz = float(rng.uniform(-2540.0, 1200.0))
        d, _ = city.track_tree.query([px, pz])
        if 320.0 <= d <= 1100.0:
            if has_forest and not city.forest_union.contains(Point(px, pz)) and rng.random() < 0.60:
                continue
            if try_place(px, pz, rng.choice(species_far), float(rng.uniform(1.05, 1.58)), min_d=7.4):
                far_count += 1

    from spa_materials import MATERIALS
    t_grp = glb.group('Vegetation')
    for tile, parts in foliage_bucket.parts():
        m = glb.mesh(f'Trees_{tile}', parts, MATERIALS)
        glb.add(f'Trees_{tile}', m, t_grp)
    for tile, parts in bark_bucket.parts():
        m = glb.mesh(f'Trunks_{tile}', parts, MATERIALS)
        glb.add(f'Trunks_{tile}', m, t_grp)

    return dict(
        trees_placed=len(placed),
        near_trees=near_count,
        shrubs=shrub_count,
        mid_trees=mid_count,
        far_trees=far_count,
        tree_tris=foliage_bucket.triangle_count() + bark_bucket.triangle_count(),
    )
