"""Suzuka Circuit (SuzukaCircuit, Japan) props, overhead bridges, micro-details,
and Mie temperate forest (~3,400 grounded trees across near/mid/far LOD belts).

Reuses self-contained GLBs from Resources/assets/:
  - trackside_furniture.glb (TV camera towers -> Suzuka_TrackKit)
  - trees_temperate_silverstone.glb (trees -> Suzuka_VegFoliage, Suzuka_VegBark)
Figure-8 safety rule: excludes trees from +/- 35 m Figure-8 crossing zone and track/pit/grandstand footprints.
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
import suzuka_pit as pit  # noqa: E402
from suzuka_geo import PIPELINE_DIR  # noqa: E402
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
    """Build Start/Finish gantry + 5 Overhead Sponsor Bridges (>= 7.5 m headroom, upright readable UVs)."""
    i0 = 0
    f = np.array([track.fwd[i0, 0], 0.0, track.fwd[i0, 1]])
    l = np.array([track.left[i0, 0], 0.0, track.left[i0, 1]])
    y0 = float(track.y[i0])
    clear_h = 7.5
    span_l = float(track.barrier_left[i0]) + 1.8
    span_r = pit.LI_OFFSET + pit.APRON_W + 1.5
    yaw = math.atan2(f[0], f[2])
    for off in (span_l, -span_r):
        p = track.xz[i0] + l[[0, 2]] * off
        yb_p = float(city.terrain_height(np.array([p[0]]), np.array([p[1]]))[0]) - 2.2
        h_p = max(10.0, (y0 + clear_h + 2.4) - yb_p)
        box(bucket, 'Suzuka_LmWhiteSteel', (p[0], yb_p, p[1]), (1.2, h_p, 1.5), yaw=yaw, faces='all')

    mid_off = (span_l - span_r) * 0.5
    total_w = span_l + span_r + 1.2
    pm = track.xz[i0] + l[[0, 2]] * mid_off
    box(bucket, 'Suzuka_LmDarkSteel', (pm[0], y0 + clear_h, pm[1]), (total_w, 1.9, 1.5), yaw=yaw, faces='all')
    for k in range(-2, 3):
        lp = track.xz[i0] + l[[0, 2]] * (k * 1.45) - f[[0, 2]] * 0.77
        box(bucket, 'Suzuka_StartLight', (lp[0], y0 + clear_h + 0.18, lp[1]), (0.55, 0.52, 0.14), yaw=yaw, faces='all')
    g_c = np.array([track.xz[i0, 0], y0 + clear_h + 0.78, track.xz[i0, 1]])
    _add_upright_quad(bucket, 'Suzuka_BridgeBanner', g_c - f * 0.78, 12.0, 1.05, -f, 0.0, 1.0, 1.0, 0.75)
    _add_upright_quad(bucket, 'Suzuka_BridgeBanner', g_c + f * 0.78, 12.0, 1.05, +f, 0.0, 1.0, 1.0, 0.75)

    # 5 Overhead Sponsor Bridges: Main Straight, S-Curves/Dunlop, Spoon Exit, West Straight, Casio Approach
    bridge_stations = [230, 1445, 3980, 4450, 5070]
    for row_k, s_b in enumerate(bridge_stations):
        i = s_b % track.n
        fb = np.array([track.fwd[i, 0], 0.0, track.fwd[i, 1]])
        lb = np.array([track.left[i, 0], 0.0, track.left[i, 1]])
        yb = float(track.y[i])
        yaw_b = math.atan2(fb[0], fb[2])
        sl = float(track.barrier_left[i]) + 2.4
        sr = float(track.barrier_right[i]) + (23.0 if s_b < 280 else 2.4)
        br_y = yb + 7.6
        for off in (sl, -sr):
            p = track.xz[i] + lb[[0, 2]] * off
            yt_g = float(city.terrain_height(np.array([p[0]]), np.array([p[1]]))[0]) - 2.5
            h_tow = max(10.5, (br_y + 2.6) - yt_g)
            box(bucket, 'Suzuka_LmWhiteSteel', (p[0], yt_g, p[1]), (1.6, h_tow, 2.2), yaw=yaw_b, faces='all')
            box(bucket, 'Suzuka_FacadeModern', (p[0], yt_g + 0.3, p[1]), (1.45, h_tow - 0.5, 2.05), yaw=yaw_b, faces='all')

        mid_o = (sl - sr) * 0.5
        tw = sl + sr + 1.6
        cm = track.xz[i] + lb[[0, 2]] * mid_o
        box(bucket, 'Suzuka_LmWhiteSteel', (cm[0], br_y, cm[1]), (tw, 2.25, 2.2), yaw=yaw_b, faces='all')

        v0, v1 = (row_k % 4) / 4.0, ((row_k % 4) + 1) / 4.0
        for n_f in (-fb, fb):
            center_f = np.array([cm[0], br_y + 0.16, cm[1]]) + n_f * 1.13
            _add_upright_quad(bucket, 'Suzuka_BridgeBanner', center_f, min(tw * 0.82, 26.0), 1.92, n_f, 0.0, 1.0, v1, v0)
    return 6


def place_floodlights_and_boards(city, track, bucket):
    """Place grounded trackside light masts + 18 upright brake distance boards."""
    pit_fp = pit.footprint_polygon(track, 2.0)
    shapely.prepare(pit_fp)
    masts = 0
    for k, s in enumerate(np.arange(30.0, track.length2d - 20.0, 62.0)):
        i = int(round(s)) % track.n
        if track.bridge[i] or track.covered[i]:
            continue
        side = +1 if k % 2 == 0 else -1
        if side == -1 and (i >= 5320 or i <= 290):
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
        box(bucket, 'Suzuka_Concrete', (px, y_base, pz), (1.2, 2.2, 1.2), yaw=yaw, faces='all')
        box(bucket, 'Suzuka_LmDarkSteel', (px, y_base + 1.8, pz), (0.45, 19.0, 0.45), yaw=yaw, faces='sides')
        arm_x, arm_z = px + inw[0] * 1.5, pz + inw[1] * 1.5
        box(bucket, 'Suzuka_LmDarkSteel', (arm_x, y_base + 20.4, arm_z), (4.2, 1.2, 0.55), yaw=yaw, faces='all')
        head_x, head_z = arm_x + inw[0] * 0.32, arm_z + inw[1] * 0.32
        box(bucket, 'Suzuka_LampHead', (head_x, y_base + 20.5, head_z), (3.8, 0.85, 0.16), yaw=yaw, faces='all')
        masts += 1

    # 18 Brake Distance Boards (150, 100, 50 m) ahead of T1, Degner 1, Hairpin, Spoon, 130R, Casio Chicane
    boards = 0
    for apex_s, outside_side in [(495, +1), (2072, +1), (2716, -1), (3605, -1), (4785, -1), (5181, +1)]:
        for row_k, dist_before in enumerate((150, 100, 50)):
            i = (apex_s - dist_before) % track.n
            if track.covered[i]:
                continue
            xz, _ = track.barrier_xy(outside_side, [i], extra=0.85)
            px, pz = float(xz[0, 0]), float(xz[0, 1])
            f = track.fwd[i]
            n_f = np.array([-f[0], 0.0, -f[1]])
            yaw = math.atan2(n_f[0], n_f[2])
            yg = min(float(track.y[i]), float(city.terrain_height(np.array([px]), np.array([pz]))[0])) - 1.0
            y_board = float(track.y[i]) + 1.35
            box(bucket, 'Suzuka_FencePost', (px, yg, pz), (0.14, (y_board - yg) + 0.1, 0.14), yaw=yaw, faces='sides')
            v0, v1 = row_k / 3.0, (row_k + 1) / 3.0
            _add_upright_quad(bucket, 'Suzuka_BrakeBoard', np.array([px, y_board, pz]) + n_f * 0.08,
                              1.8, 0.90, n_f, 0.0, 1.0, v1, v0)
            _add_upright_quad(bucket, 'Suzuka_BannerBack', np.array([px, y_board, pz]) + n_f * 0.05,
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
            'Austin_TrackKit': 'Suzuka_TrackKit',
        })
    except Exception:
        furn = {}

    tv_nodes = [k for k in ('Furniture_tv_tower_90', 'Furniture_tv_tower_65') if k in furn]
    if tv_nodes:
        for idx_tv, (s_tv, side_tv) in enumerate([
            (490, -1), (950, -1), (1540, -1), (2080, -1), (2720, +1),
            (3610, +1), (4250, -1), (4810, +1), (5190, -1), (5620, +1),
        ]):
            i = s_tv % track.n
            if track.bridge[i] or track.covered[i]:
                continue
            xz, inw = track.barrier_xy(side_tv, [i], extra=2.2)
            px, pz = float(xz[0, 0]), float(xz[0, 1])
            pt = Point(px, pz)
            if not city.land.contains(pt) or pit_fp.contains(pt):
                continue
            yg = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 0.8
            yaw = math.atan2(inw[0, 0], inw[0, 1])
            _place_parts(bucket, furn[tv_nodes[idx_tv % len(tv_nodes)]], (px, yg, pz), yaw_rad=yaw, scale=1.0)
            counts['tv_towers'] += 1

    # 8 Giant Broadcast Video Screens facing main grandstands & corner spectator banks
    for s_vs, side_vs in [
        (5600, -1), (510, +1), (1120, +1), (1600, -1),
        (2720, -1), (3650, -1), (4860, +1), (5210, +1),
    ]:
        i = s_vs % track.n
        xz, inw = track.barrier_xy(side_vs, [i], extra=4.0)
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
            box(bucket, 'Suzuka_LmDarkSteel', (px + r_vec[0] * s_off, yg, pz + r_vec[2] * s_off), (0.55, 6.8, 0.55), yaw=yaw, faces='all')
        y_scr = yg + 5.2
        box(bucket, 'Suzuka_LmDarkSteel', (px, y_scr, pz), (9.0, 4.7, 0.45), yaw=yaw, faces='all')
        _add_upright_quad(bucket, 'Suzuka_PropVideoScreen', np.array([px, y_scr + 0.15, pz]) + n_f * 0.25,
                          8.5, 4.3, n_f, 0.0, 1.0, 1.0, 0.0)
        counts['video_screens'] += 1

    # Grounded Marshal Cabins
    for k, s_mc in enumerate(np.arange(160.0, track.length2d - 160.0, 350.0)):
        i = int(round(s_mc)) % track.n
        if track.bridge[i] or track.covered[i]:
            continue
        side = +1 if k % 2 == 0 else -1
        if side == -1 and (i >= 5320 or i <= 290):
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
        box(bucket, 'Suzuka_FacadePanel', (px, yg, pz), (2.4, 2.9, 1.9), yaw=yaw, faces='all')
        box(bucket, 'Suzuka_TileRoof', (px, yg + 2.9, pz), (2.7, 0.24, 2.2), yaw=yaw, faces='all')
        counts['marshal_cabins'] += 1

    # Illuminated Digital Flag Panels
    for k in range(28):
        s_fp = int(round((k + 0.5) * track.length2d / 28.0)) % track.n
        if track.bridge[s_fp] or track.covered[s_fp]:
            continue
        side = -1 if track.kappa[s_fp] >= 0 else +1
        if side == -1 and (s_fp >= 5320 or s_fp <= 290):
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
        box(bucket, 'Suzuka_FencePost', (px, yg, pz), (0.12, (yp - yg) + 0.4, 0.12), yaw=yaw, faces='sides')
        box(bucket, 'Suzuka_LmDarkSteel', (px, yp, pz), (0.88, 0.88, 0.16), yaw=yaw, faces='all')
        _add_upright_quad(bucket, 'Suzuka_PropFlagPanel', np.array([px, yp + 0.06, pz]) + n_f * 0.10,
                          0.76, 0.76, n_f, 0.0, 1.0, 1.0, 0.0)
        counts['flag_panels'] += 1

    return counts


def place_trees(city, track, glb, terrain_bucket=None):
    """Place RR3-inspired lush 3D Japanese cedars, pines, broadleaf woodland & shrubs across Suzuka."""
    t_lib = _extract_glb_nodes(RES / 'trees' / 'blender_3d_trees' / 'trees_temperate_monza.glb', {
        'Tree_Foliage': 'Suzuka_VegFoliage',
        'Tree_Bark': 'Suzuka_VegBark',
    })

    species_near = [s for s in (
        'cedar_near', 'scots_pine_near', 'cedar_near',
        'oak_near', 'maple_near', 'chestnut_near',
        'hornbeam_near', 'alder_near', 'lime_near',
    ) if s in t_lib]
    species_shrub = [s for s in ('elder_near', 'hazel_near') if s in t_lib]
    species_mid = [s for s in ('cedar_mid', 'scots_pine_mid', 'oak_mid', 'maple_mid',
                               'chestnut_mid', 'hornbeam_mid', 'alder_mid') if s in t_lib]
    species_far = [s for s in ('cedar_far', 'scots_pine_far', 'oak_far', 'maple_far',
                               'chestnut_far', 'hornbeam_far') if s in t_lib]

    bark_min_y = {}
    for nd_name, parts_list in t_lib.items():
        b_ys = [float(p_pos[:, 1].min()) for mat, p_pos, _, _, _, _ in parts_list if 'Bark' in mat and len(p_pos)]
        bark_min_y[nd_name] = min(b_ys) if b_ys else 0.0

    # Spatial 30 m hash of actual triangulated terrain mesh heights so chord sag never leaves floating trunks
    ter_grid = {}
    CELL = 30.0
    if terrain_bucket is not None:
        ter_mats = {'Suzuka_Grass', 'Suzuka_ForestFloor', 'Suzuka_Concrete', 'Suzuka_StreetAsphalt'}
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
    # 35 m Figure-8 crossover exclusion disc + paddock plaza + grandstands + buildings
    cross_disc = Point(float(track.xz[track.s_under, 0]), float(track.xz[track.s_under, 1])).buffer(35.0)
    blocked = (city.full_track_carve.buffer(4.0)
               .union(pit_fp)
               .union(city.water.buffer(5.5))
               .union(cross_disc)
               .buffer(0))
    gs_u = getattr(city, 'grandstand_union', None)
    if gs_u is not None and not gs_u.is_empty:
        blocked = blocked.union(gs_u.buffer(3.0)).buffer(0)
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
    rng = np.random.default_rng(1964)
    placed = []
    min_spacing_sq = 6.2 ** 2

    def _botanical_tint(node_name):
        if 'cedar' in node_name or 'pine' in node_name:
            return np.array([0.86, 0.96, 0.84, 1.0])
        if 'maple' in node_name and rng.random() < 0.14:
            return np.array([1.06, 0.94, 0.76, 1.0])
        if 'oak' in node_name or 'chestnut' in node_name or 'hornbeam' in node_name:
            return np.array([0.90, 0.96, 0.85, 1.0])
        return np.array([0.98, 1.03, 0.90, 1.0])

    def try_place(px, pz, node_name, sc, spacing_sq=min_spacing_sq, ground_sink=0.55):
        pt = Point(px, pz)
        if not city.land.contains(pt) or blocked.contains(pt):
            return False
        for ox, oz in placed:
            if (px - ox) ** 2 + (pz - oz) ** 2 < spacing_sq:
                return False
        y_ana = float(city.terrain_height(np.array([px]), np.array([pz]))[0])
        if terrain_bucket is not None:
            gy = _mesh_ground_y(px, pz)
            if gy is None:
                return False
            base_y = min(gy, y_ana)
        else:
            base_y = y_ana
        py = base_y - max(0.0, bark_min_y.get(node_name, 0.0) * sc) - ground_sink
        yaw = float(rng.uniform(0, 2 * math.pi))
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        T = np.array([px, py, pz])
        btint = _botanical_tint(node_name)
        for mat, pos, nrm, uv, idx, col in t_lib[node_name]:
            bkt = foliage_bucket if 'Foliage' in mat else bark_bucket
            n_rot = nrm @ R.T
            c_out = col
            if 'Foliage' in mat:
                n_rot[:, 1] = np.maximum(n_rot[:, 1], 0.16)
                n_rot /= np.maximum(np.linalg.norm(n_rot, axis=1, keepdims=True), 1e-6)
                c_out = (col * btint) if col is not None else np.broadcast_to(btint, (len(pos), 4))
            bkt.add(mat, (pos * sc) @ R.T + T, n_rot, uv, idx, center=T, col=c_out)
        placed.append((px, pz))
        return True

    # 1. Near Suzuka 3D Hero Woodland (~680 3D trees across 6..115 m, NO flat cards near track!)
    near_count = 0
    for s in np.arange(8.0, track.length2d - 8.0, 12.5):
        if near_count >= 440:
            break
        i = int(round(s)) % track.n
        if track.bridge[i] or track.covered[i]:
            continue
        for side in (+1, -1):
            dist_out = float(rng.uniform(6.0, 46.0))
            xz, _ = track.barrier_xy(side, [i], extra=dist_out)
            px, pz = float(xz[0, 0]), float(xz[0, 1])
            sp = rng.choice(species_near)
            if try_place(px, pz, sp, float(rng.uniform(0.84, 1.24))):
                near_count += 1
    for _ in range(1600):
        if near_count >= 680:
            break
        px = float(rng.uniform(-2420.0, 1120.0))
        pz = float(rng.uniform(-1480.0, 1580.0))
        d, _ = city.track_tree.query([px, pz])
        if 38.0 <= d <= 115.0:
            if try_place(px, pz, rng.choice(species_near), float(rng.uniform(0.88, 1.28))):
                near_count += 1

    # 1B. Roadside Undergrowth & Forest-Edge Shrubs (~420 low bushes between barriers and tree trunks)
    shrub_count = 0
    if species_shrub:
        for _ in range(1800):
            if shrub_count >= 420:
                break
            i = int(rng.integers(0, track.n))
            if track.bridge[i] or track.covered[i]:
                continue
            side = +1 if rng.random() < 0.5 else -1
            dist_out = float(rng.uniform(8.0, 52.0))
            xz, _ = track.barrier_xy(side, [i], extra=dist_out)
            px, pz = float(xz[0, 0]), float(xz[0, 1])
            if try_place(px, pz, rng.choice(species_shrub), float(rng.uniform(0.80, 1.35)),
                         spacing_sq=4.2 ** 2, ground_sink=0.22):
                shrub_count += 1

    # 2. Mid Suzuka Hills & West Woodlands (~950 *_mid trees strictly outside 115 m!)
    mid_count = 0
    for _ in range(2800):
        if mid_count >= 950:
            break
        px = float(rng.uniform(-2420.0, 1120.0))
        pz = float(rng.uniform(-1480.0, 1580.0))
        d, _ = city.track_tree.query([px, pz])
        if 115.0 <= d <= 280.0:
            if try_place(px, pz, rng.choice(species_mid), float(rng.uniform(0.92, 1.38))):
                mid_count += 1

    # 3. Far Mie Woodland Ridges (~1,400 *_far trees across 280..1050 m)
    far_count = 0
    for _ in range(3200):
        if far_count >= 1400:
            break
        px = float(rng.uniform(-2480.0, 1180.0))
        pz = float(rng.uniform(-1530.0, 1630.0))
        d, _ = city.track_tree.query([px, pz])
        if 280.0 <= d <= 1050.0:
            if try_place(px, pz, rng.choice(species_far), float(rng.uniform(1.0, 1.48))):
                far_count += 1

    from suzuka_materials import MATERIALS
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
