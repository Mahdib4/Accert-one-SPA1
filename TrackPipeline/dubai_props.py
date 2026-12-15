"""Dubai Circuit (Abu Dhabi / Yas Marina GP) props, yachts, sponsor bridges, floodlights,
micro-details (TV camera towers, Jumbotrons, FIA marshal cabins, digital flag panels, brake boards),
and mobile-budgeted formal palm boulevards + oasis groves.

Reuses self-contained GLBs from Resources/assets/:
  - yacht_variants.glb (docked superyachts in Yas Marina basin)
  - trackside_furniture.glb (TV camera towers)
  - trees_mediterranean_monaco.glb (phoenix date palms, washingtonia fan palms, cypress, olive, oleander, bougainvillea)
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
import dubai_pit as pit  # noqa: E402
from dubai_geo import PIPELINE_DIR  # noqa: E402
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
    """Extract named node meshes into Unity-space part dicts (negating X on pos & normal)."""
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
    """Add an upright quad guaranteed left-to-right & right-side-up in Unity space."""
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


def place_yachts(city, bucket):
    """Place 30 varied luxury mega-yachts cleanly inside Yas Marina water basin."""
    if city.marina_poly.is_empty:
        return 0
    y_lib = _extract_glb_nodes(RES / 'props' / 'yacht_variants.glb', {
        'Monaco_P2YachtGloss': 'Dubai_P2YachtGloss',
        'Monaco_P2YachtMatte': 'Dubai_P2YachtMatte',
        'Monaco_P2YachtRail': 'Dubai_P2YachtRail',
    })
    variants = ['sport_16_grey', 'motor_19', 'sport_23', 'motor_28', 'motor_36_grey',
                'motor_42', 'superyacht_52_navy', 'superyacht_62', 'superyacht_74_navy', 'superyacht_88']
    variants = [v for v in variants if v in y_lib]
    if not variants:
        return 0

    spots = [
        (142.0, -332.0, 2.1, 'motor_28'), (168.0, -342.0, 2.1, 'superyacht_52_navy'),
        (182.0, -356.0, 2.1, 'motor_36_grey'), (208.0, -366.0, 2.1, 'superyacht_62'),
        (222.0, -386.0, 2.1, 'motor_42'), (248.0, -396.0, 2.1, 'superyacht_74_navy'),
        (262.0, -420.0, 2.1, 'motor_28'), (288.0, -432.0, 2.1, 'superyacht_88'),
        (298.0, -460.0, 2.1, 'superyacht_52_navy'), (324.0, -472.0, 2.1, 'motor_36_grey'),
        (110.0, -420.0, 0.0, 'motor_19'), (134.0, -422.0, 0.0, 'sport_23'),
        (112.0, -445.0, 3.1, 'motor_28'), (138.0, -446.0, 3.1, 'superyacht_62'),
        (165.0, -480.0, 0.4, 'motor_42'), (205.0, -505.0, 0.4, 'superyacht_74_navy'),
        (245.0, -525.0, 0.4, 'motor_36_grey'), (285.0, -540.0, 0.4, 'superyacht_52_navy'),
        (330.0, -545.0, 0.3, 'motor_28'), (365.0, -535.0, -0.2, 'superyacht_88'),
        (195.0, -425.0, 1.8, 'sport_16_grey'), (255.0, -465.0, 1.9, 'motor_19'),
        (315.0, -505.0, 1.6, 'sport_23'), (150.0, -385.0, 2.1, 'motor_36_grey'),
        (215.0, -455.0, 1.2, 'motor_42'), (270.0, -495.0, 1.1, 'superyacht_52_navy'),
        (172.0, -405.0, 1.9, 'sport_23'), (232.0, -435.0, 2.0, 'motor_19'),
        (292.0, -485.0, 1.7, 'superyacht_62'), (345.0, -505.0, 1.4, 'motor_42'),
    ]
    placed = 0
    for yx, yz, yaw, var in spots:
        if city.marina_poly.contains(Point(yx, yz).buffer(5.5)):
            _place_parts(bucket, y_lib[var], (yx, 0.0, yz), yaw_rad=yaw, scale=1.0)
            placed += 1
    return placed


def place_gantry_and_bridges(city, track, bucket):
    """Build grounded Start/Finish gantry + 4 readable Overhead Sponsor Bridges (>= 7.2 m clear headroom)."""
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
        yb_p = float(city.terrain_height(np.array([p[0]]), np.array([p[1]]))[0]) - 1.5
        h_p = max(9.5, (y0 + clear_h + 2.4) - yb_p)
        box(bucket, 'Dubai_LmWhiteSteel', (p[0], yb_p, p[1]), (1.2, h_p, 1.5), yaw=yaw, faces='all')

    mid_off = (span_l - span_r) * 0.5
    total_w = span_l + span_r + 1.2
    pm = track.xz[i0] + l[[0, 2]] * mid_off
    box(bucket, 'Dubai_LmDarkSteel', (pm[0], y0 + clear_h, pm[1]), (total_w, 1.9, 1.5), yaw=yaw, faces='all')
    # 5 Red Start Light Pods facing approaching grid (-f)
    for k in range(-2, 3):
        lp = track.xz[i0] + l[[0, 2]] * (k * 1.45) - f[[0, 2]] * 0.77
        box(bucket, 'Dubai_StartLight', (lp[0], y0 + clear_h + 0.18, lp[1]), (0.55, 0.52, 0.14), yaw=yaw, faces='all')
    # Upright Accert One Championship Title Fascia on Start Gantry (both faces 100% readable!)
    g_c = np.array([track.xz[i0, 0], y0 + clear_h + 0.78, track.xz[i0, 1]])
    _add_upright_quad(bucket, 'Dubai_BridgeBanner', g_c - f * 0.78, 12.0, 1.05, -f, 0.0, 1.0, 1.0, 0.75)
    _add_upright_quad(bucket, 'Dubai_BridgeBanner', g_c + f * 0.78, 12.0, 1.05, +f, 0.0, 1.0, 1.0, 0.75)

    # 2. 4 Overhead Championship Sponsor Bridges clear of Pit Building & Hotel Canopy!
    bridge_stations = [820, 1920, 3080, 4680]
    for row_k, s_b in enumerate(bridge_stations):
        i = s_b % track.n
        fb = np.array([track.fwd[i, 0], 0.0, track.fwd[i, 1]])
        lb = np.array([track.left[i, 0], 0.0, track.left[i, 1]])
        yb = float(track.y[i])
        yaw_b = math.atan2(fb[0], fb[2])
        sl = float(track.barrier_left[i]) + 2.4
        sr = float(track.barrier_right[i]) + 2.4
        br_y = yb + 7.4
        for off in (sl, -sr):
            p = track.xz[i] + lb[[0, 2]] * off
            yt_g = float(city.terrain_height(np.array([p[0]]), np.array([p[1]]))[0]) - 1.5
            h_tow = max(9.6, (br_y + 2.6) - yt_g)
            box(bucket, 'Dubai_LmWhiteSteel', (p[0], yt_g, p[1]), (1.6, h_tow, 2.2), yaw=yaw_b, faces='all')
            box(bucket, 'Dubai_FacadeModern', (p[0], yt_g + 0.3, p[1]), (1.45, h_tow - 0.5, 2.05), yaw=yaw_b, faces='all')

        mid_o = (sl - sr) * 0.5
        tw = sl + sr + 1.6
        cm = track.xz[i] + lb[[0, 2]] * mid_o
        box(bucket, 'Dubai_LmWhiteSteel', (cm[0], br_y, cm[1]), (tw, 2.25, 2.2), yaw=yaw_b, faces='all')

        # Front (-fb) and Rear (+fb) Bridge Sponsor Banners (100% U_readable, V_upright!)
        v0, v1 = row_k / 4.0, (row_k + 1) / 4.0
        for n_f in (-fb, fb):
            center_f = np.array([cm[0], br_y + 0.16, cm[1]]) + n_f * 1.13
            _add_upright_quad(bucket, 'Dubai_BridgeBanner', center_f, tw * 0.86, 1.92, n_f, 0.0, 1.0, v1, v0)
    return 5


def place_floodlights_and_boards(city, track, bucket):
    """Place ~92 grounded Abu Dhabi floodlight towers + 18 readable FIA brake boards."""
    pit_fp = pit.footprint_polygon(track, 2.0)
    shapely.prepare(pit_fp)
    masts = 0
    for k, s in enumerate(np.arange(25.0, track.length2d - 20.0, 52.0)):
        i = int(round(s)) % track.n
        side = +1 if k % 2 == 0 else -1
        if 4330 <= i <= 4470:
            continue
        if side == -1 and (i >= 4985 or i <= 230):
            continue
        xz, inward = track.barrier_xy(side, [i], extra=2.6)
        px, pz = float(xz[0, 0]), float(xz[0, 1])
        pt = Point(px, pz)
        if not city.land.contains(pt) or pit_fp.contains(pt):
            continue
        if not city.building_union.is_empty and city.building_union.contains(pt):
            continue
        y_base = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 1.2
        inw = inward[0] / max(float(np.linalg.norm(inward[0])), 1e-9)
        yaw = math.atan2(inw[0], inw[1])
        # Concrete plinth + sleek white steel mast + cantilever arm + lamp head
        box(bucket, 'Dubai_Concrete', (px, y_base, pz), (1.25, 2.1, 1.25), yaw=yaw, faces='all')
        box(bucket, 'Dubai_LmWhiteSteel', (px, y_base + 1.5, pz), (0.52, 22.0, 0.52), yaw=yaw, faces='sides')
        arm_x, arm_z = px + inw[0] * 1.6, pz + inw[1] * 1.6
        box(bucket, 'Dubai_LmWhiteSteel', (arm_x, y_base + 23.1, arm_z), (4.8, 1.4, 0.65), yaw=yaw, faces='all')
        head_x, head_z = arm_x + inw[0] * 0.36, arm_z + inw[1] * 0.36
        box(bucket, 'Dubai_LampHead', (head_x, y_base + 23.2, head_z), (4.3, 1.0, 0.16), yaw=yaw, faces='all')
        masts += 1

    # 18 Readable Brake Distance Boards (150, 100, 50 m) ahead of T1, T5, T6, T9, T12, T16
    boards = 0
    for apex_s, outside_side in [(240, +1), (1295, -1), (2506, -1), (3515, -1), (4220, +1), (4985, +1)]:
        for row_k, dist_before in enumerate((150, 100, 50)):
            i = (apex_s - dist_before) % track.n
            xz, inward = track.barrier_xy(outside_side, [i], extra=0.85)
            px, pz = float(xz[0, 0]), float(xz[0, 1])
            f = track.fwd[i]
            n_f = np.array([-f[0], 0.0, -f[1]])
            yaw = math.atan2(n_f[0], n_f[2])
            yg = min(float(track.y[i]), float(city.terrain_height(np.array([px]), np.array([pz]))[0])) - 0.6
            y_board = float(track.y[i]) + 1.35
            box(bucket, 'Dubai_FencePost', (px, yg, pz), (0.14, (y_board - yg) + 0.1, 0.14), yaw=yaw, faces='sides')
            v0, v1 = row_k / 3.0, (row_k + 1) / 3.0
            _add_upright_quad(bucket, 'Dubai_BrakeBoard', np.array([px, y_board, pz]) + n_f * 0.08,
                              1.8, 0.90, n_f, 0.0, 1.0, v1, v0)
            _add_upright_quad(bucket, 'Dubai_BannerBack', np.array([px, y_board, pz]) + n_f * 0.05,
                              1.8, 0.90, -n_f, 0.0, 1.0, 1.0, 0.0)
            boards += 1
    return masts, boards


def place_micro_props(city, track, bucket):
    """Place TV camera towers, giant Jumbotron video screens, FIA marshal cabins & digital LED flag panels."""
    pit_fp = pit.footprint_polygon(track, 2.0)
    shapely.prepare(pit_fp)
    counts = dict(tv_towers=0, video_screens=0, marshal_cabins=0, fia_panels=0)

    # 1. TV Camera Towers from Resources trackside_furniture.glb
    try:
        furn = _extract_glb_nodes(RES / 'props' / 'trackside_furniture.glb', {
            'Austin_TrackKit': 'Dubai_TrackKit',
        })
    except Exception:
        furn = {}

    tv_nodes = [k for k in ('Furniture_tv_tower_90', 'Furniture_tv_tower_65') if k in furn]
    if tv_nodes:
        for idx_tv, (s_tv, side_tv) in enumerate([
            (265, +1), (725, -1), (1300, +1), (2515, +1),
            (3590, +1), (4235, -1), (4460, -1), (4990, -1),
        ]):
            i = s_tv % track.n
            xz, inw = track.barrier_xy(side_tv, [i], extra=2.2)
            px, pz = float(xz[0, 0]), float(xz[0, 1])
            pt = Point(px, pz)
            if not city.land.contains(pt) or pit_fp.contains(pt):
                continue
            yg = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 0.5
            yaw = math.atan2(inw[0, 0], inw[0, 1])
            _place_parts(bucket, furn[tv_nodes[idx_tv % len(tv_nodes)]], (px, yg, pz), yaw_rad=yaw, scale=1.0)
            counts['tv_towers'] += 1

    # 2. 6 Giant Broadcast Video Screens facing the Grandstands & Abu Dhabi Hill
    for s_vs, side_vs in [
        (5220, -1),   # Main Straight facing Main Grandstand
        (1310, -1),   # North Hairpin facing North Grandstand
        (2530, -1),   # Chicane facing West Grandstand
        (3660, +1),   # Marsa facing South Grandstand
        (4760, +1),   # Marina facing Marina Grandstand
        (4920, +1),   # Abu Dhabi Hill lawn
    ]:
        i = s_vs % track.n
        xz, inw = track.barrier_xy(side_vs, [i], extra=3.8)
        px, pz = float(xz[0, 0]), float(xz[0, 1])
        pt = Point(px, pz)
        if not city.land.contains(pt) or pit_fp.contains(pt):
            continue
        yg = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 1.0
        n_f = np.array([inw[0, 0], 0.0, inw[0, 1]])
        n_f /= max(float(np.linalg.norm(n_f)), 1e-9)
        yaw = math.atan2(n_f[0], n_f[2])
        # Grounded steel piers + dark frame + glowing Jumbotron screen
        r_vec = np.cross(n_f, np.array([0.0, 1.0, 0.0]))
        for s_off in (-3.2, 3.2):
            box(bucket, 'Dubai_LmDarkSteel', (px + r_vec[0] * s_off, yg, pz + r_vec[2] * s_off), (0.55, 6.2, 0.55), yaw=yaw, faces='all')
        y_scr = yg + 4.8
        box(bucket, 'Dubai_LmDarkSteel', (px, y_scr, pz), (9.0, 4.7, 0.45), yaw=yaw, faces='all')
        _add_upright_quad(bucket, 'Dubai_PropVideoScreen', np.array([px, y_scr + 0.15, pz]) + n_f * 0.25,
                          8.5, 4.3, n_f, 0.0, 1.0, 1.0, 0.0)
        counts['video_screens'] += 1

    # 3. 16 FIA Marshal Cabins along barrier service openings
    for k, s_mc in enumerate(np.arange(140.0, track.length2d - 120.0, 320.0)):
        i = int(round(s_mc)) % track.n
        side = +1 if k % 2 == 0 else -1
        if side == -1 and (i >= 4980 or i <= 240):
            continue
        xz, inw = track.barrier_xy(side, [i], extra=2.0)
        px, pz = float(xz[0, 0]), float(xz[0, 1])
        pt = Point(px, pz)
        if not city.land.contains(pt) or pit_fp.contains(pt):
            continue
        if not city.building_union.is_empty and city.building_union.contains(pt):
            continue
        yg = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 0.6
        yaw = math.atan2(inw[0, 0], inw[0, 1])
        box(bucket, 'Dubai_FacadeModern', (px, yg, pz), (2.4, 2.7, 1.9), yaw=yaw, faces='all')
        box(bucket, 'Dubai_LmWhiteSteel', (px, yg + 2.7, pz), (2.7, 0.18, 2.2), yaw=yaw, faces='all')
        counts['marshal_cabins'] += 1

    # 4. 24 Illuminated Digital FIA LED Green Flag Panels facing approaching cars
    for k in range(24):
        s_fp = int(round((k + 0.5) * track.length2d / 24.0)) % track.n
        side = -1 if track.kappa[s_fp] >= 0 else +1
        if side == -1 and (s_fp >= 4985 or s_fp <= 230):
            side = +1
        xz, _ = track.barrier_xy(side, [s_fp], extra=0.45)
        px, pz = float(xz[0, 0]), float(xz[0, 1])
        pt = Point(px, pz)
        if not city.land.contains(pt):
            continue
        f = track.fwd[s_fp]
        n_f = np.array([-f[0], 0.0, -f[1]])
        yaw = math.atan2(n_f[0], n_f[2])
        yg = min(float(track.y[s_fp]), float(city.terrain_height(np.array([px]), np.array([pz]))[0])) - 0.5
        yp = float(track.y[s_fp]) + 1.65
        box(bucket, 'Dubai_FencePost', (px, yg, pz), (0.12, (yp - yg) + 0.4, 0.12), yaw=yaw, faces='sides')
        box(bucket, 'Dubai_LmDarkSteel', (px, yp, pz), (0.88, 0.88, 0.16), yaw=yaw, faces='all')
        _add_upright_quad(bucket, 'Dubai_PropFlagPanel', np.array([px, yp + 0.06, pz]) + n_f * 0.10,
                          0.76, 0.76, n_f, 0.0, 1.0, 1.0, 0.0)
        counts['fia_panels'] += 1

    return counts


def place_trees(city, track, glb):
    """Place ~1,350 lush grounded palms, flowering oleander/bougainvillea shrubs & oasis groves within mobile tri budget."""
    t_lib = _extract_glb_nodes(RES / 'trees' / 'blender_3d_trees' / 'trees_mediterranean_monaco.glb', {
        'Tree_Foliage': 'Dubai_VegFoliage',
        'Tree_Bark': 'Dubai_VegBark',
    })
    palms_near = [s for s in ('phoenix_near', 'washingtonia_near') if s in t_lib]
    shrubs_near = [s for s in ('oleander_near', 'bougainvillea_near', 'pittosporum_near', 'cypress_near') if s in t_lib]
    species_mid = [s for s in ('phoenix_mid', 'washingtonia_mid', 'cypress_mid', 'olive_mid', 'oleander_mid', 'stone_pine_mid') if s in t_lib]
    species_far = [s for s in ('cypress_far', 'oleander_far', 'pittosporum_far', 'aleppo_pine_far', 'phoenix_far') if s in t_lib]

    pit_fp = pit.footprint_polygon(track, 2.5)
    blocked = city.carve.buffer(2.4).union(pit_fp).union(city.water.buffer(2.0)).buffer(0)
    if not city.building_union.is_empty:
        blocked = blocked.union(city.building_union.buffer(2.2)).buffer(0)
    shapely.prepare(blocked)
    shapely.prepare(city.land)

    foliage_bucket = Bucket(tile=200.0)
    bark_bucket = Bucket(tile=200.0)
    planter_bucket = Bucket(tile=220.0)
    rng = np.random.default_rng(2026)
    placed = []
    min_spacing_sq = 8.5 ** 2

    def try_place(px, pz, node_name, sc, add_planter=False):
        pt = Point(px, pz)
        if not city.land.contains(pt) or blocked.contains(pt):
            return False
        for ox, oz in placed:
            if (px - ox) ** 2 + (pz - oz) ** 2 < min_spacing_sq:
                return False
        # Sink tree base -0.35 m into subdivided terrain so root base (-0.40 -> -0.75) never floats on slopes!
        py = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 0.35
        yaw = float(rng.uniform(0, 2 * math.pi))
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        T = np.array([px, py, pz])
        for mat, pos, nrm, uv, idx, col in t_lib[node_name]:
            bkt = foliage_bucket if 'Foliage' in mat else bark_bucket
            n_rot = nrm @ R.T
            if 'Foliage' in mat:
                # Guarantee healthy upward canopy shading normals
                n_rot[:, 1] = np.maximum(n_rot[:, 1], 0.14)
                n_rot /= np.maximum(np.linalg.norm(n_rot, axis=1, keepdims=True), 1e-6)
            bkt.add(mat, (pos * sc) @ R.T + T, n_rot, uv, idx, center=T, col=col)
        if add_planter:
            box(planter_bucket, 'Dubai_Pavement', (px, py - 0.15, pz), (2.4, 0.45, 2.4), yaw=yaw, faces='all')
        placed.append((px, pz))
        return True

    # 1. Formal Palm Boulevards & Colourful Coastal Shrubs (0..38 m): ~110 hero palms + ~240 shrubs/mid palms!
    palm_count = 0
    for s in np.arange(8.0, track.length2d - 8.0, 16.0):
        i = int(round(s)) % track.n
        for side in (+1, -1):
            dist_out = float(rng.uniform(4.2, 24.0))
            xz, _ = track.barrier_xy(side, [i], extra=dist_out)
            px, pz = float(xz[0, 0]), float(xz[0, 1])
            r_choice = rng.random()
            if r_choice < 0.24 and palm_count < 115:
                sp = rng.choice(palms_near)
                add_pl = (i >= 4900 or i <= 260) or (4320 <= i <= 4850)
                if try_place(px, pz, sp, float(rng.uniform(0.90, 1.25)), add_planter=add_pl):
                    palm_count += 1
            elif r_choice < 0.56 and shrubs_near:
                try_place(px, pz, rng.choice(shrubs_near), float(rng.uniform(0.85, 1.35)))
            else:
                try_place(px, pz, rng.choice(species_mid), float(rng.uniform(0.85, 1.28)))

    # 2. Mid-distance Oasis, Abu Dhabi Hill & Yas Links Groves (38..185 m, low-poly *_mid!)
    for _ in range(720):
        px = float(rng.uniform(-950.0, 980.0))
        pz = float(rng.uniform(-1080.0, 1340.0))
        d, _ = city.track_tree.query([px, pz])
        if 38.0 <= d <= 185.0:
            try_place(px, pz, rng.choice(species_mid), float(rng.uniform(0.85, 1.35)))

    # 3. Far Horizon Oasis Clusters (185..720 m, ultra-light *_far!)
    for _ in range(750):
        px = float(rng.uniform(-1300.0, 1300.0))
        pz = float(rng.uniform(-1400.0, 1800.0))
        d, _ = city.track_tree.query([px, pz])
        if 185.0 <= d <= 720.0:
            try_place(px, pz, rng.choice(species_far), float(rng.uniform(0.90, 1.45)))

    from dubai_materials import MATERIALS
    t_grp = glb.group('Vegetation')
    for tile, parts in foliage_bucket.parts():
        m = glb.mesh(f'Trees_{tile}', parts, MATERIALS)
        glb.add(f'Trees_{tile}', m, t_grp)
    for tile, parts in bark_bucket.parts():
        m = glb.mesh(f'Trunks_{tile}', parts, MATERIALS)
        glb.add(f'Trunks_{tile}', m, t_grp)
    for tile, parts in planter_bucket.parts():
        m = glb.mesh(f'Planters_{tile}', parts, MATERIALS)
        glb.add(f'Planters_{tile}', m, t_grp)

    return dict(
        trees_placed=len(placed),
        hero_palms=palm_count,
        tree_tris=foliage_bucket.triangle_count() + bark_bucket.triangle_count(),
    )
