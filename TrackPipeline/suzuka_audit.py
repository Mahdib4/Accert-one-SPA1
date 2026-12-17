#!/usr/bin/env python3
"""Deep physics, geometry, Figure-8 headroom, UV-readability, zero-floating, audience & trademark audit for SuzukaCircuit."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from suzuka_geo import UNITY_PROJECT, load_osm, projection_for  # noqa: E402
from suzuka_track import DEM, Track  # noqa: E402
from suzuka_city import City  # noqa: E402
import suzuka_pit as pit  # noqa: E402
from pit_lane_glb_nov05 import Glb  # noqa: E402

GLB_PATH = UNITY_PROJECT / 'Assets' / 'Models' / 'Circuits' / 'SuzukaCircuit' / 'suzuka_circuit.glb'
ROUTE_PATH = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Circuits' / 'Routes' / 'SuzukaCircuit.json'
PIT_PATH = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Circuits' / 'Pits' / 'SuzukaCircuit.json'
FORBIDDEN_WORDS = [
    'pirelli', 'aramco', 'rolex', 'heineken', 'dhl', 'qatar', 'fia', 'formula 1', 'honda', 'mobilityland',
]


def ray_hit_up_tris(tris, x, z, y_min=-20.0, y_max=260.0):
    tmin = tris[:, :, [0, 2]].min(axis=1)
    tmax = tris[:, :, [0, 2]].max(axis=1)
    cand = (tmin[:, 0] <= x + 1e-4) & (tmax[:, 0] >= x - 1e-4) & (tmin[:, 1] <= z + 1e-4) & (tmax[:, 1] >= z - 1e-4)
    ys = []
    for t in tris[cand]:
        a, b, c = t[0], t[1], t[2]
        v0, v1 = c[[0, 2]] - a[[0, 2]], b[[0, 2]] - a[[0, 2]]
        d00, d01, d11 = float(v0 @ v0), float(v0 @ v1), float(v1 @ v1)
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-10:
            continue
        w0, w1 = x - a[0], z - a[2]
        d20, d21 = w0 * v0[0] + w1 * v0[1], w0 * v1[0] + w1 * v1[1]
        u = (d11 * d20 - d01 * d21) / den
        v = (d00 * d21 - d01 * d20) / den
        if u >= -1e-4 and v >= -1e-4 and (u + v) <= 1.0 + 1e-4:
            y = a[1] + u * (c[1] - a[1]) + v * (b[1] - a[1])
            if y_min <= y <= y_max:
                n = np.cross(b - a, c - a)
                ln = float(np.linalg.norm(n))
                ny = abs(float(n[1])) / ln if ln > 1e-9 else 0.0
                ys.append((float(y), ny))
    return ys


def audit_uv_orientation(glb: Glb):
    targets = (
        'Suzuka_Banner', 'Suzuka_BridgeBanner', 'Suzuka_BrakeBoard', 'Suzuka_PitSign80',
        'Suzuka_PitGarage', 'Suzuka_P2Crowd', 'Suzuka_PropVideoScreen', 'Suzuka_PropFlagPanel',
        'Suzuka_TruckLivery', 'Suzuka_LeaderTower',
    )
    g = glb.gltf
    total_mirrored = total_upsidedown = crowd_tris = 0
    crowd_max_vspan = 0.0
    for target in targets:
        ok_u = bad_u = ok_v = bad_v = 0
        for m in g['meshes']:
            for p in m['primitives']:
                if g['materials'][p['material']]['name'] != target:
                    continue
                pos = glb._read_acc(p['attributes']['POSITION']).astype(float).copy()
                nrm = glb._read_acc(p['attributes']['NORMAL']).astype(float).copy()
                pos[:, 0] *= -1.0
                nrm[:, 0] *= -1.0
                uv = glb._read_acc(p['attributes']['TEXCOORD_0']).astype(float)
                idx = glb._read_acc(p['indices']).reshape(-1, 3)
                if target == 'Suzuka_P2Crowd':
                    crowd_tris += len(idx)
                    if len(idx):
                        tri_v = uv[idx, 1]
                        crowd_max_vspan = max(crowd_max_vspan, float((tri_v.max(1) - tri_v.min(1)).max()))
                for tri in idx:
                    p0, p1, p2 = pos[tri[0]], pos[tri[1]], pos[tri[2]]
                    u0, u1, u2 = uv[tri[0]], uv[tri[1]], uv[tri[2]]
                    du1, dv1 = u1 - u0
                    du2, dv2 = u2 - u0
                    det = du1 * dv2 - dv1 * du2
                    if abs(det) < 1e-8:
                        continue
                    e1, e2 = p1 - p0, p2 - p0
                    dPdu = (e1 * dv2 - e2 * dv1) / det
                    dPdv = (-e1 * du2 + e2 * du1) / det
                    n = nrm[tri[0]]
                    n_xz = np.array([n[0], 0.0, n[2]])
                    if np.linalg.norm(n_xz) < 0.1:
                        continue
                    n_xz /= np.linalg.norm(n_xz)
                    v_right = np.cross(n_xz, np.array([0.0, 1.0, 0.0]))
                    if np.dot(dPdu, v_right) > 0:
                        ok_u += 1
                    else:
                        bad_u += 1
                    if dPdv[1] < 0:
                        ok_v += 1
                    else:
                        bad_v += 1
        total_mirrored += bad_u
        total_upsidedown += bad_v
        print(f'[UV] {target:24s}: U_ok={ok_u:5d} U_bad={bad_u:3d} | V_ok={ok_v:5d} V_bad={bad_v:3d}')
    return total_mirrored, total_upsidedown, crowd_tris, crowd_max_vspan


def audit_grounding(glb: Glb):
    g = glb.gltf
    parent = {}
    for i, n in enumerate(g['nodes']):
        for ch in n.get('children', []):
            parent[ch] = n.get('name', str(i))

    ground_tris = []
    support_tris = []
    for i, n in enumerate(g['nodes']):
        if 'mesh' not in n:
            continue
        par = parent.get(i)
        m = g['meshes'][n['mesh']]
        for p in m['primitives']:
            mn = g['materials'][p['material']]['name']
            pos = glb._read_acc(p['attributes']['POSITION']).astype(float).copy()
            pos[:, 0] *= -1.0
            idx = glb._read_acc(p['indices']).reshape(-1, 3)
            if par in ('Terrain', 'Track', 'Backdrop') and mn in (
                'Suzuka_Grass', 'Suzuka_ForestFloor', 'Suzuka_Concrete', 'Suzuka_StreetAsphalt',
                'Suzuka_Asphalt', 'Suzuka_RunOff', 'Suzuka_RunOffStripe', 'Suzuka_Gravel',
                'Suzuka_PitLane', 'Suzuka_Water', 'Suzuka_BackdropTerrain',
            ):
                ground_tris.append(pos[idx])
            if par in ('Buildings', 'Landmarks') and (
                'Roof' in mn or 'Concrete' in mn or 'Facade' in mn or 'Glass' in mn or 'Canopy' in mn
            ):
                ts = pos[idx]
                nrm = np.cross(ts[:, 1] - ts[:, 0], ts[:, 2] - ts[:, 0])
                ln = np.linalg.norm(nrm, axis=1) + 1e-12
                horiz = np.abs(nrm[:, 1]) / ln > 0.7
                if horiz.any():
                    support_tris.append(ts[horiz])

    T = np.concatenate(ground_tris, axis=0)
    tmin_x, tmax_x = T[:, :, 0].min(1), T[:, :, 0].max(1)
    tmin_z, tmax_z = T[:, :, 2].min(1), T[:, :, 2].max(1)
    S = np.concatenate(support_tris, axis=0)
    smin_x, smax_x = S[:, :, 0].min(1), S[:, :, 0].max(1)
    smin_z, smax_z = S[:, :, 2].min(1), S[:, :, 2].max(1)

    def _ray_highest_y(tris, mx, Mx, mz, Mz, px, pz, below_y=None):
        cand = np.nonzero((mx <= px + 0.05) & (Mx >= px - 0.05) & (mz <= pz + 0.05) & (Mz >= pz - 0.05))[0]
        best = None
        for t in tris[cand]:
            a, b_, c = t[0], t[1], t[2]
            v0x, v0z = c[0] - a[0], c[2] - a[2]
            v1x, v1z = b_[0] - a[0], b_[2] - a[2]
            v2x, v2z = px - a[0], pz - a[2]
            dot00, dot01, dot02 = v0x * v0x + v0z * v0z, v0x * v1x + v0z * v1z, v0x * v2x + v0z * v2z
            dot11, dot12 = v1x * v1x + v1z * v1z, v1x * v2x + v1z * v2z
            den = dot00 * dot11 - dot01 * dot01
            if abs(den) < 1e-10:
                continue
            u = (dot11 * dot02 - dot01 * dot12) / den
            v = (dot00 * dot12 - dot01 * dot02) / den
            if u >= -1e-3 and v >= -1e-3 and u + v <= 1.0 + 1e-3:
                y = a[1] + u * (c[1] - a[1]) + v * (b_[1] - a[1])
                if below_y is not None and y > below_y + 0.25:
                    continue
                if best is None or y > best:
                    best = y
        return best

    def _connected_components(par_name, mat_set):
        comps_out = []
        for i, n in enumerate(g['nodes']):
            if 'mesh' not in n or parent.get(i) != par_name:
                continue
            m = g['meshes'][n['mesh']]
            v_list, t_list, v_off = [], [], 0
            for p in m['primitives']:
                if g['materials'][p['material']]['name'] not in mat_set:
                    continue
                pos = glb._read_acc(p['attributes']['POSITION']).astype(float).copy()
                pos[:, 0] *= -1.0
                idx = glb._read_acc(p['indices']).reshape(-1, 3) + v_off
                v_list.append(pos)
                t_list.append(idx)
                v_off += len(pos)
            if not v_list:
                continue
            V, F = np.vstack(v_list), np.vstack(t_list)
            keys = np.round(V * 50.0).astype(np.int64)
            _, inv = np.unique(keys, axis=0, return_inverse=True)
            uf = list(range(int(inv.max()) + 1))

            def _find(x):
                while uf[x] != x:
                    uf[x] = uf[uf[x]]
                    x = uf[x]
                return x

            for a, b_, c in inv[F]:
                ra, rb, rc = _find(int(a)), _find(int(b_)), _find(int(c))
                if ra != rb:
                    uf[rb] = ra
                if ra != rc:
                    uf[rc] = ra
            grp = defaultdict(list)
            for vi in range(len(V)):
                grp[_find(int(inv[vi]))].append(vi)
            for vis in grp.values():
                comps_out.append((m.get('name', ''), V[vis]))
        return comps_out

    floating_total = 0

    b_comps = _connected_components('Buildings', {
        'Suzuka_FacadeModern', 'Suzuka_FacadePanel', 'Suzuka_FacadeTrim', 'Suzuka_BldGlass',
        'Suzuka_TileRoof', 'Suzuka_RoofMembrane',
    })
    b_roof = 0
    b_float = []
    for mname, pts in b_comps:
        ymin = float(pts[:, 1].min())
        base = pts[pts[:, 1] <= ymin + 0.25]
        cx, cz = float(base[:, 0].mean()), float(base[:, 2].mean())
        sample_pts = [np.array([cx, ymin, cz])]
        sample_pts.extend(base[::max(1, len(base) // 6)])
        g_gaps = [sp[1] - gy for sp in sample_pts if (gy := _ray_highest_y(T, tmin_x, tmax_x, tmin_z, tmax_z, sp[0], sp[2])) is not None]
        if not g_gaps or min(g_gaps) <= 0.35:
            continue
        r_gaps = [sp[1] - sy for sp in sample_pts if (sy := _ray_highest_y(S, smin_x, smax_x, smin_z, smax_z, sp[0], sp[2], below_y=sp[1] - 0.05)) is not None]
        if r_gaps and min(r_gaps) <= 0.45:
            b_roof += 1
        else:
            b_float.append((min(g_gaps), mname, cx, ymin, cz))
    floating_total += len(b_float)
    print(f'[GROUND] Buildings  : comps={len(b_comps):4d} | roof_supported={b_roof} | truly_floating={len(b_float)}')
    for gap, mname, cx, ymin, cz in b_float[:5]:
        print(f'   gap=+{gap:.2f}m in {mname} at ({cx:.1f},{ymin:.2f},{cz:.1f})')

    v_comps = _connected_components('Vegetation', {'Suzuka_VegBark'})
    v_roots, v_highs = [], []
    for mname, pts in v_comps:
        ymin, ymax = float(pts[:, 1].min()), float(pts[:, 1].max())
        base = pts[pts[:, 1] <= ymin + 0.25]
        cx, cz = float(base[:, 0].mean()), float(base[:, 2].mean())
        gy = _ray_highest_y(T, tmin_x, tmax_x, tmin_z, tmax_z, cx, cz)
        if gy is None:
            continue
        if ymin - gy <= 0.35:
            v_roots.append((cx, cz, ymin, ymax))
        else:
            v_highs.append((mname, cx, cz, ymin, ymin - gy))
    v_orphans = []
    if v_roots and v_highs:
        rt = cKDTree([[r[0], r[1]] for r in v_roots])
        for mname, cx, cz, ymin, gap in v_highs:
            idxs = rt.query_ball_point([cx, cz], 5.0)
            if not any(v_roots[j][3] >= ymin - 0.55 for j in idxs):
                v_orphans.append((gap, mname, cx, ymin, cz))
    elif v_highs:
        v_orphans = [(g_, mn, x, y, z) for mn, x, z, y, g_ in v_highs]
    floating_total += len(v_orphans)
    print(f'[GROUND] Vegetation : trunks_grounded={len(v_roots):4d} | attached_branches={len(v_highs)-len(v_orphans):4d} | orphan_floating={len(v_orphans)}')
    for gap, mname, cx, ymin, cz in v_orphans[:5]:
        print(f'   gap=+{gap:.2f}m in {mname} at ({cx:.1f},{ymin:.2f},{cz:.1f})')

    osm = load_osm('ways.json', 'multipolygons.json', 'circuit_relation.json', 'pit_ways.json', 'ferris_wheel.json')
    proj = projection_for(osm[0])
    dem = DEM()
    track = Track(dem)
    city = City(osm, proj, dem, track)
    city._compute_land_water()

    re, _ = pit.right_barrier_spec(track)
    le, _ = pit.left_barrier_spec(track)
    bar_gaps = 0
    for side, mask in ((+1, le), (-1, re)):
        pts, _ = track.barrier_pts(side, np.arange(track.n), extra=0.35)
        th = city.terrain_height(pts[:, 0], pts[:, 2])
        # Overpass bridge parapets intentionally sit above underpass terrain on the deck slab!
        ground_mask = mask & (~track.bridge)
        d = (pts[:, 1] - th)[ground_mask]
        cnt = int((d > 0.35).sum())
        bar_gaps += cnt
        print(f'[GROUND] Barrier side {side:+d}: max(bar_y - ter_y)={d.max():+.2f}m, >0.35m={cnt}')

    return floating_total + bar_gaps, track


def main():
    glb = Glb(GLB_PATH)
    route = json.loads(ROUTE_PATH.read_text(encoding='utf-8'))

    t_asph, _ = glb.material_triangles(lambda m: m == 'Suzuka_Asphalt')
    t_kerb, _ = glb.material_triangles(lambda m: m == 'Suzuka_Kerb')
    t_bar, _ = glb.material_triangles(lambda m: m in route['barrierMaterials'])
    t_over, _ = glb.material_triangles(lambda m: m in (
        'Suzuka_BridgeBanner', 'Suzuka_LmWhiteSteel', 'Suzuka_LmDarkSteel', 'Suzuka_Concrete',
    ))

    # 1. Starting grid 20 slots
    p0 = np.array([route['gridPosition']['x'], route['gridPosition']['y'], route['gridPosition']['z']])
    fwd = np.array([route['gridForward']['x'], 0.0, route['gridForward']['z']])
    fwd /= np.linalg.norm(fwd)
    right = np.array([fwd[2], 0.0, -fwd[0]])
    hw = route['gridHalfWidth']
    sp = route['gridSlotSpacing']
    rpts_arr = np.array([[p['x'], p['y'], p['z']] for p in route['routePoints']])
    rpt_tree = cKDTree(rpts_arr[:, [0, 2]])
    tyres_ok = 0
    slot_ys = []
    for slot in range(20):
        side = -hw if (slot % 2 == 0) else hw
        c = p0 - fwd * (slot * sp) + right * side
        _, r_i = rpt_tree.query([c[0], c[2]])
        c_y = float(rpts_arr[int(r_i), 1])
        ys = []
        for df in (-1.8, 1.8):
            for dr in (-0.95, 0.95):
                q = c + fwd * df + right * dr
                hits = [h for h in ray_hit_up_tris(t_asph, q[0], q[2]) if h[1] >= 0.6 and abs(h[0] - c_y) < 0.35]
                if hits:
                    tyres_ok += 1
                    ys.append(hits[0][0])
        if ys:
            slot_ys.append(max(ys) - min(ys))
    print(f'[AUDIT] Starting Grid: {tyres_ok}/80 tyres on Suzuka_Asphalt (max plane delta={max(slot_ys) if slot_ys else 999:.4f} m)')

    # 2. Route 5 m probe
    rpts = np.array([[p['x'], p['y'], p['z']] for p in route['routePoints']])
    r_closed = np.vstack([rpts, rpts[:1]])
    seg = np.linalg.norm(np.diff(r_closed[:, [0, 2]], axis=0), axis=1)
    s_r = np.concatenate([[0], np.cumsum(seg)])
    samples = np.arange(0.0, float(s_r[-1]), 5.0)
    sx = np.interp(samples, s_r, r_closed[:, 0])
    sy = np.interp(samples, s_r, r_closed[:, 1])
    sz = np.interp(samples, s_r, r_closed[:, 2])
    road_hits = bar_cross = 0
    surf_ys = []
    for x, y, z in zip(sx, sy, sz):
        rh = [h for h in ray_hit_up_tris(t_asph, x, z) if h[1] >= 0.6 and abs(h[0] - y) < 1.2]
        if rh:
            road_hits += 1
            surf_ys.append(rh[0][0])
        if [h for h in ray_hit_up_tris(t_bar, x, z) if abs(h[0] - y) < 1.5]:
            bar_cross += 1
    d2y = np.abs(np.diff(surf_ys, n=2)) if len(surf_ys) > 2 else np.array([0.0])
    print(f'[AUDIT] Route 5 m probe: {road_hits}/{len(samples)} on Suzuka_Asphalt, barrier_crossings={bar_cross}, max_kink_d2y={d2y.max()*1000:.1f} mm')

    # 3. Kerbs & Overhead clearance (Bridges + Figure-8 Underpass Soffit) + Kerb Continuity Check
    asph_v = t_asph.reshape(-1, 3)
    asph_tree = cKDTree(asph_v[:, [0, 2]])
    kerb_v = t_kerb.reshape(-1, 3)
    _, a_idx = asph_tree.query(kerb_v[:, [0, 2]])
    kerb_rel = kerb_v[:, 1] - asph_v[a_idx, 1]
    print(f'[AUDIT] Kerb height vs nearest asphalt: min={kerb_rel.min()*1000:.1f} mm, p95={np.percentile(kerb_rel,95)*1000:.1f} mm, max={kerb_rel.max()*1000:.1f} mm')

    min_headroom = 999.0
    overhead_hits = 0
    for x, y, z in zip(sx, sy, sz):
        oh = [h[0] - y for h in ray_hit_up_tris(t_over, x, z, y_min=y + 1.5, y_max=y + 50.0)]
        if oh:
            overhead_hits += 1
            min_headroom = min(min_headroom, min(oh))
    print(f'[AUDIT] Overhead structures over track: {overhead_hits} samples, min_clearance={min_headroom:.2f} m (req >= 6.0 m)')

    # 4. UV Readability & Audience Check
    u_bad, v_bad, crowd_tris, crowd_vspan = audit_uv_orientation(glb)
    print(f'[AUDIT] Audience: Suzuka_P2Crowd tris={crowd_tris:,} (req >= 10,000), max_v_span={crowd_vspan:.3f} (req <= 0.150)')

    # 5. Zero-Floating Grounding + Specific Figure-8 Crossover Soffit Clearance + Kerb Continuity Check
    float_errs, track = audit_grounding(glb)
    kerb_gaps, kerb_stubs = [], []
    for k_side, k_arr, cap_s in ((+1, track.kerb_left, track.cap_left), (-1, track.kerb_right, track.cap_right)):
        ok_cap = (cap_s - 0.8 - 0.3 - track.width / 2.0) > 1.05 + 0.35
        k_runs = track.runs(k_arr)
        for rk, (ra, rb) in enumerate(k_runs):
            if (rb - ra + 1) < 20:
                kerb_stubs.append((k_side, ra, rb))
            nxt_a = k_runs[(rk + 1) % len(k_runs)][0]
            gap = (nxt_a - rb - 1) % track.n
            if 1 <= gap < 35:
                g_idx = np.arange(rb + 1, rb + 1 + gap) % track.n
                if np.all(ok_cap[g_idx]):
                    kerb_gaps.append((k_side, rb, nxt_a, gap))
    print(f'[AUDIT] Kerb Continuity: short_gaps(<35m)={len(kerb_gaps)} {kerb_gaps} | micro_stubs(<20m)={len(kerb_stubs)} {kerb_stubs}')
    ux, uy, uz = float(track.xz[track.s_under, 0]), float(track.y[track.s_under]), float(track.xz[track.s_under, 1])
    fig8_hits = [h[0] - uy for h in ray_hit_up_tris(t_over, ux, uz, y_min=uy + 1.5, y_max=uy + 40.0)]
    fig8_headroom = min(fig8_hits) if fig8_hits else 0.0
    relief = float(track.y.max() - track.y.min())
    w_min, w_max = float(track.width.min()), float(track.width.max())
    print(f'[AUDIT] Suzuka Metrics: length={track.length2d:.1f}m | relief={relief:.2f}m (>=38m) | width={w_min:.2f}..{w_max:.2f}m | max_barL={track.barrier_left.max():.1f}m max_barR={track.barrier_right.max():.1f}m')
    print(f'[AUDIT] Figure-8 Underpass->Overpass clear headroom: {fig8_headroom:.2f} m (req >= 6.0 m)')

    # 6. Mobile Budget & Clean Trademark Hygiene
    total_tris = sum(glb.gltf['accessors'][p['indices']]['count'] // 3 for m in glb.gltf['meshes'] for p in m['primitives'])
    n_mats = len(glb.gltf['materials'])
    glb_mb = GLB_PATH.stat().st_size / 1e6
    print(f'[AUDIT] Mobile Budget: tris={total_tris:,} (<=1,050,000) | mats={n_mats} (<=70) | glb={glb_mb:.2f} MB (<=60 MB)')

    bad_hits = []
    for jf in [ROUTE_PATH, PIT_PATH]:
        if jf.exists():
            txt = jf.read_text(encoding='utf-8', errors='ignore').lower()
            for w in FORBIDDEN_WORDS:
                if w in txt:
                    bad_hits.append((jf.name, w))
    print(f'[AUDIT] Forbidden trademark strings in Suzuka JSONs: {len(bad_hits)} ({bad_hits})')

    ok = (
        tyres_ok == 80
        and road_hits == len(samples)
        and bar_cross == 0
        and min_headroom >= 6.0
        and fig8_headroom >= 6.0
        and relief >= 38.0
        and u_bad == 0
        and v_bad == 0
        and crowd_tris >= 10000
        and crowd_vspan <= 0.15
        and float_errs == 0
        and len(kerb_gaps) == 0
        and len(kerb_stubs) == 0
        and total_tris <= 1050000
        and n_mats <= 70
        and glb_mb <= 60.0
        and len(bad_hits) == 0
    )
    print('[AUDIT]', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
