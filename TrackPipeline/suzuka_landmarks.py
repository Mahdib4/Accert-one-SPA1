"""Suzuka Circuit (SuzukaCircuit, Japan) iconic landmarks & all 29 OSM crowd grandstands.

All structures sit on deep hillside foundation skirts (-4.5..-5.5 m) with Unity-verified upright UVs:
  1. All 29 real Suzuka OSM Grandstands (V1, V2, VIP, A1, B1/B2, C, D1-D5, E, G, Hairpin, L, M, N, O, P, Q1/Q2, R, S)
     with Suzuka multi-color striped seats, cantilevered canopies on V2/VIP/B, and dense crowds (>= 15,000 tris)
  2. Iconic 50 m Suzuka Circuit Wheel (Ferris Wheel, way 184107083) with twin white truss rims & 28 gondolas
  3. Authentic Japanese White-Louvred 12-Module F1 Pit Complex & Cantilevered Suzuka Control Tower (way 184422099)
  4. Real Suzuka Main Straight Leader / Position Tower (way 469636517) with upright digital timing LED faces
  5. 16 Grounded F1 Paddock Team Transporters inside Paddock Plaza
"""
import math
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
import suzuka_pit as pit  # noqa: E402
from suzuka_geo import FERRIS_WHEEL_WAY  # noqa: E402
from monaco_mesh_oct10 import box, polygon_flat  # noqa: E402

LEADER_TOWER_WAY = 469636517

CROWD_V_BANDS = [
    (0.019, 0.103),
    (0.120, 0.204),
    (0.221, 0.306),
    (0.323, 0.407),
    (0.425, 0.509),
    (0.525, 0.610),
    (0.625, 0.712),
    (0.729, 0.814),
]


def _extrude_poly(bucket, mat_wall, mat_roof, poly, y_bot_fn, y_top_fn,
                  uv_tile_u=16.0, uv_tile_v=14.0, col_bot=None, col_top=None, roof_tile=12.0):
    if poly is None or poly.is_empty:
        return
    geoms = list(poly.geoms) if isinstance(poly, MultiPolygon) else [poly]
    for g in geoms:
        if g.area < 4.0:
            continue
        g = g.simplify(0.5, preserve_topology=True)
        if g.is_empty or g.area < 4.0:
            continue
        g = orient(g, sign=1.0)
        coords = list(g.exterior.coords)[:-1]
        if len(coords) < 3:
            continue
        pts = np.array(coords)
        c = pts.mean(0)
        yb = y_bot_fn(pts[:, 0], pts[:, 1])
        yt = y_top_fn(pts[:, 0], pts[:, 1])
        u_acc = 0.0
        pos, nrm, uv, idx, cols = [], [], [], [], []
        cb = np.asarray(col_bot, float) if col_bot is not None else np.array([0.84, 0.84, 0.86, 1.0])
        ct = np.asarray(col_top, float) if col_top is not None else np.array([1.0, 1.0, 1.0, 1.0])
        for k in range(len(pts)):
            a, b = pts[k], pts[(k + 1) % len(pts)]
            dx, dz = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dz)
            if L < 0.2:
                continue
            # Strictly CCW in 2D (x, z) -> [dz, -dx] is guaranteed outward even on curved/concave stands!
            n = np.array([dz / L, 0.0, -dx / L])
            base = len(pos)
            pos.extend([[a[0], yb[k], a[1]], [b[0], yb[(k + 1) % len(pts)], b[1]],
                        [b[0], yt[(k + 1) % len(pts)], b[1]], [a[0], yt[k], a[1]]])
            nrm.extend([n] * 4)
            cols.extend([cb, cb, ct, ct])
            u0, u1 = u_acc / uv_tile_u, (u_acc + L) / uv_tile_u
            h_avg = max(1.0, float(yt[k] - yb[k]))
            uv.extend([(u0, h_avg / uv_tile_v), (u1, h_avg / uv_tile_v), (u1, 0.0), (u0, 0.0)])
            idx.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
            u_acc += L
        if pos:
            bucket.add(mat_wall, pos, nrm, uv, idx, center=np.array([c[0], float(yt.mean()), c[1]]), col=np.array(cols))
        if mat_roof:
            polygon_flat(bucket, mat_roof, g, lambda x, z: y_top_fn(x, z), roof_tile)


def _add_upright_quad(bucket, mat, p_left, p_right, height, nrm, u0, u1, v_bot, v_top, col_bot=None, col_top=None):
    v_right = np.array([-nrm[2], 0.0, nrm[0]])
    if np.dot(np.asarray(p_right) - np.asarray(p_left), v_right) < 0:
        p_left, p_right = p_right, p_left
    q = [p_left, p_right, p_right + [0.0, height, 0.0], p_left + [0.0, height, 0.0]]
    col = None
    if col_bot is not None or col_top is not None:
        cb = np.asarray(col_bot if col_bot is not None else [1, 1, 1, 1], float)
        ct = np.asarray(col_top if col_top is not None else [1, 1, 1, 1], float)
        col = np.array([cb, cb, ct, ct])
    bucket.add(mat, q, [nrm] * 4, [(u0, v_bot), (u1, v_bot), (u1, v_top), (u0, v_top)], [(0, 1, 2), (0, 2, 3)], col=col)


def _beam(bucket, mat, p0, p1, w, h, col=None):
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 0.05:
        return
    u = v / L
    up = np.array([0.0, 1.0, 0.0]) if abs(u[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    right = np.cross(up, u)
    right /= max(float(np.linalg.norm(right)), 1e-9)
    up2 = np.cross(u, right)
    hw, hh = w * 0.5, h * 0.5
    c0 = [p0 - right * hw - up2 * hh, p0 + right * hw - up2 * hh, p0 + right * hw + up2 * hh, p0 - right * hw + up2 * hh]
    c1 = [p1 - right * hw - up2 * hh, p1 + right * hw - up2 * hh, p1 + right * hw + up2 * hh, p1 - right * hw + up2 * hh]
    faces = [
        ([c0[0], c0[1], c1[1], c1[0]], -up2),
        ([c0[1], c0[2], c1[2], c1[1]], right),
        ([c0[2], c0[3], c1[3], c1[2]], up2),
        ([c0[3], c0[0], c1[0], c1[3]], -right),
        ([c0[3], c0[2], c0[1], c0[0]], -u),
        ([c1[0], c1[1], c1[2], c1[3]], u),
    ]
    pos, nrm, uv, idx = [], [], [], []
    for q, n in faces:
        b = len(pos)
        pos.extend(q)
        nrm.extend([n] * 4)
        uv.extend([(0, 1), (1, 1), (1, 0), (0, 0)])
        idx.extend([(b, b + 1, b + 2), (b, b + 2, b + 3)])
    bucket.add(mat, pos, nrm, uv, idx, center=(p0 + p1) * 0.5, col=col)


def _extract_intervals(geom):
    out = []
    if geom.is_empty:
        return out
    geoms = list(geom.geoms) if hasattr(geom, 'geoms') else [geom]
    for gg in geoms:
        if gg.geom_type == 'LineString' and gg.length > 0.5:
            out.append(list(gg.coords))
    return out


def _stand_spec(name_str: str):
    """Return (front_lift_m, bowl_h_m, has_canopy, n_tiers_cap, pitch_min, pitch_max, n_subrows)."""
    nm = (name_str or '').strip().upper()
    if nm == 'V1':
        return (1.3, 5.8, False, 8, 1.55, 2.05, 3)
    if nm in ('V2', 'VIP'):
        return (7.4, 11.2, True, 12, 1.55, 2.10, 3)
    if nm in ('B1', 'B2'):
        return (4.5, 11.5, True, 12, 1.85, 2.45, 2)
    if nm in ('C', 'Q2'):
        return (2.2, 9.2, True, 11, 1.95, 2.55, 2)
    return (1.8, 7.8, False, 10, 2.15, 2.85, 2)


def _build_grandstands(city, track, bucket):
    """Discover and build ALL 29 real Suzuka OSM grandstands + spectator sightline exclusion zones."""
    safe_cut = city.full_track_carve.buffer(2.2).union(pit.footprint_polygon(track, 1.5)).buffer(0)
    rng = np.random.default_rng(1962)
    built = 0
    banner_i = 0
    stand_polys = []
    sight_polys = []

    osm_stands = []
    for wid, w in sorted(city.ways.items()):
        t = w.get('tags', {})
        if t.get('leisure') == 'bleachers' or t.get('grandstand') == 'yes':
            p = city.way_polygon(w)
            if p is not None and city.track_line.distance(p) <= 165.0 and city.scene.contains(p):
                osm_stands.append((wid, str(t.get('name', '')), p))

    for wid, label, p in osm_stands:
        p = p.difference(safe_cut).buffer(0)
        if p.is_empty:
            continue
        front_lift, bowl_h, has_canopy, tiers_cap, p_min, p_max, n_sub = _stand_spec(label)
        geoms = list(p.geoms) if isinstance(p, MultiPolygon) else [p]
        for g in geoms:
            if g.area < 120.0:
                continue
            g = g.simplify(1.0, preserve_topology=True)
            if g.is_empty or g.area < 120.0:
                continue

            cen = g.centroid
            _, tidx = city.track_tree.query([cen.x, cen.y])
            to_tr = track.xz[tidx] - np.array([cen.x, cen.y])
            to_tr /= max(float(np.linalg.norm(to_tr)), 1e-9)
            back2 = -to_tr
            along2 = np.array([to_tr[1], -to_tr[0]])

            coords = np.array(list(g.exterior.coords)[:-1])
            u_vals = coords @ along2
            v_vals = coords @ back2
            u0, u1 = float(u_vals.min()), float(u_vals.max())
            v0, v1 = float(v_vals.min()), float(v_vals.max())
            if (v1 - v0) > 32.0:
                clip_strip = Polygon([
                    along2 * (u0 - 2.0) + back2 * (v0 - 1.0),
                    along2 * (u1 + 2.0) + back2 * (v0 - 1.0),
                    along2 * (u1 + 2.0) + back2 * (v0 + 30.0),
                    along2 * (u0 - 2.0) + back2 * (v0 + 30.0),
                ])
                g = g.intersection(clip_strip).buffer(0)
                if g.is_empty or g.area < 120.0:
                    continue
                if isinstance(g, MultiPolygon):
                    g = max(g.geoms, key=lambda s: s.area)
                coords = np.array(list(g.exterior.coords)[:-1])
                u_vals = coords @ along2
                v_vals = coords @ back2
                u0, u1 = float(u_vals.min()), float(u_vals.max())
                v0, v1 = float(v_vals.min()), float(v_vals.max())

            span_u = max(4.0, u1 - u0)
            span_v = max(5.0, v1 - v0)
            y_min, y_max = city.ground_at_polygon(g, step=12.0)
            y_base = 0.5 * (y_min + y_max)
            y_bot = y_min - 6.0
            y_front = max(y_base + 1.2, float(track.y[tidx]) + front_lift)

            def top_bowl_y(x, z, dm=v0, ds=span_v, yf=y_front, bh=bowl_h):
                vv = np.asarray(x, float) * back2[0] + np.asarray(z, float) * back2[1]
                frac = np.clip((vv - dm) / ds, 0.0, 1.0)
                return yf + frac * bh

            # Solid architectural precast concrete stadium podium & side/rear structural walls (CCW outward winding)
            _extrude_poly(
                bucket, 'Suzuka_Concrete', None, g,
                lambda x, z, yb=y_bot: np.full_like(np.asarray(x, float), yb),
                top_bowl_y, uv_tile_u=18.0, uv_tile_v=10.0,
                col_bot=[0.72, 0.73, 0.75, 1.0], col_top=[0.96, 0.96, 0.98, 1.0],
            )

            # Stepped Concrete Risers + Multi-Color Suzuka Seating Tiers + Staggered Audience Sub-Rows
            n_tiers = max(5, min(tiers_cap, int(round(span_v / 1.85))))
            td = span_v / n_tiers
            trise = bowl_h / n_tiers
            nrm_front = np.array([to_tr[0], 0.0, to_tr[1]])
            nrm_crowd = np.array([to_tr[0], 0.18, to_tr[1]])
            nrm_crowd /= np.linalg.norm(nrm_crowd)

            for t in range(n_tiers):
                va = v0 + t * td
                vb = va + td
                y_tread = y_front + (t + 0.5) * trise

                # Solid vertical concrete tier riser eliminating any gap/void between rows
                scan_riser = LineString([along2 * (u0 - 1.0) + back2 * (va + 0.04),
                                         along2 * (u1 + 1.0) + back2 * (va + 0.04)]).intersection(g)
                for seg_coords in _extract_intervals(scan_riser):
                    pa_r = np.array([seg_coords[0][0], y_tread - trise - 0.10, seg_coords[0][1]])
                    pb_r = np.array([seg_coords[-1][0], y_tread - trise - 0.10, seg_coords[-1][1]])
                    l_r = float(np.linalg.norm(pb_r[[0, 2]] - pa_r[[0, 2]]))
                    if l_r >= 0.8:
                        _add_upright_quad(
                            bucket, 'Suzuka_Concrete', pa_r, pb_r, trise + 0.14, nrm_front,
                            0.0, l_r / 8.0, 0.55, 0.0,
                            col_bot=[0.74, 0.75, 0.77, 1.0], col_top=[0.96, 0.96, 0.98, 1.0],
                        )

                strip_poly = Polygon([
                    along2 * (u0 - 2.0) + back2 * va,
                    along2 * (u1 + 2.0) + back2 * va,
                    along2 * (u1 + 2.0) + back2 * vb,
                    along2 * (u0 - 2.0) + back2 * vb,
                ])
                tier_g = g.intersection(strip_poly).buffer(0)
                if not tier_g.is_empty and tier_g.area >= 2.0:
                    polygon_flat(bucket, 'Suzuka_GrandstandSeats', tier_g,
                                 lambda x, z, yt=y_tread: np.full_like(np.asarray(x, float), yt), 6.0)

                if n_sub == 3:
                    sub_rows = ((va + 0.25 * td, -0.04, 0.0), (va + 0.55 * td, 0.18, 0.04), (va + 0.85 * td, 0.40, 0.07))
                else:
                    sub_rows = ((va + 0.34 * td, -0.02, 0.0), (va + 0.76 * td, 0.32, 0.05))
                for sub_v, sub_dy, sub_dark in sub_rows:
                    scan = LineString([along2 * (u0 - 1.0) + back2 * sub_v, along2 * (u1 + 1.0) + back2 * sub_v]).intersection(g)
                    for seg_coords in _extract_intervals(scan):
                        p_a, p_b = np.array(seg_coords[0]), np.array(seg_coords[-1])
                        d_vec = p_b - p_a
                        L_seg = float(np.linalg.norm(d_vec))
                        if L_seg < 1.2:
                            continue
                        dir_u = d_vec / L_seg
                        cur = 0.35
                        while cur + 1.1 <= L_seg - 0.35:
                            blk_len = min(float(rng.uniform(p_min, p_max)), (L_seg - 0.35) - cur)
                            if blk_len < 1.1:
                                break
                            c_start = p_a + dir_u * cur
                            c_end = p_a + dir_u * (cur + blk_len)
                            pl = np.array([c_start[0], y_tread + sub_dy, c_start[1]])
                            pr = np.array([c_end[0], y_tread + sub_dy, c_end[1]])
                            row_idx = int(rng.integers(0, len(CROWD_V_BANDS)))
                            v_top, v_bot = CROWD_V_BANDS[row_idx]
                            u_off = float(rng.uniform(0.0, 0.5))
                            u_span = blk_len / 18.0
                            shade = max(0.48, 0.94 - 0.30 * (t / max(1, n_tiers - 1)) - sub_dark)
                            tint = float(rng.uniform(0.92, 1.04)) * shade
                            _add_upright_quad(
                                bucket, 'Suzuka_P2Crowd', pl, pr, 1.58, nrm_crowd,
                                u_off, u_off + u_span, v_bot, v_top,
                                col_bot=[tint * 0.82, tint * 0.82, tint * 0.84, 0.0],
                                col_top=[tint, tint, tint, 1.0],
                            )
                            cur += blk_len + (0.26 if rng.random() < 0.22 else 0.05)

            # Front Balcony Architectural Concrete Parapet, Steel Safety Handrail & Upright Sponsor Banners
            scan_f = LineString([along2 * (u0 - 1.0) + back2 * (v0 + 0.55), along2 * (u1 + 1.0) + back2 * (v0 + 0.55)]).intersection(g)
            for seg_coords in _extract_intervals(scan_f):
                p_a, p_b = np.array(seg_coords[0]), np.array(seg_coords[-1])
                L_seg = float(np.linalg.norm(p_b - p_a))
                if L_seg < 2.0:
                    continue
                pa_w = np.array([p_a[0], y_front - 0.15, p_a[1]])
                pb_w = np.array([p_b[0], y_front - 0.15, p_b[1]])
                _add_upright_quad(bucket, 'Suzuka_Concrete', pa_w, pb_w, 1.15, nrm_front, 0.0, L_seg / 8.0, 0.65, 0.0)
                _add_upright_quad(bucket, 'Suzuka_LmRedAccent',
                                  pa_w + nrm_front * 0.04 + [0, 0.92, 0],
                                  pb_w + nrm_front * 0.04 + [0, 0.92, 0],
                                  0.20, nrm_front, 0.0, L_seg / 4.0, 1.0, 0.0)
                _beam(bucket, 'Suzuka_LmDarkSteel',
                      pa_w + [0, 1.24, 0], pb_w + [0, 1.24, 0], 0.12, 0.10)

                if L_seg < 4.5:
                    continue
                dir_u = (p_b - p_a) / L_seg
                cur = 0.5
                while cur + 5.5 <= L_seg:
                    w_b = min(6.0, L_seg - cur)
                    if w_b < 4.0:
                        break
                    pa = np.array([p_a[0] + dir_u[0] * cur + to_tr[0] * 0.65, y_front - 0.90,
                                   p_a[1] + dir_u[1] * cur + to_tr[1] * 0.65])
                    pb = np.array([p_a[0] + dir_u[0] * (cur + w_b) + to_tr[0] * 0.65, y_front - 0.90,
                                   p_a[1] + dir_u[1] * (cur + w_b) + to_tr[1] * 0.65])
                    r_ban = banner_i % 8
                    _add_upright_quad(bucket, 'Suzuka_Banner', pa, pb, 0.82,
                                      nrm_front, 0.0, 1.0, (r_ban + 1) / 8.0, r_ban / 8.0)
                    banner_i += 1
                    cur += w_b + 0.3

            # Rear Concourse Back Concrete Wind-Wall + Coping Rail above Top Tier
            scan_b = LineString([along2 * (u0 - 1.0) + back2 * (v1 - 0.55), along2 * (u1 + 1.0) + back2 * (v1 - 0.55)]).intersection(g)
            for seg_coords in _extract_intervals(scan_b):
                p_a, p_b = np.array(seg_coords[0]), np.array(seg_coords[-1])
                L_seg = float(np.linalg.norm(p_b - p_a))
                if L_seg < 2.0:
                    continue
                y_rear_top = y_front + bowl_h
                pa_b = np.array([p_a[0], y_rear_top - 0.25, p_a[1]])
                pb_b = np.array([p_b[0], y_rear_top - 0.25, p_b[1]])
                _add_upright_quad(bucket, 'Suzuka_Concrete', pa_b, pb_b, 1.70, nrm_front, 0.0, L_seg / 8.0, 0.8, 0.0)
                _beam(bucket, 'Suzuka_LmDarkSteel', pa_b + [0, 1.72, 0], pb_b + [0, 1.72, 0], 0.18, 0.12)

            # 3D Architectural Cantilevered PTFE Canopy + Fascia Rim + Rear Steel Truss Columns
            if has_canopy:
                def roof_y(x, z, dm=v0, ds=span_v, yf=y_front, bh=bowl_h):
                    vv = np.asarray(x, float) * back2[0] + np.asarray(z, float) * back2[1]
                    frac = np.clip((vv - dm) / ds, 0.0, 1.0)
                    wave = 1.8 * np.sin(frac * math.pi)
                    return yf + bh + 4.4 + wave

                def roof_y_top(x, z):
                    return roof_y(x, z) + 0.36

                canopy_poly = g.buffer(2.2, join_style=2).difference(safe_cut).buffer(0)
                if not canopy_poly.is_empty:
                    polygon_flat(bucket, 'Suzuka_CanopyWhite', canopy_poly, roof_y_top, 12.0)
                    _extrude_poly(bucket, 'Suzuka_LmWhiteSteel', None, canopy_poly, roof_y, roof_y_top,
                                  uv_tile_u=14.0, uv_tile_v=2.0, col_bot=[0.84, 0.85, 0.88, 1.0], col_top=[1.0, 1.0, 1.0, 1.0])

                n_ribs = max(3, int(round(span_u / 13.5)) + 1)
                front_eaves_pts = []
                for ir in range(n_ribs):
                    uu = u0 + span_u * (ir + 0.5) / n_ribs
                    rib_line = LineString([along2 * uu + back2 * (v0 - 3.0), along2 * uu + back2 * (v1 + 3.0)]).intersection(g)
                    ivs = _extract_intervals(rib_line)
                    if not ivs:
                        continue
                    q_front, q_rear = np.array(ivs[0][0]), np.array(ivs[-1][-1])
                    if np.dot(q_rear - q_front, back2) < 0:
                        q_front, q_rear = q_rear, q_front
                    yb_r = float(city.terrain_height(np.array([q_rear[0]]), np.array([q_rear[1]]))[0]) - 3.5
                    yt_r = float(roof_y(np.array([q_rear[0]]), np.array([q_rear[1]]))[0])
                    yt_f = float(roof_y(np.array([q_front[0]]), np.array([q_front[1]]))[0])
                    p_col_bot = np.array([q_rear[0], yb_r, q_rear[1]])
                    p_col_mid = np.array([q_rear[0], y_front + bowl_h + 0.2, q_rear[1]])
                    p_col_top = np.array([q_rear[0], yt_r + 0.25, q_rear[1]])
                    p_front_tip = np.array([q_front[0], yt_f - 0.12, q_front[1]])
                    p_mid_chord = 0.55 * p_col_top + 0.45 * p_front_tip
                    _beam(bucket, 'Suzuka_LmWhiteSteel', p_col_bot, p_col_top, 0.72, 0.72)
                    _beam(bucket, 'Suzuka_LmWhiteSteel', p_col_top - [0, 0.18, 0], p_front_tip, 0.48, 0.70)
                    _beam(bucket, 'Suzuka_LmDarkSteel', p_col_mid, p_mid_chord - [0, 0.28, 0], 0.30, 0.34)
                    front_eaves_pts.append(p_front_tip)
                for ek in range(len(front_eaves_pts) - 1):
                    _beam(bucket, 'Suzuka_LmRedAccent',
                          front_eaves_pts[ek] + [0, 0.18, 0],
                          front_eaves_pts[ek + 1] + [0, 0.18, 0], 0.22, 0.24)

            stand_polys.append(g)
            # Clear sightline corridor extending 32 m toward track in front of every stand
            sight_poly = Polygon([
                along2 * (u0 - 4.0) + back2 * (v0 - 32.0),
                along2 * (u1 + 4.0) + back2 * (v0 - 32.0),
                along2 * (u1 + 4.0) + back2 * (v1 + 4.0),
                along2 * (u0 - 4.0) + back2 * (v1 + 4.0),
            ])
            sight_polys.append(sight_poly)
            built += 1

    # Also add Main Straight V1/V2/Pit full sightline corridor (5420 .. n + 160, lat = -60 .. +70)
    n = track.n
    ia_ms = np.arange(5420, n + 161, 20) % n
    ms_L = track.xz[ia_ms] + track.left[ia_ms] * 70.0
    ms_R = track.xz[ia_ms] - track.left[ia_ms] * 60.0
    ms_poly = Polygon(list(ms_L) + list(ms_R[::-1])).buffer(0)
    if not ms_poly.is_empty:
        sight_polys.append(ms_poly)

    city.grandstand_union = unary_union(stand_polys).buffer(0) if stand_polys else Polygon()
    city.sightline_union = unary_union(sight_polys).buffer(0) if sight_polys else Polygon()
    return built


def _build_ferris_wheel(city, bucket):
    """Build authentic ~50 m Suzuka Circuit Wheel at OSM way 184107083 with twin white rims & 28 gondolas."""
    w = city.ways.get(FERRIS_WHEEL_WAY)
    if w:
        p = city.way_polygon(w)
        if p is not None:
            cx, cz = float(p.centroid.x), float(p.centroid.y)
        else:
            coords = city.way_coords(w)
            arr = np.array(coords, float)
            cx, cz = float(arr[:, 0].mean()), float(arr[:, 1].mean())
    else:
        cx, cz = -108.5, 288.0

    y_base = float(city.terrain_height(np.array([cx]), np.array([cz]))[0])
    # Real Suzuka Circuit Wheel: ~50 m tall above ground (27.5 m hub + 22.0 m outer rim = 49.5 m)
    y_hub = y_base + 27.5
    R_out = 22.0
    R_in = 19.6
    n_spokes = 28

    yaw = math.radians(42.0)
    wheel_u = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    axle_w = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    up_v = np.array([0.0, 1.0, 0.0])

    box(bucket, 'Suzuka_Concrete', (cx, y_base - 4.0, cz), (14.0, 4.6, 10.5), yaw=yaw, faces='all')
    hub_pos = np.array([cx, y_hub, cz])
    for ax_s in (-2.6, +2.6):
        hub_end = hub_pos + axle_w * ax_s
        for leg_s in (-11.0, +11.0):
            foot = np.array([cx, y_base - 4.2, cz]) + axle_w * (ax_s * 1.15) + wheel_u * leg_s
            _beam(bucket, 'Suzuka_LmWhiteSteel', foot, hub_end, 0.88, 0.88)
        foot_c = np.array([cx, y_base - 4.2, cz]) + axle_w * ax_s
        _beam(bucket, 'Suzuka_LmWhiteSteel', foot_c - wheel_u * 10.2, foot_c + wheel_u * 10.2, 0.75, 0.65)

    _beam(bucket, 'Suzuka_LmWhiteSteel', hub_pos - axle_w * 3.6, hub_pos + axle_w * 3.6, 1.5, 1.5)

    rim_offsets = (-1.8, +1.8)
    for k in range(n_spokes):
        th0 = 2.0 * math.pi * k / n_spokes
        th1 = 2.0 * math.pi * (k + 1) / n_spokes
        r0 = wheel_u * math.cos(th0) + up_v * math.sin(th0)
        r1 = wheel_u * math.cos(th1) + up_v * math.sin(th1)

        p_o0, p_o1 = hub_pos + r0 * R_out, hub_pos + r1 * R_out
        p_i0, p_i1 = hub_pos + r0 * R_in, hub_pos + r1 * R_in

        for ro in rim_offsets:
            ax = axle_w * ro
            _beam(bucket, 'Suzuka_LmWhiteSteel', p_o0 + ax, p_o1 + ax, 0.36, 0.36)
            _beam(bucket, 'Suzuka_LmWhiteSteel', p_i0 + ax, p_i1 + ax, 0.30, 0.30)
            _beam(bucket, 'Suzuka_LmDarkSteel', hub_pos + ax * 0.9, p_o0 + ax, 0.18, 0.18)
            _beam(bucket, 'Suzuka_LmWhiteSteel', p_i0 + ax, p_o1 + ax, 0.18, 0.18)

        _beam(bucket, 'Suzuka_LmWhiteSteel', p_i0 + axle_w * rim_offsets[0], p_i0 + axle_w * rim_offsets[1], 0.18, 0.18)
        p_g0 = hub_pos + r0 * (R_out + 0.35) + axle_w * 1.95
        p_g1 = hub_pos + r1 * (R_out + 0.35) + axle_w * 1.95
        _beam(bucket, 'Suzuka_FerrisGlow', p_g0, p_g1, 0.30, 0.30)

        g_pos = hub_pos + r0 * (R_out - 0.3)
        _beam(bucket, 'Suzuka_LmWhiteSteel', g_pos + axle_w * rim_offsets[0], g_pos + axle_w * rim_offsets[1], 0.18, 0.18)
        v_band = k % 4
        v_t, v_b = v_band * 0.25, (v_band + 1) * 0.25
        cab_top = g_pos - [0.0, 0.25, 0.0]
        cab_bot = cab_top - [0.0, 2.05, 0.0]
        half_w, half_d = 1.0, 0.95
        corners_b = [
            cab_bot - wheel_u * half_w - axle_w * half_d,
            cab_bot + wheel_u * half_w - axle_w * half_d,
            cab_bot + wheel_u * half_w + axle_w * half_d,
            cab_bot - wheel_u * half_w + axle_w * half_d,
        ]
        corners_t = [q + [0.0, 2.05, 0.0] for q in corners_b]
        nrms_g = [-axle_w, wheel_u, axle_w, -wheel_u]
        for f_k in range(4):
            a_b, b_b = corners_b[f_k], corners_b[(f_k + 1) % 4]
            b_t, a_t = corners_t[(f_k + 1) % 4], corners_t[f_k]
            bucket.add('Suzuka_FerrisGondola', [a_b, b_b, b_t, a_t], [nrms_g[f_k]] * 4,
                       [(0.0, v_b), (1.0, v_b), (1.0, v_t), (0.0, v_t)], [(0, 1, 2), (0, 2, 3)],
                       center=g_pos)
        bucket.add('Suzuka_LmWhiteSteel', corners_t, [[0, 1, 0]] * 4,
                   [(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 1, 2), (0, 2, 3)], center=g_pos)

    return 1


def _build_leader_tower(city, track, bucket):
    """Build real Suzuka Position / Leader Tower at OSM way 469636517 with upright digital LED race timing faces."""
    w = city.ways.get(LEADER_TOWER_WAY)
    if w:
        p = city.way_polygon(w)
        if p is not None:
            cx, cz = float(p.centroid.x), float(p.centroid.y)
        else:
            coords = city.way_coords(w)
            arr = np.array(coords, float)
            cx, cz = float(arr[:, 0].mean()), float(arr[:, 1].mean())
    else:
        cx, cz = 96.4, -112.3

    i0 = int(city.track_tree.query([cx, cz])[1]) % track.n
    fa = track.fwd[i0]
    la = track.left[i0]
    # Shift 7.5 m outside track-right pit-exit road so Leader Tower stands cleanly on the turf island
    cx += -la[0] * 7.5
    cz += -la[1] * 7.5
    y_base = float(city.terrain_height(np.array([cx]), np.array([cz]))[0]) - 2.5
    tower_h = 28.0
    yaw = math.atan2(fa[0], fa[1])
    inw = np.array([la[0], 0.0, la[1]])
    fwd3 = np.array([fa[0], 0.0, fa[1]])

    box(bucket, 'Suzuka_LmWhiteSteel', (cx, y_base, cz), (3.8, tower_h, 3.8), yaw=yaw, faces='all')
    box(bucket, 'Suzuka_LmRedAccent', (cx, y_base + tower_h, cz), (4.2, 1.4, 4.2), yaw=yaw, faces='all')

    # Upright 4-sided Race Timing LED Boards on top 19 m of tower
    y_led = y_base + 7.5
    led_h = 19.0
    for n_f in (inw, -inw, fwd3, -fwd3):
        right_v = np.cross(n_f, np.array([0.0, 1.0, 0.0]))
        c_f = np.array([cx, y_led, cz]) + n_f * 1.94
        _add_upright_quad(bucket, 'Suzuka_LeaderTower', c_f - right_v * 1.65, c_f + right_v * 1.65,
                          led_h, n_f, 0.0, 1.0, 1.0, 0.0)
    return 1


def _build_f1_pit_complex_and_paddock(city, track, bucket, boxes=None):
    """Build Suzuka's white-louvred 12-module 3-bay F1 Pit Building, cantilevered Control Tower & 16 Transporters."""
    n = track.n
    lat_front = -24.2
    depth = pit.GARAGE_D
    h1 = 5.2
    h2 = 8.4

    n_mods = 12
    u_start = 5475
    u_end = n + 115
    u_edges = np.linspace(u_start, u_end, n_mods + 1)

    for m_k in range(n_mods):
        ua, ub = int(round(u_edges[m_k])), int(round(u_edges[m_k + 1]))
        uc = int(round(0.5 * (ua + ub)))
        ia, ib, ic = ua % n, ub % n, uc % n

        fa, la = track.fwd[ic], track.left[ic]
        inw = np.array([la[0], 0.0, la[1]])
        outw = -inw
        fwd3 = np.array([fa[0], 0.0, fa[1]])
        yaw = math.atan2(fa[0], fa[1])

        ya, yb, yc = float(track.y[ia]), float(track.y[ib]), float(track.y[ic])
        y_bot_min = min(ya, yb, yc) - 4.5

        A = np.array([track.xz[ia, 0] + la[0] * lat_front, ya, track.xz[ia, 1] + la[1] * lat_front])
        B = np.array([track.xz[ib, 0] + la[0] * lat_front, yb, track.xz[ib, 1] + la[1] * lat_front])
        C_back = B + outw * depth
        D_back = A + outw * depth

        _add_upright_quad(bucket, 'Suzuka_PitGarage', B - [0, 1.5, 0], A - [0, 1.5, 0], h1 + 1.5, inw, 0.0, 1.0, 1.0, 0.0)
        pk = A - [0, 1.5, 0] + inw * 0.25
        box(bucket, 'Suzuka_LmWhiteSteel', pk, (0.65, h1 + 1.5, 0.65), yaw=yaw, faces='all')

        # Overhead pit air-hose boom projecting -3.4 m over pit apron
        p_mid = 0.5 * (A + B)
        _beam(bucket, 'Suzuka_LmWhiteSteel', p_mid + [0, h1 - 0.5, 0], p_mid + inw * 3.4 + [0, h1 - 0.5, 0], 0.35, 0.28)

        H_tot = h1 + h2
        _add_upright_quad(bucket, 'Suzuka_BldGlass', np.array([C_back[0], y_bot_min, C_back[2]]),
                          np.array([D_back[0], y_bot_min, D_back[2]]), (yc + H_tot) - y_bot_min,
                          outw, 0.0, 2.0, 1.4, 0.0)
        for P1, P2, n_end in ((D_back, A, -fwd3), (B, C_back, fwd3)):
            _add_upright_quad(bucket, 'Suzuka_FacadeModern', np.array([P1[0], y_bot_min, P1[2]]),
                              np.array([P2[0], y_bot_min, P2[2]]), (yc + H_tot) - y_bot_min,
                              n_end, 0.0, 2.0, 1.2, 0.0)

        # Level 2 & Level 3 White Horizontal Louvre Balcony Projecting Slabs
        cant = 2.8
        A2 = A + inw * cant + [0, h1, 0]
        B2 = B + inw * cant + [0, h1, 0]
        bucket.add('Suzuka_LmWhiteSteel', [A + [0, h1, 0], B + [0, h1, 0], B2, A2],
                   [[0, -1, 0]] * 4, [(0, 0), (2, 0), (2, 1), (0, 1)], [(0, 1, 2), (0, 2, 3)])
        _add_upright_quad(bucket, 'Suzuka_BldGlass', B2 - inw * 0.4, A2 - inw * 0.4, h2, inw, 0.0, 2.2, 1.0, 0.0)
        # Signature Suzuka bright white horizontal balcony fascia bands + Level 2 & 3 steel handrails & mullions
        _add_upright_quad(bucket, 'Suzuka_LmWhiteSteel', B2 + [0, 0.0, 0], A2 + [0, 0.0, 0], 0.95, inw, 0.0, 1.0, 1.0, 0.0)
        _add_upright_quad(bucket, 'Suzuka_LmWhiteSteel', B2 + [0, 4.1, 0], A2 + [0, 4.1, 0], 0.85, inw, 0.0, 1.0, 1.0, 0.0)
        _beam(bucket, 'Suzuka_LmDarkSteel', A2 + inw * 0.06 + [0, 1.05, 0], B2 + inw * 0.06 + [0, 1.05, 0], 0.10, 0.10)
        _beam(bucket, 'Suzuka_LmDarkSteel', A2 + inw * 0.06 + [0, 5.05, 0], B2 + inw * 0.06 + [0, 5.05, 0], 0.10, 0.10)
        for mul_f in (0.0, 0.33, 0.67, 1.0):
            p_mul = A2 * (1.0 - mul_f) + B2 * mul_f + inw * 0.04
            _beam(bucket, 'Suzuka_LmWhiteSteel', p_mul, p_mul + [0, h2, 0], 0.18, 0.22)

        # Undulating Suzuka White Cantilevered Roof Wing + Red Fascia + Trackside Banners
        R_f1 = A2 + inw * 1.8 + [0, h2, 0]
        R_f2 = B2 + inw * 1.8 + [0, h2, 0]
        R_b1 = D_back + outw * 1.5 + [0, H_tot + 0.6, 0]
        R_b2 = C_back + outw * 1.5 + [0, H_tot + 0.6, 0]
        bucket.add('Suzuka_CanopyWhite', [R_f1, R_f2, R_b2, R_b1],
                   [[0, 1, 0]] * 4, [(0, 0), (2, 0), (2, 2), (0, 2)], [(0, 1, 2), (0, 2, 3)])
        bucket.add('Suzuka_LmRedAccent', [R_f1 - [0, 0.42, 0], R_f2 - [0, 0.42, 0], R_f2, R_f1],
                   [inw] * 4, [(0, 1), (2, 1), (2, 0), (0, 0)], [(0, 1, 2), (0, 2, 3)])
        rb = (m_k * 3) % 8
        _add_upright_quad(bucket, 'Suzuka_Banner', R_f2 + [0, 0.05, 0], R_f1 + [0, 0.05, 0], 1.05, inw,
                          0.0, 1.0, (rb + 1) / 8.0, rb / 8.0)

        # Iconic Cantilevered Suzuka Race Control Tower & Wraparound Glass Deck near Start/Finish (m_k == 9)
        if m_k == 9:
            c_rc = 0.5 * (A2 + B2) + outw * 7.5 + [0, h2, 0]
            box(bucket, 'Suzuka_LmWhiteSteel', c_rc - [0, 0.5, 0], (14.5, 11.5, 12.5), yaw=yaw, faces='all')
            for rib_z in (-5.2, 0.0, 5.2):
                p_rib_a = c_rc + fwd3 * rib_z + [0, 4.4, 0]
                p_rib_b = p_rib_a + inw * 8.5 + [0, 1.8, 0]
                _beam(bucket, 'Suzuka_LmDarkSteel', p_rib_a, p_rib_b, 0.42, 0.55)
            box(bucket, 'Suzuka_BldGlass', c_rc + [0, 6.2, 0] + inw * 2.0, (22.0, 4.8, 15.0), yaw=yaw, faces='all')
            box(bucket, 'Suzuka_LmRedAccent', c_rc + [0, 11.0, 0] + inw * 2.0, (23.0, 0.80, 16.0), yaw=yaw, faces='all')
            box(bucket, 'Suzuka_LmWhiteSteel', c_rc + [0, 11.8, 0] + inw * 2.0, (19.0, 2.2, 13.5), yaw=yaw, faces='all')
            box(bucket, 'Suzuka_LmDarkSteel', c_rc + [0, 14.0, 0] + inw * 2.0, (18.2, 0.35, 12.8), yaw=yaw, faces='all')
            for ant_off in (-4.8, 4.8):
                p_ant = c_rc + [0, 14.3, 0] + inw * 2.0 + fwd3 * ant_off
                box(bucket, 'Suzuka_LmDarkSteel', p_ant, (0.22, 6.2, 0.22), yaw=yaw, faces='sides')

    # 16 Grounded Paddock Team Transporters strictly inside compact Paddock Plaza (-56 / -66 m)
    rng_t = np.random.default_rng(1963)
    for row_lat in (-56.0, -66.0):
        for tk in range(8):
            s_tk = (5495 + tk * 38) % n
            f_t, l_t = track.fwd[s_tk], track.left[s_tk]
            px = float(track.xz[s_tk, 0] + l_t[0] * row_lat)
            pz = float(track.xz[s_tk, 1] + l_t[1] * row_lat)
            yg = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 0.15
            yaw_t = math.atan2(f_t[0], f_t[1]) + (0.0 if row_lat == -56.0 else math.pi)
            box(bucket, 'Suzuka_LmDarkSteel', (px, yg, pz), (2.5, 0.95, 13.8), yaw=yaw_t, faces='all')
            lv = int(rng_t.integers(0, 4))
            box(bucket, 'Suzuka_LmWhiteSteel', (px, yg + 0.90, pz), (2.55, 2.95, 13.8), yaw=yaw_t, faces='all')
            v_top, v_bot = lv / 4.0, (lv + 1) / 4.0
            for sgn_l in (+1.0, -1.0):
                nl = np.array([l_t[0] * sgn_l, 0.0, l_t[1] * sgn_l])
                ctr = np.array([px + nl[0] * 1.30, yg + 0.95, pz + nl[2] * 1.30])
                r_q = np.cross(nl, np.array([0.0, 1.0, 0.0]))
                _add_upright_quad(bucket, 'Suzuka_TruckLivery', ctr - r_q * 6.8, ctr + r_q * 6.8, 2.85,
                                  nl, 0.0, 1.0, v_bot, v_top)


def build_landmarks(city, track, bucket, boxes=None):
    n_gs = _build_grandstands(city, track, bucket)
    n_fw = _build_ferris_wheel(city, bucket)
    n_lt = _build_leader_tower(city, track, bucket)
    _build_f1_pit_complex_and_paddock(city, track, bucket, boxes=boxes)
    return dict(grandstands=n_gs, ferris_wheels=n_fw, leader_towers=n_lt, landmarks_tris=bucket.triangle_count())
