"""Dubai Circuit (Abu Dhabi / Yas Marina GP) iconic architectural landmarks (100% original, zero real brands).

Rebuilt for photorealistic close-up & aerial inspection, 100% grounded foundations (-2.2 m skirts),
stepped terraced seating bowls, and packed single-row animated audience strips:
  1. Twin-Wing Marina Hotel + 217 m 3D Arch-Truss Diamond-Lattice LED Grid-Shell Canopy (REL 2541470)
  2. All 5 Signature Terraced Grandstands (Main, North, West, South, Marina) with 10..14 seating tiers,
     8,000+ tris of single-row spectator crowd cards, front sponsor fascias, and grounded PTFE wave canopies
  3. 374 m Main Pit Building (U_readable=100% garages + 3D pilasters), Paddock Club + Team Villas + Media Center
  4. Turn 1 Race Control Tower & Twin Swept Wings (terrain-relative!)
  5. Circular Champagne-Gold Observation Tower with 12 structural fins & observation disc
  6. North Skyline Crimson Tri-Wing Arena with grounded outer structural piers under all 3 wings
"""
import math
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dubai_pit as pit  # noqa: E402
from monaco_mesh_oct10 import box, polygon_flat  # noqa: E402

GRANDSTAND_WAYS = [
    (188731381, 'Main', 16.0),
    (168411369, 'North', 18.0),
    (133907352, 'West', 15.0),
    (133907081, 'South', 16.0),
    (133907079, 'Marina', 15.0),
]

TEAM_VILLA_WAYS = [
    188732695, 188732697, 188732698, 188732699, 188732703, 188732706, 188732707, 188732709,
    188732710, 188732712, 188732714, 188732715, 188732716, 188732717, 188732719, 188732720, 188732721,
]

# Exact pixel-measured V bounds for rows 0..7 in srgb_crowd_atlas_2k.png (2048 px)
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
        coords = list(g.exterior.coords)[:-1]
        if len(coords) < 3:
            continue
        pts = np.array(coords)
        c = pts.mean(0)
        yb = y_bot_fn(pts[:, 0], pts[:, 1])
        yt = y_top_fn(pts[:, 0], pts[:, 1])
        u_acc = 0.0
        pos, nrm, uv, idx, cols = [], [], [], [], []
        cb = np.asarray(col_bot, float) if col_bot is not None else np.array([0.82, 0.82, 0.84, 1.0])
        ct = np.asarray(col_top, float) if col_top is not None else np.array([1.0, 1.0, 1.0, 1.0])
        for k in range(len(pts)):
            a, b = pts[k], pts[(k + 1) % len(pts)]
            dx, dz = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dz)
            if L < 0.2:
                continue
            n = np.array([dz / L, 0.0, -dx / L])
            mid = np.array([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5])
            if np.dot(n[[0, 2]], mid - c) < 0:
                n = -n
            base = len(pos)
            pos.extend([[a[0], yb[k], a[1]], [b[0], yb[(k + 1) % len(pts)], b[1]],
                        [b[0], yt[(k + 1) % len(pts)], b[1]], [a[0], yt[k], a[1]]])
            nrm.extend([n] * 4)
            cols.extend([cb, cb, ct, ct])
            u0, u1 = u_acc / uv_tile_u, (u_acc + L) / uv_tile_u
            h_avg = max(1.0, float((yt[k] - yb[k])))
            uv.extend([(u0, h_avg / uv_tile_v), (u1, h_avg / uv_tile_v), (u1, 0.0), (u0, 0.0)])
            idx.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
            u_acc += L
        if pos:
            bucket.add(mat_wall, pos, nrm, uv, idx, center=np.array([c[0], float(yt.mean()), c[1]]), col=np.array(cols))
        if mat_roof:
            polygon_flat(bucket, mat_roof, g, lambda x, z: y_top_fn(x, z), roof_tile)


def _add_upright_quad(bucket, mat, p_left, p_right, height, nrm, u0, u1, v_bot, v_top, col_bot=None, col_top=None):
    """Add an upright quad from p_left -> p_right guaranteed left-to-right & right-side-up in Unity."""
    # Ensure (p_right - p_left) aligns with viewer_right = cross(nrm, UP) = (-nrm[2], 0, nrm[0])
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
    """Closed structural 3D beam from p0 to p1."""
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
    """Extract 1D coordinate intervals from LineString or MultiLineString intersection."""
    out = []
    if geom.is_empty:
        return out
    geoms = list(geom.geoms) if hasattr(geom, 'geoms') else [geom]
    for gg in geoms:
        if gg.geom_type == 'LineString' and gg.length > 0.5:
            out.append(list(gg.coords))
    return out


def _build_grandstands(city, track, bucket):
    """Build all 5 grounded Yas Marina terraced grandstands with packed single-row audience & PTFE wave canopies."""
    safe_cut = city.carve.buffer(2.4).union(pit.footprint_polygon(track, 1.5)).buffer(0)
    rng = np.random.default_rng(707)
    built = 0
    banner_i = 0

    for wid, label, max_h in GRANDSTAND_WAYS:
        w = city.ways.get(wid)
        if not w:
            continue
        p = city.way_polygon(w)
        if p is None:
            continue
        p = p.difference(safe_cut).buffer(0)
        if p.is_empty:
            continue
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
            back2 = -to_tr                          # +back points away from track
            along2 = np.array([to_tr[1], -to_tr[0]])  # perpendicular along grandstand length

            y_min, y_max = city.ground_at_polygon(g, step=14.0)
            y_base = 0.5 * (y_min + y_max)
            y_bot = y_min - 2.4
            y_front = y_base + 2.2
            bowl_h = max(6.5, max_h - 3.2)

            coords = np.array(list(g.exterior.coords)[:-1])
            u_vals = coords @ along2
            v_vals = coords @ back2
            u0, u1 = float(u_vals.min()), float(u_vals.max())
            v0, v1 = float(v_vals.min()), float(v_vals.max())
            span_u = max(4.0, u1 - u0)
            span_v = max(6.0, v1 - v0)

            # 1. Grounded solid concrete/modern structural undercroft + rear/side enclosure
            def top_bowl_y(x, z, dm=v0, ds=span_v, yf=y_front, bh=bowl_h):
                vv = np.asarray(x, float) * back2[0] + np.asarray(z, float) * back2[1]
                frac = np.clip((vv - dm) / ds, 0.0, 1.0)
                return yf + frac * bh

            _extrude_poly(
                bucket, 'Dubai_FacadeModern', None, g,
                lambda x, z, yb=y_bot: np.full_like(np.asarray(x, float), yb),
                top_bowl_y, uv_tile_u=24.0, uv_tile_v=14.0,
                col_bot=[0.74, 0.74, 0.76, 1.0], col_top=[0.96, 0.96, 0.98, 1.0],
            )

            # 2. Stepped Terraced Seating Tiers (1.45 m depth per tier, ~10..15 tiers) + Raked Audience Strips
            n_tiers = max(6, min(14, int(round(span_v / 1.55))))
            td = span_v / n_tiers
            trise = bowl_h / n_tiers
            nrm_crowd = np.array([to_tr[0], 0.18, to_tr[1]])
            nrm_crowd /= np.linalg.norm(nrm_crowd)

            for t in range(n_tiers):
                va = v0 + t * td
                vb = va + td
                vm = 0.5 * (va + vb)
                y_tread = y_front + (t + 0.5) * trise

                # Build tier strip polygon in world XZ and intersect with g
                strip_poly = Polygon([
                    along2 * (u0 - 2.0) + back2 * va,
                    along2 * (u1 + 2.0) + back2 * va,
                    along2 * (u1 + 2.0) + back2 * vb,
                    along2 * (u0 - 2.0) + back2 * vb,
                ])
                tier_g = g.intersection(strip_poly).buffer(0)
                if not tier_g.is_empty and tier_g.area >= 2.0:
                    polygon_flat(bucket, 'Dubai_GrandstandSeats', tier_g,
                                 lambda x, z, yt=y_tread: np.full_like(np.asarray(x, float), yt), 4.5)

                # Two staggered spectator sub-rows per seating tier for rich, dense crowds!
                for sub_v, sub_dy, sub_dark in ((va + 0.34 * td, -0.04, 0.0), (va + 0.80 * td, 0.34, 0.06)):
                    scan = LineString([along2 * (u0 - 1.0) + back2 * sub_v, along2 * (u1 + 1.0) + back2 * sub_v]).intersection(g)
                    for seg_coords in _extract_intervals(scan):
                        p_a = np.array(seg_coords[0])
                        p_b = np.array(seg_coords[-1])
                        d_vec = p_b - p_a
                        L_seg = float(np.linalg.norm(d_vec))
                        if L_seg < 1.8:
                            continue
                        dir_u = d_vec / L_seg
                        # Break rows into 3.2..4.6 m spectator segments with realistic aisle gaps
                        cur = 0.6
                        while cur + 1.4 <= L_seg - 0.6:
                            blk_len = min(float(rng.uniform(3.2, 4.6)), (L_seg - 0.6) - cur)
                            if blk_len < 1.4:
                                break
                            c_start = p_a + dir_u * cur
                            c_end = p_a + dir_u * (cur + blk_len)
                            pl = np.array([c_start[0], y_tread + sub_dy, c_start[1]])
                            pr = np.array([c_end[0], y_tread + sub_dy, c_end[1]])
                            # Sample 1 single spectator row (0..7) so spectators are ~1.62 m tall human scale!
                            row_idx = int(rng.integers(0, len(CROWD_V_BANDS)))
                            v_top, v_bot = CROWD_V_BANDS[row_idx]
                            u_off = float(rng.uniform(0.0, 0.5))
                            u_span = blk_len / 18.0
                            # Canopy shadow & row contact AO in RGB, wind/cheer head weight in A (0 at feet, 1 at head)
                            shade = max(0.45, 0.92 - 0.34 * (t / max(1, n_tiers - 1)) - sub_dark)
                            tint = float(rng.uniform(0.92, 1.04)) * shade
                            _add_upright_quad(
                                bucket, 'Dubai_P2Crowd', pl, pr, 1.62, nrm_crowd,
                                u_off, u_off + u_span, v_bot, v_top,
                                col_bot=[tint * 0.82, tint * 0.82, tint * 0.84, 0.0],
                                col_top=[tint, tint, tint, 1.0],
                            )
                            aisle = 0.55 if rng.random() < 0.28 else 0.08
                            cur += blk_len + aisle

            # 3. Front Balcony Fascia Sponsor Banners facing track (100% upright & readable!)
            scan_f = LineString([along2 * (u0 - 1.0) + back2 * (v0 + 0.55), along2 * (u1 + 1.0) + back2 * (v0 + 0.55)]).intersection(g)
            for seg_coords in _extract_intervals(scan_f):
                p_a = np.array(seg_coords[0])
                p_b = np.array(seg_coords[-1])
                L_seg = float(np.linalg.norm(p_b - p_a))
                if L_seg < 4.0:
                    continue
                dir_u = (p_b - p_a) / L_seg
                cur = 0.5
                while cur + 5.5 <= L_seg:
                    w_b = min(6.0, L_seg - cur)
                    if w_b < 4.0:
                        break
                    pa = np.array([p_a[0] + dir_u[0] * cur + to_tr[0] * 0.65, y_front - 0.95,
                                   p_a[1] + dir_u[1] * cur + to_tr[1] * 0.65])
                    pb = np.array([p_a[0] + dir_u[0] * (cur + w_b) + to_tr[0] * 0.65, y_front - 0.95,
                                   p_a[1] + dir_u[1] * (cur + w_b) + to_tr[1] * 0.65])
                    r_ban = banner_i % 8
                    _add_upright_quad(bucket, 'Dubai_Banner', pa, pb, 0.85,
                                      np.array([to_tr[0], 0.0, to_tr[1]]),
                                      0.0, 1.0, (r_ban + 1) / 8.0, r_ban / 8.0)
                    banner_i += 1
                    cur += w_b + 0.3

            # 4. Grounded Cantilevered White Steel Truss Columns & Wave PTFE Canopy
            def roof_y(x, z, dm=v0, ds=span_v, yf=y_front, bh=bowl_h):
                vv = np.asarray(x, float) * back2[0] + np.asarray(z, float) * back2[1]
                frac = np.clip((vv - dm) / ds, 0.0, 1.0)
                wave = 1.6 * np.sin(frac * math.pi)
                return yf + bh + 4.4 + wave

            canopy_poly = g.buffer(2.2, join_style=2).difference(safe_cut).buffer(0)
            if not canopy_poly.is_empty:
                polygon_flat(bucket, 'Dubai_CanopyWhite', canopy_poly, roof_y, 14.0)

            # Rear grounded V-columns + cantilevered truss ribs every ~14 m along grandstand length!
            n_ribs = max(3, int(round(span_u / 14.0)) + 1)
            for ir in range(n_ribs):
                uu = u0 + span_u * (ir + 0.5) / n_ribs
                # Intersect line at uu with g to find true front/rear structural span
                rib_line = LineString([along2 * uu + back2 * (v0 - 3.0), along2 * uu + back2 * (v1 + 3.0)]).intersection(g)
                ivs = _extract_intervals(rib_line)
                if not ivs:
                    continue
                q_front = np.array(ivs[0][0])
                q_rear = np.array(ivs[-1][-1])
                if np.dot(q_rear - q_front, back2) < 0:
                    q_front, q_rear = q_rear, q_front
                yb_r = float(city.terrain_height(np.array([q_rear[0]]), np.array([q_rear[1]]))[0]) - 2.0
                yt_r = float(roof_y(np.array([q_rear[0]]), np.array([q_rear[1]]))[0])
                yt_f = float(roof_y(np.array([q_front[0]]), np.array([q_front[1]]))[0])
                p_col_bot = np.array([q_rear[0], yb_r, q_rear[1]])
                p_col_top = np.array([q_rear[0], yt_r + 0.25, q_rear[1]])
                p_front_tip = np.array([q_front[0], yt_f - 0.15, q_front[1]])
                # Vertical rear steel column anchored to terrain -2.0 m
                _beam(bucket, 'Dubai_LmWhiteSteel', p_col_bot, p_col_top, 0.72, 0.72)
                # Angled diagonal forward compression brace
                p_brace_mid = 0.68 * p_col_bot + 0.32 * p_col_top + np.array([back2[0] * 1.2, 0.0, back2[1] * 1.2])
                _beam(bucket, 'Dubai_LmWhiteSteel', p_brace_mid, 0.55 * p_col_top + 0.45 * p_front_tip - [0, 0.35, 0], 0.42, 0.42)
                # Tapered cantilevered roof truss beam carrying canopy
                _beam(bucket, 'Dubai_LmWhiteSteel', p_col_top - [0, 0.2, 0], p_front_tip, 0.48, 0.75)

            built += 1
    return built


def _build_pit_building_and_villas(city, track, bucket, boxes=None):
    """Build 374 m Main Pit Building (U_readable=100% garages + pilasters), Paddock Club & grounded Team Villas."""
    f0 = track.fwd[0]
    l0 = track.left[0]
    lat_front = -(pit.LI_OFFSET + pit.APRON_W)  # -23.2 m
    depth = pit.GARAGE_D
    p_start = track.xz[0] + f0 * (-165.0) + l0 * lat_front
    p_end = track.xz[0] + f0 * (209.0) + l0 * lat_front
    y0 = 3.00
    h1 = pit.GARAGE_H
    h2 = 9.2
    inw = np.array([l0[0], 0.0, l0[1]])      # faces track/pit (+left)
    outw = -inw
    fwd3 = np.array([f0[0], 0.0, f0[1]])

    n_bays = len(boxes) * 3 if boxes else 36
    A = np.array([p_start[0], y0, p_start[1]])
    B = np.array([p_end[0], y0, p_end[1]])
    C_back = B + outw * depth
    D_back = A + outw * depth

    # Ground floor Garage Bays (B -> A is Unity viewer-right when facing +left -> u=0 at B, u=n_bays/3 at A!)
    u_tot = n_bays / 3.0
    _add_upright_quad(bucket, 'Dubai_PitGarage', B - [0, 0.5, 0], A - [0, 0.5, 0], h1 + 0.5, inw, 0.0, u_tot, 1.0, 0.0)

    # 3D Structural Composite Pilasters every bay + LED Canopy Light under Paddock overhang
    for k_bay in range(n_bays // 3 + 1):
        frac = k_bay / max(1, n_bays // 3)
        pk = A * (1.0 - frac) + B * frac + inw * 0.25 - [0, 0.5, 0]
        box(bucket, 'Dubai_LmWhiteSteel', pk, (0.55, h1 + 0.5, 0.55), yaw=math.atan2(f0[0], f0[1]), faces='all')

    H_tot = h1 + h2
    # Rear glass curtain wall + end walls (grounded -1.0 m)
    _add_upright_quad(bucket, 'Dubai_BldGlass', C_back - [0, 1.0, 0], D_back - [0, 1.0, 0], H_tot + 1.0, outw, 0.0, 18.0, 1.4, 0.0)
    for P1, P2, n_end in ((D_back, A, -fwd3), (B, C_back, fwd3)):
        _add_upright_quad(bucket, 'Dubai_FacadeModern', P1 - [0, 1.0, 0], P2 - [0, 1.0, 0], H_tot + 1.0, n_end, 0.0, 2.0, 1.2, 0.0)

    # Level 2+3 Cantilevered Paddock Club Terrace + Glazed VIP Suites + Horizontal Slab Fins + Rooftop Signage
    cant = 3.2
    A2 = A + inw * cant + [0, h1, 0]
    B2 = B + inw * cant + [0, h1, 0]
    soff = np.array([0.62, 0.64, 0.68, 1.0])
    bucket.add('Dubai_FacadeModern', [A + [0, h1, 0], B + [0, h1, 0], B2, A2],
               [[0, -1, 0]] * 4, [(0, 0), (16, 0), (16, 1), (0, 1)], [(0, 1, 2), (0, 2, 3)], col=soff)
    _add_upright_quad(bucket, 'Dubai_BldGlass', B2, A2, h2, inw, 0.0, 22.0, 1.0, 0.0)

    # Mid-level architectural balcony fin + glass balustrade across Paddock Club
    A_bal = A2 + inw * 0.45 + [0, 4.4, 0]
    B_bal = B2 + inw * 0.45 + [0, 4.4, 0]
    _beam(bucket, 'Dubai_LmWhiteSteel', A_bal, B_bal, 0.9, 0.35)

    # Sculpted White Wing Roof Overhang + Cantilevered Steel Roof Ribs + Parapet Sponsor Signage
    R_front = A2 + inw * 2.4 + [0, h2, 0]
    R_front2 = B2 + inw * 2.4 + [0, h2, 0]
    R_back = D_back + outw * 2.0 + [0, H_tot + 0.8, 0]
    R_back2 = C_back + outw * 2.0 + [0, H_tot + 0.8, 0]
    bucket.add('Dubai_CanopyWhite', [R_front, R_front2, R_back2, R_back],
               [[0, 1, 0]] * 4, [(0, 0), (14, 0), (14, 2), (0, 2)], [(0, 1, 2), (0, 2, 3)])
    bucket.add('Dubai_LmWhiteSteel', [R_front - [0, 0.48, 0], R_front2 - [0, 0.48, 0], R_front2, R_front],
               [inw] * 4, [(0, 1), (14, 1), (14, 0), (0, 0)], [(0, 1, 2), (0, 2, 3)])
    for kr in range(13):
        fr = kr / 12.0
        _beam(bucket, 'Dubai_LmWhiteSteel', R_back * (1.0 - fr) + R_back2 * fr - [0, 0.3, 0],
              R_front * (1.0 - fr) + R_front2 * fr - [0, 0.3, 0], 0.45, 0.55)
    # Upright Paddock Rooftop Sponsor Strip facing Main Grandstand
    n_padd_ban = 14
    for kb in range(n_padd_ban):
        f0b, f1b = kb / n_padd_ban, (kb + 1) / n_padd_ban
        pa = R_front2 * (1.0 - f0b) + R_front * f0b + [0, 0.05, 0]
        pb = R_front2 * (1.0 - f1b) + R_front * f1b + [0, 0.05, 0]
        rb = (kb * 3) % 8
        _add_upright_quad(bucket, 'Dubai_Banner', pa, pb, 1.15, inw, 0.0, 1.0, (rb + 1) / 8.0, rb / 8.0)

    # Team Villas & Media Center (deep grounded plinths + parapets + HVAC)
    for wid in TEAM_VILLA_WAYS:
        w = city.ways.get(wid)
        if not w:
            continue
        p = city.way_polygon(w)
        if p is not None:
            ym, yM = city.ground_at_polygon(p, step=12.0)
            _extrude_poly(bucket, 'Dubai_FacadeLimestone', 'Dubai_RoofMembrane', p,
                          lambda x, z, yb=ym - 2.2: np.full_like(np.asarray(x, float), yb),
                          lambda x, z, yt=yM + 9.5: np.full_like(np.asarray(x, float), yt),
                          uv_tile_u=20.0, uv_tile_v=12.0)
    mc = city.ways.get(188732696)
    if mc:
        p = city.way_polygon(mc)
        if p is not None:
            ym, yM = city.ground_at_polygon(p, step=12.0)
            _extrude_poly(bucket, 'Dubai_BldGlass', 'Dubai_RoofMembrane', p,
                          lambda x, z, yb=ym - 2.2: np.full_like(np.asarray(x, float), yb),
                          lambda x, z, yt=yM + 14.5: np.full_like(np.asarray(x, float), yt),
                          uv_tile_u=14.0, uv_tile_v=14.0)


def _build_w_hotel_and_canopy(city, track, bucket):
    """Build Twin-Wing Marina Hotel + 217 m 3D Steel-Ribbed Diamond Grid-Shell Canopy straddling T13-T14."""
    safe_cut = city.carve.buffer(2.2).buffer(0)
    for wid, h_wing in ((188466596, 32.0), (188852406, 30.0), (188852411, 22.0)):
        w = city.ways.get(wid)
        if not w:
            continue
        p = city.way_polygon(w)
        if p is not None:
            p = p.difference(safe_cut).buffer(0)
            ym, yM = city.ground_at_polygon(p, step=14.0)
            y_top = yM + h_wing
            _extrude_poly(bucket, 'Dubai_LmHotelGlass', 'Dubai_RoofMembrane', p,
                          lambda x, z, yb=ym - 2.4: np.full_like(np.asarray(x, float), yb),
                          lambda x, z, yt=y_top: np.full_like(np.asarray(x, float), yt),
                          uv_tile_u=18.0, uv_tile_v=16.0)
            # Projecting white architectural balcony slab bands every 8 m vertically
            for h_band in np.arange(ym + 7.0, y_top - 2.0, 8.0):
                p_fin = p.buffer(0.65).difference(safe_cut).buffer(0)
                if not p_fin.is_empty:
                    _extrude_poly(bucket, 'Dubai_LmWhiteSteel', None, p_fin,
                                  lambda x, z, y0=h_band: np.full_like(np.asarray(x, float), y0),
                                  lambda x, z, y1=h_band + 0.55: np.full_like(np.asarray(x, float), y1),
                                  uv_tile_u=16.0, uv_tile_v=2.0)

    # Monumental 217 m curved Grid-Shell LED Canopy over Hotel Wings & Turns 13-14
    c_bridge = np.array([70.0, -292.0])
    nx, nz = 28, 16
    u = np.linspace(-1.0, 1.0, nx)
    v = np.linspace(-1.0, 1.0, nz)
    uu, vv = np.meshgrid(u, v, indexing='ij')

    ang = math.radians(-16.0)
    ca, sa = math.cos(ang), math.sin(ang)
    L = uu * 106.0
    W = vv * 46.0 * (1.0 - 0.18 * (uu ** 2))
    gx = c_bridge[0] + L * ca - W * sa
    gz = c_bridge[1] + L * sa + W * ca

    arch_u = np.cos(uu * math.pi * 0.44)
    arch_v = np.cos(vv * math.pi * 0.35)
    gy = 8.0 + 28.0 * (0.65 * arch_u + 0.35 * arch_u * arch_v)
    near_tr = np.exp(-0.5 * ((gx - 90.0) / 35.0) ** 2)
    gy = np.maximum(gy, 14.5 * near_tr + 8.0 * (1.0 - near_tr))

    pos = np.stack([gx, gy, gz], -1).reshape(-1, 3)
    dx_u, dy_u, dz_u = np.gradient(gx, axis=0), np.gradient(gy, axis=0), np.gradient(gz, axis=0)
    dx_v, dy_v, dz_v = np.gradient(gx, axis=1), np.gradient(gy, axis=1), np.gradient(gz, axis=1)
    tu = np.stack([dx_u, dy_u, dz_u], -1)
    tv = np.stack([dx_v, dy_v, dz_v], -1)
    nrm = np.cross(tv, tu)
    n_len = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = (nrm / np.maximum(n_len, 1e-6)).reshape(-1, 3)
    nrm[nrm[:, 1] < 0] *= -1.0

    uv = np.stack([(uu * 3.0 + 3.0), (vv * 1.5 + 1.5)], -1).reshape(-1, 2)
    ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(nz - 1), indexing='ij')
    p0 = (ii * nz + jj).ravel()
    idx = np.concatenate([np.stack([p0, p0 + nz, p0 + 1], -1), np.stack([p0 + 1, p0 + nz, p0 + nz + 1], -1)])
    bucket.add('Dubai_LmCanopyLED', pos, nrm, uv, idx, center=np.array([c_bridge[0], 26.0, c_bridge[1]]))

    # 7 Primary 3D Curved White Steel Bridge Arch Ribs + Grounded Perimeter Abutment Piers!
    for j_rib in (0, 3, 6, 9, 12, nz - 1):
        for i_s in range(0, nx - 1, 2):
            i_e = min(nx - 1, i_s + 2)
            pa = np.array([gx[i_s, j_rib], gy[i_s, j_rib] - 0.12, gz[i_s, j_rib]])
            pb = np.array([gx[i_e, j_rib], gy[i_e, j_rib] - 0.12, gz[i_e, j_rib]])
            _beam(bucket, 'Dubai_LmWhiteSteel', pa, pb, 0.72, 0.72)

    # Massive grounded anchor piers at BOTH ends + along perimeter (strictly outside track barriers!)
    for ix_pier in (0, nx // 4, 3 * nx // 4, nx - 1):
        for iz_pier in (0, nz // 3, 2 * nz // 3, nz - 1):
            if ix_pier in (nx // 4, 3 * nx // 4) and 0 < iz_pier < nz - 1:
                continue
            px, py, pz = float(gx[ix_pier, iz_pier]), float(gy[ix_pier, iz_pier]), float(gz[ix_pier, iz_pier])
            d_tr, _ = city.track_tree.query([px, pz])
            if d_tr > 17.5:
                yb = float(city.terrain_height(np.array([px]), np.array([pz]))[0]) - 2.2
                # Stepped concrete plinth + heavy angled white steel pier reaching solidly into canopy arch
                _beam(bucket, 'Dubai_LmWhiteSteel', (px, yb, pz), (px, py, pz), 1.85, 1.85)


def _build_control_tower_and_skyline(city, track, bucket):
    # 1. Turn 1 Race Control Tower (1473728616) & Twin Swept Wings (terrain-relative height!)
    ct = city.ways.get(1473728616)
    if ct:
        p = city.way_polygon(ct)
        if p is not None:
            ym, yM = city.ground_at_polygon(p, step=8.0)
            y_top = yM + 46.0
            _extrude_poly(bucket, 'Dubai_LmHotelGlass', 'Dubai_LmWhiteSteel', p,
                          lambda x, z, yb=ym - 2.2: np.full_like(np.asarray(x, float), yb),
                          lambda x, z, yt=y_top: np.full_like(np.asarray(x, float), yt),
                          uv_tile_u=12.0, uv_tile_v=14.0)
            c = p.centroid
            # Cantilevered race control crown anchored solidly onto tower top (NOT hardcoded 48.0!)
            box(bucket, 'Dubai_LmWhiteSteel', (c.x, y_top - 1.5, c.y), (20.0, 4.8, 24.0), yaw=0.15, faces='all')
            box(bucket, 'Dubai_BldGlass', (c.x, y_top + 3.2, c.y), (18.5, 3.6, 22.5), yaw=0.15, faces='all')
            box(bucket, 'Dubai_LmWhiteSteel', (c.x, y_top + 6.8, c.y), (0.9, 14.0, 0.9), faces='all')

    for wid in (188339057, 1473728615):
        w = city.ways.get(wid)
        if w:
            p = city.way_polygon(w)
            if p is not None:
                ym, yM = city.ground_at_polygon(p, step=10.0)
                _extrude_poly(bucket, 'Dubai_FacadeModern', 'Dubai_RoofMembrane', p,
                              lambda x, z, yb=ym - 2.2: np.full_like(np.asarray(x, float), yb),
                              lambda x, z, yt=yM + 18.0: np.full_like(np.asarray(x, float), yt),
                              uv_tile_u=16.0, uv_tile_v=12.0)

    # 2. Circular Champagne-Gold Observation Tower overlooking North Hairpin approach
    tx, tz = 95.0, 725.0
    ty0 = float(city.terrain_height(np.array([tx]), np.array([tz]))[0]) - 2.4
    n_seg = 24
    ang = np.linspace(0, 2 * math.pi, n_seg, endpoint=False)
    for r, y_b, y_t, mat in [
        (13.5, ty0, ty0 + 58.0, 'Dubai_LmGoldTower'),
        (21.5, ty0 + 48.0, ty0 + 53.5, 'Dubai_LmWhiteSteel'),
        (16.0, ty0 + 53.5, ty0 + 66.0, 'Dubai_LmGoldTower'),
    ]:
        ring = Polygon([(tx + r * math.cos(a), tz + r * math.sin(a)) for a in ang])
        _extrude_poly(bucket, mat, 'Dubai_CanopyWhite', ring,
                      lambda x, z, yb=y_b: np.full_like(np.asarray(x, float), yb),
                      lambda x, z, yt=y_t: np.full_like(np.asarray(x, float), yt),
                      uv_tile_u=14.0, uv_tile_v=14.0)
    # 12 Vertical structural fins + spire
    for a in ang[::2]:
        fx_v, fz_v = tx + 13.7 * math.cos(a), tz + 13.7 * math.sin(a)
        _beam(bucket, 'Dubai_LmWhiteSteel', (fx_v, ty0, fz_v), (fx_v, ty0 + 52.0, fz_v), 0.75, 0.75)
    box(bucket, 'Dubai_LmWhiteSteel', (tx, ty0 + 66.0, tz), (0.8, 16.0, 0.8), faces='all')

    # 3. North Skyline Crimson Tri-Wing Arena (with grounded outer structural piers under ALL 3 wings!)
    fx, fz = city.proj.en(24.4836, 54.6071)
    fy0 = float(city.terrain_height(np.array([fx]), np.array([fz]))[0]) - 2.2
    drum = Point(fx, fz).buffer(44.0, resolution=12)
    _extrude_poly(bucket, 'Dubai_LmHotelGlass', 'Dubai_LmWhiteSteel', drum,
                  lambda x, z: np.full_like(np.asarray(x, float), fy0),
                  lambda x, z: np.full_like(np.asarray(x, float), fy0 + 28.0),
                  uv_tile_u=18.0, uv_tile_v=14.0)
    wing_polys = []
    for k in range(3):
        th = math.radians(k * 120.0 + 25.0)
        d_vec = np.array([math.cos(th), math.sin(th)])
        s_vec = np.array([-d_vec[1], d_vec[0]])
        c_wing = np.array([fx, fz]) + d_vec * 65.0
        pts = [
            np.array([fx, fz]) + s_vec * 36.0,
            c_wing + d_vec * 85.0 + s_vec * 14.0,
            c_wing + d_vec * 115.0,
            c_wing + d_vec * 85.0 - s_vec * 14.0,
            np.array([fx, fz]) - s_vec * 36.0,
        ]
        wing_polys.append(Polygon(pts))
        # Twin grounded steel support piers under EVERY wing tip (so 0 floating cantilevers!)
        for dist_p in (85.0, 138.0):
            p_p = np.array([fx, fz]) + d_vec * dist_p
            yp_bot = float(city.terrain_height(np.array([p_p[0]]), np.array([p_p[1]]))[0]) - 2.2
            _beam(bucket, 'Dubai_LmWhiteSteel', (p_p[0], yp_bot, p_p[1]), (p_p[0], fy0 + 28.0, p_p[1]), 4.2, 4.2)

    tri_roof = unary_union(wing_polys).buffer(4.0)
    _extrude_poly(bucket, 'Dubai_LmCrimsonRoof', 'Dubai_LmCrimsonRoof', tri_roof,
                  lambda x, z: np.full_like(np.asarray(x, float), fy0 + 26.0),
                  lambda x, z: np.full_like(np.asarray(x, float), fy0 + 36.0 + 6.0 * np.exp(-((x - fx) ** 2 + (z - fz) ** 2) / 5000.0)),
                  uv_tile_u=20.0, uv_tile_v=12.0)


def build_landmarks(city, track, bucket, boxes=None):
    n_gs = _build_grandstands(city, track, bucket)
    _build_pit_building_and_villas(city, track, bucket, boxes=boxes)
    _build_w_hotel_and_canopy(city, track, bucket)
    _build_control_tower_and_skyline(city, track, bucket)
    return dict(grandstands=n_gs, landmarks_tris=bucket.triangle_count())
