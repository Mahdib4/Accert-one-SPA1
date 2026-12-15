"""Dubai Circuit (Abu Dhabi / Yas Marina GP) terrain, Yas Marina water basin, quay walls, piers, and OSM buildings.

Uses OSM coastline + Yas Marina relation 2535742 + Yas Links 2244379 + 30 m subdivided Constrained Delaunay
triangulation locked strictly to barrier exterior elevations (0.00 m gap) and grounded articulated buildings.
"""
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box as sbox
from shapely.ops import linemerge, polygonize, unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dubai_pit as pit  # noqa: E402
from dubai_geo import MARINA_RELATION  # noqa: E402
from monaco_mesh_oct10 import box, polygon_flat  # noqa: E402

SCENE = (-1480.0, -1660.0, 1560.0, 2100.0)
BUILDING_RADIUS = 1750.0
COAST_REACH = 700.0
GREEN = {
    ('landuse', 'grass'), ('leisure', 'park'), ('leisure', 'garden'), ('leisure', 'golf_course'),
    ('natural', 'wood'), ('natural', 'scrub'), ('landuse', 'meadow'), ('landuse', 'recreation_ground'),
    ('natural', 'grassland'), ('leisure', 'pitch'),
}
SKIP_LANDMARK_WAYS = {
    188731381,  # Main Grandstand
    168411369,  # North Grandstand
    133907352,  # West Grandstand
    133907081,  # South Grandstand
    133907079,  # Marina Grandstand
    133907082,  # Main Pit Building
    188732696,  # Media Center
    1473728616, 188339057, 1473728615,  # Turn 1 Control Tower & wings
    188732695, 188732697, 188732698, 188732699, 188732703, 188732706, 188732707, 188732709,
    188732710, 188732712, 188732714, 188732715, 188732716, 188732717, 188732719, 188732720, 188732721,  # Team Villas
    188466593, 188466590, 188466596, 188852411, 188852406, 520937221, 188466589, 188466594,
    188466592, 133904803, 188466591,  # W Hotel relation 2541470 members
}


def h32(*parts):
    return int(hashlib.md5('|'.join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def rnd(*parts):
    return h32(*parts) / 0xFFFFFFFF


def _polygon_terrain_grid(bucket, material, poly, height_fn, normal_fn, ao_fn, tile, grid_step=30.0):
    """Triangulate `poly` subdivided by a regular `grid_step` m mesh so interior hills match terrain_height() cleanly."""
    geoms = list(poly.geoms) if isinstance(poly, MultiPolygon) else [poly]
    for g in geoms:
        if g.is_empty or g.area < 0.25:
            continue
        x0, z0, x1, z1 = g.bounds
        xs = np.arange(math.floor(x0 / grid_step) * grid_step, math.ceil(x1 / grid_step) * grid_step + 0.1, grid_step)
        zs = np.arange(math.floor(z0 / grid_step) * grid_step, math.ceil(z1 / grid_step) * grid_step + 0.1, grid_step)
        pts = []
        idx = []
        vmap = {}
        shapely.prepare(g)

        for xi in range(len(xs) - 1):
            for zi in range(len(zs) - 1):
                cell = sbox(xs[xi], zs[zi], xs[xi + 1], zs[zi + 1])
                if not g.intersects(cell):
                    continue
                sub = g.intersection(cell)
                if sub.is_empty or sub.area < 0.05:
                    continue
                sub_geoms = list(sub.geoms) if isinstance(sub, MultiPolygon) else ([sub] if isinstance(sub, Polygon) else [])
                for sg in sub_geoms:
                    if sg.is_empty or sg.area < 0.05:
                        continue
                    tris = shapely.constrained_delaunay_triangles(sg)
                    for t in tris.geoms:
                        c = list(t.exterior.coords)[:3]
                        tri = []
                        for vx, vz in c:
                            k = (round(vx, 3), round(vz, 3))
                            if k not in vmap:
                                vmap[k] = len(pts)
                                pts.append((vx, vz))
                            tri.append(vmap[k])
                        idx.append(tri)
        if not idx:
            continue
        P = np.array(pts, float)
        Y = np.asarray(height_fn(P[:, 0], P[:, 1]), float)
        pos = np.stack([P[:, 0], Y, P[:, 1]], -1)
        nrm = normal_fn(P[:, 0], P[:, 1])
        uv = np.stack([P[:, 0] / tile, P[:, 1] / tile], -1)
        col = ao_fn(P[:, 0], P[:, 1]) if ao_fn is not None else None
        bucket.add(material, pos, nrm, uv, np.array(idx), center=pos.mean(0), col=col)


class City:
    def __init__(self, osm, proj, dem, track):
        self.nodes, self.ways, self.rels = osm
        self.proj, self.dem, self.track = proj, dem, track
        self.cache = {}
        self.scene = sbox(*SCENE)
        self.track_line = LineString(np.vstack([track.xz, track.xz[:1]]))
        self.track_tree = cKDTree(track.xz)
        self.carve = track.footprint('barrier', 0.35).union(pit.hole_polygon(track)).buffer(0)
        self.stats = {}
        self.land = self.scene
        self.water = Polygon()
        self.marina_poly = Polygon()
        self.green_union = Polygon()
        self.building_union = Polygon()
        self.building_polys = []

        # Exact barrier/carve-edge height anchors so terrain meets EVERY barrier & embankment at 0.00 m!
        ex_pts = []
        ex_hs = []
        all_i = np.arange(track.n)
        right_ok, bar_r = pit.right_barrier_spec(track)
        left_ok, bar_l = pit.left_barrier_spec(track)
        pit_w = pit.pit_wall_mask(track)

        # Left exterior barrier edge (+1)
        L_pts, _ = track.barrier_pts(+1, all_i, extra=0.35)
        for i in range(track.n):
            if left_ok[i]:
                ex_pts.append([L_pts[i, 0], L_pts[i, 2]])
                ex_hs.append(float(L_pts[i, 1]))

        # Right exterior barrier edge (-1) where closed; behind pit apron along pit straight
        R_pts, _ = track.barrier_pts(-1, all_i, extra=0.35)
        for i in range(track.n):
            if pit_w[i]:
                ap_p = track.xz[i] + track.left[i] * (-23.4)
                ex_pts.append([float(ap_p[0]), float(ap_p[1])])
                ex_hs.append(3.00)
            elif right_ok[i]:
                ex_pts.append([R_pts[i, 0], R_pts[i, 2]])
                ex_hs.append(float(R_pts[i, 1]))

        # Pit exit ramp outside-Turn 2 climb shoulder (keeps terrain smooth along climbing exit road outside left barrier)
        lay = pit.build_layout(track)
        for k in range(len(lay.xyz)):
            if lay.s_from_ext[k] >= 220.0:
                p_out = lay.xyz[k, [0, 2]] + lay.left[k] * 4.8
                ex_pts.append([float(p_out[0]), float(p_out[1])])
                ex_hs.append(float(lay.xyz[k, 1]))

        self.edge_pts = np.asarray(ex_pts, float)
        self.edge_y = np.asarray(ex_hs, float)
        self.edge_tree = cKDTree(self.edge_pts)

    def xy(self, n):
        if n not in self.cache:
            lat, lon, _ = self.nodes[n]
            self.cache[n] = self.proj.en(lat, lon)
        return self.cache[n]

    def way_coords(self, w):
        return [self.xy(n) for n in w['nodes'] if n in self.nodes]

    def way_polygon(self, w):
        c = self.way_coords(w)
        if len(c) < 4 or w['nodes'][0] != w['nodes'][-1]:
            return None
        p = Polygon(c)
        if not p.is_valid:
            p = p.buffer(0)
        return p if not p.is_empty else None

    def relation_polygons(self, r):
        outers, inners = [], []
        for m in r.get('members', []):
            if m['type'] != 'way' or m['ref'] not in self.ways:
                continue
            c = self.way_coords(self.ways[m['ref']])
            if len(c) >= 2:
                (inners if m.get('role') == 'inner' else outers).append(LineString(c))
        polys = list(polygonize(unary_union(outers))) if outers else []
        holes = list(polygonize(unary_union(inners))) if inners else []
        if not polys:
            return None
        g = unary_union(polys)
        if holes:
            g = g.difference(unary_union(holes))
        return g.buffer(0)

    def areas(self, pred):
        out = []
        for wid, w in self.ways.items():
            t = w.get('tags', {})
            if pred(t):
                p = self.way_polygon(w)
                if p is not None:
                    out.append((wid, t, p))
        for rid, r in self.rels.items():
            t = r.get('tags', {})
            if t.get('type') == 'multipolygon' and pred(t):
                p = self.relation_polygons(r)
                if p is not None:
                    out.append((rid, t, p))
        return out

    def _compute_land_water(self):
        marina = Polygon()
        if MARINA_RELATION in self.rels:
            mp = self.relation_polygons(self.rels[MARINA_RELATION])
            if mp is not None and mp.area > 100.0:
                marina = mp.intersection(self.scene).buffer(0)
        self.marina_poly = marina

        reach = self.scene.buffer(COAST_REACH)
        coast = [w for w in self.ways.values() if w.get('tags', {}).get('natural') == 'coastline'
                 and len(self.way_coords(w)) >= 2 and LineString(self.way_coords(w)).intersects(reach)]
        segs, lines = [], []
        for w in coast:
            c = self.way_coords(w)
            if len(c) >= 2:
                lines.append(LineString(c))
                for p, q in zip(c, c[1:]):
                    segs.append((p, q))
        ext = []
        for g in (lambda m: m.geoms if hasattr(m, 'geoms') else [m])(linemerge(lines)) if lines else []:
            c = list(g.coords)
            if not g.is_closed and len(c) >= 2:
                for end, prev in ((0, 1), (-1, -2)):
                    d = np.subtract(c[end], c[prev])
                    d = d / max(np.hypot(*d), 1e-9) * 800.0
                    ext.append(LineString([c[end], tuple(np.add(c[end], d))]))
        land_poly = None
        if lines:
            merged = unary_union(lines + ext + [self.scene.exterior])
            faces = [f for f in polygonize(merged) if f.within(self.scene.buffer(0.5)) and f.area > 10.0]
            if faces:
                seg_lines = [LineString(s) for s in segs]
                tree = STRtree(seg_lines)
                land_faces = []
                for f in faces:
                    votes = 0.0
                    for j in tree.query(f.buffer(0.3)):
                        p, q = segs[j]
                        mid = ((p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5)
                        d = (q[0] - p[0], q[1] - p[1])
                        ln = math.hypot(*d)
                        if ln < 0.05:
                            continue
                        left = (-d[1] / ln, d[0] / ln)
                        if Point(mid[0] + left[0] * 1.5, mid[1] + left[1] * 1.5).within(f):
                            votes += ln
                        elif Point(mid[0] - left[0] * 1.5, mid[1] - left[1] * 1.5).within(f):
                            votes -= ln
                    if votes > 0 or f.intersects(self.track_line):
                        land_faces.append(f)
                if land_faces:
                    land_poly = unary_union(land_faces).buffer(0)

        if land_poly is None or land_poly.is_empty:
            land_poly = self.scene
        land_poly = land_poly.union(self.carve.buffer(4.0)).buffer(0)

        ponds = [p for _, t, p in self.areas(lambda t: t.get('natural') == 'water') if p.area > 20.0]
        water_inland = unary_union([marina] + ponds).intersection(self.scene).buffer(0)
        water_inland = water_inland.difference(self.carve.buffer(1.0)).buffer(0)

        self.land = land_poly.difference(water_inland).intersection(self.scene).buffer(0)
        self.water = self.scene.difference(self.land).buffer(0)

        greens = [p for _, t, p in self.areas(lambda t: any((k, t.get(k)) in GREEN for k in t))]
        hill_mound = Point(-110.0, -320.0).buffer(95.0)
        self.green_union = unary_union(greens + [hill_mound]).intersection(self.land).buffer(0)

    def terrain_height(self, x, z):
        x = np.asarray(x, float)
        z = np.asarray(z, float)
        base = self.dem.sample(x, z)
        pts = np.stack([x.ravel(), z.ravel()], -1)
        d_edge, e_idx = self.edge_tree.query(pts)
        h_edge = self.edge_y[e_idx]
        # Lock w=1.0 within 3.0 m of barrier exterior edge (0.00 m vertical gap), smooth blend out to 48 m!
        w = np.clip((48.0 - d_edge) / 45.0, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        h = base.ravel() * (1.0 - w) + h_edge * w
        return np.maximum(h.reshape(x.shape), 2.45)

    def terrain_normal(self, x, z):
        eps = 1.2
        hx = (self.terrain_height(x + eps, z) - self.terrain_height(x - eps, z)) / (2.0 * eps)
        hz = (self.terrain_height(x, z + eps) - self.terrain_height(x, z - eps)) / (2.0 * eps)
        n = np.stack([-hx, np.ones_like(hx), -hz], -1)
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)

    def ground_at_polygon(self, poly, step=16.0):
        """Return (y_min, y_max) across boundary AND interior grid points of a polygon."""
        pts = list(poly.exterior.coords)
        x0, z0, x1, z1 = poly.bounds
        shapely.prepare(poly)
        for gx in np.arange(x0 + step * 0.5, x1, step):
            for gz in np.arange(z0 + step * 0.5, z1, step):
                if poly.contains(Point(gx, gz)):
                    pts.append((gx, gz))
        arr = np.array(pts, float)
        ys = self.terrain_height(arr[:, 0], arr[:, 1])
        return float(ys.min()), float(ys.max())

    def build_terrain_and_water(self, bucket):
        self._compute_land_water()

        # 1. Sea & Yas Marina water surface at y = 0.0
        if not self.water.is_empty:
            step_w = 260.0
            xmin, zmin, xmax, zmax = SCENE
            for x0 in np.arange(xmin, xmax, step_w):
                for z0 in np.arange(zmin, zmax, step_w):
                    cell = sbox(x0, z0, min(x0 + step_w, xmax), min(z0 + step_w, zmax))
                    sub_w = self.water.intersection(cell).buffer(0)
                    if not sub_w.is_empty and sub_w.area >= 1.0:
                        polygon_flat(bucket, 'Dubai_Sea', sub_w, lambda x, z: np.zeros_like(x), 24.0)

        # 2. Yas Marina concrete quay walls, coping, promenade, bollards & gangway-connected yacht piers
        self._build_marina_quays_and_piers(bucket)

        # 3. Subdivided 30 m interior-mesh land terrain (zero floating buildings/trees inside hills!)
        def terrain_ao(px, pz):
            pts = np.stack([px, pz], -1)
            d_e, _ = self.edge_tree.query(pts)
            shade = 0.85 + 0.15 * np.clip(d_e / 5.0, 0.0, 1.0)
            return np.column_stack([shade, shade, shade, np.ones_like(shade)])

        land_carved = self.land.difference(self.carve).buffer(0)
        if not land_carved.is_empty:
            step_tile = 260.0
            xmin, zmin, xmax, zmax = SCENE
            for x0 in np.arange(xmin, xmax, step_tile):
                for z0 in np.arange(zmin, zmax, step_tile):
                    cell = sbox(x0, z0, min(x0 + step_tile, xmax), min(z0 + step_tile, zmax))
                    sub = land_carved.intersection(cell).buffer(0)
                    if sub.is_empty or sub.area < 1.0:
                        continue
                    sub_green = sub.intersection(self.green_union).buffer(0)
                    sub_sand = sub.difference(sub_green).buffer(0) if not sub_green.is_empty else sub
                    if not sub_sand.is_empty:
                        _polygon_terrain_grid(bucket, 'Dubai_Sand', sub_sand, self.terrain_height,
                                              self.terrain_normal, terrain_ao, 14.0, grid_step=30.0)
                    if not sub_green.is_empty:
                        _polygon_terrain_grid(bucket, 'Dubai_Grass', sub_green,
                                              lambda x, z: self.terrain_height(x, z) + 0.025,
                                              self.terrain_normal, terrain_ao, 8.0, grid_step=30.0)

        # 4. Paddock Plaza concrete apron behind Pit Building
        f0 = self.track.fwd[0]
        l0 = self.track.left[0]
        p_mid = self.track.xz[0] + l0 * (-58.0)
        plaza = box_poly(p_mid, f0, l0, 390.0, 56.0)
        plaza = plaza.difference(self.carve).intersection(self.land).buffer(0)
        if not plaza.is_empty:
            polygon_flat(bucket, 'Dubai_Concrete', plaza, lambda x, z: np.full_like(x, 2.98), 6.0)

        self.stats['water_m2'] = round(float(self.water.area), 1)
        self.stats['land_m2'] = round(float(self.land.area), 1)

    def _build_marina_quays_and_piers(self, bucket):
        if self.marina_poly.is_empty:
            return
        geoms = list(self.marina_poly.geoms) if isinstance(self.marina_poly, MultiPolygon) else [self.marina_poly]
        quay_prom_polys = []
        for g in geoms:
            if g.area < 500.0:
                continue
            coords = list(g.exterior.coords)
            line = LineString(coords)
            L = line.length
            n_q = max(12, int(round(L / 8.0)))
            pts = np.array([line.interpolate(L * k / n_q).coords[0] for k in range(n_q + 1)])
            for k in range(n_q):
                a, b = pts[k], pts[k + 1]
                d = b - a
                ln = math.hypot(d[0], d[1])
                if ln < 0.5:
                    continue
                inw = np.array([-d[1] / ln, d[0] / ln])
                test_p = Point((a[0] + b[0]) * 0.5 + inw[0] * 1.0, (a[1] + b[1]) * 0.5 + inw[1] * 1.0)
                if not g.contains(test_p):
                    inw = -inw
                n3 = np.array([inw[0], 0.0, inw[1]])
                out3 = -inw
                # Concrete quay wall (-0.8 to +2.65 m)
                pa = np.array([a[0], -0.8, a[1]])
                pb = np.array([b[0], -0.8, b[1]])
                pa_t = np.array([a[0], 2.65, a[1]])
                pb_t = np.array([b[0], 2.65, b[1]])
                bucket.add('Dubai_Concrete', [pa, pb, pb_t, pa_t], [n3] * 4,
                           [(0, 1), (ln / 4.0, 1), (ln / 4.0, 0), (0, 0)], [(0, 1, 2), (0, 2, 3)])
                # 1.6 m Coping Cap & Waterfront Pavement Promenade
                pa_c = np.array([a[0] + out3[0] * 1.8, 2.65, a[1] + out3[1] * 1.8])
                pb_c = np.array([b[0] + out3[0] * 1.8, 2.65, b[1] + out3[1] * 1.8])
                bucket.add('Dubai_Pavement', [pa_t, pb_t, pb_c, pa_c], [[0, 1, 0]] * 4,
                           [(0, 0), (ln / 4.0, 0), (ln / 4.0, 0.45), (0, 0.45)], [(0, 1, 2), (0, 2, 3)])
                # Mooring bollard every ~16 m
                if k % 2 == 0:
                    bx = (a[0] + b[0]) * 0.5 + out3[0] * 0.45
                    bz = (a[1] + b[1]) * 0.5 + out3[1] * 0.45
                    box(bucket, 'Dubai_LmDarkSteel', (bx, 2.65, bz), (0.28, 0.52, 0.28), faces='all')

        # 6 Floating Timber/Concrete Marina Yacht Piers + Grounded Shore Access Gangways
        pier_specs = [
            ((155.0, -340.0), 58.0, 4.0, 0.35),
            ((195.0, -365.0), 62.0, 4.0, 0.35),
            ((235.0, -395.0), 65.0, 4.0, 0.35),
            ((275.0, -430.0), 68.0, 4.0, 0.35),
            ((310.0, -468.0), 60.0, 4.0, 0.35),
            ((120.0, -430.0), 55.0, 4.0, 1.55),
        ]
        # Nearest shore point on marina_poly boundary for gangway connection
        ext_ring = geoms[0].exterior if geoms else None
        for (px, pz), length, width, yaw in pier_specs:
            pt = Point(px, pz)
            if not self.marina_poly.contains(pt):
                continue
            box(bucket, 'Dubai_P2YachtMatte', (px, 0.35, pz), (width, 0.45, length), yaw=yaw, faces='no_bottom')
            # End pile supports sinking into seabed (-1.0..+1.1 m) + access ramp from nearest quay edge
            dir_l = np.array([math.sin(yaw), math.cos(yaw)])
            for end_sgn in (-0.46, 0.46):
                ep = np.array([px, pz]) + dir_l * (length * end_sgn)
                box(bucket, 'Dubai_LmDarkSteel', (ep[0], -1.0, ep[1]), (0.35, 2.2, 0.35), faces='sides')
            if ext_ring is not None:
                # Pick whichever end of pier is closer to quay shore
                e1 = np.array([px, pz]) - dir_l * (length * 0.48)
                e2 = np.array([px, pz]) + dir_l * (length * 0.48)
                p1 = ext_ring.interpolate(ext_ring.project(Point(e1[0], e1[1])))
                p2 = ext_ring.interpolate(ext_ring.project(Point(e2[0], e2[1])))
                d1 = math.hypot(p1.x - e1[0], p1.y - e1[1])
                d2 = math.hypot(p2.x - e2[0], p2.y - e2[1])
                pier_end, shore_p = (e1, p1) if d1 <= d2 else (e2, p2)
                g_dist = min(d1, d2)
                if 1.0 < g_dist < 48.0:
                    mid_g = (pier_end + np.array([shore_p.x, shore_p.y])) * 0.5
                    dy_g = 2.65 - 0.78
                    g_yaw = math.atan2(pier_end[0] - shore_p.x, pier_end[1] - shore_p.y)
                    # Grounded shore abutment + sloped steel/timber gangway bridge
                    box(bucket, 'Dubai_Concrete', (shore_p.x, 0.0, shore_p.y), (2.8, 2.75, 2.4), yaw=g_yaw, faces='all')
                    box(bucket, 'Dubai_LmWhiteSteel', (mid_g[0], 0.75, mid_g[1]), (2.2, 1.95 - abs(dy_g) * 0.0, g_dist + 1.5), yaw=g_yaw, faces='all')

    def build_buildings(self, bucket):
        """Extrude textured, grounded Yas Island OSM buildings with parapets, string-courses, and HVAC units."""
        blocked = self.carve.buffer(2.5).union(self.water.buffer(1.0)).union(pit.footprint_polygon(self.track, 1.5)).buffer(0)
        shapely.prepare(blocked)

        items = []
        for wid, w in self.ways.items():
            if wid in SKIP_LANDMARK_WAYS:
                continue
            t = w.get('tags', {})
            is_part = 'building:part' in t
            if 'building' not in t and not is_part:
                continue
            if t.get('building') in ('roof', 'bridge', 'grandstand') or t.get('building:part') == 'roof':
                continue
            p = self.way_polygon(w)
            if p is not None and 18.0 < p.area < 45000.0:
                items.append((wid, t, p))

        # Precompute heights so we know if a min_height building:part is actually carried by a lower footprint
        parsed = []
        for bid, t, p in items:
            c = p.centroid
            if math.hypot(c.x, c.y) > BUILDING_RADIUS:
                continue
            if not self.land.contains(c) or p.intersects(blocked):
                continue
            p = p.simplify(0.4, preserve_topology=True)
            if p.is_empty or p.area < 18.0:
                continue
            coords = list(p.exterior.coords)[:-1]
            if len(coords) < 3 or len(coords) > 48:
                continue
            h_raw = t.get('height')
            lv_raw = t.get('building:levels')
            if h_raw:
                try:
                    bh = float(str(h_raw).split()[0])
                except Exception:
                    bh = 10.0
            elif lv_raw:
                try:
                    bh = float(str(lv_raw).split(';')[0]) * 4.0
                except Exception:
                    bh = 10.0
            else:
                bh = 8.5 + 10.5 * rnd('bh', bid)
            bh = max(4.5, min(bh, 48.0))

            mh_raw = t.get('min_height') or t.get('building:min_level')
            min_h = 0.0
            if mh_raw:
                try:
                    val = float(str(mh_raw).split()[0])
                    min_h = val * 4.0 if 'building:min_level' in t and not t.get('min_height') else val
                except Exception:
                    min_h = 0.0
            parsed.append((bid, t, p, bh, max(0.0, min_h)))

        # Ground any hanging building:part that has no supporting solid lower block beneath it
        polys_all = [it[2] for it in parsed]
        top_all = [it[3] for it in parsed]
        tree_p = STRtree(polys_all) if polys_all else None

        count = 0
        kept_polys = []
        for idx_it, (bid, t, p, bh, min_h) in enumerate(parsed):
            y_min, y_max = self.ground_at_polygon(p, step=16.0)
            y_ref = 0.5 * (y_min + y_max)
            supported = False
            if min_h > 1.5 and tree_p is not None:
                for j in tree_p.query(p):
                    j = int(j)
                    if j == idx_it:
                        continue
                    if top_all[j] >= min_h - 1.2 and polys_all[j].intersection(p).area > 0.35 * p.area:
                        supported = True
                        break

            y_bot = (y_ref + min_h - 0.8) if supported else (y_min - 2.2)
            y_top = max(y_max + 2.5, y_ref + bh)
            total_h = max(3.5, y_top - y_bot)

            c = p.centroid
            d_tr, _ = self.track_tree.query([c.x, c.y])
            is_near = d_tr < 360.0

            is_hotel = 'hotel' in str(t).lower() or bh >= 22.0
            if is_hotel:
                wall_mat = 'Dubai_BldGlass'
                uv_tile_u, uv_tile_v = 12.8, 14.0
            elif rnd('mat', bid) > 0.44:
                wall_mat = 'Dubai_FacadeModern'
                uv_tile_u, uv_tile_v = 24.0, 14.0
            else:
                wall_mat = 'Dubai_FacadeLimestone'
                uv_tile_u, uv_tile_v = 24.0, 14.0

            # Subtle per-building tone + ground contact AO (0.76 at skirt -> 1.0 at parapet)
            tone = 0.88 + 0.12 * rnd('col', bid)
            c_bot = np.array([tone * 0.76, tone * 0.76, tone * 0.76, 1.0])
            c_top = np.array([tone, tone, tone, 1.0])

            coords = list(p.exterior.coords)[:-1]
            pts = np.array(coords)
            u_acc = 0.0
            w_pos, w_nrm, w_uv, w_idx, w_col = [], [], [], [], []
            for k in range(len(pts)):
                a = pts[k]
                b = pts[(k + 1) % len(pts)]
                dx, dz = b[0] - a[0], b[1] - a[1]
                L = math.hypot(dx, dz)
                if L < 0.2:
                    continue
                nrm = np.array([dz / L, 0.0, -dx / L])
                mid = np.array([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5])
                if np.dot(nrm[[0, 2]], mid - np.array([c.x, c.y])) < 0:
                    nrm = -nrm
                base = len(w_pos)
                w_pos.extend([[a[0], y_bot, a[1]], [b[0], y_bot, b[1]], [b[0], y_top, b[1]], [a[0], y_top, a[1]]])
                w_nrm.extend([nrm] * 4)
                w_col.extend([c_bot, c_bot, c_top, c_top])
                u0, u1 = u_acc / uv_tile_u, (u_acc + L) / uv_tile_u
                v_bot = total_h / uv_tile_v
                w_uv.extend([(u0, v_bot), (u1, v_bot), (u1, 0.0), (u0, 0.0)])
                w_idx.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
                u_acc += L

                # Articulated cornice/parapet rim + mid floor string course on near buildings
                if is_near:
                    par_h = 0.85
                    par_d = 0.22
                    # Top parapet rim
                    p_off = nrm[[0, 2]] * par_d
                    a_o, b_o = a + p_off, b + p_off
                    pb = len(w_pos)
                    w_pos.extend([
                        [a_o[0], y_top - 0.15, a_o[1]], [b_o[0], y_top - 0.15, b_o[1]],
                        [b_o[0], y_top + par_h, b_o[1]], [a_o[0], y_top + par_h, a_o[1]],
                    ])
                    w_nrm.extend([nrm] * 4)
                    w_col.extend([c_top] * 4)
                    w_uv.extend([(u0, 0.08), (u1, 0.08), (u1, 0.0), (u0, 0.0)])
                    w_idx.extend([(pb, pb + 1, pb + 2), (pb, pb + 2, pb + 3)])
                    # Inner face + coping top of parapet
                    pb2 = len(w_pos)
                    w_pos.extend([
                        [a[0], y_top, a[1]], [b[0], y_top, b[1]],
                        [b[0], y_top + par_h, b[1]], [a[0], y_top + par_h, a[1]],
                    ])
                    w_nrm.extend([-nrm] * 4)
                    w_col.extend([c_bot] * 4)
                    w_uv.extend([(u0, 0.08), (u1, 0.08), (u1, 0.0), (u0, 0.0)])
                    w_idx.extend([(pb2, pb2 + 2, pb2 + 1), (pb2, pb2 + 3, pb2 + 2)])
                    pb3 = len(w_pos)
                    w_pos.extend([
                        [a_o[0], y_top + par_h, a_o[1]], [b_o[0], y_top + par_h, b_o[1]],
                        [b[0], y_top + par_h, b[1]], [a[0], y_top + par_h, a[1]],
                    ])
                    w_nrm.extend([[0.0, 1.0, 0.0]] * 4)
                    w_col.extend([c_top] * 4)
                    w_uv.extend([(u0, 0.05), (u1, 0.05), (u1, 0.0), (u0, 0.0)])
                    w_idx.extend([(pb3, pb3 + 1, pb3 + 2), (pb3, pb3 + 2, pb3 + 3)])

            if w_pos:
                bucket.add(wall_mat, w_pos, w_nrm, w_uv, w_idx, center=np.array([c.x, y_top, c.y]), col=np.array(w_col))

            # Textured roof membrane
            polygon_flat(bucket, 'Dubai_RoofMembrane', p, lambda x, z, yt=y_top: np.full_like(x, yt), 12.0)

            # Rooftop mechanical HVAC / penthouse box strictly inside inset polygon
            if is_near and p.area >= 140.0:
                inset = p.buffer(-2.4)
                if not inset.is_empty and inset.area > 16.0:
                    ic = inset.centroid
                    if inset.contains(ic):
                        hw_b = min(6.5, max(2.2, math.sqrt(inset.area) * 0.25))
                        box(bucket, 'Dubai_LmWhiteSteel', (ic.x, y_top, ic.y), (hw_b, 1.85, hw_b * 0.8),
                            yaw=rnd('ry', bid) * math.pi, faces='no_bottom')

            kept_polys.append(p)
            count += 1

        self.building_polys = kept_polys
        self.building_union = unary_union(kept_polys).buffer(0) if kept_polys else Polygon()
        self.stats['buildings'] = count
        return count


def box_poly(center_xz, fwd, left, length, width):
    hl, hw = length * 0.5, width * 0.5
    c = np.asarray(center_xz, float)
    return Polygon([
        c + fwd * hl + left * hw,
        c - fwd * hl + left * hw,
        c - fwd * hl - left * hw,
        c + fwd * hl - left * hw,
    ])
