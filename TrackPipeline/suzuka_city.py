"""Suzuka Circuit (SuzukaCircuit, Japan) terrain, Mie hills/forest/meadows, ponds, F1 paddock & Japanese buildings.

Uses 26 m subdivided Constrained Delaunay triangulation locked strictly to all ground-level track/pit barrier edges
(0.00 m gap), with skip_bridge=True on Figure-8 Overpass so terrain flows cleanly underneath at underpass height,
F1 Paddock concrete plaza subtracted from meadows to eliminate z-fighting, Japanese local streets (+0.10 m),
and grounded buildings with -5.5 m hillside foundation skirts and pitched Japanese tile roofs (Suzuka_TileRoof).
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
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
import suzuka_pit as pit  # noqa: E402
from monaco_mesh_oct10 import box, polygon_flat  # noqa: E402

SCENE = (-2500.0, -1550.0, 1200.0, 1650.0)
BUILDING_RADIUS = 1950.0

FOREST_TAGS = {
    ('landuse', 'forest'), ('natural', 'wood'), ('natural', 'scrub'),
}
SKIP_LANDMARK_WAYS = {
    184422099,  # Pit Building
    183394522,  # V2 Main Grandstand
    183394524,  # VIP Grandstand
    184107052,  # V1 Main Grandstand
    184107083,  # Circuit Ferris Wheel
    469636517,  # Suzuka Leader Tower
}


def h32(*parts):
    return int(hashlib.md5('|'.join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def rnd(*parts):
    return h32(*parts) / 0xFFFFFFFF


def _polygon_terrain_grid(bucket, material, poly, height_fn, normal_fn, ao_fn, tile, grid_step=26.0):
    """Triangulate `poly` subdivided on a regular grid so Suzuka slopes match terrain_height() cleanly."""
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

        # Figure-8 critical rule: skip bridge deck from terrain carve so terrain flows continuously
        # underneath the overpass at underpass level!
        self.carve = track.footprint('barrier', 0.35, skip_bridge=True).union(pit.hole_polygon(track)).buffer(0)
        self.full_track_carve = track.footprint('barrier', 0.35, skip_bridge=False).union(pit.hole_polygon(track)).buffer(0)

        self.stats = {}
        self.land = self.scene
        self.water = Polygon()
        self.creek_polys = []
        self.forest_union = Polygon()
        self.building_union = Polygon()
        self.road_union = Polygon()
        self.building_polys = []

        # Lock continuous ground-level exterior barrier/pit/shoulder heights (SKIPPING bridge deck!)
        ex_pts = []
        ex_hs = []
        all_i = np.arange(track.n)
        right_ok, _ = pit.right_barrier_spec(track)
        left_ok, _ = pit.left_barrier_spec(track)
        pit_w = pit.pit_wall_mask(track)

        L_pts, _ = track.barrier_pts(+1, all_i, extra=0.35)
        R_pts, _ = track.barrier_pts(-1, all_i, extra=0.35)
        for i in range(track.n):
            if track.bridge[i]:
                continue
            if left_ok[i]:
                ex_pts.append([L_pts[i, 0], L_pts[i, 2]])
                ex_hs.append(float(L_pts[i, 1]))
            if pit_w[i]:
                ap_p = track.xz[i] + track.left[i] * (-24.3)
                ex_pts.append([float(ap_p[0]), float(ap_p[1])])
                ex_hs.append(float(track.y[i]))
            elif right_ok[i]:
                ex_pts.append([R_pts[i, 0], R_pts[i, 2]])
                ex_hs.append(float(R_pts[i, 1]))

        lay = pit.build_layout(track)
        for k in range(len(lay.xyz)):
            if lay.s_from_ext[k] >= 2.0:
                for sgn in (+1.0, -1.0):
                    p_out = lay.xyz[k, [0, 2]] + lay.left[k] * (sgn * 4.9)
                    ex_pts.append([float(p_out[0]), float(p_out[1])])
                    ex_hs.append(float(lay.xyz[k, 1]))

        self.edge_pts = np.asarray(ex_pts, float)
        self.edge_y = np.asarray(ex_hs, float)
        self.edge_tree = cKDTree(self.edge_pts)
        self.ground_idx = np.where(~track.bridge)[0]
        self.ground_tree = cKDTree(track.xz[self.ground_idx])
        self._compute_land_water()
        self._compute_gravel()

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
        from shapely.ops import polygonize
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
        forests = [p for _, t, p in self.areas(lambda t: any((k, t.get(k)) in FOREST_TAGS for k in t))]
        self.forest_union = unary_union(forests).intersection(self.scene).buffer(0) if forests else Polygon()

        creeks = []
        for wid, w in self.ways.items():
            t = w.get('tags', {})
            if t.get('waterway') in ('stream', 'river', 'canal') and t.get('tunnel') not in ('yes', 'culvert'):
                c = self.way_coords(w)
                if len(c) >= 2:
                    ls = LineString(c)
                    if ls.intersects(self.scene):
                        creeks.append(ls.buffer(2.2))
        ponds = [p for _, t, p in self.areas(lambda t: t.get('natural') == 'water') if p.area > 20.0]
        water_all = unary_union(creeks + ponds).intersection(self.scene).buffer(0) if (creeks or ponds) else Polygon()
        self.water = water_all.difference(self.full_track_carve.buffer(2.0)).buffer(0) if not water_all.is_empty else Polygon()
        self.land = self.scene
        self.creek_polys = creeks

    def _compute_gravel(self):
        # All real mapped OSM gravel traps (natural=sand / surface=gravel) fitted cleanly inside barriers & outside kerbs
        gravel_raw = [p for _, _, p in self.areas(lambda t: t.get('natural') == 'sand' or t.get('surface') == 'gravel')
                      if p.area >= 50.0 and self.track_line.distance(p) <= 65.0]
        gravel_u = Polygon()
        if gravel_raw:
            kerb_excl = self.track.footprint('kerb', 1.4, skip_bridge=False)
            bar_clip = self.track.footprint('barrier', -0.45, skip_bridge=True)
            gravel_u = unary_union(gravel_raw).difference(kerb_excl).intersection(bar_clip)
            if not self.water.is_empty:
                gravel_u = gravel_u.difference(self.water.buffer(0.8))
            gravel_u = gravel_u.intersection(self.scene).buffer(0)
        self.gravel_u = gravel_u

    def terrain_height(self, x, z):
        x = np.asarray(x, float)
        z = np.asarray(z, float)
        base = self.dem.sample(x, z)
        pts = np.stack([x.ravel(), z.ravel()], -1)
        d_edge, e_idx = self.edge_tree.query(pts)
        h_edge = self.edge_y[e_idx]
        # Lock w=1.0 within 3.0 m of ground-level barrier exterior edge -> 0.00 m gap, smooth blend out to 45 m
        w = np.clip((45.0 - d_edge) / 42.0, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        h = base.ravel() * (1.0 - w) + h_edge * w
        return np.maximum(h.reshape(x.shape), 2.0)

    def terrain_normal(self, x, z):
        eps = 1.4
        hx = (self.terrain_height(x + eps, z) - self.terrain_height(x - eps, z)) / (2.0 * eps)
        hz = (self.terrain_height(x, z + eps) - self.terrain_height(x, z - eps)) / (2.0 * eps)
        n = np.stack([-hx, np.ones_like(hx), -hz], -1)
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)

    def ground_at_polygon(self, poly, step=16.0):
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
        def terrain_ao(px, pz):
            pts = np.stack([px, pz], -1)
            d_e, _ = self.edge_tree.query(pts)
            shade = 0.87 + 0.13 * np.clip(d_e / 5.0, 0.0, 1.0)
            return np.column_stack([shade, shade, shade, np.ones_like(shade)])

        # Compact F1 Paddock Concrete Plaza strictly behind Suzuka Pit Building (-24..-74 m, away from ponds)
        paddock_polys = []
        n = self.track.n
        for u_a, u_b in ((5450, n), (n, n + 120)):
            ia = np.arange(u_a, u_b + 1, 10) % n
            L_pts = self.track.xz[ia] + self.track.left[ia] * (-24.2)
            R_pts = self.track.xz[ia] + self.track.left[ia] * (-74.0)
            pg = Polygon(list(L_pts) + list(R_pts[::-1])).buffer(0)
            if not pg.is_empty:
                paddock_polys.append(pg)
        plaza = Polygon()
        if paddock_polys:
            excl_p = self.full_track_carve.buffer(1.4)
            if not self.water.is_empty:
                excl_p = excl_p.union(self.water.buffer(6.0))
            plaza = unary_union(paddock_polys).difference(excl_p).intersection(self.scene).buffer(0)
        self.paddock_plaza = plaza

        gravel_u = self.gravel_u

        def gravel_height(x, z):
            x_a, z_a = np.asarray(x, float), np.asarray(z, float)
            pts = np.stack([x_a.ravel(), z_a.ravel()], -1)
            _, gi = self.ground_tree.query(pts)
            idx = self.ground_idx[gi]
            vec = pts - self.track.xz[idx]
            s_proj = np.sum(vec * self.track.fwd[idx], axis=1)
            step_s = np.where(s_proj >= 0.0, 1, -1)
            idx2 = (idx + step_s) % self.track.n
            idx2 = np.where(self.track.bridge[idx2], idx, idx2)
            t = np.clip(np.abs(s_proj), 0.0, 1.0)
            y_c = self.track.y[idx] * (1.0 - t) + self.track.y[idx2] * t
            bank_c = self.track.bank[idx] * (1.0 - t) + self.track.bank[idx2] * t
            lat = np.sum(vec * self.track.left[idx], axis=1)
            ys = y_c - lat * np.sin(bank_c) + 0.032
            return ys.reshape(x_a.shape)

        # Subtract plaza (-0.25 m), water (-0.35 m), gravel, and track carve before grass/forest triangulation -> ZERO z-fighting!
        land_carved = self.land.difference(self.carve)
        if not plaza.is_empty:
            land_carved = land_carved.difference(plaza.buffer(-0.25))
        if not self.water.is_empty:
            land_carved = land_carved.difference(self.water.buffer(-0.35))
        if not gravel_u.is_empty:
            land_carved = land_carved.difference(gravel_u.buffer(-0.15))
        land_carved = land_carved.buffer(0)
        if not land_carved.is_empty:
            step_tile = 260.0
            xmin, zmin, xmax, zmax = SCENE
            for x0 in np.arange(xmin, xmax, step_tile):
                for z0 in np.arange(zmin, zmax, step_tile):
                    cell = sbox(x0, z0, min(x0 + step_tile, xmax), min(z0 + step_tile, zmax))
                    sub = land_carved.intersection(cell).buffer(0)
                    if sub.is_empty or sub.area < 1.0:
                        continue
                    sub_for = sub.intersection(self.forest_union).buffer(0) if not self.forest_union.is_empty else Polygon()
                    sub_grass = sub.difference(sub_for).buffer(0) if not sub_for.is_empty else sub
                    if not sub_grass.is_empty:
                        _polygon_terrain_grid(bucket, 'Suzuka_Grass', sub_grass, self.terrain_height,
                                              self.terrain_normal, terrain_ao, 8.0, grid_step=26.0)
                    if not sub_for.is_empty:
                        _polygon_terrain_grid(bucket, 'Suzuka_ForestFloor', sub_for, self.terrain_height,
                                              self.terrain_normal, terrain_ao, 12.0, grid_step=26.0)

        if not self.water.is_empty:
            _polygon_terrain_grid(bucket, 'Suzuka_Water', self.water,
                                  lambda x, z: self.terrain_height(x, z) + 0.14,
                                  self.terrain_normal, None, 18.0, grid_step=16.0)

        if not plaza.is_empty:
            _polygon_terrain_grid(bucket, 'Suzuka_Concrete', plaza,
                                  lambda x, z: self.terrain_height(x, z) + 0.03,
                                  self.terrain_normal, None, 6.0, grid_step=14.0)

        if not gravel_u.is_empty:
            _polygon_terrain_grid(bucket, 'Suzuka_Gravel', gravel_u,
                                  gravel_height,
                                  lambda x, z: np.broadcast_to(np.array([0.0, 1.0, 0.0]), (len(x), 3)),
                                  None, 6.0, grid_step=10.0)

        # Japanese service roads & Mie local streets (kept outside track carve INCLUDING bridge & plaza)
        roads = []
        for w in self.ways.values():
            t = w.get('tags', {})
            if t.get('highway') in ('secondary', 'tertiary', 'unclassified', 'residential', 'service') and t.get('tunnel') != 'yes':
                if t.get('highway') == 'raceway':
                    continue
                c = self.way_coords(w)
                if len(c) >= 2:
                    ls = LineString(c)
                    if ls.intersects(self.scene):
                        roads.append(ls.buffer(2.6))
        if roads:
            excl = self.full_track_carve.buffer(1.5)
            if not plaza.is_empty:
                excl = excl.union(plaza.buffer(0.5))
            rd_u = unary_union(roads).difference(excl).intersection(self.scene).buffer(0)
            if not rd_u.is_empty:
                self.road_union = rd_u
                _polygon_terrain_grid(bucket, 'Suzuka_StreetAsphalt', rd_u,
                                      lambda x, z: self.terrain_height(x, z) + 0.10,
                                      self.terrain_normal, None, 6.0, grid_step=14.0)

        self.stats['forest_m2'] = round(float(self.forest_union.area), 1)
        self.stats['water_m2'] = round(float(self.water.area), 1)

    def _add_hipped_tile_roof(self, bucket, poly, y_top, ridge_h=2.6):
        """Generate grounded Japanese hipped tile roof anchored directly on wall-top vertices (0 gap)."""
        coords = list(poly.exterior.coords)[:-1]
        if len(coords) < 3:
            polygon_flat(bucket, 'Suzuka_TileRoof', poly, lambda x, z, yt=y_top: np.full_like(x, yt), 8.0)
            return
        pts = np.array(coords, float)
        c2 = np.array([poly.centroid.x, poly.centroid.y], float)
        if not poly.contains(poly.centroid):
            c2 = np.array([poly.representative_point().x, poly.representative_point().y], float)
        y_r = y_top + ridge_h
        peak = np.array([c2[0], y_r, c2[1]])
        cen = peak.copy()
        for k in range(len(pts)):
            a, b = pts[k], pts[(k + 1) % len(pts)]
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            if L < 0.2:
                continue
            p0 = np.array([a[0], y_top, a[1]])
            p1 = np.array([b[0], y_top, b[1]])
            n = np.cross(p1 - p0, peak - p0)
            flip = n[1] < 0
            if flip:
                n = -n
            n /= max(float(np.linalg.norm(n)), 1e-6)
            w_s = float(np.linalg.norm(peak[[0, 2]] - 0.5 * (a + b)))
            tri_idx = [(0, 2, 1)] if flip else [(0, 1, 2)]
            bucket.add('Suzuka_TileRoof', [p0, p1, peak], [n] * 3,
                       [(0.0, w_s / 6.0), (L / 6.0, w_s / 6.0), (L / 12.0, 0.0)],
                       tri_idx, center=cen)

    def build_buildings(self, bucket):
        """Extrude grounded Japanese buildings with -5.5 m hillside skirts & hipped tile / membrane roofs."""
        blocked = (self.full_track_carve.buffer(3.0)
                   .union(self.carve.buffer(3.0))
                   .union(self.water.buffer(1.0))
                   .union(pit.footprint_polygon(self.track, 2.0))
                   .buffer(0))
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
            if t.get('leisure') == 'bleachers' or t.get('grandstand') == 'yes':
                continue
            p = self.way_polygon(w)
            if p is not None and 18.0 < p.area < 45000.0:
                items.append((wid, t, p))

        parsed = []
        for bid, t, p in items:
            c = p.centroid
            if math.hypot(c.x, c.y) > BUILDING_RADIUS or not self.scene.contains(p):
                continue
            if blocked.intersects(p):
                continue
            try:
                bh = float(str(t.get('height', '')).replace('m', '').strip())
            except Exception:
                bh = 0.0
            if bh <= 0.0:
                try:
                    lvl = float(t.get('building:levels', 0))
                    bh = lvl * 3.4 if lvl > 0 else 0.0
                except Exception:
                    bh = 0.0
            if bh <= 0.0:
                bh = 7.0 + 3.5 * rnd('h', bid)
                if t.get('building') in ('hotel', 'commercial') or p.area >= 900.0:
                    bh = max(bh, 12.0)
            try:
                min_h = float(str(t.get('min_height', '')).replace('m', '').strip())
            except Exception:
                min_h = 0.0
            parsed.append((bid, t, p, bh, min_h))

        polys_all = [it[2] for it in parsed]
        top_all = [it[3] for it in parsed]
        tree_p = STRtree(polys_all) if polys_all else None

        count = 0
        kept_polys = []
        for idx_it, (bid, t, p, bh, min_h) in enumerate(parsed):
            y_min, y_max = self.ground_at_polygon(p, step=14.0)
            y_ref = 0.5 * (y_min + y_max)
            supported = False
            if min_h > 1.5 and tree_p is not None:
                for j in tree_p.query(p):
                    j = int(j)
                    if j != idx_it and top_all[j] >= min_h - 1.2 and polys_all[j].contains(p.buffer(-0.2)):
                        supported = True
                        break

            y_bot = (y_ref + min_h - 0.8) if supported else (y_min - 5.5)
            y_top = max(y_max + 2.4, y_ref + bh)
            total_h = max(3.5, y_top - y_bot)

            c = p.centroid
            d_tr, _ = self.track_tree.query([c.x, c.y])
            is_near = d_tr < 420.0
            b_tag = t.get('building', '')
            is_house = p.area < 480.0 and b_tag in ('house', 'residential', 'detached', 'yes', 'apartments', 'cabin')

            if b_tag in ('commercial', 'office', 'hotel') or p.area >= 850.0:
                wall_mat = 'Suzuka_FacadeModern'
                uv_tile_u, uv_tile_v = 22.0, 14.0
            elif rnd('mat', bid) > 0.45:
                wall_mat = 'Suzuka_FacadePanel'
                uv_tile_u, uv_tile_v = 18.0, 12.0
            else:
                wall_mat = 'Suzuka_FacadeTrim'
                uv_tile_u, uv_tile_v = 18.0, 12.0

            tone = 0.88 + 0.12 * rnd('col', bid)
            c_bot = np.array([tone * 0.78, tone * 0.78, tone * 0.78, 1.0])
            c_top = np.array([tone, tone, tone, 1.0])

            p = orient(p, sign=1.0)
            coords = list(p.exterior.coords)[:-1]
            pts = np.array(coords)
            u_acc = 0.0
            w_pos, w_nrm, w_uv, w_idx, w_col = [], [], [], [], []
            for k in range(len(pts)):
                a, b = pts[k], pts[(k + 1) % len(pts)]
                dx, dz = b[0] - a[0], b[1] - a[1]
                L = math.hypot(dx, dz)
                if L < 0.2:
                    continue
                # Polygon is oriented CCW in 2D (x, z), so +90 deg right-hand [dz, -dx] is guaranteed outward even on concave L/U shapes
                nrm = np.array([dz / L, 0.0, -dx / L])
                base = len(w_pos)
                w_pos.extend([[a[0], y_bot, a[1]], [b[0], y_bot, b[1]], [b[0], y_top, b[1]], [a[0], y_top, a[1]]])
                w_nrm.extend([nrm] * 4)
                w_col.extend([c_bot, c_bot, c_top, c_top])
                u0, u1 = u_acc / uv_tile_u, (u_acc + L) / uv_tile_u
                v_bot = total_h / uv_tile_v
                w_uv.extend([(u0, v_bot), (u1, v_bot), (u1, 0.0), (u0, 0.0)])
                w_idx.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
                u_acc += L

            if w_pos:
                bucket.add(wall_mat, w_pos, w_nrm, w_uv, w_idx, center=np.array([c.x, y_top, c.y]), col=np.array(w_col))

            if is_house and p.area > 30.0:
                self._add_hipped_tile_roof(bucket, p, y_top, ridge_h=min(3.2, max(1.6, math.sqrt(p.area) * 0.15)))
            else:
                polygon_flat(bucket, 'Suzuka_RoofMembrane', p, lambda x, z, yt=y_top: np.full_like(x, yt), 12.0)
                if not supported and p.area >= 100.0 and d_tr < 750.0:
                    # Perimeter precast concrete parapet lip (+0.55 m) so flat commercial roofs have real thickness
                    par_h = 0.55
                    par_w = 0.36
                    pp_pos, pp_nrm, pp_uv, pp_idx = [], [], [], []
                    u_p = 0.0
                    for k in range(len(pts)):
                        a, b = pts[k], pts[(k + 1) % len(pts)]
                        dx, dz = b[0] - a[0], b[1] - a[1]
                        L = math.hypot(dx, dz)
                        if L < 0.2:
                            continue
                        n_o = np.array([dz / L, 0.0, -dx / L])
                        n_i = -n_o
                        b0 = len(pp_pos)
                        a3, b3 = np.array([a[0], y_top, a[1]]), np.array([b[0], y_top, b[1]])
                        ai, bi = a3 - n_o * par_w, b3 - n_o * par_w
                        up_v = np.array([0.0, par_h, 0.0])
                        # Outer face
                        pp_pos.extend([a3, b3, b3 + up_v, a3 + up_v]); pp_nrm.extend([n_o] * 4)
                        pp_uv.extend([(u_p / 6.0, 0.2), ((u_p + L) / 6.0, 0.2), ((u_p + L) / 6.0, 0.0), (u_p / 6.0, 0.0)])
                        pp_idx.extend([(b0, b0 + 1, b0 + 2), (b0, b0 + 2, b0 + 3)])
                        # Inner face
                        pp_pos.extend([bi, ai, ai + up_v, bi + up_v]); pp_nrm.extend([n_i] * 4)
                        pp_uv.extend([(u_p / 6.0, 0.2), ((u_p + L) / 6.0, 0.2), ((u_p + L) / 6.0, 0.0), (u_p / 6.0, 0.0)])
                        pp_idx.extend([(b0 + 4, b0 + 5, b0 + 6), (b0 + 4, b0 + 6, b0 + 7)])
                        # Top coping
                        pp_pos.extend([a3 + up_v, b3 + up_v, bi + up_v, ai + up_v]); pp_nrm.extend([[0.0, 1.0, 0.0]] * 4)
                        pp_uv.extend([(0.0, 0.0), (L / 6.0, 0.0), (L / 6.0, 0.12), (0.0, 0.12)])
                        pp_idx.extend([(b0 + 8, b0 + 9, b0 + 10), (b0 + 8, b0 + 10, b0 + 11)])
                        u_p += L
                    if pp_pos:
                        bucket.add('Suzuka_Concrete', pp_pos, pp_nrm, pp_uv, pp_idx, center=np.array([c.x, y_top, c.y]))
                if is_near or (p.area >= 180.0 and d_tr < 650.0):
                    inset = p.buffer(-2.4)
                    if not inset.is_empty and inset.area > 16.0:
                        ic = inset.centroid
                        if inset.contains(ic):
                            hw_b = min(6.0, max(2.0, math.sqrt(inset.area) * 0.24))
                            ry_b = rnd('ry', bid) * math.pi
                            box(bucket, 'Suzuka_LmWhiteSteel', (ic.x, y_top, ic.y), (hw_b, 1.65, hw_b * 0.8),
                                yaw=ry_b, faces='no_bottom')
                            box(bucket, 'Suzuka_LmDarkSteel', (ic.x, y_top + 1.65, ic.y), (hw_b * 0.72, 0.42, hw_b * 0.56),
                                yaw=ry_b, faces='no_bottom')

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
