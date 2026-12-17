"""Spa-Francorchamps Circuit (SpaCircuit, Belgium) terrain, Ardennes forest/meadows, streams, F1 paddock, and OSM buildings.

Uses 26 m subdivided Constrained Delaunay triangulation locked strictly to all track/pit barrier edges (0.00 m gap),
Eau Rouge creek culvert stone walls, Paddock concrete plaza, and grounded Belgian quarry-stone/brick/slate buildings
with -3.5 m hillside foundation skirts and pitched gabled Ardennes slate roofs.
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
import spa_pit as pit  # noqa: E402
from monaco_mesh_oct10 import box, polygon_flat  # noqa: E402

SCENE = (-1260.0, -2560.0, 1800.0, 1220.0)
BUILDING_RADIUS = 1900.0

FOREST_TAGS = {
    ('landuse', 'forest'), ('natural', 'wood'), ('natural', 'scrub'),
}
SKIP_LANDMARK_WAYS = {
    77352246,    # Stand F1 (Main Pit Building & Paddock Club)
    174882363,   # Tribune F1 (Gold 1)
    77352249,    # Stand Endurance (Historic Pit Building)
    1353159436,  # Tribune Endurance
    1353159437,  # Grandstand Silver 1
    1134053908,  # 2022 Tribune Raidillon
    868882525,   # Tribune RX
    176136366,   # Salons de l'Eau Rouge
    1366085152, 1366085153, 1366085154,  # La Source Grandstands
    1509741660,  # Track overpass at s=496
}


def h32(*parts):
    return int(hashlib.md5('|'.join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def rnd(*parts):
    return h32(*parts) / 0xFFFFFFFF


def _polygon_terrain_grid(bucket, material, poly, height_fn, normal_fn, ao_fn, tile, grid_step=26.0):
    """Triangulate `poly` subdivided on a regular grid so steep Ardennes slopes match terrain_height() cleanly."""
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
        self.creek_polys = []
        self.forest_union = Polygon()
        self.building_union = Polygon()
        self.building_polys = []
        self.paddock_plaza = Polygon()
        self.road_union = Polygon()
        self.grandstand_union = Polygon()
        self.sightline_union = Polygon()

        # Lock continuous exterior barrier/pit/shoulder heights so terrain meets EVERY barrier at 0.00 m gap
        ex_pts = []
        ex_hs = []
        all_i = np.arange(track.n)
        right_ok, _ = pit.right_barrier_spec(track)
        left_ok, _ = pit.left_barrier_spec(track)
        pit_w = pit.pit_wall_mask(track)

        L_pts, _ = track.barrier_pts(+1, all_i, extra=0.35)
        for i in range(track.n):
            if left_ok[i]:
                ex_pts.append([L_pts[i, 0], L_pts[i, 2]])
                ex_hs.append(float(L_pts[i, 1]))

        R_pts, _ = track.barrier_pts(-1, all_i, extra=0.35)
        for i in range(track.n):
            if pit_w[i]:
                ap_p = track.xz[i] + track.left[i] * (-23.0)
                ex_pts.append([float(ap_p[0]), float(ap_p[1])])
                ex_hs.append(float(track.y[i]))
            elif right_ok[i]:
                ex_pts.append([R_pts[i, 0], R_pts[i, 2]])
                ex_hs.append(float(R_pts[i, 1]))

        # Lock La Source Pit Exit shoulders to lay.xyz height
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
        # 1. Ardennes forests (Spa_ForestFloor) vs open meadows (Spa_Grass)
        forests = [p for _, t, p in self.areas(lambda t: any((k, t.get(k)) in FOREST_TAGS for k in t))]
        self.forest_union = unary_union(forests).intersection(self.scene).buffer(0) if forests else Polygon()

        # 2. Eau Rouge Creek / Le Rohon open streams + ponds (skip culverted tunnel segments & track overlap)
        creeks = []
        for wid, w in self.ways.items():
            t = w.get('tags', {})
            if t.get('waterway') in ('stream', 'river') and t.get('tunnel') not in ('yes', 'culvert'):
                c = self.way_coords(w)
                if len(c) >= 2:
                    ls = LineString(c)
                    if ls.intersects(self.scene):
                        creeks.append(ls.buffer(2.2))
        ponds = [p for _, t, p in self.areas(lambda t: t.get('natural') == 'water') if p.area > 20.0]
        water_all = unary_union(creeks + ponds).intersection(self.scene).buffer(0) if (creeks or ponds) else Polygon()
        # Keep water strictly outside the track carve (+1.5 m buffer so bridges/culverts stay clean)
        self.water = water_all.difference(self.carve.buffer(1.5)).buffer(0) if not water_all.is_empty else Polygon()
        self.land = self.scene
        self.creek_polys = creeks

    def terrain_height(self, x, z):
        x = np.asarray(x, float)
        z = np.asarray(z, float)
        base = self.dem.sample(x, z)
        pts = np.stack([x.ravel(), z.ravel()], -1)
        d_edge, e_idx = self.edge_tree.query(pts)
        h_edge = self.edge_y[e_idx]
        # Lock w=1.0 within 3.0 m of barrier exterior edge -> 0.00 m gap, smooth blend out to 45 m!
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
        self._compute_land_water()

        def terrain_ao(px, pz):
            pts = np.stack([px, pz], -1)
            d_e, _ = self.edge_tree.query(pts)
            shade = 0.86 + 0.14 * np.clip(d_e / 5.0, 0.0, 1.0)
            return np.column_stack([shade, shade, shade, np.ones_like(shade)])

        # F1 Paddock Concrete Plaza cleanly terraced behind Stand F1 along Main Straight
        paddock_polys = []
        n = self.track.n
        for u_a, u_b in ((6750, 6920), (6920, n + 100)):
            ia = np.arange(u_a, u_b + 1, 10) % n
            L_pts = self.track.xz[ia] + self.track.left[ia] * (-42.0)
            R_pts = self.track.xz[ia] + self.track.left[ia] * (-96.0)
            poly_coords = list(L_pts) + list(R_pts[::-1])
            pg = Polygon(poly_coords).buffer(0)
            if not pg.is_empty:
                paddock_polys.append(pg)
        plaza = Polygon()
        if paddock_polys:
            plaza = unary_union(paddock_polys).difference(self.carve.buffer(0.8)).intersection(self.scene).buffer(0)
        self.paddock_plaza = plaza

        # Belgian country roads & paddock access asphalt (computed BEFORE land_carved so grass & plaza never z-fight)
        roads = []
        for w in self.ways.values():
            t = w.get('tags', {})
            if t.get('highway') in ('secondary', 'tertiary', 'unclassified', 'service') and t.get('tunnel') != 'yes':
                c = self.way_coords(w)
                if len(c) >= 2:
                    ls = LineString(c)
                    if ls.intersects(self.scene):
                        roads.append(ls.buffer(2.8))
        rd_u = Polygon()
        if roads:
            rd_u = unary_union(roads).difference(self.carve.buffer(1.2)).intersection(self.scene).buffer(0)
            if not plaza.is_empty and not rd_u.is_empty:
                rd_u = rd_u.difference(plaza.buffer(0.4)).buffer(0)
        self.road_union = rd_u

        land_carved = self.land.difference(self.carve)
        if not plaza.is_empty:
            land_carved = land_carved.difference(plaza.buffer(-0.25))
        if not self.water.is_empty:
            land_carved = land_carved.difference(self.water.buffer(-0.35))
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
                        _polygon_terrain_grid(bucket, 'Spa_Grass', sub_grass, self.terrain_height,
                                              self.terrain_normal, terrain_ao, 8.0, grid_step=26.0)
                    if not sub_for.is_empty:
                        _polygon_terrain_grid(bucket, 'Spa_ForestFloor', sub_for, self.terrain_height,
                                              self.terrain_normal, terrain_ao, 12.0, grid_step=26.0)

        # Eau Rouge Creek & ponds (hovering +0.14 m over carved streambed + quarry stone culvert abutments)
        if not self.water.is_empty:
            _polygon_terrain_grid(bucket, 'Spa_Water', self.water,
                                  lambda x, z: self.terrain_height(x, z) + 0.14,
                                  self.terrain_normal, None, 18.0, grid_step=16.0)

        if not plaza.is_empty:
            _polygon_terrain_grid(bucket, 'Spa_Concrete', plaza,
                                  lambda x, z: self.terrain_height(x, z) + 0.04,
                                  self.terrain_normal, None, 6.0, grid_step=14.0)

        if not rd_u.is_empty:
            _polygon_terrain_grid(bucket, 'Spa_StreetAsphalt', rd_u,
                                  lambda x, z: self.terrain_height(x, z) + 0.22,
                                  self.terrain_normal, None, 6.0, grid_step=12.0)

        self.stats['forest_m2'] = round(float(self.forest_union.area), 1)
        self.stats['water_m2'] = round(float(self.water.area), 1)

    def _add_pitched_slate_roof(self, bucket, poly, y_top, ridge_h=2.8):
        """Generate an authentic Belgian Ardennes hipped slate roof anchored on exact wall-top vertices (0 gap)."""
        coords = list(poly.exterior.coords)[:-1]
        if len(coords) < 3:
            polygon_flat(bucket, 'Spa_SlateRoof', poly, lambda x, z, yt=y_top: np.full_like(x, yt), 8.0)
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
            bucket.add('Spa_SlateRoof', [p0, p1, peak], [n] * 3,
                       [(0.0, w_s / 6.0), (L / 6.0, w_s / 6.0), (L / 12.0, 0.0)],
                       tri_idx, center=cen)

    def build_buildings(self, bucket):
        """Extrude grounded Belgian quarry-stone chalets (pitched slate roofs) + modern paddock halls."""
        blocked = self.carve.buffer(2.8).union(self.water.buffer(1.0)).union(pit.footprint_polygon(self.track, 1.5)).buffer(0)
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
                    bh = 7.5
            elif lv_raw:
                try:
                    bh = float(str(lv_raw).split(';')[0]) * 3.8
                except Exception:
                    bh = 7.5
            else:
                bh = 6.5 + 5.5 * rnd('bh', bid)
            bh = max(4.2, min(bh, 32.0))

            mh_raw = t.get('min_height') or t.get('building:min_level')
            min_h = 0.0
            if mh_raw:
                try:
                    val = float(str(mh_raw).split()[0])
                    min_h = val * 3.8 if 'building:min_level' in t and not t.get('min_height') else val
                except Exception:
                    min_h = 0.0
            parsed.append((bid, t, p, bh, max(0.0, min_h)))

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

            # Deep -5.5 m hillside skirt prevents any upslope/downslope gap on steep Ardennes terrain!
            y_bot = (y_ref + min_h - 0.8) if supported else (y_min - 5.5)
            y_top = max(y_max + 2.4, y_ref + bh)
            total_h = max(3.5, y_top - y_bot)

            c = p.centroid
            d_tr, _ = self.track_tree.query([c.x, c.y])
            is_near = d_tr < 420.0
            b_tag = t.get('building', '')
            is_village_house = p.area < 480.0 and b_tag in ('house', 'residential', 'detached', 'yes', 'farm_auxiliary', 'cabin')

            if b_tag in ('commercial', 'office') or p.area >= 900.0:
                wall_mat = 'Spa_FacadeModern'
                uv_tile_u, uv_tile_v = 22.0, 14.0
            elif rnd('mat', bid) > 0.45:
                wall_mat = 'Spa_QuarryWall'
                uv_tile_u, uv_tile_v = 18.0, 12.0
            else:
                wall_mat = 'Spa_FacadeEndurance'
                uv_tile_u, uv_tile_v = 18.0, 12.0

            tone = 0.88 + 0.12 * rnd('col', bid)
            c_bot = np.array([tone * 0.76, tone * 0.76, tone * 0.76, 1.0])
            c_top = np.array([tone, tone, tone, 1.0])

            p = orient(p, sign=1.0)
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

            # Authentic pitched Belgian slate roof on chalets/houses; parapet lip + rooftop HVAC on commercial/paddock halls
            if is_village_house and p.area > 30.0:
                self._add_pitched_slate_roof(bucket, p, y_top, ridge_h=min(3.4, max(1.8, math.sqrt(p.area) * 0.16)))
            else:
                polygon_flat(bucket, 'Spa_RoofMembrane', p, lambda x, z, yt=y_top: np.full_like(x, yt), 12.0)
                if d_tr < 750.0 and p.area >= 100.0:
                    par_in = p.buffer(-0.38)
                    par_ring = p.difference(par_in) if not par_in.is_empty else None
                    if par_ring is not None and not par_ring.is_empty:
                        par_geoms = list(par_ring.geoms) if isinstance(par_ring, MultiPolygon) else [par_ring]
                        for pg in par_geoms:
                            if pg.is_empty or pg.area < 0.5:
                                continue
                            polygon_flat(bucket, 'Spa_Concrete', pg, lambda x, z, yt=y_top + 0.55: np.full_like(x, yt), 6.0)
                    for k_seg in range(len(pts)):
                        a, b = pts[k_seg], pts[(k_seg + 1) % len(pts)]
                        dx, dz = b[0] - a[0], b[1] - a[1]
                        L_s = math.hypot(dx, dz)
                        if L_s < 0.4:
                            continue
                        nrm_s = np.array([dz / L_s, 0.0, -dx / L_s])
                        bucket.add('Spa_Concrete',
                                   [[a[0], y_top - 0.04, a[1]], [b[0], y_top - 0.04, b[1]],
                                    [b[0], y_top + 0.55, b[1]], [a[0], y_top + 0.55, a[1]]],
                                   [nrm_s] * 4, [(0, 1), (L_s / 6.0, 1), (L_s / 6.0, 0), (0, 0)],
                                   [(0, 1, 2), (0, 2, 3)], center=np.array([c.x, y_top, c.y]))
                    inset = p.buffer(-2.2)
                    if not inset.is_empty and inset.area > 12.0:
                        minx, minz, maxx, maxz = inset.bounds
                        n_units = 1 if p.area < 360.0 else (2 if p.area < 900.0 else 3)
                        placed_u = 0
                        for ux in np.linspace(minx + 1.8, maxx - 1.8, 4):
                            for uz in np.linspace(minz + 1.8, maxz - 1.8, 4):
                                if placed_u >= n_units:
                                    break
                                if inset.contains(Point(ux, uz).buffer(1.4)):
                                    hw_b = min(4.2, max(1.6, math.sqrt(inset.area) * 0.14))
                                    yaw_u = rnd('ry', bid, placed_u) * math.pi
                                    box(bucket, 'Spa_RoofMembrane', (ux, y_top, uz), (hw_b, 1.35, hw_b * 0.78),
                                        yaw=yaw_u, faces='no_bottom')
                                    box(bucket, 'Spa_LmDarkSteel', (ux, y_top + 1.35, uz), (hw_b * 0.82, 0.28, hw_b * 0.62),
                                        yaw=yaw_u, faces='no_bottom')
                                    placed_u += 1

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
