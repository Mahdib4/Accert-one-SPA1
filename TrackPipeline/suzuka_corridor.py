#!/usr/bin/env python3
"""Suzuka Circuit step 3: free corridor + real OSM barrier & gravel-trap raycast beside racing line.

Raycasts up to 58 m left/right from the OSM racing line:
  - left/right: nearest grounded building, grandstand, or retaining wall obstacle (caps barriers clear of structures)
  - barLeft/barRight: nearest mapped OSM barrier polyline (wall, fence, guard_rail, tyre barrier)
  - gravLeft/gravRight: outer perimeter of mapped OSM gravel trap polygons (natural=sand) bordering this station
Writes SourceData/SuzukaCircuit/build/corridor.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from suzuka_geo import BUILD, load_osm, projection_for, write_json  # noqa: E402

RAY = 58.0
SKIP_CORRIDOR_IDS = set()


def resample(pts, step):
    p = np.array(pts)
    seg = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    ss = np.arange(0, total, step)
    closed = np.vstack([p, p[:1]])
    x = np.interp(ss, s, closed[:, 0])
    z = np.interp(ss, s, closed[:, 1])
    return ss, np.stack([x, z], -1), total


def _ray_distances(geom, ray, orig):
    inter = geom.intersection(ray)
    if inter.is_empty:
        return []
    if inter.geom_type == 'Point':
        return [inter.distance(orig)]
    if hasattr(inter, 'geoms'):
        return [g.distance(orig) for g in inter.geoms]
    return [inter.distance(orig)]


def main():
    nodes, ways, _ = load_osm('ways.json', 'multipolygons.json', 'circuit_relation.json')
    proj = projection_for(nodes)
    cl = json.loads((BUILD / 'centreline_osm.json').read_text(encoding='utf-8'))
    pts = [(q['x'], q['z']) for q in cl['points']]
    cache = {}

    def xy(n):
        if n not in cache:
            lat, lon, _ = nodes[n]
            cache[n] = proj.en(lat, lon)
        return cache[n]

    obstacles, kinds = [], []
    bar_geoms = []
    grav_geoms = []
    track_ls = LineString(pts)

    for wid, w in ways.items():
        if wid in SKIP_CORRIDOR_IDS:
            continue
        t = w.get('tags', {})
        nd = [n for n in w['nodes'] if n in nodes]
        if len(nd) < 2:
            continue
        layer = t.get('layer', '0')
        if str(layer).lstrip('-').isdigit() and int(layer) <= -1:
            continue
        line = [xy(n) for n in nd]

        # Real mapped gravel trap polygons (natural=sand / surface=gravel)
        if t.get('natural') == 'sand' or t.get('surface') == 'gravel':
            if len(nd) >= 4 and nd[0] == nd[-1]:
                try:
                    poly = Polygon(line).buffer(0)
                    if not poly.is_empty and poly.area > 50.0:
                        grav_geoms.append(poly.exterior)
                except Exception:
                    pass
            continue

        # Real mapped OSM barriers & tyre walls
        if t.get('barrier') in ('wall', 'fence', 'guard_rail', 'retaining_wall') or 'タイヤ' in str(t.get('name', '')):
            bar_geoms.append(LineString(line))

        # Hard structural corridor caps (buildings, all 29 grandstands, major retaining walls >= 8.5 m off track)
        kind = None
        if (t.get('grandstand') == 'yes' or t.get('leisure') == 'bleachers') and len(nd) >= 4:
            kind = 'grandstand'
        elif 'building' in t and t.get('building') not in ('roof', 'bridge') and not (str(layer).isdigit() and int(layer) >= 1):
            if len(nd) >= 4:
                kind = 'building'
        elif t.get('barrier') in ('retaining_wall', 'wall', 'city_wall'):
            if LineString(line).distance(track_ls) < 8.5:
                continue
            kind = 'wall'
        if kind is None:
            continue
        geom = LineString(line)
        if kind in ('building', 'grandstand'):
            try:
                poly = Polygon(line)
                if poly.is_valid and poly.area > 1.0:
                    geom = poly.exterior
            except Exception:
                pass
        obstacles.append(geom)
        kinds.append(kind)

    obs_tree = STRtree(obstacles) if obstacles else None
    bar_tree = STRtree(bar_geoms) if bar_geoms else None
    grav_tree = STRtree(grav_geoms) if grav_geoms else None

    ss, p, total = resample(pts, 2.0)
    out = []
    for i in range(len(ss)):
        a = p[(i - 2) % len(p)]
        b = p[(i + 2) % len(p)]
        t_vec = (b - a) / max(1e-6, np.linalg.norm(b - a))
        left = np.array([-t_vec[1], t_vec[0]])
        res = {}
        bar_res = {}
        grav_res = {}
        for side, nvec in (('left', left), ('right', -left)):
            ray = LineString([tuple(p[i]), tuple(p[i] + nvec * RAY)])
            orig = LineString([tuple(p[i]), tuple(p[i] + nvec * 0.01)]).interpolate(0)

            best, bk = RAY, ''
            if obs_tree is not None:
                for j in obs_tree.query(ray):
                    ds = _ray_distances(obstacles[j], ray, orig)
                    if ds and min(ds) < best:
                        best, bk = min(ds), kinds[j]
            res[side] = (best, bk)

            b_best = 0.0
            if bar_tree is not None:
                for j in bar_tree.query(ray):
                    for d in _ray_distances(bar_geoms[j], ray, orig):
                        if 6.5 <= d <= 52.0 and (b_best == 0.0 or d < b_best):
                            b_best = d
            bar_res[side] = b_best

            g_best = 0.0
            if grav_tree is not None:
                for j in grav_tree.query(ray):
                    ds = _ray_distances(grav_geoms[j], ray, orig)
                    if ds and min(ds) <= 22.0:
                        mx = max(ds)
                        if 8.0 <= mx <= 52.0 and mx > g_best:
                            g_best = mx
            grav_res[side] = g_best

        out.append({
            's': float(ss[i]),
            'x': float(p[i][0]),
            'z': float(p[i][1]),
            'left': res['left'][0],
            'leftKind': res['left'][1],
            'right': res['right'][0],
            'rightKind': res['right'][1],
            'barLeft': bar_res['left'],
            'barRight': bar_res['right'],
            'gravLeft': grav_res['left'],
            'gravRight': grav_res['right'],
        })

    write_json(BUILD / 'corridor.json', {'total': total, 'samples': out})
    print(f'wrote corridor.json ({len(out)} samples, min left={min(q["left"] for q in out):.1f}, '
          f'min right={min(q["right"] for q in out):.1f}, '
          f'barL hits={sum(q["barLeft"]>0 for q in out)}, barR hits={sum(q["barRight"]>0 for q in out)})')


if __name__ == '__main__':
    main()
