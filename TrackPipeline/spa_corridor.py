#!/usr/bin/env python3
"""Spa-Francorchamps Circuit step 3: free corridor raycast beside racing line.

Casts 30 m left/right rays against buildings and retaining walls
(skipping elevated bridges layer >= 1 and culverts/tunnels layer <= -1).
Writes SourceData/SpaCircuit/build/corridor.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spa_geo import BUILD, load_osm, projection_for, write_json  # noqa: E402

RAY = 30.0
SKIP_CORRIDOR_IDS = {
    1509741660,  # Trackside overpass/bridge structure at s=496
    1512462820,  # Track's own downhill retaining wall (La Source -> Eau Rouge)
    126871646,   # Concrete barrier along support pit lane
}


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

    obstacles = []
    kinds = []
    track_poly = LineString(pts).buffer(8.5)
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
        kind = None
        if 'building' in t and t.get('building') not in ('roof', 'bridge') and not (str(layer).isdigit() and int(layer) >= 1):
            if len(nd) >= 4:
                kind = 'building'
        elif t.get('barrier') in ('retaining_wall', 'wall', 'city_wall'):
            # Ignore track's own pit/armco walls immediately alongside centerline
            if LineString(line).distance(LineString(pts)) < 8.5:
                continue
            kind = 'wall'
        if kind is None:
            continue
        geom = LineString(line)
        if kind == 'building':
            try:
                poly = Polygon(line)
                if poly.is_valid and poly.area > 1.0:
                    geom = poly.exterior
            except Exception:
                pass
        obstacles.append(geom)
        kinds.append(kind)

    tree = STRtree(obstacles)
    ss, p, total = resample(pts, 2.0)
    out = []
    for i in range(len(ss)):
        a = p[(i - 2) % len(p)]
        b = p[(i + 2) % len(p)]
        t_vec = (b - a) / max(1e-6, np.linalg.norm(b - a))
        left = np.array([-t_vec[1], t_vec[0]])
        res = {}
        for side, nvec in (('left', left), ('right', -left)):
            ray = LineString([tuple(p[i]), tuple(p[i] + nvec * RAY)])
            best, bk = RAY, ''
            orig = LineString([tuple(p[i]), tuple(p[i] + nvec * 0.01)]).interpolate(0)
            for j in tree.query(ray):
                inter = obstacles[j].intersection(ray)
                if inter.is_empty:
                    continue
                d = inter.distance(orig)
                if d < best:
                    best, bk = d, kinds[j]
            res[side] = (best, bk)
        out.append({
            's': float(ss[i]),
            'x': float(p[i][0]),
            'z': float(p[i][1]),
            'left': res['left'][0],
            'leftKind': res['left'][1],
            'right': res['right'][0],
            'rightKind': res['right'][1],
        })
    write_json(BUILD / 'corridor.json', {'total': total, 'samples': out})
    print(f'wrote corridor.json ({len(out)} samples, min left={min(q["left"] for q in out):.1f}, min right={min(q["right"] for q in out):.1f})')


if __name__ == '__main__':
    main()
