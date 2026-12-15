#!/usr/bin/env python3
"""Spa-Francorchamps Circuit step 1: chain OSM relation 284560 + pit ways into clean 2D centrelines.

Writes SourceData/SpaCircuit/build/centreline_osm.json and pit_osm.json.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spa_geo import (  # noqa: E402
    BUILD,
    CIRCUIT_RELATION,
    PIT_WAY,
    SUPPORT_PIT_WAY,
    load_osm,
    projection_for,
    write_json,
)


def chain_circuit(ways, rel):
    """Chain all non-pit_lane ways of relation 284560 via endpoint matching into a closed loop."""
    rem = [m['ref'] for m in rel['members'] if m['type'] == 'way' and m.get('role', '') != 'pit_lane']
    if not rem:
        raise SystemExit('No track ways found in Spa relation')
    first = rem.pop(0)
    loop = list(ways[first]['nodes'])
    way_of_seg = [first] * len(loop)
    while rem:
        end = loop[-1]
        found = None
        for idx, wid in enumerate(rem):
            nd = ways[wid]['nodes']
            if nd[0] == end:
                add = nd[1:]
                found = idx
                break
            if nd[-1] == end:
                add = nd[-2::-1]
                found = idx
                break
        if found is None:
            raise SystemExit(f'Gap chaining Spa relation at node {end}; remaining={rem}')
        wid = rem.pop(found)
        loop.extend(add)
        way_of_seg.extend([wid] * len(add))
    if loop[0] == loop[-1]:
        loop.pop()
        way_of_seg.pop()
    return loop, way_of_seg


def chain_pit_way(nodes, ways, wid):
    w = ways[wid]
    pts = []
    for n in w['nodes']:
        lat, lon, _ = nodes[n]
        pts.append({'id': n, 'lat': lat, 'lon': lon, 'way': wid, 'tunnel': False})
    return pts


def main():
    nodes, ways, rels = load_osm('circuit_relation.json', 'pit_ways.json')
    proj = projection_for(nodes)
    rel = rels[CIRCUIT_RELATION]
    loop, way_of_seg = chain_circuit(ways, rel)

    raw_pts = []
    for n, wid in zip(loop, way_of_seg):
        lat, lon, _ = nodes[n]
        x, z = proj.en(lat, lon)
        t = ways[wid].get('tags', {})
        raw_pts.append({
            'id': n,
            'lat': lat,
            'lon': lon,
            'x': x,
            'z': z,
            'way': wid,
            'name': t.get('name', ''),
            'bridge': t.get('bridge', 'no') not in ('no', ''),
            'covered': t.get('covered', 'no') not in ('no', ''),
            'layer': int(t.get('layer', '0')) if str(t.get('layer', '0')).lstrip('-').isdigit() else 0,
        })

    # Spa-Francorchamps runs CLOCKWISE: Start/Finish (NW) -> La Source -> Eau Rouge/Raidillon (SE) -> ...
    # In ENU (x east, z north), clockwise has negative signed area2.
    xs = [p['x'] for p in raw_pts]
    zs = [p['z'] for p in raw_pts]
    area2 = sum(xs[i] * zs[(i + 1) % len(xs)] - xs[(i + 1) % len(xs)] * zs[i] for i in range(len(xs)))
    if area2 > 0:
        raw_pts = raw_pts[::-1]
        area2 = -area2

    # Snap exact origin (0, 0) onto main straight as Start/Finish anchor s=0
    best_d = 1e9
    best_idx = 0
    best_proj = (0.0, 0.0)
    n_pts = len(raw_pts)
    for i in range(n_pts):
        a = raw_pts[i]
        b = raw_pts[(i + 1) % n_pts]
        ax, az = a['x'], a['z']
        bx, bz = b['x'], b['z']
        dx, dz = bx - ax, bz - az
        L2 = dx * dx + dz * dz
        if L2 < 1e-6:
            continue
        t = max(0.0, min(1.0, (-ax * dx - az * dz) / L2))
        px, pz = ax + t * dx, az + t * dz
        d = math.hypot(px, pz)
        if d < best_d:
            best_d = d
            best_idx = i
            best_proj = (px, pz)

    start_lat, start_lon = proj.latlon(best_proj[0], best_proj[1])
    start_anchor = {
        'id': 0,
        'lat': start_lat,
        'lon': start_lon,
        'x': best_proj[0],
        'z': best_proj[1],
        'way': raw_pts[best_idx]['way'],
        'name': 'Start/Finish Straight',
        'bridge': False,
        'covered': False,
        'layer': 0,
    }
    ordered = [start_anchor] + raw_pts[best_idx + 1:] + raw_pts[:best_idx + 1]
    clean = [ordered[0]]
    for p in ordered[1:]:
        if math.hypot(p['x'] - clean[-1]['x'], p['z'] - clean[-1]['z']) >= 0.2:
            clean.append(p)
    if math.hypot(clean[0]['x'] - clean[-1]['x'], clean[0]['z'] - clean[-1]['z']) < 0.2:
        clean.pop()

    s_acc = 0.0
    for i, p in enumerate(clean):
        p['s'] = s_acc
        nxt = clean[(i + 1) % len(clean)]
        s_acc += math.hypot(nxt['x'] - p['x'], nxt['z'] - p['z'])

    pit_pts = chain_pit_way(nodes, ways, PIT_WAY)
    for p in pit_pts:
        p['x'], p['z'] = proj.en(p['lat'], p['lon'])

    sup_pts = chain_pit_way(nodes, ways, SUPPORT_PIT_WAY)
    for p in sup_pts:
        p['x'], p['z'] = proj.en(p['lat'], p['lon'])

    BUILD.mkdir(parents=True, exist_ok=True)
    write_json(BUILD / 'centreline_osm.json', {
        'relation': CIRCUIT_RELATION,
        'length2d': s_acc,
        'originSnapMeters': best_d,
        'area2': area2,
        'points': clean,
    })
    write_json(BUILD / 'pit_osm.json', {
        'way': PIT_WAY,
        'points': pit_pts,
        'supportWay': SUPPORT_PIT_WAY,
        'supportPoints': sup_pts,
    })
    print(f'wrote centreline_osm.json: {len(clean)} pts, {s_acc:.1f} m CW, origin snap {best_d:.2f} m, pit {len(pit_pts)} pts')


if __name__ == '__main__':
    main()
