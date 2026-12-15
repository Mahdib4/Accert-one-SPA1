#!/usr/bin/env python3
"""Dubai Circuit step 1: chain OSM relation 19882715 and pit lane ways 176695254/255/253 into clean 2D centrelines.

Writes SourceData/DubaiCircuit/build/centreline_osm.json and pit_osm.json.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dubai_geo import (  # noqa: E402
    BUILD,
    CIRCUIT_RELATION,
    PIT_WAYS,
    load_osm,
    projection_for,
    write_json,
)


def chain_circuit(nodes, ways, rel):
    loop = []
    way_of_seg = []
    for m in rel['members']:
        if m['type'] != 'way':
            continue
        wid = m['ref']
        nd = list(ways[wid]['nodes'])
        if loop:
            if loop[-1] == nd[0]:
                add = nd[1:]
            elif loop[-1] == nd[-1]:
                add = nd[-2::-1]
            else:
                add = nd
            for n in add:
                loop.append(n)
                way_of_seg.append(wid)
        else:
            loop.extend(nd)
            way_of_seg.extend([wid] * len(nd))
    if loop and loop[0] == loop[-1]:
        loop.pop()
        way_of_seg.pop()
    return loop, way_of_seg


def chain_pit(nodes, ways):
    # Pit lane order: 176695254 (pit straight) -> 176695255 (tunnel under T1) -> 176695253 (exit climb to T3)
    pts = []
    for wid in PIT_WAYS:
        w = ways[wid]
        t = w.get('tags', {})
        is_tunnel = t.get('tunnel') == 'yes' or str(t.get('layer', '0')).startswith('-')
        nd = list(w['nodes'])
        if pts and pts[-1]['id'] == nd[-1]:
            nd = nd[::-1]
        for idx, n in enumerate(nd):
            if pts and idx == 0 and pts[-1]['id'] == n:
                continue
            lat, lon, _ = nodes[n]
            pts.append({'id': n, 'lat': lat, 'lon': lon, 'way': wid, 'tunnel': is_tunnel})
    return pts


def main():
    nodes, ways, rels = load_osm('circuit_relation.json', 'pit_ways.json')
    proj = projection_for(nodes)
    rel = rels[CIRCUIT_RELATION]
    loop, way_of_seg = chain_circuit(nodes, ways, rel)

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

    # Ensure counter-clockwise orientation (positive signed area in ENU)
    xs = [p['x'] for p in raw_pts]
    zs = [p['z'] for p in raw_pts]
    area2 = sum(xs[i] * zs[(i + 1) % len(xs)] - xs[(i + 1) % len(xs)] * zs[i] for i in range(len(xs)))
    if area2 < 0:
        raw_pts = raw_pts[::-1]
        area2 = -area2

    # Find exact projection of origin (0, 0) onto main straight segments to insert Start/Finish anchor at s=0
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
    # Deduplicate consecutive near-identical vertices (< 0.2 m)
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

    pit_pts = chain_pit(nodes, ways)
    for p in pit_pts:
        p['x'], p['z'] = proj.en(p['lat'], p['lon'])

    BUILD.mkdir(parents=True, exist_ok=True)
    write_json(BUILD / 'centreline_osm.json', {
        'relation': CIRCUIT_RELATION,
        'length2d': s_acc,
        'originSnapMeters': best_d,
        'area2': area2,
        'points': clean,
    })
    write_json(BUILD / 'pit_osm.json', {'ways': list(PIT_WAYS), 'points': pit_pts})
    print(f'wrote centreline_osm.json: {len(clean)} pts, L={s_acc:.1f} m, CCW={area2 > 0}, originSnap={best_d:.2f} m')
    print(f'wrote pit_osm.json: {len(pit_pts)} pts')


if __name__ == '__main__':
    main()
