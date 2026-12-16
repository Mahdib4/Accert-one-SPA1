#!/usr/bin/env python3
"""Suzuka Circuit step 1: chain OSM relation 284570 (excluding pit lane) + pit way into 2D centrelines.

Handles Suzuka's Figure-8 topology strictly via OSM node connectivity and orients racing direction
by checking that Main Straight (way 183391665) travels South-East (+X, -Z) toward Turn 1.
Writes SourceData/SuzukaCircuit/build/centreline_osm.json and pit_osm.json.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from suzuka_geo import (  # noqa: E402
    BUILD,
    CIRCUIT_RELATION,
    OVERPASS_WAY,
    PIT_WAY,
    UNDERPASS_WAY,
    load_osm,
    projection_for,
    write_json,
)

MAIN_STRAIGHT_WAY = 183391665


def chain_circuit(ways, rel):
    """Chain all non-pit_lane ways of relation 284570 via endpoint node matching into a closed loop."""
    rem = [m['ref'] for m in rel['members'] if m['type'] == 'way' and m['ref'] != PIT_WAY and m.get('role', '') != 'pit_lane']
    if not rem:
        raise SystemExit('No track ways found in Suzuka relation')
    # Start from Main Straight if present for clarity
    first = MAIN_STRAIGHT_WAY if MAIN_STRAIGHT_WAY in rem else rem[0]
    rem.remove(first)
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
            raise SystemExit(f'Gap chaining Suzuka relation at node {end}; remaining={rem}')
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
        try:
            w_m = float(str(t.get('width', '')).replace('m', '').strip())
        except Exception:
            w_m = 12.0
        w_m = max(10.0, min(16.0, w_m)) if w_m > 0 else 12.0
        raw_pts.append({
            'id': n,
            'lat': lat,
            'lon': lon,
            'x': x,
            'z': z,
            'way': wid,
            'w': w_m,
            'name': t.get('name:en', '') or t.get('name', ''),
            'bridge': (wid == OVERPASS_WAY) or (t.get('bridge', 'no') not in ('no', '')),
            'covered': (wid == UNDERPASS_WAY) or (t.get('covered', 'no') not in ('no', '')),
            'layer': int(t.get('layer', '0')) if str(t.get('layer', '0')).lstrip('-').isdigit() else 0,
        })

    # Orient strictly in real racing direction: Main Straight travels South-East (dx > 0, dz < 0) toward T1
    ms_pts = [p for p in raw_pts if p['way'] == MAIN_STRAIGHT_WAY]
    if len(ms_pts) >= 2:
        dx_ms = ms_pts[-1]['x'] - ms_pts[0]['x']
        dz_ms = ms_pts[-1]['z'] - ms_pts[0]['z']
        if dx_ms * 0.66 - dz_ms * 0.75 < 0:
            raw_pts = raw_pts[::-1]

    # Snap exact origin (0, 0) onto Main Straight as Start/Finish anchor s=0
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
        'w': raw_pts[best_idx]['w'],
        'name': 'Main Straight',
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

    BUILD.mkdir(parents=True, exist_ok=True)
    write_json(BUILD / 'centreline_osm.json', {
        'relation': CIRCUIT_RELATION,
        'length2d': s_acc,
        'originSnapMeters': best_d,
        'points': clean,
    })
    write_json(BUILD / 'pit_osm.json', {'f1_pit': pit_pts})
    print(f'wrote centreline_osm.json: {len(clean)} pts, {s_acc:.1f} m, origin snap {best_d:.2f} m, pit {len(pit_pts)} pts')


if __name__ == '__main__':
    main()
