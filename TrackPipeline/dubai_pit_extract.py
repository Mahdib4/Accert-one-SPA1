#!/usr/bin/env python3
"""Dubai Circuit pit lane extraction & verification wrapper around pit_lane_extract_nov05.py."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE / 'Resources' / 'tools' / 'core'
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(HERE))
import pit_lane_extract_nov05 as px  # noqa: E402

ROOT = HERE.parent
DOC = HERE / 'SourceData' / 'DubaiCircuit' / 'validation_lanes'
DESIGN_JSON = HERE / 'SourceData' / 'DubaiCircuit' / 'build' / 'pit_design.json'


def seed_initial_pit_json(out_file: Path):
    """Build initial 2 m-resampled pit JSON from pit_design.json for relayout_cli + full-tunnel verification.

    pit_lane_extract_nov05.method_inhouse clips pit exits that cross to the opposite side of the track
    (Yas Marina's Pit Exit Tunnel crosses from right/-1 under Turn 1 to left/+1 at Turn 3), so we
    seed the exact 2 m design path and run unmodified relayout_cli + verify_cli for full probing & sweeps.
    """
    des = json.loads(DESIGN_JSON.read_text(encoding='utf-8'))
    pts = np.array([[q['x'], q['y'], q['z']] for q in des['pit_lane']], dtype=np.float64)
    st = des['stations']
    p_ent_ref = pts[st['entryLineIdx']]
    p_ext_ref = pts[st['exitLineIdx']]

    path = px.resample(pts, px.STEP)
    dist = px.arclength(path)
    e_idx = int(np.argmin(np.linalg.norm(path - p_ent_ref, axis=1)))
    x_idx = int(np.argmin(np.linalg.norm(path - p_ext_ref, axis=1)))

    # Initial 12 boxes at 22 m pitch centred inside [entryDist+30, exitDist-30]
    t2 = px.tangents2(path)
    lft = px.left_of(t2)
    z0, z1 = dist[e_idx] + 32.0, dist[x_idx] - 32.0
    n_boxes = 12
    pitch = 22.0
    span = (n_boxes - 1) * pitch
    start_d = 0.5 * (z0 + z1 - span)
    boxes = []
    for k in range(n_boxes):
        ld = start_d + k * pitch
        px_ = float(np.interp(ld, dist, path[:, 0]))
        py_ = float(np.interp(ld, dist, path[:, 1]))
        pz_ = float(np.interp(ld, dist, path[:, 2]))
        lx = float(np.interp(ld, dist, lft[:, 0]))
        lz = float(np.interp(ld, dist, lft[:, 1]))
        fx = float(np.interp(ld, dist, t2[:, 0]))
        fz = float(np.interp(ld, dist, t2[:, 1]))
        bx = px_ + lx * (-1.0) * 4.2
        bz = pz_ + lz * (-1.0) * 4.2
        yaw = math.degrees(math.atan2(fx, fz)) - 8.0
        boxes.append({
            'lane': round(ld, 2),
            'x': round(bx, 3),
            'y': round(py_, 3),
            'z': round(bz, 3),
            'yaw': round(yaw % 360.0, 2),
        })

    data = {
        'schema': px.SCHEMA,
        'circuit': 'DubaiCircuit',
        'country': 'UAE',
        'mode': 'mesh',
        'source': 'dubai_circuit.glb Dubai_PitLane ribbon with entry road and underground Turn 1 tunnel exit',
        'speedLimitKmh': 80.0,
        'pitLossTargetSeconds': 28.5,
        'garageSide': -1,
        'laneWidth': 11.2,
        'fastLaneWidth': 3.5,
        'path': [{'x': round(float(q[0]), 3), 'y': round(float(q[1]), 3), 'z': round(float(q[2]), 3)} for q in path],
        'entryLineIndex': int(e_idx),
        'exitLineIndex': int(x_idx),
        'approachLeadMeters': 160.0,
        'boxLateral': 4.2,
        'boxYawDegrees': 8.0,
        'queueBackMeters': 6.5,
        'queueSpot': True,
        'crossSlopeWaiver': 0.0,
        'boxes': boxes,
        'openings': [],
        'openingMaterials': [],
        'surfaces': [],
        'generate': {
            'laneSurface': False,
            'pitWall': False,
            'garages': False,
            'lines': True,
            'signs': True,
            'exitLight': True,
        },
        'notes': 'Initial seed from pit_design.json',
    }
    tmp = out_file.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=True) + '\n', encoding='ascii')
    os.replace(tmp, out_file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Assets/Models/Circuits/DubaiCircuit/dubai_circuit.glb')
    ap.add_argument('--out', default='Assets/Resources/ApexFormula/Circuits/Pits')
    ap.add_argument('--verify-only', action='store_true')
    a = ap.parse_args()

    model = (ROOT / a.model).resolve()
    out = (ROOT / a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)

    px.ROOT = ROOT
    px.ASSETS = ROOT / 'Assets'
    px.ROUTES = ROOT / 'Assets' / 'Resources' / 'ApexFormula' / 'Circuits' / 'Routes'
    px.MODELS = model.parent.parent if model.parent.name == 'DubaiCircuit' else model.parent
    rel_glb = model.name if px.MODELS == model.parent else f'{model.parent.name}/{model.name}'

    if 'DubaiCircuit' not in px.ENUM:
        px.ENUM.append('DubaiCircuit')
    if 'DubaiCircuit' not in px.NEW_CIRCUITS:
        px.NEW_CIRCUITS = tuple(px.NEW_CIRCUITS) + ('DubaiCircuit',)

    px.CIRCUITS['DubaiCircuit'] = dict(
        country='UAE',
        glb=rel_glb,
        method='inhouse',
        prefix='Dubai',
        osm=None,
        design=str(DESIGN_JSON.resolve()),
        opening_corridor=1.5,
        keep_design_roads=True,
        pin_fast_lane=True,
        box_lateral=4.2,
        box_laterals=(4.2, 4.5, 4.0),
        box_yaw=8.0,
        limit=80,
        target=28.5,
        src='dubai_circuit.glb Dubai_PitLane ribbon with built entry and underground Turn 1 tunnel exit',
    )
    px.OUT_JSON = out
    px.OUT_DOC = DOC
    px.OUT_DOC2 = DOC

    if not a.verify_only:
        seed_initial_pit_json(out / 'DubaiCircuit.json')
        reports = px.relayout_cli(['DubaiCircuit'], True)
        print(px.write_summary3(reports), flush=True)

    bad = px.verify_cli(['DubaiCircuit'])
    print('verify:', 'FAIL' if bad else 'PASS', flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
