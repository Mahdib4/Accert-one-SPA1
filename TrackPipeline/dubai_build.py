#!/usr/bin/env python3
"""Dubai Circuit (Abu Dhabi / Yas Marina GP) master builder & Unity asset installer.

Usage:
  python dubai_build.py [--install] [--pit-boxes path/to/Pits/DubaiCircuit.json]
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dubai_geo import BUILD, UNITY_PROJECT, load_osm, projection_for, write_json  # noqa: E402
from dubai_materials import MATERIALS  # noqa: E402
from dubai_track import DEM, Track  # noqa: E402
import dubai_trackgeo as trackgeo  # noqa: E402
import dubai_pit as pit  # noqa: E402
from dubai_city import City  # noqa: E402
import dubai_landmarks as lm  # noqa: E402
import dubai_props as dp  # noqa: E402
import dubai_backdrop as bd  # noqa: E402
from monaco_gltf_oct10 import GLB  # noqa: E402
from monaco_mesh_oct10 import Bucket  # noqa: E402

ASSET_DIR = UNITY_PROJECT / 'Assets' / 'Models' / 'Circuits' / 'DubaiCircuit'
ROUTE_PATH = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Circuits' / 'Routes' / 'DubaiCircuit.json'
TEX_DIR = BUILD / 'textures'

POLE_BEHIND_LINE = 6.0
GRID_HALF = 2.3
GENERATOR = 'ApexFormula DubaiCircuit builder (original geometry; OSM ODbL; Terrain Tiles: AWS SRTM)'


class DubaiGLB(GLB):
    def __init__(self):
        super().__init__(generator=GENERATOR)
        # Rename root node from Monaco -> DubaiCircuit
        self.gltf['nodes'][self.root]['name'] = 'DubaiCircuit'


def route_json(track, materials):
    start = (track.length2d - POLE_BEHIND_LINE) % track.length2d
    pts = track.route_points(8.0, start)
    i = int(start) % track.n
    fwd = np.array([track.fwd[i, 0], 0.0, track.fwd[i, 1]])
    roles = {r: sorted(k for k, v in materials.items() if v.get('role') == r)
             for r in ('road', 'ground', 'barrier', 'ignore')}
    apexes = [{'x': a['x'], 'y': a['y'], 'z': a['z']} for a in track.turn_apexes()]
    return {
        'sourceAsset': 'Assets/Models/Circuits/DubaiCircuit/dubai_circuit.glb',
        'routePoints': [{'x': round(float(p[0]), 4), 'y': round(float(p[1]), 4), 'z': round(float(p[2]), 4)} for p in pts],
        'gridPosition': {'x': round(float(pts[0][0]), 4), 'y': round(float(pts[0][1]), 4), 'z': round(float(pts[0][2]), 4)},
        'gridForward': {'x': round(float(fwd[0]), 4), 'y': 0.0, 'z': round(float(fwd[2]), 4)},
        'gridSlotSpacing': 8.0,
        'gridHalfWidth': GRID_HALF,
        'roadNodes': [],
        'groundNodes': [],
        'barrierNodes': [],
        'ignoreNodes': [],
        'roadMaterials': roles['road'],
        'groundMaterials': roles['ground'],
        'barrierMaterials': roles['barrier'],
        'ignoreMaterials': roles['ignore'],
        'turnApexes': apexes,
    }


def atomic_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def add_bucket(glb, group_name, mesh_prefix, bucket):
    grp = glb.group(group_name)
    for tile, parts in bucket.parts():
        m = glb.mesh(f'{mesh_prefix}_{tile}', parts, MATERIALS)
        glb.add(f'{mesh_prefix}_{tile}', m, grp)


def install_files(glb_path, textures, route):
    tex_dst = ASSET_DIR / 'MobileTextures'
    for name in textures:
        atomic_copy(TEX_DIR / name, tex_dst / name)
    atomic_copy(glb_path, ASSET_DIR / 'dubai_circuit.glb')
    write_json(ROUTE_PATH, route)
    print(f'installed {ASSET_DIR / "dubai_circuit.glb"}, {len(textures)} textures, {ROUTE_PATH}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--install', action='store_true')
    ap.add_argument('--pit-boxes', type=str, default='')
    args = ap.parse_args()

    t0 = time.time()
    osm = load_osm('ways.json', 'multipolygons.json', 'landmarks_osm.json', 'circuit_relation.json', 'pit_ways.json')
    proj = projection_for(osm[0])
    dem = DEM()
    track = Track(dem)
    city = City(osm, proj, dem, track)
    boxes = pit.load_boxes(args.pit_boxes) if args.pit_boxes else None

    glb = DubaiGLB()
    stats = {}

    # 1. Track, kerbs, Yas Blue runoff, barriers, fences, banners & pit complex + tunnel
    b_track = Bucket(tile=220.0)
    stats['track'] = trackgeo.build(track, b_track, dem, city=city, boxes=boxes)
    add_bucket(glb, 'Track', 'Track', b_track)
    stats['pit_stations'] = pit.write_design(track)

    # 2. Near terrain, Marina water, quay walls, piers & OSM buildings
    b_terrain = Bucket(tile=350.0)
    city.build_terrain_and_water(b_terrain)
    add_bucket(glb, 'Terrain', 'Terrain', b_terrain)

    b_bld = Bucket(tile=320.0)
    city.build_buildings(b_bld)
    add_bucket(glb, 'Buildings', 'Building', b_bld)

    # 3. 6 Iconic Abu Dhabi Landmarks
    b_lm = Bucket(tile=320.0)
    stats['landmarks'] = lm.build_landmarks(city, track, b_lm, boxes=boxes)
    add_bucket(glb, 'Landmarks', 'Landmark', b_lm)

    # 4. Marina Yachts, Start Gantry, 4 Sponsor Bridges, Floodlights, Brake Boards & Micro-Props
    b_props = Bucket(tile=180.0)
    stats['yachts'] = dp.place_yachts(city, b_props)
    stats['bridges'] = dp.place_gantry_and_bridges(city, track, b_props)
    stats['floodlights'], stats['brake_boards'] = dp.place_floodlights_and_boards(city, track, b_props)
    stats['micro_props'] = dp.place_micro_props(city, track, b_props)
    add_bucket(glb, 'Props', 'Prop', b_props)

    # 5. Palm-lined boulevards & coastal vegetation (Trees_* / Trunks_* 200 m tiles)
    stats['trees'] = dp.place_trees(city, track, glb)

    # 6. 14 km Arabian Gulf & desert backdrop
    b_back, stats['backdrop'] = bd.build_backdrop(city, proj)
    add_bucket(glb, 'Backdrop', 'Backdrop', b_back)

    tris = sum(glb.gltf['accessors'][p['indices']]['count'] // 3
               for m in glb.gltf['meshes'] for p in m['primitives'])
    stats['meshes'] = len(glb.gltf['meshes'])
    stats['materials'] = len(glb.gltf['materials'])
    stats['triangles'] = int(tris)

    BUILD.mkdir(parents=True, exist_ok=True)
    out_glb = BUILD / 'dubai_circuit.glb'
    stats['glb_bytes'] = glb.save(out_glb)
    route = route_json(track, MATERIALS)
    write_json(BUILD / 'DubaiCircuit.route.json', route)

    used = sorted({img['uri'].split('/')[-1] for img in glb.gltf.get('images', [])})
    missing = [u for u in used if not (TEX_DIR / u).exists()]
    stats['textures'] = len(used)
    stats['missing_textures'] = missing
    stats['seconds'] = round(time.time() - t0, 1)
    write_json(BUILD / 'report.json', stats)

    print(f'BUILD COMPLETE in {stats["seconds"]}s | {tris:,} tris | {stats["materials"]} mats | '
          f'{stats["glb_bytes"] / 1e6:.2f} MB | {len(used)} tex | missing={missing}', flush=True)
    if args.install:
        if missing:
            raise SystemExit(f'Missing textures: {missing}')
        install_files(out_glb, used, route)


if __name__ == '__main__':
    main()
