"""Shared helpers for the Dubai Circuit (Abu Dhabi / Yas Marina GP) build from public data.

Local east-north-up tangent plane on the WGS84 ellipsoid, origin at the Start/Finish line on the main straight
opposite Main Grandstand & Pit Building. Unity world: x = east, y = up, z = north (metres).
Sea level sits at y = 0.
"""
import json
import sys
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
RESOURCES_CORE = PIPELINE_DIR / 'Resources' / 'tools' / 'core'
if str(RESOURCES_CORE) not in sys.path:
    sys.path.insert(0, str(RESOURCES_CORE))

from monaco_geo_oct10 import Projection, write_json  # noqa: E402

UNITY_PROJECT = PIPELINE_DIR.parent
SOURCE = PIPELINE_DIR / 'SourceData' / 'DubaiCircuit'
OSM_DIR = SOURCE / 'osm'
OSM_FAR = SOURCE / 'osm_far'
DEM_NEAR = SOURCE / 'dem_terrarium'
DEM_FAR = SOURCE / 'dem_terrarium_far'
BUILD = SOURCE / 'build'

CIRCUIT_RELATION = 19882715
PIT_WAYS = (176695254, 176695255, 176695253)
HOTEL_RELATION = 2541470
MARINA_RELATION = 2535742

# Exact Start/Finish line anchor on Yas Marina Main Straight (node 1988427695 + 35 m East-Northeast along straight)
ORIGIN_LAT = 24.4699850
ORIGIN_LON = 54.6055750
DATUM_LIFT = 2.0  # Raise reclaimed Yas Island ground cleanly above Arabian Gulf sea level y = 0


def load_osm(*names):
    """Merge OSM JSON files: returns (nodes {id: (lat, lon, tags)}, ways {id: way}, relations {id: rel})."""
    nodes, ways, rels = {}, {}, {}
    for name in names:
        p = OSM_DIR / name
        if not p.exists():
            continue
        for e in json.loads(p.read_text(encoding='utf-8'))['elements']:
            if e['type'] == 'node':
                old = nodes.get(e['id'])
                tags = e.get('tags') or (old[2] if old else {})
                nodes[e['id']] = (e['lat'], e['lon'], tags)
            elif e['type'] == 'way':
                ways[e['id']] = e
            elif e['type'] == 'relation':
                rels[e['id']] = e
    return nodes, ways, rels


def projection_for(nodes=None):
    return Projection(ORIGIN_LAT, ORIGIN_LON)
