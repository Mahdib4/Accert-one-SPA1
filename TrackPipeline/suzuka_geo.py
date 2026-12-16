"""Shared helpers for the Suzuka Circuit (SuzukaCircuit, Japan) build from public data.

Local east-north-up tangent plane on the WGS84 ellipsoid, origin at the F1 Start/Finish line
on the Main Straight (way 183391665) opposite the Pit Complex & Main Grandstand.
Unity world: x = east, y = up, z = north (metres).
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
SOURCE = PIPELINE_DIR / 'SourceData' / 'SuzukaCircuit'
OSM_DIR = SOURCE / 'osm'
OSM_FAR = SOURCE / 'osm_far'
DEM_NEAR = SOURCE / 'dem_terrarium'
DEM_FAR = SOURCE / 'dem_terrarium_far'
BUILD = SOURCE / 'build'

CIRCUIT_RELATION = 284570
PIT_WAY = 120917578
WEST_PIT_WAY = 411295350
PIT_WAYS = (PIT_WAY,)
OVERPASS_WAY = 175231434
UNDERPASS_WAY = 183391655
FERRIS_WHEEL_WAY = 184107083

# F1 Start/Finish anchor on Main Straight (way 183391665)
ORIGIN_LAT = 34.8434000
ORIGIN_LON = 136.5400500
ELEV_OFFSET = 10.0  # Shift Suzuka ASL (15.1..61.6 m) down by 10 m -> world Y 5.1..51.6 m (zero floor clipping!)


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
