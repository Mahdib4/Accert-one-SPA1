"""Shared helpers for the Spa-Francorchamps Circuit (SpaCircuit, Belgium) build from public data.

Local east-north-up tangent plane on the WGS84 ellipsoid, origin at the F1 Start/Finish line
on the straight between the Bus Stop Chicane and La Source (node 258602622 on way 613486590).
Unity world: x = east, y = up, z = north (metres).
Ardennes elevations (~368..520 m ASL) are shifted by ELEV_OFFSET = 360.0 m so world Y sits cleanly around +8..+160 m.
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
SOURCE = PIPELINE_DIR / 'SourceData' / 'SpaCircuit'
OSM_DIR = SOURCE / 'osm'
OSM_FAR = SOURCE / 'osm_far'
DEM_NEAR = SOURCE / 'dem_terrarium'
DEM_FAR = SOURCE / 'dem_terrarium_far'
BUILD = SOURCE / 'build'

CIRCUIT_RELATION = 284560
PIT_WAY = 323851541
SUPPORT_PIT_WAY = 126807525
PIT_WAYS = (PIT_WAY, SUPPORT_PIT_WAY)

# Exact F1 Start/Finish anchor on main straight (node 258602622 on way 613486590)
ORIGIN_LAT = 50.4440643
ORIGIN_LON = 5.9651626
ELEV_OFFSET = 360.0  # Shift Ardennes ASL (368..520 m) down by 360 m so world Y stays ~+8..+160 m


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
