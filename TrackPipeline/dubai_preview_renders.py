#!/usr/bin/env python3
"""Render high-resolution QA diagnostic maps, close-ups, elevation/tunnel/banking profiles, and texture sheets."""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dubai_geo import BUILD, UNITY_PROJECT  # noqa: E402
from dubai_track import DEM, Track  # noqa: E402
import dubai_pit as pit  # noqa: E402
from dubai_city import City  # noqa: E402
from dubai_geo import load_osm, projection_for  # noqa: E402

ARTIFACT_DIR = Path(r'C:\Users\mh916\.gemini\antigravity\brain\b9fc6464-c8d0-409d-98f6-426eed44480b')
ROUTE_PATH = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Circuits' / 'Routes' / 'DubaiCircuit.json'
PIT_PATH = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Circuits' / 'Pits' / 'DubaiCircuit.json'
TEX_DIR = UNITY_PROJECT / 'Assets' / 'Models' / 'Circuits' / 'DubaiCircuit' / 'MobileTextures'
LAYERS_DIR = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Graphics' / 'RoadLayers'


def _font(sz=16):
    try:
        return ImageFont.truetype('arialbd.ttf', sz)
    except Exception:
        return ImageFont.load_default()


def render_map_view(track, city, route, pit_data, bounds, size_px, out_path, title='', show_labels=True):
    xmin, zmin, xmax, zmax = bounds
    W, H = size_px
    sx = W / (xmax - xmin)
    sz = H / (zmax - zmin)
    scale = min(sx, sz)
    ox = (W - (xmax - xmin) * scale) * 0.5
    oz = (H - (zmax - zmin) * scale) * 0.5

    def to_px(x, z):
        return (ox + (x - xmin) * scale, H - (oz + (z - zmin) * scale))

    im = Image.new('RGB', (W, H), (218, 198, 162))  # Warm desert sand background
    d = ImageDraw.Draw(im)

    def draw_geom(geom, fill, outline=None):
        if geom is None or geom.is_empty:
            return
        geoms = list(geom.geoms) if hasattr(geom, 'geoms') else [geom]
        for g in geoms:
            if not hasattr(g, 'exterior'):
                continue
            pts = [to_px(x, z) for x, z in g.exterior.coords]
            if len(pts) >= 3:
                d.polygon(pts, fill=fill, outline=outline)
            for intr in g.interiors:
                ipts = [to_px(x, z) for x, z in intr.coords]
                if len(ipts) >= 3:
                    d.polygon(ipts, fill=(218, 198, 162))

    # Water, Green, Buildings
    draw_geom(city.water, (28, 108, 152))
    draw_geom(city.green_union, (94, 146, 82))
    for bp in city.building_polys:
        draw_geom(bp, (150, 146, 142), (110, 108, 106))

    # Grandstands & W Hotel outlines
    for wid, col in [(188731381, (240, 240, 245)), (168411369, (240, 240, 245)),
                     (133907352, (240, 240, 245)), (133907081, (240, 240, 245)),
                     (133907079, (240, 240, 245)), (133907082, (80, 95, 115)),
                     (188466596, (95, 175, 225)), (188852406, (95, 175, 225))]:
        w = city.ways.get(wid)
        if w:
            p = city.way_polygon(w)
            if p:
                draw_geom(p, col, (40, 48, 60))

    # Runoff (Yas Blue) & Road Asphalt
    draw_geom(track.footprint('barrier', 0.0), (18, 146, 194))
    draw_geom(track.footprint('road', 0.0), (48, 50, 56))

    # Pit path (above-ground orange, underground tunnel cyan)
    pp = pit_data['path']
    for k in range(len(pp) - 1):
        a, b = pp[k], pp[k + 1]
        col = (60, 230, 255) if a['y'] < 0.0 else (255, 155, 40)
        d.line([to_px(a['x'], a['z']), to_px(b['x'], b['z'])], fill=col, width=max(2, int(round(4.0 * scale))))
    for b in pit_data['boxes']:
        d.ellipse([to_px(b['x'], b['z'])[0] - 3, to_px(b['x'], b['z'])[1] - 3,
                   to_px(b['x'], b['z'])[0] + 3, to_px(b['x'], b['z'])[1] + 3], fill=(255, 45, 165))

    # Starting grid 20 slots
    p0 = np.array([route['gridPosition']['x'], route['gridPosition']['z']])
    fwd = np.array([route['gridForward']['x'], route['gridForward']['z']])
    right = np.array([fwd[1], -fwd[0]])
    for slot in range(20):
        side = -route['gridHalfWidth'] if (slot % 2 == 0) else route['gridHalfWidth']
        c = p0 - fwd * (slot * route['gridSlotSpacing']) + right * side
        px, py = to_px(c[0], c[1])
        d.rectangle([px - 2, py - 2, px + 2, py + 2], fill=(255, 255, 255))

    # 16 Turn numbers
    if show_labels:
        fnt = _font(max(13, int(W / 90)))
        for idx, ap in enumerate(route['turnApexes']):
            px, py = to_px(ap['x'], ap['z'])
            d.ellipse([px - 10, py - 10, px + 10, py + 10], fill=(235, 40, 48), outline=(255, 255, 255), width=2)
            d.text((px, py), str(idx + 1), fill=(255, 255, 255), anchor='mm', font=fnt)

    if title:
        d.rectangle([0, 0, W, 38], fill=(12, 20, 38))
        d.text((16, 19), title, fill=(240, 244, 250), anchor='lm', font=_font(20))

    im.save(out_path, 'PNG')
    return im


def render_profiles(track, pit_data, out_path):
    W, H = 1400, 900
    im = Image.new('RGB', (W, H), (18, 22, 32))
    d = ImageDraw.Draw(im)
    f_title = _font(20)
    f_lbl = _font(14)

    # Panel 1: Full Lap Elevation Profile
    d.text((30, 18), '1. Full 5.27 km Lap Elevation Profile (m)', fill=(240, 244, 250), font=f_title)
    x0, y0, pw, ph = 60, 55, 1280, 210
    d.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(70, 82, 105), fill=(24, 30, 42))
    ymin, ymax = 2.0, 8.0
    pts = [(x0 + s / track.length2d * pw, y0 + ph - (y - ymin) / (ymax - ymin) * ph)
           for s, y in zip(track.s[::4], track.y[::4])]
    d.line(pts, fill=(56, 196, 244), width=3)
    d.text((x0 + 8, y0 + 8), f'Min={track.y.min():.2f}m  Max={track.y.max():.2f}m', fill=(180, 200, 220), font=f_lbl)

    # Panel 2: Turn 9 Marsa Corner Banking Cross-Section
    d.text((30, 300), '2. Turn 9 Marsa Corner Banking Profile (4.5 deg inward crossfall)', fill=(240, 244, 250), font=f_title)
    x0, y0, pw, ph = 60, 340, 1280, 210
    d.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(70, 82, 105), fill=(24, 30, 42))
    s_t9 = np.arange(3380, 3820, 2)
    b_deg = np.degrees(track.bank[s_t9 % track.n])
    pts_b = [(x0 + (sv - 3380) / 440.0 * pw, y0 + ph - 15 - (bd / 5.5) * (ph - 30)) for sv, bd in zip(s_t9, b_deg)]
    d.line(pts_b, fill=(255, 195, 60), width=3)
    d.text((x0 + 8, y0 + 8), f'Peak Bank = {b_deg.max():.2f} deg (inside edge lower, outside edge higher)', fill=(240, 210, 140), font=f_lbl)

    # Panel 3: Pit Exit Tunnel Longitudinal Profile passing underneath Turn 1
    d.text((30, 585), '3. Pit Lane & Underground Turn 1 Pit Exit Tunnel Profile (y vs Pit Station)', fill=(240, 244, 250), font=f_title)
    x0, y0, pw, ph = 60, 625, 1280, 230
    d.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(70, 82, 105), fill=(24, 30, 42))
    pp = pit_data['path']
    py_min, py_max = -5.5, 6.5
    # Sea level y=0 line
    y_sea = y0 + ph - (0.0 - py_min) / (py_max - py_min) * ph
    d.line([(x0, y_sea), (x0 + pw, y_sea)], fill=(40, 120, 175), width=1)
    d.text((x0 + 8, y_sea - 18), 'Sea level y=0.0m', fill=(80, 170, 230), font=f_lbl)
    # Turn 1 Overpass marker around path dist ~600..650 m
    p_coords = np.array([[q['x'], q['y'], q['z']] for q in pp])
    p_dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p_coords, axis=0), axis=1))])
    pts_p = [(x0 + s / p_dist[-1] * pw, y0 + ph - (y - py_min) / (py_max - py_min) * ph) for s, y in zip(p_dist, p_coords[:, 1])]
    d.line(pts_p, fill=(75, 240, 170), width=3)
    # Mark Turn 1 deck height above tunnel
    from scipy.spatial import cKDTree
    tr_tree = cKDTree(track.xz)
    for k in range(len(p_coords)):
        dist2, tidx = tr_tree.query(p_coords[k, [0, 2]])
        if p_coords[k, 1] < -2.0 and dist2 < 12.0:
            sx_ = x0 + p_dist[k] / p_dist[-1] * pw
            sy_ = y0 + ph - (track.y[tidx] - py_min) / (py_max - py_min) * ph
            d.ellipse([sx_ - 4, sy_ - 4, sx_ + 4, sy_ + 4], fill=(245, 70, 70))
    d.text((x0 + 8, y0 + 8), f'Tunnel floor min={p_coords[:,1].min():.2f}m | Red dots = Turn 1 Track Overpass (+3.9m, 7.6m separation)', fill=(245, 180, 180), font=f_lbl)

    im.save(out_path, 'PNG')


def render_textures_sheet(out_path):
    items = [
        ('Official Trackside Banners (8 rows)', TEX_DIR / 'srgb_dubai_banners.png'),
        ('Sponsor Bridges (4 panels)', TEX_DIR / 'srgb_dubai_bridge_banners.png'),
        ('Abu Dhabi Kerb + Yas Blue Trim', TEX_DIR / 'srgb_dubai_kerb.png'),
        ('Yas Blue Runoff + Hotel Canopy', TEX_DIR / 'srgb_dubai_hotel_canopy.png'),
        ('Yas Blue Runoff Grain', TEX_DIR / 'srgb_dubai_runoff_blue.png'),
        ('256x8192 Lap Wear Map (rotated)', LAYERS_DIR / 'DubaiCircuit_lap.png'),
    ]
    W, H = 1500, 950
    sheet = Image.new('RGB', (W, H), (22, 26, 36))
    d = ImageDraw.Draw(sheet)
    f = _font(16)
    cw, ch = 460, 400
    for idx, (lbl, path) in enumerate(items):
        r, c = divmod(idx, 3)
        px, py = 35 + c * 485, 35 + r * 455
        d.text((px, py), lbl, fill=(235, 240, 248), font=f)
        if path.exists():
            with Image.open(path) as im:
                im = im.convert('RGB')
                if 'lap' in path.name:
                    im = im.rotate(90, expand=True).resize((cw, ch), Image.Resampling.BILINEAR)
                else:
                    im = im.resize((cw, ch), Image.Resampling.LANCZOS)
                sheet.paste(im, (px, py + 28))
    sheet.save(out_path, 'PNG')


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    osm = load_osm('ways.json', 'multipolygons.json', 'landmarks_osm.json', 'circuit_relation.json', 'pit_ways.json')
    proj = projection_for(osm[0])
    dem = DEM()
    track = Track(dem)
    city = City(osm, proj, dem, track)
    city._compute_land_water()
    # Populate building_polys for render without re-running mesh gen
    for wid, w in city.ways.items():
        t = w.get('tags', {})
        if 'building' in t and t.get('building') not in ('roof', 'bridge', 'grandstand'):
            p = city.way_polygon(w)
            if p is not None and 18.0 < p.area < 45000.0:
                city.building_polys.append(p)

    route = json.loads(ROUTE_PATH.read_text(encoding='utf-8'))
    pit_data = json.loads(PIT_PATH.read_text(encoding='utf-8'))

    # 1. Full Circuit Overview Map
    render_map_view(track, city, route, pit_data, (-520, -880, 520, 1120), (1400, 1800),
                    ARTIFACT_DIR / 'dubai_qa_map.png',
                    'Dubai Circuit (Abu Dhabi GP Replica) - 5.27 km, 16 Corners, Pit Tunnel & Yas Marina', True)

    # 2. 4-Panel Close-Up Zooms
    z1 = render_map_view(track, city, route, pit_data, (-280, -140, 320, 160), (700, 500),
                         BUILD / '_z1.png', 'Start/Finish, Pit Building & 12 Pit Boxes', False)
    z2 = render_map_view(track, city, route, pit_data, (140, -10, 350, 390), (700, 500),
                         BUILD / '_z2.png', 'Turn 1 Overpass & Pit Exit Tunnel -> Turn 3', False)
    z3 = render_map_view(track, city, route, pit_data, (180, -830, 480, -560), (700, 500),
                         BUILD / '_z3.png', 'Turn 9 Marsa Banked Bowl & South Grandstand', False)
    z4 = render_map_view(track, city, route, pit_data, (-40, -490, 310, -200), (700, 500),
                         BUILD / '_z4.png', 'Hotel Bridge (T13-T14) & Yas Marina Yachts', False)
    zooms = Image.new('RGB', (1420, 1020), (16, 20, 28))
    zooms.paste(z1, (5, 5)); zooms.paste(z2, (715, 5))
    zooms.paste(z3, (5, 515)); zooms.paste(z4, (715, 515))
    zooms.save(ARTIFACT_DIR / 'dubai_qa_zooms.png', 'PNG')

    # 3. Elevation, Banking & Tunnel Profiles
    render_profiles(track, pit_data, ARTIFACT_DIR / 'dubai_qa_profiles.png')

    # 4. Textures & Sponsor Sheet
    render_textures_sheet(ARTIFACT_DIR / 'dubai_qa_textures.png')
    print('QA renders written to', ARTIFACT_DIR)


if __name__ == '__main__':
    main()
