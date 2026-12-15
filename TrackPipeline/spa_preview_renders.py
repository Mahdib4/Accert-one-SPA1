#!/usr/bin/env python3
"""Render high-resolution QA diagnostic maps, corner close-ups, Ardennes elevation/banking profiles, and texture sheets for SpaCircuit."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spa_geo import BUILD, UNITY_PROJECT, load_osm, projection_for  # noqa: E402
from spa_track import DEM, Track  # noqa: E402
from spa_city import City  # noqa: E402

ARTIFACT_DIR = Path(r'C:\Users\mh916\.gemini\antigravity\brain\b9fc6464-c8d0-409d-98f6-426eed44480b')
ROUTE_PATH = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Circuits' / 'Routes' / 'SpaCircuit.json'
PIT_PATH = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Circuits' / 'Pits' / 'SpaCircuit.json'
TEX_DIR = UNITY_PROJECT / 'Assets' / 'Models' / 'Circuits' / 'SpaCircuit' / 'MobileTextures'
LAYERS_DIR = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Graphics' / 'RoadLayers'


def _font(sz=16):
    try:
        return ImageFont.truetype('arialbd.ttf', sz)
    except Exception:
        return ImageFont.load_default()


def render_map_view(track, city, route, pit_data, bounds, size_px, out_path, title='', show_labels=True):
    xmin, zmin, xmax, zmax = bounds
    W, H = size_px
    scale = min(W / (xmax - xmin), H / (zmax - zmin))
    ox = (W - (xmax - xmin) * scale) * 0.5
    oz = (H - (zmax - zmin) * scale) * 0.5

    def to_px(x, z):
        return (ox + (x - xmin) * scale, H - (oz + (z - zmin) * scale))

    im = Image.new('RGB', (W, H), (88, 128, 72))  # Ardennes meadow backdrop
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
                    d.polygon(ipts, fill=(88, 128, 72))

    # Forest woodland, streams, village & paddock buildings
    draw_geom(city.forest_union, (48, 86, 44))
    draw_geom(city.water, (34, 118, 158))
    for bp in city.building_polys:
        draw_geom(bp, (158, 148, 140), (96, 88, 84))

    # Signature grandstands & pit complexes
    for wid, col in [
        (77352246, (68, 82, 102)), (174882363, (238, 240, 244)),
        (77352249, (152, 84, 72)), (1353159436, (238, 240, 244)),
        (1353159437, (238, 240, 244)), (1134053908, (226, 206, 178)),
        (868882525, (238, 240, 244)), (176136366, (152, 84, 72)),
    ]:
        w = city.ways.get(wid)
        if w:
            p = city.way_polygon(w)
            if p:
                draw_geom(p, col, (34, 38, 46))

    # Runoff + Gravel & Track Asphalt
    draw_geom(track.footprint('barrier', 0.0), (54, 58, 64))
    draw_geom(track.footprint('road', 0.0), (26, 28, 32))

    # F1 Pit Lane + 12 pit boxes
    if pit_data:
        pp = pit_data['path']
        for k in range(len(pp) - 1):
            a, b = pp[k], pp[k + 1]
            d.line([to_px(a['x'], a['z']), to_px(b['x'], b['z'])], fill=(255, 162, 42), width=max(2, int(round(4.0 * scale))))
        for b in pit_data['boxes']:
            px_, py_ = to_px(b['x'], b['z'])
            d.ellipse([px_ - 3, py_ - 3, px_ + 3, py_ + 3], fill=(255, 50, 150))

    # 20 Starting Grid slots
    p0 = np.array([route['gridPosition']['x'], route['gridPosition']['z']])
    fwd = np.array([route['gridForward']['x'], route['gridForward']['z']])
    right = np.array([fwd[1], -fwd[0]])
    for slot in range(20):
        side = -route['gridHalfWidth'] if (slot % 2 == 0) else route['gridHalfWidth']
        c = p0 - fwd * (slot * route['gridSlotSpacing']) + right * side
        px_, py_ = to_px(c[0], c[1])
        d.rectangle([px_ - 2, py_ - 2, px_ + 2, py_ + 2], fill=(255, 255, 255))

    # 19 Corner labels
    if show_labels:
        fnt = _font(max(12, int(W / 95)))
        for idx, ap in enumerate(route['turnApexes']):
            px_, py_ = to_px(ap['x'], ap['z'])
            d.ellipse([px_ - 10, py_ - 10, px_ + 10, py_ + 10], fill=(214, 32, 38), outline=(255, 255, 255), width=2)
            d.text((px_, py_), str(idx + 1), fill=(255, 255, 255), anchor='mm', font=fnt)

    if title:
        d.rectangle([0, 0, W, 38], fill=(16, 22, 32))
        d.text((16, 19), title, fill=(242, 244, 248), anchor='lm', font=_font(20))

    im.save(out_path, 'PNG')
    return im


def render_profiles(track, pit_data, out_path):
    W, H = 1400, 900
    im = Image.new('RGB', (W, H), (18, 22, 30))
    d = ImageDraw.Draw(im)
    f_title = _font(20)
    f_lbl = _font(14)

    # 1. Full 7.00 km Ardennes Elevation Profile (ASL 360..480 m)
    d.text((30, 18), '1. Full 7.00 km Ardennes Elevation Profile (world Y + 360 m = ASL)', fill=(240, 244, 250), font=f_title)
    x0, y0, pw, ph = 60, 55, 1280, 230
    d.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(70, 82, 105), fill=(24, 30, 42))
    ymin, ymax = float(track.y.min()) - 4.0, float(track.y.max()) + 6.0
    pts = [(x0 + s / track.length2d * pw, y0 + ph - (y - ymin) / (ymax - ymin) * ph)
           for s, y in zip(track.s[::5], track.y[::5])]
    d.line(pts, fill=(84, 212, 148), width=3)
    d.text((x0 + 8, y0 + 8), f'Min={track.y.min():.1f}m ({track.y.min()+360:.1f}m ASL)  |  Max={track.y.max():.1f}m ({track.y.max()+360:.1f}m ASL)  |  Relief={track.y.max()-track.y.min():.1f}m', fill=(195, 235, 205), font=f_lbl)

    # 2. Eau Rouge -> Raidillon Climb Zoom Profile (s=750..1300)
    d.text((30, 315), '2. Iconic Eau Rouge -> Raidillon -> Kemmel Climb (s=750..1300 m)', fill=(240, 244, 250), font=f_title)
    x0, y0, pw, ph = 60, 355, 1280, 220
    d.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(70, 82, 105), fill=(24, 30, 42))
    s_er = np.arange(750, 1300, 2)
    y_er = track.y[s_er % track.n]
    ey0, ey1 = float(y_er.min()) - 2.0, float(y_er.max()) + 4.0
    pts_e = [(x0 + (sv - 750) / 550.0 * pw, y0 + ph - (yv - ey0) / (ey1 - ey0) * ph) for sv, yv in zip(s_er, y_er)]
    d.line(pts_e, fill=(246, 198, 56), width=3)
    d.text((x0 + 8, y0 + 8), f'Eau Rouge Base={y_er.min():.1f}m -> Raidillon Crest={y_er.max():.1f}m (+{y_er.max()-y_er.min():.1f}m climb)', fill=(245, 218, 135), font=f_lbl)

    # 3. F1 Pit Lane Longitudinal Profile (Bus Stop entry -> Main Straight -> La Source exit)
    d.text((30, 600), '3. Open-Air F1 Pit Lane Profile (Bus Stop Entry -> 12 Sloped Flat-Crossfall Boxes -> La Source Exit)', fill=(240, 244, 250), font=f_title)
    x0, y0, pw, ph = 60, 640, 1280, 220
    d.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(70, 82, 105), fill=(24, 30, 42))
    if pit_data:
        p_coords = np.array([[q['x'], q['y'], q['z']] for q in pit_data['path']])
        p_dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p_coords, axis=0), axis=1))])
        py_min, py_max = float(p_coords[:, 1].min()) - 3.0, float(p_coords[:, 1].max()) + 3.0
        pts_p = [(x0 + s / p_dist[-1] * pw, y0 + ph - (y - py_min) / (py_max - py_min) * ph) for s, y in zip(p_dist, p_coords[:, 1])]
        d.line(pts_p, fill=(75, 220, 255), width=3)
        d.text((x0 + 8, y0 + 8), f'Length={p_dist[-1]:.1f}m | 12 Boxes (0.0% crossfall) | y={p_coords[:,1].min():.1f}..{p_coords[:,1].max():.1f}m', fill=(185, 235, 255), font=f_lbl)

    im.save(out_path, 'PNG')


def render_textures_sheet(out_path):
    items = [
        ('Official Trackside Banners (8 rows)', TEX_DIR / 'srgb_spa_banners.png'),
        ('Sponsor Bridges (4 panels)', TEX_DIR / 'srgb_spa_bridge_banners.png'),
        ('Belgian Red-Yellow Kerb', TEX_DIR / 'srgb_spa_kerb.png'),
        ('3-Bay European F1 Pit Garages (2K)', TEX_DIR / 'srgb_spa_pit_garage_2k.png'),
        ('Historic Belgian Brick Endurance (2K)', TEX_DIR / 'srgb_spa_facade_endurance_2k.png'),
        ('256x8192 Lap Wear Map (rotated)', LAYERS_DIR / 'SpaCircuit_lap.png'),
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
    osm = load_osm('ways.json', 'multipolygons.json', 'circuit_relation.json', 'pit_ways.json')
    proj = projection_for(osm[0])
    dem = DEM()
    track = Track(dem)
    city = City(osm, proj, dem, track)
    city._compute_land_water()
    for wid, w in city.ways.items():
        t = w.get('tags', {})
        if 'building' in t and t.get('building') not in ('roof', 'bridge', 'grandstand'):
            p = city.way_polygon(w)
            if p is not None and 18.0 < p.area < 45000.0:
                city.building_polys.append(p)

    route = json.loads(ROUTE_PATH.read_text(encoding='utf-8'))
    pit_data = json.loads(PIT_PATH.read_text(encoding='utf-8'))

    render_map_view(track, city, route, pit_data, (-520, -1960, 1020, 380), (1400, 2000),
                    ARTIFACT_DIR / 'spa_qa_map.png',
                    'Spa Circuit (Belgian Ardennes GP) - 7.00 km, 19 Corners, 105 m Elevation', True)

    z1 = render_map_view(track, city, route, pit_data, (-240, -340, 240, 320), (700, 500),
                         BUILD / '_z1.png', 'Start/Finish, Stand F1, 12 Pit Boxes & La Source', False)
    z2 = render_map_view(track, city, route, pit_data, (200, -480, 640, -40), (700, 500),
                         BUILD / '_z2.png', 'Eau Rouge, Raidillon 2022 Stand & Kemmel', False)
    z3 = render_map_view(track, city, route, pit_data, (100, -1620, 620, -1040), (700, 500),
                         BUILD / '_z3.png', 'Pouhon Double Gauche & Fagnes', False)
    z4 = render_map_view(track, city, route, pit_data, (-220, -1020, 260, -240), (700, 500),
                         BUILD / '_z4.png', 'Blanchimont & Bus Stop Chicane', False)
    zooms = Image.new('RGB', (1420, 1020), (16, 20, 28))
    zooms.paste(z1, (5, 5)); zooms.paste(z2, (715, 5))
    zooms.paste(z3, (5, 515)); zooms.paste(z4, (715, 515))
    zooms.save(ARTIFACT_DIR / 'spa_qa_zooms.png', 'PNG')

    render_profiles(track, pit_data, ARTIFACT_DIR / 'spa_qa_profiles.png')
    render_textures_sheet(ARTIFACT_DIR / 'spa_qa_textures.png')
    print('QA renders written to', ARTIFACT_DIR)


if __name__ == '__main__':
    main()
