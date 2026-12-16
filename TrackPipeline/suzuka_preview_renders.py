#!/usr/bin/env python3
"""Render high-resolution QA diagnostic maps, corner close-ups, Figure-8 elevation profile, and texture sheets for SuzukaCircuit."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from suzuka_geo import BUILD, UNITY_PROJECT, load_osm, projection_for  # noqa: E402
from suzuka_track import DEM, Track  # noqa: E402
from suzuka_city import City  # noqa: E402

ARTIFACT_DIR = Path(r'C:\Users\mh916\.gemini\antigravity\brain\b9fc6464-c8d0-409d-98f6-426eed44480b')
ROUTE_PATH = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Circuits' / 'Routes' / 'SuzukaCircuit.json'
PIT_PATH = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Circuits' / 'Pits' / 'SuzukaCircuit.json'
TEX_DIR = UNITY_PROJECT / 'Assets' / 'Models' / 'Circuits' / 'SuzukaCircuit' / 'MobileTextures'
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

    im = Image.new('RGB', (W, H), (88, 128, 72))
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

    draw_geom(city.forest_union, (48, 86, 44))
    draw_geom(city.water, (34, 118, 158))
    for wid_s, w_s in city.ways.items():
        ts = w_s.get('tags', {})
        if ts.get('natural') == 'sand' or ts.get('surface') == 'gravel':
            ps = city.way_polygon(w_s)
            if ps:
                draw_geom(ps, (196, 184, 162))
    for bp in city.building_polys:
        draw_geom(bp, (158, 148, 140), (96, 88, 84))

    for wid, w_g in city.ways.items():
        tg = w_g.get('tags', {})
        if tg.get('leisure') == 'bleachers' or tg.get('grandstand') == 'yes':
            pg = city.way_polygon(w_g)
            if pg and city.track_line.distance(pg) <= 165.0:
                draw_geom(pg, (238, 240, 244), (34, 38, 46))
    for wid, col in [(184422099, (68, 82, 102)), (184107083, (220, 48, 56)), (469636517, (255, 200, 40))]:
        w = city.ways.get(wid)
        if w:
            p = city.way_polygon(w)
            if p:
                draw_geom(p, col, (34, 38, 46))

    draw_geom(track.footprint('barrier', 0.0, skip_bridge=False), None, (220, 224, 232))
    draw_geom(track.footprint('road', 0.0, skip_bridge=False), (26, 28, 32))

    if pit_data:
        pp = pit_data['path']
        for k in range(len(pp) - 1):
            a, b = pp[k], pp[k + 1]
            d.line([to_px(a['x'], a['z']), to_px(b['x'], b['z'])], fill=(255, 162, 42), width=max(2, int(round(4.0 * scale))))
        for b in pit_data['boxes']:
            px_, py_ = to_px(b['x'], b['z'])
            d.ellipse([px_ - 3, py_ - 3, px_ + 3, py_ + 3], fill=(255, 50, 150))

    p0 = np.array([route['gridPosition']['x'], route['gridPosition']['z']])
    fwd = np.array([route['gridForward']['x'], route['gridForward']['z']])
    right = np.array([fwd[1], -fwd[0]])
    for slot in range(20):
        side = -route['gridHalfWidth'] if (slot % 2 == 0) else route['gridHalfWidth']
        c = p0 - fwd * (slot * route['gridSlotSpacing']) + right * side
        px_, py_ = to_px(c[0], c[1])
        d.rectangle([px_ - 2, py_ - 2, px_ + 2, py_ + 2], fill=(255, 255, 255))

    # Highlight Figure-8 Crossover point
    cx, cy = to_px(float(track.xz[track.s_over, 0]), float(track.xz[track.s_over, 1]))
    d.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], outline=(255, 215, 0), width=3)

    if show_labels:
        fnt = _font(max(12, int(W / 110)))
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

    d.text((30, 18), '1. Full 5.81 km Suzuka Figure-8 Elevation Profile (world Y + 10 m = ASL)', fill=(240, 244, 250), font=f_title)
    x0, y0, pw, ph = 60, 55, 1280, 230
    d.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(70, 82, 105), fill=(24, 30, 42))
    ymin, ymax = float(track.y.min()) - 3.0, float(track.y.max()) + 4.0
    pts = [(x0 + s / track.length2d * pw, y0 + ph - (y - ymin) / (ymax - ymin) * ph)
           for s, y in zip(track.s[::4], track.y[::4])]
    d.line(pts, fill=(84, 212, 148), width=3)
    d.text((x0 + 8, y0 + 8), f'Min={track.y.min():.1f}m | Max={track.y.max():.1f}m | Underpass s={track.s_under} y={track.y[track.s_under]:.2f}m | Overpass s={track.s_over} y={track.y[track.s_over]:.2f}m', fill=(195, 235, 205), font=f_lbl)

    d.text((30, 315), '2. Figure-8 Crossover Vertical Split: Underpass (s=2150..2500) vs Overpass (s=4550..4900)', fill=(240, 244, 250), font=f_title)
    x0, y0, pw, ph = 60, 355, 1280, 220
    d.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(70, 82, 105), fill=(24, 30, 42))
    ds = np.arange(-160, 161, 2)
    yu = track.y[(track.s_under + ds) % track.n]
    yo = track.y[(track.s_over + ds) % track.n]
    cy0, cy1 = min(float(yu.min()), float(yo.min())) - 2.0, max(float(yu.max()), float(yo.max())) + 3.0
    pts_u = [(x0 + (k - (-160)) / 320.0 * pw, y0 + ph - (val - cy0) / (cy1 - cy0) * ph) for k, val in zip(ds, yu)]
    pts_o = [(x0 + (k - (-160)) / 320.0 * pw, y0 + ph - (val - cy0) / (cy1 - cy0) * ph) for k, val in zip(ds, yo)]
    d.line(pts_u, fill=(75, 180, 255), width=3)
    d.line(pts_o, fill=(246, 198, 56), width=3)
    d.text((x0 + 8, y0 + 8), f'Blue=Underpass ({track.y[track.s_under]:.2f}m) | Gold=Overpass ({track.y[track.s_over]:.2f}m) | Clear Soffit={track.y[track.s_over]-track.y[track.s_under]-0.85:.2f}m', fill=(245, 218, 135), font=f_lbl)

    d.text((30, 600), '3. Open-Air F1 Pit Lane Profile (Chicane Exit Entry -> 12 Boxes -> Turn 1 Merge)', fill=(240, 244, 250), font=f_title)
    x0, y0, pw, ph = 60, 640, 1280, 220
    d.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(70, 82, 105), fill=(24, 30, 42))
    if pit_data:
        p_coords = np.array([[q['x'], q['y'], q['z']] for q in pit_data['path']])
        p_dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p_coords, axis=0), axis=1))])
        py_min, py_max = float(p_coords[:, 1].min()) - 2.0, float(p_coords[:, 1].max()) + 2.0
        pts_p = [(x0 + s / p_dist[-1] * pw, y0 + ph - (y - py_min) / (py_max - py_min) * ph) for s, y in zip(p_dist, p_coords[:, 1])]
        d.line(pts_p, fill=(75, 220, 255), width=3)
        d.text((x0 + 8, y0 + 8), f'Length={p_dist[-1]:.1f}m | 12 Boxes (0.0% crossfall) | y={p_coords[:,1].min():.1f}..{p_coords[:,1].max():.1f}m', fill=(185, 235, 255), font=f_lbl)

    im.save(out_path, 'PNG')


def render_textures_sheet(out_path):
    items = [
        ('Official Trackside Banners (8 rows)', TEX_DIR / 'srgb_suzuka_banners.png'),
        ('Sponsor Bridges (4 panels)', TEX_DIR / 'srgb_suzuka_bridge_banners.png'),
        ('Japanese Red-White Kerb & Astroturf', TEX_DIR / 'srgb_suzuka_kerb.png'),
        ('3-Bay Japanese F1 Pit Garages (2K)', TEX_DIR / 'srgb_suzuka_pit_garage_2k.png'),
        ('Japanese Modern Facade & Tile Roof', TEX_DIR / 'srgb_suzuka_facade_modern_2k.png'),
        ('256x8192 Lap Wear Map (rotated)', LAYERS_DIR / 'SuzukaCircuit_lap.png'),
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
    osm = load_osm('ways.json', 'multipolygons.json', 'circuit_relation.json', 'pit_ways.json', 'ferris_wheel.json')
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

    render_map_view(track, city, route, pit_data, (-1780, -640, 420, 660), (2000, 1240),
                    ARTIFACT_DIR / 'suzuka_qa_map.png',
                    'Suzuka Circuit (Japan GP) - 5.81 km Figure-8, 18 Corners, Overpass/Underpass + Ferris Wheel', True)

    z1 = render_map_view(track, city, route, pit_data, (-560, -180, 180, 420), (700, 500),
                         BUILD / '_z1.png', 'Main Straight, Pit Complex, Casio Chicane & Ferris Wheel', False)
    z2 = render_map_view(track, city, route, pit_data, (-50, -580, 420, -100), (700, 500),
                         BUILD / '_z2.png', 'Turn 1-2 & S-Curves (Esses)', False)
    z3 = render_map_view(track, city, route, pit_data, (-1120, -120, -560, 520), (700, 500),
                         BUILD / '_z3.png', 'Figure-8 Crossover, Degner 1-2 & Hairpin', False)
    z4 = render_map_view(track, city, route, pit_data, (-1780, -200, -1050, 580), (700, 500),
                         BUILD / '_z4.png', '200R & Spoon Double-Left Curve', False)
    zooms = Image.new('RGB', (1420, 1020), (16, 20, 28))
    zooms.paste(z1, (5, 5)); zooms.paste(z2, (715, 5))
    zooms.paste(z3, (5, 515)); zooms.paste(z4, (715, 515))
    zooms.save(ARTIFACT_DIR / 'suzuka_qa_zooms.png', 'PNG')

    render_profiles(track, pit_data, ARTIFACT_DIR / 'suzuka_qa_profiles.png')
    render_textures_sheet(ARTIFACT_DIR / 'suzuka_qa_textures.png')
    print('QA renders written to', ARTIFACT_DIR)


if __name__ == '__main__':
    main()
