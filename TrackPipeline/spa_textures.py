#!/usr/bin/env python3
"""Spa-Francorchamps Circuit (SpaCircuit, Belgium) PBR texture generator & repo asset adaptor.

Builds all external textures in SourceData/SpaCircuit/build/textures/:
  - Reuses & adapts Ardennes road, meadow grass, pine forest floor, raked gravel, Belgian armco & barrier textures
  - Extracts 2K temperate tree foliage & bark textures + normals from trees_temperate_silverstone.glb
  - Generates photorealistic 2K Belgian architectural textures + Sobel normals:
      * Modern Charcoal/Cedar/Glass (2022 Raidillon Grandstand & Paddock Club)
      * Historic Belgian Brick/Bluestone Endurance Paddock & Eau Rouge Chalets
      * Ardennes Quarry Stone & Slate Roof Shingles + Laminated Timber Soffits
      * Modern F1 Pit Garage 3-bay illuminated atlas + Paddock Team Transporters
      * Belgian Red & Gold-Yellow Kerbs, Red/Yellow Runoff Chevrons, Raked Gravel Normals
  - Generates crisp original ApexFormula sponsor atlases (OctaDezx, Zeriotic, Dezxcorp, Mozzart.tech, Accert one)
    with zero box cutouts & zero real-world trademarks, plus RGB alpha-bleed on all cutout textures.
"""
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spa_geo import BUILD, PIPELINE_DIR  # noqa: E402

RES = PIPELINE_DIR / 'Resources' / 'assets'
TEX_OUT = BUILD / 'textures'


def atomic_save_img(img: Image.Image, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.png')
    img.save(tmp, 'PNG', optimize=False)
    os.replace(tmp, path)


def height_to_normal(height_2d: np.ndarray, strength: float = 3.2) -> Image.Image:
    """Convert a tileable 2D float heightfield (0..1) to an OpenGL/Unity tangent-space normal map."""
    h = np.asarray(height_2d, np.float32)
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = dy
    nz = np.ones_like(h)
    inv = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    rgb = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], -1)
    return Image.fromarray(np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8), 'RGB')


def copy_resized(src: Path, dst: Path, max_dim: int, tint_rgb=None, mode=None):
    with Image.open(src) as im:
        if mode:
            im = im.convert(mode)
        w, h = im.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        if tint_rgb is not None:
            arr = np.asarray(im.convert('RGB'), np.float32) * np.asarray(tint_rgb, np.float32)[None, None, :]
            im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGB')
        atomic_save_img(im, dst)


def bleed_rgba(path: Path):
    arr = np.asarray(Image.open(path).convert('RGBA'), np.uint8)
    vis = arr[..., 3] >= 8
    trans = ~vis
    if trans.any() and vis.any():
        _, indices = distance_transform_edt(trans, return_indices=True)
        out = arr.copy()
        out[trans, :3] = arr[indices[0], indices[1], :3][trans]
        atomic_save_img(Image.fromarray(out, 'RGBA'), path)


def extract_glb_images(glb_path: Path, mapping: dict):
    raw = glb_path.read_bytes()
    jlen = struct.unpack_from('<I', raw, 12)[0]
    gltf = json.loads(raw[20:20 + jlen].decode('utf-8'))
    blen, _ = struct.unpack_from('<I4s', raw, 20 + jlen)
    bin_off = 20 + jlen + 8
    bin_bytes = raw[bin_off:bin_off + blen]
    for img in gltf.get('images', []):
        name = img.get('name', '')
        if name not in mapping:
            continue
        dst_name, max_dim = mapping[name]
        bv = gltf['bufferViews'][img['bufferView']]
        off = bv.get('byteOffset', 0)
        blob = bin_bytes[off:off + bv['byteLength']]
        dst = TEX_OUT / dst_name
        tmp = dst.with_suffix('.raw.tmp')
        tmp.write_bytes(blob)
        copy_resized(tmp, dst, max_dim)
        tmp.unlink(missing_ok=True)


def calibrate_forest_foliage(path: Path):
    """Tune European pine/beech/oak leaf tone for lush Ardennes depth & dilate alpha edges (zero mip halos)."""
    arr = np.asarray(Image.open(path).convert('RGBA'), np.uint8)
    rgb = arr[..., :3].astype(np.float32)
    alpha = arr[..., 3]
    vis = alpha > 16
    if vis.any():
        # Rich Ardennes emerald/spruce balance with clean sun contrast
        rgb[..., 0] = np.where(vis, rgb[..., 0] * 0.90, rgb[..., 0])
        rgb[..., 1] = np.where(vis, np.minimum(255.0, rgb[..., 1] * 1.06), rgb[..., 1])
        rgb[..., 2] = np.where(vis, rgb[..., 2] * 0.92, rgb[..., 2])
    out = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), alpha])
    atomic_save_img(Image.fromarray(out, 'RGBA'), path)
    bleed_rgba(path)


def make_road_kerb_gravel():
    # 1. Weathered Dark Ardennes Track Asphalt with crisp white edge lines
    src = RES / 'track_materials' / 'road_and_surfaces' / 'srgb_silverstone_track_asphalt.png'
    im = Image.open(src).convert('RGB').resize((1024, 1024), Image.Resampling.LANCZOS)
    arr = np.asarray(im, np.float32) * np.array([0.82, 0.84, 0.86])
    edge_px = int(round(1024 * 0.012))
    arr[:, :edge_px, :] = np.array([232, 232, 228], np.float32)
    arr[:, 1024 - edge_px:, :] = np.array([232, 232, 228], np.float32)
    arr[:, edge_px, :] = arr[:, edge_px, :] * 0.5 + np.array([116, 116, 114], np.float32)
    arr[:, 1023 - edge_px, :] = arr[:, 1023 - edge_px, :] * 0.5 + np.array([116, 116, 114], np.float32)
    atomic_save_img(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_track_asphalt.png')

    # 2. Belgian Crimson & Gold-Yellow Spa Kerb (512x512 with concrete tooth grain + tire scuffs)
    W, H = 512, 512
    src_k = RES / 'track_materials' / 'kerbs_and_barriers' / 'srgb_silverstone_kerb.png'
    if src_k.exists():
        k_raw = np.asarray(Image.open(src_k).convert('RGB').resize((W, H), Image.Resampling.LANCZOS), np.float32)
        k_lum = (0.3 * k_raw[..., 0] + 0.59 * k_raw[..., 1] + 0.11 * k_raw[..., 2]) / 255.0
        grain_k = np.clip(0.84 + 0.28 * (k_lum - k_lum.mean() + 0.5), 0.72, 1.06)[..., None]
    else:
        grain_k = np.ones((H, W, 1), np.float32)
    k_arr = np.zeros((H, W, 3), np.float32)
    red = np.array([204.0, 30.0, 36.0], np.float32)
    yellow = np.array([240.0, 194.0, 28.0], np.float32)
    slate = np.array([64.0, 68.0, 74.0], np.float32)
    k_arr[:H // 2, :, :] = red * grain_k[:H // 2]
    k_arr[H // 2:, :, :] = yellow * grain_k[H // 2:]
    k_arr[:, int(W * 0.84):, :] = slate * grain_k[:, int(W * 0.84):]
    rng = np.random.default_rng(1921)
    noise = rng.normal(0.0, 4.0, (H, W, 1)).astype(np.float32)
    u = np.linspace(0, 1, W)[None, :, None]
    scuff = np.exp(-0.5 * ((u - 0.16) / 0.11) ** 2) * 28.0
    k_arr = np.clip(k_arr + noise - scuff, 0, 255).astype(np.uint8)
    atomic_save_img(Image.fromarray(k_arr, 'RGB'), TEX_OUT / 'srgb_spa_kerb.png')

    # 3. Dark Ardennes Paved Runoff + Iconic Spa Red/Yellow Chevron Runoff
    src_r = RES / 'track_materials' / 'road_and_surfaces' / 'srgb_silverstone_runoff.png'
    im_r = Image.open(src_r).convert('RGB').resize((1024, 1024), Image.Resampling.LANCZOS)
    gray = np.asarray(im_r, np.float32).mean(axis=2) / 255.0
    grain = 0.85 + 0.30 * (gray - gray.mean() + 0.5)
    dark_tarmac = np.array([48.0, 52.0, 58.0], np.float32)[None, None, :] * grain[..., None]
    dark_tarmac += rng.normal(0.0, 4.0, (1024, 1024, 1)).astype(np.float32)
    atomic_save_img(Image.fromarray(np.clip(dark_tarmac, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_runoff_dark.png')

    s_im = Image.new('RGB', (512, 512), (44, 48, 54))
    draw = ImageDraw.Draw(s_im)
    for k in range(-512, 1024, 68):
        draw.polygon([(k, 0), (k + 26, 0), (k + 26 + 512, 512), (k + 512, 512)], fill=(196, 32, 38))
        draw.polygon([(k + 30, 0), (k + 52, 0), (k + 52 + 512, 512), (k + 30 + 512, 512)], fill=(236, 192, 30))
    s_arr = np.asarray(s_im, np.float32) * (0.88 + 0.20 * (gray[:512, :512, None] - 0.5))
    atomic_save_img(Image.fromarray(np.clip(s_arr, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_runoff_stripe.png')

    # 4. Raked Ardennes Gravel Bed (1024x1024) + Furrow Normal Map
    src_g = RES / 'track_materials' / 'road_and_surfaces' / 'srgb_monza_gravel.png'
    with Image.open(src_g) as gi:
        gi = gi.convert('RGB').resize((1024, 1024), Image.Resampling.LANCZOS)
        g_arr = np.asarray(gi, np.float32) * np.array([0.96, 0.94, 0.90])
    # Subtle rake furrows across gravel
    yy, xx = np.mgrid[0:1024, 0:1024].astype(np.float32)
    furrow = 0.5 + 0.5 * np.sin((yy / 1024.0) * 32.0 * 2.0 * np.pi)
    pebble_h = g_arr.mean(axis=2) / 255.0
    g_arr *= (0.91 + 0.14 * furrow)[..., None]
    gh_field = np.clip(0.55 * pebble_h + 0.45 * furrow, 0.0, 1.0)
    atomic_save_img(Image.fromarray(np.clip(g_arr, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_gravel.png')
    atomic_save_img(height_to_normal(gh_field, strength=4.5), TEX_OUT / 'linear_spa_gravel_n.png')


def make_meadow_forest_water():
    copy_resized(RES / 'track_materials/grass_and_ground/srgb_silverstone_grass.png',
                 TEX_OUT / 'srgb_spa_grass.png', 1024, tint_rgb=(0.98, 1.12, 0.86))
    copy_resized(RES / 'track_materials/grass_and_ground/linear_silverstone_grass_normal.png',
                 TEX_OUT / 'linear_spa_grass_n.png', 1024, mode='RGB')
    copy_resized(RES / 'track_materials/grass_and_ground/srgb_monza_forest_floor.png',
                 TEX_OUT / 'srgb_spa_forest_floor.png', 1024, tint_rgb=(0.92, 1.04, 0.84))
    copy_resized(RES / 'track_materials/grass_and_ground/linear_monza_forest_floor_normal.png',
                 TEX_OUT / 'linear_spa_forest_floor_n.png', 1024, mode='RGB')
    copy_resized(RES / 'track_materials/grass_and_ground/srgb_monza_backdrop_woods.png',
                 TEX_OUT / 'srgb_spa_backdrop_woods.png', 1024, tint_rgb=(0.90, 1.04, 0.82))
    copy_resized(RES / 'track_materials/grass_and_ground/srgb_monaco_water.png',
                 TEX_OUT / 'srgb_spa_water.png', 1024, tint_rgb=(0.76, 0.94, 0.88))
    copy_resized(RES / 'track_materials/grass_and_ground/linear_water_normal.png',
                 TEX_OUT / 'linear_spa_water_n.png', 1024, mode='RGB')


def make_startline_pit_props():
    # Start/Finish checkered strip
    arr = np.zeros((512, 512, 3), np.uint8)
    sq = 64
    for r in range(512 // sq):
        for c in range(512 // sq):
            arr[r * sq:(r + 1) * sq, c * sq:(c + 1) * sq, :] = 232 if (r + c) % 2 == 0 else 28
    atomic_save_img(Image.fromarray(arr, 'RGB'), TEX_OUT / 'srgb_spa_startline.png')

    # Pit box brackets (Belgian red + crisp white)
    im = Image.new('RGBA', (512, 512), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([24, 18, 488, 42], fill=(238, 238, 234, 235))
    d.rectangle([24, 470, 488, 494], fill=(238, 238, 234, 235))
    d.rectangle([458, 18, 488, 494], fill=(208, 34, 42, 240))
    d.rectangle([24, 18, 46, 130], fill=(238, 238, 234, 235))
    d.rectangle([24, 382, 46, 494], fill=(238, 238, 234, 235))
    atomic_save_img(im, TEX_OUT / 'srgb_spa_pitdecals.png')

    # Brake distance boards (512x256, 3 rows: 150, 100, 50)
    bb = Image.new('RGB', (512, 256), (18, 20, 26))
    bd = ImageDraw.Draw(bb)
    try:
        font = ImageFont.truetype('arialbd.ttf', 62)
    except Exception:
        font = ImageFont.load_default()
    for row, txt in enumerate(['150', '100', '50']):
        y0 = row * 85
        bd.rectangle([4, y0 + 4, 507, y0 + 80], fill=(22, 26, 32), outline=(240, 242, 246), width=4)
        bd.rectangle([10, y0 + 10, 28, y0 + 74], fill=(208, 32, 38))
        bd.rectangle([483, y0 + 10, 501, y0 + 74], fill=(236, 192, 30))
        bd.text((256, y0 + 42), txt, fill=(246, 248, 250), anchor='mm', font=font)
    atomic_save_img(bb, TEX_OUT / 'srgb_spa_brake_boards.png')

    # Grid & Track Marks Atlas (1024x1024 RGBA)
    N = 1024
    gm = Image.new('RGBA', (N, N), (0, 0, 0, 0))
    gd = ImageDraw.Draw(gm)
    gd.rectangle([380, 72, 488, 104], fill=(234, 234, 228, 228))
    gd.rectangle([460, 72, 488, 440], fill=(234, 234, 228, 228))
    gd.rectangle([380, 408, 488, 440], fill=(234, 234, 228, 228))
    gm_arr = np.asarray(gm, np.float32)
    rng = np.random.default_rng(512)
    speck = gaussian_filter(rng.normal(0.88, 0.14, (N // 2, N // 2)), 1.0)
    gm_arr[:512, :512, 3] = np.clip(gm_arr[:512, :512, 3] * np.clip(speck, 0.55, 1.0), 0, 255)
    gm = Image.fromarray(gm_arr.astype(np.uint8), 'RGBA')
    gd = ImageDraw.Draw(gm)
    gd.rectangle([512 + 372, 72, 512 + 488, 104], fill=(238, 194, 48, 235))
    gd.rectangle([512 + 458, 72, 512 + 488, 440], fill=(238, 194, 48, 235))
    gd.rectangle([512 + 372, 408, 512 + 488, 440], fill=(238, 194, 48, 235))
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32) / 512.0
    t1 = np.exp(-0.5 * ((yy - 0.34) / 0.045) ** 2) + np.exp(-0.5 * ((yy - 0.66) / 0.045) ** 2)
    taper = np.sin(np.clip(xx, 0, 1) * np.pi) ** 0.6
    skid_a = np.clip(t1 * taper * 135.0, 0, 175).astype(np.uint8)
    gm_arr = np.array(gm, np.uint8)
    gm_arr[512:, :512, :3] = 22
    gm_arr[512:, :512, 3] = skid_a
    gm = Image.fromarray(gm_arr, 'RGBA')
    gd = ImageDraw.Draw(gm)
    gd.rectangle([520, 512 + 218, 1016, 512 + 294], fill=(236, 236, 230, 228))
    atomic_save_img(gm, TEX_OUT / 'srgb_spa_grid_marks.png')

    # Broadcast Jumbotron Video Screen (512x256, 100% original ApexFormula timing)
    vs = Image.new('RGB', (512, 256), (14, 18, 26))
    vd = ImageDraw.Draw(vs)
    vd.rectangle([8, 8, 503, 247], outline=(208, 36, 44), width=4)
    vd.rectangle([12, 12, 500, 62], fill=(22, 26, 36))
    vd.rectangle([12, 62, 500, 68], fill=(236, 192, 30))
    try:
        f_lg = ImageFont.truetype('arialbd.ttf', 28)
        f_md = ImageFont.truetype('arialbd.ttf', 20)
        f_sm = ImageFont.truetype('arial.ttf', 16)
    except Exception:
        f_lg = f_md = f_sm = ImageFont.load_default()
    vd.text((256, 37), 'SPA CIRCUIT   ARDENNES GP', fill=(244, 246, 250), anchor='mm', font=f_lg)
    for row_i, (pos_t, code_t, gap_t, col) in enumerate([
        ('1', 'ACRT  #01', '1:44.612', (208, 36, 44)),
        ('2', 'OCTA  #07', '+0.318', (48, 148, 224)),
        ('3', 'ZERI  #13', '+0.742', (230, 119, 62)),
        ('4', 'DEZX  #22', '+1.190', (203, 164, 78)),
    ]):
        ry = 86 + row_i * 38
        vd.rectangle([22, ry, 300, ry + 30], fill=(24, 30, 44))
        vd.rectangle([22, ry, 28, ry + 30], fill=col)
        vd.text((38, ry + 15), f'{pos_t}  {code_t}', fill=(238, 240, 244), anchor='lm', font=f_md)
        vd.text((290, ry + 15), gap_t, fill=(248, 214, 96), anchor='rm', font=f_sm)
    vd.rectangle([318, 86, 488, 232], fill=(20, 26, 38), outline=(72, 82, 102), width=2)
    vd.text((403, 112), 'LAP  32 / 44', fill=(240, 242, 246), anchor='mm', font=f_md)
    vd.text((403, 146), 'RAIDILLON  FAST', fill=(95, 235, 130), anchor='mm', font=f_sm)
    vd.text((403, 174), 'SPD 316 KM/H', fill=(110, 210, 245), anchor='mm', font=f_sm)
    vd.rectangle([332, 194, 474, 222], fill=(198, 40, 50))
    vd.text((403, 208), 'ACCERT ONE', fill=(246, 244, 238), anchor='mm', font=f_sm)
    atomic_save_img(vs, TEX_OUT / 'srgb_spa_video_screen.png')

    # Digital Marshal Flag Panel (256x256)
    fp = Image.new('RGB', (256, 256), (18, 20, 24))
    fd = ImageDraw.Draw(fp)
    fd.rectangle([16, 16, 239, 239], fill=(8, 12, 16), outline=(72, 76, 84), width=6)
    for y_led in range(34, 224, 14):
        for x_led in range(34, 224, 14):
            fd.ellipse([x_led - 4, y_led - 4, x_led + 4, y_led + 4], fill=(42, 236, 98))
    atomic_save_img(fp, TEX_OUT / 'srgb_spa_flag_panel.png')

    # Pit-Wall Strategy Stand (512x512)
    ps = Image.new('RGB', (512, 512), (24, 27, 32))
    pd = ImageDraw.Draw(ps)
    pd.rectangle([0, 0, 512, 140], fill=(214, 218, 224))
    pd.rectangle([0, 140, 512, 158], fill=(198, 36, 44))
    for k in range(4):
        mx = 24 + k * 120
        pd.rectangle([mx, 185, mx + 104, 265], fill=(12, 20, 34), outline=(92, 102, 118), width=3)
        pd.rectangle([mx + 8, 195, mx + 96, 212], fill=(32, 182, 224))
        pd.rectangle([mx + 8, 222, mx + 64, 234], fill=(236, 192, 48))
        pd.rectangle([mx + 8, 242, mx + 86, 254], fill=(78, 218, 132))
    pd.rectangle([0, 285, 512, 512], fill=(32, 35, 42))
    for k in range(0, 512, 128):
        pd.line([(k, 285), (k, 512)], fill=(58, 62, 72), width=4)
    atomic_save_img(ps, TEX_OUT / 'srgb_spa_pit_stand.png')


def paste_logo_centered(canvas: Image.Image, logo_path: Path, box, pad=10):
    x0, y0, x1, y1 = box
    bw, bh = (x1 - x0) - 2 * pad, (y1 - y0) - 2 * pad
    with Image.open(logo_path) as im:
        im = im.convert('RGBA')
        lw, lh = im.size
        s = min(bw / lw, bh / lh)
        nw, nh = max(1, int(round(lw * s))), max(1, int(round(lh * s)))
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        px = x0 + (x1 - x0 - nw) // 2
        py = y0 + (y1 - y0 - nh) // 2
        canvas.alpha_composite(im, (px, py))


def make_sponsor_banners():
    """Generate clean RGBA sponsor banners & bridge panels using ONLY official ApexFormula sponsors."""
    lg = RES / 'sponsors' / 'logos'
    atlas = Image.new('RGBA', (1024, 1024), (12, 14, 18, 255))
    d = ImageDraw.Draw(atlas)

    rows = [
        # Row 0: OctaDezx Deep Navy
        ((7, 27, 79, 255), (100, 169, 228, 255), [
            (lg / 'in_game_rgba/Logo_OctaDezx.png', 0.04, 0.46),
            (lg / 'in_game_rgba/Logo_OctaDezx.png', 0.54, 0.96),
        ]),
        # Row 1: Zeriotic Obsidian & Signal Orange
        ((12, 12, 14, 255), (230, 119, 62, 255), [
            (lg / 'in_game_rgba/Logo_Zeriotic.png', 0.04, 0.46),
            (lg / 'in_game_rgba/Logo_Zeriotic.png', 0.54, 0.96),
        ]),
        # Row 2: Dezxcorp Ardennes Slate & Heritage Gold
        ((28, 32, 38, 255), (203, 164, 78, 255), [
            (lg / 'transparent_brand_color/dezxcorp_eagle_gold.png', 0.05, 0.20),
            (lg / 'in_game_rgba/Logo_Dezxcorp.png', 0.24, 0.76),
            (lg / 'transparent_brand_color/dezxcorp_eagle_gold.png', 0.80, 0.95),
        ]),
        # Row 3: Mozzart.tech Ardennes Pine Dark & Teal
        ((14, 34, 32, 255), (84, 178, 192, 255), [
            (lg / 'transparent_white/mozzart_firesmile_white.png', 0.04, 0.16),
            (lg / 'in_game_rgba/SponsorMozzartTech.png', 0.19, 0.81),
            (lg / 'transparent_white/mozzart_firesmile_white.png', 0.84, 0.96),
        ]),
        # Row 4: Accert One Belgian Crimson & Gold Trim
        ((194, 30, 38, 255), (238, 196, 40, 255), [
            (lg / 'in_game_rgba/Logo_Wordmark.png', 0.14, 0.86),
        ]),
        # Row 5: OctaDezx Warm Cream & Navy
        ((240, 237, 228, 255), (7, 27, 79, 255), [
            (lg / 'transparent_brand_color/octadezx_mark_navy.png', 0.06, 0.18),
            (lg / 'transparent_brand_color/octadezx_word_navy.png', 0.22, 0.76),
            (lg / 'transparent_brand_color/octadezx_mark_navy.png', 0.82, 0.94),
        ]),
        # Row 6: Zeriotic Steel Cobalt & White
        ((18, 92, 148, 255), (241, 244, 247, 255), [
            (lg / 'in_game_rgba/Logo_Zeriotic.png', 0.05, 0.46),
            (lg / 'in_game_rgba/Logo_Zeriotic.png', 0.54, 0.95),
        ]),
        # Row 7: Accert One Matte Charcoal & Crimson // Marks
        ((24, 22, 22, 255), (198, 40, 50, 255), [
            (lg / 'in_game_rgba/UI_Logo_AccertOne.png', 0.06, 0.18),
            (lg / 'in_game_rgba/Logo_Wordmark.png', 0.22, 0.78),
            (lg / 'in_game_rgba/UI_Logo_AccertOne.png', 0.82, 0.94),
        ]),
    ]

    for k, (bg, acc, items) in enumerate(rows):
        y0, y1 = k * 128, (k + 1) * 128
        d.rectangle([0, y0, 1024, y1], fill=bg)
        d.rectangle([0, y0, 1024, y0 + 5], fill=acc)
        d.rectangle([0, y1 - 5, 1024, y1], fill=acc)
        for sx in (256, 512, 768):
            d.line([(sx, y0 + 6), (sx, y1 - 6)], fill=(bg[0] // 2 + 20, bg[1] // 2 + 20, bg[2] // 2 + 20, 255), width=2)
        for lp, fx0, fx1 in items:
            if lp.exists():
                paste_logo_centered(atlas, lp, (int(fx0 * 1024), y0 + 10, int(fx1 * 1024), y1 - 10), pad=6)

    atomic_save_img(atlas.convert('RGB'), TEX_OUT / 'srgb_spa_banners.png')

    # 4-row Overhead Bridge Atlas (1024x512)
    br = Image.new('RGBA', (1024, 512), (14, 16, 20, 255))
    bd = ImageDraw.Draw(br)
    bridge_rows = [
        ((7, 27, 79, 255), (100, 169, 228, 255), [
            (lg / 'in_game_rgba/Logo_OctaDezx.png', 0.14, 0.86),
        ]),
        ((12, 12, 14, 255), (230, 119, 62, 255), [
            (lg / 'in_game_rgba/Logo_Zeriotic.png', 0.14, 0.86),
        ]),
        ((28, 32, 38, 255), (203, 164, 78, 255), [
            (lg / 'transparent_brand_color/dezxcorp_eagle_gold.png', 0.10, 0.22),
            (lg / 'in_game_rgba/Logo_Dezxcorp.png', 0.24, 0.76),
            (lg / 'transparent_brand_color/dezxcorp_eagle_gold.png', 0.78, 0.90),
        ]),
        ((24, 22, 22, 255), (198, 40, 50, 255), [
            (lg / 'in_game_rgba/UI_Logo_AccertOne.png', 0.10, 0.22),
            (lg / 'in_game_rgba/Logo_Wordmark.png', 0.24, 0.78),
            (lg / 'in_game_rgba/UI_Logo_AccertOne.png', 0.80, 0.90),
        ]),
    ]
    for k, (bg, acc, items) in enumerate(bridge_rows):
        y0, y1 = k * 128, (k + 1) * 128
        bd.rectangle([0, y0, 1024, y1], fill=bg)
        bd.rectangle([0, y0, 1024, y0 + 6], fill=acc)
        bd.rectangle([0, y1 - 6, 1024, y1], fill=acc)
        for lp, fx0, fx1 in items:
            if lp.exists():
                paste_logo_centered(br, lp, (int(fx0 * 1024), y0 + 12, int(fx1 * 1024), y1 - 12), pad=6)
    atomic_save_img(br.convert('RGB'), TEX_OUT / 'srgb_spa_bridge_banners.png')

    # Paddock Team Transporter / Motorhome Livery Atlas (1024x512, 4 team bands)
    tr = Image.new('RGBA', (1024, 512), (24, 28, 34, 255))
    td = ImageDraw.Draw(tr)
    for k, (bg, acc, lp_rel) in enumerate([
        ((22, 26, 34, 255), (198, 40, 50, 255), 'in_game_rgba/Logo_Wordmark.png'),
        ((10, 32, 82, 255), (100, 169, 228, 255), 'in_game_rgba/Logo_OctaDezx.png'),
        ((16, 16, 18, 255), (230, 119, 62, 255), 'in_game_rgba/Logo_Zeriotic.png'),
        ((32, 36, 42, 255), (203, 164, 78, 255), 'in_game_rgba/Logo_Dezxcorp.png'),
    ]):
        y0, y1 = k * 128, (k + 1) * 128
        td.rectangle([0, y0, 1024, y1], fill=bg)
        td.rectangle([0, y0 + 96, 1024, y0 + 106], fill=acc)
        td.rectangle([18, y0 + 14, 92, y0 + 84], fill=(42, 56, 72, 255))  # cab windshield look
        lp = lg / lp_rel
        if lp.exists():
            paste_logo_centered(tr, lp, (180, y0 + 16, 860, y0 + 90), pad=6)
    atomic_save_img(tr.convert('RGB'), TEX_OUT / 'srgb_spa_truck_livery.png')


def make_architectural_textures():
    """Generate photorealistic 2K Belgian Ardennes architecture, Pit Garages, Slate Roofs, Timber + Normals."""
    rng = np.random.default_rng(1950)
    N = 2048
    n_floors, n_bays = 4, 8
    fw, fh = N // n_bays, N // n_floors
    fine = gaussian_filter(rng.normal(0.0, 6.0, (N, N)), 1.2, mode='wrap')
    rain_streak = gaussian_filter(rng.normal(0.0, 9.0, (1, N)), 5.0, mode='wrap')

    # 1. Modern European Circuit Paddock / Raidillon Facade (Dark Anodized Steel + Cedar Louvers + Glass)
    alb = np.full((N, N, 3), [74, 78, 84], np.float32) + fine[..., None] * 0.7 + rain_streak[..., None] * 0.35
    hgt = np.full((N, N), 0.74, np.float32)
    for fl in range(n_floors):
        y0 = fl * fh
        alb[y0:y0 + 18, :, :] = [52, 56, 62]
        hgt[y0:y0 + 18, :] = 0.88
        alb[y0 + 18:y0 + 144, :, :] = [132, 92, 58]  # warm cedar fascia cladding
        for sx in range(0, N, 12):
            alb[y0 + 18:y0 + 144, sx:sx + 3, :] *= 0.80
            hgt[y0 + 18:y0 + 144, sx:sx + 3] = 0.60
        alb[y0 + 142:y0 + 164, :, :] = [168, 174, 182]
        hgt[y0 + 142:y0 + 164, :] = 0.96
        for bx in range(n_bays):
            x0 = bx * fw
            wx0, wx1 = x0 + 16, x0 + fw - 16
            wy0, wy1 = y0 + 168, y0 + fh - 22
            lit = (fl * 13 + bx * 7) % 5 in (1, 3)
            pane = np.array([64, 76, 82] if lit else [24, 40, 56], np.float32)
            win = pane[None, None, :] * np.linspace(0.90, 1.12, wy1 - wy0)[:, None, None]
            if lit:
                win[35:-25, 22:-22, :] += np.array([32, 22, 10], np.float32)
            alb[wy0:wy1, wx0:wx1, :] = win
            hgt[wy0:wy1, wx0:wx1] = 0.14
            for sub in range(1, 4):
                mx = wx0 + (wx1 - wx0) * sub // 4
                alb[wy0:wy1, mx - 3:mx + 3, :] = [38, 42, 48]
                hgt[wy0:wy1, mx - 3:mx + 3] = 0.40
    atomic_save_img(Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_facade_modern_2k.png')
    atomic_save_img(height_to_normal(hgt, strength=4.2), TEX_OUT / 'linear_spa_facade_modern_n_2k.png')

    # 2. Historic Endurance Pit & Ardennes Red-Brick + Bluestone Masonry Facade (2048x2048)
    eb = np.full((N, N, 3), [138, 66, 52], np.float32) + fine[..., None] * 1.4
    eh = np.full((N, N), 0.78, np.float32)
    # Brick courses
    for row in range(0, N, 24):
        eb[row:row + 3, :, :] = [164, 156, 144]
        eh[row:row + 3, :] = 0.56
        off = 32 if (row // 24) % 2 else 0
        for cx_ in range(off, N, 64):
            eb[row:min(N, row + 24), cx_:cx_ + 3, :] = [158, 150, 138]
            eh[row:min(N, row + 24), cx_:cx_ + 3] = 0.58
    for fl in range(n_floors):
        y0 = fl * fh
        # Belgian bluestone cornice band
        eb[y0:y0 + 34, :, :] = [92, 98, 106]
        eh[y0:y0 + 34, :] = 0.90
        for bx in range(n_bays):
            x0 = bx * fw
            wx0, wx1 = x0 + 34, x0 + fw - 34
            wy0, wy1 = y0 + 130, y0 + fh - 38
            # Bluestone lintel & sill
            eb[wy0 - 18:wy0, wx0 - 10:wx1 + 10, :] = [86, 92, 100]
            eh[wy0 - 18:wy0, wx0 - 10:wx1 + 10] = 0.92
            eb[wy1:wy1 + 14, wx0 - 8:wx1 + 8, :] = [86, 92, 100]
            eh[wy1:wy1 + 14, wx0 - 8:wx1 + 8] = 0.88
            # Traditional white-mullioned multi-pane windows (or heritage garage shutter on floor 3)
            if fl == n_floors - 1:
                eb[wy0:wy1 + 38, wx0 - 10:wx1 + 10, :] = [34, 48, 38]
                for sy in range(wy0, wy1 + 38, 16):
                    eb[sy:sy + 3, wx0 - 10:wx1 + 10, :] = [24, 34, 28]
                    eh[sy:sy + 3, wx0 - 10:wx1 + 10] = 0.40
            else:
                eb[wy0:wy1, wx0:wx1, :] = [28, 38, 48] if (fl + bx) % 3 else [68, 64, 52]
                eh[wy0:wy1, wx0:wx1] = 0.16
                eb[wy0:wy1, wx0:wx0 + 8, :] = [224, 222, 214]
                eb[wy0:wy1, wx1 - 8:wx1, :] = [224, 222, 214]
                mid_x = (wx0 + wx1) // 2
                mid_y = (wy0 + wy1) // 2
                eb[wy0:wy1, mid_x - 4:mid_x + 4, :] = [224, 222, 214]
                eb[mid_y - 4:mid_y + 4, wx0:wx1, :] = [224, 222, 214]
    atomic_save_img(Image.fromarray(np.clip(eb, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_facade_endurance_2k.png')
    atomic_save_img(height_to_normal(eh, strength=4.2), TEX_OUT / 'linear_spa_facade_endurance_n_2k.png')

    # 3. Ardennes Quarry Stone & Plaster Chalet Facade (2048x2048)
    qa = np.full((N, N, 3), [176, 170, 158], np.float32) + fine[..., None] * 1.5
    qh = np.full((N, N), 0.78, np.float32)
    for row in range(0, N, 48):
        qa[row:row + 4, :, :] *= 0.74
        qh[row:row + 4, :] = 0.52
        off = 96 if (row // 48) % 2 else 0
        for cx_ in range(off, N, 192):
            qa[row:min(N, row + 48), cx_:cx_ + 4, :] *= 0.78
            qh[row:min(N, row + 48), cx_:cx_ + 4] = 0.55
            shade_blk = 0.90 + 0.18 * rng.random()
            qa[row:min(N, row + 48), cx_:min(N, cx_ + 192), :] *= shade_blk
    for fl in range(n_floors):
        y0 = fl * fh
        for bx in range(n_bays):
            x0 = bx * fw
            wx0, wx1 = x0 + 44, x0 + fw - 44
            wy0, wy1 = y0 + 150, y0 + fh - 52
            qa[wy0:wy1, wx0:wx1, :] = [26, 36, 46] if (fl + bx) % 2 else [58, 56, 48]
            qh[wy0:wy1, wx0:wx1] = 0.14
            # Timber shutters beside window
            qa[wy0:wy1, wx0 - 26:wx0, :] = [74, 48, 32]
            qa[wy0:wy1, wx1:wx1 + 26, :] = [74, 48, 32]
            qh[wy0:wy1, wx0 - 26:wx0] = 0.86
            qh[wy0:wy1, wx1:wx1 + 26] = 0.86
    atomic_save_img(Image.fromarray(np.clip(qa, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_facade_quarry_2k.png')
    atomic_save_img(height_to_normal(qh, strength=4.2), TEX_OUT / 'linear_spa_facade_quarry_n_2k.png')

    # 4. Belgian Blue-Grey Slate Roof Shingles (1024x1024) + Normal
    T = 1024
    sl = np.full((T, T, 3), [66, 74, 84], np.float32) + fine[:T, :T, None] * 0.9
    sh = np.full((T, T), 0.65, np.float32)
    for row in range(0, T, 32):
        # Overlapping bottom edge shadow of each slate course
        sl[row:row + 4, :, :] *= 0.68
        sh[row:row + 4, :] = 0.34
        off = 32 if (row // 32) % 2 else 0
        for cx_ in range(off, T, 64):
            sl[row:min(T, row + 32), cx_:cx_ + 2, :] *= 0.74
            sh[row:min(T, row + 32), cx_:cx_ + 2] = 0.42
            v_sh = 0.90 + 0.18 * rng.random()
            sl[row:min(T, row + 32), cx_:min(T, cx_ + 64), :] *= v_sh
    atomic_save_img(Image.fromarray(np.clip(sl, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_slate_roof.png')
    atomic_save_img(height_to_normal(sh, strength=3.4), TEX_OUT / 'linear_spa_slate_roof_n.png')

    # 5. Laminated Ardennes Timber Cladding / Canopy Soffit (1024x1024) + Normal
    tb = np.full((T, T, 3), [148, 102, 62], np.float32)
    grain_x = gaussian_filter(rng.normal(0.0, 9.0, (T, 16)), 1.0)
    grain_full = np.repeat(grain_x, T // 16, axis=1)
    tb += grain_full[..., None] * np.array([0.8, 0.6, 0.4])
    th_ = np.full((T, T), 0.72, np.float32)
    for plank in range(0, T, 64):
        tb[plank:plank + 3, :, :] *= 0.62
        th_[plank:plank + 3, :] = 0.32
        tb[plank:min(T, plank + 64), :, :] *= (0.90 + 0.18 * rng.random())
    atomic_save_img(Image.fromarray(np.clip(tb, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_timber.png')
    atomic_save_img(height_to_normal(th_, strength=3.0), TEX_OUT / 'linear_spa_timber_n.png')

    # 6. Curtain-Wall Tower / Race Control Glass (1024x1024) + Normal
    ta = np.full((T, T, 3), [28, 46, 68], np.float32)
    th = np.full((T, T), 0.16, np.float32)
    for fy in range(0, T, 128):
        ta[fy:fy + 18, :, :] = [148, 158, 170]
        th[fy:fy + 18, :] = 0.84
        for mx in range(0, T, 64):
            lit = ((fy // 128) * 5 + (mx // 64) * 9) % 5 == 1
            ta[fy + 18:fy + 128, mx + 4:mx + 60, :] = [88, 108, 124] if lit else [26, 46, 66]
            ta[fy + 18:fy + 128, mx:mx + 4, :] = [34, 42, 52]
            th[fy + 18:fy + 128, mx:mx + 4] = 0.48
    atomic_save_img(Image.fromarray(np.clip(ta, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_tower_glass.png')
    atomic_save_img(height_to_normal(th, strength=3.4), TEX_OUT / 'linear_spa_tower_glass_n.png')

    # 7. Modern European F1 Pit Garage Facade (2048x1024, 3 bays wide) + Normal
    GW, GH = 2048, 1024
    g_grain = gaussian_filter(rng.normal(0.0, 5.5, (GH, GW)), 1.1, mode='wrap')
    pg = np.full((GH, GW, 3), [172, 178, 186], np.float32) + g_grain[..., None]
    ph = np.full((GH, GW), 0.78, np.float32)
    bay_w = GW // 3
    team_accents = [(198, 34, 42), (18, 134, 192), (236, 188, 34)]
    pg[:166, :, :] = np.array([186, 192, 198], np.float32) + g_grain[:166, :, None] * 0.7
    ph[:166, :] = 0.90
    pg[166:194, :, :] = [22, 26, 32]
    ph[166:194, :] = 0.52

    for b in range(3):
        bx = b * bay_w
        acc_c = np.array(team_accents[b % len(team_accents)], np.float32)
        pg[120:136, bx + 20:bx + bay_w - 20, :] = acc_c
        pg[194:, bx:bx + 48, :] = np.array([162, 168, 176], np.float32) + g_grain[194:, bx:bx + 48, None]
        pg[194:, bx + bay_w - 48:bx + bay_w, :] = np.array([162, 168, 176], np.float32) + g_grain[194:, bx + bay_w - 48:bx + bay_w, None]
        pg[194:, bx + 42:bx + 48, :] *= 0.76
        pg[194:, bx + bay_w - 48:bx + bay_w - 42, :] *= 0.76
        ph[194:, bx:bx + 48] = 0.88
        ph[194:, bx + bay_w - 48:bx + bay_w] = 0.88

        ix0, ix1 = bx + 48, bx + bay_w - 48
        shutter_y1 = 276
        pg[194:shutter_y1, ix0:ix1, :] = [52, 56, 62]
        for sy in range(200, shutter_y1, 14):
            pg[sy:sy + 4, ix0:ix1, :] = [32, 36, 42]
            ph[sy:sy + 4, ix0:ix1] = 0.42
        pg[shutter_y1:shutter_y1 + 26, ix0:ix1, :] *= 0.55

        iy0, iy1 = shutter_y1, GH - 8
        ceil_y1 = iy0 + 170
        for yy_i in range(iy0, ceil_y1):
            t_c = (yy_i - iy0) / max(1, ceil_y1 - iy0)
            pg[yy_i, ix0:ix1, :] = np.array([74, 78, 86]) * (1.0 - 0.35 * t_c)
        for lx in range(ix0 + 58, ix1 - 80, 130):
            pg[iy0 + 38:iy0 + 96, lx:lx + 64, :] = [214, 228, 242]
            pg[iy0 + 106:iy0 + 148, lx + 12:lx + 52, :] = [168, 184, 202]

        back_y0, back_y1 = ceil_y1, iy1 - 245
        pg[back_y0:back_y1, ix0:ix1, :] = [36, 40, 48]
        pg[back_y0 + 35:back_y1 - 25, ix0 + 68:ix1 - 68, :] = [48, 52, 60]
        pg[back_y1 - 125:back_y1 - 115, ix0 + 76:ix1 - 76, :] = acc_c
        pg[back_y0 + 55:back_y0 + 125, ix0 + 115:ix0 + 235, :] = [28, 136, 184]
        pg[back_y0 + 55:back_y0 + 125, ix1 - 235:ix1 - 115, :] = [28, 136, 184]
        cx_g = (ix0 + ix1) // 2
        pg[back_y0 + 45:back_y1, cx_g - 38:cx_g + 38, :] = [20, 22, 26]

        fl_h = iy1 - back_y1
        for yy_f in range(back_y1, iy1):
            tf = (yy_f - back_y1) / max(1, fl_h)
            pg[yy_f, ix0:ix1, :] = np.array([104, 110, 118]) + tf * np.array([34, 34, 34]) + g_grain[yy_f, ix0:ix1, None] * 0.5
        for fx_t in range(ix0 + 96, ix1 - 40, 96):
            pg[back_y1:iy1, fx_t:fx_t + 2, :] *= 0.85
        pg[back_y1 + 40:iy1 - 30, cx_g - 150:cx_g + 150, :] += 14.0
        ph[iy0:iy1, ix0:ix1] = 0.14

    atomic_save_img(Image.fromarray(np.clip(pg, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_pit_garage_2k.png')
    atomic_save_img(height_to_normal(ph, strength=4.2), TEX_OUT / 'linear_spa_pit_garage_n_2k.png')

    # 8. Corrugated Roof Membrane (1024x1024) + Normal
    rf = np.full((T, T, 3), [128, 132, 136], np.float32)
    rf_n = gaussian_filter(rng.normal(0.0, 6.5, (T, T)), 1.4, mode='wrap')
    rf += rf_n[..., None]
    rh = np.clip(0.5 + rf_n * 0.02, 0.0, 1.0)
    for k in range(0, T, 128):
        rf[k:k + 4, :, :] *= 0.78
        rf[:, k:k + 4, :] *= 0.80
        rh[k:k + 4, :] = 0.35
        rh[:, k:k + 4] = 0.35
    atomic_save_img(Image.fromarray(np.clip(rf, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_roof_membrane.png')
    atomic_save_img(height_to_normal(rh, strength=2.8), TEX_OUT / 'linear_spa_roof_membrane_n.png')


def main():
    TEX_OUT.mkdir(parents=True, exist_ok=True)
    # 1. Reused road & barrier textures
    copy_resized(RES / 'track_materials/road_and_surfaces/linear_austin_asphalt_n.png', TEX_OUT / 'linear_spa_asphalt_n.png', 1024, mode='RGB')
    copy_resized(RES / 'track_materials/road_and_surfaces/srgb_monaco_street_asphalt.png', TEX_OUT / 'srgb_spa_street_asphalt.png', 1024)
    copy_resized(RES / 'track_materials/road_and_surfaces/srgb_monaco_street_asphalt.png', TEX_OUT / 'srgb_spa_pit_asphalt.png', 1024, tint_rgb=(0.94, 0.96, 1.0))
    copy_resized(RES / 'track_materials/road_and_surfaces/srgb_monaco_concrete.png', TEX_OUT / 'srgb_spa_concrete.png', 1024)
    # Add architectural precast formwork panel seams & tie-rod dots for grandstand podiums, risers & walls
    with Image.open(TEX_OUT / 'srgb_spa_concrete.png') as ci:
        ca = np.asarray(ci.convert('RGB'), np.float32)
    for y_s in range(0, 1024, 128):
        ca[y_s:min(1024, y_s + 3), :, :] *= 0.84
    for x_s in range(0, 1024, 256):
        ca[:, x_s:min(1024, x_s + 3), :] *= 0.86
    for y_t in range(64, 1024, 128):
        for x_t in range(64, 1024, 128):
            ca[y_t - 3:y_t + 3, x_t - 3:x_t + 3, :] *= 0.72
    atomic_save_img(Image.fromarray(np.clip(ca, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_spa_concrete.png')
    copy_resized(RES / 'track_materials/road_and_surfaces/srgb_monaco_pavement.png', TEX_OUT / 'srgb_spa_pavement.png', 1024)
    copy_resized(RES / 'track_materials/road_and_surfaces/linear_monaco_pavement_n.png', TEX_OUT / 'linear_spa_pavement_n.png', 1024, mode='RGB')

    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_singapore_barrier_concrete.png', TEX_OUT / 'srgb_spa_barrier_concrete.png', 1024)
    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_monaco_armco.png', TEX_OUT / 'srgb_spa_armco.png', 1024)
    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_austin_block_barrier.png', TEX_OUT / 'srgb_spa_block_barrier.png', 1024)
    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_singapore_fence.png', TEX_OUT / 'srgb_spa_fence.png', 1024)
    bleed_rgba(TEX_OUT / 'srgb_spa_fence.png')

    copy_resized(RES / 'track_materials/crowds_and_buildings/srgb_crowd_atlas_2k.png', TEX_OUT / 'srgb_spa_crowd_2k.png', 2048)
    bleed_rgba(TEX_OUT / 'srgb_spa_crowd_2k.png')
    copy_resized(RES / 'track_materials/crowds_and_buildings/srgb_facade_trim_2k.png', TEX_OUT / 'srgb_spa_facade_trim_2k.png', 2048)
    copy_resized(RES / 'track_materials/crowds_and_buildings/linear_facade_trim_n_2k.png', TEX_OUT / 'linear_spa_facade_trim_n_2k.png', 2048, mode='RGB')
    copy_resized(RES / 'track_materials/crowds_and_buildings/srgb_grandstand_seats.png', TEX_OUT / 'srgb_spa_grandstand_seats.png', 1024)

    copy_resized(RES / 'track_materials/pit_lane/pit_attenuator.png', TEX_OUT / 'srgb_spa_pit_attenuator.png', 1024)
    copy_resized(RES / 'track_materials/pit_lane/pit_sign_80.png', TEX_OUT / 'srgb_spa_pit_sign_80.png', 1024)

    # 2. Extract 2K Monza lush 3D temperate tree & prop kit textures
    extract_glb_images(RES / 'trees/blender_3d_trees/trees_temperate_monza.glb', {
        'srgb_monza_nature_foliage_2k.png': ('srgb_spa_veg_foliage_2k.png', 2048),
        'srgb_monza_bark_2k.png': ('srgb_spa_veg_bark_2k.png', 2048),
        'linear_monza_bark_n_2k.png': ('linear_spa_veg_bark_n_2k.png', 2048),
    })
    calibrate_forest_foliage(TEX_OUT / 'srgb_spa_veg_foliage_2k.png')
    extract_glb_images(RES / 'props/trackside_furniture.glb', {
        'srgb_austin_trackside_kit.png': ('srgb_spa_trackkit.png', 1024),
    })

    # 3. Signature Spa-Francorchamps PBR textures
    make_road_kerb_gravel()
    make_meadow_forest_water()
    make_startline_pit_props()
    make_sponsor_banners()
    make_architectural_textures()

    files = sorted(TEX_OUT.glob('*.png'))
    print(f'Generated {len(files)} textures in {TEX_OUT}')


if __name__ == '__main__':
    main()
