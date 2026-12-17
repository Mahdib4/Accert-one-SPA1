#!/usr/bin/env python3
"""Suzuka Circuit (SuzukaCircuit, Japan) PBR texture generator & repo asset adaptor.

Builds all external textures in SourceData/SuzukaCircuit/build/textures/:
  - High-contrast Japanese raceway asphalt + normal, Red-White Suzuka kerbs, Green astroturf runoff strips
  - Light-tan raked Suzuka gravel beds + furrow normal map, Crossover concrete tunnel wall
  - Extracts 2K temperate pine/cedar/maple/oak foliage & bark + normal from trees_temperate_silverstone.glb
  - 2K Modern White/Glass Japanese Paddock & Control Tower facade, Concrete Panel facade, Mie Tiled Roof + normals
  - 2K 3-Bay F1 Pit Garages + Ferris Wheel gondolas + 'SUZUKA CIRCUIT JAPAN GP' Jumbotron + ApexFormula sponsors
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
from suzuka_geo import BUILD, PIPELINE_DIR  # noqa: E402

RES = PIPELINE_DIR / 'Resources' / 'assets'
TEX_OUT = BUILD / 'textures'


def atomic_save_img(img: Image.Image, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.png')
    img.save(tmp, 'PNG', optimize=False)
    os.replace(tmp, path)


def height_to_normal(height_2d: np.ndarray, strength: float = 3.2) -> Image.Image:
    h = np.asarray(height_2d, np.float32)
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx, ny, nz = -dx, dy, np.ones_like(h)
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
    arr = np.asarray(Image.open(path).convert('RGBA'), np.uint8)
    rgb = arr[..., :3].astype(np.float32)
    alpha = arr[..., 3]
    vis = alpha > 16
    if vis.any():
        rgb[..., 0] = np.where(vis, rgb[..., 0] * 0.94, rgb[..., 0])
        rgb[..., 1] = np.where(vis, np.minimum(255.0, rgb[..., 1] * 1.04), rgb[..., 1])
    atomic_save_img(Image.fromarray(np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), alpha]), 'RGBA'), path)
    bleed_rgba(path)


def make_road_kerb_gravel():
    # 1. Crisp medium-dark Suzuka asphalt with sharp 15 cm white track-edge lines
    src = RES / 'track_materials' / 'road_and_surfaces' / 'srgb_silverstone_track_asphalt.png'
    im = Image.open(src).convert('RGB').resize((1024, 1024), Image.Resampling.LANCZOS)
    arr = np.asarray(im, np.float32) * np.array([0.92, 0.93, 0.96])
    edge_px = int(round(1024 * 0.015))
    arr[:, :edge_px, :] = [238, 238, 236]
    arr[:, 1024 - edge_px:, :] = [238, 238, 236]
    arr[:, edge_px, :] = arr[:, edge_px, :] * 0.5 + np.array([119, 119, 118], np.float32)
    arr[:, 1023 - edge_px, :] = arr[:, 1023 - edge_px, :] * 0.5 + np.array([119, 119, 118], np.float32)
    atomic_save_img(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_track_asphalt.png')

    # 2. Photo-Real Stepped FIA Suzuka Red & Pure White Kerb (512x512 based on Silverstone FIA kerb texture)
    src_k = RES / 'track_materials' / 'kerbs_and_barriers' / 'srgb_silverstone_kerb.png'
    k_raw = np.asarray(Image.open(src_k).convert('RGB').resize((512, 512), Image.Resampling.LANCZOS), np.float32)
    # Preserve weathered rubber & paint grain from Silverstone kerb while shifting blocks cleanly to Suzuka Crimson & Off-White
    k_lum = (0.3 * k_raw[..., 0] + 0.59 * k_raw[..., 1] + 0.11 * k_raw[..., 2]) / 255.0
    is_dark = (k_raw[..., 0] > 95) & (k_raw[..., 1] < 95)
    H, W = 512, 512
    k_arr = np.zeros((H, W, 3), np.float32)
    # Top half crimson (#CE1E26), bottom half crisp off-white (#F1F0EA) modulated by natural grain
    grain_k = np.clip(0.84 + 0.28 * (k_lum - k_lum.mean() + 0.5), 0.72, 1.06)[..., None]
    k_arr[:H // 2, :, :] = np.array([206.0, 30.0, 38.0], np.float32) * grain_k[:H // 2]
    k_arr[H // 2:, :, :] = np.array([241.0, 240.0, 234.0], np.float32) * grain_k[H // 2:]
    k_arr[:, int(W * 0.85):, :] = np.array([58.0, 62.0, 68.0], np.float32) * grain_k[:, int(W * 0.85):]
    rng = np.random.default_rng(1962)
    u = np.linspace(0, 1, W)[None, :, None]
    scuff = np.exp(-0.5 * ((u - 0.16) / 0.10) ** 2) * 26.0
    atomic_save_img(Image.fromarray(np.clip(k_arr - scuff, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_kerb.png')

    # Anti-cut Sausage Kerb (Monza FIA yellow-red/white sausage kerb asset)
    copy_resized(RES / 'track_materials' / 'kerbs_and_barriers' / 'srgb_monza_sausage_kerb.png',
                 TEX_OUT / 'srgb_suzuka_sausage_kerb.png', 512)

    # 3. Dark Runoff Asphalt + Suzuka Emerald-Green Astroturf Verge Stripe
    src_r = RES / 'track_materials' / 'road_and_surfaces' / 'srgb_silverstone_runoff.png'
    im_r = Image.open(src_r).convert('RGB').resize((1024, 1024), Image.Resampling.LANCZOS)
    gray = np.asarray(im_r, np.float32).mean(axis=2) / 255.0
    grain = 0.86 + 0.28 * (gray - gray.mean() + 0.5)
    dark_tarmac = np.array([54.0, 58.0, 64.0], np.float32)[None, None, :] * grain[..., None]
    dark_tarmac += rng.normal(0.0, 3.8, (1024, 1024, 1)).astype(np.float32)
    atomic_save_img(Image.fromarray(np.clip(dark_tarmac, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_runoff_dark.png')

    # Signature Suzuka bright green astroturf strip with white outer painted edge
    turf = np.full((512, 512, 3), [42, 146, 68], np.float32)
    turf += gaussian_filter(rng.normal(0.0, 8.0, (512, 512)), 1.0)[..., None] * np.array([0.4, 1.0, 0.5])
    turf[:, -18:, :] = [238, 240, 236]
    turf[:, :12, :] = [52, 56, 62]
    atomic_save_img(Image.fromarray(np.clip(turf, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_runoff_stripe.png')

    # 4. Photo-Real Raked Light-Tan/Grey Suzuka Gravel Traps (1024x1024) + Furrow Normal
    src_g = RES / 'track_materials' / 'road_and_surfaces' / 'srgb_monza_gravel.png'
    with Image.open(src_g) as gi:
        gi = gi.convert('RGB').resize((1024, 1024), Image.Resampling.LANCZOS)
        g_arr = np.asarray(gi, np.float32) * np.array([1.14, 1.11, 1.04])
    yy, _ = np.mgrid[0:1024, 0:1024].astype(np.float32)
    furrow = 0.5 + 0.5 * np.sin((yy / 1024.0) * 34.0 * 2.0 * np.pi)
    pebble_h = g_arr.mean(axis=2) / 255.0
    g_arr *= (0.93 + 0.12 * furrow)[..., None]
    gh_field = np.clip(0.55 * pebble_h + 0.45 * furrow, 0.0, 1.0)
    atomic_save_img(Image.fromarray(np.clip(g_arr, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_gravel.png')
    atomic_save_img(height_to_normal(gh_field, strength=4.5), TEX_OUT / 'linear_suzuka_gravel_n.png')

    # 5. Photo-Real Cast Concrete Crossover Underpass Tunnel Wall (Monaco tunnel wall + crimson warning stripe)
    src_tw = RES / 'track_materials' / 'kerbs_and_barriers' / 'srgb_monaco_tunnel_wall.png'
    tw = np.asarray(Image.open(src_tw).convert('RGB').resize((512, 512), Image.Resampling.LANCZOS), np.float32)
    tw[-24:, :, :] = [206, 30, 38]
    tw[-32:-24, :, :] = [238, 238, 234]
    atomic_save_img(Image.fromarray(np.clip(tw, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_tunnel_wall.png')


def make_meadow_forest_water():
    # Sunlit vibrant Japanese grass & woodland lawn greens (avoiding dark muddy terrain)
    copy_resized(RES / 'track_materials/grass_and_ground/srgb_silverstone_grass.png',
                 TEX_OUT / 'srgb_suzuka_grass.png', 1024, tint_rgb=(1.22, 1.30, 1.12))
    copy_resized(RES / 'track_materials/grass_and_ground/linear_silverstone_grass_normal.png',
                 TEX_OUT / 'linear_suzuka_grass_n.png', 1024, mode='RGB')
    copy_resized(RES / 'track_materials/grass_and_ground/srgb_monza_forest_floor.png',
                 TEX_OUT / 'srgb_suzuka_forest_floor.png', 1024, tint_rgb=(1.12, 1.24, 1.02))
    copy_resized(RES / 'track_materials/grass_and_ground/linear_monza_forest_floor_normal.png',
                 TEX_OUT / 'linear_suzuka_forest_floor_n.png', 1024, mode='RGB')
    copy_resized(RES / 'track_materials/grass_and_ground/srgb_monza_backdrop_woods.png',
                 TEX_OUT / 'srgb_suzuka_backdrop_woods.png', 1024, tint_rgb=(1.12, 1.20, 1.04))
    copy_resized(RES / 'track_materials/grass_and_ground/srgb_monaco_water.png',
                 TEX_OUT / 'srgb_suzuka_water.png', 1024, tint_rgb=(0.95, 1.12, 1.18))
    copy_resized(RES / 'track_materials/grass_and_ground/linear_water_normal.png',
                 TEX_OUT / 'linear_suzuka_water_n.png', 1024, mode='RGB')


def make_startline_pit_props():
    arr = np.zeros((512, 512, 3), np.uint8)
    sq = 64
    for r in range(512 // sq):
        for c in range(512 // sq):
            arr[r * sq:(r + 1) * sq, c * sq:(c + 1) * sq, :] = 236 if (r + c) % 2 == 0 else 28
    atomic_save_img(Image.fromarray(arr, 'RGB'), TEX_OUT / 'srgb_suzuka_startline.png')

    im = Image.new('RGBA', (512, 512), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([24, 18, 488, 42], fill=(238, 238, 234, 235))
    d.rectangle([24, 470, 488, 494], fill=(238, 238, 234, 235))
    d.rectangle([458, 18, 488, 494], fill=(208, 30, 38, 240))
    d.rectangle([24, 18, 46, 130], fill=(238, 238, 234, 235))
    d.rectangle([24, 382, 46, 494], fill=(238, 238, 234, 235))
    atomic_save_img(im, TEX_OUT / 'srgb_suzuka_pitdecals.png')

    bb = Image.new('RGB', (512, 256), (18, 20, 26))
    bd = ImageDraw.Draw(bb)
    try:
        font = ImageFont.truetype('arialbd.ttf', 62)
    except Exception:
        font = ImageFont.load_default()
    for row, txt in enumerate(['150', '100', '50']):
        y0 = row * 85
        bd.rectangle([4, y0 + 4, 507, y0 + 80], fill=(22, 26, 32), outline=(240, 242, 246), width=4)
        bd.rectangle([10, y0 + 10, 28, y0 + 74], fill=(208, 30, 38))
        bd.rectangle([483, y0 + 10, 501, y0 + 74], fill=(240, 242, 246))
        bd.text((256, y0 + 42), txt, fill=(246, 248, 250), anchor='mm', font=font)
    atomic_save_img(bb, TEX_OUT / 'srgb_suzuka_brake_boards.png')

    N = 1024
    gm = Image.new('RGBA', (N, N), (0, 0, 0, 0))
    gd = ImageDraw.Draw(gm)
    gd.rectangle([380, 72, 488, 104], fill=(236, 236, 232, 230))
    gd.rectangle([460, 72, 488, 440], fill=(236, 236, 232, 230))
    gd.rectangle([380, 408, 488, 440], fill=(236, 236, 232, 230))
    gm_arr = np.asarray(gm, np.float32)
    rng = np.random.default_rng(772)
    speck = gaussian_filter(rng.normal(0.88, 0.14, (N // 2, N // 2)), 1.0)
    gm_arr[:512, :512, 3] = np.clip(gm_arr[:512, :512, 3] * np.clip(speck, 0.55, 1.0), 0, 255)
    gm = Image.fromarray(gm_arr.astype(np.uint8), 'RGBA')
    gd = ImageDraw.Draw(gm)
    gd.rectangle([512 + 372, 72, 512 + 488, 104], fill=(208, 30, 38, 235))
    gd.rectangle([512 + 458, 72, 512 + 488, 440], fill=(208, 30, 38, 235))
    gd.rectangle([512 + 372, 408, 512 + 488, 440], fill=(208, 30, 38, 235))
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32) / 512.0
    t1 = np.exp(-0.5 * ((yy - 0.34) / 0.045) ** 2) + np.exp(-0.5 * ((yy - 0.66) / 0.045) ** 2)
    taper = np.sin(np.clip(xx, 0, 1) * np.pi) ** 0.6
    gm_arr = np.array(gm, np.uint8)
    gm_arr[512:, :512, :3] = 22
    gm_arr[512:, :512, 3] = np.clip(t1 * taper * 135.0, 0, 175).astype(np.uint8)
    gm = Image.fromarray(gm_arr, 'RGBA')
    gd = ImageDraw.Draw(gm)
    gd.rectangle([520, 512 + 218, 1016, 512 + 294], fill=(236, 236, 232, 228))
    atomic_save_img(gm, TEX_OUT / 'srgb_suzuka_grid_marks.png')

    vs = Image.new('RGB', (512, 256), (14, 18, 26))
    vd = ImageDraw.Draw(vs)
    vd.rectangle([8, 8, 503, 247], outline=(208, 32, 40), width=4)
    vd.rectangle([12, 12, 500, 62], fill=(24, 28, 38))
    vd.rectangle([12, 62, 500, 68], fill=(240, 242, 246))
    try:
        f_lg = ImageFont.truetype('arialbd.ttf', 27)
        f_md = ImageFont.truetype('arialbd.ttf', 20)
        f_sm = ImageFont.truetype('arial.ttf', 16)
    except Exception:
        f_lg = f_md = f_sm = ImageFont.load_default()
    vd.text((256, 37), 'SUZUKA CIRCUIT  JAPAN GP', fill=(244, 246, 250), anchor='mm', font=f_lg)
    for row_i, (pos_t, code_t, gap_t, col) in enumerate([
        ('1', 'ACRT  #01', '1:28.197', (208, 36, 44)),
        ('2', 'OCTA  #07', '+0.244', (48, 148, 224)),
        ('3', 'ZERI  #13', '+0.618', (230, 119, 62)),
        ('4', 'DEZX  #22', '+0.985', (203, 164, 78)),
    ]):
        ry = 86 + row_i * 38
        vd.rectangle([22, ry, 300, ry + 30], fill=(24, 30, 44))
        vd.rectangle([22, ry, 28, ry + 30], fill=col)
        vd.text((38, ry + 15), f'{pos_t}  {code_t}', fill=(238, 240, 244), anchor='lm', font=f_md)
        vd.text((290, ry + 15), gap_t, fill=(248, 214, 96), anchor='rm', font=f_sm)
    vd.rectangle([318, 86, 488, 232], fill=(20, 26, 38), outline=(72, 82, 102), width=2)
    vd.text((403, 112), 'LAP  38 / 53', fill=(240, 242, 246), anchor='mm', font=f_md)
    vd.text((403, 146), '130R  FULL GAS', fill=(95, 235, 130), anchor='mm', font=f_sm)
    vd.text((403, 174), 'SPD 322 KM/H', fill=(110, 210, 245), anchor='mm', font=f_sm)
    vd.rectangle([332, 194, 474, 222], fill=(204, 32, 42))
    vd.text((403, 208), 'ACCERT ONE', fill=(246, 244, 238), anchor='mm', font=f_sm)
    atomic_save_img(vs, TEX_OUT / 'srgb_suzuka_video_screen.png')

    fp = Image.new('RGB', (256, 256), (18, 20, 24))
    fd = ImageDraw.Draw(fp)
    fd.rectangle([16, 16, 239, 239], fill=(8, 12, 16), outline=(72, 76, 84), width=6)
    for y_led in range(34, 224, 14):
        for x_led in range(34, 224, 14):
            fd.ellipse([x_led - 4, y_led - 4, x_led + 4, y_led + 4], fill=(42, 236, 98))
    atomic_save_img(fp, TEX_OUT / 'srgb_suzuka_flag_panel.png')

    ps = Image.new('RGB', (512, 512), (24, 27, 32))
    pd = ImageDraw.Draw(ps)
    pd.rectangle([0, 0, 512, 140], fill=(220, 224, 230))
    pd.rectangle([0, 140, 512, 158], fill=(204, 32, 40))
    for k in range(4):
        mx = 24 + k * 120
        pd.rectangle([mx, 185, mx + 104, 265], fill=(12, 20, 34), outline=(92, 102, 118), width=3)
        pd.rectangle([mx + 8, 195, mx + 96, 212], fill=(32, 182, 224))
        pd.rectangle([mx + 8, 222, mx + 64, 234], fill=(236, 192, 48))
        pd.rectangle([mx + 8, 242, mx + 86, 254], fill=(78, 218, 132))
    pd.rectangle([0, 285, 512, 512], fill=(32, 35, 42))
    for k in range(0, 512, 128):
        pd.line([(k, 285), (k, 512)], fill=(58, 62, 72), width=4)
    atomic_save_img(ps, TEX_OUT / 'srgb_suzuka_pit_stand.png')

    # Ferris Wheel colorful Motopia Passenger Gondola Panel (256x256, 4 tinted horizontal quadrants)
    fg = Image.new('RGB', (256, 256), (235, 238, 242))
    fgd = ImageDraw.Draw(fg)
    for row_g, body_c in enumerate([(216, 44, 52), (38, 138, 224), (240, 188, 36), (44, 178, 98)]):
        yg0, yg1 = row_g * 64, (row_g + 1) * 64
        fgd.rectangle([0, yg0, 256, yg1], fill=body_c)
        fgd.rectangle([16, yg0 + 8, 240, yg0 + 36], fill=(32, 48, 66))
        fgd.rectangle([0, yg0, 256, yg0 + 5], fill=(242, 244, 248))
        fgd.rectangle([0, yg1 - 5, 256, yg1], fill=(242, 244, 248))
    atomic_save_img(fg, TEX_OUT / 'srgb_suzuka_ferris_gondola.png')


def paste_logo_centered(canvas: Image.Image, logo_path: Path, box, pad=10):
    x0, y0, x1, y1 = box
    bw, bh = (x1 - x0) - 2 * pad, (y1 - y0) - 2 * pad
    with Image.open(logo_path) as im:
        im = im.convert('RGBA')
        lw, lh = im.size
        s = min(bw / lw, bh / lh)
        nw, nh = max(1, int(round(lw * s))), max(1, int(round(lh * s)))
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas.alpha_composite(im, (x0 + (x1 - x0 - nw) // 2, y0 + (y1 - y0 - nh) // 2))


def make_sponsor_banners():
    lg = RES / 'sponsors' / 'logos'
    atlas = Image.new('RGBA', (1024, 1024), (12, 14, 18, 255))
    d = ImageDraw.Draw(atlas)

    rows = [
        ((7, 27, 79, 255), (100, 169, 228, 255), [
            (lg / 'in_game_rgba/Logo_OctaDezx.png', 0.04, 0.46),
            (lg / 'in_game_rgba/Logo_OctaDezx.png', 0.54, 0.96),
        ]),
        ((12, 12, 14, 255), (230, 119, 62, 255), [
            (lg / 'in_game_rgba/Logo_Zeriotic.png', 0.04, 0.46),
            (lg / 'in_game_rgba/Logo_Zeriotic.png', 0.54, 0.96),
        ]),
        ((28, 32, 38, 255), (203, 164, 78, 255), [
            (lg / 'transparent_brand_color/dezxcorp_eagle_gold.png', 0.05, 0.20),
            (lg / 'in_game_rgba/Logo_Dezxcorp.png', 0.24, 0.76),
            (lg / 'transparent_brand_color/dezxcorp_eagle_gold.png', 0.80, 0.95),
        ]),
        ((14, 34, 32, 255), (84, 178, 192, 255), [
            (lg / 'transparent_white/mozzart_firesmile_white.png', 0.04, 0.16),
            (lg / 'in_game_rgba/SponsorMozzartTech.png', 0.19, 0.81),
            (lg / 'transparent_white/mozzart_firesmile_white.png', 0.84, 0.96),
        ]),
        ((204, 28, 38, 255), (244, 246, 248, 255), [
            (lg / 'in_game_rgba/Logo_Wordmark.png', 0.14, 0.86),
        ]),
        ((242, 240, 236, 255), (204, 28, 38, 255), [
            (lg / 'transparent_brand_color/octadezx_mark_navy.png', 0.06, 0.18),
            (lg / 'transparent_brand_color/octadezx_word_navy.png', 0.22, 0.76),
            (lg / 'transparent_brand_color/octadezx_mark_navy.png', 0.82, 0.94),
        ]),
        ((18, 92, 148, 255), (241, 244, 247, 255), [
            (lg / 'in_game_rgba/Logo_Zeriotic.png', 0.05, 0.46),
            (lg / 'in_game_rgba/Logo_Zeriotic.png', 0.54, 0.95),
        ]),
        ((24, 22, 22, 255), (204, 28, 38, 255), [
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
    atomic_save_img(atlas.convert('RGB'), TEX_OUT / 'srgb_suzuka_banners.png')

    br = Image.new('RGBA', (1024, 512), (14, 16, 20, 255))
    bd = ImageDraw.Draw(br)
    bridge_rows = [
        ((7, 27, 79, 255), (100, 169, 228, 255), [(lg / 'in_game_rgba/Logo_OctaDezx.png', 0.14, 0.86)]),
        ((12, 12, 14, 255), (230, 119, 62, 255), [(lg / 'in_game_rgba/Logo_Zeriotic.png', 0.14, 0.86)]),
        ((28, 32, 38, 255), (203, 164, 78, 255), [
            (lg / 'transparent_brand_color/dezxcorp_eagle_gold.png', 0.10, 0.22),
            (lg / 'in_game_rgba/Logo_Dezxcorp.png', 0.24, 0.76),
            (lg / 'transparent_brand_color/dezxcorp_eagle_gold.png', 0.78, 0.90),
        ]),
        ((204, 28, 38, 255), (244, 246, 248, 255), [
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
    atomic_save_img(br.convert('RGB'), TEX_OUT / 'srgb_suzuka_bridge_banners.png')

    tr = Image.new('RGBA', (1024, 512), (24, 28, 34, 255))
    td = ImageDraw.Draw(tr)
    for k, (bg, acc, lp_rel) in enumerate([
        ((22, 26, 34, 255), (204, 30, 38, 255), 'in_game_rgba/Logo_Wordmark.png'),
        ((10, 32, 82, 255), (100, 169, 228, 255), 'in_game_rgba/Logo_OctaDezx.png'),
        ((16, 16, 18, 255), (230, 119, 62, 255), 'in_game_rgba/Logo_Zeriotic.png'),
        ((32, 36, 42, 255), (203, 164, 78, 255), 'in_game_rgba/Logo_Dezxcorp.png'),
    ]):
        y0, y1 = k * 128, (k + 1) * 128
        td.rectangle([0, y0, 1024, y1], fill=bg)
        td.rectangle([0, y0 + 96, 1024, y0 + 106], fill=acc)
        td.rectangle([18, y0 + 14, 92, y0 + 84], fill=(42, 56, 72, 255))
        lp = lg / lp_rel
        if lp.exists():
            paste_logo_centered(tr, lp, (180, y0 + 16, 860, y0 + 90), pad=6)
    atomic_save_img(tr.convert('RGB'), TEX_OUT / 'srgb_suzuka_truck_livery.png')


def make_architectural_textures():
    rng = np.random.default_rng(1987)
    N = 2048
    n_floors, n_bays = 4, 8
    fw, fh = N // n_bays, N // n_floors
    fine = gaussian_filter(rng.normal(0.0, 5.5, (N, N)), 1.2, mode='wrap')

    # 1. Modern White/Silver Japanese F1 Pit Complex & Control Tower Facade (2048x2048)
    alb = np.full((N, N, 3), [216, 220, 226], np.float32) + fine[..., None] * 0.55
    hgt = np.full((N, N), 0.80, np.float32)
    for fl in range(n_floors):
        y0 = fl * fh
        alb[y0:y0 + 20, :, :] = [180, 186, 196]
        alb[y0 + 20:y0 + 38, :, :] = [204, 30, 38] if fl == 0 else [202, 208, 216]
        hgt[y0:y0 + 38, :] = 0.92
        alb[y0 + 136:y0 + 160, :, :] = [156, 164, 176]
        hgt[y0 + 136:y0 + 160, :] = 0.96
        for bx in range(n_bays):
            x0 = bx * fw
            wx0, wx1 = x0 + 14, x0 + fw - 14
            wy0, wy1 = y0 + 162, y0 + fh - 22
            lit = (fl * 11 + bx * 5) % 4 in (1, 2)
            pane = np.array([68, 88, 102] if lit else [22, 42, 60], np.float32)
            # Crisp curtainwall gradient + subtle vertical blind mullions
            vgrad = np.linspace(0.86, 1.16, wy1 - wy0)[:, None, None]
            alb[wy0:wy1, wx0:wx1, :] = pane[None, None, :] * vgrad
            alb[wy0:wy0 + 26, wx0:wx1, :] *= 0.82
            hgt[wy0:wy1, wx0:wx1] = 0.12
            for sub in range(1, 4):
                mx = wx0 + (wx1 - wx0) * sub // 4
                alb[wy0:wy1, mx - 4:mx + 4, :] = [50, 56, 64]
                hgt[wy0:wy1, mx - 4:mx + 4] = 0.46
    atomic_save_img(Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_facade_modern_2k.png')
    atomic_save_img(height_to_normal(hgt, strength=4.6), TEX_OUT / 'linear_suzuka_facade_modern_n_2k.png')

    # 2. Modern Japanese Concrete & Stucco Panel Town / Paddock Facade (2048x2048)
    pa = np.full((N, N, 3), [198, 194, 186], np.float32) + fine[..., None] * 1.0
    ph = np.full((N, N), 0.78, np.float32)
    for row in range(0, N, 64):
        pa[row:row + 4, :, :] *= 0.78
        ph[row:row + 4, :] = 0.54
    for col in range(0, N, 128):
        pa[:, col:col + 4, :] *= 0.82
        ph[:, col:col + 4] = 0.56
    for fl in range(n_floors):
        y0 = fl * fh
        for bx in range(n_bays):
            x0 = bx * fw
            wx0, wx1 = x0 + 34, x0 + fw - 34
            wy0, wy1 = y0 + 132, y0 + fh - 42
            pa[wy0 - 14:wy0, wx0 - 10:wx1 + 10, :] = [132, 136, 144]
            pa[wy0:wy1, wx0:wx1, :] = [28, 42, 56] if (fl + bx) % 3 else [66, 72, 66]
            ph[wy0:wy1, wx0:wx1] = 0.12
            pa[wy0:wy1, wx0:wx0 + 7, :] = [216, 218, 222]
            pa[wy0:wy1, wx1 - 7:wx1, :] = [216, 218, 222]
    atomic_save_img(Image.fromarray(np.clip(pa, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_facade_panel_2k.png')
    atomic_save_img(height_to_normal(ph, strength=4.2), TEX_OUT / 'linear_suzuka_facade_panel_n_2k.png')

    # 2b. Architectural Precast Japanese Stadium Concrete (1024x1024 with panel seams & tie holes)
    T = 1024
    conc_src = Image.open(RES / 'track_materials/road_and_surfaces/srgb_monaco_concrete.png').convert('RGB').resize((T, T), Image.Resampling.LANCZOS)
    ca = np.asarray(conc_src, np.float32) * 0.94 + fine[:T, :T, None] * 0.65
    for cy in range(0, T, 128):
        ca[cy:cy + 4, :, :] *= 0.72
        ca[cy + 4:cy + 7, :, :] *= 1.06
    for cx in range(0, T, 256):
        ca[:, cx:cx + 4, :] *= 0.74
    for cy in range(64, T, 128):
        for cx in range(48, T, 128):
            ca[cy - 3:cy + 3, cx - 3:cx + 3, :] *= 0.62
    atomic_save_img(Image.fromarray(np.clip(ca, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_concrete.png')

    # 3. Traditional Japanese Glazed Kawara Ceramic Tile Roof (1024x1024) + Normal
    T = 1024
    tl = np.full((T, T, 3), [52, 58, 68], np.float32) + fine[:T, :T, None] * 0.6
    th = np.full((T, T), 0.65, np.float32)
    _, xx = np.mgrid[0:T, 0:T].astype(np.float32)
    wave_x = 0.5 + 0.5 * np.sin((xx / T) * 32.0 * 2.0 * np.pi)
    tl *= (0.82 + 0.28 * wave_x)[..., None]
    th = 0.35 + 0.55 * wave_x
    for row in range(0, T, 48):
        tl[row:row + 5, :, :] *= 0.62
        th[row:row + 5, :] = 0.22
    atomic_save_img(Image.fromarray(np.clip(tl, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_tile_roof.png')
    atomic_save_img(height_to_normal(th, strength=3.8), TEX_OUT / 'linear_suzuka_tile_roof_n.png')

    # 4. Curtain-Wall Control Tower Glass (1024x1024) + Normal
    ta = np.full((T, T, 3), [30, 48, 70], np.float32)
    thg = np.full((T, T), 0.16, np.float32)
    for fy in range(0, T, 128):
        ta[fy:fy + 18, :, :] = [168, 176, 186]
        thg[fy:fy + 18, :] = 0.84
        for mx in range(0, T, 64):
            lit = ((fy // 128) * 5 + (mx // 64) * 9) % 5 == 1
            ta[fy + 18:fy + 128, mx + 4:mx + 60, :] = [90, 110, 126] if lit else [28, 48, 68]
            ta[fy + 18:fy + 128, mx:mx + 4, :] = [38, 46, 56]
            thg[fy + 18:fy + 128, mx:mx + 4] = 0.48
    atomic_save_img(Image.fromarray(np.clip(ta, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_tower_glass.png')
    atomic_save_img(height_to_normal(thg, strength=3.4), TEX_OUT / 'linear_suzuka_tower_glass_n.png')

    # 5. Modern 3-Bay White-and-Silver Japanese F1 Pit Garages (2048x1024) + Normal
    GW, GH = 2048, 1024
    g_grain = gaussian_filter(rng.normal(0.0, 4.5, (GH, GW)), 1.1, mode='wrap')
    pg = np.full((GH, GW, 3), [228, 232, 236], np.float32) + g_grain[..., None]
    ph_g = np.full((GH, GW), 0.78, np.float32)
    bay_w = GW // 3
    team_accents = [(206, 30, 38), (22, 134, 196), (236, 188, 34)]
    pg[:166, :, :] = np.array([236, 238, 242], np.float32) + g_grain[:166, :, None] * 0.5
    pg[166:194, :, :] = [28, 32, 38]
    for b in range(3):
        bx = b * bay_w
        acc_c = np.array(team_accents[b % len(team_accents)], np.float32)
        pg[120:136, bx + 20:bx + bay_w - 20, :] = acc_c
        pg[194:, bx:bx + 48, :] = np.array([224, 228, 234], np.float32) + g_grain[194:, bx:bx + 48, None]
        pg[194:, bx + bay_w - 48:bx + bay_w, :] = np.array([224, 228, 234], np.float32) + g_grain[194:, bx + bay_w - 48:bx + bay_w, None]
        ph_g[194:, bx:bx + 48] = 0.88
        ph_g[194:, bx + bay_w - 48:bx + bay_w] = 0.88
        ix0, ix1 = bx + 48, bx + bay_w - 48
        shutter_y1 = 276
        pg[194:shutter_y1, ix0:ix1, :] = [52, 56, 62]
        for sy in range(200, shutter_y1, 14):
            pg[sy:sy + 4, ix0:ix1, :] = [32, 36, 42]
            ph_g[sy:sy + 4, ix0:ix1] = 0.42
        pg[shutter_y1:shutter_y1 + 26, ix0:ix1, :] *= 0.55
        iy0, iy1 = shutter_y1, GH - 8
        ceil_y1 = iy0 + 170
        for yy_i in range(iy0, ceil_y1):
            t_c = (yy_i - iy0) / max(1, ceil_y1 - iy0)
            pg[yy_i, ix0:ix1, :] = np.array([78, 82, 90]) * (1.0 - 0.35 * t_c)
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
            pg[yy_f, ix0:ix1, :] = np.array([110, 116, 124]) + tf * np.array([34, 34, 34]) + g_grain[yy_f, ix0:ix1, None] * 0.5
        ph_g[iy0:iy1, ix0:ix1] = 0.14
    atomic_save_img(Image.fromarray(np.clip(pg, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_pit_garage_2k.png')
    atomic_save_img(height_to_normal(ph_g, strength=4.2), TEX_OUT / 'linear_suzuka_pit_garage_n_2k.png')

    # 6. Roof Membrane (1024x1024) + Normal
    rf = np.full((T, T, 3), [138, 142, 148], np.float32)
    rf_n = gaussian_filter(rng.normal(0.0, 6.0, (T, T)), 1.4, mode='wrap')
    rf += rf_n[..., None]
    rh = np.clip(0.5 + rf_n * 0.02, 0.0, 1.0)
    for k in range(0, T, 128):
        rf[k:k + 4, :, :] *= 0.80
        rf[:, k:k + 4, :] *= 0.82
        rh[k:k + 4, :] = 0.35
        rh[:, k:k + 4] = 0.35
    atomic_save_img(Image.fromarray(np.clip(rf, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_roof_membrane.png')
    atomic_save_img(height_to_normal(rh, strength=2.8), TEX_OUT / 'linear_suzuka_roof_membrane_n.png')


def main():
    TEX_OUT.mkdir(parents=True, exist_ok=True)
    copy_resized(RES / 'track_materials/road_and_surfaces/linear_austin_asphalt_n.png', TEX_OUT / 'linear_suzuka_asphalt_n.png', 1024, mode='RGB')
    copy_resized(RES / 'track_materials/road_and_surfaces/srgb_monaco_street_asphalt.png', TEX_OUT / 'srgb_suzuka_street_asphalt.png', 1024)
    copy_resized(RES / 'track_materials/road_and_surfaces/srgb_monaco_street_asphalt.png', TEX_OUT / 'srgb_suzuka_pit_asphalt.png', 1024, tint_rgb=(0.94, 0.96, 1.0))
    copy_resized(RES / 'track_materials/road_and_surfaces/srgb_monaco_concrete.png', TEX_OUT / 'srgb_suzuka_concrete.png', 1024)
    copy_resized(RES / 'track_materials/road_and_surfaces/srgb_monaco_pavement.png', TEX_OUT / 'srgb_suzuka_pavement.png', 1024)
    copy_resized(RES / 'track_materials/road_and_surfaces/linear_monaco_pavement_n.png', TEX_OUT / 'linear_suzuka_pavement_n.png', 1024, mode='RGB')

    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_singapore_barrier_concrete.png', TEX_OUT / 'srgb_suzuka_barrier_concrete.png', 1024)
    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_monaco_armco.png', TEX_OUT / 'srgb_suzuka_armco.png', 1024)
    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_monaco_tyres.png', TEX_OUT / 'srgb_suzuka_block_barrier.png', 1024)
    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_singapore_fence.png', TEX_OUT / 'srgb_suzuka_fence.png', 1024)
    bleed_rgba(TEX_OUT / 'srgb_suzuka_fence.png')

    copy_resized(RES / 'track_materials/crowds_and_buildings/srgb_crowd_atlas_2k.png', TEX_OUT / 'srgb_suzuka_crowd_2k.png', 2048)
    bleed_rgba(TEX_OUT / 'srgb_suzuka_crowd_2k.png')
    copy_resized(RES / 'track_materials/crowds_and_buildings/srgb_facade_trim_2k.png', TEX_OUT / 'srgb_suzuka_facade_trim_2k.png', 2048)
    copy_resized(RES / 'track_materials/crowds_and_buildings/linear_facade_trim_n_2k.png', TEX_OUT / 'linear_suzuka_facade_trim_n_2k.png', 2048, mode='RGB')

    # Authentic Suzuka Multi-Color Striped Grandstand Seats (crimson, cobalt blue, white, green, amber rows)
    gs_im = Image.open(RES / 'track_materials/crowds_and_buildings/srgb_grandstand_seats.png').convert('RGB').resize((1024, 1024), Image.Resampling.LANCZOS)
    gs_lum = np.asarray(gs_im, np.float32).mean(axis=2) / 255.0
    gs_stripe = np.clip(0.75 + 0.45 * (gs_lum - gs_lum.mean() + 0.5), 0.55, 1.15)[..., None]
    gs_out = np.zeros((1024, 1024, 3), np.float32)
    palette = [(206, 36, 44), (36, 98, 196), (232, 234, 238), (44, 152, 78), (226, 168, 36)]
    for b_i in range(5):
        y0, y1 = b_i * 1024 // 5, (b_i + 1) * 1024 // 5
        gs_out[y0:y1, :, :] = np.array(palette[b_i], np.float32)[None, None, :] * gs_stripe[y0:y1]
    atomic_save_img(Image.fromarray(np.clip(gs_out, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_suzuka_grandstand_seats.png')

    # Suzuka Main Straight Leader / Position Tower Digital LED Timing Board (256x1024, clean fictional 3-letter codes)
    lt = Image.new('RGB', (256, 1024), (16, 18, 24))
    ltd = ImageDraw.Draw(lt)
    ltd.rectangle([0, 0, 256, 118], fill=(206, 28, 38))
    try:
        lf_big = ImageFont.truetype('arialbd.ttf', 44)
        lf_row = ImageFont.truetype('arialbd.ttf', 38)
    except Exception:
        lf_big = lf_row = ImageFont.load_default()
    ltd.text((128, 42), 'SUZUKA', fill=(248, 250, 252), anchor='mm', font=lf_big)
    ltd.text((128, 92), 'LAP 53/53', fill=(248, 232, 128), anchor='mm', font=lf_row)
    drivers = [('1', 'OCT', (236, 196, 48)), ('2', 'ZER', (240, 242, 246)), ('3', 'DZX', (240, 242, 246)),
               ('4', 'MOZ', (82, 210, 240)), ('5', 'ACC', (236, 78, 78)), ('6', 'KAZ', (240, 242, 246)),
               ('7', 'TAK', (240, 242, 246)), ('8', 'REN', (96, 218, 124)), ('9', 'SATO', (240, 242, 246)),
               ('10', 'YUK', (240, 242, 246))]
    for rk, (pos_s, code, col_r) in enumerate(drivers):
        ry = 148 + rk * 84
        ltd.rectangle([14, ry - 26, 242, ry + 34], fill=(26, 30, 38), outline=(58, 64, 76), width=2)
        ltd.text((44, ry + 4), pos_s, fill=(214, 48, 56), anchor='mm', font=lf_row)
        ltd.text((152, ry + 4), code, fill=col_r, anchor='mm', font=lf_row)
    atomic_save_img(lt, TEX_OUT / 'srgb_suzuka_leader_tower.png')

    copy_resized(RES / 'track_materials/pit_lane/pit_attenuator.png', TEX_OUT / 'srgb_suzuka_pit_attenuator.png', 1024)
    copy_resized(RES / 'track_materials/pit_lane/pit_sign_80.png', TEX_OUT / 'srgb_suzuka_pit_sign_80.png', 1024)

    extract_glb_images(RES / 'trees/blender_3d_trees/trees_temperate_monza.glb', {
        'srgb_monza_nature_foliage_2k.png': ('srgb_suzuka_veg_foliage_2k.png', 2048),
        'srgb_monza_bark_2k.png': ('srgb_suzuka_veg_bark_2k.png', 2048),
        'linear_monza_bark_n_2k.png': ('linear_suzuka_veg_bark_n_2k.png', 2048),
    })
    calibrate_forest_foliage(TEX_OUT / 'srgb_suzuka_veg_foliage_2k.png')
    extract_glb_images(RES / 'props/trackside_furniture.glb', {
        'srgb_austin_trackside_kit.png': ('srgb_suzuka_trackkit.png', 1024),
    })

    make_road_kerb_gravel()
    make_meadow_forest_water()
    make_startline_pit_props()
    make_sponsor_banners()
    make_architectural_textures()

    files = sorted(TEX_OUT.glob('*.png'))
    print(f'Generated {len(files)} textures in {TEX_OUT}')


if __name__ == '__main__':
    main()
