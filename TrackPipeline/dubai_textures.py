#!/usr/bin/env python3
"""Dubai Circuit PBR texture generator & repo asset adaptor.

Builds all external textures in SourceData/DubaiCircuit/build/textures/:
  - Reuses & adapts track materials, barrier textures, crowd/facade atlases from Resources/assets/
  - Extracts embedded textures from reusable GLBs (trees_mediterranean_monaco.glb, yacht_variants.glb, trackside_furniture.glb)
  - Generates photorealistic 2K Abu Dhabi architectural facades, pit garages, PTFE canopies, W Hotel
    diamond-lattice LED grid-shell, desert sand, matching Sobel tangent-space normal maps, micro-props
    (grid markings, Jumbotron video screens, FIA LED panels, pit wall stands), and 100% original sponsor atlases
  - Applies RGB alpha-bleed dilation to every alpha-MASK cutout texture (zero dark mip halos).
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
from dubai_geo import BUILD, PIPELINE_DIR  # noqa: E402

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
    # +U = right (+X), +V_img = down (-Y_gl -> flip sign for OpenGL/Unity +G up)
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


def calibrate_palm_foliage(path: Path):
    """Ensure foliage chlorophyll has healthy G >= R for golden-hour ACES lighting, then alpha-bleed."""
    arr = np.asarray(Image.open(path).convert('RGBA'), np.uint8)
    rgb = arr[..., :3].astype(np.float32)
    alpha = arr[..., 3]
    vis = alpha > 16
    # Subtle lush palm/Mediterranean green lift keeping natural diversity
    if vis.any():
        g_boost = np.maximum(rgb[..., 1], rgb[..., 0] * 1.03)
        rgb[..., 1] = np.where(vis, 0.7 * rgb[..., 1] + 0.3 * g_boost, rgb[..., 1])
        rgb[..., 0] = np.where(vis, rgb[..., 0] * 0.94, rgb[..., 0])
    out = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), alpha])
    atomic_save_img(Image.fromarray(out, 'RGBA'), path)
    bleed_rgba(path)


def make_track_asphalt():
    src = RES / 'track_materials' / 'road_and_surfaces' / 'srgb_silverstone_track_asphalt.png'
    im = Image.open(src).convert('RGB').resize((1024, 1024), Image.Resampling.LANCZOS)
    arr = np.asarray(im, np.float32) * np.array([0.84, 0.85, 0.87])
    edge_px = int(round(1024 * 0.012))
    arr[:, :edge_px, :] = np.array([228, 228, 224], np.float32)
    arr[:, 1024 - edge_px:, :] = np.array([228, 228, 224], np.float32)
    arr[:, edge_px, :] = arr[:, edge_px, :] * 0.5 + np.array([114, 114, 112], np.float32)
    arr[:, 1023 - edge_px, :] = arr[:, 1023 - edge_px, :] * 0.5 + np.array([114, 114, 112], np.float32)
    atomic_save_img(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_dubai_track_asphalt.png')


def make_yas_blue_runoff():
    src = RES / 'track_materials' / 'road_and_surfaces' / 'srgb_silverstone_runoff.png'
    im = Image.open(src).convert('RGB').resize((1024, 1024), Image.Resampling.LANCZOS)
    gray = np.asarray(im, np.float32).mean(axis=2) / 255.0
    grain = 0.85 + 0.32 * (gray - gray.mean() + 0.5)
    base = np.array([20.0, 142.0, 190.0], np.float32)
    arr = base[None, None, :] * grain[..., None]
    rng = np.random.default_rng(771)
    dust = rng.normal(0.0, 4.5, (1024, 1024, 1)).astype(np.float32)
    arr = np.clip(arr + dust, 0, 255).astype(np.uint8)
    atomic_save_img(Image.fromarray(arr, 'RGB'), TEX_OUT / 'srgb_dubai_runoff_blue.png')

    # High-friction FIA Yas Marina red/white/blue chevron braking strip (512x512)
    s_im = Image.new('RGB', (512, 512), (20, 142, 190))
    draw = ImageDraw.Draw(s_im)
    for k in range(-512, 1024, 64):
        draw.polygon([(k, 0), (k + 28, 0), (k + 28 + 512, 512), (k + 512, 512)], fill=(198, 36, 44))
        draw.polygon([(k + 28, 0), (k + 42, 0), (k + 42 + 512, 512), (k + 28 + 512, 512)], fill=(234, 234, 228))
    s_arr = np.asarray(s_im, np.float32) * (0.90 + 0.16 * (gray[:512, :512, None] - 0.5))
    atomic_save_img(Image.fromarray(np.clip(s_arr, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_dubai_runoff_stripe.png')


def make_kerb():
    W, H = 512, 512
    arr = np.zeros((H, W, 3), np.float32)
    red = np.array([200, 34, 42], np.float32)
    white = np.array([234, 234, 228], np.float32)
    blue = np.array([18, 138, 184], np.float32)
    arr[:H // 2, :, :] = red
    arr[H // 2:, :, :] = white
    arr[:, int(W * 0.82):, :] = blue
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 4.5, (H, W, 1)).astype(np.float32)
    u = np.linspace(0, 1, W)[None, :, None]
    scuff = np.exp(-0.5 * ((u - 0.16) / 0.10) ** 2) * 32.0
    arr = np.clip(arr + noise - scuff, 0, 255).astype(np.uint8)
    atomic_save_img(Image.fromarray(arr, 'RGB'), TEX_OUT / 'srgb_dubai_kerb.png')


def make_sand_and_grass():
    rng = np.random.default_rng(91)
    N = 1024
    g = np.linspace(0, 2 * np.pi, N, endpoint=False)
    gx, gz = np.meshgrid(g, g)
    ripples = (
        0.48 * np.sin(gx * 7.0 + 0.8 * np.sin(gz * 3.0))
        + 0.30 * np.cos(gz * 13.0 - gx * 3.0)
        + 0.22 * np.sin((gx + gz) * 23.0 + 0.5 * np.cos(gx * 5.0))
    )
    fine = gaussian_filter(rng.normal(0.0, 0.40, (N, N)).astype(np.float32), 0.7, mode='wrap')
    h_field = np.clip(0.5 + 0.22 * ripples + 0.14 * fine, 0.0, 1.0)
    # Warm natural UAE coastal desert sand (restrained brightness for ACES lighting)
    base = np.array([194, 172, 136], np.float32)
    sand = base[None, None, :] * (0.86 + 0.22 * h_field[..., None])
    atomic_save_img(Image.fromarray(np.clip(sand, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_dubai_sand.png')
    atomic_save_img(height_to_normal(h_field, strength=4.2), TEX_OUT / 'linear_dubai_sand_n.png')

    back = np.array([182, 160, 126], np.float32)[None, None, :] * (0.90 + 0.14 * h_field[..., None])
    atomic_save_img(Image.fromarray(np.clip(back, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_dubai_backdrop_terrain.png')

    copy_resized(RES / 'track_materials' / 'grass_and_ground' / 'srgb_austin_grass.png',
                 TEX_OUT / 'srgb_dubai_grass.png', 1024, tint_rgb=(0.94, 1.02, 0.88))
    copy_resized(RES / 'track_materials' / 'grass_and_ground' / 'GrassNormal.png',
                 TEX_OUT / 'linear_dubai_grass_n.png', 1024, mode='RGB')


def make_startline_and_pitdecals():
    # Start/Finish checkered line (512x512)
    arr = np.zeros((512, 512, 3), np.uint8)
    sq = 64
    for r in range(512 // sq):
        for c in range(512 // sq):
            val = 232 if (r + c) % 2 == 0 else 28
            arr[r * sq:(r + 1) * sq, c * sq:(c + 1) * sq, :] = val
    atomic_save_img(Image.fromarray(arr, 'RGB'), TEX_OUT / 'srgb_dubai_startline.png')

    # Pit box brackets (512x512 RGBA)
    im = Image.new('RGBA', (512, 512), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([24, 18, 488, 42], fill=(238, 238, 234, 235))
    d.rectangle([24, 470, 488, 494], fill=(238, 238, 234, 235))
    d.rectangle([458, 18, 488, 494], fill=(18, 146, 196, 240))
    d.rectangle([24, 18, 46, 130], fill=(238, 238, 234, 235))
    d.rectangle([24, 382, 46, 494], fill=(238, 238, 234, 235))
    atomic_save_img(im, TEX_OUT / 'srgb_dubai_pitdecals.png')

    # Brake distance boards (512x256, 3 rows: 150, 100, 50)
    bb = Image.new('RGB', (512, 256), (12, 26, 58))
    bd = ImageDraw.Draw(bb)
    try:
        font = ImageFont.truetype('arialbd.ttf', 62)
    except Exception:
        font = ImageFont.load_default()
    for row, txt in enumerate(['150', '100', '50']):
        y0 = row * 85
        bd.rectangle([4, y0 + 4, 507, y0 + 80], fill=(10, 26, 62), outline=(238, 240, 244), width=4)
        bd.rectangle([10, y0 + 10, 28, y0 + 74], fill=(18, 146, 196))
        bd.rectangle([483, y0 + 10, 501, y0 + 74], fill=(18, 146, 196))
        bd.text((256, y0 + 42), txt, fill=(244, 246, 248), anchor='mm', font=font)
    atomic_save_img(bb, TEX_OUT / 'srgb_dubai_brake_boards.png')


def make_grid_and_micro_props():
    """Generate grid markings + skid decals, Jumbotron video screen, FIA LED panel, and pit-wall stand texture."""
    # 1. Grid & Track Marks Atlas (1024x1024 RGBA)
    N = 1024
    gm = Image.new('RGBA', (N, N), (0, 0, 0, 0))
    gd = ImageDraw.Draw(gm)
    # Q0 (0..512, 0..512): Standard White FIA Starting Grid Bracket (forward = +X)
    gd.rectangle([380, 72, 488, 104], fill=(232, 232, 226, 225))
    gd.rectangle([460, 72, 488, 440], fill=(232, 232, 226, 225))
    gd.rectangle([380, 408, 488, 440], fill=(232, 232, 226, 225))
    # Subtle wear modulation on paint
    gm_arr = np.asarray(gm, np.float32)
    rng = np.random.default_rng(512)
    speck = gaussian_filter(rng.normal(0.88, 0.14, (N // 2, N // 2)), 1.0)
    gm_arr[:512, :512, 3] = np.clip(gm_arr[:512, :512, 3] * np.clip(speck, 0.55, 1.0), 0, 255)
    # Q1 (512..1024, 0..512): Pole Position Yellow+White Grid Box
    gd = ImageDraw.Draw(gm)
    gm = Image.fromarray(gm_arr.astype(np.uint8), 'RGBA')
    gd = ImageDraw.Draw(gm)
    gd.rectangle([512 + 372, 72, 512 + 488, 104], fill=(238, 194, 48, 235))
    gd.rectangle([512 + 458, 72, 512 + 488, 440], fill=(238, 194, 48, 235))
    gd.rectangle([512 + 372, 408, 512 + 488, 440], fill=(238, 194, 48, 235))
    # Q2 (0..512, 512..1024): Braking-zone dual tyre skid marks (soft feathered rubber)
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32) / 512.0
    t1 = np.exp(-0.5 * ((yy - 0.34) / 0.045) ** 2) + np.exp(-0.5 * ((yy - 0.66) / 0.045) ** 2)
    taper = np.sin(np.clip(xx, 0, 1) * np.pi) ** 0.6
    skid_a = np.clip(t1 * taper * 135.0, 0, 175).astype(np.uint8)
    gm_arr = np.array(gm, np.uint8)
    gm_arr[512:, :512, :3] = 22
    gm_arr[512:, :512, 3] = skid_a
    gm = Image.fromarray(gm_arr, 'RGBA')
    gd = ImageDraw.Draw(gm)
    # Q3 (512..1024, 512..1024): Crisp white DRS / Pit Blend Line strip
    gd.rectangle([520, 512 + 218, 1016, 512 + 294], fill=(234, 234, 228, 225))
    atomic_save_img(gm, TEX_OUT / 'srgb_dubai_grid_marks.png')

    # 2. Broadcast Jumbotron Video Screen (512x256, 100% trademark-free)
    vs = Image.new('RGB', (512, 256), (12, 18, 32))
    vd = ImageDraw.Draw(vs)
    vd.rectangle([8, 8, 503, 247], outline=(24, 152, 204), width=4)
    vd.rectangle([12, 12, 500, 62], fill=(7, 27, 79))
    vd.rectangle([12, 62, 500, 68], fill=(198, 40, 50))
    try:
        f_lg = ImageFont.truetype('arialbd.ttf', 28)
        f_md = ImageFont.truetype('arialbd.ttf', 20)
        f_sm = ImageFont.truetype('arial.ttf', 16)
    except Exception:
        f_lg = f_md = f_sm = ImageFont.load_default()
    vd.text((256, 37), 'DUBAI CIRCUIT   GRAND PRIX', fill=(242, 245, 250), anchor='mm', font=f_lg)
    # Timing tower rows (strictly fictional/team placeholder numbers)
    for row_i, (pos_t, code_t, gap_t, col) in enumerate([
        ('1', 'OCTA  #01', '1:24.812', (24, 152, 204)),
        ('2', 'ZERI  #07', '+0.284', (230, 119, 62)),
        ('3', 'ACRT  #13', '+0.619', (198, 40, 50)),
        ('4', 'DEZX  #22', '+1.105', (203, 164, 78)),
    ]):
        ry = 86 + row_i * 38
        vd.rectangle([22, ry, 300, ry + 30], fill=(20, 30, 48))
        vd.rectangle([22, ry, 28, ry + 30], fill=col)
        vd.text((38, ry + 15), f'{pos_t}  {code_t}', fill=(236, 240, 244), anchor='lm', font=f_md)
        vd.text((290, ry + 15), gap_t, fill=(140, 224, 248), anchor='rm', font=f_sm)
    # Right side telemetry bars + Accert One badge
    vd.rectangle([318, 86, 488, 232], fill=(18, 26, 42), outline=(52, 74, 108), width=2)
    vd.text((403, 112), 'LAP  48 / 58', fill=(240, 242, 246), anchor='mm', font=f_md)
    vd.text((403, 146), 'S1  17.4s  FAST', fill=(95, 235, 130), anchor='mm', font=f_sm)
    vd.text((403, 174), 'SPD 328 KM/H', fill=(110, 210, 245), anchor='mm', font=f_sm)
    vd.rectangle([332, 194, 474, 222], fill=(198, 40, 50))
    vd.text((403, 208), 'ACCERT ONE', fill=(246, 244, 238), anchor='mm', font=f_sm)
    atomic_save_img(vs, TEX_OUT / 'srgb_dubai_video_screen.png')

    # 3. Digital FIA LED Green Flag Panel (256x256)
    fp = Image.new('RGB', (256, 256), (18, 20, 24))
    fd = ImageDraw.Draw(fp)
    fd.rectangle([16, 16, 239, 239], fill=(8, 12, 16), outline=(72, 76, 84), width=6)
    for y_led in range(34, 224, 14):
        for x_led in range(34, 224, 14):
            fd.ellipse([x_led - 4, y_led - 4, x_led + 4, y_led + 4], fill=(42, 236, 98))
    atomic_save_img(fp, TEX_OUT / 'srgb_dubai_fia_panel.png')

    # 4. Pit-Wall Strategy Stand (512x512)
    ps = Image.new('RGB', (512, 512), (24, 27, 32))
    pd = ImageDraw.Draw(ps)
    pd.rectangle([0, 0, 512, 140], fill=(214, 218, 224))
    pd.rectangle([0, 140, 512, 158], fill=(18, 142, 190))
    for k in range(4):
        mx = 24 + k * 120
        pd.rectangle([mx, 185, mx + 104, 265], fill=(12, 20, 34), outline=(92, 102, 118), width=3)
        pd.rectangle([mx + 8, 195, mx + 96, 212], fill=(32, 182, 224))
        pd.rectangle([mx + 8, 222, mx + 64, 234], fill=(236, 152, 52))
        pd.rectangle([mx + 8, 242, mx + 86, 254], fill=(78, 218, 132))
    pd.rectangle([0, 285, 512, 512], fill=(32, 35, 42))
    for k in range(0, 512, 128):
        pd.line([(k, 285), (k, 512)], fill=(58, 62, 72), width=4)
    atomic_save_img(ps, TEX_OUT / 'srgb_dubai_pit_stand.png')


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
    """8-row banner atlas & 4-row bridge atlas using clean RGBA transparent logos (zero brand mixing)."""
    lg = RES / 'sponsors' / 'logos'
    atlas = Image.new('RGBA', (1024, 1024), (10, 20, 48, 255))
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
        # Row 2: Dezxcorp Charcoal & Heritage Gold
        ((31, 35, 41, 255), (203, 164, 78, 255), [
            (lg / 'transparent_brand_color/dezxcorp_eagle_gold.png', 0.05, 0.20),
            (lg / 'in_game_rgba/Logo_Dezxcorp.png', 0.24, 0.76),
            (lg / 'transparent_brand_color/dezxcorp_eagle_gold.png', 0.80, 0.95),
        ]),
        # Row 3: Mozzart.tech Deep Teal & Cyan
        ((15, 35, 43, 255), (84, 178, 192, 255), [
            (lg / 'transparent_white/mozzart_firesmile_white.png', 0.04, 0.16),
            (lg / 'in_game_rgba/SponsorMozzartTech.png', 0.19, 0.81),
            (lg / 'transparent_white/mozzart_firesmile_white.png', 0.84, 0.96),
        ]),
        # Row 4: Accert One Racing Crimson & Warm Cream (clean full-bleed wordmark + racing stripes)
        ((196, 38, 48, 255), (237, 230, 211, 255), [
            (lg / 'in_game_rgba/Logo_Wordmark.png', 0.14, 0.86),
        ]),
        # Row 5: OctaDezx Warm Cream & Navy
        ((240, 237, 228, 255), (7, 27, 79, 255), [
            (lg / 'transparent_brand_color/octadezx_mark_navy.png', 0.06, 0.18),
            (lg / 'transparent_brand_color/octadezx_word_navy.png', 0.22, 0.76),
            (lg / 'transparent_brand_color/octadezx_mark_navy.png', 0.82, 0.94),
        ]),
        # Row 6: Zeriotic Yas Turquoise & Crisp White
        ((16, 134, 182, 255), (241, 244, 247, 255), [
            (lg / 'in_game_rgba/Logo_Zeriotic.png', 0.05, 0.46),
            (lg / 'in_game_rgba/Logo_Zeriotic.png', 0.54, 0.95),
        ]),
        # Row 7: Accert One Carbon Graphite & Crimson (clean contrasting red+white // mark!)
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
        # Subtle panel seam lines every 256 px
        for sx in (256, 512, 768):
            d.line([(sx, y0 + 6), (sx, y1 - 6)], fill=(bg[0] // 2 + 20, bg[1] // 2 + 20, bg[2] // 2 + 20, 255), width=2)
        for lp, fx0, fx1 in items:
            if lp.exists():
                paste_logo_centered(atlas, lp, (int(fx0 * 1024), y0 + 10, int(fx1 * 1024), y1 - 10), pad=6)

    atomic_save_img(atlas.convert('RGB'), TEX_OUT / 'srgb_dubai_banners.png')

    # 4-row Bridge Fascia Atlas (1024x512)
    br = Image.new('RGBA', (1024, 512), (7, 27, 79, 255))
    bd = ImageDraw.Draw(br)
    bridge_rows = [
        ((7, 27, 79, 255), (100, 169, 228, 255), [
            (lg / 'in_game_rgba/Logo_OctaDezx.png', 0.14, 0.86),
        ]),
        ((12, 12, 14, 255), (230, 119, 62, 255), [
            (lg / 'in_game_rgba/Logo_Zeriotic.png', 0.14, 0.86),
        ]),
        ((31, 35, 41, 255), (203, 164, 78, 255), [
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
    atomic_save_img(br.convert('RGB'), TEX_OUT / 'srgb_dubai_bridge_banners.png')


def make_architectural_textures():
    """Generate photorealistic 2K UAE facades, W Hotel, LED grid-shell, Pit Garage, Roof & PTFE + normals."""
    rng = np.random.default_rng(2026)

    # ------------------------------------------------------------------
    # 1. Modern UAE Commercial / Paddock Facade (2048x2048) + Normal Map
    # ------------------------------------------------------------------
    N = 2048
    n_floors, n_bays = 4, 8
    fw, fh = N // n_bays, N // n_floors
    alb = np.full((N, N, 3), [194, 190, 182], np.float32)
    hgt = np.full((N, N), 0.72, np.float32)

    # Subtle limestone/concrete panel grain + vertical desert dust streaks
    fine = gaussian_filter(rng.normal(0.0, 6.0, (N, N)), 1.2, mode='wrap')
    streak = gaussian_filter(rng.normal(0.0, 8.0, (1, N)), 6.0, mode='wrap')
    alb += fine[..., None] + streak[..., None] * 0.5

    for fl in range(n_floors):
        y0 = fl * fh
        # Concrete floor spandrel (top 36% of storey) + horizontal brise-soleil shading fin
        alb[y0:y0 + 14, :, :] = [152, 150, 146]
        hgt[y0:y0 + 14, :] = 0.85
        alb[y0 + 14:y0 + 150, :, :] *= np.array([0.96, 0.96, 0.95])
        # Brise-soleil aluminum louver ledge above windows
        alb[y0 + 146:y0 + 168, :, :] = [168, 172, 178]
        hgt[y0 + 146:y0 + 168, :] = 0.98
        # Under-ledge AO shadow
        alb[y0 + 168:y0 + 186, :, :] *= 0.65

        # Panel joints along spandrel
        for bx in range(n_bays):
            x0 = bx * fw
            alb[y0:y0 + 146, x0:x0 + 4, :] *= 0.78
            hgt[y0:y0 + 146, x0:x0 + 4] = 0.56

            # Recessed dark blue-slate window bay (baseLuma < 0.25 -> detected as glass by ApexBuilding!)
            wx0, wx1 = x0 + 18, x0 + fw - 18
            wy0, wy1 = y0 + 174, y0 + fh - 26
            seed = fl * 17 + bx * 11
            is_warm = (seed % 5) in (1, 3)
            pane_col = np.array([44, 62, 74] if is_warm else [28, 46, 66], np.float32)
            # Subtle sky reflection gradient + vertical blind texture inside pane
            vy = np.linspace(0.88, 1.15, wy1 - wy0)[:, None, None]
            vx = np.linspace(0.94, 1.06, wx1 - wx0)[None, :, None]
            win_block = pane_col[None, None, :] * vy * vx
            # Horizontal interior Venetian blinds lines
            blind_y = np.arange(wy1 - wy0)[:, None]
            win_block *= np.where((blind_y % 18) < 3, 0.84, 1.0)[..., None]
            if is_warm:
                win_block[40:wy1 - wy0 - 30, 20:wx1 - wx0 - 20, :] += np.array([34, 24, 12], np.float32)
            alb[wy0:wy1, wx0:wx1, :] = win_block
            hgt[wy0:wy1, wx0:wx1] = 0.14

            # Recessed anodized aluminum mullions (4 sub-panes per bay)
            for sub in range(1, 4):
                mx = wx0 + (wx1 - wx0) * sub // 4
                alb[wy0:wy1, mx - 3:mx + 3, :] = [48, 52, 58]
                hgt[wy0:wy1, mx - 3:mx + 3] = 0.38
            # Horizontal transom bar at window 35% height
            ty = wy0 + int((wy1 - wy0) * 0.34)
            alb[ty - 4:ty + 4, wx0:wx1, :] = [52, 56, 62]
            hgt[ty - 4:ty + 4, wx0:wx1] = 0.40
            # Aluminum window sill
            alb[wy1:wy1 + 12, wx0 - 4:wx1 + 4, :] = [148, 152, 158]
            hgt[wy1:wy1 + 12, wx0 - 4:wx1 + 4] = 0.82

    atomic_save_img(Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_dubai_facade_modern_2k.png')
    atomic_save_img(height_to_normal(hgt, strength=4.2), TEX_OUT / 'linear_dubai_facade_modern_n_2k.png')

    # ------------------------------------------------------------------
    # 2. Warm Abu Dhabi Travertine Limestone + Mashrabiya Louver Facade (2048x2048)
    # ------------------------------------------------------------------
    la = np.full((N, N, 3), [188, 174, 150], np.float32)
    lh = np.full((N, N), 0.76, np.float32)
    la += fine[..., None] * 1.1 + streak[..., None] * 0.55
    # Ashlar limestone block courses (every 64 px vertically, staggered 128 px)
    for row in range(0, N, 64):
        la[row:row + 4, :, :] *= 0.74
        lh[row:row + 4, :] = 0.54
        off = 128 if (row // 64) % 2 else 0
        for col_x in range(off, N, 256):
            la[row:min(N, row + 64), col_x:col_x + 3, :] *= 0.78
            lh[row:min(N, row + 64), col_x:col_x + 3] = 0.58

    for fl in range(n_floors):
        y0 = fl * fh
        la[y0:y0 + 18, :, :] = [164, 150, 128]
        lh[y0:y0 + 18, :] = 0.88
        for bx in range(n_bays):
            x0 = bx * fw
            wx0, wx1 = x0 + 26, x0 + fw - 26
            wy0, wy1 = y0 + 160, y0 + fh - 22
            # Dark recessed loggia glass
            la[wy0:wy1, wx0:wx1, :] = [28, 38, 52] if (fl + bx) % 3 else [46, 52, 58]
            lh[wy0:wy1, wx0:wx1] = 0.12
            # Vertical timber/bronze mashrabiya louvers on half the bay
            if (fl + bx) % 2 == 0:
                lx1 = wx0 + (wx1 - wx0) // 2
                for lx in range(wx0 + 8, lx1, 14):
                    la[wy0:wy1, lx:lx + 5, :] = [132, 108, 78]
                    lh[wy0:wy1, lx:lx + 5] = 0.45
            # Balcony parapet & top glass handrail at bottom 38%
            by0 = wy1 - 92
            la[by0:by0 + 8, wx0:wx1, :] = [152, 158, 166]
            lh[by0:by0 + 8, wx0:wx1] = 0.58
            la[by0 + 8:wy1, wx0:wx1, :] = [96, 118, 134]
            lh[by0 + 8:wy1, wx0:wx1] = 0.42
            # Vertical stone pier shadow
            la[wy0:wy1, wx0 - 6:wx0, :] *= 0.78

    atomic_save_img(Image.fromarray(np.clip(la, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_dubai_facade_limestone_2k.png')
    atomic_save_img(height_to_normal(lh, strength=4.0), TEX_OUT / 'linear_dubai_facade_limestone_n_2k.png')

    # ------------------------------------------------------------------
    # 3. W Abu Dhabi Curved Hotel Glass & Balcony Slabs (2048x2048)
    # ------------------------------------------------------------------
    ha = np.full((N, N, 3), [24, 44, 68], np.float32)
    hh = np.full((N, N), 0.16, np.float32)
    f_h = N // 8  # 8 storeys per UV tile (256 px/floor)
    b_h = N // 16
    for fl in range(8):
        y0 = fl * f_h
        # Sculpted crisp white curved balcony slab band
        ha[y0:y0 + 36, :, :] = [212, 216, 222]
        hh[y0:y0 + 36, :] = 0.92
        ha[y0 + 36:y0 + 46, :, :] = [110, 124, 138]  # slab lip shadow
        hh[y0 + 36:y0 + 46, :] = 0.70
        for bx in range(16):
            x0 = bx * b_h
            # Warm suite glow in 30% of rooms
            is_lit = ((fl * 13 + bx * 7) % 7) in (1, 4)
            col_w = np.array([76, 86, 88] if is_lit else [26, 46, 68], np.float32)
            ha[y0 + 46:y0 + f_h, x0 + 6:x0 + b_h - 6, :] = col_w
            if is_lit:
                ha[y0 + 78:y0 + f_h - 24, x0 + 18:x0 + b_h - 18, :] = [165, 138, 96]
            # Vertical dark steel mullions
            ha[y0 + 46:y0 + f_h, x0:x0 + 6, :] = [42, 48, 56]
            hh[y0 + 46:y0 + f_h, x0:x0 + 6] = 0.45
            # Balcony glass rail bottom 60 px
            ha[y0 + f_h - 58:y0 + f_h - 52, x0:x0 + b_h, :] = [184, 192, 200]
            hh[y0 + f_h - 58:y0 + f_h - 52, x0:x0 + b_h] = 0.52

    atomic_save_img(Image.fromarray(np.clip(ha, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_dubai_hotel_glass_2k.png')
    atomic_save_img(height_to_normal(hh, strength=3.8), TEX_OUT / 'linear_dubai_hotel_glass_n_2k.png')

    # ------------------------------------------------------------------
    # 4. Skyscraper / Shams Tower Curtain Wall Glass (1024x1024) + Normal
    # ------------------------------------------------------------------
    T = 1024
    ta = np.full((T, T, 3), [30, 54, 78], np.float32)
    th = np.full((T, T), 0.16, np.float32)
    for fy in range(0, T, 128):
        ta[fy:fy + 18, :, :] = [168, 178, 190]
        th[fy:fy + 18, :] = 0.82
        for mx in range(0, T, 64):
            lit = ((fy // 128) * 5 + (mx // 64) * 9) % 5 == 1
            ta[fy + 18:fy + 128, mx + 4:mx + 60, :] = [92, 114, 130] if lit else [28, 50, 72]
            ta[fy + 18:fy + 128, mx:mx + 4, :] = [34, 42, 52]
            th[fy + 18:fy + 128, mx:mx + 4] = 0.48
    atomic_save_img(Image.fromarray(np.clip(ta, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_dubai_tower_glass.png')
    atomic_save_img(height_to_normal(th, strength=3.4), TEX_OUT / 'linear_dubai_tower_glass_n.png')

    # ------------------------------------------------------------------
    # 5. W Abu Dhabi 2K Diamond-Lattice LED Grid-Shell Canopy + Normal
    # ------------------------------------------------------------------
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    u = xx / N
    v = yy / N
    c_cyan = np.array([18, 192, 236], np.float32)
    c_blue = np.array([56, 102, 240], np.float32)
    c_mag = np.array([185, 62, 208], np.float32)
    w1 = 0.5 + 0.5 * np.sin(u * 2.0 * np.pi)
    w2 = 0.5 + 0.5 * np.cos(v * 2.0 * np.pi)
    glow = c_cyan * (1.0 - w1)[..., None] + (c_blue * (1.0 - w2)[..., None] + c_mag * w2[..., None]) * w1[..., None]

    # Diamond grid-shell structural mullions (16x16 diamond grid)
    d1 = np.abs(np.sin((u * 14.0 + v * 14.0) * np.pi))
    d2 = np.abs(np.sin((u * 14.0 - v * 14.0) * np.pi))
    rib = (d1 < 0.09) | (d2 < 0.09)
    sub_rib = (d1 < 0.14) | (d2 < 0.14)
    node = (d1 < 0.15) & (d2 < 0.15)

    # Slight per-diamond intensity variation (5,000 pivoting LED panels look!)
    cell_a = np.floor(u * 14.0 + v * 14.0)
    cell_b = np.floor(u * 14.0 - v * 14.0)
    pane_var = 0.78 + 0.34 * np.mod(np.sin(cell_a * 12.9898 + cell_b * 78.233) * 43758.5453, 1.0)
    canopy = glow * pane_var[..., None] * 0.74
    canopy[sub_rib] *= 0.68
    canopy[rib] = np.array([204, 212, 224], np.float32)
    canopy[node] = np.array([248, 252, 255], np.float32)

    ch = np.where(node, 1.0, np.where(rib, 0.82, 0.25 + 0.10 * pane_var))
    atomic_save_img(Image.fromarray(np.clip(canopy, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_dubai_hotel_canopy_2k.png')
    atomic_save_img(height_to_normal(ch, strength=4.0), TEX_OUT / 'linear_dubai_hotel_canopy_n_2k.png')

    # ------------------------------------------------------------------
    # 6. Modern F1 Pit Garage Facade (2048x1024, 3 bays wide) + Normal
    # ------------------------------------------------------------------
    GW, GH = 2048, 1024
    g_grain = gaussian_filter(rng.normal(0.0, 5.5, (GH, GW)), 1.1, mode='wrap')
    pg = np.full((GH, GW, 3), [194, 198, 204], np.float32) + g_grain[..., None]
    ph = np.full((GH, GW), 0.78, np.float32)
    bay_w = GW // 3
    team_accents = [(18, 140, 192), (198, 40, 50), (203, 164, 78)]

    # Upper composite fascia beam (top 17%) with panel seams + dark timing bezel
    pg[:166, :, :] = np.array([208, 212, 218], np.float32) + g_grain[:166, :, None] * 0.7
    ph[:166, :] = 0.90
    pg[166:194, :, :] = [22, 26, 32]
    ph[166:194, :] = 0.52

    for b in range(3):
        bx = b * bay_w
        acc_c = np.array(team_accents[b % len(team_accents)], np.float32)
        # Fascia team accent stripe + bay header plate
        pg[120:136, bx + 20:bx + bay_w - 20, :] = acc_c
        # Brushed aluminum composite structural piers between garages + corner AO
        pg[194:, bx:bx + 48, :] = np.array([186, 190, 196], np.float32) + g_grain[194:, bx:bx + 48, None]
        pg[194:, bx + bay_w - 48:bx + bay_w, :] = np.array([186, 190, 196], np.float32) + g_grain[194:, bx + bay_w - 48:bx + bay_w, None]
        pg[194:, bx + 42:bx + 48, :] *= 0.76
        pg[194:, bx + bay_w - 48:bx + bay_w - 42, :] *= 0.76
        ph[194:, bx:bx + 48] = 0.88
        ph[194:, bx + bay_w - 48:bx + bay_w] = 0.88

        # Ribbed partially-raised overhead roller shutter door (top 14% of opening)
        ix0, ix1 = bx + 48, bx + bay_w - 48
        shutter_y1 = 276
        pg[194:shutter_y1, ix0:ix1, :] = [56, 60, 66]
        for sy in range(200, shutter_y1, 14):
            pg[sy:sy + 4, ix0:ix1, :] = [34, 38, 44]
            ph[sy:sy + 4, ix0:ix1] = 0.42
        # Soft drop shadow under roller shutter
        pg[shutter_y1:shutter_y1 + 26, ix0:ix1, :] *= 0.55

        # Perspective shadowed & illuminated F1 garage bay interior
        iy0, iy1 = shutter_y1, GH - 8
        # Perspective ceiling gradient + recessed LED light panels
        ceil_y1 = iy0 + 170
        for yy_i in range(iy0, ceil_y1):
            t_c = (yy_i - iy0) / max(1, ceil_y1 - iy0)
            pg[yy_i, ix0:ix1, :] = np.array([74, 78, 86]) * (1.0 - 0.35 * t_c)
        for lx in range(ix0 + 58, ix1 - 80, 130):
            pg[iy0 + 38:iy0 + 96, lx:lx + 64, :] = [214, 228, 242]
            pg[iy0 + 106:iy0 + 148, lx + 12:lx + 52, :] = [168, 184, 202]

        # Inner side walls & rear workbench/cabinets with team-colored tool chest accent
        back_y0, back_y1 = ceil_y1, iy1 - 245
        pg[back_y0:back_y1, ix0:ix1, :] = [36, 40, 48]
        pg[back_y0:back_y1, ix0:ix0 + 36, :] = [26, 29, 35]
        pg[back_y0:back_y1, ix1 - 36:ix1, :] = [26, 29, 35]
        # Workbench cabinets & dual glowing telemetry monitors
        pg[back_y0 + 35:back_y1 - 25, ix0 + 68:ix1 - 68, :] = [48, 52, 60]
        pg[back_y1 - 125:back_y1 - 115, ix0 + 76:ix1 - 76, :] = acc_c
        pg[back_y0 + 55:back_y0 + 125, ix0 + 115:ix0 + 235, :] = [28, 136, 184]
        pg[back_y0 + 55:back_y0 + 125, ix1 - 235:ix1 - 115, :] = [28, 136, 184]
        # Rear central pit service doorway
        cx_g = (ix0 + ix1) // 2
        pg[back_y0 + 45:back_y1, cx_g - 38:cx_g + 38, :] = [20, 22, 26]

        # Light epoxy garage floor with recessed overhead light reflections & tile seams
        fl_h = iy1 - back_y1
        for yy_f in range(back_y1, iy1):
            tf = (yy_f - back_y1) / max(1, fl_h)
            pg[yy_f, ix0:ix1, :] = np.array([104, 110, 118]) + tf * np.array([34, 34, 34]) + g_grain[yy_f, ix0:ix1, None] * 0.5
        for fx_t in range(ix0 + 96, ix1 - 40, 96):
            pg[back_y1:iy1, fx_t:fx_t + 2, :] *= 0.85
        # Soft light bounce on floor
        pg[back_y1 + 40:iy1 - 30, cx_g - 150:cx_g + 150, :] += 14.0
        ph[iy0:iy1, ix0:ix1] = 0.14

    atomic_save_img(Image.fromarray(np.clip(pg, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_dubai_pit_garage_2k.png')
    atomic_save_img(height_to_normal(ph, strength=4.2), TEX_OUT / 'linear_dubai_pit_garage_n_2k.png')

    # ------------------------------------------------------------------
    # 7. Commercial Roof Membrane (1024x1024) + PTFE Grandstand Canopy (1024x1024)
    # ------------------------------------------------------------------
    T = 1024
    rf = np.full((T, T, 3), [138, 134, 126], np.float32)
    rf_n = gaussian_filter(rng.normal(0.0, 7.0, (T, T)), 1.4, mode='wrap')
    rf += rf_n[..., None]
    rh = np.clip(0.5 + rf_n * 0.02, 0.0, 1.0)
    for k in range(0, T, 128):
        rf[k:k + 4, :, :] *= 0.78
        rf[:, k:k + 4, :] *= 0.80
        rh[k:k + 4, :] = 0.35
        rh[:, k:k + 4] = 0.35
    atomic_save_img(Image.fromarray(np.clip(rf, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_dubai_roof_membrane.png')
    atomic_save_img(height_to_normal(rh, strength=2.6), TEX_OUT / 'linear_dubai_roof_membrane_n.png')

    # PTFE canopy fabric (welded tension panels + rib shadow gradient)
    cy, cx = np.mgrid[0:T, 0:T].astype(np.float32)
    rib_p = np.abs(np.sin((cx / T) * 8.0 * np.pi))
    seam_p = np.abs(np.sin((cy / T) * 16.0 * np.pi))
    ptfe_h = np.clip(0.35 + 0.55 * rib_p + 0.06 * seam_p, 0.0, 1.0)
    ptfe = np.full((T, T, 3), [228, 232, 236], np.float32) * (0.91 + 0.09 * ptfe_h[..., None])
    ptfe[rib_p < 0.04] *= 0.86
    atomic_save_img(Image.fromarray(np.clip(ptfe, 0, 255).astype(np.uint8), 'RGB'), TEX_OUT / 'srgb_dubai_canopy_ptfe.png')
    atomic_save_img(height_to_normal(ptfe_h, strength=2.4), TEX_OUT / 'linear_dubai_canopy_ptfe_n.png')


def main():
    TEX_OUT.mkdir(parents=True, exist_ok=True)
    # 1. Reused track materials
    copy_resized(RES / 'track_materials/road_and_surfaces/linear_austin_asphalt_n.png', TEX_OUT / 'linear_dubai_asphalt_n.png', 1024, mode='RGB')
    copy_resized(RES / 'track_materials/road_and_surfaces/srgb_monaco_street_asphalt.png', TEX_OUT / 'srgb_dubai_street_asphalt.png', 1024)
    copy_resized(RES / 'track_materials/road_and_surfaces/srgb_monaco_street_asphalt.png', TEX_OUT / 'srgb_dubai_pit_asphalt.png', 1024, tint_rgb=(0.94, 0.96, 1.0))
    copy_resized(RES / 'track_materials/road_and_surfaces/srgb_monaco_concrete.png', TEX_OUT / 'srgb_dubai_concrete.png', 1024)
    copy_resized(RES / 'track_materials/road_and_surfaces/srgb_monaco_pavement.png', TEX_OUT / 'srgb_dubai_pavement.png', 1024)
    copy_resized(RES / 'track_materials/road_and_surfaces/linear_monaco_pavement_n.png', TEX_OUT / 'linear_dubai_pavement_n.png', 1024, mode='RGB')

    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_singapore_barrier_concrete.png', TEX_OUT / 'srgb_dubai_barrier_concrete.png', 1024)
    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_monaco_armco.png', TEX_OUT / 'srgb_dubai_armco.png', 1024)
    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_austin_block_barrier.png', TEX_OUT / 'srgb_dubai_block_barrier.png', 1024)
    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_monaco_tunnel_wall.png', TEX_OUT / 'srgb_dubai_tunnel_wall.png', 1024)
    copy_resized(RES / 'track_materials/kerbs_and_barriers/srgb_singapore_fence.png', TEX_OUT / 'srgb_dubai_fence.png', 1024)
    bleed_rgba(TEX_OUT / 'srgb_dubai_fence.png')

    copy_resized(RES / 'track_materials/grass_and_ground/srgb_monaco_water.png', TEX_OUT / 'srgb_dubai_water.png', 1024, tint_rgb=(0.86, 1.08, 1.14))
    copy_resized(RES / 'track_materials/grass_and_ground/linear_water_normal.png', TEX_OUT / 'linear_dubai_water_n.png', 1024, mode='RGB')

    copy_resized(RES / 'track_materials/crowds_and_buildings/srgb_crowd_atlas_2k.png', TEX_OUT / 'srgb_dubai_crowd_2k.png', 2048)
    bleed_rgba(TEX_OUT / 'srgb_dubai_crowd_2k.png')
    copy_resized(RES / 'track_materials/crowds_and_buildings/srgb_facade_trim_2k.png', TEX_OUT / 'srgb_dubai_facade_trim_2k.png', 2048)
    copy_resized(RES / 'track_materials/crowds_and_buildings/linear_facade_trim_n_2k.png', TEX_OUT / 'linear_dubai_facade_trim_n_2k.png', 2048, mode='RGB')
    copy_resized(RES / 'track_materials/crowds_and_buildings/srgb_grandstand_seats.png', TEX_OUT / 'srgb_dubai_grandstand_seats.png', 1024)

    copy_resized(RES / 'track_materials/pit_lane/pit_attenuator.png', TEX_OUT / 'srgb_dubai_pit_attenuator.png', 1024)
    copy_resized(RES / 'track_materials/pit_lane/pit_sign_80.png', TEX_OUT / 'srgb_dubai_pit_sign_80.png', 1024)

    # 2. Extract embedded textures from reusable GLBs
    extract_glb_images(RES / 'trees/blender_3d_trees/trees_mediterranean_monaco.glb', {
        'srgb_monaco_photo_foliage_2k.png': ('srgb_dubai_veg_foliage_2k.png', 2048),
        'srgb_monaco_photo_bark_2k.png': ('srgb_dubai_veg_bark_2k.png', 2048),
        'linear_monaco_photo_bark_n_2k.png': ('linear_dubai_veg_bark_n_2k.png', 2048),
    })
    calibrate_palm_foliage(TEX_OUT / 'srgb_dubai_veg_foliage_2k.png')
    extract_glb_images(RES / 'props/yacht_variants.glb', {
        'srgb_monaco_props2_yacht_2k.png': ('srgb_dubai_yacht_2k.png', 2048),
    })
    extract_glb_images(RES / 'props/trackside_furniture.glb', {
        'srgb_austin_trackside_kit.png': ('srgb_dubai_trackkit.png', 1024),
    })

    # 3. Abu Dhabi signature custom PBR textures & micro-props
    make_track_asphalt()
    make_yas_blue_runoff()
    make_kerb()
    make_sand_and_grass()
    make_startline_and_pitdecals()
    make_grid_and_micro_props()
    make_sponsor_banners()
    make_architectural_textures()

    files = sorted(TEX_OUT.glob('*.png'))
    print(f'Generated {len(files)} textures in {TEX_OUT}')


if __name__ == '__main__':
    main()
