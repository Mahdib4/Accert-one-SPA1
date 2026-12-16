#!/usr/bin/env python3
"""SuzukaCircuit manifest, coverage-textures, RoadDetail, RoadLayers & shared shader textures installer.

Read-merges existing JSONs so BOTH DubaiCircuit and SpaCircuit entries remain completely untouched while adding SuzukaCircuit:
  - Assets/Models/Circuits/SuzukaCircuit/coverage_textures.txt
  - Assets/Models/Circuits/coverage-textures.json (merged)
  - Assets/Resources/ApexFormula/Graphics/RoadDetail/manifest.json (merged)
  - Assets/Resources/ApexFormula/Graphics/RoadLayers/SuzukaCircuit_lap.png (256x8192 linear RGBA)
  - Assets/Resources/ApexFormula/Graphics/RoadLayers/SuzukaCircuit_{kerb,wall,foam,armco}_{normal,mask}.png
  - Assets/Resources/ApexFormula/Graphics/RoadLayers/SuzukaCircuit_backdrop_detail.png
  - Assets/Resources/ApexFormula/Graphics/RoadLayers/layers.json (merged)
"""
import json
import math
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from suzuka_geo import PIPELINE_DIR, UNITY_PROJECT  # noqa: E402
from suzuka_track import DEM, Track, gauss_circ  # noqa: E402

RES = PIPELINE_DIR / 'Resources' / 'assets'
GLB_PATH = UNITY_PROJECT / 'Assets' / 'Models' / 'Circuits' / 'SuzukaCircuit' / 'suzuka_circuit.glb'
TEX_DIR = GLB_PATH.parent / 'MobileTextures'
COVER_JSON = UNITY_PROJECT / 'Assets' / 'Models' / 'Circuits' / 'coverage-textures.json'
COVER_TXT = GLB_PATH.parent / 'coverage_textures.txt'
ROAD_DETAIL = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Graphics' / 'RoadDetail' / 'manifest.json'
LAYERS_DIR = UNITY_PROJECT / 'Assets' / 'Resources' / 'ApexFormula' / 'Graphics' / 'RoadLayers'
LAYERS_JSON = LAYERS_DIR / 'layers.json'

DUST_COLOR = [0.260, 0.250, 0.230]  # Warm coastal Mie volcanic grit / rubber dust tint


def write_json(path: Path, obj, indent=1, ascii_only=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=indent, ensure_ascii=ascii_only) + '\n',
                   encoding='ascii' if ascii_only else 'utf-8')
    os.replace(tmp, path)


def read_json_or(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            pass
    return default


def copy_atomic(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def glb_materials(path: Path):
    raw = path.read_bytes()
    n = struct.unpack_from('<I', raw, 12)[0]
    gltf = json.loads(raw[20:20 + n].decode('utf-8'))
    uris = [img['uri'].split('/')[-1] for img in gltf.get('images', [])]
    tex = gltf.get('textures', [])
    out = {}
    for m in gltf.get('materials', []):
        b = m.get('pbrMetallicRoughness', {}).get('baseColorTexture')
        base = uris[tex[b['index']]['source']] if b is not None else None
        out[m['name']] = (base, m.get('alphaMode', 'OPAQUE'), float(m.get('alphaCutoff', 0.5)))
    return out


def mean_srgb(path: Path) -> float:
    a = np.asarray(Image.open(path).convert('RGB'), np.float64) / 255.0
    return float((a @ [0.2126, 0.7152, 0.0722]).mean())


def build_lap_map(out_png: Path):
    track = Track(DEM())
    W, H = 256, 8192
    s_idx = np.linspace(0, track.n, H, endpoint=False).astype(int) % track.n
    kappa = gauss_circ(track.kappa, 6.0)[s_idx]
    vc = np.minimum(92.0, np.sqrt(45.0 / np.maximum(np.abs(kappa), 1e-4)))
    v = vc.copy()
    for _ in range(2):
        for k in range(H):
            v[k] = min(v[k], math.sqrt(v[k - 1] ** 2 + 2 * 11.0 * (track.length2d / H)))
        for k in range(H - 1, -1, -1):
            v[k] = min(v[k], math.sqrt(v[(k + 1) % H] ** 2 + 2 * 36.0 * (track.length2d / H)))
    brake = np.clip(-(np.roll(v, -1) - v) * v / 42.0, 0.0, 1.0)
    line_u = 0.5 - 0.34 * np.tanh(kappa * 42.0)

    u = np.linspace(0.0, 1.0, W)[None, :]
    dist_line = np.abs(u - line_u[:, None])
    rubber = np.exp(-0.5 * (dist_line / 0.11) ** 2) * (0.48 + 0.42 * brake[:, None])

    edge_dist = np.minimum(u, 1.0 - u)
    edge_dust = np.clip((0.18 - edge_dist) / 0.16, 0.0, 1.0) * 0.30
    marble_band = np.exp(-0.5 * ((dist_line - 0.24) / 0.07) ** 2) * 0.24 * (1.0 - edge_dust * 2.0)
    offline_g = np.clip(0.5 + marble_band - edge_dust, 0.16, 0.82)

    rng = np.random.default_rng(1962)
    tone = gaussian_filter(rng.normal(0.5, 0.14, (H // 16, W // 8)), sigma=1.5)
    tone = np.array(Image.fromarray(np.clip(tone * 255, 0, 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR), np.float32) / 255.0
    alpha = np.clip(0.55 + 0.35 * rubber - 0.15 * edge_dust, 0.1, 1.0)

    rgba = np.stack([
        np.clip(rubber * 255, 0, 255),
        np.clip(offline_g * 255, 0, 255),
        np.clip(tone * 255, 0, 255),
        np.clip(alpha * 255, 0, 255),
    ], -1).astype(np.uint8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix('.tmp.png')
    Image.fromarray(rgba, 'RGBA').save(tmp, 'PNG', optimize=False)
    os.replace(tmp, out_png)
    return track.length2d


def main():
    if not GLB_PATH.exists():
        raise SystemExit(f'Missing installed GLB: {GLB_PATH}')
    mats = glb_materials(GLB_PATH)

    # 1. Merge coverage-textures.json (preserving DubaiCircuit & SpaCircuit!)
    cov_existing = read_json_or(COVER_JSON, {'textures': []}).get('textures', [])
    cov_kept = [t for t in cov_existing if 'Circuits/SuzukaCircuit/' not in t.get('path', '')]
    cov_new = []
    cov_txt = []
    seen = set()
    for _, (base, alpha, cutoff) in sorted(mats.items()):
        if alpha == 'MASK' and base and base not in seen:
            seen.add(base)
            cov_new.append({'path': f'Assets/Models/Circuits/SuzukaCircuit/MobileTextures/{base}', 'cutoff': cutoff})
            cov_txt.append(f'{base} cutoff={cutoff}')
    write_json(COVER_JSON, {'textures': cov_kept + cov_new}, indent=1, ascii_only=True)
    COVER_TXT.write_text('\n'.join(cov_txt) + '\n', encoding='ascii')

    # 2. Merge RoadDetail/manifest.json
    rd_existing = read_json_or(ROAD_DETAIL, {'entries': []}).get('entries', [])
    rd_kept = [e for e in rd_existing if e.get('circuit') != 'SuzukaCircuit']
    road_specs = {
        'Suzuka_Asphalt': 12.0,
        'Suzuka_RunOff': 8.0,
        'Suzuka_RunOffStripe': 6.0,
        'Suzuka_Gravel': 6.0,
        'Suzuka_StreetAsphalt': 8.0,
        'Suzuka_PitLane': 8.0,
    }
    rd_new = []
    for mat_name, tiling in road_specs.items():
        if mat_name not in mats or not mats[mat_name][0]:
            continue
        mean = mean_srgb(TEX_DIR / mats[mat_name][0])
        rd_new.append({
            'circuit': 'SuzukaCircuit',
            'material': mat_name,
            'mode': 'detail',
            'tint': round(min(1.0, 0.42 / max(mean, 1e-4)), 3),
            'detailTiling': tiling,
            'normalStrength': 0.42,
            'meanBefore': round(mean, 3),
            'target': 0.42,
            'solid': False,
        })
    write_json(ROAD_DETAIL, {'entries': rd_kept + rd_new}, indent=1, ascii_only=True)

    # 3. RoadLayers textures + merge layers.json
    lap_len = build_lap_map(LAYERS_DIR / 'SuzukaCircuit_lap.png')
    kb_dir = RES / 'track_materials' / 'kerbs_and_barriers'
    rd_dir = RES / 'track_materials' / 'road_and_surfaces'
    gg_dir = RES / 'track_materials' / 'grass_and_ground'

    copy_pairs = [
        (kb_dir / 'SilverstoneGP_kerb_normal.png', LAYERS_DIR / 'SuzukaCircuit_kerb_normal.png'),
        (kb_dir / 'SilverstoneGP_kerb_mask.png', LAYERS_DIR / 'SuzukaCircuit_kerb_mask.png'),
        (kb_dir / 'Monaco_wall_normal.png', LAYERS_DIR / 'SuzukaCircuit_wall_normal.png'),
        (kb_dir / 'Monaco_wall_mask.png', LAYERS_DIR / 'SuzukaCircuit_wall_mask.png'),
        (kb_dir / 'Monaco_tunnel_normal.png', LAYERS_DIR / 'SuzukaCircuit_tunnel_normal.png'),
        (kb_dir / 'Monaco_tunnel_mask.png', LAYERS_DIR / 'SuzukaCircuit_tunnel_mask.png'),
        (kb_dir / 'SilverstoneGP_tyre_normal.png', LAYERS_DIR / 'SuzukaCircuit_foam_normal.png'),
        (kb_dir / 'SilverstoneGP_tyre_mask.png', LAYERS_DIR / 'SuzukaCircuit_foam_mask.png'),
        (kb_dir / 'Monaco_armco_normal.png', LAYERS_DIR / 'SuzukaCircuit_armco_normal.png'),
        (kb_dir / 'Monaco_armco_mask.png', LAYERS_DIR / 'SuzukaCircuit_armco_mask.png'),
        (rd_dir / 'RoadMicro_a.png', LAYERS_DIR / 'RoadMicro_a.png'),
        (rd_dir / 'RoadMicro_normal.png', LAYERS_DIR / 'RoadMicro_normal.png'),
        (rd_dir / 'RoadMid.png', LAYERS_DIR / 'RoadMid.png'),
        (rd_dir / 'Grime.png', LAYERS_DIR / 'Grime.png'),
        (gg_dir / 'GrassMacro.png', LAYERS_DIR / 'GrassMacro.png'),
        (rd_dir / 'srgb_monaco_rock.png', LAYERS_DIR / 'SuzukaCircuit_backdrop_detail.png'),
    ]
    for src_p, dst_p in copy_pairs:
        if src_p.exists():
            copy_atomic(src_p, dst_p)

    defaults = dict(
        smoothness=0.22, microNormal=0.90, microTile=2.0, microTile2=7.34,
        midTile=6.0, midAlbedo=0.35, rubberDark=0.62, dustAmount=0.38,
        marbleDark=0.58, patchDark=0.16, seamDark=0.48, paintWear=0.35,
    )
    entries_new = []
    if 'Suzuka_Asphalt' in mats:
        d = {'circuit': 'SuzukaCircuit', 'material': 'Suzuka_Asphalt', 'kind': 'lap', 'gain': 0.98, 'dustColor': DUST_COLOR}
        d.update(defaults)
        entries_new.append(d)
    for m in ('Suzuka_RunOff', 'Suzuka_RunOffStripe', 'Suzuka_StreetAsphalt', 'Suzuka_PitLane'):
        if m in mats:
            d = {'circuit': 'SuzukaCircuit', 'material': m, 'kind': 'nolap', 'gain': 0.98, 'dustColor': DUST_COLOR}
            d.update(defaults)
            entries_new.append(d)
    for m_k in ('Suzuka_Kerb', 'Suzuka_SausageKerb'):
        if m_k in mats:
            entries_new.append({
                'circuit': 'SuzukaCircuit', 'material': m_k, 'kind': 'kerb', 'gain': 1.0,
                'dustColor': DUST_COLOR, 'normal': 'SuzukaCircuit_kerb_normal.png', 'mask': 'SuzukaCircuit_kerb_mask.png',
                'baseTileV': 1.0, 'smoothness': 0.4, 'metallic': 0.0, 'normalScale': 1.0,
                'grimeAmount': 0.28, 'grimeTile': 3.7, 'kerbRubber': 0.55,
            })
    for m_n, kind, n_f, mk_f in [
        ('Suzuka_ConcreteBarrier', 'wall', 'SuzukaCircuit_wall_normal.png', 'SuzukaCircuit_wall_mask.png'),
        ('Suzuka_TunnelWall', 'wall', 'SuzukaCircuit_tunnel_normal.png', 'SuzukaCircuit_tunnel_mask.png'),
        ('Suzuka_Tyres', 'foam', 'SuzukaCircuit_foam_normal.png', 'SuzukaCircuit_foam_mask.png'),
        ('Suzuka_Armco', 'armco', 'SuzukaCircuit_armco_normal.png', 'SuzukaCircuit_armco_mask.png'),
    ]:
        if m_n in mats:
            entries_new.append({
                'circuit': 'SuzukaCircuit', 'material': m_n, 'kind': kind, 'gain': 1.0,
                'dustColor': DUST_COLOR, 'normal': n_f, 'mask': mk_f,
                'baseTileV': 1.0, 'smoothness': 0.25, 'metallic': 0.0, 'normalScale': 1.0,
                'grimeAmount': 0.28, 'grimeTile': 3.7, 'kerbRubber': 0.0,
            })

    layers_existing = read_json_or(LAYERS_JSON, {'circuits': [], 'entries': []})
    circuits_kept = [c for c in layers_existing.get('circuits', []) if c.get('circuit') != 'SuzukaCircuit']
    entries_kept = [e for e in layers_existing.get('entries', []) if e.get('circuit') != 'SuzukaCircuit']
    circuits_kept.append({'circuit': 'SuzukaCircuit', 'lapLength': round(lap_len, 1), 'gain': 0.98, 'dustColor': DUST_COLOR})
    write_json(LAYERS_JSON, {'circuits': circuits_kept, 'entries': entries_kept + entries_new}, indent=1, ascii_only=True)
    print(f'Manifests merged: +{len(cov_new)} Suzuka coverage, +{len(rd_new)} RoadDetail, '
          f'lap={lap_len:.1f}m (+{len(entries_new)} RoadLayers entries, total circuits={[c.get("circuit") for c in circuits_kept]})')


if __name__ == '__main__':
    main()
