"""Minimal glTF 2.0 binary reader returning Unity-world-space triangles for pit_lane_extract_nov05.py."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
COMP_COUNT = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def _quat_to_mat4(q):
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy), 0.0],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx), 0.0],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _node_matrix(nd: dict) -> np.ndarray:
    if 'matrix' in nd:
        return np.array(nd['matrix'], dtype=np.float64).reshape(4, 4).T
    M = np.eye(4, dtype=np.float64)
    if 'scale' in nd:
        sx, sy, sz = nd['scale']
        M = M @ np.diag([sx, sy, sz, 1.0])
    if 'rotation' in nd:
        M = _quat_to_mat4(nd['rotation']) @ M
    if 'translation' in nd:
        tx, ty, tz = nd['translation']
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [tx, ty, tz]
        M = T @ M
    return M


class Glb:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        raw = self.path.read_bytes()
        jlen = struct.unpack_from('<I', raw, 12)[0]
        self.gltf = json.loads(raw[20:20 + jlen].decode('utf-8'))
        blen, _ = struct.unpack_from('<I4s', raw, 20 + jlen)
        b_off = 20 + jlen + 8
        self.bin = raw[b_off:b_off + blen]
        self._prims = self._load_primitives()

    def _read_acc(self, idx: int) -> np.ndarray:
        acc = self.gltf['accessors'][idx]
        bv = self.gltf['bufferViews'][acc['bufferView']]
        dt = np.dtype(COMP_DTYPE[acc['componentType']])
        nc = COMP_COUNT[acc['type']]
        cnt = acc['count']
        off = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
        stride = bv.get('byteStride', dt.itemsize * nc)
        if stride == dt.itemsize * nc:
            arr = np.frombuffer(self.bin, dtype=dt, count=cnt * nc, offset=off).reshape((cnt, nc) if nc > 1 else (cnt,))
        else:
            raw = memoryview(self.bin)[off:off + stride * cnt]
            arr = np.empty((cnt, nc) if nc > 1 else (cnt,), dtype=dt)
            for i in range(cnt):
                row = np.frombuffer(raw, dtype=dt, count=nc, offset=i * stride)
                arr[i] = row if nc > 1 else row[0]
        return np.array(arr, copy=True)

    def _load_primitives(self):
        nodes = self.gltf.get('nodes', [])
        meshes = self.gltf.get('meshes', [])
        mats = self.gltf.get('materials', [])
        scenes = self.gltf.get('scenes', [])
        roots = scenes[self.gltf.get('scene', 0)].get('nodes', []) if scenes else []

        # Walk scene tree accumulating transforms
        instances = []

        def walk(ni: int, parent_M: np.ndarray):
            nd = nodes[ni]
            M = parent_M @ _node_matrix(nd)
            if 'mesh' in nd:
                instances.append((nd.get('name', f'node_{ni}'), nd['mesh'], M))
            for ch in nd.get('children', []):
                walk(ch, M)

        for r in roots:
            walk(r, np.eye(4, dtype=np.float64))

        prims = []
        for nname, mi, M in instances:
            mesh = meshes[mi]
            mname = mesh.get('name', f'mesh_{mi}')
            rot = M[:3, :3]
            trn = M[:3, 3]
            for p in mesh.get('primitives', []):
                attrs = p.get('attributes', {})
                if 'POSITION' not in attrs:
                    continue
                pos = self._read_acc(attrs['POSITION']).astype(np.float64) @ rot.T + trn
                # Convert glTF right-handed to Unity world space (glTFast negates X)
                pos[:, 0] = -pos[:, 0]
                if 'indices' in p:
                    idx = self._read_acc(p['indices']).astype(np.int64).reshape(-1, 3)
                else:
                    idx = np.arange(len(pos), dtype=np.int64).reshape(-1, 3)
                if len(idx) == 0:
                    continue
                tris = pos[idx]
                mat_idx = p.get('material')
                mat_name = mats[mat_idx].get('name', '') if mat_idx is not None else ''
                pmin = pos.min(axis=0)
                pmax = pos.max(axis=0)
                size = np.maximum(pmax - pmin, 1e-4)
                prims.append(dict(
                    node=nname, mesh=mname, mat=mat_name,
                    tris=tris, pmin=pmin, pmax=pmax, size=size,
                ))
        return prims

    @staticmethod
    def _filter_bounds(tris: np.ndarray, pmin: np.ndarray, pmax: np.ndarray, bounds):
        if bounds is None:
            return tris
        lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
        if len(lo) == 2:
            if pmax[0] < lo[0] or pmin[0] > hi[0] or pmax[2] < lo[1] or pmin[2] > hi[1]:
                return None
            tmin = tris[:, :, [0, 2]].min(axis=1)
            tmax = tris[:, :, [0, 2]].max(axis=1)
            keep = (tmax[:, 0] >= lo[0]) & (tmin[:, 0] <= hi[0]) & (tmax[:, 1] >= lo[1]) & (tmin[:, 1] <= hi[1])
            return tris[keep]
        if (pmax < lo).any() or (pmin > hi).any():
            return None
        tmin = tris.min(axis=1)
        tmax = tris.max(axis=1)
        keep = ((tmax >= lo) & (tmin <= hi)).all(axis=1)
        return tris[keep]

    def material_triangles(self, pred, bounds=None):
        all_t, all_n = [], []
        for pr in self._prims:
            if not pred(pr['mat']):
                continue
            t = self._filter_bounds(pr['tris'], pr['pmin'], pr['pmax'], bounds)
            if t is None or len(t) == 0:
                continue
            all_t.append(t)
            all_n.append(np.full(len(t), pr['mat'], dtype=object))
        if not all_t:
            return np.zeros((0, 3, 3), dtype=np.float64), np.zeros(0, dtype=object)
        return np.concatenate(all_t, axis=0), np.concatenate(all_n, axis=0)

    def labelled_triangles(self, bounds=None):
        all_t, all_o, labels = [], [], []
        for pr in self._prims:
            t = self._filter_bounds(pr['tris'], pr['pmin'], pr['pmax'], bounds)
            if t is None or len(t) == 0:
                continue
            k = len(labels)
            labels.append((pr['node'], pr['mesh'], pr['mat'], pr['size']))
            all_t.append(t)
            all_o.append(np.full(len(t), k, dtype=np.int64))
        if not all_t:
            return np.zeros((0, 3, 3), dtype=np.float64), np.zeros(0, dtype=np.int64), []
        return np.concatenate(all_t, axis=0), np.concatenate(all_o, axis=0), labels
