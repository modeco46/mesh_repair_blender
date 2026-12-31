"""Blender corner data lives beside the STL for exactly one supervised job."""
from pathlib import Path
import json

import numpy as np


def capture(mesh, obj, faces, mirrored, first, state, folder):
    """Snapshot evaluated data, including per-object material overrides."""
    slots = [slot.material for slot in obj.material_slots]
    if not (slots or mesh.uv_layers or mesh.color_attributes):
        return
    ids = np.empty(len(faces), np.int32)
    mesh.loop_triangles.foreach_get('polygon_index', ids)
    loops = np.empty_like(faces)
    mesh.loop_triangles.foreach_get('loops', loops.ravel())
    if mirrored:
        loops[:, [1, 2]] = loops[:, [2, 1]]
    keys = state.setdefault('layers', [])
    blocks = state.setdefault('blocks', [])
    materials = state.setdefault('slots', [None])
    arrays = {}
    if slots:
        for material in slots:
            if material not in materials:
                materials.append(material)
        indices = np.empty(len(mesh.polygons), np.int32)
        mesh.polygons.foreach_get('material_index', indices)
        mapping = np.array([materials.index(m) for m in slots], np.int32)
        arrays['material'] = mapping[indices[ids].clip(0, len(mapping)-1)]
    for kind, layers in (('uv', mesh.uv_layers), ('color', mesh.color_attributes)):
        for layer in layers:
            if kind == 'color' and layer.name == 'MeshRepair deviation colors':
                continue
            name = (kind, layer.name)
            if name not in keys:
                keys.append(name)
            data = np.empty((len(layer.data), 2 if kind == 'uv' else 4), np.float32)
            layer.data.foreach_get(kind, data.ravel())
            index = faces if kind == 'color' and layer.domain == 'POINT' else loops
            arrays[str(keys.index(name))] = data[index]
    if arrays:
        block = f'corners-{len(blocks)}.npz'
        np.savez(folder/block, **arrays)
        blocks.append((block, first, len(faces)))


def snapshot(state, destination):
    if state.get('blocks'):
        description = {k: state[k] for k in ('layers', 'blocks')}
        (Path(destination).parent/'corners.json').write_text(json.dumps(description), encoding='utf-8')


def _keys(xyz):
    """Orientation-independent binary32 keys. Never join just by vertex ID."""
    p = np.ascontiguousarray(xyz, dtype='<f4').copy()
    p[p == 0.] = 0.
    a = p.view('V12').reshape(-1, 3)
    a.sort(axis=1)
    return a.view('V36').reshape(-1)


def _correspondence(tri, vertices, faces):
    import igl
    keys = _keys(tri)
    order = np.argsort(keys, kind='stable')
    keys = keys[order]
    ids = np.empty(len(faces), np.int64)
    weights = np.zeros((len(faces), 3, 3), np.float32)
    exact = 0
    tree = None
    for start in range(0, len(faces), 32768):
        sl = slice(start, start+32768)
        points = np.asarray(vertices[faces[sl]], np.float64)
        current = _keys(points)
        found = np.searchsorted(keys, current).clip(max=len(keys)-1)
        same = current == keys[found]
        indices = order[found]
        exact += int(same.sum())
        if same.any():
            weights[sl][same] = (points[same, :, None] == tri[indices[same], None]).all(axis=-1)
        if not same.all():
            if tree is None:
                src = np.ascontiguousarray(tri.reshape(-1, 3), np.float64)
                fs = np.arange(len(src), dtype=np.int64).reshape(-1, 3)
                tree = igl.AABB()
                tree.init(src, fs)
            new = points[~same]
            center = new.mean(axis=1)
            nearest = tree.squared_distance(src, fs, center)[1].reshape(-1)
            if np.any(nearest < 0) or np.any(nearest >= len(tri)):
                raise ValueError('Не найдена исходная грань для переноса атрибутов.')
            indices[~same] = nearest
            # One source chart for the entire face avoids interpolating across
            # an arbitrary UV seam. Clamp the projection at a chart boundary.
            a, b, c = np.asarray(tri[nearest], np.float64).transpose(1, 0, 2)
            p = new-a[:, None]
            x, y = b-a, c-a
            n = np.cross(x, y)
            inv = 1./np.maximum((n*n).sum(axis=1, keepdims=True), 1.e-80)
            u = (p*np.cross(y, n)[:, None]).sum(axis=2)*inv
            v = (p*np.cross(n, x)[:, None]).sum(axis=2)*inv
            w = np.maximum(np.stack((1-u-v, u, v), axis=-1), 0.)
            weights[sl][~same] = w/w.sum(axis=2, keepdims=True)
        ids[sl] = indices
    return ids, weights, exact


def project(source, outputs):
    """Run BVH work inside the worker. Plain STL inputs do no extra work."""
    if __package__:
        from .bridge import _STL_RECORD
    else:
        from bridge import _STL_RECORD
    folder = Path(source).parent
    description = folder/'corners.json'
    if not description.is_file():
        return
    meta = json.loads(description.read_text(encoding='utf-8'))
    tri = np.memmap(source, dtype=_STL_RECORD, mode='r', offset=84)['vertices']
    vertices, faces = [np.load(path, mmap_mode='r', allow_pickle=False) for path in outputs]
    ids, weights, exact = _correspondence(tri, vertices, faces)
    # Sort once. Each object only visits its own destination faces.
    order = ids.argsort()
    ranges = ids[order]
    data = {'material': np.zeros(len(faces), np.int32)}
    for name, start, count in meta['blocks']:
        lo, hi = np.searchsorted(ranges, [start, start+count])
        if lo == hi:
            continue
        with np.load(folder/name, allow_pickle=False) as block:
            for key in block.files:
                values = block[key]
                if key not in data:
                    data[key] = np.zeros((len(faces), 3, values.shape[-1]), np.float32)
                for base in range(lo, hi, 65536):
                    dst = order[base:min(base+65536, hi)]
                    vals = values[ids[dst]-start]
                    data[key][dst] = vals if key == 'material' else weights[dst] @ vals
    np.savez(folder/'result-corners.npz', **data)
    return dict(exact=exact, projected=len(faces)-exact, layers=len(meta['layers']))


def apply(mesh, state, folder):
    path = folder/'result-corners.npz'
    if not path.is_file():
        return
    with np.load(path, allow_pickle=False) as data:
        ids = data['material']
        if ids.max() > 0:
            # Reserve slot zero only when an input actually lacks a material.
            start = int(ids.min() > 0)
            for slot in state['slots'][start:]:
                mesh.materials.append(slot)
            mesh.polygons.foreach_set('material_index', ids-start)
        for i, (kind, name) in enumerate(state['layers']):
            if str(i) not in data:
                continue
            layer = (mesh.uv_layers.new(name=name, do_init=False) if kind == 'uv' else
                     mesh.color_attributes.new(name=name, domain='CORNER', type='FLOAT_COLOR'))
            layer.data.foreach_set(kind, data[str(i)].ravel())
        mesh.update()
