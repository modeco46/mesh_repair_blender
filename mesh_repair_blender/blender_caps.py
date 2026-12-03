"""Triangulate individual boundary loops on private BMeshes in background Blender."""
import json
from pathlib import Path
import sys

import bmesh


def fill_rim(data):
    bm = bmesh.new()
    try:
        verts = {i: bm.verts.new(co) for i, co in data['vertices']}
        original_ids = {v: i for i, v in verts.items()}
        for face in data['faces']:
            bm.faces.new([verts[i] for i in face])
        rim = [verts[i] for i in data['rim']]
        edges = [bm.edges.get((v, rim[(i+1) % len(rim)])) for i, v in enumerate(rim)]
        if not all(edge and edge.is_boundary for edge in edges):
            return []
        # The Fill Holes operator used by 3D Print Toolbox calls this BMesh op.
        # Restrict it to one boundary; an inner rim must not become a second lid.
        caps = bmesh.ops.holes_fill(bm, edges=edges, sides=0)['faces']
        if not caps or any(e.is_boundary for e in edges):
            return []
        triangles = [face for face in caps if len(face.verts) == 3]
        polygons = [face for face in caps if len(face.verts) > 3]
        if polygons:
            result = bmesh.ops.triangulate(bm, faces=polygons, ngon_method='BEAUTY')
            triangles.extend(result['faces'])
        return [[original_ids[v] for v in face.verts] for face in triangles]
    finally:
        bm.free()


if __name__ == '__main__':
    root = Path(sys.argv[-1])
    rings = json.loads((root/'rims.json').read_text(encoding='utf-8'))
    triangles = []
    for ring in rings:
        try:
            triangles.append(fill_rim(ring))
        except (KeyError, ValueError, RuntimeError):
            triangles.append([])
    (root/'caps.json').write_text(json.dumps(triangles), encoding='utf-8')
