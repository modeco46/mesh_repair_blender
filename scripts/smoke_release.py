"""Exercise the extracted release archive with its bundled native libraries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import zipfile


def check_cuda_architectures(library: Path) -> None:
    """Check for native Pascal code in every CUDA fat binary of the pinned Windows SDK."""
    data = library.read_bytes()
    groups = []
    for header in re.finditer(bytes.fromhex("50ed55ba"), data):
        version, offset, size = struct.unpack_from("<HHQ", data, header.start()+4)
        if version != 1 or offset != 16:
            continue
        start = header.start()+offset
        group = data[start:start+size]
        # ELF e_machine == EM_CUDA, low byte of e_flags == SM version.
        targets = {group[m.start()+48] for m in re.finditer(b"\x7fELF\x02\x01", group)
                   if m.start()+52 <= len(group) and group[m.start()+18:m.start()+20] == b"\xbe\x00"}
        groups.append(targets)
    assert groups and all(61 in group for group in groups), f"Missing sm_61 in {groups}"
    print("CUDA_BINARY_OK", len(groups), sorted(set.intersection(*groups)))


def write_cube(source: Path) -> None:
    vertices = (
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    )
    faces = (
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (3, 7, 6), (3, 6, 2),
        (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
    )
    with source.open("wb") as stream:
        stream.write(b"MeshRepair smoke".ljust(80, b"\0"))
        stream.write(struct.pack("<I", len(faces)))
        for face in faces:
            points = tuple(float(value) for index in face for value in vertices[index])
            stream.write(struct.pack("<12fH", 0, 0, 0, *points, 0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mesh-repair-release-smoke-") as directory:
        root = Path(directory)
        with zipfile.ZipFile(args.archive) as archive:
            archive.extractall(root)
        package = root / "mesh_repair_blender"
        check_cuda_architectures(next(package.rglob("MRCuda*.dll")))
        # Isolate from the runner's site-packages. A missing native dependency
        # would make all fast unions silently fall back to the exact backend.
        subprocess.run([sys.executable, "-I", "-S", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
import manifold3d as md
left = md.Manifold.cube()
right = left.translate((.5, 0, 0))
union = md.Manifold.batch_boolean([left, right], md.OpType.Add)
assert union.status() == md.Error.NoError and abs(union.volume()-1.5) < 1e-8
print('MANIFOLD_BINARY_OK')
""", str(package / "vendor")], check=True)
        worker = package / "worker.py"
        source = root / "source.stl"
        write_cube(source)
        settings = root / "settings.json"
        settings.write_text('{"quality_mm": 0.05, "disable_cuda": true}', encoding="utf-8")
        result = root / "result.json"
        vertices, faces = root / "vertices.npy", root / "faces.npy"
        command = [
            sys.executable, str(worker), "repair", "--source", str(source), "--settings", str(settings),
            "--job-dir", str(root / "job"), "--progress-file", str(root / "progress.jsonl"),
            "--result-file", str(result), "--vertices", str(vertices), "--faces", str(faces),
        ]
        subprocess.run(command, check=True)
        assert json.loads(result.read_text(encoding="utf-8"))["status"] == "ok"
        report = json.loads((root / "report.json").read_text(encoding="utf-8"))
        assert report["after"]["triangles"] == 12
        assert vertices.stat().st_size > 128 and faces.stat().st_size > 128
        subprocess.run([
            sys.executable, str(worker), "heatmap", "--source", str(source), "--settings", str(settings),
            "--job-dir", str(root / "map-job"), "--progress-file", str(root / "map-progress.jsonl"),
            "--result-file", str(root / "map-result.json"), "--vertices", str(vertices),
            "--distances", str(root / "distances.npy"),
        ], check=True)
        assert json.loads((root / "map-result.json").read_text(encoding="utf-8"))["status"] == "ok"
        assert (root / "distances.npy").is_file()
        print("MESH_REPAIR_RELEASE_SMOKE_OK")


if __name__ == "__main__":
    main()
