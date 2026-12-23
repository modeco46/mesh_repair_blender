from types import SimpleNamespace

import pytest

from mesh_repair_blender.bridge import mm_per_blender_unit


def scene(scale):
    return SimpleNamespace(unit_settings=SimpleNamespace(scale_length=scale))


def test_unit_conversion():
    assert mm_per_blender_unit(scene(1), "MILLIMETERS") == 1
    assert mm_per_blender_unit(scene(1), "METERS") == 1000
    assert mm_per_blender_unit(scene(.001), "SCENE") == 1


@pytest.mark.parametrize("scale", [0, -1, float("nan")])
def test_invalid_scene_scale(scale):
    with pytest.raises(ValueError):
        mm_per_blender_unit(scene(scale), "SCENE")


def test_snapshot_export_is_indexed_in_mm_and_handles_a_short_last_block(tmp_path):
    import struct
    import numpy as np
    from mesh_repair_blender.bridge import write_result_stl, _STL_RECORD

    v = tmp_path/"v.npy"
    f = tmp_path/"f.npy"
    target = tmp_path/"result.stl"
    vertices = np.array([[1, 0, 1], [0, 1, 1], [0, 0, 1]], dtype=np.float32)
    faces = np.tile(np.array([1, 2, 0], dtype=np.int32), (262145, 1))
    np.save(v, vertices)
    np.save(f, faces)
    write_result_stl(v, f, target)
    with target.open("rb") as stream:
        stream.seek(80)
        assert struct.unpack("<I", stream.read(4)) == (len(faces),)
        stream.seek(-50, 2)
        assert np.array_equal(np.fromfile(stream, dtype=_STL_RECORD)["vertices"][0], vertices[faces[-1]])
    assert target.stat().st_size == 84 + 50*len(faces)


@pytest.mark.parametrize("invalid", ["index", "nan", "write_failure"])
def test_failed_snapshot_does_not_overwrite_or_leave_partial_file(tmp_path, invalid, monkeypatch):
    import numpy as np
    from mesh_repair_blender import bridge
    v = tmp_path/"v.npy"
    f = tmp_path/"f.npy"
    target = tmp_path/"user.stl"
    target.write_bytes(b"previous")
    points = np.eye(3, dtype=np.float32)
    if invalid == "nan":
        points[0, 1] = np.nan
    if invalid == "write_failure":
        def fail(*args):
            raise OSError("disk full")
        monkeypatch.setattr(bridge, "_write_triangle_block", fail)
    np.save(v, points)
    np.save(f, np.array([[0, 1, 3 if invalid == "index" else 2]], dtype=np.int32))
    with pytest.raises((OSError, ValueError)):
        bridge.write_result_stl(v, f, target)
    assert target.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {target, v, f}
