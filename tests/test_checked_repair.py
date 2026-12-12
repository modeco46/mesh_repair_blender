from dataclasses import replace
import math

import numpy as np
import pytest
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn

from crossing_fixture import crossed_tube, rosette
from mesh_repair_blender.core import checked_repair as checked, engine, inspection, surface_union


def test_checked_surface_is_valid_and_matches_only_identical_input(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('The Check operation started voxels')

    monkeypatch.setattr(engine, 'sparse_repair', forbidden)
    points, faces = crossed_tube()
    source = tmp_path/'model.stl'
    mm.saveMesh(mn.meshFromFacesVerts(faces, points), source)
    trial_dir = tmp_path/'check'
    trial_dir.mkdir()
    settings = engine.Settings(.02, disable_cuda=True, restore_sharp_edges=False, simplify_curved=True,
                               weld_close_vertices=True, collapse_coplanar=True)
    report = inspection.inspect_mesh(source, settings=settings, trial_dir=trial_dir)
    assert report['info']['closed'] and report['info']['self_intersecting_faces'] > 0
    hint = report['tolerance_advice']
    trial = hint['surface_trial']
    assert trial['status'] == 'verified', trial
    q = float(np.float32(hint['surface_mm']))
    assert trial['max_deviation_mm'] <= q < hint['cost_target_mm']
    payload = checked.read_result(trial_dir)
    folder = tmp_path/'repair'
    folder.mkdir()
    for name, data in zip(checked.FILES, payload):
        (folder/name).write_bytes(data)
    export = tmp_path/'source.stl'
    export.write_bytes(source.read_bytes())
    outputs = (folder/'v.npy', folder/'f.npy')
    use = replace(settings, quality_mm=q)
    assert checked.reuse_result(export, settings, hint, folder, outputs) is None
    assert checked.reuse_result(export, replace(use, disable_cuda=False), hint, folder, outputs) is None
    assert checked.reuse_result(export, replace(use, request_voxel_fallback=True), hint, folder, outputs) is None
    mm.saveMesh(mn.meshFromFacesVerts(faces, points+[.01, 0, 0]), export)
    assert checked.reuse_result(export, use, hint, folder, outputs) is None
    export.write_bytes(source.read_bytes())
    (folder/checked.FILES[-1]).write_bytes(b'truncated')
    assert checked.reuse_result(export, use, hint, folder, outputs) is None
    (folder/checked.FILES[-1]).write_bytes(payload[-1])
    result = checked.reuse_result(export, use, hint, folder, outputs)
    assert result['reused_checked_surface'] and 'voxel_passes' not in result
    assert result['surface_union']['method'] == 'union_verified_by_exterior'
    evidence = next(a for a in result['adaptive_repair']['attempts'] if a['operation'] == 'verify_overlap_volume')
    assert evidence['input_volume_mm3'] - evidence['union_volume_mm3'] > evidence['limit_mm3']
    assert evidence['distance_mm'] <= q and evidence['difference_mm3'] <= evidence['limit_mm3']
    assert result['source'] == str(export) and result['settings']['quality_mm'] == q
    mesh = mn.meshFromFacesVerts(np.load(outputs[1]), np.load(outputs[0]))
    info = engine.diagnostics(mesh, mm)
    assert engine.valid(info) and info['components'] == 1 and info['triangles'] == trial['triangles']
    assert info['triangles'] < len(faces)


@pytest.mark.parametrize(('lobes', 'scale'), [(3, 1.), (3, 12.), (5, 3.)])
def test_multiple_crossings_at_different_scales(tmp_path, lobes, scale):
    points, faces = rosette(lobes)
    source = tmp_path/'source.stl'
    mm.saveMesh(mn.meshFromFacesVerts(faces, scale*points), source)
    settings = engine.Settings(.002*scale, disable_cuda=True, restore_sharp_edges=False, simplify_curved=True,
                               weld_close_vertices=True, collapse_coplanar=True)
    report = engine.run(source, settings=settings, work_dir=tmp_path/'job', surface_only=True,
                        array_output=(tmp_path/'v.npy', tmp_path/'f.npy'))
    assert report['surface_union']['method'] == 'union_verified_by_exterior'
    assert engine.valid(report['after']) and report['after']['components'] == 1
    assert report['source_deviation']['max_deviation_mm'] <= settings.quality_mm


def test_overlap_cannot_excuse_a_displaced_or_incomplete_reference():
    mesh = mm.makeCube()
    pair = mesh, engine.diagnostics(mesh, mm)
    volume = mesh.volume()
    assert not surface_union._verify_overlap(pair, pair, mesh, mm, volume, .01, .002, {})
    shifted = mm.Mesh(mesh)
    shifted.transform(mm.AffineXf3f.translation(mm.Vector3f(.02, 0, 0)))
    other = shifted, engine.diagnostics(shifted, mm)
    assert not surface_union._verify_overlap(pair, other, shifted, mm, 2*volume, .01, .002, {})
    shifted.deleteFaces(mn.faceBitSetFromBools(np.arange(12) == 0))
    other = shifted, engine.diagnostics(shifted, mm)
    assert not surface_union._verify_overlap(pair, other, shifted, mm, 2*volume, .01, .002, {})
    assert not surface_union._verify_overlap(pair, pair, shifted, mm, 2*volume, .01, .002, {})


@pytest.mark.parametrize(('shift', 'accepted'), [(.0003, True), (.0009, False), (.0011, False)])
def test_hull_cleanup_shares_the_budget_with_surface_difference(shift, accepted):
    mesh = mm.makeCube()
    reference = mm.Mesh(mesh)
    reference.transform(mm.AffineXf3f.translation(mm.Vector3f(.0013, 0, 0)))
    raw = mm.Mesh(reference)
    raw.transform(mm.AffineXf3f.translation(mm.Vector3f(shift, 0, 0)))
    pair = mesh, engine.diagnostics(mesh, mm)
    hull = reference, engine.diagnostics(reference, mm)
    audit = {}
    assert surface_union._verify_overlap(pair, hull, raw, mm, 2*mesh.volume(), .01, .002, audit) is accepted
    assert bool(audit['hull_cleanup']['verified']) is (shift <= .001)


def test_surface_only_inspection_never_launches_voxels(tmp_path, monkeypatch):
    source = tmp_path/'crossed.stl'
    points, faces = crossed_tube(101, 17)
    mm.saveMesh(mn.meshFromFacesVerts(faces, points), source)
    monkeypatch.setattr(surface_union, 'repair_assembly', lambda *args: (None, None))
    monkeypatch.setattr(engine, 'local_repair', lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(engine, 'sparse_repair', lambda *args, **kwargs: pytest.fail('unexpected voxels'))
    with pytest.raises(engine.SurfaceUnavailable):
        engine.run(source, settings=engine.Settings(.002, disable_cuda=True), surface_only=True)


def test_check_never_retries_at_voxel_price_target(tmp_path, monkeypatch):
    steps = []

    def rejected(source, *, settings, surface_only, **kwargs):
        steps.append(settings.quality_mm)
        assert surface_only
        error = engine.SurfaceUnavailable('failed')
        error.report = {'adaptive_repair': {'tested_surface_mm': .003}}
        raise error

    monkeypatch.setattr(engine, 'run', rejected)
    source = tmp_path/'cube.stl'
    mm.saveMesh(mm.makeCube(), source)
    settings = engine.Settings(.02, disable_cuda=True)
    report = inspection.inspect_mesh(source, settings=settings)
    info = dict(report['info'], self_intersecting_faces=6)
    hint = dict(report['tolerance_advice'], surface_mm=.002, detail_limit_mm=.004, cost_target_mm=.03)
    hint['curve']['source_area_mm2'] = 100.
    args = source, info, hint, settings, tmp_path, engine.Progress(lambda _: None)
    checked.try_surface(*args, 0., None)
    assert not steps
    hint = checked.try_surface(*args, math.inf, None)
    assert steps == pytest.approx([.002, .003])
    assert hint['surface_trial']['status'] == 'rejected'
