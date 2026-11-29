import numpy as np
import pytest
from meshlib import mrmeshnumpy as mn, mrmeshpy as mm

from mesh_repair_blender.core import engine, local_tolerance, reduction
from mesh_repair_blender.core.deviation import source_deviation


Q = .005


def cube():
    return mm.makeCube(mm.Vector3f.diagonal(1), mm.Vector3f())


@pytest.fixture(scope='module')
def fine_cube():
    mesh = cube()
    settings = mm.SubdivideSettings()
    settings.maxEdgeLen = .06
    settings.maxEdgeSplits = 30000
    settings.maxAngleChangeAfterFlip = 0
    mm.subdivideMesh(mesh, settings)
    return mesh


def raised(mesh, positions, height):
    result = mm.Mesh(mesh)
    vertices = mn.getNumpyVerts(result)
    for x, y in positions:
        vertex = int(np.argmin(np.linalg.norm(vertices-[x, y, 1], axis=1)))
        result.points[mm.VertId(vertex)] += mm.Vector3f(0, 0, height)
    result.invalidateCaches()
    return result


@pytest.mark.parametrize('spike_on_reference', [True, False])
def test_measures_local_peak_in_either_direction_and_translated_coordinates(fine_cube, spike_on_reference):
    spiked = raised(fine_cube, [(.5, .5)], Q*1.11)
    reference, candidate = (spiked, cube()) if spike_on_reference else (cube(), spiked)
    # The closed OpenVDB path compares a centered reference with a world-space candidate.
    origin = mm.Vector3f(4, -3, 2)
    candidate.transform(mm.AffineXf3f.translation(origin))
    info = engine.level_set_distances(reference, candidate, mm, Q, origin, allow_local=True,
                                      acceleration={'cuda_disabled': True})
    assert info['accepted'] and not info['within_step']
    audit = info['local_allowance']
    assert audit['max_deviation_mm'] == pytest.approx(Q*1.11, abs=5e-7)
    assert np.allclose(audit['centers_mm'], [[4.5, -2.5, 3+Q*1.11]], atol=5e-7)
    side = audit['directions']['reference_to_candidate' if spike_on_reference else 'candidate_to_reference']
    assert side['vertices_over_nominal'] == 1 and 0 < side['affected_area_fraction'] <= .005
    assert not engine.level_set_distances(reference, candidate, mm, Q, origin)['accepted']


@pytest.mark.parametrize('ratio,accepted', [(1.119, True), (1.121, False), (1.15, False)])
def test_measured_ceiling(fine_cube, ratio, accepted):
    reference, candidate = fine_cube, raised(fine_cube, [(.5, .5)], ratio*Q)
    info = {'max_deviation_mm': reduction.measured_distance(reference, candidate, mm)}
    assert local_tolerance.accept_measured(reference, candidate, mm, Q, info, {'cuda_disabled': True}) is accepted
    assert ('local_allowance' in info) == accepted


def test_distributed_excesses_and_large_incident_area_are_rejected(fine_cube):
    positions = [(x, y) for x in (.125, .5, .875) for y in (.125, .5, .875)]
    spiked = raised(fine_cube, positions, 1.1*Q)
    flat = cube()
    info = engine.level_set_distances(spiked, flat, mm, Q, allow_local=True, acceleration={'cuda_disabled': True})
    assert not info['accepted'] and info['local_allowance']['reason'] == 'too_many_regions'
    # One offending corner on a coarse cube affects much more than 0.5% of its area.
    coarse = raised(flat, [(0, 0)], 1.1*Q)
    info = engine.level_set_distances(coarse, flat, mm, Q, allow_local=True, acceleration={'cuda_disabled': True})
    assert not info['accepted'] and info['local_allowance']['reason'] == 'affected_area_too_large'


def test_source_map_records_local_exception_at_nominal_heatmap_threshold(tmp_path, fine_cube):
    source = raised(fine_cube, [(.5, .5)], 1.1*Q)
    path = tmp_path/'deviation.npz'
    report = source_deviation(source, cube(), mm, Q, path, {'cuda_disabled': True}, allow_local=True)
    assert report['local_allowance']['accepted']
    assert report['vertices_over_quality'] == 1 and report['warning_threshold_mm'] == Q
    with np.load(path) as data:
        assert float(data['threshold_mm']) == Q
        assert (data['distances_mm'] > Q).sum() == 1


def test_projection_ignores_deleted_vertices_and_keeps_live_ids(fine_cube):
    mesh = cube()
    mesh.transform(mm.AffineXf3f.translation(mm.Vector3f.diagonal(10)))
    removed = mm.FaceBitSet(mesh.topology.getValidFaces())
    mesh.addMesh(raised(fine_cube, [(.5, .5)], Q*1.1))
    mesh.topology.deleteFaces(removed)
    mesh.invalidateCaches()
    assert mesh.topology.numValidVerts() < len(mesh.points.vec_)
    hits = list(local_tolerance.projected_excesses(mesh, cube(), mm, Q, {'cuda_disabled': True}))
    ids = np.concatenate([batch[0] for batch in hits])
    assert len(ids) == 1 and mesh.topology.hasVert(mm.VertId(int(ids[0])))
    assert np.allclose(list(mesh.points[mm.VertId(int(ids[0]))]), [.5, .5, 1+Q*1.1])


def test_native_qem_on_a_closed_model_with_one_thin_tip(tmp_path, fine_cube):
    vertices = mn.getNumpyVerts(fine_cube).copy()
    xy = vertices[:, :2] - .5
    tip = int(np.argmin(np.linalg.norm(vertices-[.5, .5, 1], axis=1)))
    ring = (vertices[:, 2] == 1) & (np.linalg.norm(xy, axis=1) < .048)
    vertices[ring, :2] = .5 + .005*xy[ring]
    vertices[tip, 2] += 1.1*Q
    source = tmp_path/'thin-tip.stl'
    mm.saveMesh(mn.meshFromFacesVerts(mn.getNumpyFaces(fine_cube.topology), vertices), source)
    settings = engine.Settings(Q, simplify_curved=True, collapse_coplanar=True, weld_close_vertices=True,
                               remove_small_shells=True, restore_sharp_edges=False, disable_cuda=True)
    result = engine.run(source, settings=settings, work_dir=tmp_path/'work',
                        array_output=(tmp_path/'verts.npy', tmp_path/'faces.npy'))
    assert engine.valid(result['after']) and result['after']['triangles'] < 100
    simplification = result['simplification']
    assert simplification['accepted'] and simplification['search_stop'] == 'isolated_deviation_reached'
    assert len(simplification['attempts']) == 1
    audit = result['source_deviation']['local_allowance']
    assert audit['accepted'] and audit['directions']['source_to_result']['vertices_over_nominal'] == 1
    assert audit['max_deviation_mm'] == pytest.approx(1.1*Q, abs=5e-7)


def test_caps_obvious_failure_only_and_skips_clean_direction_in_local_audit(fine_cube, monkeypatch):
    far = raised(fine_cube, [(.5, .5)], Q*1.5)
    flat = cube()
    report = {}
    measured = reduction.measured_distance(flat, far, mm, report, Q*1.2)
    assert Q*1.2 < measured < Q*1.201 and report['max_is_lower_bound']
    assert 'source_to_result_mm' not in report
    reverse_report = {}
    assert reduction.measured_distance(far, flat, mm, reverse_report, Q*1.2) == measured
    assert reverse_report['result_to_source_mm'] < Q

    near = raised(fine_cube, [(.5, .5)], Q*1.1)
    report = {}
    report['max_deviation_mm'] = reduction.measured_distance(near, flat, mm, report, Q*1.2)
    calls = []
    project = local_tolerance.projected_excesses

    def track(source, target, *args):
        calls.append(source)
        return project(source, target, *args)

    monkeypatch.setattr(local_tolerance, 'projected_excesses', track)
    assert local_tolerance.accept_measured(near, flat, mm, Q, report, {'cuda_disabled': True})
    assert calls == [near]
    assert 'max_is_lower_bound' not in report


def test_compact_seed_preserves_nominal_source_tolerance_in_refinement_and_planar_finish(fine_cube, monkeypatch):
    original = raised(fine_cube, [(.5, .5)], 1.1*Q)
    reconstructed = raised(fine_cube, [(.5, .5)], .2*Q)
    medium = cube()
    subdivide = mm.SubdivideSettings()
    subdivide.maxEdgeLen, subdivide.maxAngleChangeAfterFlip = .15, 0
    mm.subdivideMesh(medium, subdivide)
    seed = raised(medium, [(.5, .5)], .18*Q)
    flat = cube()
    monkeypatch.setattr(engine, 'DENSE_MESH_FACES', 1000)
    monkeypatch.setattr(reduction, 'propose_reduction',
                        lambda mesh, *args, **options: (seed if mesh is reconstructed else flat, [{}]))
    settings = engine.Settings(Q, simplify_curved=True, collapse_coplanar=True)
    tracker = engine.Progress(lambda _: None)
    report = {'after': engine.diagnostics(reconstructed, mm), 'warnings': [], 'steps': [],
              'acceleration': {'cuda_disabled': True}}
    kept = engine.simplify_attempts(reconstructed, None, mm, settings, tracker, report, lambda _: None, None, original)
    assert kept is seed and len(report['simplification']['attempts']) >= 2
    assert report['simplification']['level_set_source_check']['within_step']
    result = engine.finish_planar_faces(reconstructed, kept, mm, settings, tracker, report, lambda _: None, original)
    assert result is seed and report['planar_finish']['reason'] == 'level_set_distance_exceeds_step'


@pytest.mark.parametrize('strict', [False, True])
def test_dense_worker_accepts_compact_local_exception_only_in_measured_mode(tmp_path, monkeypatch, fine_cube, strict):
    src = tmp_path/'one-spike.stl'
    mm.saveMesh(raised(fine_cube, [(.5, .5)], Q*1.1), src)
    monkeypatch.setattr(engine, 'DENSE_MESH_FACES', 1000)
    # Supply the same compact proposal in both modes. The complete worker
    # performs the actual topology, volume, distance and export checks.
    monkeypatch.setattr(reduction, 'propose_reduction', lambda *args, **kwargs: (cube(), [{}]))
    report = engine.run(src, settings=engine.Settings(Q, simplify_curved=True, strict_tolerance=strict,
                                                     disable_cuda=True), work_dir=tmp_path/'job',
                        array_output=(tmp_path/'v.npy', tmp_path/'f.npy'))
    summary = report['simplification']
    assert report['status'] == 'repaired' and engine.valid(report['after'])
    if strict:
        assert not summary['accepted'] and report['after']['triangles'] == report['before']['triangles']
        assert 'local_allowance' not in report['source_deviation']
    else:
        assert summary['accepted'] and report['after']['triangles'] == 12
        assert summary['search_stop'] == 'accepted_isolated_deviation' and len(summary['attempts']) == 1
        assert summary['verification']['local_allowance']['accepted']
        assert report['source_deviation']['local_allowance']['accepted']
