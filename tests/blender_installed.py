"""Run in Blender with the release ZIP installed/enabled through the extension manager."""
import importlib
import json
import os
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import time

import bpy
import numpy as np


def finish(addon, job, timeout=180):
    job["process"].wait(timeout=timeout)
    owner = SimpleNamespace(_mesh_repair_job_id=job["id"])
    assert addon._MeshRepairModal.modal(owner, bpy.context, SimpleNamespace(type="TIMER")) == {"FINISHED"}
    runtime = bpy.context.window_manager.mesh_repair_runtime
    assert not runtime.busy
    return runtime, json.loads(bpy.data.texts[runtime.report_text].as_string())


def write_folded_ring(path):
    # Deliberate self-contact, two missing facets, and a reversed patch. The
    # body has one through-hole. Write strips to avoid a 2M-element Python list.
    rows, columns = 1500, 720
    u = np.arange(rows)[:, None] * 2*np.pi/rows
    v = (np.arange(columns)[None, :] + .3) * 2*np.pi/columns
    radius = 2.4 + .7*np.cos(v) + .03*np.cos(7*u)
    z = .74*np.sin(v)*(.48+np.cos(v)) + .037*np.sin(5*u)
    points = np.stack((radius*np.cos(u), radius*np.sin(u), z), axis=-1).astype('<f4')
    dtype = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    with path.open('wb') as stream:
        stream.write(b'Folded ring'.ljust(80, b'\0'))
        stream.write((2*rows*columns-2).to_bytes(4, 'little'))
        for i in range(rows):
            a, b = points[i], points[(i+1) % rows]
            c, d = np.roll(b, -1, axis=0), np.roll(a, -1, axis=0)
            strip = np.zeros(2*columns, dtype=dtype)
            strip['vertices'][::2] = np.stack((a, b, c), axis=1)
            strip['vertices'][1::2] = np.stack((a, c, d), axis=1)
            if 90 <= i < 96:
                strip['vertices'][80:90] = strip['vertices'][80:90, ::-1]
            if i in (100, 1000):
                strip = np.delete(strip, 321)
            strip.tofile(stream)


def check_large_repair(addon):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'folded-ring.stl'
        write_folded_ring(path)
        bpy.ops.wm.stl_import(filepath=str(path))
    source = bpy.context.active_object
    bpy.ops.object.select_all(action='DESELECT')
    source.select_set(True)
    bpy.context.scene.mesh_repair_settings.quality_mm = .01
    assert bpy.ops.mesh_repair.check_selected("INVOKE_DEFAULT") == {"RUNNING_MODAL"}
    runtime, checked = finish(addon, addon._ACTIVE, timeout=180)
    hint = checked["tolerance_advice"]
    assert runtime.stage == "Готово" and checked["info"]["triangles"] == 2_159_998
    assert 0 <= hint["elapsed_seconds"] <= hint["budget_seconds"] + .2 and hint["budget_seconds"] == 12, hint
    assert hint["curve"]["scope"] == "spatial_sample" and hint["curve"]["counted_faces"] < 50000, hint
    assert hint["current"]["voxel_ratio"] > 0 and hint["surface_mm"] >= .002, hint
    if hint.get("applied_on_check"):
        assert abs(bpy.context.scene.mesh_repair_settings.quality_mm - hint["surface_mm"]) < 1e-6
    bpy.context.scene.mesh_repair_settings.quality_mm = .01  # Exercise a manual override.
    print("INSTALLED_DENSE_ADVICE", hint["status"], hint["reason"], hint["surface_mm"],
          hint["elapsed_seconds"], checked["elapsed_seconds"])
    # Exercise the explicit volume backend independently of surface routing.
    bpy.context.scene.mesh_repair_settings.offer_voxels = True
    assert bpy.ops.mesh_repair.repair_selected("INVOKE_DEFAULT", request_voxels=True) == {"RUNNING_MODAL"}
    runtime, report = finish(addon, addon._ACTIVE, timeout=420)
    bpy.context.scene.mesh_repair_settings.offer_voxels = False
    assert runtime.stage == 'Готово', report.get('error', runtime.message)
    assert report['before']['triangles'] == 2_159_998
    assert report['algorithm'] == 'closed_openvdb_level_set', report['voxel_passes']
    assert report['dense_routing']['needs_voxels'] and not report['local_repair']['attempted']
    seed, *rest = report['simplification']['attempts']
    assert seed['phase'] == 'dense_seed' and all(p['input_triangles'] < seed['input_triangles'] for p in rest)
    info = report['after']
    assert info['topology_valid'] and info['closed'] and info['components'] == 1
    assert info['boundary_loops'] == info['self_intersecting_faces'] == 0
    assert 2*info['vertices'] == info['triangles']  # Exactly one handle.
    assert info['triangles'] < 200_000 and 15.0 < info['signed_volume_mm3'] < 15.5
    deviation = report['source_deviation']['max_deviation_all_mm']
    assert deviation <= .010001, (deviation, report['simplification'].get('level_set_source_check'),
                                  report.get('planar_finish', {}).get('level_set_source_check'))
    assert len(runtime.result_object.data.polygons) == info['triangles']
    print('DENSE_INSTALLED_REPAIR_OK', info['triangles'], info['signed_volume_mm3'], deviation, report['elapsed_seconds'])


def write_open_relief(path):
    # Two folds cross the base. Removing base facets at the crossings leaves
    # small openings for which filling the rim would create an intersection.
    width, height = 384, 368
    x, y = np.meshgrid(np.linspace(-8, 8, width), np.linspace(-10, 10, height))
    z = (1.65+.35*np.cos(.65*x)*np.sin(.47*y)+.19*np.cos(3*np.hypot(x-1, y+.8))
         +.1*np.cos(3*y+.5*np.sin(2*x))+.28*np.cos(1.3*x+.1*y)*np.cos(.6*y))
    z -= 2.9*np.exp(-((x+.14)**2/.93**2+(y-.33)**2/1.27**2))
    z -= 2.8*np.exp(-((x-3.1)**2/1.1**2+(y+1.92)**2/1.1**2))
    top = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    base = top.copy()
    base[:, 2] = 0
    vertices = np.vstack((top, base)).astype('<f4')
    ids = np.arange(width*height, dtype=np.int32).reshape(height, width)
    a = ids[:-1, :-1].ravel()
    b, c, d = a+1, a+1+width, a+width
    upper = np.stack((np.stack((a, b, c), axis=1), np.stack((a, c, d), axis=1)), axis=1).reshape(-1, 3)
    heights = z.ravel()[upper]
    crossing = np.flatnonzero((heights.min(axis=1) < 0) & (heights.max(axis=1) > 0))
    centers = top[upper[crossing], :2].mean(axis=1)
    holes = [crossing[np.argmax(centers @ [np.cos(t), np.sin(t)])] for t in np.arange(12)*2*np.pi/12]
    bottom = np.delete(upper[:, ::-1]+ids.size, np.unique(holes), axis=0)
    rim = np.r_[ids[0], ids[1:, -1], ids[-1, -2::-1], ids[-2:0:-1, 0]]
    nxt = np.roll(rim, -1)
    faces = np.vstack((upper, bottom, np.stack((nxt, rim, rim+ids.size), axis=1),
                       np.stack((nxt, rim+ids.size, nxt+ids.size), axis=1)))
    triangles = np.zeros(len(faces), dtype=[('n', '<f4', (3,)), ('v', '<f4', (3, 3)), ('attr', '<u2')])
    triangles['v'] = vertices[faces]
    with path.open('wb') as stream:
        stream.write(b'Open relief'.ljust(80, b'\0'))
        stream.write(len(faces).to_bytes(4, 'little'))
        triangles.tofile(stream)


def check_open_relief(addon):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'open-relief.stl'
        write_open_relief(path)
        bpy.ops.wm.stl_import(filepath=str(path))
    source = bpy.context.active_object
    bpy.ops.object.select_all(action='DESELECT')
    source.select_set(True)
    bpy.context.scene.mesh_repair_settings.quality_mm = .02
    bpy.context.scene.mesh_repair_settings.offer_voxels = True
    assert bpy.ops.mesh_repair.repair_selected('INVOKE_DEFAULT', request_voxels=True) == {'RUNNING_MODAL'}
    runtime, report = finish(addon, addon._ACTIVE, timeout=420)
    bpy.context.scene.mesh_repair_settings.offer_voxels = False
    assert runtime.stage == 'Готово', report.get('error', runtime.message)
    strategy = report['boundary_band']
    assert strategy['accepted'] and strategy['method'] == 'oriented_scan', strategy
    blocks = report['voxel_passes'][-1]['slabs']
    assert blocks['completed_layers'] == blocks['total_layers'] and blocks['projected_samples'] < blocks['unique_grid_samples']
    info = report['after']
    assert info['closed'] and info['topology_valid'] and info['components'] == 1
    assert info['boundary_loops'] == info['self_intersecting_faces'] == 0
    assert 505 < info['signed_volume_mm3'] < 510 and 1000 < info['triangles'] < 100_000
    assert len(runtime.result_object.data.polygons) == info['triangles'] and not runtime.result_object.data.polygons[0].use_smooth
    print('OPEN_RELIEF_INSTALLED_OK', info['triangles'], info['signed_volume_mm3'], report['elapsed_seconds'])


def check_folded_assembly(addon):
    # Self-crossing operand, regular intersecting operand, live installed worker.
    corners = np.array([(0,0,0), (0,1,0), (1,1,0), (1,0,0), (0,0,1), (0,1,1), (1,1,1), (1,0,1)], float)
    faces = [(0,1,2),(2,3,0),(0,4,5),(5,1,0),(0,3,7),(7,4,0),
             (6,5,4),(4,7,6),(1,5,6),(6,2,1),(6,7,3),(3,2,6)]
    folded = corners + (-.25, 0, 0)
    folded[7] = (.55, .2, -.5)
    bpy.ops.object.select_all(action='DESELECT')
    for name, points in [('solid', 2*corners), ('folded', folded)]:
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(points.tolist(), [], faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
    settings = bpy.context.scene.mesh_repair_settings
    settings.remove_small_shells = False
    assert bpy.ops.mesh_repair.repair_selected('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    runtime, report = finish(addon, addon._ACTIVE)
    assert runtime.stage == 'Готово', report.get('error')
    assert report['algorithm'] == 'surface_solid_union', report.get('surface_union')
    info = report['after']
    assert info['closed'] and info['self_intersecting_faces'] == info['boundary_loops'] == 0
    assert report['source_deviation']['vertices_over_quality'] == 0
    bpy.ops.object.select_all(action='DESELECT')
    runtime.result_object.select_set(True)
    bpy.context.view_layer.objects.active = runtime.result_object
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder)/'surface.stl')
        assert bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True) == {'FINISHED'}
        assert bpy.ops.wm.stl_import(filepath=path) == {'FINISHED'}
    reloaded = bpy.context.object.data
    assert len(reloaded.vertices) == info['vertices'] and len(reloaded.polygons) == info['triangles']
    edge_ids = np.empty(len(reloaded.loops), np.int32)
    reloaded.loops.foreach_get('edge_index', edge_ids)
    assert np.all(np.bincount(edge_ids, minlength=len(reloaded.edges)) == 2)
    print('INSTALLED_SURFACE_BOOLEAN_OK', info['triangles'])


def check_extruded_backs(addon, *, tilted=False, layered=False):
    bpy.ops.object.select_all(action='DESELECT')
    # The middle solid protrudes from the plate, but its bent bottom is buried.
    # A separate raised foot verifies that a global cap cannot bridge the gap.
    boxes = [('plate', 0., 0., 4., 3., [0.]*4, 1.),
             ('detail', .5, .5, 1., 1., [.4, .4, .5, .4], 1.5),
             ('foot', 5., .25, 1., 1., [.25]*4, .75)]
    if layered:
        boxes = [boxes[0], ('overlap', 3., 0., 2., 3., [0.]*4, 1.),
                 ('overhang', 4.5, .25, 1.5, 1., [.4, .5, .55, .4], 1.6),
                 ('taper', 1., 1., 1.5, 1.5, [.3, .6, .7, .35], 1.6)]
    for name, x, y, w, h, bottom, top in boxes:
        xy = [(x,y), (x+w,y), (x+w,y+h), (x,y+h)]
        upper = xy
        if name == 'taper':
            center = np.mean(xy, axis=0)
            upper = center + .12*(np.asarray(xy)-center)
        coords = [(a,b,z) for (a,b),z in zip(xy, bottom)] + [(a,b,top) for a,b in upper]
        faces = [(4,5,6,7)] + [(i, (i+1)%4, (i+1)%4+4, i+4) for i in range(4)]
        data = bpy.data.meshes.new(name)
        data.from_pydata(coords, [], faces)
        obj = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(obj)
        if tilted:
            from mathutils import Matrix
            obj.matrix_world = Matrix.Rotation(.49, 4, 'X') @ Matrix.Rotation(-.37, 4, 'Y')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
    settings = bpy.context.scene.mesh_repair_settings
    settings.remove_small_shells = False
    settings.quality_mm = .001
    assert bpy.ops.mesh_repair.repair_selected('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    runtime, report = finish(addon, addon._ACTIVE)
    assert runtime.stage == 'Готово', report.get('error', report.get('relief_backing'))
    backing = report['relief_backing']
    assert backing['accepted'] and not report.get('voxel_passes')
    info = report['after']
    if layered:
        assert backing['layered_groups'] == 1 and backing['group_sizes'] == [4]
        assert any(d['method'] == 'fixed_3d_rim' for d in backing['details'])
        assert any(d['method'] == 'join_to_supported_back' for d in backing['details'])
        assert backing['exposed_joins'] and all(proof['verified'] for proof in backing['exposed_joins'])
        assert info['components'] == 1 and 15 < info['signed_volume_mm3'] < 19
    else:
        assert len(backing['details']) == 3 and all(d['method'] == 'blender_holes_fill' for d in backing['details']), backing
        assert backing['interior_only_triangles'] == 2 and backing['interior_cap_faces_on_result'] == 0
        assert info['components'] == 2 and abs(info['signed_volume_mm3']-13) < 1e-5
    assert info['self_intersecting_faces'] == info['boundary_loops'] == 0
    assert report['source_deviation']['vertices_over_quality'] == 0
    assert runtime.result_object and not runtime.result_object.data.polygons[0].use_smooth
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder)/'relief.stl')
        assert bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True) == {'FINISHED'}
        assert bpy.ops.wm.stl_import(filepath=path) == {'FINISHED'}
    reloaded = bpy.context.object.data
    assert len(reloaded.vertices) == info['vertices'] and len(reloaded.polygons) == info['triangles']
    edge_indices = np.empty(len(reloaded.loops), dtype=np.int32)
    reloaded.loops.foreach_get('edge_index', edge_indices)
    assert np.all(np.bincount(edge_indices, minlength=len(reloaded.edges)) == 2)
    print('INSTALLED_LAYERED_BACKS_OK' if layered else 'INSTALLED_RELIEF_BACKS_OK', 'tilted' if tilted else 'level', info['components'],
          info['signed_volume_mm3'], info['triangles'])


def check_damaged_open_back(addon, *, uneven=False):
    from mathutils import Matrix
    fixture = runpy.run_path(str(Path(__file__).with_name('rim_fixture.py')))
    vertices, faces = fixture['uneven_annulus_arrays']() if uneven else fixture['folded_relief_arrays'](bore=True)
    bpy.ops.object.select_all(action='DESELECT')
    data = bpy.data.meshes.new('Perforated relief')
    data.from_pydata(vertices.tolist(), [], faces.tolist())
    obj = bpy.data.objects.new('Perforated relief', data)
    bpy.context.collection.objects.link(obj)
    obj.matrix_world = Matrix.Rotation(.53, 4, 'Y')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.context.scene.mesh_repair_settings.quality_mm = .005
    assert bpy.ops.mesh_repair.repair_selected('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    runtime, report = finish(addon, addon._ACTIVE)
    assert runtime.stage == 'Готово', report.get('error', runtime.message)
    assert not report.get('voxel_passes') and runtime.back_contours == 2
    if uneven:
        assert report['settings']['extend_relief_base'] and report['algorithm'] == 'surface_repair'
        assert report['relief_backing']['details'][0]['direction'] == 'walls'
    else:
        assert report['algorithm'] == 'surface_solid_union' and report['rim_capping']['loops'] == 2
    assert report['relief_backing']['details'][0]['method'] == 'joint_planar_contours'
    info = report['after']
    assert info['closed'] and info['components'] == 1 and info['boundary_loops'] == info['self_intersecting_faces'] == 0
    assert 2*info['vertices'] == info['triangles']  # the bore remains
    assert not runtime.result_object.data.polygons[0].use_smooth
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder)/'repaired.stl')
        assert bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True) == {'FINISHED'}
        assert bpy.ops.wm.stl_import(filepath=path) == {'FINISHED'}
    restored = bpy.context.object.data
    assert (len(restored.vertices), len(restored.polygons)) == (info['vertices'], info['triangles'])
    edge_ids = np.empty(len(restored.loops), np.int32)
    restored.loops.foreach_get('edge_index', edge_ids)
    assert np.all(np.bincount(edge_ids, minlength=len(restored.edges)) == 2)
    print('INSTALLED_UNEVEN_BACK_OK' if uneven else 'INSTALLED_DAMAGED_OPEN_BACK_OK',
          runtime.back_contours, info['triangles'])


def check_single_shell(addon):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=24, radius=.6)
    source = bpy.context.object
    max(source.data.vertices, key=lambda v: v.co.z).co = (0, 0, -.78)
    source.data.update()
    bpy.context.scene.mesh_repair_settings.quality_mm = .03
    assert bpy.ops.mesh_repair.repair_selected('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    runtime, report = finish(addon, addon._ACTIVE)
    assert report['algorithm'] == 'surface_solid_union' and not report.get('voxel_passes')
    assert report['before']['self_intersecting_faces'] and report['before']['components'] == 1
    assert report['after']['closed'] and not report['source_deviation']['vertices_over_quality']
    assert report['after']['self_intersecting_faces'] == report['after']['boundary_loops'] == 0
    assert runtime.result_object and len(runtime.result_object.data.polygons) == report['after']['triangles']
    print('INSTALLED_SINGLE_SHELL_OK', report['after']['triangles'])

    # Exercise the budget button with a tiny real grid. The worker uses the
    # same settings serialization, status file and operator as a large repair.
    bpy.ops.object.select_all(action='DESELECT')
    source.hide_set(False)
    source.select_set(True)
    bpy.context.view_layer.objects.active = source
    settings_dict = addon._settings_dict
    def low_budget(*args, **kw):
        return dict(settings_dict(*args, **kw), union_max_seconds=0, local_fix_max_faces=0,
                    local_fix_fraction=0, voxel_max_cells=64)
    addon._settings_dict = low_budget
    try:
        settings = bpy.context.scene.mesh_repair_settings
        assert not settings.offer_voxels and settings_dict(settings)['voxel_policy'] == 'off'
        settings.offer_voxels = True
        assert bpy.ops.mesh_repair.repair_selected('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
        runtime, paused = finish(addon, addon._ACTIVE)
        assert paused['status'] == 'voxel_fallback_available' and not paused['voxel_passes']
        assert runtime.voxel_retry_available and runtime.message == 'Время заранее неизвестно' and not source.hide_get()
        assert paused['voxel_estimate']['estimated_seconds'] is None
        hint = paused['tolerance_advice']
        assert addon._current_advice(bpy.context) == hint and hint['current']['voxel_ratio'] > 0
        assert hint['preflight_faces'] == paused['voxel_preflight']['estimated_surface_faces']
        assert 'tested_surface_mm' not in hint
        assert hint['origin'] == 'voxel_preflight' and not bpy.ops.mesh_repair.apply_tolerance.poll()
        assert bpy.ops.mesh_repair.repair_selected('INVOKE_DEFAULT', request_voxels=True) == {'RUNNING_MODAL'}
        runtime, resumed = finish(addon, addon._ACTIVE)
        assert runtime.stage == 'Готово' and not runtime.voxel_retry_available, runtime.message
        assert resumed['voxel_preflight']['explicit_fallback'] and resumed['voxel_passes']
        assert resumed['settings']['quality_mm'] == paused['settings']['quality_mm']
        assert resumed['after']['closed'] and resumed['after']['self_intersecting_faces'] == 0
        assert not addon._settings_dict(bpy.context.scene.mesh_repair_settings)['request_voxel_fallback']
        print('INSTALLED_VOXEL_FALLBACK_BUTTON_OK', resumed['after']['triangles'])
    finally:
        addon._settings_dict = settings_dict
        settings.offer_voxels = False


def check_sloping_relief(addon):
    from mathutils import Matrix
    bpy.ops.object.select_all(action='DESELECT')
    x, y = np.meshgrid(np.linspace(-8,8,41), np.linspace(-6,6,33))
    z = 2*(1-(x/8)**2)*(1-(y/6)**2)
    points = np.stack((x,y,z),axis=-1).reshape(-1,3)
    ids = np.arange(x.size).reshape(x.shape)
    a = ids[:-1,:-1].ravel()
    faces = np.vstack((np.column_stack((a,a+1,a+42)), np.column_stack((a,a+42,a+41))))
    mesh = bpy.data.meshes.new('sloping-front')
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    source = bpy.data.objects.new('sloping-front', mesh)
    bpy.context.collection.objects.link(source)
    source.matrix_world = Matrix.Rotation(.43,4,'X')
    source.select_set(True)
    bpy.context.view_layer.objects.active = source
    bpy.context.scene.mesh_repair_settings.quality_mm = .002
    assert bpy.ops.mesh_repair.repair_selected('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    runtime, report = finish(addon, addon._ACTIVE)
    assert runtime.stage == 'Готово', report.get('error', report.get('relief_backing'))
    detail, = report['relief_backing']['details']
    assert detail['recognition'] == 'height_field' and 0 < detail['back_offset_mm'] < .0002
    assert not report.get('voxel_passes') and report['source_deviation']['vertices_over_quality'] == 0
    info = report['after']
    assert info['components'] == 1 and info['boundary_loops'] == info['self_intersecting_faces'] == 0
    assert info['triangles'] == 2*info['vertices']-4 and 169 < info['signed_volume_mm3'] < 172
    with tempfile.TemporaryDirectory() as folder:
        file = str(Path(folder)/'sloping.stl')
        assert bpy.ops.wm.stl_export(filepath=file, export_selected_objects=True) == {'FINISHED'}
        assert bpy.ops.wm.stl_import(filepath=file) == {'FINISHED'}
    restored = bpy.context.object.data
    assert len(restored.vertices) == info['vertices'] and len(restored.polygons) == info['triangles']
    edges = np.empty(len(restored.loops), np.int32)
    restored.loops.foreach_get('edge_index', edges)
    assert np.all(np.bincount(edges, minlength=len(restored.edges)) == 2)
    print('INSTALLED_SLOPING_RELIEF_OK', info['triangles'], detail['back_offset_mm'], report['elapsed_seconds'])


def check_redundant_walls(addon):
    fixture = runpy.run_path(str(Path(__file__).with_name('rim_fixture.py')))
    settings = bpy.context.scene.mesh_repair_settings
    settings.quality_mm = .01
    for tabs_only in (False, True):
        bpy.ops.object.select_all(action='DESELECT')
        vertices, faces = fixture['forked_frame_arrays'](tabs_only=tabs_only)
        mesh = bpy.data.meshes.new('open frame')
        mesh.from_pydata(vertices.tolist(), [], faces.tolist())
        obj = bpy.data.objects.new('open frame', mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.context.view_layer.update()
        assert bpy.ops.mesh_repair.repair_selected('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
        runtime, report = finish(addon, addon._ACTIVE)
        assert runtime.stage == 'Готово', report.get('error', runtime.message)
        assert not report.get('voxel_passes') and report['serialization']['unique_edges_and_faces']
        assert report['relief_backing']['details'][0]['wall_recovery']['redundant_faces'] == (1 if tabs_only else 5)
        assert runtime.result_object == bpy.context.active_object and obj.hide_get()
        assert len(runtime.result_object.data.polygons) == 32
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp)/'frame.stl')
            assert bpy.ops.mesh_repair.save_result(filepath=path) == {'FINISHED'}
            assert bpy.ops.wm.stl_import(filepath=path) == {'FINISHED'}
            loaded = bpy.context.active_object.data
            assert len(loaded.vertices) == 16 and len(loaded.polygons) == 32
            ids = np.empty(len(loaded.loops), np.int32)
            loaded.loops.foreach_get('edge_index', ids)
            assert np.all(np.bincount(ids, minlength=len(loaded.edges)) == 2)
        print('INSTALLED_WALL_RECOVERY_OK', tabs_only)


def check_plane_offer(addon):
    bpy.ops.object.select_all(action='DESELECT')
    theta = np.arange(48)*(2*np.pi/48)
    points, faces = [], []
    for radius, height in [(2., .4), (1., .6)]:
        base = len(points)
        for z in [.05*np.sin(theta*3), np.full_like(theta, height)]:
            points.extend(zip(radius*np.cos(theta), radius*np.sin(theta), z))
        center = len(points)
        points.append((0., 0., height))
        for i in range(48):
            a, b = base+i, base+(i+1) % 48
            faces.extend([(a, b, b+48, a+48), (a+48, b+48, center)])
    data = bpy.data.meshes.new('Stacked relief')
    data.from_pydata(points, [], faces)
    source = bpy.data.objects.new('Stacked relief', data)
    bpy.context.collection.objects.link(source)
    source.select_set(True)
    bpy.context.view_layer.objects.active = source
    bpy.context.view_layer.update()
    settings = bpy.context.scene.mesh_repair_settings
    settings.strict_tolerance = False
    settings.quality_mm = .04
    assert not bpy.ops.mesh_repair.close_plane.poll()
    assert bpy.ops.mesh_repair.check_selected('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    runtime, report = finish(addon, addon._ACTIVE)
    assert report['plane_offer']['contours'] == 2 and bpy.ops.mesh_repair.close_plane.poll()
    assert not source.hide_get() and bpy.context.active_object == source
    source.select_set(False)
    assert not bpy.ops.mesh_repair.close_plane.poll()
    source.select_set(True)
    settings.quality_mm = .04
    assert bpy.ops.mesh_repair.close_plane('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    runtime, report = finish(addon, addon._ACTIVE)
    assert runtime.stage == 'Готово', runtime.message
    assert report['algorithm'] == 'projected_relief' and not report['voxel_passes']
    assert report['source_deviation']['vertices_over_quality'] == 0 and report['after']['components'] == 1
    assert report['after']['self_intersecting_faces'] == report['after']['boundary_loops'] == 0
    assert source.hide_get() and not bpy.ops.mesh_repair.close_plane.poll()
    assert not runtime.result_object.data.validate()
    print('INSTALLED_PLANE_REPAIR_OK', report['after']['triangles'])


def check_hollow(addon):
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.mesh.primitive_cube_add(size=10, location=(0, 0, 0))
    outer = bpy.context.active_object
    bpy.ops.mesh.primitive_cube_add(size=6, location=(0, 0, 0))
    inner = bpy.context.active_object
    inner.data.flip_normals()
    inner.data.update()
    outer.select_set(True)
    bpy.context.view_layer.update()
    settings = bpy.context.scene.mesh_repair_settings
    assert not settings.preserve_cavities
    settings.remove_small_shells = True
    settings.preserve_cavities = True
    assert bpy.ops.mesh_repair.check_selected('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    runtime, check = finish(addon, addon._ACTIVE)
    assert check['cavities']['found'] == runtime.cavity_count == 1
    assert addon._current_advice(bpy.context) is not None
    settings.preserve_cavities = False
    assert addon._current_advice(bpy.context) is None
    for preserve, volume in [(True, 784.), (False, 1000.)]:
        settings.preserve_cavities = preserve
        bpy.ops.object.select_all(action='DESELECT')
        for obj in (outer, inner):
            obj.hide_set(False)
            obj.select_set(True)
        bpy.context.view_layer.objects.active = outer
        bpy.context.view_layer.update()
        assert bpy.ops.mesh_repair.repair_selected('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
        runtime, repair = finish(addon, addon._ACTIVE)
        assert runtime.stage == 'Готово', runtime.message
        assert repair['settings']['preserve_cavities'] is preserve
        assert runtime.cavity_count == (1 if preserve else -1)
        assert repair['blender_addon_version'] == '2.1.0' and repair['engine_revision'] == 'blender-2.1.0'
        info = repair['after']
        assert info['components'] == 1+int(preserve) and abs(info['signed_volume_mm3']-volume) < 1e-4
        assert info['self_intersecting_faces'] == info['boundary_loops'] == 0
        result = runtime.result_object.data
        assert len(result.polygons) == 12*(1+int(preserve)) and not result.validate()
        print('INSTALLED_CAVITY_OK', preserve, info['signed_volume_mm3'])
    # The last result is solid. A scan with zero matches is distinct from
    # skipping the scan when the option is off.
    settings.preserve_cavities = True
    assert bpy.ops.mesh_repair.check_selected('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    runtime, check = finish(addon, addon._ACTIVE)
    assert check['cavities']['found'] == runtime.cavity_count == 0
    settings.preserve_cavities = False


def main():
    package = "bl_ext.user_default.mesh_repair_blender"
    assert package in bpy.context.preferences.addons, "ZIP must be installed and enabled"
    addon = importlib.import_module(package + ".addon")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = .001
    bpy.ops.wm.stl_import(filepath=os.environ["MESH_REPAIR_FIXTURE"])
    settings = scene.mesh_repair_settings
    assert abs(settings.quality_mm - .02) < 1e-6 and not settings.disable_cuda
    source = bpy.context.active_object
    assert len(source.data.polygons) > 190000
    # Use a separate simple object to check installation, early completion and automatic application.
    bpy.ops.mesh.primitive_cube_add(size=2)
    cube = bpy.context.active_object
    assert bpy.ops.mesh_repair.check_selected("INVOKE_DEFAULT") == {"RUNNING_MODAL"}
    runtime, cube_report = finish(addon, addon._ACTIVE)
    hint = cube_report["tolerance_advice"]
    assert hint["surface_mm"] == .04 and hint["elapsed_seconds"] < 5, hint
    assert hint["applied_on_check"] and abs(settings.quality_mm-.04) < 1e-6
    settings.quality_mm = .02
    assert bpy.ops.mesh_repair.apply_tolerance() == {"FINISHED"}
    assert abs(settings.quality_mm-.04) < 1e-6 and not runtime.busy
    settings.quality_mm = .02
    bpy.data.objects.remove(cube, do_unlink=True)
    source.select_set(True)
    bpy.context.view_layer.objects.active = source
    assert not bpy.ops.mesh_repair.apply_tolerance.poll()

    # Invoke the installed operators. Background Blender has no interactive
    # event loop, so deliver the final timer explicitly after each worker exits.
    runtime = bpy.context.window_manager.mesh_repair_runtime
    status = bpy.ops.mesh_repair.check_selected("INVOKE_DEFAULT")
    assert status == {"RUNNING_MODAL"}, (status, runtime.stage, runtime.message)
    job = addon._ACTIVE
    until = time.monotonic()+45
    while not job.get("last_worker_progress") and time.monotonic() < until:
        addon._read_progress(job, runtime)
        if job["process"].poll() is not None:
            break
        time.sleep(.05)
    assert bpy.ops.mesh_repair.stop() == {"FINISHED"}
    runtime, cancelled = finish(addon, job)
    assert cancelled["status"] == "cancelled" and cancelled["last_progress"]["stage"]
    assert cancelled["elapsed_seconds"] > 0 and not source.hide_get()
    assert cancelled["events"] and all("elapsed_seconds" in event for event in cancelled["events"])

    status = bpy.ops.mesh_repair.repair_selected("INVOKE_DEFAULT")
    assert status == {"RUNNING_MODAL"}, (status, runtime.stage, runtime.message)
    job = addon._ACTIVE
    runtime, report = finish(addon, job)
    assert runtime.stage == "Готово", report.get("error", runtime.message)
    assert report["blender_addon_version"] == "2.1.0" and report["engine_revision"] == "blender-2.1.0"
    assert job["diagnostics"]["after_hole_filling"] == report["after_hole_filling"]
    info = report["after"]
    assert info["closed"] and info["topology_valid"] and info["components"] == 1
    assert info["boundary_loops"] == info["self_intersecting_faces"] == 0
    assert abs(info["signed_volume_mm3"] - 366.6) < 4
    mesh = runtime.result_object.data
    assert len(mesh.polygons) == info["triangles"] < report["before"]["triangles"]
    assert source.hide_get() and not mesh.polygons[0].use_smooth
    faces = np.load(job["faces"], allow_pickle=False)
    actual = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", actual)
    assert np.array_equal(actual.reshape(-1, 3), faces)
    print("INSTALLED_REPAIR_OK", info["triangles"], info["signed_volume_mm3"], report["elapsed_seconds"])
    check_large_repair(addon)
    check_open_relief(addon)
    check_folded_assembly(addon)
    check_single_shell(addon)
    check_extruded_backs(addon)
    check_extruded_backs(addon, tilted=True)
    check_extruded_backs(addon, tilted=True, layered=True)
    check_sloping_relief(addon)
    check_damaged_open_back(addon)
    check_damaged_open_back(addon, uneven=True)
    check_redundant_walls(addon)
    check_plane_offer(addon)
    check_hollow(addon)


if __name__ == "__main__":
    main()
