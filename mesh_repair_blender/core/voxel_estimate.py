"""Preflight timing for a proposed volume reconstruction. Never allocate the requested grid here."""
import math
import time


def wide_open_rim(mesh, mm, quality):
    limit = 100*quality
    for edge in mesh.topology.findHoleRepresentiveEdges():
        lower = [math.inf]*3
        upper = [-math.inf]*3
        for boundary in mm.trackRightBoundaryLoop(mesh.topology, edge):
            p = mesh.orgPnt(boundary)
            for axis, value in enumerate(p):
                lower[axis] = min(lower[axis], value)
                upper[axis] = max(upper[axis], value)
            if math.dist(lower, upper) > limit:
                return True
    return False


def preflight_duration(mesh, mm, quality, cells, faces, closed, cuda, *, measured_only=False):
    from .winding import winding_slabs
    started = time.monotonic()
    # A dense field visits the entire box. A closed CPU band mostly scales
    # with surface area. Include marching cubes and assembly in both cases.
    seconds = max(1., faces/200_000 + cells/(90_000_000 if closed or cuda else 8_000_000))
    result = {'method': 'grid_and_surface_throughput', 'estimated_seconds': seconds}
    if measured_only:
        # A tiny dense winding probe cannot time a closed level set, a
        # different backend or a many-billion-cell streamed reconstruction.
        result = {'method': 'no_representative_probe', 'estimated_seconds': None}
        if closed or cells > 64*220_000:
            return result
    if cells < 150_000 or mesh.topology.numValidFaces() >= 750_000:
        return result
    extent = list(mesh.computeBoundingBox().size())
    multiple = max(2, math.ceil((cells/150_000)**(1/3)), math.ceil(max(extent)/(quality*160)))
    module = cuda if cuda is not None else mm
    try:
        field = module.FastWindingNumber(mesh)
        probe = mm.OffsetParameters()
        probe.closeHolesInHoleWindingNumber = not closed
        samples = []
        for factor in (2*multiple, multiple):
            probe.voxelSize = quality*factor
            grid = mm.calcOriginAndDimensions(mesh.computeBoundingBox(), probe.voxelSize)
            count = math.prod(grid.dimensions)
            if count > 220_000 or time.monotonic()-started > 1.:
                return result
            metrics = {}
            sample = winding_slabs(mesh, mm, field, probe, metrics.update, deadline=started+1.5)
            samples.append((count, sample.topology.numValidFaces(), metrics))
        count, triangles, metrics = samples[-1]
        if measured_only and (cells > 64*count or faces > 64*triangles or time.monotonic()-started > 1.5):
            return result
        if triangles >= 16 and metrics['field_seconds'] > 0 and metrics['marching_cubes_seconds'] > 0:
            small_cells, small_faces, small = samples[0]

            def predict(key, small_work, large_work, requested_work):
                # Subtract the fixed launch cost once. If the coarser sample
                # was slower (cold CUDA context), use the warmed second rate.
                elapsed = metrics[key]
                if large_work > small_work > 0 and elapsed > small[key]:
                    rate = min(elapsed/large_work, (elapsed-small[key])/(large_work-small_work))
                else:
                    rate = elapsed/large_work
                return elapsed + rate*max(0, requested_work-large_work)

            field = (predict('field_seconds', small_faces, triangles, faces) if closed
                     else predict('field_seconds', small_cells, count, cells))
            measured = (field + predict('marching_cubes_seconds', small_cells, count, cells)
                        + predict('mesh_build_seconds', small_faces, triangles, faces))
            if math.isfinite(measured) and measured > 0:
                result.update(method='timed_coarse_field_and_marching', estimated_seconds=max(1., measured),
                              sample_cells=count, sample_triangles=triangles, sample_timings=metrics,
                              coarse_cells=small_cells, coarse_triangles=small_faces, coarse_timings=small,
                              backend='cuda' if cuda is not None else 'cpu')
    except (RuntimeError, ValueError, TimeoutError, MemoryError, OverflowError):
        pass
    return result


def duration_text(seconds):
    if seconds is None:
        return 'Время заранее неизвестно'
    # Give a range: coarse sampling cannot predict every subsequent narrow-band choice.
    if seconds < 90:
        scale, unit = 1, 'с'
    elif seconds < 5400:
        scale, unit = 60, 'мин'
    else:
        scale, unit = 3600, 'ч'
    low = max(1, round(.65*seconds/scale))
    high = max(low+1, math.ceil(1.5*seconds/scale))
    return f'Примерно {low}–{high} {unit}'


def closed_level_set_probe(mesh, mm, q, closing):
    """Try the intended OpenVDB operation at full resolution on one bounded contact."""
    from .boolean_seams import closed_patch
    from .engine import diagnostics, same_closed_surface_topology, topology_info, valid
    deadline = time.monotonic()+2.
    record = {'accepted': False, 'voxel_size_mm': q}
    try:
        hits = mm.findSelfCollidingTrianglesBS(mm.MeshPart(mesh), lambda _: time.monotonic() < deadline)
        if not 0 < hits.count() <= 4096:
            return dict(record, reason='no_bounded_contact')
        pairs = mm.findSelfCollidingTriangles(mm.MeshPart(mesh, hits))
        if not len(pairs):
            return dict(record, reason='no_local_pair')
        region = mm.FaceBitSet()
        region.autoResizeSet(pairs[0].aFace)
        region.autoResizeSet(pairs[0].bFace)
        mm.expand(mesh.topology, region, 2)
        patch, _ = closed_patch(mesh, region, mm)
        cells = math.prod(math.ceil(n/q)+4 for n in patch.computeBoundingBox().size())
        record.update(cells=cells, source_faces=region.count())
        if cells > 250_000 or time.monotonic() >= deadline:
            return dict(record, reason='local_probe_budget')
        args = mm.OffsetParameters()
        args.voxelSize, args.signDetectionMode = q, mm.SignDetectionMode.OpenVDB
        args.callBack = lambda _: time.monotonic() < deadline
        result = mm.doubleOffsetMesh(mm.MeshPart(patch), closing, -closing, args)
        checked = diagnostics(result, mm)
        if not valid(checked) or not same_closed_surface_topology(topology_info(patch, mm), checked):
            return dict(record, reason='local_probe_topology')
        distance = math.sqrt(mm.findMaxDistanceSq(mm.MeshPart(patch), mm.MeshPart(result)))
        record.update(measured_mm=distance, accepted=math.isfinite(distance) and distance <= q)
    except (RuntimeError, ValueError, MemoryError, OverflowError) as exc:
        record['reason'] = str(exc)
    return record
