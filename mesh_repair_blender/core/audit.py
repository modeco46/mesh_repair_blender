"""Schema 2. A proof on an intermediate solid is not a proof against the input."""
import math

from .canonical import signature
from .policy import Policy, Verdict


def begin(report, mesh, settings):
    box = mesh.computeBoundingBox()
    policy = Policy(settings.quality_mm, math.dist(box.min, box.max))
    report.update(schema=2, verdict=Verdict().record(), regions=[], rounds=[], timings={}, deleted={},
                  tolerance=dict(q=policy.q, beta=policy.beta, floor=settings.production_resolution_mm/5),
                  canonical={}, occupancy={}, volume_mm3={})
    try:
        digest, spec = signature(mesh)
        report['canonical'].update(grid_mm=spec['step_mm'], origin_mm=spec['origin_mm'], sha256_in=digest)
    except MemoryError:
        report['canonical']['reason'] = 'hash_memory_budget'


def advice(report):
    hint = report.get('tolerance_advice') or {}
    if not hint:
        return
    tol = report.setdefault('tolerance', {})
    tol.update(floor=hint.get('physical_floor_mm', tol.get('floor')), wall_limit=hint.get('wall_limit_mm'),
               conflict=hint.get('reason') in ('wall_floor_conflict', 'repair_floor_conflict'),
               rec=hint.get('surface_mm'), cluster_trials=hint.get('repair_probe', {}).get('trials', []))


def protected(report, settings):
    hint = report.get('tolerance_advice') or {}
    hard = hint.get('wall_limit_mm')
    return (settings.strict_tolerance or settings.preserve_cavities or settings.request_plane or
            report.get('surface_union', {}).get('method') == 'contact_hull' or
            report.get('relief_backing', {}).get('accepted', False) or
            hint.get('reason') == 'wall_floor_conflict' or bool(hard and hard <= 1.12*settings.quality_mm))


def finish(report, settings):
    if report.get('schema') != 2:
        return
    advice(report)
    union = report.get('surface_union', {})
    attempts = union.get('attempts', [])
    chosen = next((a for a in attempts if a.get('accepted')), attempts[-1] if attempts else {})
    # A later unsuccessful method must not hide the measurements and
    # rollback history of the actual candidate shown in Blender.
    review_index = (report.get('review') or {}).get('attempt_index')
    if review_index is not None and 0 <= review_index < len(attempts):
        chosen = attempts[review_index]
    hull = chosen.get('contact_hull', {})
    seam = hull or chosen.get('seams', {}) or union.get('fine_contacts', {})
    after = union.get('after_reduction', {})
    if not chosen.get('accepted') and not report.get('review') and report.get('artifacts'):
        seam, hull, after = {}, {}, {}
    surface = report.get('review') or (after.get('outer_hull', after) if after.get('accepted')
                                       else seam.get('surface', {}))
    q = settings.quality_mm
    report['occupancy'] = seam.get('occupancy', chosen.get('occupancy', {}))
    report['rounds'] = [dict(row, round=i+1) for i, row in enumerate(seam.get('rounds', []))]
    orientation = report.get('orientation', {})
    report['deleted'] = dict(skipped=report.get('loader', {}).get('skipped_faces', 0),
                             opposite_pairs=hull.get('opposite_pairs', 0),
                             collapsed_verts=hull.get('merged_vertices', 0),
                             duplicate_faces=orientation.get('removed_duplicate_faces', 0),
                             slivers=orientation.get('removed_degenerate_faces', 0),
                             fins=orientation.get('removed_fins', {}),
                             nested_solids=report.get('nested_solids', {}),
                             shells=report.get('removed_shells', []))
    report['timings'] = {}
    for stage in report.get('stage_timings', []):
        name = stage['name']
        report['timings'][name] = report['timings'].get(name, 0.)+stage['elapsed_seconds']
    v0 = report.get('before', {}).get('signed_volume_mm3')
    v1 = report.get('after', {}).get('signed_volume_mm3')
    report['volume_mm3'] = {'in': v0, 'out': v1, 'delta': v1-v0 if v0 is not None and v1 is not None else None,
                            'overlaps_possible': bool(report.get('before', {}).get('self_intersecting_faces'))}
    if not report.get('artifacts'):
        report['regions'] = surface.get('regions', [])
        return
    source = report.get('source_deviation', {})
    peak = source.get('max_deviation_mm')
    regions = list(surface.get('regions', []))
    for hit in source.get('top10', []):
        if hit['deviation_mm'] > q:
            regions.append(dict(type='vertex', direction='exterior_to_result', point_mm=hit['coordinates_mm'],
                                vertex=hit['vertex_id'], distance_mm=hit['deviation_mm'],
                                excess_mm=hit['deviation_mm']-q))
    fragments = source.get('welded_fragments', {})
    if fragments:
        report['deleted']['welded_fragments'] = fragments
        if not fragments['remaining_vertices_over_quality'] and not report.get('requires_confirmation'):
            peak = fragments['remaining_surface_max_mm']
    allowance = source.get('local_allowance')
    if peak is None and report.get('requires_confirmation'):
        peak = surface.get('max_mm')
    if peak is not None:
        peak = max(peak, surface.get('max_mm', 0.), surface.get('result_to_operands_mm', 0.))
        for key in ('planar_finish', 'simplification'):
            stage = report.get(key, {})
            if stage.get('accepted'):
                proof = stage.get('verification', {})
                if (proof.get('max_deviation_mm') or 0.) > peak:
                    peak = proof['max_deviation_mm']
                    allowance = proof.get('local_allowance')
                break
    canonical = report['canonical']
    identical = bool(canonical.get('sha256_out') and canonical.get('sha256_in') == canonical.get('sha256_out'))
    decision = Policy(q, protected=protected(report, settings)).judge(peak, regions, bound=identical, allowance=allowance)
    report['verdict'] = decision.record()
    report['verdict']['class'] = ('A' if decision.bound_valid else
                                  {'STRICT': 'M', 'OVER': 'C', 'LOCAL': 'B', 'UNKNOWN': 'unknown'}[decision.level])
    report['verdict']['reference'] = 'source_exterior_and_checked_stages'
    report['regions'] = regions
