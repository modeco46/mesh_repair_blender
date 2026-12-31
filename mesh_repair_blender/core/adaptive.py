"""Per-job budget for optional local retries. No mesh or timing state survives a job."""
from contextlib import contextmanager
import math
import time


MAX_ATTEMPTS = 3
EXTRA_SECONDS = 20.


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('Исчерпано время дополнительной проверки.')


@contextmanager
def retry(report, operation, deadline=math.inf):
    """Charge only additional work, respecting the enclosing solver's deadline too."""
    state = report.setdefault('adaptive_repair', {
        'attempts': [], 'max_attempts': MAX_ATTEMPTS, 'budget_seconds': EXTRA_SECONDS, 'elapsed_seconds': 0.})
    started = time.monotonic()
    from .work import active, limit
    job = active()
    if job:
        state.pop('budget_seconds', None)
        state['max_attempts'] = MAX_ATTEMPTS + math.isqrt(report.get('before', {}).get('components', 1)) - 1
        stop = deadline
    else:
        stop = min(deadline, started + EXTRA_SECONDS - state['elapsed_seconds'])
    if len(state['attempts']) >= state['max_attempts'] or stop <= started:
        limit('adaptive:'+operation, len(state['attempts'])+1, state['max_attempts'], 'retain_best')
        state['budget_exhausted'] = True
        yield None, stop
        return
    attempt = {'operation': operation, 'accepted': False}
    state['attempts'].append(attempt)
    try:
        yield attempt, stop
    finally:
        attempt['elapsed_seconds'] = time.monotonic() - started
        state['elapsed_seconds'] += attempt['elapsed_seconds']


def measure_exterior(source, candidate, mm, q, report, stage):
    """Measure from the unwelded source. A new lid has no counterpart on the open side."""
    from .deviation import source_deviation
    audit = report.setdefault('adaptive_repair', {
        'attempts': [], 'max_attempts': MAX_ATTEMPTS, 'budget_seconds': EXTRA_SECONDS, 'elapsed_seconds': 0.})
    try:
        measured = source_deviation(source, candidate, mm, q, None, report['acceleration'])
    except (ValueError, RuntimeError, MemoryError) as exc:
        audit[stage] = {'accepted': False, 'reason': str(exc)}
        return None
    ok = measured['max_deviation_mm'] <= q and measured['vertices_over_quality'] == 0
    audit[stage] = dict(accepted=ok, max_deviation_mm=measured['max_deviation_mm'], limit_mm=q)
    return measured if ok else None


def surface_class(info, relief):
    if relief:
        return 'relief_back'
    if not info['closed']:
        return 'open_surface'
    if info['components'] > 1:
        return 'assembly'
    if info.get('self_intersecting_faces') or info.get('has_self_intersection'):
        return 'self_intersecting_shell'
    return 'closed_shell' if info.get('self_intersecting_faces') == 0 else 'closed_unclassified'
