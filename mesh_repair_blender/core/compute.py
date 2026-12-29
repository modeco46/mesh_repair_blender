"""Use supported CUDA kernels with a native CPU fallback; report actual choices."""
from functools import lru_cache
import ctypes
import os
import numpy as np


def component_ids(mapping):
    """Read MeshLib's packed Face2RegionMap into an independent int32 array."""
    values = mapping.vec_
    n = len(values)
    pointer = getattr(values, 'data_pointer', lambda: None)()
    if n and pointer and getattr(values, 'element_type_byte_size', 0) == 4:
        view = np.ctypeslib.as_array((ctypes.c_int32*n).from_address(pointer))
        if all(view[i] == int(values[i]) for i in (0, n//2, n-1)):
            return view.copy()
    return np.fromiter((int(x) for x in mapping), dtype=np.int32, count=n)


def cpu_count():
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def coincident_indices(vertices, points):
    """Target vertex IDs, or -1. The numeric key is only a lookup hint."""
    def keys(xyz):
        x, y, z = np.ascontiguousarray(xyz, np.float32).view(np.uint32).astype(np.uint64).T
        return (x*73856093) ^ (y*19349663) ^ (z*83492791)

    target_keys = keys(points)
    order = np.argsort(target_keys, kind='stable')
    indices = order[np.searchsorted(target_keys[order], keys(vertices)).clip(max=len(points)-1)]
    indices[np.any(vertices != points[indices], axis=1)] = -1
    return indices


def unmatched_vertices(vertices, target, *, nearest=None):
    """Skip exact vertex matches only. A key collision costs a normal projection.

    MeshLib vertices are float32 even when returned in a float64 NumPy
    array. Check all three original values for equality, never just a key.
    Use only packed geometry with an actual incident face for every match.
    """
    from meshlib import mrmeshnumpy as mn
    n = target.topology.numValidVerts()
    if (not 10000 <= len(vertices) <= 2_000_000 or not len(vertices)//3 <= n <= 2_000_000
            or n != len(target.points.vec_) or target.topology.faceSize() != target.topology.numValidFaces()):
        return None
    points = mn.getNumpyVerts(target)
    faces = mn.getNumpyFaces(target.topology)
    if not len(faces):
        return None

    indices = coincident_indices(vertices, points)
    same = indices >= 0
    if not same.any():
        return None
    incident = np.full(n, -1, dtype=np.int32)
    ids = np.arange(len(faces), dtype=np.int32)
    for column in faces.T:
        incident[column] = ids
    found = incident[indices]
    same &= found >= 0
    if nearest is not None:
        nearest[same] = found[same]
    return np.flatnonzero(~same)


def _probe_projection(cuda):
    """Launch a real kernel and compare known squared distances, once per worker."""
    from meshlib import mrmeshpy as mm, mrmeshnumpy as mn
    cube = mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f(0., 0., 0.))
    projector = cuda.PointsToMeshProjector()
    projector.updateMeshData(cube)
    queries = np.array([[-.25, .3, .4], [.5, .6, 2.], [1., .2, .7]], dtype=np.float32)
    out = mm.std_vector_MeshProjectionResult()
    projector.findProjections(out, mn.fromNumpyArray(queries), None, None, float(np.finfo(np.float32).max), 0)
    if len(out) != 3 or not all(p.proj.face.valid() for p in out) or not np.allclose(
            [p.distSq for p in out], [.0625, 1., 0.], rtol=1e-5, atol=1e-7):
        raise RuntimeError('Некорректные расстояния в пробе CUDA.')


@lru_cache(maxsize=1)
def _cuda_status():
    details = {}
    try:
        from meshlib import mrcudapy as cuda
        info = cuda.getDeviceInfo()
        details.update(gpu_name=str(info.name), gpu_memory_bytes=int(info.totalGlobalMem),
                       compute_capability=f'{info.computeMajor}.{info.computeMinor}',
                       cuda_driver_version=int(info.driverVersion), cuda_runtime_version=int(info.runtimeVersion))
        if not info.fitForComputations():
            return None, dict(details, cuda_probe='unsupported_driver_or_device')
        _probe_projection(cuda)
        return cuda, dict(details, cuda_probe='projection_passed')
    except Exception as exc:
        return None, dict(details, cuda_probe='unavailable', cuda_error=str(exc)[:256])


def cuda_module():
    return _cuda_status()[0]


def capabilities(disable_cuda=False):
    result = {'cpu_threads': cpu_count(), 'cuda_available': False,
              'topology_backend': 'cpu_native_parallel', 'decimation_backend': 'cpu_native_parallel'}
    result['cuda_disabled'] = disable_cuda
    if not disable_cuda:
        cuda, details = _cuda_status()
        result.update(details, cuda_available=cuda is not None)
    return result


class Projector:
    """Own the target mesh for the lifetime of either native projector."""
    def __init__(self, mesh, mm, report=None, emit=lambda message: None):
        self.mesh, self.mm, self.report, self.emit = mesh, mm, report, emit
        self.native = None
        self.gpu = False
        self._gpu_reported = False
        cuda = None if report and (report.get('cuda_disabled') or report.get('projection_fallback')) else cuda_module()
        if cuda is not None:
            try:
                self.native = cuda.PointsToMeshProjector()
                self.native.updateMeshData(mesh)
                self.gpu = True
            except (RuntimeError, MemoryError, TypeError, AttributeError) as exc:
                self._cpu(str(exc))
        else:
            self._cpu()

    def _record(self, backend):
        if self.report is not None:
            devices = self.report.setdefault('projection_backends', [])
            if backend not in devices:
                devices.append(backend)
        self.emit('Поиск проекций для проверки допуска: ' + ('CUDA GPU.' if self.gpu else 'многопоточный CPU.'))

    def _cpu(self, reason=None):
        # Release GPU buffers before allocating a fallback.
        self.native = None
        self.gpu = False
        self.native = self.mm.PointsToMeshProjector()
        self.native.updateMeshData(self.mesh)
        if reason:
            if self.report is not None:
                self.report['projection_fallback'] = reason[:256]
            self.emit('Проекции CUDA недоступны. Продолжаю на CPU. ' + reason)
        self._record('cpu_native_parallel')

    def findProjections(self, *args):
        try:
            self.native.findProjections(*args)
            if self.gpu:
                if len(args[0]) != len(args[1]):
                    raise RuntimeError('CUDA вернула неполный набор проекций.')
                if len(args) >= 5 and args[4] >= np.finfo(np.float32).max:
                    from .reduction import projection_arrays
                    faces, squared = projection_arrays(args[0], self.mm)
                    invalid = ((faces < 0).any() or (faces >= self.mesh.topology.faceSize()).any()
                               or (squared < 0).any() or not np.isfinite(squared).all())
                    del faces, squared
                    if invalid:
                        raise RuntimeError('CUDA вернула некорректные проекции.')
                if not self._gpu_reported:
                    self._record('cuda')
                    self._gpu_reported = True
        except (RuntimeError, MemoryError, TypeError) as exc:
            if not self.gpu:
                raise
            self._cpu(str(exc))
            self.native.findProjections(*args)
