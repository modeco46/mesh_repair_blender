"""Exercise GPU detection and recovery without requiring a GPU on CI."""
from types import SimpleNamespace

import meshlib
from meshlib import mrmeshpy as mm, mrmeshnumpy as mn
import numpy as np
import pytest

from mesh_repair_blender.core import compute


@pytest.fixture
def cuda(monkeypatch):
    info = SimpleNamespace(name='GTX 1080 Ti', totalGlobalMem=11*1024**3, computeMajor=6, computeMinor=1,
                           driverVersion=12000, runtimeVersion=12000, fitForComputations=lambda: True)
    stub = SimpleNamespace(getDeviceInfo=lambda: info, PointsToMeshProjector=mm.PointsToMeshProjector)
    compute._cuda_status.cache_clear()
    monkeypatch.setattr(meshlib, 'mrcudapy', stub, raising=False)
    yield stub
    compute._cuda_status.cache_clear()


def test_pascal_runs_projection_probe_once(cuda):
    status = compute.capabilities()
    assert status['cuda_available'] and status['compute_capability'] == '6.1'
    assert status['cuda_probe'] == 'projection_passed'
    cuda.getDeviceInfo = lambda: pytest.fail('probe repeated')
    assert compute.cuda_module() is cuda


def test_incompatible_driver_or_disabled_cuda_skips_kernel(cuda):
    cuda.getDeviceInfo().fitForComputations = lambda: False
    cuda.PointsToMeshProjector = lambda: pytest.fail('unsupported kernel')
    assert 'cuda_probe' not in compute.capabilities(True)
    assert compute.capabilities()['cuda_probe'] == 'unsupported_driver_or_device'
    assert compute.cuda_module() is None


class BrokenProjector:
    def updateMeshData(self, mesh):
        pass

    def findProjections(self, *args):
        return None  # silent failure in the device runtime


def test_failed_probe_disables_cuda(cuda):
    cuda.PointsToMeshProjector = BrokenProjector
    status = compute.capabilities()
    assert not status['cuda_available'] and status['cuda_probe'] == 'unavailable'
    assert compute.cuda_module() is None


def test_incomplete_buffer_recalculated_on_cpu(cuda):
    assert compute.cuda_module() is cuda
    cuda.PointsToMeshProjector = BrokenProjector
    mesh = mm.makeCube(mm.Vector3f.diagonal(1.), mm.Vector3f(0., 0., 0.))
    report = {}
    target = compute.Projector(mesh, mm, report)
    assert target.gpu
    out = mm.std_vector_MeshProjectionResult()
    xyz = mn.fromNumpyArray(np.array([[-.5, .5, .5]], dtype=np.float32))
    target.findProjections(out, xyz, None, None, float(np.finfo(np.float32).max), 0)
    assert len(out) == 1 and out[0].distSq == pytest.approx(.25)
    assert report['projection_backends'] == ['cpu_native_parallel']
    assert 'projection_fallback' in report
    assert not compute.Projector(mesh, mm, report).gpu
