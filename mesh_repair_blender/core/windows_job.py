"""Tie the lifetime of a native surface solver to the Blender worker on Windows."""
import ctypes
from ctypes import wintypes
from subprocess import Handle


class _BasicLimits(ctypes.Structure):
    _fields_ = [('per_process_time', ctypes.c_int64), ('per_job_time', ctypes.c_int64),
                ('flags', wintypes.DWORD), ('min_working_set', ctypes.c_size_t), ('max_working_set', ctypes.c_size_t),
                ('process_limit', wintypes.DWORD), ('affinity', ctypes.c_size_t),
                ('priority', wintypes.DWORD), ('scheduling', wintypes.DWORD)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [('basic', _BasicLimits), ('io_counters', ctypes.c_uint64 * 6),
                ('memory_limits_and_peaks', ctypes.c_size_t * 4)]


def own_solver(process):
    dll = ctypes.WinDLL('kernel32', use_last_error=True)
    create = dll.CreateJobObjectW
    create.argtypes, create.restype = (ctypes.c_void_p, wintypes.LPCWSTR), wintypes.HANDLE
    configure = dll.SetInformationJobObject
    configure.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    assign = dll.AssignProcessToJobObject
    assign.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    raw = create(None, None)
    if not raw:
        raise ctypes.WinError(ctypes.get_last_error())
    job = Handle(raw)
    limits = _ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not configure(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)) or not assign(job, int(process._handle)):
        error = ctypes.get_last_error()
        job.Close()
        raise ctypes.WinError(error)
    return job
