"""Process memory helpers for adaptive chunking (Claude 2026-11-26).

pycalphad builds the full point grid for every temperature of a call, so a step chunk of 10 temperatures needs ~10x the
memory of one point. With 6 elements and ~50 phases one robust point already takes ~4 GB, so the default chunk can
exhaust a 16 GB machine. calc_step measures the first point and sizes the chunks to fit in half of the free RAM.
The worker process lives across jobs, so the OS lifetime peak counters are useless: measure() samples the private
memory in a thread while the call runs.
"""
from __future__ import annotations

import os
import sys
import threading
import time


def private_bytes() -> int:
    """Current private (committed) memory of this process, in bytes; 0 if unknown."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return int(c.PagefileUsage)
        return 0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def available_bytes() -> int:
    """Physical memory available to new allocations, in bytes; 0 if unknown."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(m)):
            return int(m.ullAvailPhys)
        return 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def measure(fn, *args, **kwargs):
    """-> (result, peak extra private bytes during the call), sampling every 50 ms."""
    base = private_bytes()
    peak = [base]
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], private_bytes())
            stop.wait(0.05)

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    try:
        out = fn(*args, **kwargs)
    finally:
        stop.set()
        th.join(1.0)
        peak[0] = max(peak[0], private_bytes())
    return out, max(0, peak[0] - base)


def gb(n: int) -> str:
    return f"{n / 2**30:.1f} GB"


def chunk_for(per_point: int, requested: int, fraction: float = 0.5) -> int:
    """Largest chunk (<= requested) whose estimated memory fits in `fraction` of the free RAM."""
    avail = available_bytes()
    if per_point <= 0 or avail <= 0:
        return max(1, requested)
    return max(1, min(int(requested), int(fraction * avail // per_point)))


if os.environ.get("PCGUI_MEMORY_SELFTEST"):
    print(gb(private_bytes()), gb(available_bytes()))
