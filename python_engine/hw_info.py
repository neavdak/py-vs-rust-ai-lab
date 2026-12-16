"""Cross-platform hardware, runtime, and memory inspection utilities."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, Optional


def get_peak_rss_mb() -> float:
    """Return peak resident set size of the current process in megabytes."""
    system = platform.system()
    if system in ("Darwin", "Linux"):
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports ru_maxrss in bytes; Linux reports it in kilobytes.
        if system == "Darwin":
            return round(usage / (1024.0 * 1024.0), 3)
        return round(usage / 1024.0, 3)

    if system == "Windows":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            psapi = ctypes.WinDLL("psapi")
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 3)
        except Exception:
            return 0.0
    return 0.0


def _run_quiet(cmd: list[str], timeout: float = 2.5) -> Optional[str]:
    try:
        out = subprocess.check_output(
            cmd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
        )
        return out.strip()
    except Exception:
        return None


def _detect_cpu_model() -> str:
    system = platform.system()
    if system == "Darwin":
        brand = _run_quiet(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return brand
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif system == "Windows":
        cpu = platform.processor()
        if cpu:
            return cpu
    return platform.processor() or platform.machine() or "Unknown CPU"


def _detect_ram_gb() -> float:
    system = platform.system()
    if system == "Darwin":
        mem = _run_quiet(["sysctl", "-n", "hw.memsize"])
        if mem and mem.isdigit():
            return round(int(mem) / (1024.0 ** 3), 1)
    elif system == "Linux":
        try:
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024.0 ** 2), 1)
        except Exception:
            pass
    elif system == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024.0 ** 3), 1)
        except Exception:
            pass
    return 0.0


def _detect_nvidia_smi() -> Optional[Dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return None
    out = _run_quiet(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return None
    first = out.splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) >= 2:
        vram_mb = 0
        try:
            vram_mb = int(float(parts[1]))
        except ValueError:
            pass
        return {
            "name": parts[0],
            "vram_gb": round(vram_mb / 1024.0, 1) if vram_mb else None,
            "driver": parts[2] if len(parts) > 2 else None,
        }
    return None


def _detect_torch() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_available": False,
        "cuda_device": None,
        "cuda_version": None,
        "mps_available": False,
        "device": "cpu",
    }
    try:
        import torch  # type: ignore

        info["installed"] = True
        info["version"] = str(torch.__version__)
        cuda_ok = bool(torch.cuda.is_available())
        mps_ok = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
        info["cuda_available"] = cuda_ok
        info["mps_available"] = mps_ok
        if cuda_ok:
            info["device"] = "cuda"
            info["cuda_device"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = getattr(torch.version, "cuda", None)
        elif mps_ok:
            info["device"] = "mps"
        else:
            info["device"] = "cpu"
    except Exception:
        pass
    return info


def _detect_numpy() -> Optional[str]:
    try:
        import numpy  # type: ignore

        return str(numpy.__version__)
    except Exception:
        return None


def _detect_clv_stack() -> Dict[str, Any]:
    """Detect optional deep-learning CLV pipeline packages without heavy imports."""
    import importlib.util

    pkgs = ["polars", "tensorflow", "xgboost", "lifetimes", "shap", "pandas", "sklearn"]
    installed = {p: bool(importlib.util.find_spec(p)) for p in pkgs}
    full_ready = all(installed[p] for p in ("polars", "tensorflow", "xgboost", "lifetimes", "shap"))
    return {
        "packages": installed,
        "full_pipeline_ready": full_ready,
    }


def collect_hardware_info() -> Dict[str, Any]:
    """Collect CPU, RAM, GPU, and Python runtime capabilities."""
    system = platform.system()
    arch = platform.machine()
    cpu_model = _detect_cpu_model()
    cores = os.cpu_count() or 1
    ram_gb = _detect_ram_gb()
    nvidia = _detect_nvidia_smi()
    torch_info = _detect_torch()
    numpy_ver = _detect_numpy()
    clv_stack = _detect_clv_stack()

    gpu_name = None
    gpu_backend = "none"
    gpu_vram_gb = None

    if nvidia:
        gpu_name = nvidia["name"]
        gpu_backend = "cuda"
        gpu_vram_gb = nvidia.get("vram_gb")
    elif torch_info.get("cuda_available"):
        gpu_name = torch_info.get("cuda_device") or "NVIDIA CUDA GPU"
        gpu_backend = "cuda"
    elif system == "Darwin" and arch == "arm64":
        gpu_name = f"{cpu_model} Integrated GPU (Metal / MPS)"
        gpu_backend = "metal"
        gpu_vram_gb = ram_gb

    return {
        "os": system,
        "arch": arch,
        "cpu_model": cpu_model,
        "cpu_cores": cores,
        "ram_gb": ram_gb,
        "gpu": {
            "name": gpu_name,
            "backend": gpu_backend,
            "vram_gb": gpu_vram_gb,
        },
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "numpy_version": numpy_ver,
            "torch": torch_info,
            "clv_stack": clv_stack,
        },
    }
