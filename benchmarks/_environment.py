"""Describe the machine and software a benchmark report was measured on.

Every ``run_*_benchmarks.py`` report opens with ``environment_lines()``, so a table
of timings never travels without the hardware and library versions behind it. Only
the standard library and NumPy are imported; every probe that fails (no GPU, an
unknown platform) reports ``unknown`` instead of raising.
"""

import ctypes
import os
import platform
import re
import shutil
import subprocess
import sys
from importlib import metadata

import numpy as np

UNKNOWN = "unknown"
BYTES_PER_GIB = 1024**3
PROBE_TIMEOUT_SECONDS = 10
REPORTED_DISTRIBUTIONS = (
    "pypft",
    "numpy",
    "scipy",
    "numba",
    "opencv-python-headless",
    "finufft",
    "cufinufft",
    "array-api-compat",
    "cupy-cuda12x",
    "cupy-cuda13x",
    "torch",
)
WINDOWS_CPU_KEY = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"


def _run(command: list[str]) -> str | None:
    """Return a command's stripped standard output, or ``None`` if it fails."""
    if shutil.which(cmd=command[0]) is None:
        return None
    try:
        completed = subprocess.run(
            args=command,
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_SECONDS,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None


def cpu_model() -> str:
    """Return the CPU's marketing name."""
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, WINDOWS_CPU_KEY) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            return platform.processor() or UNKNOWN
    if sys.platform == "darwin":
        return _run(command=["sysctl", "-n", "machdep.cpu.brand_string"]) or UNKNOWN
    try:
        with open(file="/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            for line in cpuinfo:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or UNKNOWN


def physical_cores() -> str:
    """Return the number of physical cores, where the platform reports it."""
    if sys.platform == "win32":
        output = _run(
            command=[
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | "
                "Measure-Object -Property NumberOfCores -Sum).Sum",
            ]
        )
        return output or UNKNOWN
    if sys.platform == "darwin":
        return _run(command=["sysctl", "-n", "hw.physicalcpu"]) or UNKNOWN
    output = _run(command=["lscpu", "--parse=core,socket"])
    if output is None:
        return UNKNOWN
    cores = {line for line in output.splitlines() if not line.startswith("#")}
    return str(len(cores))


def memory_gib() -> str:
    """Return the installed memory in GiB."""
    if sys.platform == "win32":

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return UNKNOWN
        total = status.total_physical
    elif sys.platform == "darwin":
        output = _run(command=["sysctl", "-n", "hw.memsize"])
        if output is None:
            return UNKNOWN
        total = int(output)
    else:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return f"{total / BYTES_PER_GIB:.1f}"


def gpus() -> list[str]:
    """Return one line per NVIDIA GPU: model, driver and memory."""
    output = _run(
        command=[
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ]
    )
    return [] if output is None else output.splitlines()


def cuda_version() -> str:
    """Return the CUDA version the NVIDIA driver supports."""
    output = _run(command=["nvidia-smi"])
    if output is None:
        return UNKNOWN
    match = re.search(pattern=r"CUDA (?:UMD )?Version:\s*([\d.]+)", string=output)
    return UNKNOWN if match is None else match.group(1)


def blas() -> str:
    """Return the BLAS NumPy was built against, from ``numpy.show_config``."""
    # The ``mode`` argument is missing from the type stubs of the oldest numpy.
    show_config = getattr(np, "show_config")
    try:
        config = show_config(mode="dicts")
        library = config["Build Dependencies"]["blas"]
    except (KeyError, TypeError, ValueError):
        return UNKNOWN
    return f"{library.get('name', UNKNOWN)} {library.get('version', '')}".strip()


def versions() -> list[tuple[str, str]]:
    """Return ``(distribution, version)`` for every installed reported distribution."""
    installed = []
    for name in REPORTED_DISTRIBUTIONS:
        try:
            installed.append((name, metadata.version(distribution_name=name)))
        except metadata.PackageNotFoundError:
            continue
    return installed


def environment_lines() -> list[str]:
    """Return a Markdown section describing this machine and its libraries."""
    lines = [
        "## Environment",
        "",
        f"- CPU: {cpu_model()}",
        f"- Cores: {physical_cores()} physical, {os.cpu_count()} logical",
        f"- Memory: {memory_gib()} GiB",
    ]
    devices = gpus()
    if devices:
        lines.extend(f"- GPU: {device}" for device in devices)
        lines.append(f"- CUDA (driver): {cuda_version()}")
    else:
        lines.append("- GPU: none found")
    lines.extend(
        [
            f"- OS: {platform.platform()}",
            f"- Python: {platform.python_version()} "
            f"({platform.python_implementation()})",
            f"- BLAS: {blas()}",
        ]
    )
    lines.extend(f"- {name}: {version}" for name, version in versions())
    lines.append("")
    return lines


if __name__ == "__main__":
    print("\n".join(environment_lines()))
