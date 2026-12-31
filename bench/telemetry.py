"""Unified-memory telemetry: MLX Metal memory, process RSS, vm_stat deltas,
wired limit, git SHA and machine info.

On Apple Silicon the GPU, CPU, mmap'd files and the page cache all share one
pool, so MLX's own counters are not enough: silent compression/swap shows up
only in vm_stat.
"""

from __future__ import annotations

import contextlib
import os
import platform
import re
import resource
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GB = 1024**3  # Historical JSON memory keys use _gb for GiB.


def _run(cmd: list[str], cwd: str | None = None) -> str:
    try:
        return subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=10, cwd=cwd
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def sysctl(name: str) -> str:
    return _run(["sysctl", "-n", name])


def wired_limit_mb() -> int | None:
    v = sysctl("iogpu.wired_limit_mb")
    try:
        return int(v)
    except ValueError:
        return None


_VM_KEYS = {
    "Pages free": "free",
    "Pages active": "active",
    "Pages inactive": "inactive",
    "Pages wired down": "wired",
    "Pages stored in compressor": "compressor_stored",
    "Pages occupied by compressor": "compressor_occupied",
    "Compressions": "compressions",
    "Decompressions": "decompressions",
    "Pageins": "pageins",
    "Pageouts": "pageouts",
    "Swapins": "swapins",
    "Swapouts": "swapouts",
    "File-backed pages": "file_backed",
}


def vm_stat() -> dict[str, int]:
    """Parse `vm_stat` into page counts (plus page_size in bytes)."""
    out = _run(["vm_stat"])
    res: dict[str, int] = {}
    m = re.search(r"page size of (\d+) bytes", out)
    res["page_size"] = int(m.group(1)) if m else 16384
    for line in out.splitlines()[1:]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip().strip('"')
        if k in _VM_KEYS:
            with contextlib.suppress(ValueError):
                res[_VM_KEYS[k]] = int(v.strip().rstrip("."))
    return res


def vm_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, Any]:
    ps = after.get("page_size", 16384)
    d: dict[str, Any] = {}
    for k in ("compressions", "decompressions", "swapins", "swapouts", "pageins", "pageouts"):
        if k in before and k in after:
            d[k] = after[k] - before[k]
    for k in ("compressor_occupied", "compressor_stored", "free", "wired"):
        if k in before and k in after:
            d[f"{k}_delta_gb"] = round((after[k] - before[k]) * ps / GB, 3)
    if "swapouts" in d:
        d["swapout_gb"] = round(d["swapouts"] * ps / GB, 3)
    if "compressor_occupied" in after:
        d["compressor_occupied_after_gb"] = round(after["compressor_occupied"] * ps / GB, 3)
    return d


def swap_usage() -> str:
    return sysctl("vm.swapusage")


def swap_used_mb(usage: str) -> float | None:
    match = re.search(r"\bused\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT])", usage)
    if not match:
        return None
    return float(match[1]) * 1024 ** ("KMGT".index(match[2]) - 1)


def swap_used_gib(usage: str) -> float | None:
    used = swap_used_mb(usage)
    return None if used is None else round(used / 1024, 4)


def memory_pressure_level() -> int | None:
    """kern.memorystatus_level: % of memory considered free (lower = worse)."""
    try:
        return int(sysctl("kern.memorystatus_level"))
    except ValueError:
        return None


def rss_bytes(pid: int | None = None) -> int:
    pid = pid or os.getpid()
    out = _run(["ps", "-o", "rss=", "-p", str(pid)])
    try:
        return int(out) * 1024
    except ValueError:
        return 0


def peak_rss_bytes() -> int:
    # macOS reports ru_maxrss in bytes (Linux: KiB).
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if platform.system() == "Darwin" else r * 1024


# ---------------------------------------------------------------- MLX memory
def _mx():
    import mlx.core as mx

    return mx


def mlx_peak_memory() -> int:
    mx = _mx()
    f = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    return int(f())


def mlx_active_memory() -> int:
    mx = _mx()
    f = getattr(mx, "get_active_memory", None) or mx.metal.get_active_memory
    return int(f())


def mlx_cache_memory() -> int:
    mx = _mx()
    f = getattr(mx, "get_cache_memory", None) or mx.metal.get_cache_memory
    return int(f())


def mlx_reset_peak() -> None:
    mx = _mx()
    f = getattr(mx, "reset_peak_memory", None) or mx.metal.reset_peak_memory
    f()


# ---------------------------------------------------------------- provenance
def git_info(path: str | Path | None = None) -> dict[str, Any]:
    cwd = str(path or Path(__file__).resolve().parent)
    sha = _run(["git", "rev-parse", "HEAD"], cwd=cwd)
    dirty = bool(_run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd))
    return {"git_sha": sha or None, "git_dirty": dirty}


def package_versions() -> dict[str, str | None]:
    import importlib.metadata as md

    out = {}
    for p in ("mlx", "mlx-metal", "mlx-lm", "mlx-vlm", "transformers"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def machine_info(include_mlx: bool = True) -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": f"macOS {platform.mac_ver()[0]}",
        "arch": platform.machine(),
        "cpu": sysctl("machdep.cpu.brand_string"),
        "memsize_gb": round(int(sysctl("hw.memsize") or 0) / GB, 1),
        "iogpu_wired_limit_mb": wired_limit_mb(),
        "python": platform.python_version(),
    }
    if include_mlx:
        mx = _mx()
        try:
            di = mx.device_info()
            info["mlx_device"] = {
                k: (round(v / GB, 2) if isinstance(v, int) and v > GB else v) for k, v in di.items()
            }
        except (RuntimeError, AttributeError) as e:  # pragma: no cover
            info["mlx_device"] = f"unavailable: {e}"
    info["packages"] = package_versions()
    return info


@dataclass
class Snapshot:
    """Telemetry around one measured region."""

    vm_before: dict[str, int] = field(default_factory=vm_stat)
    pressure_before: int | None = field(default_factory=memory_pressure_level)

    t0: float = field(default_factory=time.perf_counter)

    def finish(self, extra_pid: int | None = None, with_mlx: bool = True) -> dict[str, Any]:
        elapsed = time.perf_counter() - self.t0
        vm_after = vm_stat()
        usage = swap_usage()
        out: dict[str, Any] = {
            "wall_s": round(elapsed, 4),
            "rss_gb": round(rss_bytes() / GB, 3),
            "peak_rss_gb": round(peak_rss_bytes() / GB, 3),
            "vm": vm_delta(self.vm_before, vm_after),
            "memorystatus_level_before": self.pressure_before,
            "memorystatus_level_after": memory_pressure_level(),
            "swapusage": usage,
            "swap_used_gib": swap_used_gib(usage),
            "iogpu_wired_limit_mb": wired_limit_mb(),
        }
        if with_mlx:
            out["metal_peak_gb"] = round(mlx_peak_memory() / GB, 3)
            out["metal_active_gb"] = round(mlx_active_memory() / GB, 3)
            out["metal_cache_gb"] = round(mlx_cache_memory() / GB, 3)
        if extra_pid:
            out["server_rss_gb"] = round(rss_bytes(extra_pid) / GB, 3)
        return out
