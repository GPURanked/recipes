"""Local GPU observations. All clocks used for sampling and phase windows are monotonic."""

from __future__ import annotations

import csv
import ctypes
import hashlib
import ipaddress
import math
import os
import platform
import plistlib
import re
import statistics
import subprocess
import threading
import time
from urllib.parse import urlsplit
from xml.parsers.expat import ExpatError


_INTERVAL = 0.2
_SMI_DYNAMIC = "index,memory.used,power.draw,temperature.gpu,clocks.sm,utilization.gpu"
_SMI_CLOCKS = {
    "clocks.default_applications.graphics": "default_graphics_clock_mhz",
    "clocks.default_applications.memory": "default_memory_clock_mhz",
    "clocks.applications.graphics": "application_graphics_clock_mhz",
    "clocks.applications.memory": "application_memory_clock_mhz",
    "clocks.max.sm": "max_sm_clock_mhz",
    "clocks.max.memory": "max_memory_clock_mhz",
}


def _command(*args):
    try:
        result = subprocess.run(args, capture_output=True, timeout=3, check=True,
                                env={**os.environ, "LC_ALL": "C"})
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.decode("utf-8", errors="replace").strip()


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _loopback(url):
    host = urlsplit(url).hostname or ""
    if host.rstrip(".").lower() == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def _smi(fields):
    return _command("nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits")


def _rows(output):
    return csv.reader(output.splitlines(), skipinitialspace=True)


def _clock_offsets(uuid):
    """Read VF offsets with the driver's own NVML, including on headless hosts."""
    offsets = {"graphics_clock_offset_mhz": None, "memory_clock_offset_mhz": None}
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        if nvml.nvmlInit_v2() != 0:
            return offsets
        try:
            handle = ctypes.c_void_p()
            if nvml.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(handle)) == 0:
                for field, name in zip(offsets, ("nvmlDeviceGetGpcClkVfOffset", "nvmlDeviceGetMemClkVfOffset")):
                    getter = getattr(nvml, name, None)
                    val = ctypes.c_int()
                    if getter and getter(handle, ctypes.byref(val)) == 0:
                        offsets[field] = val.value
        finally:
            nvml.nvmlShutdown()
    except (AttributeError, OSError):
        pass
    return offsets


def _nvidia_hardware(indices):
    devices = []
    driver = None
    for row in _rows(_smi("index,uuid,name,driver_version,memory.total,power.limit")):
        if len(row) != 6 or not row[0].isdigit():
            continue
        index, uuid, name, driver_version, vram, power_limit = row
        index = int(index)
        if indices is not None and index not in indices:
            continue
        driver = driver_version
        # A stable public digest lets ABBA compare physical boards without publishing their UUIDs.
        canonical_uuid = uuid.strip().lower()
        has_uuid = re.fullmatch(r"gpu-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", canonical_uuid)
        uuid_sha256 = hashlib.sha256(canonical_uuid.encode("ascii")).hexdigest() if has_uuid else None
        devices.append({"index": index, "name": name, "uuid_sha256": uuid_sha256, "total_vram_mib": _number(vram),
                        "power_limit_w": _number(power_limit), **_clock_offsets(uuid)})
    found = {d["index"] for d in devices}
    if indices and found != indices:
        raise ValueError(f"nvidia-smi could not identify requested GPU indices {sorted(indices - found)}")
    if not devices:
        return {"hardware_probe": "local_unavailable", "reason": "No NVIDIA device reported by nvidia-smi"}

    clocks = {int(row[0]): dict(zip(_SMI_CLOCKS.values(), map(_number, row[1:]), strict=True))
              for row in _rows(_smi("index," + ",".join(_SMI_CLOCKS)))
              if len(row) == len(_SMI_CLOCKS) + 1 and row[0].isdigit()}
    for device in devices:
        device.update(clocks.get(device["index"], dict.fromkeys(_SMI_CLOCKS.values())))
    cuda = re.search(r"CUDA (?:UMD )?Version\s*:\s*(\d+(?:\.\d+)+)", _command("nvidia-smi"), re.I)
    return {"hardware_probe": "local_nvidia", "driver_version": driver,
            "cuda_version": cuda.group(1) if cuda else None, "cuda_version_source": "driver_supported",
            "devices": devices, "power_scope": "sum_of_selected_gpu_boards"}


def parse_nvidia_sample(output, indices):
    devices = []
    fields = ("vram_mib", "power_w", "temperature_c", "sm_clock_mhz", "utilization_pct")
    for row in _rows(output):
        if len(row) not in (6, 7) or not row[0].isdigit() or int(row[0]) not in indices:
            continue
        mask = row[6].strip() if len(row) == 7 else ""
        devices.append({"index": int(row[0]), **dict(zip(fields, map(_number, row[1:6]), strict=True)),
                        "clocks_throttle_reasons_active": mask if re.fullmatch(r"0[xX][0-9a-fA-F]+|\d+", mask) else None})
    complete = len(devices) == len(indices) and {d["index"] for d in devices} == indices
    totals = {}
    for field in ("power_w", "vram_mib"):
        values = [d[field] for d in devices]
        totals[field] = sum(values) if complete and all(v is not None for v in values) else None
    return {"devices": devices, **totals}


def parse_apple_power(output):
    match = re.search(r"^\s*GPU Power:\s*(\d+(?:\.\d+)?)\s*(mW|W)\s*$", output, re.M)
    if match:
        return float(match[1]) / (1000 if match[2] == "mW" else 1)
    return None


def parse_apple_gpu_memory(output):
    """AGX reports unified memory in bytes. Only trust one accelerator's in-use counter."""
    try:
        accelerators = plistlib.loads(output.encode())
    except (plistlib.InvalidFileException, ExpatError, ValueError, OverflowError):
        return None
    if not isinstance(accelerators, list) or len(accelerators) != 1 or not isinstance(accelerators[0], dict):
        return None
    stats = accelerators[0].get("PerformanceStatistics")
    value = stats.get("In use system memory") if isinstance(stats, dict) else None
    return value / (1024 ** 2) if type(value) is int and value >= 0 else None


class _RUsageV0(ctypes.Structure):
    # Darwin sys/resource.h, struct rusage_info_v0, used by proc_pid_rusage(3).
    _fields_ = [("uuid", ctypes.c_ubyte * 16)] + [
        (name, ctypes.c_uint64) for name in ("user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups",
                                             "pageins", "wired_size", "resident_size", "phys_footprint",
                                             "proc_start_abstime", "proc_exit_abstime")]


def _listener_footprint_reader(url):
    target = urlsplit(url)
    port = target.port or (443 if target.scheme == "https" else 80)
    pids = set(_command("lsof", "-nP", "-a", f"-iTCP:{port}", "-sTCP:LISTEN", "-t").split())
    if len(pids) != 1 or not (pid := pids.pop()).isdigit():
        return None
    try:
        usage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
    except (OSError, AttributeError):
        return None
    usage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RUsageV0))
    usage.restype = ctypes.c_int

    def read():
        info = _RUsageV0()
        if usage(int(pid), 0, ctypes.byref(info)) == 0:
            return info.phys_footprint / (1024 ** 2)
        return None

    return read


def _apple_hardware():
    def sys_int(key):
        result = _command("sysctl", "-n", key)
        return int(result) if result.isdigit() else None

    chip = _command("sysctl", "-n", "machdep.cpu.brand_string")
    if not chip or not chip.startswith("Apple "):
        return {"hardware_probe": "local_unavailable", "reason": "Apple Silicon chip identity unavailable"}
    return {"hardware_probe": "local_apple", "chip_model": chip, "unified_ram_bytes": sys_int("hw.memsize"),
            "iogpu_wired_limit_mb": sys_int("iogpu.wired_limit_mb"), "power_scope": "powermetrics_gpu_estimate",
            "memory_scope": "AGXAccelerator in-use system memory (unified GPU memory)",
            "footprint_scope": "physical footprint of the single TCP listener on the target port, when readable"}


def _stats(samples):
    powers = [s["power_w"] for s in samples if s.get("power_w") is not None]
    vrams = [s["vram_mib"] for s in samples if s.get("vram_mib") is not None]
    footprints = [s["listener_footprint_mib"] for s in samples if s.get("listener_footprint_mib") is not None]
    return {"sample_count": len(samples), "power_sample_count": len(powers),
            "mean_power_w": statistics.fmean(powers) if powers else None,
            "peak_power_w": max(powers, default=None), "peak_vram_mib": max(vrams, default=None),
            "peak_listener_footprint_mib": max(footprints, default=None)}


class Telemetry:
    """Collect through a context manager. Remote endpoints never probe client hardware."""

    def __init__(self, url: str, remote: bool = False, gpu_ids=None):
        self.url = url
        self.remote = remote or not _loopback(url)
        if isinstance(gpu_ids, str):
            gpu_ids = gpu_ids.split(",")
        self._indices = None if gpu_ids is None else {int(i) for i in gpu_ids}
        if self._indices is not None and (not self._indices or min(self._indices) < 0):
            raise ValueError("GPU indices must be nonnegative integers")
        self.hardware = {"hardware_probe": "remote_unverified" if self.remote else "local_unavailable"}
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        if self.remote:
            return self
        self._stop.clear()
        self.samples.clear()
        system = platform.system()
        if system == "Linux":
            self.hardware = _nvidia_hardware(self._indices)
            if self.hardware["hardware_probe"] != "local_nvidia":
                return self
            indices = {d["index"] for d in self.hardware["devices"]}
            query = _SMI_DYNAMIC
            for suffix in ("clocks_throttle_reasons.active", "clocks_event_reasons.active"):
                if _smi(_SMI_DYNAMIC + "," + suffix):
                    query = _SMI_DYNAMIC + "," + suffix
                    break

            def sample():
                return parse_nvidia_sample(_smi(query), indices)

        elif system == "Darwin":
            self.hardware = _apple_hardware()
            if self._indices is not None:
                raise ValueError("GPU indices select devices on Linux/NVIDIA systems")
            if self.hardware["hardware_probe"] != "local_apple":
                return self
            footprint = _listener_footprint_reader(self.url)
            try_power = True

            def sample():
                nonlocal try_power
                power = None
                if try_power:
                    power = parse_apple_power(_command("powermetrics", "--samplers", "gpu_power", "-i", "200", "-n", "1"))
                    # Missing sampler or insufficient permission. Do not invoke sudo or prompt.
                    try_power = power is not None
                memory = parse_apple_gpu_memory(_command("ioreg", "-a", "-r", "-c", "AGXAccelerator", "-d", "1"))
                return {"power_w": power, "vram_mib": memory, "listener_footprint_mib": footprint() if footprint else None}
        else:
            return self

        self._thread = threading.Thread(target=self._poll, args=(sample,), name="gpu-telemetry", daemon=True)
        self._thread.start()
        return self

    def _poll(self, sample):
        while not self._stop.is_set():
            start = time.monotonic()
            observation = sample()
            end = time.monotonic()
            observation["monotonic_s"] = (start + end) / 2
            self.samples.append(observation)
            self._stop.wait(max(0, _INTERVAL - (end - start)))

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread:
            self._thread.join()

    def summary(self, c1_tok_s=None, c8_tok_s=None, windows=None):
        """Per-load ratios use only samples with midpoints in that load's request windows."""
        phases = {}
        for label, spans in (windows or {}).items():
            phases[label] = _stats([s for s in self.samples if any(a <= s["monotonic_s"] <= b for a, b in spans)])
        totals = _stats(self.samples)
        for label, rate in (("c1", c1_tok_s), ("c8", c8_tok_s)):
            watts = phases.get(label, {}).get("mean_power_w")
            totals[label + "_tok_s_per_watt"] = rate / watts if rate is not None and watts and watts > 0 else None
        return {**totals, "phases": phases, "interval_ms": int(_INTERVAL * 1000), "samples": self.samples}
