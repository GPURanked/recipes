import ctypes
import hashlib
import plistlib
import threading

import pytest

from gpuranked_bench import telemetry as tm


def test_queries_nvml_offsets_without_assuming_stock_on_unsupported_driver(monkeypatch):
    class NVML:
        def nvmlInit_v2(self):
            return 0

        def nvmlDeviceGetHandleByUUID(self, uuid, ptr):
            assert uuid == b"GPU-abcd"
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0] = 70000
            return 0

        def nvmlDeviceGetGpcClkVfOffset(self, device, ptr):
            assert device.value == 70000
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = -75
            return 0

        def nvmlDeviceGetMemClkVfOffset(self, device, ptr):
            return 3  # NVML_ERROR_NOT_SUPPORTED

        def nvmlShutdown(self):
            self.closed = True

    library = NVML()
    monkeypatch.setattr(tm.ctypes, "CDLL", lambda path: library)
    assert tm._clock_offsets("GPU-abcd") == {"graphics_clock_offset_mhz": -75, "memory_clock_offset_mhz": None}
    assert library.closed


def test_nvidia_sample_keeps_mask_distinguishes_missing_from_zero():
    output = "0, 100, 80.5, 43, 1720, 0, 0x00000001\n1, 200, [N/A], 45, 1700, 97, N/A"
    row = tm.parse_nvidia_sample(output, {0, 1})
    assert row["power_w"] is None
    assert row["vram_mib"] == 300
    assert row["devices"][0] == {"index": 0, "vram_mib": 100, "power_w": 80.5,
                                 "temperature_c": 43, "sm_clock_mhz": 1720, "utilization_pct": 0,
                                 "clocks_throttle_reasons_active": "0x00000001"}
    assert row["devices"][1]["clocks_throttle_reasons_active"] is None
    assert tm.parse_nvidia_sample(output, {0})["power_w"] == 80.5
    assert tm.parse_nvidia_sample(output, {0, 1, 2})["vram_mib"] is None
    assert tm.parse_nvidia_sample("0, 2, NaN, 30, 1540, 0", {0})["power_w"] is None


def test_nvidia_probes_selected_boards_and_sampling_thread(monkeypatch):
    poll = threading.Event()
    monkeypatch.setattr(tm.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tm, "_clock_offsets", lambda uuid: {"graphics_clock_offset_mhz": -50})

    def mock(*args):
        assert args[0] == "nvidia-smi"
        if len(args) == 1:
            return "| NVIDIA-SMI 580.105  Driver Version: 580.105  CUDA Version: 13.0    |"
        if "index,uuid" in args[1]:
            return ('0,GPU-0,Board A,580.105,16000,575\n'
                    '1,GPU-FEED0001-1234-1234-1234-000000001234,"Board, B",580.105,28000,450')
        if "clocks.default" in args[1]:
            return "1,N/A,N/A,N/A,N/A,3000,14000"
        if "clocks_event_reasons.active" in args[1]:
            if threading.current_thread().name == "gpu-telemetry":
                poll.set()
            return "0,100,10,30,1000,0,0x01\n1,2000,400,75,2500,99,0x00"
        return ""

    monkeypatch.setattr(tm, "_command", mock)
    with tm.Telemetry("http://[::ffff:127.0.0.1]:9000", gpu_ids="1") as sampler:
        assert poll.wait(2)
    assert not sampler._thread.is_alive()
    assert sampler.hardware["hardware_probe"] == "local_nvidia"
    assert sampler.hardware["cuda_version"] == "13.0"
    device, = sampler.hardware["devices"]
    assert device["name"] == "Board, B"
    assert device["uuid_sha256"] == hashlib.sha256(b"gpu-feed0001-1234-1234-1234-000000001234").hexdigest()
    assert "GPU-FEED" not in repr(sampler.hardware)
    assert device["total_vram_mib"] == 28000
    assert device["power_limit_w"] == 450
    assert device["max_sm_clock_mhz"] == 3000
    assert device["graphics_clock_offset_mhz"] == -50
    assert device["default_graphics_clock_mhz"] is None
    result = sampler.summary()
    assert result["interval_ms"] == 200
    assert result["mean_power_w"] == 400
    assert result["peak_vram_mib"] == 2000


@pytest.mark.parametrize("url,force_remote", [
    ("https://vendor.invalid/v1", False), ("http://192.168.1.10/api", False),
    ("http://localhost.vendor.invalid:9000", False), ("http://[::1]/v1", True),
])
def test_remote_probes_nothing(monkeypatch, url, force_remote):
    monkeypatch.setattr(tm.platform, "system", lambda: pytest.fail("probed remote hardware"))
    with tm.Telemetry(url, remote=force_remote) as sampler:
        assert sampler.hardware == {"hardware_probe": "remote_unverified"}
    assert sampler.summary(c1_tok_s=10)["c1_tok_s_per_watt"] is None


def test_local_unavailable_and_unknown_device(monkeypatch):
    monkeypatch.setattr(tm.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tm, "_command", lambda *args: "")
    with tm.Telemetry("http://localhost.:8080") as sampler:
        assert sampler.hardware["hardware_probe"] == "local_unavailable"
    assert sampler.summary()["samples"] == []
    with pytest.raises(ValueError, match="requested GPU indices"):
        with tm.Telemetry("http://127.0.1.1", gpu_ids=[4]):
            pass


def test_unavailable_uuid_cannot_match_abba_hardware(monkeypatch):
    monkeypatch.setattr(tm, "_smi", lambda q: "0,N/A,Board,580.105,16000,575" if "uuid" in q else "")
    monkeypatch.setattr(tm, "_clock_offsets", lambda uuid: {})
    monkeypatch.setattr(tm, "_command", lambda *args: "")
    assert tm._nvidia_hardware(None)["devices"][0]["uuid_sha256"] is None


def test_only_in_phase_samples_contribute_to_efficiency():
    sampler = tm.Telemetry("http://localhost")
    sampler.samples = [{"monotonic_s": t, "power_w": w, "vram_mib": vram}
                       for t, w, vram in [(1, 50, 128), (2, 200, 256), (3, 100, 128), (4, 0, 32)]]
    spans = {"c1": [(0, 1.5), (2.9, 3.1)], "c8": [(1.9, 2.1)], "c4": []}
    result = sampler.summary(150, 800, windows=spans)
    assert result["mean_power_w"] == 87.5
    assert result["peak_power_w"] == 200
    assert result["peak_vram_mib"] == 256
    assert result["c1_tok_s_per_watt"] == 2
    assert result["c8_tok_s_per_watt"] == 4
    assert result["phases"]["c4"]["mean_power_w"] is None
    assert sampler.summary(150, 800, windows={"c1": [(4, 5)]})["c1_tok_s_per_watt"] is None
    assert sampler.summary(150, 800)["c8_tok_s_per_watt"] is None


@pytest.mark.parametrize("text,watts", [
    ("CPU Power: 7 W\nGPU Power: 1234 mW\nANE Power: 0 mW", 1.234),
    ("GPU Power: 4.2 W", 4.2), ("GPU Power: 0 mW", 0),
    ("Combined Power (CPU + GPU + ANE): 8 W", None), ("root privileges required", None),
])
def test_powermetrics(text, watts):
    assert tm.parse_apple_power(text) == watts


def test_apple_reports_gpu_memory_and_listener_footprint_separately(monkeypatch):
    sampled = threading.Event()
    monkeypatch.setattr(tm.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(tm, "_listener_footprint_reader", lambda url: lambda: 255)
    values = {"hw.memsize": "137438953472", "machdep.cpu.brand_string": "Apple M5 Max", "iogpu.wired_limit_mb": "0"}

    def mock(*args):
        if args[0] == "sysctl":
            return values[args[-1]]
        if args[0] == "ioreg":
            sampled.set()
            return plistlib.dumps([{"PerformanceStatistics": {"In use system memory": 536870912}}]).decode()
        assert args[0] == "powermetrics"
        return ""

    monkeypatch.setattr(tm, "_command", mock)
    with tm.Telemetry("http://localhost:8443") as sampler:
        assert sampled.wait(2)
    assert sampler.hardware["hardware_probe"] == "local_apple"
    assert sampler.hardware["unified_ram_bytes"] == 128 * 1024 ** 3
    assert sampler.hardware["iogpu_wired_limit_mb"] == 0
    result = sampler.summary()
    assert result["mean_power_w"] is None
    assert result["peak_listener_footprint_mib"] == 255
    assert result["peak_vram_mib"] == 512
    assert tm.parse_apple_gpu_memory("permission denied") is None
    assert tm.parse_apple_gpu_memory(plistlib.dumps([{}, {}]).decode()) is None
