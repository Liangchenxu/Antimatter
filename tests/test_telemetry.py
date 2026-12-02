"""测试 ROCm 显存遥测、Omni-VRAM 兼容接口与 rocm-smi 解析。"""

from __future__ import annotations

import json

from antimatter.telemetry import (
    W7900_THEORETICAL_SPEC,
    MemoryPressure,
    ROCmVRAMTelemetry,
    classify_pressure,
    compute_percentile,
    parse_rocm_smi_json,
)


def test_memory_pressure_thresholds_match_omni_vram():
    assert classify_pressure(0.0) == MemoryPressure.LOW
    assert classify_pressure(49.9) == MemoryPressure.LOW
    assert classify_pressure(50.0) == MemoryPressure.MEDIUM
    assert classify_pressure(69.9) == MemoryPressure.MEDIUM
    assert classify_pressure(70.0) == MemoryPressure.HIGH
    assert classify_pressure(84.9) == MemoryPressure.HIGH
    assert classify_pressure(85.0) == MemoryPressure.CRITICAL
    assert classify_pressure(95.0) == MemoryPressure.CRITICAL


def test_parse_rocm_smi_json():
    sample = json.dumps(
        {
            "card0": {
                "Temperature (Sensor junction) (C)": "67.0",
                "Average Graphics Package Power (W)": "248.5",
                "sclk clock speed:": "(2495Mhz)",
                "mclk clock speed:": "(1124Mhz)",
            }
        }
    )
    parsed = parse_rocm_smi_json(sample, device_id=0)
    assert parsed["temperature_c"] == 67.0
    assert parsed["power_w"] == 248.5
    assert parsed["sclk_mhz"] == 2495.0
    assert parsed["mclk_mhz"] == 1124.0


def test_telemetry_snapshot_and_omni_export():
    tel = ROCmVRAMTelemetry(device_id=0)
    snap = tel.sample(query_smi=False)
    exported = snap.to_omni_vram_dict()
    for key in ("device_id", "gpu_name", "gcn_arch", "total_mb", "used_mb", "free_mb", "usage_pct", "pressure"):
        assert key in exported
    assert W7900_THEORETICAL_SPEC["arch"] == "gfx1100"
    assert W7900_THEORETICAL_SPEC["vram_capacity_gb"] == 48
    assert compute_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50.0) == 30.0
