"""ROCm / HIP 硬件指纹采集与显存水位遥测模块。

本模块与 Omni-VRAM (`vram_core.vram_optimizer.MemoryPressure` / `VRAMStatus`) 保持接口互补与字段语义对齐：
- Omni-VRAM 侧重 NVIDIA CUDA + NVML 的消费级实时语音显存治理；
- Antimatter 侧重 AMD ROCm/HIP (RDNA 3 / gfx1100, Radeon Pro W7900 48GB) 的极限显存压力区监测、
  Roofline 理论峰值建模与 8GB~45GB 显存压力注入。
"""

from __future__ import annotations

import gc
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class MemoryPressure(str, Enum):
    """与 Omni-VRAM 对齐的四级显存压力分级。"""

    LOW = "low"            # < 50% 已使用
    MEDIUM = "medium"      # 50% ~ 70% 已使用
    HIGH = "high"          # 70% ~ 85% 已使用
    CRITICAL = "critical"  # >= 85% 已使用（48GB 显卡对应 >= 40.8GB）


# AMD Radeon Pro W7900 (Navi 31 / gfx1100) 官方硬件架构常数
W7900_THEORETICAL_SPEC: Dict[str, Any] = {
    "product_name": "AMD Radeon PRO W7900",
    "arch": "gfx1100",
    "microarchitecture": "RDNA 3 (Navi 31)",
    "compute_units": 96,
    "wavefront_size": 32,
    "lds_per_cu_bytes": 65536,
    "vram_capacity_gb": 48,
    "memory_bus_width_bit": 384,
    "memory_type": "GDDR6 ECC",
    "peak_memory_bandwidth_gbs": 864.0,   # 384-bit @ 18 Gbps
    "infinity_cache_mb": 96,
    "peak_fp32_tflops": 61.3,
    "peak_fp16_tflops": 122.6,
    "peak_fp16_wmma_tflops": 122.6,
    "tdp_watts": 295,
}


def classify_pressure(usage_pct: float) -> MemoryPressure:
    """根据显存使用百分比判定压力等级（与 Omni-VRAM 阈值严格一致）。"""
    if usage_pct < 50.0:
        return MemoryPressure.LOW
    if usage_pct < 70.0:
        return MemoryPressure.MEDIUM
    if usage_pct < 85.0:
        return MemoryPressure.HIGH
    return MemoryPressure.CRITICAL


def compute_percentile(values: List[float], pct: float) -> float:
    """计算最近秩百分位数（兼容 Omni-VRAM monitoring 口径）。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    idx = max(0, min(len(ordered) - 1, int(round(rank))))
    return float(ordered[idx])


@dataclass
class ROCmVRAMSnapshot:
    """单次 ROCm/HIP 显存与功耗遥测快照。"""

    timestamp_unix: float
    device_id: int
    gpu_name: str
    gcn_arch: str
    total_bytes: int
    free_bytes: int
    used_bytes: int
    allocated_torch_bytes: int
    reserved_torch_bytes: int
    usage_pct: float
    pressure: MemoryPressure
    temperature_c: Optional[float] = None
    power_w: Optional[float] = None
    sclk_mhz: Optional[float] = None
    mclk_mhz: Optional[float] = None

    @property
    def total_gib(self) -> float:
        return self.total_bytes / (1024 ** 3)

    @property
    def used_gib(self) -> float:
        return self.used_bytes / (1024 ** 3)

    @property
    def free_gib(self) -> float:
        return self.free_bytes / (1024 ** 3)

    def to_omni_vram_dict(self) -> Dict[str, Any]:
        """导出与 Omni-VRAM VRAMStatus 兼容的标准化字典，方便跨项目生态联动。"""
        return {
            "device_id": self.device_id,
            "gpu_name": self.gpu_name,
            "gcn_arch": self.gcn_arch,
            "total_mb": int(self.total_bytes // (1024 * 1024)),
            "used_mb": int(self.used_bytes // (1024 * 1024)),
            "free_mb": int(self.free_bytes // (1024 * 1024)),
            "usage_pct": round(self.usage_pct, 2),
            "pressure": self.pressure.value,
            "temperature_c": int(self.temperature_c) if self.temperature_c is not None else 0,
            "power_w": self.power_w,
            "sclk_mhz": self.sclk_mhz,
            "mclk_mhz": self.mclk_mhz,
        }


def _safe_run_cmd(cmd: str, timeout: int = 20) -> Tuple[int, str, str]:
    """安全执行系统命令，永不抛出未捕获异常。"""
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return -1, "", str(exc)


def parse_rocm_smi_json(raw_json: str, device_id: int = 0) -> Dict[str, Optional[float]]:
    """解析 `rocm-smi --json` 输出的温度、功耗与频率字段。"""
    metrics: Dict[str, Optional[float]] = {
        "temperature_c": None,
        "power_w": None,
        "sclk_mhz": None,
        "mclk_mhz": None,
    }
    if not raw_json:
        return metrics
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError:
        return metrics

    card_key = f"card{device_id}"
    card_data = payload.get(card_key)
    if not isinstance(card_data, dict):
        # 兜底取第一个 card* 键
        for k, v in payload.items():
            if str(k).startswith("card") and isinstance(v, dict):
                card_data = v
                break
    if not isinstance(card_data, dict):
        return metrics

    for k, v in card_data.items():
        kl = str(k).lower()
        sv = str(v).strip()
        if "temperature" in kl and ("junction" in kl or "edge" in kl):
            try:
                metrics["temperature_c"] = float(sv.replace("c", "").strip())
            except ValueError:
                pass
        elif "power" in kl and "average" in kl:
            try:
                metrics["power_w"] = float(sv.replace("W", "").strip())
            except ValueError:
                pass
        elif "sclk" in kl and "clock" in kl:
            num = "".join(ch for ch in sv if ch.isdigit() or ch == ".")
            if num:
                try:
                    metrics["sclk_mhz"] = float(num)
                except ValueError:
                    pass
        elif "mclk" in kl and "clock" in kl:
            num = "".join(ch for ch in sv if ch.isdigit() or ch == ".")
            if num:
                try:
                    metrics["mclk_mhz"] = float(num)
                except ValueError:
                    pass
    return metrics


class ROCmVRAMTelemetry:
    """ROCm / HIP 显存遥测与压力注入管理器。"""

    def __init__(self, device_id: int = 0) -> None:
        self.device_id = device_id
        self._pressure_ballast: List[Any] = []

    def sample(self, query_smi: bool = False) -> ROCmVRAMSnapshot:
        """采集当前显存快照；无 GPU 时返回 CPU 降级快照用于离线单元测试。"""
        now = time.time()
        smi_metrics: Dict[str, Optional[float]] = {
            "temperature_c": None,
            "power_w": None,
            "sclk_mhz": None,
            "mclk_mhz": None,
        }
        if query_smi:
            rc, out, _ = _safe_run_cmd(
                "rocm-smi --showtemp --showpower --showclocks --json 2>/dev/null"
            )
            if rc == 0 and out:
                smi_metrics = parse_rocm_smi_json(out, self.device_id)

        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(self.device_id)
                free_b, total_b = torch.cuda.mem_get_info(self.device_id)
                used_b = max(0, total_b - free_b)
                alloc_b = int(torch.cuda.memory_allocated(self.device_id))
                resv_b = int(torch.cuda.memory_reserved(self.device_id))
                usage_pct = (used_b / total_b * 100.0) if total_b > 0 else 0.0
                return ROCmVRAMSnapshot(
                    timestamp_unix=now,
                    device_id=self.device_id,
                    gpu_name=torch.cuda.get_device_name(self.device_id),
                    gcn_arch=str(getattr(props, "gcnArchName", "unknown")),
                    total_bytes=int(total_b),
                    free_bytes=int(free_b),
                    used_bytes=int(used_b),
                    allocated_torch_bytes=alloc_b,
                    reserved_torch_bytes=resv_b,
                    usage_pct=usage_pct,
                    pressure=classify_pressure(usage_pct),
                    **smi_metrics,
                )
        except ImportError:
            pass

        return ROCmVRAMSnapshot(
            timestamp_unix=now,
            device_id=self.device_id,
            gpu_name="CPU-Fallback (No ROCm/CUDA Device)",
            gcn_arch="cpu",
            total_bytes=0,
            free_bytes=0,
            used_bytes=0,
            allocated_torch_bytes=0,
            reserved_torch_bytes=0,
            usage_pct=0.0,
            pressure=MemoryPressure.LOW,
            **smi_metrics,
        )

    def set_vram_pressure_gb(self, target_used_gb: float, safety_margin_gb: float = 1.5) -> ROCmVRAMSnapshot:
        """向 GPU 精确注入显存压舱物（Ballast），使总占用逼近目标水位（如 8GB~45GB）。

        采用 256 MiB 粒度分块分配，避免单一大张量碎片导致 OOM，同时保留安全余量供待测算子运行。
        """
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("当前无可用 ROCm/CUDA 设备，无法注入显存压力。")

        self.release_pressure()
        snap = self.sample()
        target_bytes = int(target_used_gb * (1024 ** 3))
        max_safe_bytes = max(0, snap.total_bytes - int(safety_margin_gb * (1024 ** 3)))
        clamped_target = min(target_bytes, max_safe_bytes)

        chunk_bytes = 256 * 1024 * 1024  # 256 MiB / 块
        while True:
            cur = self.sample()
            delta = clamped_target - cur.used_bytes
            if delta < 64 * 1024 * 1024:
                break
            alloc_bytes = min(delta, chunk_bytes)
            try:
                t = torch.empty((alloc_bytes,), dtype=torch.uint8, device=f"cuda:{self.device_id}")
                # 轻触首尾页确保物理页真正映射到位
                t[0] = 1
                t[-1] = 1
                self._pressure_ballast.append(t)
            except RuntimeError:
                break

        torch.cuda.synchronize(self.device_id)
        return self.sample()

    def release_pressure(self) -> None:
        """释放所有显存压舱物并清空缓存。"""
        self._pressure_ballast.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize(self.device_id)
        except ImportError:
            pass


def collect_hardware_fingerprint(save_path: Optional[Path] = None) -> Dict[str, Any]:
    """采集完整的本机 ROCm / PyTorch / Triton 硬件与环境指纹，供 XERJ 语料溯源。"""
    fingerprint: Dict[str, Any] = {
        "schema_version": "antimatter.hardware_fingerprint.v1",
        "collected_at_unix": time.time(),
        "host": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python_version": sys.version,
            "cpu_count": os.cpu_count(),
        },
        "rocm": {
            "version_file": _safe_run_cmd("cat /opt/rocm/.info/version 2>/dev/null")[1],
            "rocm_smi_product": _safe_run_cmd(
                "rocm-smi --showproductname --showvbios --showmeminfo vram 2>/dev/null"
            )[1],
            "rocminfo_excerpt": _safe_run_cmd(
                "rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name:|Device Type:|Compute Unit|Wavefront|Max Clock|Cache' | head -n 80"
            )[1],
        },
        "software": {},
        "gpu": None,
        "triton": None,
        "theoretical_w7900_spec": W7900_THEORETICAL_SPEC,
    }

    for pkg in ("torch", "triton", "numpy", "scipy", "matplotlib", "pandas"):
        try:
            mod = __import__(pkg)
            fingerprint["software"][pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            fingerprint["software"][pkg] = None

    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            fingerprint["gpu"] = {
                "name": torch.cuda.get_device_name(0),
                "gcnArchName": getattr(props, "gcnArchName", None),
                "hip_version": getattr(torch.version, "hip", None),
                "cuda_version": getattr(torch.version, "cuda", None),
                "multi_processor_count": int(props.multi_processor_count),
                "warp_size": int(getattr(props, "warp_size", 0)),
                "total_memory_bytes": int(props.total_memory),
                "total_memory_gib": round(props.total_memory / (1024 ** 3), 3),
                "free_memory_gib": round(free_b / (1024 ** 3), 3),
                "major": int(props.major),
                "minor": int(props.minor),
            }
    except Exception as exc:
        fingerprint["gpu_error"] = str(exc)

    try:
        import triton
        import triton.runtime.driver as drv

        target = drv.active.get_current_target()
        fingerprint["triton"] = {
            "version": triton.__version__,
            "backend": getattr(target, "backend", None),
            "arch": getattr(target, "arch", None),
            "warp_size": getattr(target, "warp_size", None),
            "repr": repr(target),
        }
    except Exception as exc:
        fingerprint["triton_error"] = str(exc)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(
            json.dumps(fingerprint, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return fingerprint
