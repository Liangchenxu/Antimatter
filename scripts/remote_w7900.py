"""W7900 云端 HTTP 网关远程调度工具。

负责与云端 AMD Radeon Pro W7900 (48GB VRAM, gfx1100, ROCm) 实例交互：
- 远程执行 Shell 命令 (POST /exec)
- 远程上传代码与配置文件 (POST /write)
- 远程拉回结果文件（文本或 Base64 二进制）到 G:\\Antimatter 指定目录
- 采集硬件与软件环境指纹（rocminfo / rocm-smi / PyTorch / ROCm / Triton）
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_BASE_URL = os.environ.get(
    "ANTIMATTER_W7900_URL",
    "https://rc-efce3c4578f7ca4d.radeon.firstdg.ai",
).rstrip("/")
DEFAULT_TOKEN = os.environ.get("ANTIMATTER_W7900_TOKEN", "asys_w7900_go")


class W7900GatewayClient:
    """AMD W7900 云端 HTTP 网关客户端。"""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        token: str = DEFAULT_TOKEN,
        timeout: int = 300,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _post_json(
        self,
        endpoint: str,
        payload: Dict[str, Any],
        timeout: Optional[int] = None,
        retries: int = 3,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{endpoint}"
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "User-Agent": "Antimatter-W7900-Client/0.1",
        }
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict):
                            parsed.setdefault("_http_status", resp.status)
                            return parsed
                        return {"_http_status": resp.status, "data": parsed}
                    except json.JSONDecodeError:
                        return {"_http_status": resp.status, "raw": raw}
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(2 * attempt)
                else:
                    raise RuntimeError(
                        f"请求 {url} 失败 (已重试 {retries} 次): {exc}"
                    ) from exc
        raise RuntimeError(f"请求 {url} 失败: {last_err}")

    def exec_cmd(self, cmd: str, timeout: Optional[int] = None) -> Dict[str, Any]:
        """在云端 /workspace 下执行命令。"""
        return self._post_json("/exec", {"cmd": cmd}, timeout=timeout)

    def write_file(self, remote_path: str, content: str, timeout: int = 120) -> Dict[str, Any]:
        """将文本内容写入云端指定路径。"""
        return self._post_json(
            "/write",
            {"path": remote_path, "content": content},
            timeout=timeout,
        )

    def upload_file(self, local_path: Path, remote_path: str) -> Dict[str, Any]:
        """上传本地文本文件到云端。"""
        text = Path(local_path).read_text(encoding="utf-8")
        return self.write_file(remote_path, text)

    def pull_file(self, remote_path: str, local_path: Path) -> Path:
        """通过 Base64 从云端安全拉回任意文件（文本/图片/二进制）到本地。"""
        cmd = (
            f"python3 -c \"import base64, pathlib; "
            f"p = pathlib.Path('{remote_path}'); "
            f"assert p.exists(), 'NOT_FOUND'; "
            f"print(base64.b64encode(p.read_bytes()).decode('ascii'))\""
        )
        res = self.exec_cmd(cmd, timeout=180)
        stdout = (res.get("stdout") or "").strip()
        stderr = (res.get("stderr") or "").strip()
        if not stdout or "NOT_FOUND" in stderr:
            raise FileNotFoundError(
                f"无法拉回云端文件 {remote_path}: stderr={stderr}, res={res}"
            )
        # 过滤可能混入的非 base64 日志行，取最长一行或拼接
        b64_payload = "".join(stdout.splitlines())
        raw_bytes = base64.b64decode(b64_payload)
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(raw_bytes)
        return local_path

    def probe_environment(self) -> Dict[str, Any]:
        """采集 W7900 云端实例的完整软硬件指纹。"""
        probe_script = r"""
python3 - <<'PY'
import json, os, platform, shutil, subprocess, sys

def run(cmd):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
        return {"rc": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except Exception as e:
        return {"rc": -1, "stdout": "", "stderr": str(e)}

info = {
    "hostname": platform.node(),
    "os": platform.platform(),
    "python_version": sys.version,
    "python_executable": sys.executable,
    "cpu_count": os.cpu_count(),
    "workspace_files": sorted(os.listdir("/workspace")) if os.path.isdir("/workspace") else [],
    "rocm_version_file": run("cat /opt/rocm/.info/version 2>/dev/null || true")["stdout"],
    "rocm_smi_product": run("rocm-smi --showproductname --showvbios --showmeminfo vram --showclocks --showpower 2>&1")["stdout"],
    "rocminfo_summary": run("rocminfo 2>&1 | grep -E 'Name:|Marketing Name:|Vendor Name:|Device Type:|Max Clock|Compute Unit|Wavefront|SIMD|Cache|Pool|Size:|Segment:' | head -n 120")["stdout"],
    "disk_workspace": run("df -h /workspace")["stdout"],
    "memory_host": run("free -h")["stdout"],
    "packages": {},
    "torch": {},
    "triton": {},
}

for pkg in ["torch", "triton", "numpy", "scipy", "matplotlib", "pandas", "pytest", "pydantic", "rich", "yaml", "PIL"]:
    try:
        m = __import__(pkg)
        info["packages"][pkg] = getattr(m, "__version__", "installed")
    except Exception as e:
        info["packages"][pkg] = None

try:
    import torch
    info["torch"] = {
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "hip_version": getattr(torch.version, "hip", None),
        "cuda_version": getattr(torch.version, "cuda", None),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        info["torch"]["device_0"] = {
            "name": torch.cuda.get_device_name(0),
            "gcnArchName": getattr(props, "gcnArchName", None),
            "total_memory_bytes": props.total_memory,
            "total_memory_gib": round(props.total_memory / (1024**3), 3),
            "free_memory_bytes": free_b,
            "free_memory_gib": round(free_b / (1024**3), 3),
            "multi_processor_count": props.multi_processor_count,
            "warp_size": getattr(props, "warp_size", None),
            "major": props.major,
            "minor": props.minor,
        }
except Exception as e:
    info["torch"]["error"] = str(e)

try:
    import triton
    import triton.runtime.driver as drv
    target = drv.active.get_current_target()
    info["triton"] = {
        "version": triton.__version__,
        "file": triton.__file__,
        "target_backend": getattr(target, "backend", None),
        "target_arch": getattr(target, "arch", None),
        "target_warp_size": getattr(target, "warp_size", None),
        "target_repr": repr(target),
    }
except Exception as e:
    info["triton"]["error"] = str(e)

print("<<<ANTIMATTER_PROBE_JSON_START>>>")
print(json.dumps(info, ensure_ascii=False, indent=2))
print("<<<ANTIMATTER_PROBE_JSON_END>>>")
PY
"""
        res = self.exec_cmd(probe_script, timeout=120)
        stdout = res.get("stdout", "")
        start_tag = "<<<ANTIMATTER_PROBE_JSON_START>>>"
        end_tag = "<<<ANTIMATTER_PROBE_JSON_END>>>"
        if start_tag in stdout and end_tag in stdout:
            json_str = stdout.split(start_tag, 1)[1].split(end_tag, 1)[0].strip()
            return json.loads(json_str)
        return {"raw_response": res}


def main() -> None:
    parser = argparse.ArgumentParser(description="Antimatter W7900 云端调度工具")
    sub = parser.add_subparsers(dest="action", required=True)

    p_probe = sub.add_parser("probe", help="探查云端 W7900 软硬件环境")
    p_probe.add_argument("--out", type=str, default=None, help="将探查结果保存为 JSON 文件")

    p_exec = sub.add_parser("exec", help="在云端执行命令")
    p_exec.add_argument("cmd", type=str, help="要执行的 Shell 命令")
    p_exec.add_argument("--timeout", type=int, default=300)

    p_push = sub.add_parser("push", help="上传本地文件到云端")
    p_push.add_argument("local_path", type=str)
    p_push.add_argument("remote_path", type=str)

    p_pull = sub.add_parser("pull", help="从云端拉回文件到本地")
    p_pull.add_argument("remote_path", type=str)
    p_pull.add_argument("local_path", type=str)

    args = parser.parse_args()
    client = W7900GatewayClient()

    if args.action == "probe":
        data = client.probe_environment()
        text = json.dumps(data, ensure_ascii=False, indent=2)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text, encoding="utf-8")
            print(f"[OK] 环境指纹已保存至 {out_path}")
        print(text)
    elif args.action == "exec":
        res = client.exec_cmd(args.cmd, timeout=args.timeout)
        if res.get("stdout"):
            print(res["stdout"])
        if res.get("stderr"):
            print(res["stderr"], file=sys.stderr)
        rc = res.get("returncode", res.get("exit_code", 0))
        if isinstance(rc, int) and rc != 0:
            sys.exit(rc)
    elif args.action == "push":
        res = client.upload_file(Path(args.local_path), args.remote_path)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.action == "pull":
        saved = client.pull_file(args.remote_path, Path(args.local_path))
        print(f"[OK] 已拉回 {args.remote_path} -> {saved} ({saved.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
