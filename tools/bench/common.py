"""Shared paths, manifest loading, machine fingerprinting, and immutable run storage.

Strictly OSI open-source dependencies (Python stdlib + bromidelab contracts/version).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime as dt
import json
import os
from pathlib import Path
import platform
import re
try:
    import resource as _posix_resource
except ImportError:  # Windows
    _posix_resource = None  # type: ignore[assignment]
import shutil
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_TOOLS_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BENCH_TOOLS_DIR / "corpus_manifest.json"
BENCH_DATA_DIR = REPO_ROOT / ".bench"
RUNS_DIR = BENCH_DATA_DIR / "runs"
CORPUS_DIR = BENCH_DATA_DIR / "corpus"
HISTORY_DIR = REPO_ROOT / "benchmarks" / "history"
DASHBOARD_DEFAULT_OUT = REPO_ROOT / "benchmarks" / "index.html"

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_WARN = 2


@dataclass(frozen=True)
class CorpusEntry:
    id: str
    tier: str
    filename: str
    brand: str
    model: str
    format: str
    kind: str
    mp: float
    size_mb: float
    license: str
    source: str
    url: str
    sha256: str | None
    stratum: str
    expect_gpu_demosaic: bool
    notes: str = ""
    is_live_default: bool = False

    def local_path(self, corpus_root: Path = CORPUS_DIR) -> Path:
        return corpus_root / self.tier / self.filename


def load_corpus_manifest(
    tier: str = "core",
    corpus_root: Path = CORPUS_DIR,
    *,
    require_present: bool = False,
) -> list[CorpusEntry]:
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries: list[CorpusEntry] = []
    for item in raw["files"]:
        if tier != "all" and item["tier"] != tier:
            continue
        entry = CorpusEntry(
            id=item["id"],
            tier=item["tier"],
            filename=item["filename"],
            brand=item["brand"],
            model=item["model"],
            format=item["format"],
            kind=item["kind"],
            mp=float(item["mp"]),
            size_mb=float(item["size_mb"]),
            license=item["license"],
            source=item["source"],
            url=item["url"],
            sha256=item.get("sha256"),
            stratum=item["stratum"],
            expect_gpu_demosaic=bool(item.get("expect_gpu_demosaic", False)),
            notes=str(item.get("notes", "")),
            is_live_default=bool(item.get("is_live_default", False)),
        )
        if require_present and not entry.local_path(corpus_root).is_file():
            continue
        entries.append(entry)
    return entries


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        out = subprocess.check_output(
            cmd, stderr=subprocess.DEVNULL, text=True, timeout=timeout, cwd=REPO_ROOT
        )
        return out.strip()
    except Exception:
        return ""


def get_app_version() -> str:
    version_file = REPO_ROOT / "VERSION"
    if version_file.is_file():
        return version_file.read_text(encoding="utf-8").strip()
    try:
        from bromidelab.version import APP_VERSION

        return str(APP_VERSION)
    except Exception:
        return "unknown"


def get_git_info() -> dict[str, Any]:
    sha = _run_cmd(["git", "rev-parse", "--short", "HEAD"]) or "unknown"
    branch = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]) or "unknown"
    dirty_out = _run_cmd(["git", "status", "--porcelain", "--untracked-files=no"])
    return {
        "sha": sha,
        "branch": branch,
        "dirty": bool(dirty_out),
    }


def _detect_disk_total_gb() -> float:
    if sys.platform == "darwin":
        info = _run_cmd(["diskutil", "info", "/"])
        m = re.search(r"Disk Size:\s+[\d.]+\s+\w+\s+\((\d+)\s+Bytes\)", info)
        if m:
            return round(int(m.group(1)) / 1e9, 0)
    try:
        total = shutil.disk_usage(REPO_ROOT).total
        return round(total / 1e9, 0)
    except Exception:
        return 0.0


def _detect_ram_gb() -> float:
    if sys.platform == "darwin":
        raw = _run_cmd(["sysctl", "-n", "hw.memsize"])
        if raw.isdigit():
            return round(int(raw) / (1024 ** 3), 1)
    elif sys.platform == "win32":
        raw = _run_cmd(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"]
        )
        if raw.isdigit():
            return round(int(raw) / (1024 ** 3), 1)
    else:
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 ** 2), 1)
        except Exception:
            pass
    return 0.0


def _detect_model_and_cpu() -> tuple[str, str]:
    cpu = platform.processor() or platform.machine()
    model = ""
    if sys.platform == "darwin":
        brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            cpu = brand
        sp = _run_cmd(["system_profiler", "SPHardwareDataType"], timeout=8.0)
        m_name = re.search(r"Model Name:\s*(.+)", sp)
        m_chip = re.search(r"Chip:\s*(.+)", sp)
        if m_name:
            model = m_name.group(1).strip()
        if m_chip:
            cpu = m_chip.group(1).strip()
    elif sys.platform == "win32":
        c_out = _run_cmd(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"]
        )
        if c_out:
            cpu = c_out
        m_out = _run_cmd(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).Model"]
        )
        if m_out:
            model = m_out
    else:
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if "model name" in line.lower():
                        cpu = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass
    return model, cpu


def _detect_gpu_adapter() -> str:
    try:
        import wgpu

        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if adapter is None:
            return "unavailable"
        info = adapter.info
        if isinstance(info, dict):
            dev = info.get("device") or info.get("description") or info.get("vendor") or ""
            be = info.get("backend_type") or ""
            return f"{dev} ({be})".strip() if be else str(dev)
        return str(info)
    except Exception:
        return "unknown"


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return s[:48] or "machine"


def collect_machine_info(
    *,
    machine_label_override: str = "",
    probe_gpu: bool = True,
) -> dict[str, Any]:
    model, cpu = _detect_model_and_cpu()
    ram_gb = _detect_ram_gb()
    ssd_gb = _detect_disk_total_gb()
    gpu = _detect_gpu_adapter() if probe_gpu else "not_probed"
    os_name = platform.system()
    os_ver = platform.mac_ver()[0] if sys.platform == "darwin" else platform.release()
    ram_disp = f"{int(round(ram_gb))}GB" if ram_gb else "?GB"
    ssd_disp = f"{int(round(ssd_gb))}GB" if ssd_gb else "?GB"
    auto_parts = [p for p in [model, cpu] if p]
    auto_name = " ".join(auto_parts) if auto_parts else f"{os_name} {platform.machine()}"
    label = machine_label_override.strip() or f"{auto_name} · {ram_disp} RAM · {ssd_disp} SSD"
    return {
        "label": label,
        "slug": slugify(f"{auto_name}-{ram_disp}"),
        "model": model or auto_name,
        "cpu": cpu,
        "cpu_cores": os.cpu_count() or 1,
        "arch": platform.machine(),
        "os": f"{os_name} {os_ver}".strip(),
        "ram_gb": ram_gb,
        "disk_total_gb": ssd_gb,
        "gpu_adapter": gpu,
        "python": platform.python_version(),
    }


def rss_mb() -> float:
    if _posix_resource is None:
        return 0.0
    raw = _posix_resource.getrusage(_posix_resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(float(raw) / divisor, 1)


def make_run_dir(
    *,
    version: str | None = None,
    run_id: str | None = None,
    runs_root: Path = RUNS_DIR,
) -> tuple[Path, str, str]:
    ver = slugify(version or get_app_version())
    git = get_git_info()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rid = run_id or f"{stamp}_{git['sha']}"
    out_dir = runs_root / ver / rid
    suffix = 1
    while out_dir.exists() and run_id is None:
        rid = f"{stamp}_{git['sha']}_{suffix}"
        out_dir = runs_root / ver / rid
        suffix += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir, ver, rid


def write_json_atomic(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_run_meta(run_dir: Path) -> dict[str, Any]:
    meta_path = run_dir / "meta.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def init_run_meta(
    run_dir: Path,
    *,
    run_id: str,
    version: str,
    tier: str,
    machine_label: str = "",
    notes: str = "",
) -> dict[str, Any]:
    meta_path = run_dir / "meta.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    meta = {
        "schema_version": 1,
        "run_id": run_id,
        "version": version,
        "tier": tier,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git": get_git_info(),
        "machine": collect_machine_info(machine_label_override=machine_label),
        "notes": notes,
        "promoted": False,
    }
    write_json_atomic(meta_path, meta)
    return meta


def list_all_runs(
    *,
    runs_root: Path = RUNS_DIR,
    history_root: Path = HISTORY_DIR,
) -> list[dict[str, Any]]:
    """Return all promoted history snapshots + local intermediate runs (newest first)."""
    out: list[dict[str, Any]] = []
    if history_root.is_dir():
        for snap in sorted(history_root.rglob("*.json"), reverse=True):
            try:
                data = json.loads(snap.read_text(encoding="utf-8"))
                data["_source"] = "history"
                data["_path"] = str(snap)
                out.append(data)
            except Exception:
                pass
    if runs_root.is_dir():
        for meta_path in sorted(runs_root.glob("*/*/meta.json"), reverse=True):
            run_dir = meta_path.parent
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                out.append(
                    {
                        "meta": meta,
                        "_source": "local_run",
                        "_dir": str(run_dir),
                        "_path": str(meta_path),
                    }
                )
            except Exception:
                pass
    return out
