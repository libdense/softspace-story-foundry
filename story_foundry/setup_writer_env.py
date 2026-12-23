#!/usr/bin/env python3
"""setup_writer_env.py — Hardware Profiler & Upstream Model Downloader for Story Writers (8 GB GPU / 32 GB RAM / NVMe).

Pure Python 3 standard library only for hardware profiling and --dry-run.
Requires `huggingface_hub` (`hf` / `huggingface-cli`) for actual upstream weight downloads.
Zero `assert` statements (`python3 -B -O` clean). Zero hardcoded host paths.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

MODELS: dict[str, dict[str, Any]] = {
    "qwen4-35b-a3b": {
        "hf_repo": "Qwen/Qwen4-35B-A3B",
        "role": "Stage 2 Prose Author & B=4 Multi-Branch Drafter (56.88 MiB 1T KV, 2.08 GiB io_uring RAM, 70.95 tok/s B=4)",
        "disk_gb": 72,
        "vram_gb": 6.4,
        "ram_gb_iouring": 2.1,
    },
    "deepseek-v4.1-flash": {
        "hf_repo": "deepseek-ai/DeepSeek-V4.1-Flash",
        "role": "Stage 1 & 3 Plot Architect & 128K Continuity/Line Editor (1.66 GB VRAM, 2.66 GB RAM, 18,375 tok/s prefill)",
        "disk_gb": 220,
        "vram_gb": 1.7,
        "ram_gb_iouring": 2.7,
    },
}


def detect_hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "gpu_name": "none",
        "vram_mib": 0,
        "ram_gib": 0.0,
        "cpu_cores": os.cpu_count() or 1,
        "nvcc": bool(shutil.which("nvcc")),
        "gcc": bool(shutil.which("gcc")),
        "lean": bool(shutil.which("lean")),
    }
    if shutil.which("nvidia-smi"):
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        if p.returncode == 0 and p.stdout.strip():
            parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 2:
                info["gpu_name"] = parts[0]
                try:
                    info["vram_mib"] = int(float(parts[1]))
                except ValueError:
                    pass
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemTotal:"):
                kb = int(ln.split()[1])
                info["ram_gib"] = round(kb / (1024.0 * 1024.0), 1)
                break
    except OSError:
        pass
    info["recommended_mode"] = (
        "io_uring_nvme_streaming_8gb_gpu"
        if info["ram_gib"] < 40.0
        else "pinned_ram_or_iouring_8gb_gpu"
    )
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Profile writer workstation & download upstream HF weights.")
    ap.add_argument("--detect-hw", action="store_true", help="Print hardware profile and recommended mode")
    ap.add_argument("--model", choices=list(MODELS.keys()) + ["both"], default="", help="Model to fetch")
    ap.add_argument("--models-dir", default="./models", help="Local NVMe directory for downloaded weights")
    ap.add_argument("--dry-run", action="store_true", help="Preview commands without downloading")
    args = ap.parse_args()

    hw = detect_hardware()
    if args.detect_hw or not args.model:
        print(json.dumps({"hardware": hw, "supported_models": MODELS}, indent=2))
        return 0

    targets = list(MODELS.keys()) if args.model == "both" else [args.model]
    cli = shutil.which("hf") or shutil.which("huggingface-cli")
    base = Path(args.models_dir).expanduser().resolve()
    plan: list[dict[str, Any]] = []
    for m in targets:
        meta = MODELS[m]
        dst = base / m
        if cli and Path(cli).name == "hf":
            cmd = [cli, "download", meta["hf_repo"], "--local-dir", str(dst)]
        else:
            cmd = [cli or "huggingface-cli", "download", meta["hf_repo"], "--local-dir", str(dst)]
        plan.append({"model": m, "hf_repo": meta["hf_repo"], "target_dir": str(dst), "cmd": cmd})

    print(json.dumps({"hardware": hw, "dry_run": args.dry_run, "plan": plan}, indent=2))
    if args.dry_run:
        return 0
    if not cli:
        print("Error: install huggingface_hub (`pip install -U huggingface_hub`).", file=sys.stderr)
        return 1
    for item in plan:
        Path(item["target_dir"]).mkdir(parents=True, exist_ok=True)
        rc = subprocess.run(item["cmd"]).returncode
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
