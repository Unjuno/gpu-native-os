"""GPU-Native OS v8.0 (`GNO-V8-RELEASE-HARNESS`)
Unified Hardware Honesty Probe, Physical GPU Auto-Compile/Run Harness (when GPU is present),
and Cross-Version Artifact Integrity Manifest for v6.1 -> v7.9.
"""
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
from typing import Any, Dict, List

DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(DIR, "..", ".."))

VERSIONS = [f"v{i}" for i in range(61, 80)]

GPU_AND_FORMAL_ARTIFACTS = [
    ("v65_cuda_xactor_ipc", "experiments/v65/gno_v65_xactor_ipc.cu", "cuda"),
    ("v70_smtlib2_obligations", "experiments/v70/gno_v70_obligations.smt2", "smtlib2"),
    ("v72_cuda_bsr8", "experiments/v72/gno_v72_bsr8_kernel.cu", "cuda"),
    ("v72_wgsl_bsr8", "experiments/v72/gno_v72_bsr8_kernel.wgsl", "wgsl"),
    ("v79_cuda_prefix_compact", "experiments/v79/gno_v79_prefix_compact.cu", "cuda"),
    ("v79_wgsl_prefix_compact", "experiments/v79/gno_v79_prefix_compact.wgsl", "wgsl"),
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_hardware() -> Dict[str, Any]:
    """Strictly probe actual host hardware & toolchains; never fabricate GPU availability."""
    has_nvidia_smi = shutil.which("nvidia-smi") is not None
    has_nvcc = shutil.which("nvcc") is not None
    gpu_name = None
    physical_gpu_ready = False

    if has_nvidia_smi:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            gpu_name = res.stdout.strip().splitlines()[0].strip()
            physical_gpu_ready = has_nvcc

    avx512 = False
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            cpuinfo = f.read()
        avx512 = ("avx512f" in cpuinfo) and ("avx512dq" in cpuinfo)

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "avx512dq": avx512,
        "gcc": shutil.which("gcc") is not None,
        "nvcc": has_nvcc,
        "nvidia_smi": has_nvidia_smi,
        "gpu_name": gpu_name,
        "physical_gpu_ready": physical_gpu_ready,
        "z3": shutil.which("z3") is not None,
        "cvc5": shutil.which("cvc5") is not None,
        "lean": shutil.which("lean") is not None,
    }


def build_manifest() -> Dict[str, Any]:
    hw = probe_hardware()
    version_rows: List[Dict[str, Any]] = []
    artifact_rows: List[Dict[str, Any]] = []

    for ver in VERSIONS:
        vdir = os.path.join(REPO_ROOT, "experiments", ver)
        test_file = os.path.join(REPO_ROOT, "tests", f"test_{ver}.py")
        exists = os.path.isdir(vdir)
        files = sorted(os.listdir(vdir)) if exists else []
        c_files = [f for f in files if f.endswith(".c")]
        cu_files = [f for f in files if f.endswith(".cu")]
        wgsl_files = [f for f in files if f.endswith(".wgsl")]
        csv_files = [f for f in files if f.endswith(".csv")]
        smt_files = [f for f in files if f.endswith(".smt2")]
        has_readme = "README.md" in files
        has_test = os.path.exists(test_file)
        version_rows.append({
            "version": ver,
            "has_dir": int(exists),
            "has_readme": int(has_readme),
            "has_unit_test": int(has_test),
            "c_kernels": len(c_files),
            "cuda_kernels": len(cu_files),
            "wgsl_shaders": len(wgsl_files),
            "smt2_files": len(smt_files),
            "csv_logs": len(csv_files),
        })

    for name, rel_path, kind in GPU_AND_FORMAL_ARTIFACTS:
        full_path = os.path.join(REPO_ROOT, rel_path)
        present = os.path.exists(full_path)
        sha = sha256_file(full_path)[:12] if present else "MISSING"
        gpu_compiled = False
        if present and kind == "cuda" and hw["physical_gpu_ready"]:
            # Real nvcc syntax/PTX compilation check when physical GPU toolchain is present
            out_ptx = os.path.join(DIR, f"{name}.ptx")
            res = subprocess.run(["nvcc", "-ptx", full_path, "-o", out_ptx], capture_output=True, text=True)
            gpu_compiled = (res.returncode == 0)
        artifact_rows.append({
            "artifact": name,
            "kind": kind,
            "path": rel_path,
            "present": int(present),
            "sha256_12": sha,
            "nvcc_ptx_verified": int(gpu_compiled),
        })

    manifest = {
        "release": "v8.0-GNO-RELEASE-HARNESS",
        "hardware": hw,
        "versions_covered": len(version_rows),
        "versions": version_rows,
        "gpu_and_formal_artifacts": artifact_rows,
    }
    return manifest


def run_experiment() -> Dict[str, Any]:
    manifest = build_manifest()
    json_path = os.path.join(DIR, "manifest-v80.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    csv_path = os.path.join(DIR, "scorecard-v80.csv")
    rows = manifest["versions"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    hw = manifest["hardware"]
    print(
        f"GNO-V8-RELEASE-HARNESS v8.0 Summary | physical_gpu_ready={hw['physical_gpu_ready']} | "
        f"avx512dq={hw['avx512dq']} | versions={manifest['versions_covered']}/19 | "
        f"manifest-v80.json={sha256_file(json_path)[:12]} | scorecard-v80.csv={sha256_file(csv_path)[:12]}"
    )
    for a in manifest["gpu_and_formal_artifacts"]:
        print(
            f"  artifact {a['artifact']:24s} [{a['kind']:7s}] present={a['present']} "
            f"sha256={a['sha256_12']} nvcc_ptx={a['nvcc_ptx_verified']}"
        )
    return manifest


if __name__ == "__main__":
    run_experiment()
