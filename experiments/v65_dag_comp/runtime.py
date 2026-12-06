"""GPU-Native OS v6.5 Runtime (`GNO-DAG-COMP`)."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Optional

_DIR = os.path.dirname(os.path.abspath(__file__))

SCHED_SEQ_REF = 0
SCHED_OPT_SPEC = 1
SCHED_DAG_WAVE = 2

STATE_WORDS = 4096
MASK64 = (1 << 64) - 1


def _mix64(z: int) -> int:
    z &= MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def _root_word(seed: int, w: int) -> int:
    return _mix64((seed ^ ((w * 0x9E3779B97F4A7C15) & MASK64)) & MASK64)


class GnoV65TaskC(ctypes.Structure):
    _fields_ = [
        ("task_id", ctypes.c_uint32),
        ("num_deps", ctypes.c_uint32),
        ("deps", ctypes.c_uint32 * 4),
        ("target_word", ctypes.c_uint32),
        ("work_iters", ctypes.c_uint32),
        ("coeff", ctypes.c_uint64),
    ]


class GnoV65ConfigC(ctypes.Structure):
    _fields_ = [
        ("sched_mode", ctypes.c_uint32),
        ("workers", ctypes.c_uint32),
        ("wave_chunk", ctypes.c_uint32),
        ("enable_compress", ctypes.c_uint32),
    ]


class GnoV65DagResultC(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("sched_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("compress_us", ctypes.c_double),
        ("decompress_us", ctypes.c_double),
        ("m_tasks_per_sec", ctypes.c_double),
        ("recompute_rate_pct", ctypes.c_double),
        ("compression_ratio", ctypes.c_double),
        ("tasks_executed", ctypes.c_uint32),
        ("recomputations", ctypes.c_uint32),
        ("atomic_retries", ctypes.c_uint32),
        ("wavefronts", ctypes.c_uint32),
        ("roundtrip_ok", ctypes.c_uint32),
        ("raw_ckpt_bytes", ctypes.c_uint64),
        ("compressed_ckpt_bytes", ctypes.c_uint64),
        ("state_xor_64", ctypes.c_uint64),
        ("task_out_xor_64", ctypes.c_uint64),
    ]


DEFAULT_V65_CFG: Dict[str, int] = {
    "sched_mode": SCHED_DAG_WAVE,
    "workers": 2,
    "wave_chunk": 16,
    "enable_compress": 1,
}


def eval_dag_python_oracle(tasks: List[Dict[str, Any]], seed: int = 2901) -> Dict[str, Any]:
    state = [_root_word(seed, w) for w in range(STATE_WORDS)]
    task_out = [0] * len(tasks)
    for t in tasks:
        tid = t["task_id"]
        acc = (_root_word(seed, t["target_word"]) ^ t["coeff"]) & MASK64
        for dep in t["deps"]:
            acc = _mix64((acc + task_out[dep]) & MASK64)
        for _ in range(t["work_iters"]):
            acc = ((acc * 6364136223846793005) + 1442695040888963407) & MASK64
        task_out[tid] = acc
        state[t["target_word"]] = acc

    sx = 0
    for w, v in enumerate(state):
        sx ^= _mix64(((w << 32) ^ v) & MASK64)
    tx = 0
    for i, v in enumerate(task_out):
        tx ^= _mix64(((i << 32) ^ v) & MASK64)
    return {"state_xor_64": sx, "task_out_xor_64": tx}


class GnoV65NativeKernel:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix=".gno_v65_build_", dir=_DIR if os.access(_DIR, os.W_OK) else None)
        self._so_path = os.path.join(self._tmpdir, "libgno_v65.so")
        src = os.path.join(_DIR, "v65_kernel.c")
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-pthread", src, "-o", self._so_path],
            check=True,
        )
        self._lib = ctypes.CDLL(self._so_path)
        self._lib.gno_v65_run_dag_bench.argtypes = [
            ctypes.POINTER(GnoV65TaskC), ctypes.c_uint32, ctypes.c_uint64,
            ctypes.POINTER(GnoV65ConfigC), ctypes.POINTER(GnoV65DagResultC),
        ]
        self._lib.gno_v65_run_dag_bench.restype = ctypes.c_int
        atexit.register(self.close)

    def close(self) -> None:
        if os.path.exists(self._so_path):
            try: os.remove(self._so_path)
            except OSError: pass
        if os.path.isdir(self._tmpdir):
            try: os.rmdir(self._tmpdir)
            except OSError: pass

    def run_dag(
        self,
        tasks: List[Dict[str, Any]],
        seed: int = 2901,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_V65_CFG)
        if config: c.update(config)
        arr = (GnoV65TaskC * len(tasks))()
        for i, t in enumerate(tasks):
            deps_arr = (ctypes.c_uint32 * 4)(0, 0, 0, 0)
            for j, d in enumerate(t["deps"][:4]):
                deps_arr[j] = int(d)
            arr[i] = GnoV65TaskC(
                task_id=int(t["task_id"]),
                num_deps=len(t["deps"]),
                deps=deps_arr,
                target_word=int(t["target_word"]),
                work_iters=int(t["work_iters"]),
                coeff=int(t["coeff"]) & MASK64,
            )
        cfg = GnoV65ConfigC(
            sched_mode=int(c["sched_mode"]),
            workers=int(c["workers"]),
            wave_chunk=int(c["wave_chunk"]),
            enable_compress=int(c["enable_compress"]),
        )
        out = GnoV65DagResultC()
        rc = self._lib.gno_v65_run_dag_bench(arr, len(tasks), seed, ctypes.byref(cfg), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"gno_v65_run_dag_bench failed: rc={rc}")
        return {
            "elapsed_us": float(out.elapsed_us),
            "sched_us": float(out.sched_us),
            "exec_us": float(out.exec_us),
            "compress_us": float(out.compress_us),
            "decompress_us": float(out.decompress_us),
            "m_tasks_per_sec": float(out.m_tasks_per_sec),
            "recompute_rate_pct": float(out.recompute_rate_pct),
            "compression_ratio": float(out.compression_ratio),
            "tasks_executed": int(out.tasks_executed),
            "recomputations": int(out.recomputations),
            "atomic_retries": int(out.atomic_retries),
            "wavefronts": int(out.wavefronts),
            "roundtrip_ok": int(out.roundtrip_ok),
            "raw_ckpt_bytes": int(out.raw_ckpt_bytes),
            "compressed_ckpt_bytes": int(out.compressed_ckpt_bytes),
            "state_xor_64": int(out.state_xor_64),
            "task_out_xor_64": int(out.task_out_xor_64),
        }


_V65_CUDA_SOURCE = r'''// GPU-Native OS v6.5 (`GNO-DAG-COMP`): SM70+/SM90+ Conflict-Free DAG Wavefront Megakernel
// NOTE: `physical_gpu_ready = false` in CPU-only sandbox; emitted for physical GPU ncu profiling only.
#include <stdint.h>

struct DagTaskDev {
    uint32_t task_id;
    uint32_t num_deps;
    uint32_t deps[4];
    uint32_t target_word;
    uint32_t work_iters;
    uint64_t coeff;
};

__device__ __forceinline__ uint64_t gno_v65_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__global__ void gno_v65_dag_wavefront_kernel(
    const DagTaskDev* __restrict__ tasks,
    const uint32_t*   __restrict__ wave_ids,
    uint32_t wave_len,
    uint64_t* __restrict__ task_out,
    uint64_t* __restrict__ state
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= wave_len) return;
    uint32_t tid = wave_ids[idx];
    DagTaskDev t = tasks[tid];
    uint64_t acc = state[t.target_word] ^ t.coeff;
    for (uint32_t d = 0u; d < t.num_deps; d++) acc = gno_v65_mix64(acc + task_out[t.deps[d]]);
    for (uint32_t k = 0u; k < t.work_iters; k++) acc = acc * 6364136223846793005ULL + 1442695040888963407ULL;
    task_out[tid] = acc;
    state[t.target_word] = acc;
}
'''


def emit_v65_cuda_megakernel(out_path: Optional[str] = None) -> str:
    path = out_path or os.path.join(_DIR, "gno_v65_dag_wave_megakernel.cu")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_V65_CUDA_SOURCE)
    return hashlib.sha256(_V65_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
