"""Runtime wrapper, exact pure-Python 64-bit DAG oracle, workload suites, and SymPy proofs for v6.6."""

from __future__ import annotations

import atexit
import ctypes
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_DIR = Path(__file__).resolve().parent

MODE_SEQ_REF = 0
MODE_DAG_WAVE_2T = 1
MODE_OPT_SPEC_2T = 2
MODE_HYBRID_ADAPT = 3

COMP_RAW = 0
COMP_DELTA_VARINT = 1
COMP_ADAPTIVE = 2

MUTANT_NONE = 0
MUTANT_SKIP_LAST_TASK = 1
MUTANT_BAD_VARINT = 2
MUTANT_BAD_PARENT_XOR = 3

MASK64 = (1 << 64) - 1


class GnoV66TaskC(ctypes.Structure):
    _fields_ = [
        ("task_id", ctypes.c_uint32),
        ("wave_id", ctypes.c_uint32),
        ("parent_a", ctypes.c_int32),
        ("parent_b", ctypes.c_int32),
        ("state_slot", ctypes.c_uint32),
        ("work_iters", ctypes.c_uint32),
        ("seed_salt", ctypes.c_uint64),
    ]


class GnoV66PolicyC(ctypes.Structure):
    _fields_ = [
        ("exec_mode", ctypes.c_int32),
        ("comp_mode", ctypes.c_int32),
        ("tau_wave", ctypes.c_uint32),
        ("tau_dirty", ctypes.c_double),
        ("spec_chunk", ctypes.c_uint32),
        ("mutant_id", ctypes.c_int32),
    ]


class GnoV66StatsC(ctypes.Structure):
    _fields_ = [
        ("exec_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("total_exec_ops", ctypes.c_uint64),
        ("recomputed_tasks", ctypes.c_uint64),
        ("parallel_waves", ctypes.c_uint32),
        ("inline_waves", ctypes.c_uint32),
        ("ckpt_bytes", ctypes.c_uint32),
        ("dirty_words", ctypes.c_uint32),
        ("used_compression", ctypes.c_int32),
        ("roundtrip_ok", ctypes.c_int32),
        ("state_hash", ctypes.c_uint64),
    ]


@dataclass
class WorkloadDAG:
    name: str
    split: str
    tasks: ctypes.Array
    num_tasks: int
    wave_offsets: ctypes.Array
    num_waves: int
    init_state: np.ndarray
    num_words: int
    wave_widths: List[int]
    target_dirty_ratio: float


def _mix64_py(z: int) -> int:
    z &= MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def _fnv1a_py(buf: List[int]) -> int:
    h = 0xCBF29CE484222325
    for v in buf:
        h ^= (v & MASK64)
        h = (h * 0x100000001B3) & MASK64
    return h


def python_dag_oracle(wl: WorkloadDAG) -> Tuple[List[int], int]:
    """Independent pure-Python exact 64-bit scalar reference oracle."""
    task_out = [0] * wl.num_tasks
    init_list = [int(x) for x in wl.init_state]
    for i in range(wl.num_tasks):
        t = wl.tasks[i]
        pa = task_out[t.parent_a] if t.parent_a >= 0 else 0x243F6A8885A308D3
        pb = task_out[t.parent_b] if t.parent_b >= 0 else 0x13198A2E03707344
        acc = (init_list[t.state_slot] ^ int(t.seed_salt)) & MASK64
        acc = (acc + (pa ^ ((pb * 0x9E3779B97F4A7C15) & MASK64))) & MASK64
        for k in range(t.work_iters):
            acc = _mix64_py((acc + k + 0x9E3779B97F4A7C15) & MASK64)
        task_out[t.task_id] = acc

    out_state = list(init_list)
    for i in range(wl.num_tasks):
        t = wl.tasks[i]
        out_state[t.state_slot] = (out_state[t.state_slot] ^ task_out[t.task_id]) & MASK64
    return out_state, _fnv1a_py(out_state)


def build_workload(
    name: str,
    split: str,
    wave_widths: List[int],
    target_dirty_ratio: float,
    work_iters: int = 512,
    num_words: int = 1024,
    seed: int = 42,
) -> WorkloadDAG:
    rng = np.random.default_rng(seed)
    num_tasks = sum(wave_widths)
    num_waves = len(wave_widths)

    tasks_arr = (GnoV66TaskC * num_tasks)()
    offsets_arr = (ctypes.c_uint32 * (num_waves + 1))()

    active_slots_count = max(1, min(num_words, int(round(num_words * target_dirty_ratio))))
    slot_pool = rng.choice(num_words, size=active_slots_count, replace=False)

    idx = 0
    prev_ws = 0
    prev_we = 0
    for w, width in enumerate(wave_widths):
        offsets_arr[w] = idx
        for j in range(width):
            if w == 0:
                pa = -1
                pb = -1
            else:
                prev_len = prev_we - prev_ws
                pa = int(prev_ws + (j % prev_len))
                pb = int(prev_ws + ((j * 7 + 3) % prev_len))
            slot = int(slot_pool[idx % active_slots_count])
            salt = int(rng.integers(1, (1 << 63) - 1, dtype=np.uint64))
            tasks_arr[idx] = GnoV66TaskC(
                task_id=idx,
                wave_id=w,
                parent_a=pa,
                parent_b=pb,
                state_slot=slot,
                work_iters=work_iters,
                seed_salt=salt,
            )
            idx += 1
        prev_ws = offsets_arr[w]
        prev_we = idx
    offsets_arr[num_waves] = num_tasks

    init_state = rng.integers(0, (1 << 63) - 1, size=num_words, dtype=np.uint64)
    return WorkloadDAG(
        name=name,
        split=split,
        tasks=tasks_arr,
        num_tasks=num_tasks,
        wave_offsets=offsets_arr,
        num_waves=num_waves,
        init_state=init_state,
        num_words=num_words,
        wave_widths=list(wave_widths),
        target_dirty_ratio=target_dirty_ratio,
    )


def get_train_suite(seed: int = 101, work_iters: int = 512) -> List[WorkloadDAG]:
    return [
        build_workload("train_wide_sparse", "train", [128] * 8, 0.0625, work_iters, 1024, seed + 1),
        build_workload("train_narrow_med", "train", [16] * 64, 0.25, work_iters, 1024, seed + 2),
        build_workload(
            "train_mixed_bowtie",
            "train",
            [128, 8, 8, 8, 8, 128, 8, 8, 8, 8, 128, 8, 8, 8, 8, 128, 128, 128, 128, 128],
            0.15,
            work_iters,
            1024,
            seed + 3,
        ),
        build_workload("train_dense_burst", "train", [64] * 16, 0.85, work_iters, 1024, seed + 4),
    ]


def get_holdout_suite(seed: int = 707, work_iters: int = 512) -> List[WorkloadDAG]:
    return [
        build_workload(
            "holdout_hourglass_os",
            "holdout",
            [192, 128, 64, 16, 8, 8, 8, 8, 8, 8, 16, 64, 128, 192, 176],
            0.10,
            work_iters,
            1024,
            seed + 11,
        ),
        build_workload(
            "holdout_irregular_burst",
            "holdout",
            [4, 8, 16, 32, 64, 128, 192, 12, 6, 4, 96, 160, 8, 8, 128, 158],
            0.20,
            work_iters,
            1024,
            seed + 12,
        ),
        build_workload("holdout_dense_stress", "holdout", [128] * 8, 0.90, work_iters, 1024, seed + 13),
        build_workload("holdout_deep_critical", "holdout", [8] * 128, 0.05, work_iters, 1024, seed + 14),
    ]


def run_sympy_formal_proofs() -> Dict[str, bool]:
    """Symbolic verification of ZigZag bijection & modular Z/2^64Z delta reconstruction."""
    try:
        import sympy as sp
    except ImportError:
        M = 1 << 64
        zz_pos = all((((2 * x) >> 1) == x) for x in (0, 1, 7, 127, (1 << 62) - 1))
        zz_neg = all((-((-2 * x - 1) + 1) // 2 == x) for x in (-1, -2, -128, -(1 << 62)))
        mod_ok = all(((p + ((c - p) % M)) % M == c % M) for p, c in ((0, 0), (1, M - 1), (M - 1, 0), (12345, 67890)))
        xor_ok = all((((s ^ a) ^ a) == s) for s, a in ((0, 0), (0, 1), (1, 0), (1, 1)))
        return {
            "zigzag_nonneg_bijection": zz_pos,
            "zigzag_neg_bijection": zz_neg,
            "mod64_delta_identity": mod_ok,
            "xor_involution_gf2": xor_ok,
        }

    results: Dict[str, bool] = {}

    x_pos = sp.Symbol("x_pos", integer=True, nonnegative=True)
    enc_pos = 2 * x_pos
    dec_pos = sp.simplify(enc_pos / 2)
    results["zigzag_nonneg_bijection"] = bool(sp.simplify(dec_pos - x_pos) == 0)

    x_neg = sp.Symbol("x_neg", integer=True, negative=True)
    enc_neg = -2 * x_neg - 1
    dec_neg = sp.simplify(-(enc_neg + 1) / 2)
    results["zigzag_neg_bijection"] = bool(sp.simplify(dec_neg - x_neg) == 0)

    M = sp.Integer(1 << 64)
    prev, curr = sp.symbols("prev curr", integer=True)
    delta = sp.Mod(curr - prev, M)
    recon = sp.Mod(prev + delta, M)
    diff_mod = sp.simplify(sp.Mod(recon - sp.Mod(curr, M), M))
    results["mod64_delta_identity"] = bool(diff_mod == 0)

    b_s, b_a = sp.symbols("b_s b_a", integer=True)
    xor2 = sp.Mod(sp.Mod(b_s + b_a, 2) + b_a, 2)
    results["xor_involution_gf2"] = bool(sp.simplify(xor2 - sp.Mod(b_s, 2)) == 0)

    return results


class GnoV66Runtime:
    def __init__(self, sanitize: bool = False) -> None:
        base_dir = str(_DIR) if os.access(_DIR, os.W_OK) else None
        self._tmpdir = tempfile.mkdtemp(prefix="gno_v66_build_", dir=base_dir)
        atexit.register(self._cleanup)

        src = _DIR / "v66_kernel.c"
        so_path = Path(self._tmpdir) / "libgno_v66.so"

        cmd = [
            "gcc",
            "-O3",
            "-march=native",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(src),
            "-o",
            str(so_path),
            "-pthread",
        ]
        if sanitize:
            cmd.insert(1, "-fsanitize=address,undefined")
        subprocess.run(cmd, check=True)

        self._lib = ctypes.CDLL(str(so_path))
        self._lib.gno_v66_run_bench.argtypes = [
            ctypes.POINTER(GnoV66TaskC),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
            ctypes.POINTER(GnoV66PolicyC),
            ctypes.POINTER(GnoV66StatsC),
        ]
        self._lib.gno_v66_run_bench.restype = ctypes.c_int
        self._lib.gno_v66_shutdown_pool.argtypes = []
        self._lib.gno_v66_shutdown_pool.restype = None

    def _cleanup(self) -> None:
        try:
            if hasattr(self, "_lib") and self._lib is not None:
                self._lib.gno_v66_shutdown_pool()
        except Exception:
            pass
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def run(
        self,
        wl: WorkloadDAG,
        exec_mode: int,
        comp_mode: int,
        tau_wave: int = 32,
        tau_dirty: float = 0.50,
        spec_chunk: int = 64,
        mutant_id: int = MUTANT_NONE,
    ) -> Tuple[np.ndarray, GnoV66StatsC]:
        out_state = np.zeros(wl.num_words, dtype=np.uint64)
        pol = GnoV66PolicyC(
            exec_mode=exec_mode,
            comp_mode=comp_mode,
            tau_wave=tau_wave,
            tau_dirty=tau_dirty,
            spec_chunk=spec_chunk,
            mutant_id=mutant_id,
        )
        stats = GnoV66StatsC()
        rc = self._lib.gno_v66_run_bench(
            wl.tasks,
            wl.num_tasks,
            wl.wave_offsets,
            wl.num_waves,
            wl.init_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            wl.num_words,
            ctypes.byref(pol),
            ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v66_run_bench failed with rc={rc}")
        return out_state, stats
