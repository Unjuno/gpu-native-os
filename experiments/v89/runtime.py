"""Python ctypes runtime wrapper for v8.9 GNO-SCC-ADAPTIVE-DISPATCH-IR."""

from __future__ import annotations

import ctypes
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from experiments.v87.runtime import SegmentSpecV87, SEG_LINEAR_STATIC_T

THIS_DIR = Path(__file__).resolve().parent
C_SRC = THIS_DIR / "gno_v89_scc_adaptive.c"
C_HDR = THIS_DIR / "gno_v89_scc_adaptive.h"
SO_PATH = THIS_DIR / "libgno_v89_scc_adaptive.so"

MODE_DIRECT_DIV = 0
MODE_SIMT_PRED = 1
MODE_V87_CACHED = 2
MODE_V88_FULL = 3
MODE_V89_AMP_ONLY = 4
MODE_V89_GATE_ONLY = 5
MODE_V89_FULL = 6
MODE_SCC_DYADIC_ADAPT = 7
MODE_SCC_BUCKET_ADAPT = 8

MODE_NAMES = {
    MODE_DIRECT_DIV: "direct_div",
    MODE_SIMT_PRED: "simt_pred",
    MODE_V87_CACHED: "v87_cached",
    MODE_V88_FULL: "v88_full",
    MODE_V89_AMP_ONLY: "v89_amp_only",
    MODE_V89_GATE_ONLY: "v89_gate_only",
    MODE_V89_FULL: "v89_full",
    MODE_SCC_DYADIC_ADAPT: "scc_dyadic_adapt",
    MODE_SCC_BUCKET_ADAPT: "scc_bucket_adapt",
}


class GnoV89Instr(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class GnoV89Segment(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("instr_offset", ctypes.c_uint32),
        ("n_instr", ctypes.c_uint32),
        ("trip_offset", ctypes.c_uint32),
        ("trip_reg", ctypes.c_uint8),
        ("trip_shift", ctypes.c_uint8),
        ("pred_reg", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("trip_mask", ctypes.c_uint32),
        ("trip_bias", ctypes.c_uint32),
    ]


class GnoV89CostParams(ctypes.Structure):
    _fields_ = [
        ("w_simt_milli", ctypes.c_uint32),
        ("w_sq_milli", ctypes.c_uint32),
        ("w_apply_milli", ctypes.c_uint32),
        ("w_gather_milli", ctypes.c_uint32),
        ("max_bucket_u", ctypes.c_uint32),
        ("max_gather_amp_milli", ctypes.c_uint32),
    ]


class GnoV89BenchResult(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_epochs", ctypes.c_uint32),
        ("n_segments", ctypes.c_uint32),
        ("n_linear_execs", ctypes.c_uint32),
        ("n_tier_direct", ctypes.c_uint32),
        ("n_tier_simt", ctypes.c_uint32),
        ("n_tier_dyadic", ctypes.c_uint32),
        ("n_tier_bucket", ctypes.c_uint32),
        ("n_apply_fused", ctypes.c_uint32),
        ("n_apply_staged", ctypes.c_uint32),
        ("plan_cache_hits", ctypes.c_uint32),
        ("basis_cache_hits", ctypes.c_uint32),
        ("bucket_mat_hits", ctypes.c_uint32),
        ("bucket_cache_allocs", ctypes.c_uint32),
        ("basis_muls_executed", ctypes.c_uint32),
        ("bucket_muls_executed", ctypes.c_uint32),
        ("gather_amp_milli", ctypes.c_uint32),
        ("n_instr_total", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("active_dim", ctypes.c_uint32),
        ("n_sccs", ctypes.c_uint32),
        ("max_scc_dim", ctypes.c_uint32),
        ("t_max", ctypes.c_uint32),
        ("sum_eff_ops", ctypes.c_uint64),
        ("compile_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("g_eff_ops_per_sec", ctypes.c_double),
        ("state_xor_64", ctypes.c_uint64),
        ("avx512_active", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class CostPolicyV89:
    w_simt_milli: int = 160
    w_sq_milli: int = 600
    w_apply_milli: int = 200
    w_gather_milli: int = 200
    max_bucket_u: int = 48
    max_gather_amp_milli: int = 2500

    def to_c(self) -> GnoV89CostParams:
        return GnoV89CostParams(
            int(self.w_simt_milli),
            int(self.w_sq_milli),
            int(self.w_apply_milli),
            int(self.w_gather_milli),
            int(self.max_bucket_u),
            int(self.max_gather_amp_milli),
        )

    def as_tuple(self) -> Tuple[int, int, int, int, int, int]:
        return (
            self.w_simt_milli,
            self.w_sq_milli,
            self.w_apply_milli,
            self.w_gather_milli,
            self.max_bucket_u,
            self.max_gather_amp_milli,
        )


_LIB_CACHE: Optional[ctypes.CDLL] = None


def build_library(force: bool = False) -> Path:
    if force or not SO_PATH.exists() or C_SRC.stat().st_mtime > SO_PATH.stat().st_mtime or C_HDR.stat().st_mtime > SO_PATH.stat().st_mtime:
        cmd = [
            "gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", str(C_SRC), "-o", str(SO_PATH),
        ]
        subprocess.run(cmd, check=True)
    return SO_PATH


def load_library(force_rebuild: bool = False) -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None and not force_rebuild:
        return _LIB_CACHE
    so = build_library(force=force_rebuild)
    lib = ctypes.CDLL(str(so))
    lib.gno_v89_default_cost_params.argtypes = [ctypes.POINTER(GnoV89CostParams)]
    lib.gno_v89_default_cost_params.restype = None

    lib.gno_v89_run_multi_epoch.argtypes = [
        ctypes.POINTER(GnoV89Instr),
        ctypes.c_uint32,
        ctypes.POINTER(GnoV89Segment),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV89CostParams),
        ctypes.POINTER(GnoV89BenchResult),
    ]
    lib.gno_v89_run_multi_epoch.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def run_multi_epoch_v89(
    segments: Sequence[SegmentSpecV87],
    batch_size: int,
    n_epochs: int,
    mode: int,
    tx_abort_every: int = 10,
    seed: int = 42,
    policy: Optional[CostPolicyV89] = None,
) -> Dict[str, object]:
    lib = load_library()
    flat_instrs: List[GnoV89Instr] = []
    flat_trips: List[int] = []
    c_segs = (GnoV89Segment * len(segments))()

    for idx, seg in enumerate(segments):
        instr_off = len(flat_instrs)
        for op, dst, src, imm in seg.instrs:
            flat_instrs.append(GnoV89Instr(int(op), int(dst), int(src), 0, int(imm) & ((1 << 64) - 1)))
        trip_off = len(flat_trips)
        if seg.kind == SEG_LINEAR_STATIC_T:
            if seg.trip_counts is None or len(seg.trip_counts) != batch_size:
                raise ValueError(f"Static segment {idx} requires trip_counts of length {batch_size}")
            flat_trips.extend(int(t) for t in seg.trip_counts)
        c_segs[idx] = GnoV89Segment(
            kind=int(seg.kind),
            instr_offset=instr_off,
            n_instr=len(seg.instrs),
            trip_offset=trip_off,
            trip_reg=int(seg.trip_reg),
            trip_shift=int(seg.trip_shift),
            pred_reg=int(seg.pred_reg),
            pad=0,
            trip_mask=int(seg.trip_mask),
            trip_bias=int(seg.trip_bias),
        )

    c_instrs = (GnoV89Instr * len(flat_instrs))(*flat_instrs)
    c_trips = (ctypes.c_uint32 * len(flat_trips))(*flat_trips) if flat_trips else None
    c_cp = policy.to_c() if policy is not None else None
    res = GnoV89BenchResult()

    rc = lib.gno_v89_run_multi_epoch(
        c_instrs,
        len(flat_instrs),
        c_segs,
        len(segments),
        c_trips,
        int(batch_size),
        int(n_epochs),
        int(mode),
        int(tx_abort_every),
        int(seed),
        ctypes.byref(c_cp) if c_cp is not None else None,
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v89_run_multi_epoch failed with rc={rc}")

    return {
        "mode_requested": MODE_NAMES.get(res.mode_requested, str(res.mode_requested)),
        "mode_selected": MODE_NAMES.get(res.mode_selected, str(res.mode_selected)),
        "n_epochs": int(res.n_epochs),
        "n_segments": int(res.n_segments),
        "n_linear_execs": int(res.n_linear_execs),
        "n_tier_direct": int(res.n_tier_direct),
        "n_tier_simt": int(res.n_tier_simt),
        "n_tier_dyadic": int(res.n_tier_dyadic),
        "n_tier_bucket": int(res.n_tier_bucket),
        "n_apply_fused": int(res.n_apply_fused),
        "n_apply_staged": int(res.n_apply_staged),
        "plan_cache_hits": int(res.plan_cache_hits),
        "basis_cache_hits": int(res.basis_cache_hits),
        "bucket_mat_hits": int(res.bucket_mat_hits),
        "bucket_cache_allocs": int(res.bucket_cache_allocs),
        "basis_muls_executed": int(res.basis_muls_executed),
        "bucket_muls_executed": int(res.bucket_muls_executed),
        "gather_amp_milli": int(res.gather_amp_milli),
        "n_instr_total": int(res.n_instr_total),
        "batch_size": int(res.batch_size),
        "active_dim": int(res.active_dim),
        "n_sccs": int(res.n_sccs),
        "max_scc_dim": int(res.max_scc_dim),
        "t_max": int(res.t_max),
        "sum_eff_ops": int(res.sum_eff_ops),
        "compile_us": float(res.compile_us),
        "exec_us": float(res.exec_us),
        "total_us": float(res.total_us),
        "g_eff_ops_per_sec": float(res.g_eff_ops_per_sec),
        "state_xor_64": int(res.state_xor_64),
        "avx512_active": int(res.avx512_active),
    }
