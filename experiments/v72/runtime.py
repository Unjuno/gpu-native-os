"""Runtime wrapper and independent Python scalar oracle for GPU-Native OS v7.2 (`GNO-ADAPT-SPLIT`)."""
import ctypes
import os
import subprocess
import time
from typing import Any, Dict, Optional

DIR = os.path.dirname(os.path.abspath(__file__))
SRC_C = os.path.join(DIR, "v72_kernel.c")
LIB_SO = os.path.join(DIR, "libgno_v72_asplit.so")


class GnoAsplit72ConfigC(ctypes.Structure):
    _fields_ = [
        ("load_factor_pct", ctypes.c_uint32),
        ("probe_step_mode", ctypes.c_uint32),
        ("filter_gran", ctypes.c_uint32),
        ("promote_thresh", ctypes.c_uint32),
        ("skew_mult", ctypes.c_uint32),
        ("rho_thresh_pct", ctypes.c_uint32),
        ("pre_promote_rec", ctypes.c_uint32),
        ("headroom_pct", ctypes.c_uint32),
        ("hash_fn", ctypes.c_uint32),
        ("ipc_ring_bits", ctypes.c_uint32),
        ("rec_m4_fast", ctypes.c_uint32),
        ("scale_promote", ctypes.c_uint32),
        ("wave_simd", ctypes.c_uint32),
        ("soa_ckpt", ctypes.c_uint32),
        ("union_filter", ctypes.c_uint32),
        ("adapt_union", ctypes.c_uint32),
        ("wave_read_batch", ctypes.c_uint32),
        ("flat_ring", ctypes.c_uint32),
        ("rec_fused_unique", ctypes.c_uint32),
        ("rec_pf", ctypes.c_uint32),
        ("pg_slot_idx", ctypes.c_uint32),
        ("adapt_pg_idx", ctypes.c_uint32),
        ("rec_wave8", ctypes.c_uint32),
        ("hot_dense_fast", ctypes.c_uint32),
        ("avx512_cmpge_probe", ctypes.c_uint32),
        ("tx_lookahead_pf", ctypes.c_uint32),
        ("ro_sparse_pf", ctypes.c_uint32),
        ("rw_batch_split", ctypes.c_uint32),
        ("split_pf_gather", ctypes.c_uint32),
    ]


class GnoAsplit72BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("regime", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("ipc_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("recover_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("read_xor_64", ctypes.c_uint64),
        ("ipc_xor_64", ctypes.c_uint64),
        ("recovered_xor_64", ctypes.c_uint64),
        ("retained_bytes", ctypes.c_uint64),
        ("written_bytes", ctypes.c_uint64),
        ("ipc_payload_copied_bytes", ctypes.c_uint64),
        ("pages_promoted_exec", ctypes.c_uint64),
        ("pages_promoted_rec", ctypes.c_uint64),
        ("rec_pass0_skips", ctypes.c_uint64),
        ("filter_ipc_chunks_skipped", ctypes.c_uint64),
        ("filter_rec_probes_skipped", ctypes.c_uint64),
        ("rec_m4_fast_hits", ctypes.c_uint64),
        ("slot_direct_undos", ctypes.c_uint64),
        ("sparse_resets", ctypes.c_uint64),
        ("gen_wraps", ctypes.c_uint64),
        ("bucket_overflows", ctypes.c_uint64),
        ("adaptive_quad_selected", ctypes.c_uint64),
        ("exec_p0_alloc_calls", ctypes.c_uint64),
        ("exec_p1_alloc_calls", ctypes.c_uint64),
        ("recovery_alloc_calls", ctypes.c_uint64),
        ("ckpt_alloc_calls", ctypes.c_uint64),
        ("avx512_wave_active", ctypes.c_uint32),
        ("union_read_fast_hits", ctypes.c_uint64),
        ("union_gated_off", ctypes.c_uint64),
        ("wave_read_flushes", ctypes.c_uint64),
        ("ipc_alloc_calls", ctypes.c_uint64),
        ("rec_unique_inserts", ctypes.c_uint64),
        ("promo_slots_scanned", ctypes.c_uint64),
        ("pg_idx_gated_off", ctypes.c_uint64),
        ("rec_wave8_pairs", ctypes.c_uint64),
        ("avx512_cmpge_active", ctypes.c_uint32),
        ("rw_split_vec8_reads", ctypes.c_uint64),
        ("exec_rehashes", ctypes.c_uint64),
        ("recovery_rehashes", ctypes.c_uint64),
        ("ipc_msgs_committed", ctypes.c_uint64),
        ("ipc_msgs_aborted", ctypes.c_uint64),
        ("cap_fault_cnt", ctypes.c_uint64),
        ("compactions", ctypes.c_uint64),
        ("fault_cnt", ctypes.c_uint64),
        ("committed_writes", ctypes.c_uint64),
        ("aborted_writes", ctypes.c_uint64),
    ]


MODE_MAP = {
    "posix_pipe_criu": 0,
    "v72_asplit": 1,
}

DEFAULT_CFG_V72: Dict[str, int] = {
    "load_factor_pct": 70,
    "probe_step_mode": 2,
    "filter_gran": 2,
    "promote_thresh": 16,
    "skew_mult": 12,
    "rho_thresh_pct": 150,
    "pre_promote_rec": 0,
    "headroom_pct": 120,
    "hash_fn": 0,
    "ipc_ring_bits": 8,
    "rec_m4_fast": 1,
    "scale_promote": 0,
    "wave_simd": 1,
    "soa_ckpt": 1,
    "union_filter": 1,
    "adapt_union": 1,
    "wave_read_batch": 0,
    "flat_ring": 1,
    "rec_fused_unique": 0,
    "rec_pf": 0,
    "pg_slot_idx": 1,
    "adapt_pg_idx": 1,
    "rec_wave8": 1,
    "hot_dense_fast": 0,
    "avx512_cmpge_probe": 1,
    "tx_lookahead_pf": 0,
    "ro_sparse_pf": 1,
    "rw_batch_split": 2,
    "split_pf_gather": 0,
}

LAST_BUILD_SEC = 0.0


def _ensure_built() -> str:
    global LAST_BUILD_SEC
    from .build_v72_kernel import ensure_v72_sources
    ensure_v72_sources()
    need = not os.path.exists(LIB_SO)
    if not need:
        so_m = os.path.getmtime(LIB_SO)
        if os.path.getmtime(SRC_C) > so_m or os.path.getmtime(os.path.join(DIR, "kernel_abi_v72.h")) > so_m:
            need = True
    if need:
        t0 = time.time()
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-shared", "-fPIC", SRC_C, "-o", LIB_SO, "-lm",
        ]
        subprocess.run(cmd, check=True)
        LAST_BUILD_SEC = round(time.time() - t0, 3)
    return LIB_SO


class GnoV72NativeKernel:
    def __init__(self) -> None:
        so_path = _ensure_built()
        self.lib = ctypes.CDLL(so_path)
        self.lib.gno_v72_run_asplit_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(GnoAsplit72ConfigC), ctypes.POINTER(GnoAsplit72BenchResultC),
        ]
        self.lib.gno_v72_run_asplit_bench.restype = ctypes.c_int
        self.lib.gno_v72_pool_shutdown.argtypes = []
        self.lib.gno_v72_pool_shutdown.restype = None
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self.lib.gno_v72_pool_shutdown()
            self._closed = True

    def run_asplit_bench(
        self,
        mode: str = "v72_asplit",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_CFG_V72)
        if config:
            c.update(config)
        cfg_c = GnoAsplit72ConfigC(**{k: int(c[k]) for k, _ in GnoAsplit72ConfigC._fields_})
        out = GnoAsplit72BenchResultC()
        rc = self.lib.gno_v72_run_asplit_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v72_run_asplit_bench failed with rc={rc}")
        return {name: getattr(out, name) for name, _ in GnoAsplit72BenchResultC._fields_}


def eval_asplit_python_oracle(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> Dict[str, int]:
    from experiments.v61.runtime import eval_direct_python_oracle
    return eval_direct_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
