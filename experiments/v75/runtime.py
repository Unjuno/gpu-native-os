"""GPU-Native OS v7.5 (`GNO-HDPR16`) Native Kernel Wrapper, Reference Oracle & SM80+/SM90+ CUDA Emitter."""
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, Optional

from experiments.v61.runtime import eval_pf_python_oracle

_DIR = os.path.dirname(os.path.abspath(__file__))

MODE_MAP: Dict[str, int] = {
    "posix_pipe_criu": 0,
    "v75_posix": 0,
    "v75_gt_b4": 1,
    "v75_gt_b8": 2,
    "v75_gt_b16": 3,
    "v75_gt_adapt": 4,
}

HASH_FN_NAMES: Dict[int, str] = {
    0: "fib_low",
    1: "murmur3",
    2: "fnv1a",
    3: "fib_high",
}

DEFAULT_GT_CONFIG: Dict[str, int] = {
    "rho_thresh_pct": 150,
    "promote_thresh": 16,
    "skew_mult": 12,
    "pre_promote_rec": 1,
    "headroom_pct": 120,
    "hash_fn": 3,
    "ipc_ring_bits": 8,
    "filter_gran": 2,
    "load_factor_pct": 70,
    "probe_step_mode": 2,
    "prefetch_dist": 8,
    "bucket_policy": 2,           # 0=B4, 1=B8, 2=B16 (64B SoA), 3=Adapt B4->B16
    "prefetch_mode": 0,           # CPU default: PF_OFF
    "pf_gate_pages": 64,
    "b16_ovf_thresh": 32,
    "pipe_mode": 0,               # CPU default: OFF
    "unique_rec_fastpath": 1,     # 1=enable unique-key compacted ckpt replay
    "cmpge_live_mode": 1,         # 0=mask+eq, 1=unsigned cmpge (single instruction)
    "flat_root_mode": 1,          # 0=root_pages[pg][off], 1=root_slab[rk]
    "parent_df_spec_mode": 1,     # 0=runtime parent dense_cnt, 1=specialized parent_no_dense
    "rec_batch16_mode": 1,        # 0=v6.7 replay, 1=all-seg rev-order batch16 + m4 fast-skip
    "dense_opt_mode": 1,          # 0=v6.8 baseline, 1=v6.9 dense-first + epoch_bm subset + merged pd==0
    "ipc_rec_opt_mode": 1,        # 0=v6.8 baseline, 1=v6.9 inc Fib-High IPC + hoisted dense + SR rec ver + dense-hybrid unique
    "dense_hot_spec_mode": 1,     # 0=v6.9 baseline, 1=v7.0 elide dense_cnt + likely dense branch + register-hoisted dense_epoch_fast_hits
    "rec_fast_opt_mode": 1,       # 0=v6.9 baseline, 1=v7.0 branchless rec commit + dense-hybrid multi-seg rev-order skip + Phase-B hoisted dense-free 64-page verify
    "dense_ptr_mode": 1,          # 0=v7.0 dense_slot+imul, 1=v7.1 direct dense_ptr[] + cold epoch mark
    "rec_pf_decoupled_mode": 1,   # 0=coupled v7.0, 1=Phase-A independent prefetch, 2=Phase-A + m4-guarded Phase-B
    "lazy_dense_bm_mode": 1,      # 0=v7.1 eager pa74_dense_mark_epoch_cold, 1=v7.2 branchless epoch_bm OR + lazy 8-word POPCNT sync
    "epoch_slot_bm_mode": 1,      # 0=legacy 128 KiB legacy_epoch_stamp[], 1=v7.2 4 KiB L1-resident epoch_slot_bm[]
    "pred_dense_exec_mode": 1,    # 0=v7.2 branched dense_ptr execution, 1=v7.5 SIMT-predicated branchless dense-page read/write execution
    "rec_pf_val_all_mode": 1,
    "perm_elide_pred_mode": 1,
    "rec_phb_simd_pf_mode": 1,     # 0=v7.2 read-only kg_base prefetch on older segments, 1=v7.5 dual-line write-intent kg_base + val_base prefetch on older segments
    "ipc_hoist_pf_mode": 1,        # 1=v7.5 ASID-hoisted AVX-512 IPC + 8-way dirty-sector prefetch + next-slice lookahead
    "exec_hoist_sbm_mode": 1,      # 1=v7.5 ASID-hoisted AVX-512 exec read XOR + combined (asbm|psbm) clean-read fast-path
    "rec_defer_promo_mode": 1,     # 1=v7.5 deferred recovery pre-promotion (skips Pass-0 + eager 4 KiB parent page copy)
}
DEFAULT_CONFIG = DEFAULT_GT_CONFIG


class GnoGtConfigC(ctypes.Structure):
    _fields_ = [
        ("rho_thresh_pct", ctypes.c_uint32),
        ("promote_thresh", ctypes.c_uint32),
        ("skew_mult", ctypes.c_uint32),
        ("pre_promote_rec", ctypes.c_uint32),
        ("headroom_pct", ctypes.c_uint32),
        ("hash_fn", ctypes.c_uint32),
        ("ipc_ring_bits", ctypes.c_uint32),
        ("filter_gran", ctypes.c_uint32),
        ("load_factor_pct", ctypes.c_uint32),
        ("probe_step_mode", ctypes.c_uint32),
        ("prefetch_dist", ctypes.c_uint32),
        ("bucket_policy", ctypes.c_uint32),
        ("prefetch_mode", ctypes.c_uint32),
        ("pf_gate_pages", ctypes.c_uint32),
        ("b16_ovf_thresh", ctypes.c_uint32),
        ("pipe_mode", ctypes.c_uint32),
        ("unique_rec_fastpath", ctypes.c_uint32),
        ("cmpge_live_mode", ctypes.c_uint32),
        ("flat_root_mode", ctypes.c_uint32),
        ("parent_df_spec_mode", ctypes.c_uint32),
        ("rec_batch16_mode", ctypes.c_uint32),
        ("dense_opt_mode", ctypes.c_uint32),
        ("ipc_rec_opt_mode", ctypes.c_uint32),
        ("dense_hot_spec_mode", ctypes.c_uint32),
        ("rec_fast_opt_mode", ctypes.c_uint32),
        ("dense_ptr_mode", ctypes.c_uint32),
        ("rec_pf_decoupled_mode", ctypes.c_uint32),
        ("lazy_dense_bm_mode", ctypes.c_uint32),
        ("epoch_slot_bm_mode", ctypes.c_uint32),
        ("pred_dense_exec_mode", ctypes.c_uint32),
        ("rec_pf_val_all_mode", ctypes.c_uint32),
        ("perm_elide_pred_mode", ctypes.c_uint32),
        ("rec_phb_simd_pf_mode", ctypes.c_uint32),
        ("ipc_hoist_pf_mode", ctypes.c_uint32),
        ("exec_hoist_sbm_mode", ctypes.c_uint32),
        ("rec_defer_promo_mode", ctypes.c_uint32),
    ]


class GnoGtBenchResultC(ctypes.Structure):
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
        ("arena_slab_bytes", ctypes.c_uint64),
        ("pages_promoted_exec", ctypes.c_uint64),
        ("pages_promoted_rec", ctypes.c_uint64),
        ("exec_rehashes", ctypes.c_uint64),
        ("recovery_rehashes", ctypes.c_uint64),
        ("ckpt_alloc_calls", ctypes.c_uint64),
        ("rec_pass0_skips", ctypes.c_uint64),
        ("filter_ipc_chunks_skipped", ctypes.c_uint64),
        ("filter_rec_probes_skipped", ctypes.c_uint64),
        ("slot_direct_undos", ctypes.c_uint64),
        ("sparse_resets", ctypes.c_uint64),
        ("gen_wraps", ctypes.c_uint64),
        ("bucket_overflows", ctypes.c_uint64),
        ("adaptive_quad_selected", ctypes.c_uint64),
        ("adaptive_b16_selected", ctypes.c_uint64),
        ("avx512_mix_batches", ctypes.c_uint64),
        ("exec_read_vec_batches", ctypes.c_uint64),
        ("ipc_msgs_committed", ctypes.c_uint64),
        ("ipc_msgs_aborted", ctypes.c_uint64),
        ("cap_fault_cnt", ctypes.c_uint64),
        ("compactions", ctypes.c_uint64),
        ("fault_cnt", ctypes.c_uint64),
        ("committed_writes", ctypes.c_uint64),
        ("aborted_writes", ctypes.c_uint64),
        ("slab_zeroed_bytes", ctypes.c_uint64),
        ("slab_hwm_max_bytes", ctypes.c_uint64),
        ("pf_gate_enabled_asids", ctypes.c_uint64),
        ("pf_gate_bypassed_asids", ctypes.c_uint64),
        ("pf_tx_bypassed", ctypes.c_uint64),
        ("rec_pf_batches", ctypes.c_uint64),
        ("hash_fn_used", ctypes.c_uint64),
        ("hash_fastpath_dispatches", ctypes.c_uint64),
        ("hash_fallback_dispatches", ctypes.c_uint64),
        ("bucket_shift_min", ctypes.c_uint64),
        ("bucket_shift_max", ctypes.c_uint64),
        ("ipc_fastpath_slices", ctypes.c_uint64),
        ("dense_free_tx_batches", ctypes.c_uint64),
        ("b16_gate_triggered", ctypes.c_uint64),
        ("b16_asids_executed", ctypes.c_uint64),
        ("pipe_prehash_batches", ctypes.c_uint64),
        ("rec_unique_inserts", ctypes.c_uint64),
        ("rec_pf_pages", ctypes.c_uint64),
        ("cmpge_fastpath_asids", ctypes.c_uint64),
        ("flat_root_reads", ctypes.c_uint64),
        ("parent_df_spec_asids", ctypes.c_uint64),
        ("rec_batch16_multiseg_batches", ctypes.c_uint64),
        ("rec_rev_hit_skips", ctypes.c_uint64),
        ("rec_ver_m4_fast_skips", ctypes.c_uint64),
        ("dense_epoch_fast_hits", ctypes.c_uint64),
        ("ipc_inc_hash_sectors", ctypes.c_uint64),
        ("rec_sr_ver_pages", ctypes.c_uint64),
        ("dense_hot_spec_batches", ctypes.c_uint64),
        ("rec_branchless_commits", ctypes.c_uint64),
        ("rec_dense_rev_skips", ctypes.c_uint64),
        ("rec_ver_dense_free_blks", ctypes.c_uint64),
        ("dense_ptr_spec_batches", ctypes.c_uint64),
        ("dense_ptr_writes", ctypes.c_uint64),
        ("dense_ptr_epoch_misses", ctypes.c_uint64),
        ("rec_pf_decoupled_batches", ctypes.c_uint64),
        ("rec_pf_val_lines", ctypes.c_uint64),
        ("dense_lazy_writes", ctypes.c_uint64),
        ("dense_meta_syncs", ctypes.c_uint64),
        ("epoch_bm_marks", ctypes.c_uint64),
        ("epoch_bm_sparse_clears", ctypes.c_uint64),
        ("pred_dense_ops", ctypes.c_uint64),
        ("pred_dense_batches", ctypes.c_uint64),
        ("rec_pf_older_val_lines", ctypes.c_uint64),
        ("perm_elide_dense_ops", ctypes.c_uint64),
        ("rec_phb_pf_blks", ctypes.c_uint64),
        ("rec_phb_hoisted_vecs", ctypes.c_uint64),
        ("ipc_hoisted_vecs", ctypes.c_uint64),
        ("exec_hoisted_vecs", ctypes.c_uint64),
        ("exec_comb_sbm_skips", ctypes.c_uint64),
        ("rec_deferred_promos", ctypes.c_uint64),
        ("compact_slot_bytes_saved", ctypes.c_uint64),
    ]


def eval_hdpr16_python_oracle(n_ops: int = 9_600, regime: int = 0, seed: int = 3101) -> Dict[str, Any]:
    """Bit-identical pure-Python reference oracle (shared workload semantics with v6.0-v7.2)."""
    return eval_pf_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


eval_lazybm16_python_oracle = eval_hdpr16_python_oracle
eval_simt16_python_oracle = eval_hdpr16_python_oracle


class GnoV75NativeKernel:
    def __init__(self, so_override: Optional[str] = None, extra_cflags: Optional[list] = None) -> None:
        c_src = os.path.join(_DIR, "v75_kernel.c")
        headers = [
            os.path.join(_DIR, f)
            for f in ("kernel_abi_v75.h", "../v73/v73_workload_posix.h", "v75_arena_slab.h", "v75_ckpt_shared.h", "v75_exec_p0.h", "v75_exec_p1.h", "v75_ipc_dag.h", "v75_rec_phase_a.h", "v75_rec_phase_b.h")
        ]
        so_path = so_override or os.path.join(_DIR, "libgno_v75_kernel.so")
        if so_override is None:
            newest_src = max(os.path.getmtime(p) for p in [c_src] + headers)
            if not os.path.exists(so_path) or os.path.getmtime(so_path) < newest_src:
                flags = [
                    "gcc", "-O3", "-march=native", "-shared", "-fPIC",
                    "-Wall", "-Wextra", "-Werror", "-pthread",
                ]
                if extra_cflags:
                    flags.extend(extra_cflags)
                flags.extend([c_src, "-lm", "-o", so_path])
                subprocess.check_call(flags)

        self._lib = ctypes.CDLL(so_path)
        self._lib.gno_gt_run_bench_v75.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(GnoGtConfigC),
            ctypes.POINTER(GnoGtBenchResultC),
        ]
        self._lib.gno_gt_run_bench_v75.restype = ctypes.c_int
        self._lib.gno_gt_shutdown_v75.argtypes = []
        self._lib.gno_gt_shutdown_v75.restype = None

    def run_gt_bench(
        self,
        mode: str = "v75_gt_b16",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3101,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        merged = dict(DEFAULT_GT_CONFIG)
        if config:
            merged.update(config)
        cfg_c = GnoGtConfigC(**{k: int(merged[k]) for k, _ in GnoGtConfigC._fields_})
        res_c = GnoGtBenchResultC()
        rc = self._lib.gno_gt_run_bench_v75(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg_c), ctypes.byref(res_c),
        )
        if rc != 0:
            raise RuntimeError(f"gno_gt_run_bench_v75 returned {rc}")
        return {name: getattr(res_c, name) for name, _ in GnoGtBenchResultC._fields_}

    def close(self) -> None:
        if getattr(self, "_lib", None) is not None:
            self._lib.gno_gt_shutdown_v75()
            self._lib = None


def _load_cuda_megakernel_src() -> str:
    cu_path = os.path.join(_DIR, "gno_v75_hdpr16_megakernel.cu")
    if os.path.exists(cu_path):
        with open(cu_path, "r", encoding="utf-8") as f:
            return f.read()
    return ""


CUDA_V75_MEGAKERNEL_SRC = _load_cuda_megakernel_src()


def emit_v75_cuda_megakernel(out_path: Optional[str] = None) -> str:
    src = CUDA_V75_MEGAKERNEL_SRC or _load_cuda_megakernel_src()
    if out_path is None:
        return src
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(src)
    return hashlib.sha256(src.encode("utf-8")).hexdigest()[:12]
