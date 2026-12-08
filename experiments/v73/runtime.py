"""GPU-Native OS v7.3 Runtime (`GNO-COMMUTE16`): Monotonic-Gen Unsigned Compare, Compact 16B Undo / Dense-First Fast Path & 4-Page ILP2 Recovery."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

from experiments.v48.runtime import eval_ipc_python_oracle as eval_commute16_python_oracle


class _GnoCommute16ConfigC(ctypes.Structure):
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
        ("bucket_way", ctypes.c_uint32),
        ("adapt_pf_mode", ctypes.c_uint32),
        ("rec_m4_mode", ctypes.c_uint32),
        ("union_filter_mode", ctypes.c_uint32),
        ("read_hash_mode", ctypes.c_uint32),
        ("ipc_ring_mode", ctypes.c_uint32),
        ("rw_split_mode", ctypes.c_uint32),
        ("rec_ver_pf_mode", ctypes.c_uint32),
        ("opt_promo_dense_mode", ctypes.c_uint32),
        ("vec_write_hash_mode", ctypes.c_uint32),
        ("cmpge_probe_mode", ctypes.c_uint32),
        ("dense_fast_mode", ctypes.c_uint32),
        ("rec_ilp2_mode", ctypes.c_uint32),
        ("stream_rw_mode", ctypes.c_uint32),
        ("dense_lazy_meta_mode", ctypes.c_uint32),
        ("rec_stream_mode", ctypes.c_uint32),
        ("simd_rwhaz_mode", ctypes.c_uint32),
        ("epoch_only_bm_mode", ctypes.c_uint32),
        ("rec_dense_ptr_mode", ctypes.c_uint32),
        ("p0_simd_rw_mode", ctypes.c_uint32),
        ("ipc_rec_batch_mode", ctypes.c_uint32),
        ("telem_adapt_mode", ctypes.c_uint32),
        ("mask_rw_mode", ctypes.c_uint32),
        ("rec_commute_mode", ctypes.c_uint32),
        ("dense_hot_loop_mode", ctypes.c_uint32),
    ]


class _GnoCommute16BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("regime", ctypes.c_uint32),
        ("bucket_way_used", ctypes.c_uint32),
        ("adapt_pf_mode_used", ctypes.c_uint32),
        ("rec_m4_used", ctypes.c_uint32),
        ("union_filter_mode_used", ctypes.c_uint32),
        ("read_hash_mode_used", ctypes.c_uint32),
        ("ipc_ring_mode_used", ctypes.c_uint32),
        ("rw_split_mode_used", ctypes.c_uint32),
        ("rec_ver_pf_mode_used", ctypes.c_uint32),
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
        ("exec_p0_alloc_calls", ctypes.c_uint64),
        ("exec_p1_alloc_calls", ctypes.c_uint64),
        ("recovery_alloc_calls", ctypes.c_uint64),
        ("ckpt_slab_allocs", ctypes.c_uint64),
        ("ckpt_malloc_calls", ctypes.c_uint64),
        ("ipc_malloc_calls", ctypes.c_uint64),
        ("rec_pass0_skips", ctypes.c_uint64),
        ("rec_fast_pairs", ctypes.c_uint64),
        ("rec_m4_fast_pages", ctypes.c_uint64),
        ("filter_ipc_chunks_skipped", ctypes.c_uint64),
        ("filter_rec_probes_skipped", ctypes.c_uint64),
        ("slot_direct_undos", ctypes.c_uint64),
        ("sparse_resets", ctypes.c_uint64),
        ("gen_wraps", ctypes.c_uint64),
        ("bucket_overflows", ctypes.c_uint64),
        ("adaptive_quad_selected", ctypes.c_uint64),
        ("ipc_msgs_committed", ctypes.c_uint64),
        ("ipc_msgs_aborted", ctypes.c_uint64),
        ("cap_fault_cnt", ctypes.c_uint64),
        ("compactions", ctypes.c_uint64),
        ("fault_cnt", ctypes.c_uint64),
        ("committed_writes", ctypes.c_uint64),
        ("aborted_writes", ctypes.c_uint64),
        ("exec_rehashes", ctypes.c_uint64),
        ("recovery_rehashes", ctypes.c_uint64),
        ("asid_pf_enabled_p0", ctypes.c_uint64),
        ("asid_pf_enabled_p1", ctypes.c_uint64),
        ("asid_pf_enabled_rec", ctypes.c_uint64),
        ("asid_union_enabled_p1", ctypes.c_uint64),
        ("asid_vec_rhash_p1", ctypes.c_uint64),
        ("union_read_fast_hits", ctypes.c_uint64),
        ("rw_split_batches_total", ctypes.c_uint64),
        ("rw_split_batches_fast", ctypes.c_uint64),
        ("rw_split_batches_hazard", ctypes.c_uint64),
        ("rw_split_vec8_reads", ctypes.c_uint64),
        ("opt_promo_dense_mode_used", ctypes.c_uint32),
        ("vec_write_hash_mode_used", ctypes.c_uint32),
        ("promo_slot_scans", ctypes.c_uint64),
        ("p1_slot_chain_asids", ctypes.c_uint64),
        ("vec_write_batches", ctypes.c_uint64),
        ("vec_write_keys", ctypes.c_uint64),
        ("cmpge_probe_mode_used", ctypes.c_uint32),
        ("dense_fast_mode_used", ctypes.c_uint32),
        ("rec_ilp2_mode_used", ctypes.c_uint32),
        ("_pad_v69", ctypes.c_uint32),
        ("dense_hot_overwrites", ctypes.c_uint64),
        ("rec_ilp2_quads", ctypes.c_uint64),
        ("stream_rw_mode_used", ctypes.c_uint32),
        ("dense_lazy_meta_mode_used", ctypes.c_uint32),
        ("rec_stream_mode_used", ctypes.c_uint32),
        ("_pad_v73_0", ctypes.c_uint32),
        ("p0_rw_split_asids", ctypes.c_uint64),
        ("stream_read_miss_batches", ctypes.c_uint64),
        ("stream_read_miss_keys", ctypes.c_uint64),
        ("dense_meta_syncs", ctypes.c_uint64),
        ("rec_replay_hash_batches", ctypes.c_uint64),
        ("rec_ver_probe_flushes", ctypes.c_uint64),
        ("simd_rwhaz_mode_used", ctypes.c_uint32),
        ("epoch_only_bm_mode_used", ctypes.c_uint32),
        ("rec_dense_ptr_mode_used", ctypes.c_uint32),
        ("_pad_v73_1_b", ctypes.c_uint32),
        ("simd_rwhaz_batches", ctypes.c_uint64),
        ("epoch_only_bm_folds", ctypes.c_uint64),
        ("rec_dense_ptr_hits", ctypes.c_uint64),
        ("p0_simd_rw_mode_used", ctypes.c_uint32),
        ("ipc_rec_batch_mode_used", ctypes.c_uint32),
        ("telem_adapt_mode_used", ctypes.c_uint32),
        ("_pad_v73_2", ctypes.c_uint32),
        ("p0_simd_rw_batches", ctypes.c_uint64),
        ("ipc_batch_sectors", ctypes.c_uint64),
        ("rec_chunk_hash_batches", ctypes.c_uint64),
        ("telem_hot_asids", ctypes.c_uint64),
        ("mask_rw_mode_used", ctypes.c_uint32),
        ("rec_commute_mode_used", ctypes.c_uint32),
        ("dense_hot_loop_mode_used", ctypes.c_uint32),
        ("_pad_v73", ctypes.c_uint32),
        ("mask_rw_tails", ctypes.c_uint64),
        ("rec_commute_a_flushes", ctypes.c_uint64),
        ("rec_commute_p_flushes", ctypes.c_uint64),
        ("dense_hot_fast_ops", ctypes.c_uint64),
    ]


_LIB67_CACHE = None
_BUILD67_DIR = None


def _shutdown_v67_pool() -> None:
    if _LIB67_CACHE is not None:
        try:
            _LIB67_CACHE.gno_v73_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v67_pool)


def _load_v67_lib() -> ctypes.CDLL:
    global _LIB67_CACHE, _BUILD67_DIR
    if _LIB67_CACHE is not None:
        return _LIB67_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src_path = os.path.join(hdr_dir, "v73_kernel.c")
    h_src_path = os.path.join(hdr_dir, "kernel_abi_v73.h")
    h = hashlib.sha256()
    for fname in (
        "v73_kernel.c",
        "v73_kernel_part1.inc",
        "v73_kernel_part2.inc",
        "v73_kernel_part3.inc",
        "v73_kernel_part4.inc",
        "kernel_abi_v73.h",
    ):
        p = os.path.join(hdr_dir, fname)
        if os.path.exists(p):
            with open(p, "rb") as f:
                h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD67_DIR is None:
        _BUILD67_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD67_DIR.name, f"libgno_v73_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src_path, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v73_run_commute16_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(_GnoCommute16ConfigC), ctypes.POINTER(_GnoCommute16BenchResultC),
    ]
    lib.gno_v73_run_commute16_bench.restype = ctypes.c_int
    lib.gno_v73_pool_shutdown.argtypes = []
    lib.gno_v73_pool_shutdown.restype = None
    _LIB67_CACHE = lib
    return lib


_MODE69_MAP = {
    "posix_pipe_criu": 0,
    "v70_commute16_avx512": 1,
    "v73_commute16_avx512": 1,
    "v70_stream16_avx512": 1,
}


class GnoV73NativeKernel:
    """Standalone single-pool v7.3 Kernel (no inherited dual-pool spin-wait thrashing)."""

    def __init__(self) -> None:
        self._v67_lib = _load_v67_lib()

    def close(self) -> None:
        _shutdown_v67_pool()

    def run_commute16_bench(
        self,
        mode: str = "v70_commute16_avx512",
        workers: int = 2,
        n_ops: int = 46_080,
        regime: int = 1,
        seed: int = 4201,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE69_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoCommute16ConfigC(
            rho_thresh_pct=int(c.get("rho_thresh_pct", 150)),
            promote_thresh=int(c.get("promote_thresh", 16)),
            skew_mult=int(c.get("skew_mult", 12)),
            pre_promote_rec=int(c.get("pre_promote_rec", 1)),
            headroom_pct=int(c.get("headroom_pct", 120)),
            hash_fn=int(c.get("hash_fn", 0)),
            ipc_ring_bits=int(c.get("ipc_ring_bits", 8)),
            filter_gran=int(c.get("filter_gran", 2)),
            load_factor_pct=int(c.get("load_factor_pct", 80)),
            probe_step_mode=int(c.get("probe_step_mode", 0)),
            bucket_way=int(c.get("bucket_way", 16)),
            adapt_pf_mode=int(c.get("adapt_pf_mode", 2)),
            rec_m4_mode=int(c.get("rec_m4_mode", 1)),
            union_filter_mode=int(c.get("union_filter_mode", 2)),
            read_hash_mode=int(c.get("read_hash_mode", 2)),
            ipc_ring_mode=int(c.get("ipc_ring_mode", 1)),
            rw_split_mode=int(c.get("rw_split_mode", 2)),
            rec_ver_pf_mode=int(c.get("rec_ver_pf_mode", 0)),
            opt_promo_dense_mode=int(c.get("opt_promo_dense_mode", 2)),
            vec_write_hash_mode=int(c.get("vec_write_hash_mode", 0)),
            cmpge_probe_mode=int(c.get("cmpge_probe_mode", 1)),
            dense_fast_mode=int(c.get("dense_fast_mode", 1)),
            rec_ilp2_mode=int(c.get("rec_ilp2_mode", 0)),
            stream_rw_mode=int(c.get("stream_rw_mode", 0)),
            dense_lazy_meta_mode=int(c.get("dense_lazy_meta_mode", 1)),
            rec_stream_mode=int(c.get("rec_stream_mode", 0)),
            simd_rwhaz_mode=int(c.get("simd_rwhaz_mode", 1)),
            epoch_only_bm_mode=int(c.get("epoch_only_bm_mode", 1)),
            rec_dense_ptr_mode=int(c.get("rec_dense_ptr_mode", 0)),
            p0_simd_rw_mode=int(c.get("p0_simd_rw_mode", 1)),
            ipc_rec_batch_mode=int(c.get("ipc_rec_batch_mode", 1)),
            telem_adapt_mode=int(c.get("telem_adapt_mode", 1)),
            mask_rw_mode=int(c.get("mask_rw_mode", 0)),
            rec_commute_mode=int(c.get("rec_commute_mode", 0)),
            dense_hot_loop_mode=int(c.get("dense_hot_loop_mode", 1)),
        )
        out = _GnoCommute16BenchResultC()
        self._v67_lib.gno_v73_run_commute16_bench(
            mode_id, int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg), ctypes.byref(out),
        )
        return {
            "mode": mode,
            "workers_used": int(out.workers_used),
            "n_ops": int(out.n_ops),
            "regime": int(out.regime),
            "bucket_way_used": int(out.bucket_way_used),
            "adapt_pf_mode_used": int(out.adapt_pf_mode_used),
            "rec_m4_used": int(out.rec_m4_used),
            "union_filter_mode_used": int(out.union_filter_mode_used),
            "read_hash_mode_used": int(out.read_hash_mode_used),
            "ipc_ring_mode_used": int(out.ipc_ring_mode_used),
            "rw_split_mode_used": int(out.rw_split_mode_used),
            "rec_ver_pf_mode_used": int(out.rec_ver_pf_mode_used),
            "elapsed_us": float(out.elapsed_us),
            "exec_us": float(out.exec_us),
            "ipc_us": float(out.ipc_us),
            "ckpt_us": float(out.ckpt_us),
            "recover_us": float(out.recover_us),
            "m_ops_per_sec": float(out.m_ops_per_sec),
            "read_xor_64": int(out.read_xor_64),
            "ipc_xor_64": int(out.ipc_xor_64),
            "recovered_xor_64": int(out.recovered_xor_64),
            "retained_bytes": int(out.retained_bytes),
            "written_bytes": int(out.written_bytes),
            "ipc_payload_copied_bytes": int(out.ipc_payload_copied_bytes),
            "pages_promoted_exec": int(out.pages_promoted_exec),
            "pages_promoted_rec": int(out.pages_promoted_rec),
            "exec_p0_alloc_calls": int(out.exec_p0_alloc_calls),
            "exec_p1_alloc_calls": int(out.exec_p1_alloc_calls),
            "recovery_alloc_calls": int(out.recovery_alloc_calls),
            "ckpt_slab_allocs": int(out.ckpt_slab_allocs),
            "ckpt_malloc_calls": int(out.ckpt_malloc_calls),
            "ipc_malloc_calls": int(out.ipc_malloc_calls),
            "rec_pass0_skips": int(out.rec_pass0_skips),
            "rec_fast_pairs": int(out.rec_fast_pairs),
            "rec_m4_fast_pages": int(out.rec_m4_fast_pages),
            "filter_ipc_chunks_skipped": int(out.filter_ipc_chunks_skipped),
            "filter_rec_probes_skipped": int(out.filter_rec_probes_skipped),
            "slot_direct_undos": int(out.slot_direct_undos),
            "sparse_resets": int(out.sparse_resets),
            "gen_wraps": int(out.gen_wraps),
            "bucket_overflows": int(out.bucket_overflows),
            "adaptive_quad_selected": int(out.adaptive_quad_selected),
            "ipc_msgs_committed": int(out.ipc_msgs_committed),
            "ipc_msgs_aborted": int(out.ipc_msgs_aborted),
            "cap_fault_cnt": int(out.cap_fault_cnt),
            "compactions": int(out.compactions),
            "fault_cnt": int(out.fault_cnt),
            "committed_writes": int(out.committed_writes),
            "aborted_writes": int(out.aborted_writes),
            "exec_rehashes": int(out.exec_rehashes),
            "recovery_rehashes": int(out.recovery_rehashes),
            "asid_pf_enabled_p0": int(out.asid_pf_enabled_p0),
            "asid_pf_enabled_p1": int(out.asid_pf_enabled_p1),
            "asid_pf_enabled_rec": int(out.asid_pf_enabled_rec),
            "asid_union_enabled_p1": int(out.asid_union_enabled_p1),
            "asid_vec_rhash_p1": int(out.asid_vec_rhash_p1),
            "union_read_fast_hits": int(out.union_read_fast_hits),
            "rw_split_batches_total": int(out.rw_split_batches_total),
            "rw_split_batches_fast": int(out.rw_split_batches_fast),
            "rw_split_batches_hazard": int(out.rw_split_batches_hazard),
            "rw_split_vec8_reads": int(out.rw_split_vec8_reads),
            "opt_promo_dense_mode_used": int(out.opt_promo_dense_mode_used),
            "vec_write_hash_mode_used": int(out.vec_write_hash_mode_used),
            "promo_slot_scans": int(out.promo_slot_scans),
            "p1_slot_chain_asids": int(out.p1_slot_chain_asids),
            "vec_write_batches": int(out.vec_write_batches),
            "vec_write_keys": int(out.vec_write_keys),
            "cmpge_probe_mode_used": int(out.cmpge_probe_mode_used),
            "dense_fast_mode_used": int(out.dense_fast_mode_used),
            "rec_ilp2_mode_used": int(out.rec_ilp2_mode_used),
            "dense_hot_overwrites": int(out.dense_hot_overwrites),
            "rec_ilp2_quads": int(out.rec_ilp2_quads),
            "stream_rw_mode_used": int(out.stream_rw_mode_used),
            "dense_lazy_meta_mode_used": int(out.dense_lazy_meta_mode_used),
            "rec_stream_mode_used": int(out.rec_stream_mode_used),
            "p0_rw_split_asids": int(out.p0_rw_split_asids),
            "stream_read_miss_batches": int(out.stream_read_miss_batches),
            "stream_read_miss_keys": int(out.stream_read_miss_keys),
            "dense_meta_syncs": int(out.dense_meta_syncs),
            "rec_replay_hash_batches": int(out.rec_replay_hash_batches),
            "rec_ver_probe_flushes": int(out.rec_ver_probe_flushes),
            "simd_rwhaz_mode_used": int(out.simd_rwhaz_mode_used),
            "epoch_only_bm_mode_used": int(out.epoch_only_bm_mode_used),
            "rec_dense_ptr_mode_used": int(out.rec_dense_ptr_mode_used),
            "simd_rwhaz_batches": int(out.simd_rwhaz_batches),
            "epoch_only_bm_folds": int(out.epoch_only_bm_folds),
            "rec_dense_ptr_hits": int(out.rec_dense_ptr_hits),
            "p0_simd_rw_mode_used": int(out.p0_simd_rw_mode_used),
            "ipc_rec_batch_mode_used": int(out.ipc_rec_batch_mode_used),
            "telem_adapt_mode_used": int(out.telem_adapt_mode_used),
            "p0_simd_rw_batches": int(out.p0_simd_rw_batches),
            "ipc_batch_sectors": int(out.ipc_batch_sectors),
            "rec_chunk_hash_batches": int(out.rec_chunk_hash_batches),
            "telem_hot_asids": int(out.telem_hot_asids),
            "mask_rw_mode_used": int(out.mask_rw_mode_used),
            "rec_commute_mode_used": int(out.rec_commute_mode_used),
            "dense_hot_loop_mode_used": int(out.dense_hot_loop_mode_used),
            "mask_rw_tails": int(out.mask_rw_tails),
            "rec_commute_a_flushes": int(out.rec_commute_a_flushes),
            "rec_commute_p_flushes": int(out.rec_commute_p_flushes),
            "dense_hot_fast_ops": int(out.dense_hot_fast_ops),
        }
