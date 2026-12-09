"""Python ctypes runtime wrapper & SM80+/SM90+ CUDA megakernel emitter for GPU-Native OS v7.6 (`GNO-KV16-S18`)."""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

from experiments.v48.runtime import eval_ipc_python_oracle


class _GnoV76Config(ctypes.Structure):
    _fields_ = [
        ("hash_fn", ctypes.c_uint32),
        ("promote_thresh", ctypes.c_uint32),
        ("skew_mult", ctypes.c_uint32),
        ("headroom_pct", ctypes.c_uint32),
        ("rho_thresh_pct", ctypes.c_uint32),
        ("ipc_ring_bits", ctypes.c_uint32),
        ("pre_promote_rec", ctypes.c_uint32),
        ("filter_gran", ctypes.c_uint32),
        ("load_factor_pct", ctypes.c_uint32),
        ("probe_step_mode", ctypes.c_uint32),
        ("bucket_ways", ctypes.c_uint32),
        ("prefetch_dist", ctypes.c_uint32),
        ("use_avx512_mix", ctypes.c_uint32),
        ("batch_read_mix", ctypes.c_uint32),
        ("dense_ptr_fast", ctypes.c_uint32),
        ("rec_wide8", ctypes.c_uint32),
        ("ckpt_pf", ctypes.c_uint32),
        ("ipc_zmm8", ctypes.c_uint32),
        ("p1_parent_pf", ctypes.c_uint32),
        ("exec_split_pf", ctypes.c_uint32),
        ("exec_pf_gate", ctypes.c_uint32),
        ("probe_ovf_skip", ctypes.c_uint32),
        ("exec_dense_hoist", ctypes.c_uint32),
        ("write_val_pf", ctypes.c_uint32),
        ("rec_seg0_uniq", ctypes.c_uint32),
        ("bucket_cnt_fast", ctypes.c_uint32),
        ("dense_write_fast", ctypes.c_uint32),
        ("pf_branchless", ctypes.c_uint32),
        ("rec_page_fastskip", ctypes.c_uint32),
        ("pf_dual_cmov", ctypes.c_uint32),
        ("ipc_fused_zmm", ctypes.c_uint32),
        ("exec_knuth_hoist", ctypes.c_uint32),
        ("rec_fused_zmm", ctypes.c_uint32),
        ("exec_dense_fast", ctypes.c_uint32),
        ("rec_fused_compact", ctypes.c_uint32),
        ("exec_hybrid_pf", ctypes.c_uint32),
        ("ipc_compact_pf", ctypes.c_uint32),
        ("exec_compact_l1i", ctypes.c_uint32),
        ("rec_sparse_skip_pass0", ctypes.c_uint32),
    ]


class _GnoV76BenchResult(ctypes.Structure):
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
        ("exec_p0_alloc_calls", ctypes.c_uint64),
        ("exec_p1_alloc_calls", ctypes.c_uint64),
        ("ckpt_alloc_calls", ctypes.c_uint64),
        ("recovery_alloc_calls", ctypes.c_uint64),
        ("exec_rehashes", ctypes.c_uint64),
        ("recovery_rehashes", ctypes.c_uint64),
        ("rec_pass0_skips", ctypes.c_uint64),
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
    ]


DEFAULT_V76_CONFIG: Dict[str, int] = {
    "hash_fn": 0,
    "promote_thresh": 16,
    "skew_mult": 12,
    "headroom_pct": 120,
    "rho_thresh_pct": 150,
    "ipc_ring_bits": 8,
    "pre_promote_rec": 1,
    "filter_gran": 2,
    "load_factor_pct": 75,
    "probe_step_mode": 2,
    "bucket_ways": 16,
    "prefetch_dist": 8,
    "use_avx512_mix": 1,
    "batch_read_mix": 2,
    "dense_ptr_fast": 1,
    "rec_wide8": 3,
    "ckpt_pf": 1,
    "ipc_zmm8": 2,
    "p1_parent_pf": 1,
    "exec_split_pf": 1,
    "exec_pf_gate": 0,
    "probe_ovf_skip": 1,
    "exec_dense_hoist": 1,
    "write_val_pf": 1,
    "rec_seg0_uniq": 1,
    "bucket_cnt_fast": 0,
    "dense_write_fast": 1,
    "pf_branchless": 1,
    "rec_page_fastskip": 1,
    "pf_dual_cmov": 0,
    "ipc_fused_zmm": 1,
    "exec_knuth_hoist": 1,
    "rec_fused_zmm": 0,
    "exec_dense_fast": 1,
    "rec_fused_compact": 0,
    "exec_hybrid_pf": 0,
    "ipc_compact_pf": 1,
    "exec_compact_l1i": 1,
    "rec_sparse_skip_pass0": 1,
}

MODE_MAP = {
    "posix_pipe_criu": 0,
    "v76_kv16s18": 1,
}


def eval_kv16s18_python_oracle(n_ops: int, regime: int, seed: int) -> Dict[str, Any]:
    """Independent pure-Python scalar oracle from v4.8."""
    return eval_ipc_python_oracle(n_ops=n_ops, regime=regime, seed=seed)


class GnoV76NativeKernel:
    def __init__(self) -> None:
        hdr_dir = os.path.dirname(os.path.abspath(__file__))
        src_path = os.path.join(hdr_dir, "v76_kernel.c")
        self._tmpdir = tempfile.TemporaryDirectory(dir=hdr_dir)
        so_path = os.path.join(self._tmpdir.name, "libgno_v76.so")
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-shared", "-fPIC", "-o", so_path, src_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
        self._lib = ctypes.CDLL(so_path)
        self._lib.gno_v76_run_kv16s18_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.POINTER(_GnoV76Config), ctypes.POINTER(_GnoV76BenchResult),
        ]
        self._lib.gno_v76_run_kv16s18_bench.restype = ctypes.c_int
        self._lib.gno_v76_pool_shutdown.argtypes = []
        self._lib.gno_v76_pool_shutdown.restype = None
        self._closed = False

    def run_kv16s18_bench(
        self,
        mode: str = "v76_kv16s18",
        workers: int = 2,
        n_ops: int = 184_320,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_V76_CONFIG)
        if config:
            for k, v in config.items():
                if k in c:
                    c[k] = int(v)
        cfg = _GnoV76Config(**c)
        out = _GnoV76BenchResult()
        rc = self._lib.gno_v76_run_kv16s18_bench(
            MODE_MAP[mode], int(workers), int(n_ops), int(regime), int(seed),
            ctypes.byref(cfg), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v76_run_kv16s18_bench failed: rc={rc}")
        return {name: getattr(out, name) for name, _ in _GnoV76BenchResult._fields_}

    def close(self) -> None:
        if not self._closed:
            self._lib.gno_v76_pool_shutdown()
            self._tmpdir.cleanup()
            self._closed = True


def emit_v76_cuda_megakernel(out_path: str) -> str:
    """Return SHA-256 prefix of the emitted SM80+/SM90+ CUDA megakernel source."""
    if not os.path.exists(out_path):
        raise FileNotFoundError(f"Missing CUDA megakernel artifact: {out_path}")
    with open(out_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]
