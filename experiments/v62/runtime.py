"""GPU-Native OS v6.2 Runtime (`GNO-UNI-OPT`)."""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional, Sequence

from experiments.v61.runtime import (
    WORKLOAD61_MAP,
    eval_program_python_oracle,
    eval_uni_python_oracle,
    pack_insn,
)

MODE62_MAP = {
    "posix_emu": 0,
    "v61_base": 1,
    "v62_opt": 2,
}


class _GnoV62ConfigC(ctypes.Structure):
    _fields_ = [
        ("num_buckets", ctypes.c_uint32),
        ("probe_quad", ctypes.c_uint32),
        ("use_key_filter", ctypes.c_uint32),
        ("use_rev_rec", ctypes.c_uint32),
        ("use_vec_tensor", ctypes.c_uint32),
        ("use_threaded", ctypes.c_uint32),
        ("num_epochs", ctypes.c_uint32),
    ]


class _GnoV62BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workload", ctypes.c_uint32),
        ("n_insns", ctypes.c_uint32),
        ("simd_width_bits", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("ipc_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("recover_us", ctypes.c_double),
        ("m_insns_per_sec", ctypes.c_double),
        ("kv_xor_64", ctypes.c_uint64),
        ("ipc_xor_64", ctypes.c_uint64),
        ("fb_xor_64", ctypes.c_uint64),
        ("tensor_xor_64", ctypes.c_uint64),
        ("recovered_xor_64", ctypes.c_uint64),
        ("committed_tx", ctypes.c_uint64),
        ("aborted_tx", ctypes.c_uint64),
        ("committed_writes", ctypes.c_uint64),
        ("slot_direct_undos", ctypes.c_uint64),
        ("ipc_msgs_delivered", ctypes.c_uint64),
        ("ipc_payload_copied_bytes", ctypes.c_uint64),
        ("cap_faults", ctypes.c_uint64),
        ("fb_pixels_written", ctypes.c_uint64),
        ("tensor_macs", ctypes.c_uint64),
        ("ckpt_bytes_written", ctypes.c_uint64),
        ("hot_alloc_calls", ctypes.c_uint64),
        ("filter_probes_skipped", ctypes.c_uint64),
        ("rev_rec_dups_skipped", ctypes.c_uint64),
        ("bucket_overflows", ctypes.c_uint64),
    ]


_LIB62_CACHE = None
_BUILD62_DIR = None


def _load_v62_lib() -> ctypes.CDLL:
    global _LIB62_CACHE, _BUILD62_DIR
    if _LIB62_CACHE is not None:
        return _LIB62_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v62_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v62.h")
    h = hashlib.sha256()
    for p in (c_src, h_src):
        with open(p, "rb") as f:
            h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD62_DIR is None:
        _BUILD62_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD62_DIR.name, f"libgno_v62_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v62_run_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_GnoV62ConfigC), ctypes.POINTER(_GnoV62BenchResultC),
    ]
    lib.gno_v62_run_bench.restype = ctypes.c_int
    lib.gno_v62_exec_program.argtypes = [
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_GnoV62ConfigC), ctypes.POINTER(_GnoV62BenchResultC),
    ]
    lib.gno_v62_exec_program.restype = ctypes.c_int
    _LIB62_CACHE = lib
    return lib


def _res62_to_dict(out: _GnoV62BenchResultC, mode: str, workload: str) -> Dict[str, Any]:
    return {
        "mode": mode,
        "workload": workload,
        "n_insns": int(out.n_insns),
        "simd_width_bits": int(out.simd_width_bits),
        "elapsed_us": float(out.elapsed_us),
        "exec_us": float(out.exec_us),
        "ipc_us": float(out.ipc_us),
        "ckpt_us": float(out.ckpt_us),
        "recover_us": float(out.recover_us),
        "m_insns_per_sec": float(out.m_insns_per_sec),
        "kv_xor_64": int(out.kv_xor_64),
        "ipc_xor_64": int(out.ipc_xor_64),
        "fb_xor_64": int(out.fb_xor_64),
        "tensor_xor_64": int(out.tensor_xor_64),
        "recovered_xor_64": int(out.recovered_xor_64),
        "committed_tx": int(out.committed_tx),
        "aborted_tx": int(out.aborted_tx),
        "committed_writes": int(out.committed_writes),
        "slot_direct_undos": int(out.slot_direct_undos),
        "ipc_msgs_delivered": int(out.ipc_msgs_delivered),
        "ipc_payload_copied_bytes": int(out.ipc_payload_copied_bytes),
        "cap_faults": int(out.cap_faults),
        "fb_pixels_written": int(out.fb_pixels_written),
        "tensor_macs": int(out.tensor_macs),
        "ckpt_bytes_written": int(out.ckpt_bytes_written),
        "hot_alloc_calls": int(out.hot_alloc_calls),
        "filter_probes_skipped": int(out.filter_probes_skipped),
        "rev_rec_dups_skipped": int(out.rev_rec_dups_skipped),
        "bucket_overflows": int(out.bucket_overflows),
    }


class GnoV62NativeKernel:
    """v6.2 Optimized Universal GPU-Native OS Kernel (`GNO-UNI-OPT`)."""

    def __init__(self) -> None:
        self._lib = _load_v62_lib()

    def close(self) -> None:
        pass

    def run_opt_bench(
        self,
        mode: str = "v62_opt",
        workload: str = "mixed_os",
        n_ops: int = 32_768,
        seed: int = 4201,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = MODE62_MAP[mode] if isinstance(mode, str) else int(mode)
        wl_id = WORKLOAD61_MAP[workload] if isinstance(workload, str) else int(workload)
        c = config or {}
        cfg = _GnoV62ConfigC(
            num_buckets=int(c.get("num_buckets", 1024)),
            probe_quad=int(c.get("probe_quad", 0)),
            use_key_filter=int(c.get("use_key_filter", 1)),
            use_rev_rec=int(c.get("use_rev_rec", 1)),
            use_vec_tensor=int(c.get("use_vec_tensor", 1)),
            use_threaded=int(c.get("use_threaded", 1)),
            num_epochs=int(c.get("num_epochs", 8)),
        )
        out = _GnoV62BenchResultC()
        rc = self._lib.gno_v62_run_bench(
            mode_id, wl_id, int(n_ops), int(seed), ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v62_run_bench failed rc={rc}")
        return _res62_to_dict(out, mode=str(mode), workload=str(workload))

    def exec_program(
        self,
        insns: Sequence[int],
        mode: str = "v62_opt",
        seed: int = 4201,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = MODE62_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoV62ConfigC(
            num_buckets=int(c.get("num_buckets", 1024)),
            probe_quad=int(c.get("probe_quad", 0)),
            use_key_filter=int(c.get("use_key_filter", 1)),
            use_rev_rec=int(c.get("use_rev_rec", 1)),
            use_vec_tensor=int(c.get("use_vec_tensor", 1)),
            use_threaded=int(c.get("use_threaded", 1)),
            num_epochs=int(c.get("num_epochs", 8)),
        )
        arr = (ctypes.c_uint64 * len(insns))(*insns)
        out = _GnoV62BenchResultC()
        rc = self._lib.gno_v62_exec_program(
            mode_id, arr, len(insns), int(seed), ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v62_exec_program failed rc={rc}")
        return _res62_to_dict(out, mode=str(mode), workload="custom_program")


__all__ = [
    "GnoV62NativeKernel",
    "eval_uni_python_oracle",
    "eval_program_python_oracle",
    "pack_insn",
]
