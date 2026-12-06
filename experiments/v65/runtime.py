"""GPU-Native OS v6.5 Runtime (`GNO-XACTOR-IPC`) + Independent Pure-Python Scalar Oracle."""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

MASK64 = 0xFFFFFFFFFFFFFFFF

MODE65_MAP = {
    "posix_pipe": 0,
    "posix_mutex": 1,
    "gno_lf_ring": 2,
}

WORKLOAD65_MAP = {
    "spsc_pipe": 0,
    "epoch_revoke": 1,
    "bidir_rpc": 2,
}


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def _revoke_cap_for_epoch(wl_id: int, epoch_idx: int, num_epochs: int) -> int:
    if wl_id in (0, 2):
        return 3 if epoch_idx == (num_epochs // 2) - 1 else 0
    q1 = (num_epochs // 4) - 1 if num_epochs >= 4 else 0
    q2 = (num_epochs // 2) - 1 if num_epochs >= 4 else 1
    q3 = ((3 * num_epochs) // 4) - 1 if num_epochs >= 4 else 2
    if epoch_idx == q1:
        return 3
    if epoch_idx == q2:
        return 5
    if epoch_idx == q3:
        return 7
    return 0


def eval_xactor_python_oracle(
    workload: str = "spsc_pipe",
    n_msgs: int = 2048,
    seed: int = 4501,
    slice_len: int = 16,
    num_epochs: int = 8,
) -> Dict[str, int]:
    """Independent pure-Python scalar oracle with exact 64-bit integer arithmetic."""
    wl_id = WORKLOAD65_MAP[workload] if isinstance(workload, str) else int(workload)
    is_rpc = wl_id == 2
    epoch_stride = max(1, n_msgs // num_epochs) if n_msgs >= num_epochs else max(1, n_msgs)

    rng = _splitmix64(((seed & 0xFFFFFFFF) << 32) ^ wl_id ^ 0x5A5A5A5A)
    revoked = set()
    ipc_xor = 0
    rpc_xor = 0
    epoch_xor = 0
    epoch_acc = 0
    delivered = 0
    faults = 0
    epochs_synced = 0
    epoch_idx = 0

    for i in range(n_msgs):
        rng = _splitmix64((rng + i) & MASK64)
        base_key = (rng & 0x0FFF) + 1
        cap_id = 2 + (i & 7)
        msg_seed = _splitmix64(rng ^ ((base_key << 16) & MASK64))

        payload = [_splitmix64((msg_seed + j) & MASK64) for j in range(slice_len)]

        if cap_id in revoked:
            faults += 1
        else:
            cid_hi = (cap_id << 40) & MASK64
            acc = 0
            for j in range(slice_len):
                acc ^= _splitmix64(cid_hi | (base_key + j)) ^ payload[j]
            ipc_xor ^= acc
            epoch_acc ^= acc
            delivered += 1
            if is_rpc:
                resp = [
                    ((payload[j] * 0x9E3779B97F4A7C15) + (j ^ cap_id)) & MASK64
                    for j in range(slice_len)
                ]
                r_acc = 0
                for j in range(slice_len):
                    r_acc ^= _splitmix64(cid_hi | (base_key + j)) ^ resp[j]
                rpc_xor ^= r_acc

        if ((i + 1) % epoch_stride) == 0 and epoch_idx < num_epochs:
            epoch_xor ^= _splitmix64(epoch_acc ^ epoch_idx)
            epoch_acc = 0
            epochs_synced += 1
            rcap = _revoke_cap_for_epoch(wl_id, epoch_idx, num_epochs)
            if rcap > 0:
                revoked.add(rcap)
            epoch_idx += 1

    return {
        "ipc_xor_64": ipc_xor,
        "rpc_xor_64": rpc_xor,
        "epoch_xor_64": epoch_xor,
        "msgs_sent": n_msgs,
        "msgs_delivered": delivered,
        "cap_faults": faults,
        "epochs_synced": epochs_synced,
    }


class _GnoV65ConfigC(ctypes.Structure):
    _fields_ = [
        ("ring_size", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("slice_len", ctypes.c_uint32),
        ("num_epochs", ctypes.c_uint32),
        ("spin_pause", ctypes.c_uint32),
        ("use_simd_payload", ctypes.c_uint32),
    ]


class _GnoV65BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workload", ctypes.c_uint32),
        ("ring_size", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("slice_len", ctypes.c_uint32),
        ("simd_width_bits", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("msgs_per_sec", ctypes.c_double),
        ("effective_gb_per_sec", ctypes.c_double),
        ("ipc_xor_64", ctypes.c_uint64),
        ("rpc_xor_64", ctypes.c_uint64),
        ("epoch_xor_64", ctypes.c_uint64),
        ("msgs_sent", ctypes.c_uint64),
        ("msgs_delivered", ctypes.c_uint64),
        ("cap_faults", ctypes.c_uint64),
        ("epochs_synced", ctypes.c_uint64),
        ("payload_copied_bytes", ctypes.c_uint64),
        ("syscalls_issued", ctypes.c_uint64),
        ("atomic_pubs", ctypes.c_uint64),
        ("hot_alloc_calls", ctypes.c_uint64),
        ("spin_waits", ctypes.c_uint64),
    ]


_LIB65_CACHE = None
_BUILD65_DIR = None


def _load_v65_lib() -> ctypes.CDLL:
    global _LIB65_CACHE, _BUILD65_DIR
    if _LIB65_CACHE is not None:
        return _LIB65_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v65_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v65.h")
    h = hashlib.sha256()
    for p in (c_src, h_src):
        with open(p, "rb") as f:
            h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD65_DIR is None:
        _BUILD65_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD65_DIR.name, f"libgno_v65_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v65_run_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_GnoV65ConfigC), ctypes.POINTER(_GnoV65BenchResultC),
    ]
    lib.gno_v65_run_bench.restype = ctypes.c_int
    _LIB65_CACHE = lib
    return lib


class GnoV65XActorKernel:
    """v6.5 Cross-Actor Lock-Free Capability IPC Kernel (`GNO-XACTOR-IPC`)."""

    def __init__(self) -> None:
        self._lib = _load_v65_lib()

    def close(self) -> None:
        pass

    def run_bench(
        self,
        mode: str = "gno_lf_ring",
        workload: str = "spsc_pipe",
        n_msgs: int = 32_768,
        seed: int = 4501,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = MODE65_MAP[mode] if isinstance(mode, str) else int(mode)
        wl_id = WORKLOAD65_MAP[workload] if isinstance(workload, str) else int(workload)
        c = config or {}
        cfg = _GnoV65ConfigC(
            ring_size=int(c.get("ring_size", 1024)),
            batch_size=int(c.get("batch_size", 16)),
            slice_len=int(c.get("slice_len", 16)),
            num_epochs=int(c.get("num_epochs", 8)),
            spin_pause=int(c.get("spin_pause", 1)),
            use_simd_payload=int(c.get("use_simd_payload", 1)),
        )
        out = _GnoV65BenchResultC()
        rc = self._lib.gno_v65_run_bench(
            mode_id, wl_id, int(n_msgs), int(seed), ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v65_run_bench failed rc={rc}")
        return {
            "mode": str(mode),
            "workload": str(workload),
            "ring_size": int(out.ring_size),
            "batch_size": int(out.batch_size),
            "slice_len": int(out.slice_len),
            "simd_width_bits": int(out.simd_width_bits),
            "elapsed_us": float(out.elapsed_us),
            "msgs_per_sec": float(out.msgs_per_sec),
            "effective_gb_per_sec": float(out.effective_gb_per_sec),
            "ipc_xor_64": int(out.ipc_xor_64),
            "rpc_xor_64": int(out.rpc_xor_64),
            "epoch_xor_64": int(out.epoch_xor_64),
            "msgs_sent": int(out.msgs_sent),
            "msgs_delivered": int(out.msgs_delivered),
            "cap_faults": int(out.cap_faults),
            "epochs_synced": int(out.epochs_synced),
            "payload_copied_bytes": int(out.payload_copied_bytes),
            "syscalls_issued": int(out.syscalls_issued),
            "atomic_pubs": int(out.atomic_pubs),
            "hot_alloc_calls": int(out.hot_alloc_calls),
            "spin_waits": int(out.spin_waits),
        }


__all__ = [
    "GnoV65XActorKernel",
    "eval_xactor_python_oracle",
    "MODE65_MAP",
    "WORKLOAD65_MAP",
]
