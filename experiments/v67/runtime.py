"""GPU-Native OS v6.7 Runtime (`GNO-MICROKERNEL-E2E`) + Independent Pure-Python Microkernel Oracle."""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

MASK64 = 0xFFFFFFFFFFFFFFFF

MODE67_MAP = {
    "posix_ukernel": 0,
    "gno_ukernel_base": 1,
    "gno_ukernel_opt": 2,
}

WORKLOAD67_MAP = {
    "mixed_microkernel": 0,
    "tx_heavy": 1,
    "ai_display": 2,
}


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def _revoke_for_epoch(ep: int, num_epochs: int) -> int:
    q1 = (num_epochs // 4) - 1 if num_epochs >= 4 else 0
    q2 = (num_epochs // 2) - 1 if num_epochs >= 4 else 1
    q3 = ((3 * num_epochs) // 4) - 1 if num_epochs >= 4 else 2
    if ep == q1:
        return 3
    if ep == q2:
        return 5
    if ep == q3:
        return 7
    return 0


def _svc_for_req(wl_id: int, i: int) -> int:
    if wl_id == 1:
        m = i & 3
        if m < 3:
            return 0
        return 2 if ((i >> 2) & 1) else 1
    if wl_id == 2:
        return 2 if (i & 1) else 1
    m = i & 3
    if m in (0, 1):
        return 0
    return 1 if m == 2 else 2


def eval_microkernel_python_oracle(
    workload: str = "mixed_microkernel",
    n_reqs: int = 3072,
    seed: int = 4701,
    num_epochs: int = 8,
) -> Dict[str, int]:
    """Independent pure-Python scalar oracle for the 3-client -> 1-service-router microkernel."""
    wl_id = WORKLOAD67_MAP[workload] if isinstance(workload, str) else int(workload)
    num_clients = 3
    reqs_per_c = max(1, n_reqs // num_clients)
    ep_stride = max(1, reqs_per_c // num_epochs) if reqs_per_c >= num_epochs else max(1, reqs_per_c)

    tensor_w = [_splitmix64(((seed & 0xFFFFFFFF) << 32) | i) for i in range(4096)]
    kv_store: Dict[int, int] = {}
    fb = [0] * 4096
    kv_xor = 0
    tensor_xor = 0
    epoch_xor = 0
    served = 0
    committed_tx = 0
    aborted_tx = 0
    cap_faults = 0

    for c in range(num_clients):
        rng = _splitmix64((((seed + c) & 0xFFFFFFFF) << 32) ^ wl_id ^ 0x7B7B7B7B)
        revoked = set()
        ep_acc = 0
        ep_idx = 0
        for i in range(reqs_per_c):
            rng = _splitmix64((rng + i) & MASK64)
            svc = _svc_for_req(wl_id, i)
            cap_id = 2 + (i & 7)

            if svc == 0:
                abort_flag = 1 if (i & 3) == 3 else 0
                pairs = []
                for j in range(4):
                    rk = _splitmix64(rng ^ (j << 8))
                    local_k = (rk & 0x03FF) + 1
                    full_k = (c << 12) | local_k
                    val = _splitmix64(rk ^ full_k)
                    pairs.append((full_k, val))
                if cap_id in revoked:
                    cap_faults += 1
                else:
                    served += 1
                    if abort_flag:
                        aborted_tx += 1
                    else:
                        tx_h = 0
                        for k, v in pairs:
                            kv_store[k] = v
                            tx_h ^= _splitmix64(((k << 32) & MASK64) ^ v)
                        committed_tx += 1
                        kv_xor ^= tx_h
                        ep_acc ^= tx_h
            elif svc == 1:
                base_pix = c * 1024 + (rng & 0x3F0)
                s = _splitmix64(rng ^ 0xFBFB)
                frame = [_splitmix64((s + j) & MASK64) for j in range(16)]
                if cap_id in revoked:
                    cap_faults += 1
                else:
                    served += 1
                    fbh = 0
                    for j in range(16):
                        pix = (base_pix + j) & 4095
                        rgba = (frame[j] & 0xFFFFFFFF) | 0xFF000000
                        fb[pix] = rgba
                        fbh ^= _splitmix64(((pix << 32) & MASK64) | rgba)
                    ep_acc ^= fbh
            else:
                base_idx = rng & 0x0FF0
                bias = (rng >> 32) & 0xFFFFFFFF
                s = _splitmix64(rng ^ 0xA1A1)
                frame = [_splitmix64((s + j) & MASK64) for j in range(16)]
                if cap_id in revoked:
                    cap_faults += 1
                else:
                    served += 1
                    acc = 0
                    for j in range(16):
                        idx = (base_idx + j) & 4095
                        acc = (acc + tensor_w[idx] * frame[j] + bias) & MASK64
                    th = _splitmix64(acc ^ ((c << 32) & MASK64) ^ base_idx)
                    tensor_xor ^= th
                    ep_acc ^= th

            if ((i + 1) % ep_stride) == 0 and ep_idx < num_epochs:
                epoch_xor ^= _splitmix64(ep_acc ^ ((c << 32) & MASK64) ^ ep_idx)
                ep_acc = 0
                rc = _revoke_for_epoch(ep_idx, num_epochs)
                if rc > 0:
                    revoked.add(rc)
                ep_idx += 1

    fb_xor = 0
    for i, rgba in enumerate(fb):
        if rgba != 0:
            fb_xor ^= _splitmix64(((i << 32) & MASK64) | rgba)

    rec_xor = 0
    for k, v in kv_store.items():
        rec_xor ^= _splitmix64(((k << 32) & MASK64) ^ v)

    return {
        "kv_xor_64": kv_xor,
        "fb_xor_64": fb_xor,
        "tensor_xor_64": tensor_xor,
        "epoch_xor_64": epoch_xor,
        "recovered_xor_64": rec_xor,
        "reqs_sent": reqs_per_c * num_clients,
        "reqs_served": served,
        "committed_tx": committed_tx,
        "aborted_tx": aborted_tx,
        "cap_faults": cap_faults,
        "epochs_synced": num_epochs,
    }


class _GnoV67ConfigC(ctypes.Structure):
    _fields_ = [
        ("batch_size", ctypes.c_uint32),
        ("yield_after_spins", ctypes.c_uint32),
        ("use_simd", ctypes.c_uint32),
        ("num_epochs", ctypes.c_uint32),
    ]


class _GnoV67BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workload", ctypes.c_uint32),
        ("num_clients", ctypes.c_uint32),
        ("simd_width_bits", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("service_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("recover_us", ctypes.c_double),
        ("reqs_per_sec", ctypes.c_double),
        ("kv_xor_64", ctypes.c_uint64),
        ("fb_xor_64", ctypes.c_uint64),
        ("tensor_xor_64", ctypes.c_uint64),
        ("epoch_xor_64", ctypes.c_uint64),
        ("recovered_xor_64", ctypes.c_uint64),
        ("reqs_sent", ctypes.c_uint64),
        ("reqs_served", ctypes.c_uint64),
        ("committed_tx", ctypes.c_uint64),
        ("aborted_tx", ctypes.c_uint64),
        ("slot_direct_undos", ctypes.c_uint64),
        ("fb_pixels_blitted", ctypes.c_uint64),
        ("tensor_macs", ctypes.c_uint64),
        ("cap_faults", ctypes.c_uint64),
        ("epochs_synced", ctypes.c_uint64),
        ("ckpt_bytes_written", ctypes.c_uint64),
        ("ipc_copied_bytes", ctypes.c_uint64),
        ("hot_alloc_calls", ctypes.c_uint64),
        ("atomic_pubs", ctypes.c_uint64),
        ("yields_issued", ctypes.c_uint64),
    ]


_LIB67_CACHE = None
_BUILD67_DIR = None


def _load_v67_lib() -> ctypes.CDLL:
    global _LIB67_CACHE, _BUILD67_DIR
    if _LIB67_CACHE is not None:
        return _LIB67_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v67_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v67.h")
    h = hashlib.sha256()
    for p in (c_src, h_src):
        with open(p, "rb") as f:
            h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD67_DIR is None:
        _BUILD67_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD67_DIR.name, f"libgno_v67_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v67_run_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_GnoV67ConfigC), ctypes.POINTER(_GnoV67BenchResultC),
    ]
    lib.gno_v67_run_bench.restype = ctypes.c_int
    _LIB67_CACHE = lib
    return lib


class GnoV67Microkernel:
    """v6.7 Unified End-to-End Multi-Service GPU-Native Microkernel (`GNO-MICROKERNEL-E2E`)."""

    def __init__(self) -> None:
        self._lib = _load_v67_lib()

    def close(self) -> None:
        pass

    def run_bench(
        self,
        mode: str = "gno_ukernel_opt",
        workload: str = "mixed_microkernel",
        n_reqs: int = 24_576,
        seed: int = 4701,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = MODE67_MAP[mode] if isinstance(mode, str) else int(mode)
        wl_id = WORKLOAD67_MAP[workload] if isinstance(workload, str) else int(workload)
        c = config or {}
        is_opt = mode_id == 2
        cfg = _GnoV67ConfigC(
            batch_size=int(c.get("batch_size", 64 if is_opt else 1)),
            yield_after_spins=int(c.get("yield_after_spins", 256 if is_opt else 0)),
            use_simd=int(c.get("use_simd", 1 if is_opt else 0)),
            num_epochs=int(c.get("num_epochs", 8)),
        )
        out = _GnoV67BenchResultC()
        rc = self._lib.gno_v67_run_bench(
            mode_id, wl_id, int(n_reqs), int(seed), ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v67_run_bench failed rc={rc}")
        return {
            "mode": str(mode),
            "workload": str(workload),
            "num_clients": int(out.num_clients),
            "simd_width_bits": int(out.simd_width_bits),
            "elapsed_us": float(out.elapsed_us),
            "service_us": float(out.service_us),
            "ckpt_us": float(out.ckpt_us),
            "recover_us": float(out.recover_us),
            "reqs_per_sec": float(out.reqs_per_sec),
            "kv_xor_64": int(out.kv_xor_64),
            "fb_xor_64": int(out.fb_xor_64),
            "tensor_xor_64": int(out.tensor_xor_64),
            "epoch_xor_64": int(out.epoch_xor_64),
            "recovered_xor_64": int(out.recovered_xor_64),
            "reqs_sent": int(out.reqs_sent),
            "reqs_served": int(out.reqs_served),
            "committed_tx": int(out.committed_tx),
            "aborted_tx": int(out.aborted_tx),
            "slot_direct_undos": int(out.slot_direct_undos),
            "fb_pixels_blitted": int(out.fb_pixels_blitted),
            "tensor_macs": int(out.tensor_macs),
            "cap_faults": int(out.cap_faults),
            "epochs_synced": int(out.epochs_synced),
            "ckpt_bytes_written": int(out.ckpt_bytes_written),
            "ipc_copied_bytes": int(out.ipc_copied_bytes),
            "hot_alloc_calls": int(out.hot_alloc_calls),
            "atomic_pubs": int(out.atomic_pubs),
            "yields_issued": int(out.yields_issued),
        }


__all__ = [
    "GnoV67Microkernel",
    "eval_microkernel_python_oracle",
    "MODE67_MAP",
    "WORKLOAD67_MAP",
]
