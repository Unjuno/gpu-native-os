"""GPU-Native OS v6.1 Runtime (`GNO-UNI`):
First-Principles Universal GPU-Native OS Kernel with GNO-ISA v2 Bytecode VM,
Unified Capability Arena Fabric (KV + Zero-Copy IPC + Direct Framebuffer + Tensor Compute),
Independent Pure-Python Scalar Oracle, and Portable C11/AVX-512 + CUDA + WebGPU WGSL Backends.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence

try:
    from experiments.v59.runtime import GnoV59NativeKernel as _BaseKernel
except Exception:
    class _BaseKernel:
        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass


MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1

GNO_OP_NOP = 0x00
GNO_OP_MOVI = 0x01
GNO_OP_ADD = 0x02
GNO_OP_SUB = 0x03
GNO_OP_MUL = 0x04
GNO_OP_XOR = 0x05
GNO_OP_SHL = 0x06
GNO_OP_SHR = 0x07
GNO_OP_MIX64 = 0x08
GNO_OP_TX_BEGIN = 0x10
GNO_OP_TX_COMMIT = 0x11
GNO_OP_TX_ABORT = 0x12
GNO_OP_KV_PUT = 0x20
GNO_OP_KV_GET = 0x21
GNO_OP_IPC_SEND = 0x30
GNO_OP_IPC_RECV = 0x31
GNO_OP_CAP_REVOKE = 0x32
GNO_OP_FB_PLOT = 0x40
GNO_OP_TENSOR_MAC = 0x50
GNO_OP_EPOCH_SNAP = 0x60
GNO_OP_HALT = 0xFF

GNO_CAP_READ = 1 << 0
GNO_CAP_WRITE = 1 << 1
GNO_CAP_IPC = 1 << 2
GNO_CAP_FB = 1 << 3
GNO_CAP_TENSOR = 1 << 4
GNO_CAP_GRANT = 1 << 5

MODE61_MAP = {
    "posix_emu": 0,
    "uni_scalar": 1,
    "uni_simd16": 2,
}

WORKLOAD61_MAP = {
    "tx_kv": 0,
    "ipc_pipe": 1,
    "fb_render": 2,
    "tensor_svc": 3,
    "mixed_os": 4,
}


def pack_insn(
    op: int, rd: int = 0, rs1: int = 0, rs2: int = 0, cap_id: int = 0, imm32: int = 0
) -> int:
    """Pack one 64-bit GNO-ISA v2 instruction word."""
    return (
        ((op & 0xFF) << 56)
        | ((rd & 0xF) << 52)
        | ((rs1 & 0xF) << 48)
        | ((rs2 & 0xF) << 44)
        | ((cap_id & 0xFFF) << 32)
        | (imm32 & 0xFFFFFFFF)
    )


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def _norm_key(raw: int) -> int:
    k = raw & 0x7FFFFFFF
    return 1 if k == 0 else k


def compile_workload_program_py(
    workload: int, n_ops: int, seed: int, num_epochs: int = 8
) -> List[int]:
    """Pure-Python equivalent of the C workload compiler for independent oracle verification."""
    prog: List[int] = []
    rng = _splitmix64(((seed << 32) ^ workload ^ 0xA5A5A5A5) & MASK64)
    epoch_stride = (n_ops // num_epochs) if (num_epochs > 0 and n_ops >= num_epochs) else n_ops
    if epoch_stride == 0:
        epoch_stride = 1

    for i in range(n_ops):
        rng = _splitmix64((rng + i) & MASK64)
        sub = (i & 3) if workload == 4 else workload

        if sub == 0:  # tx_kv
            key = (rng & 0x1FFF) + 1
            val_lo = (rng >> 32) & MASK32
            if (i & 7) == 0:
                prog.append(pack_insn(GNO_OP_TX_BEGIN))
            prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=key))
            prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=val_lo))
            prog.append(pack_insn(GNO_OP_MIX64, rd=2, rs1=2, imm32=key))
            if (i & 3) != 3:
                prog.append(pack_insn(GNO_OP_KV_PUT, rs1=1, rs2=2, cap_id=1))
            else:
                prog.append(pack_insn(GNO_OP_KV_GET, rd=3, rs1=1, cap_id=1))
            if (i & 7) == 7:
                if (i & 31) == 31:
                    prog.append(pack_insn(GNO_OP_TX_ABORT))
                else:
                    prog.append(pack_insn(GNO_OP_TX_COMMIT))
        elif sub == 1:  # ipc_pipe
            base_k = (rng & 0x0FFF) + 1
            val_lo = (rng >> 32) & MASK32
            cap_id = 2 + (i & 7)
            prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=base_k))
            prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=val_lo))
            prog.append(pack_insn(GNO_OP_KV_PUT, rs1=1, rs2=2, cap_id=1))
            prog.append(pack_insn(GNO_OP_IPC_SEND, rs1=1, cap_id=cap_id, imm32=16))
            if i == (n_ops // 2):
                prog.append(pack_insn(GNO_OP_CAP_REVOKE, cap_id=3))
            prog.append(pack_insn(GNO_OP_IPC_RECV, rd=4))
        elif sub == 2:  # fb_render
            pix = rng & 4095
            rgba = ((rng >> 32) & MASK32) | 0xFF000000
            prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=pix))
            prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=rgba))
            prog.append(pack_insn(GNO_OP_FB_PLOT, rs1=1, rs2=2, cap_id=10))
        else:  # tensor_svc
            base_i = rng & 4095
            bias = (rng >> 32) & MASK32
            prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=base_i))
            prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=bias))
            prog.append(pack_insn(GNO_OP_TENSOR_MAC, rd=5, rs1=1, rs2=2, cap_id=11, imm32=32))

        if ((i + 1) % epoch_stride) == 0:
            prog.append(pack_insn(GNO_OP_TX_COMMIT))
            prog.append(pack_insn(GNO_OP_EPOCH_SNAP))

    prog.append(pack_insn(GNO_OP_TX_COMMIT))
    prog.append(pack_insn(GNO_OP_EPOCH_SNAP))
    prog.append(pack_insn(GNO_OP_HALT))
    return prog


def eval_program_python_oracle(insns: Sequence[int], seed: int = 4101) -> Dict[str, int]:
    """Independent pure-Python scalar oracle executing GNO-ISA v2 with exact 64-bit semantics."""
    kv: Dict[int, int] = {}
    dirty_keys: set = set()
    ckpt_log: List[tuple] = []
    fb: Dict[int, int] = {}
    tensor_a = [_splitmix64(((seed << 32) | i) & MASK64) for i in range(4096)]
    tensor_b = [_splitmix64(((seed << 32) | (i + 0x10000)) & MASK64) for i in range(4096)]
    caps = [
        {"perms": 0x3F, "gen_tag": 1, "revoked": 0}
        for _ in range(256)
    ]
    regs = [0] * 16
    ipc_q: List[tuple] = []
    ipc_head = 0
    in_tx = False
    undo_stack: List[tuple] = []

    kv_xor = 0
    ipc_xor = 0
    tensor_xor = 0
    committed_tx = 0
    aborted_tx = 0
    committed_writes = 0
    cap_faults = 0
    ipc_msgs_delivered = 0
    fb_pixels_written = 0
    tensor_macs = 0

    for insn in insns:
        op = (insn >> 56) & 0xFF
        rd = (insn >> 52) & 0xF
        rs1 = (insn >> 48) & 0xF
        rs2 = (insn >> 44) & 0xF
        cid = (insn >> 32) & 0xFFF
        imm = insn & MASK32

        if op == GNO_OP_HALT:
            break
        elif op == GNO_OP_NOP:
            pass
        elif op == GNO_OP_MOVI:
            regs[rd] = imm
        elif op == GNO_OP_ADD:
            regs[rd] = (regs[rs1] + regs[rs2]) & MASK64
        elif op == GNO_OP_SUB:
            regs[rd] = (regs[rs1] - regs[rs2]) & MASK64
        elif op == GNO_OP_MUL:
            regs[rd] = (regs[rs1] * regs[rs2]) & MASK64
        elif op == GNO_OP_XOR:
            regs[rd] = (regs[rs1] ^ regs[rs2]) & MASK64
        elif op == GNO_OP_SHL:
            regs[rd] = (regs[rs1] << (imm & 63)) & MASK64
        elif op == GNO_OP_SHR:
            regs[rd] = (regs[rs1] >> (imm & 63)) & MASK64
        elif op == GNO_OP_MIX64:
            regs[rd] = _splitmix64((regs[rs1] ^ imm) & MASK64)
        elif op == GNO_OP_TX_BEGIN:
            in_tx = True
            undo_stack.clear()
        elif op == GNO_OP_TX_COMMIT:
            if in_tx:
                committed_tx += 1
                committed_writes += len(undo_stack)
                undo_stack.clear()
                in_tx = False
        elif op == GNO_OP_TX_ABORT:
            if in_tx:
                for key, existed, old_val, was_dirty in reversed(undo_stack):
                    if existed:
                        kv[key] = old_val
                    else:
                        kv.pop(key, None)
                    if not was_dirty:
                        dirty_keys.discard(key)
                aborted_tx += 1
                undo_stack.clear()
                in_tx = False
        elif op == GNO_OP_KV_PUT:
            if cid >= 256 or caps[cid]["revoked"] or not (caps[cid]["perms"] & GNO_CAP_WRITE):
                cap_faults += 1
                continue
            key = _norm_key(regs[rs1])
            val = regs[rs2] & MASK64
            if in_tx:
                existed = key in kv
                old_val = kv.get(key, 0)
                was_dirty = key in dirty_keys
                undo_stack.append((key, existed, old_val, was_dirty))
            else:
                committed_writes += 1
            kv[key] = val
            dirty_keys.add(key)
        elif op == GNO_OP_KV_GET:
            if cid >= 256 or caps[cid]["revoked"] or not (caps[cid]["perms"] & GNO_CAP_READ):
                cap_faults += 1
                regs[rd] = 0
                continue
            key = _norm_key(regs[rs1])
            v = kv.get(key, _splitmix64(key))
            regs[rd] = v
            kv_xor ^= _splitmix64(((key << 32) ^ v) & MASK64)
        elif op == GNO_OP_IPC_SEND:
            if cid >= 256 or caps[cid]["revoked"] or not (caps[cid]["perms"] & GNO_CAP_IPC):
                cap_faults += 1
                continue
            base_k = _norm_key(regs[rs1])
            slen = 1 if imm == 0 else imm
            ipc_q.append((cid, caps[cid]["gen_tag"], base_k, slen))
        elif op == GNO_OP_IPC_RECV:
            if ipc_head >= len(ipc_q):
                regs[rd] = 0
                continue
            m_cid, m_gen, base_k, slen = ipc_q[ipc_head]
            ipc_head += 1
            if (
                m_cid >= 256
                or caps[m_cid]["revoked"]
                or caps[m_cid]["gen_tag"] != m_gen
                or not (caps[m_cid]["perms"] & GNO_CAP_READ)
            ):
                cap_faults += 1
                regs[rd] = 0
                continue
            acc = 0
            for j in range(slen):
                k = _norm_key(base_k + j)
                v = kv.get(k, _splitmix64(k))
                acc ^= (_splitmix64(((m_cid << 40) | k) & MASK64) ^ v) & MASK64
            regs[rd] = acc
            ipc_xor ^= acc
            ipc_msgs_delivered += 1
        elif op == GNO_OP_CAP_REVOKE:
            if cid < 256:
                caps[cid]["revoked"] = 1
                caps[cid]["gen_tag"] += 1
        elif op == GNO_OP_FB_PLOT:
            if cid >= 256 or caps[cid]["revoked"] or not (caps[cid]["perms"] & GNO_CAP_FB):
                cap_faults += 1
                continue
            pix = regs[rs1] & 4095
            rgba = regs[rs2] & MASK32
            fb[pix] = rgba
            fb_pixels_written += 1
        elif op == GNO_OP_TENSOR_MAC:
            if cid >= 256 or caps[cid]["revoked"] or not (caps[cid]["perms"] & GNO_CAP_TENSOR):
                cap_faults += 1
                continue
            base_i = regs[rs1] & 4095
            slen = 1 if imm == 0 else imm
            acc = regs[rd]
            bias = regs[rs2]
            for j in range(slen):
                idx = (base_i + j) & 4095
                acc = (acc + ((tensor_a[idx] * tensor_b[idx]) & MASK64) + bias) & MASK64
            regs[rd] = acc
            tensor_xor ^= _splitmix64((acc ^ base_i) & MASK64)
            tensor_macs += slen
        elif op == GNO_OP_EPOCH_SNAP:
            for k in list(dirty_keys):
                if k in kv:
                    ckpt_log.append((k, kv[k]))
            dirty_keys.clear()

    fb_xor = 0
    for pix, rgba in fb.items():
        if rgba != 0:
            fb_xor ^= _splitmix64(((pix << 32) | rgba) & MASK64)

    rec_kv: Dict[int, int] = {}
    for k, v in ckpt_log:
        rec_kv[k] = v
    rec_xor = 0
    for k, v in rec_kv.items():
        rec_xor ^= _splitmix64(((k << 32) ^ v) & MASK64)

    return {
        "kv_xor_64": kv_xor,
        "ipc_xor_64": ipc_xor,
        "fb_xor_64": fb_xor,
        "tensor_xor_64": tensor_xor,
        "recovered_xor_64": rec_xor,
        "committed_tx": committed_tx,
        "aborted_tx": aborted_tx,
        "committed_writes": committed_writes,
        "ipc_msgs_delivered": ipc_msgs_delivered,
        "cap_faults": cap_faults,
        "fb_pixels_written": fb_pixels_written,
        "tensor_macs": tensor_macs,
    }


def eval_uni_python_oracle(
    workload: str = "mixed_os", n_ops: int = 4096, seed: int = 4101, num_epochs: int = 8
) -> Dict[str, int]:
    wl_id = WORKLOAD61_MAP[workload] if isinstance(workload, str) else int(workload)
    prog = compile_workload_program_py(wl_id, n_ops=n_ops, seed=seed, num_epochs=num_epochs)
    return eval_program_python_oracle(prog, seed=seed)


class _GnoV61ConfigC(ctypes.Structure):
    _fields_ = [
        ("num_actors", ctypes.c_uint32),
        ("num_buckets", ctypes.c_uint32),
        ("probe_quad", ctypes.c_uint32),
        ("num_epochs", ctypes.c_uint32),
        ("workers", ctypes.c_uint32),
    ]


class _GnoV61BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workload", ctypes.c_uint32),
        ("num_actors", ctypes.c_uint32),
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
        ("bucket_overflows", ctypes.c_uint64),
    ]


_LIB61_CACHE = None
_BUILD61_DIR = None


def _load_v61_lib() -> ctypes.CDLL:
    global _LIB61_CACHE, _BUILD61_DIR
    if _LIB61_CACHE is not None:
        return _LIB61_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v61_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v61.h")
    h = hashlib.sha256()
    for p in (c_src, h_src):
        with open(p, "rb") as f:
            h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD61_DIR is None:
        _BUILD61_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD61_DIR.name, f"libgno_v61_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v61_run_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_GnoV61ConfigC), ctypes.POINTER(_GnoV61BenchResultC),
    ]
    lib.gno_v61_run_bench.restype = ctypes.c_int
    lib.gno_v61_exec_program.argtypes = [
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_GnoV61ConfigC), ctypes.POINTER(_GnoV61BenchResultC),
    ]
    lib.gno_v61_exec_program.restype = ctypes.c_int
    _LIB61_CACHE = lib
    return lib


def _res_to_dict(out: _GnoV61BenchResultC, mode: str, workload: str) -> Dict[str, Any]:
    return {
        "mode": mode,
        "workload": workload,
        "num_actors": int(out.num_actors),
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
        "bucket_overflows": int(out.bucket_overflows),
    }


def get_backend_digests() -> Dict[str, str]:
    """Return SHA-256 prefixes for all 3 portable v6.1 kernel backends."""
    base = os.path.dirname(os.path.abspath(__file__))
    files = {
        "c11_simd": os.path.join(base, "v61_kernel.c"),
        "cuda_sm70_sm90": os.path.join(base, "gno_v61_uni_megakernel.cu"),
        "webgpu_wgsl": os.path.join(base, "gno_v61_uni_kernel.wgsl"),
    }
    digests: Dict[str, str] = {}
    for k, path in files.items():
        with open(path, "rb") as f:
            digests[k] = hashlib.sha256(f.read()).hexdigest()[:12]
    return digests


class GnoV61NativeKernel(_BaseKernel):
    """v6.1 Universal GPU-Native OS Kernel (`GNO-UNI`)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._v61_lib = _load_v61_lib()

    def run_uni_bench(
        self,
        mode: str = "uni_simd16",
        workload: str = "mixed_os",
        n_ops: int = 16_384,
        seed: int = 4101,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = MODE61_MAP[mode] if isinstance(mode, str) else int(mode)
        wl_id = WORKLOAD61_MAP[workload] if isinstance(workload, str) else int(workload)
        c = config or {}
        cfg = _GnoV61ConfigC(
            num_actors=int(c.get("num_actors", 16)),
            num_buckets=int(c.get("num_buckets", 1024)),
            probe_quad=int(c.get("probe_quad", 0)),
            num_epochs=int(c.get("num_epochs", 8)),
            workers=int(c.get("workers", 1)),
        )
        out = _GnoV61BenchResultC()
        rc = self._v61_lib.gno_v61_run_bench(
            mode_id, wl_id, int(n_ops), int(seed), ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v61_run_bench failed with rc={rc}")
        return _res_to_dict(out, mode=str(mode), workload=str(workload))

    def exec_program(
        self,
        insns: Sequence[int],
        mode: str = "uni_simd16",
        seed: int = 4101,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = MODE61_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoV61ConfigC(
            num_actors=int(c.get("num_actors", 16)),
            num_buckets=int(c.get("num_buckets", 1024)),
            probe_quad=int(c.get("probe_quad", 0)),
            num_epochs=int(c.get("num_epochs", 8)),
            workers=int(c.get("workers", 1)),
        )
        arr = (ctypes.c_uint64 * len(insns))(*insns)
        out = _GnoV61BenchResultC()
        rc = self._v61_lib.gno_v61_exec_program(
            mode_id, arr, len(insns), int(seed), ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v61_exec_program failed with rc={rc}")
        return _res_to_dict(out, mode=str(mode), workload="custom_program")
