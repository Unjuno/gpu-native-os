"""GPU-Native OS v6.2 Runtime (`GNO-MULTI-WARP`):
32-ASID Persistent Warp Scheduler + Decoupled 16-Way AVX-512/AVX2/SSE2 SoA Arena +
Zero-Oracle Per-ASID Autopilot + Independent Multi-ASID Python Scalar Oracle.
"""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

_DIR = os.path.dirname(os.path.abspath(__file__))

SIMD_SCALAR = 0
SIMD_SSE2_4 = 1
SIMD_AVX2_8 = 2
SIMD_AVX512_16 = 3

OP_NOP = 0
OP_MOVI = 1
OP_ADD64 = 2
OP_SUB64 = 3
OP_MUL64 = 4
OP_ADD32 = 5
OP_SUB32 = 6
OP_XOR64 = 7
OP_SHL64 = 8
OP_SHR64 = 9
OP_SAR64 = 10
OP_BLT = 11
OP_BEQ = 12
OP_JMP = 13
OP_LD64 = 14
OP_ST64 = 15
OP_TX_BEGIN = 16
OP_TX_COMMIT = 17
OP_TX_ABORT = 18
OP_IPC_SEND = 19
OP_IPC_RECV = 20
OP_FB_PLOT = 21
OP_HALT = 22

CAP_ALL = 15
KEYS_PER_ASID = 256 * 512
KEY_MASK = KEYS_PER_ASID - 1
FB_PIXELS = 4096
MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1


def _mix64(z: int) -> int:
    z &= MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def _root_val_asid(seed: int, asid: int, rk: int) -> int:
    return _mix64((seed ^ ((((asid << 40) | rk) * 0x9E3779B97F4A7C15) & MASK64)) & MASK64)


class GnoV62InsnC(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("rd", ctypes.c_uint8),
        ("rs1", ctypes.c_uint8),
        ("rs2", ctypes.c_uint8),
        ("imm", ctypes.c_int32),
    ]


class GnoV62ConfigC(ctypes.Structure):
    _fields_ = [
        ("simd_tier", ctypes.c_uint32),
        ("load_factor_pct", ctypes.c_uint32),
        ("promote_thresh", ctypes.c_uint32),
        ("autopilot", ctypes.c_uint32),
        ("num_asids", ctypes.c_uint32),
        ("workers", ctypes.c_uint32),
    ]


class GnoV62MultiIsaResultC(ctypes.Structure):
    _fields_ = [
        ("asids_completed", ctypes.c_uint32),
        ("total_steps", ctypes.c_uint32),
        ("total_ipc_msgs", ctypes.c_uint32),
        ("total_tx_aborts", ctypes.c_uint32),
        ("total_cap_faults", ctypes.c_uint32),
        ("reg_xor_64", ctypes.c_uint64),
        ("mem_xor_64", ctypes.c_uint64),
        ("ipc_xor_64", ctypes.c_uint64),
        ("fb_xor_64", ctypes.c_uint64),
    ]


class GnoV62BenchResultC(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("ipc_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("recover_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("workers_used", ctypes.c_uint32),
        ("num_asids", ctypes.c_uint32),
        ("n_ops_total", ctypes.c_uint32),
        ("simd_tier_used", ctypes.c_uint32),
        ("retained_bytes", ctypes.c_uint64),
        ("written_bytes", ctypes.c_uint64),
        ("bucket_overflows", ctypes.c_uint64),
        ("pages_promoted", ctypes.c_uint64),
        ("autopilot_switches", ctypes.c_uint64),
        ("slot_direct_undos", ctypes.c_uint64),
        ("read_xor_64", ctypes.c_uint64),
        ("ipc_xor_64", ctypes.c_uint64),
        ("recovered_xor_64", ctypes.c_uint64),
        ("fb_xor_64", ctypes.c_uint64),
        ("isa_reg_xor_64", ctypes.c_uint64),
    ]


DEFAULT_V62_CFG: Dict[str, int] = {
    "simd_tier": SIMD_AVX512_16,
    "load_factor_pct": 70,
    "promote_thresh": 16,
    "autopilot": 1,
    "num_asids": 32,
    "workers": 2,
}


def eval_multi_asid_python_oracle(
    prog: List[Tuple[int, int, int, int, int]],
    num_asids: int = 16,
    max_steps: int = 2048,
    cap_perms: int = CAP_ALL,
    seed: int = 2901,
) -> Dict[str, Any]:
    """Independent pure-Python scalar oracle for multi-ASID cooperative ISA execution."""
    ipc_rings: List[List[int]] = [[] for _ in range(num_asids)]
    fb: Dict[int, int] = {}
    reg_xor_all = 0
    mem_xor_all = 0
    ipc_xor_all = 0
    completed = 0
    total_steps = 0
    total_ipc = 0
    total_aborts = 0
    total_faults = 0

    for a in range(num_asids):
        regs = [0] * 16
        regs[0] = a
        mem: Dict[int, int] = {}
        undo: List[Tuple[int, int]] = []
        in_tx = False
        pc = 0
        steps = 0

        def rmem(k: int) -> int:
            return mem[k] if k in mem else _root_val_asid(seed, a, k)

        while steps < max_steps and pc < len(prog):
            op, rd, rs1, rs2, imm = prog[pc]
            rd &= 15
            rs1 &= 15
            rs2 &= 15
            imm32 = ctypes.c_int32(imm).value
            next_pc = pc + 1
            steps += 1
            if op == OP_NOP:
                pass
            elif op == OP_MOVI:
                regs[rd] = imm32 & MASK64
            elif op == OP_ADD64:
                regs[rd] = (regs[rs1] + regs[rs2]) & MASK64
            elif op == OP_SUB64:
                regs[rd] = (regs[rs1] - regs[rs2]) & MASK64
            elif op == OP_MUL64:
                regs[rd] = (regs[rs1] * regs[rs2]) & MASK64
            elif op == OP_ADD32:
                regs[rd] = ((regs[rs1] & MASK32) + (regs[rs2] & MASK32)) & MASK32
            elif op == OP_SUB32:
                regs[rd] = ((regs[rs1] & MASK32) - (regs[rs2] & MASK32)) & MASK32
            elif op == OP_XOR64:
                regs[rd] = (regs[rs1] ^ regs[rs2]) & MASK64
            elif op == OP_SHL64:
                regs[rd] = (regs[rs1] << (regs[rs2] & 63)) & MASK64
            elif op == OP_SHR64:
                regs[rd] = (regs[rs1] >> (regs[rs2] & 63)) & MASK64
            elif op == OP_SAR64:
                sh = regs[rs2] & 63
                v = regs[rs1]
                if sh == 0:
                    regs[rd] = v
                elif v & (1 << 63):
                    regs[rd] = ((v >> sh) | (MASK64 << (64 - sh))) & MASK64
                else:
                    regs[rd] = v >> sh
            elif op == OP_BLT:
                if regs[rs1] < regs[rs2]:
                    next_pc = imm32 & MASK32
            elif op == OP_BEQ:
                if regs[rs1] == regs[rs2]:
                    next_pc = imm32 & MASK32
            elif op == OP_JMP:
                next_pc = imm32 & MASK32
            elif op == OP_LD64:
                if not (cap_perms & 1):
                    total_faults += 1
                    break
                rk = (regs[rs1] + (imm32 & MASK64)) & KEY_MASK
                regs[rd] = rmem(rk)
            elif op == OP_ST64:
                if not (cap_perms & 2):
                    total_faults += 1
                    break
                rk = (regs[rs1] + (imm32 & MASK64)) & KEY_MASK
                ov = rmem(rk)
                mem[rk] = regs[rs2]
                if in_tx and len(undo) < 128:
                    undo.append((rk, ov))
            elif op == OP_TX_BEGIN:
                in_tx = True
                undo.clear()
            elif op == OP_TX_COMMIT:
                in_tx = False
                undo.clear()
            elif op == OP_TX_ABORT:
                while undo:
                    k, ov = undo.pop()
                    mem[k] = ov
                in_tx = False
                total_aborts += 1
            elif op == OP_IPC_SEND:
                if not (cap_perms & 4):
                    total_faults += 1
                    break
                dst = regs[rs1] % num_asids
                if len(ipc_rings[dst]) < 256:
                    msg = _mix64(((a << 48) ^ regs[rs2]) & MASK64)
                    ipc_rings[dst].append(msg)
                    ipc_xor_all ^= msg
                    total_ipc += 1
            elif op == OP_IPC_RECV:
                if not (cap_perms & 4):
                    total_faults += 1
                    break
                regs[rd] = ipc_rings[a].pop(0) if ipc_rings[a] else 0
            elif op == OP_FB_PLOT:
                if not (cap_perms & 8):
                    total_faults += 1
                    break
                fb[regs[rs1] & (FB_PIXELS - 1)] = regs[rs2] & MASK32
            elif op == OP_HALT:
                break
            else:
                break
            pc = next_pc

        completed += 1
        total_steps += steps
        for r, rv in enumerate(regs):
            reg_xor_all ^= _mix64(((a << 48) ^ (r << 40) ^ rv) & MASK64)
        for k in range(512):
            v = rmem(k)
            if v != _root_val_asid(seed, a, k):
                mem_xor_all ^= _mix64(((a << 48) ^ (k << 32) ^ v) & MASK64)

    fb_xor = 0
    for p, pv in fb.items():
        if pv != 0:
            fb_xor ^= _mix64(((p << 32) ^ pv) & MASK64)

    return {
        "asids_completed": completed,
        "total_steps": total_steps,
        "total_ipc_msgs": total_ipc,
        "total_tx_aborts": total_aborts,
        "total_cap_faults": total_faults,
        "reg_xor_64": reg_xor_all,
        "mem_xor_64": mem_xor_all,
        "ipc_xor_64": ipc_xor_all,
        "fb_xor_64": fb_xor,
    }


class GnoV62NativeKernel:
    """Compiles and wraps `v62_kernel.c` with `-O3 -march=native -Wall -Wextra -Werror`."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix=".gno_v62_build_", dir=_DIR if os.access(_DIR, os.W_OK) else None)
        self._so_path = os.path.join(self._tmpdir, "libgno_v62.so")
        src = os.path.join(_DIR, "v62_kernel.c")
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11",
            "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", "-pthread",
            src, "-o", self._so_path,
        ]
        subprocess.run(cmd, check=True)
        self._lib = ctypes.CDLL(self._so_path)
        self._lib.gno_v62_run_multi_asid_isa.argtypes = [
            ctypes.POINTER(GnoV62InsnC), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
            ctypes.POINTER(GnoV62ConfigC), ctypes.POINTER(GnoV62MultiIsaResultC),
        ]
        self._lib.gno_v62_run_multi_asid_isa.restype = ctypes.c_int
        self._lib.gno_v62_run_multi_bench.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
            ctypes.POINTER(GnoV62ConfigC), ctypes.POINTER(GnoV62BenchResultC),
        ]
        self._lib.gno_v62_run_multi_bench.restype = ctypes.c_int
        atexit.register(self.close)

    def close(self) -> None:
        if os.path.exists(self._so_path):
            try:
                os.remove(self._so_path)
            except OSError:
                pass
        if os.path.isdir(self._tmpdir):
            try:
                os.rmdir(self._tmpdir)
            except OSError:
                pass

    def _to_cfg(self, config: Optional[Dict[str, int]]) -> GnoV62ConfigC:
        c = dict(DEFAULT_V62_CFG)
        if config:
            c.update(config)
        return GnoV62ConfigC(
            simd_tier=int(c["simd_tier"]),
            load_factor_pct=int(c["load_factor_pct"]),
            promote_thresh=int(c["promote_thresh"]),
            autopilot=int(c["autopilot"]),
            num_asids=int(c["num_asids"]),
            workers=int(c["workers"]),
        )

    def run_multi_asid_isa(
        self,
        prog: List[Tuple[int, int, int, int, int]],
        num_asids: int = 16,
        max_steps: int = 2048,
        cap_perms: int = CAP_ALL,
        seed: int = 2901,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        arr = (GnoV62InsnC * len(prog))(*[GnoV62InsnC(op, rd, rs1, rs2, imm) for (op, rd, rs1, rs2, imm) in prog])
        cfg = self._to_cfg(config)
        out = GnoV62MultiIsaResultC()
        rc = self._lib.gno_v62_run_multi_asid_isa(
            arr, len(prog), num_asids, max_steps, cap_perms, seed, ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v62_run_multi_asid_isa failed: rc={rc}")
        return {
            "asids_completed": int(out.asids_completed),
            "total_steps": int(out.total_steps),
            "total_ipc_msgs": int(out.total_ipc_msgs),
            "total_tx_aborts": int(out.total_tx_aborts),
            "total_cap_faults": int(out.total_cap_faults),
            "reg_xor_64": int(out.reg_xor_64),
            "mem_xor_64": int(out.mem_xor_64),
            "ipc_xor_64": int(out.ipc_xor_64),
            "fb_xor_64": int(out.fb_xor_64),
        }

    def run_multi_bench(
        self,
        mode: str = "v62_simd16",
        n_ops_per_asid: int = 8192,
        regime: int = 0,
        seed: int = 2901,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = 0 if mode == "posix_multi_asid" else 1
        cfg = self._to_cfg(config)
        out = GnoV62BenchResultC()
        rc = self._lib.gno_v62_run_multi_bench(
            mode_id, n_ops_per_asid, regime, seed, ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v62_run_multi_bench failed: rc={rc}")
        return {
            "elapsed_us": float(out.elapsed_us),
            "exec_us": float(out.exec_us),
            "ipc_us": float(out.ipc_us),
            "ckpt_us": float(out.ckpt_us),
            "recover_us": float(out.recover_us),
            "m_ops_per_sec": float(out.m_ops_per_sec),
            "workers_used": int(out.workers_used),
            "num_asids": int(out.num_asids),
            "n_ops_total": int(out.n_ops_total),
            "simd_tier_used": int(out.simd_tier_used),
            "retained_bytes": int(out.retained_bytes),
            "written_bytes": int(out.written_bytes),
            "bucket_overflows": int(out.bucket_overflows),
            "pages_promoted": int(out.pages_promoted),
            "autopilot_switches": int(out.autopilot_switches),
            "slot_direct_undos": int(out.slot_direct_undos),
            "read_xor_64": int(out.read_xor_64),
            "ipc_xor_64": int(out.ipc_xor_64),
            "recovered_xor_64": int(out.recovered_xor_64),
            "fb_xor_64": int(out.fb_xor_64),
        }


_V62_CUDA_SOURCE = r'''// GPU-Native OS v6.2 (`GNO-MULTI-WARP`): SM70+/SM90+ Multi-ASID Half-Warp 16-Way SoA Megakernel
// NOTE: `physical_gpu_ready = false` in CPU-only sandbox; emitted for physical SM70+/SM90+ ncu profiling.
//
// First-principles GPU hardware mapping:
//   - 16-lane half-warp (`cg::tiled_partition<16>`) loads a 64B `KeyBlock16_62` in ONE coalesced
//     2-sector transaction (`LDG.E.32` per lane, 100% cache-line utilization, ZERO ValBlock traffic on miss).
//   - `__ballot_sync(half_mask, kg == target)` resolves all 16 lanes in 1 warp instruction!

#include <stdint.h>

#define GNO_V62_KEY_BITS_MASK ((1u << 18u) - 1u)

struct __align__(64) KeyBlock16_62 {
    uint32_t key_gen[16];
};

struct __align__(64) ValBlock16_62 {
    uint64_t val[16];
};

__device__ __forceinline__ bool gno_v62_halfwarp_probe16(
    const KeyBlock16_62* __restrict__ kblocks,
    const ValBlock16_62* __restrict__ vblocks,
    uint32_t rk,
    uint32_t gen_hi,
    uint32_t b_mask,
    uint64_t& out_val
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half_lane = lane & 15u;
    const uint32_t half_mask = (lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
    const uint32_t shift = (lane < 16u) ? 0u : 16u;

    uint32_t target = gen_hi | rk;
    uint32_t b_idx = ((rk * 2654435761u) >> 4u) & b_mask;

    while (true) {
        uint32_t kg = __ldg(&kblocks[b_idx].key_gen[half_lane]);
        uint32_t eq_mask = __ballot_sync(half_mask, kg == target) >> shift;
        if (eq_mask) {
            int hit = __ffs(eq_mask) - 1;
            out_val = __ldg(&vblocks[b_idx].val[hit]);
            return true;
        }
        uint32_t empty_mask = __ballot_sync(half_mask, (kg & ~GNO_V62_KEY_BITS_MASK) != gen_hi) >> shift;
        if (empty_mask) return false;
        b_idx = (b_idx + 1u) & b_mask;
    }
}
'''

_V62_WGSL_SOURCE = r'''// GPU-Native OS v6.2 (`GNO-MULTI-WARP`): Vendor-Neutral WebGPU / WGSL Multi-ASID 16-Way SoA Kernel
struct KeyBlock16 { key_gen: array<u32, 16> };
struct ValBlock16 { val_lo: array<u32, 16>, val_hi: array<u32, 16> };

@group(0) @binding(0) var<storage, read>       kblocks: array<KeyBlock16>;
@group(0) @binding(1) var<storage, read>       vblocks: array<ValBlock16>;
@group(0) @binding(2) var<storage, read_write> out_asid_xor: array<u32>;

@compute @workgroup_size(64)
fn gno_v62_multi_asid_probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let asid = gid.x >> 4u;
    let lane = gid.x & 15u;
    let kg = kblocks[asid].key_gen[lane];
    out_asid_xor[gid.x] = kg ^ vblocks[asid].val_lo[lane];
}
'''


def emit_v62_cuda_megakernel(out_path: Optional[str] = None) -> str:
    path = out_path or os.path.join(_DIR, "gno_v62_multi_warp_megakernel.cu")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_V62_CUDA_SOURCE)
    return hashlib.sha256(_V62_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]


def emit_v62_wgsl_kernel(out_path: Optional[str] = None) -> str:
    path = out_path or os.path.join(_DIR, "gno_v62_multi_warp_portable.wgsl")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_V62_WGSL_SOURCE)
    return hashlib.sha256(_V62_WGSL_SOURCE.encode("utf-8")).hexdigest()[:12]
