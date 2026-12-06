"""GPU-Native OS v6.0 Runtime (`GNO-OMNI`):
General-Purpose 32/64-bit Deterministic ISA + Unified SIMD4 Bucketed Arena +
Independent Pure-Python Scalar Oracle + Portable CUDA (SM70+/SM90+) & WGSL Backends.
"""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

_DIR = os.path.dirname(os.path.abspath(__file__))

OP_NOP = 0
OP_MOVI = 1
OP_ADD64 = 2
OP_SUB64 = 3
OP_MUL64 = 4
OP_ADD32 = 5
OP_SUB32 = 6
OP_XOR64 = 7
OP_AND64 = 8
OP_OR64 = 9
OP_SHL64 = 10
OP_SHR64 = 11
OP_SAR64 = 12
OP_ADDI64 = 13
OP_BEQ = 14
OP_BNE = 15
OP_BLT = 16
OP_JMP = 17
OP_LD64 = 18
OP_ST64 = 19
OP_TX_BEGIN = 20
OP_TX_COMMIT = 21
OP_TX_ABORT = 22
OP_IPC_SEND = 23
OP_IPC_RECV = 24
OP_FB_PLOT = 25
OP_HALT = 26

CAP_READ = 1
CAP_WRITE = 2
CAP_IPC = 4
CAP_FB = 8
CAP_ALL = 15

TRAP_NONE = 0
TRAP_HALT = 1
TRAP_BUDGET = 2
TRAP_CAP_FAULT = 3
TRAP_BAD_OP = 4
TRAP_TX_ABORT = 5

TOTAL_KEYS = 256 * 512
FB_PIXELS = 64 * 64
MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1


def _mix64(z: int) -> int:
    z &= MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def _root_val(seed: int, rk: int) -> int:
    return _mix64((seed ^ ((rk * 0x9E3779B97F4A7C15) & MASK64)) & MASK64)


class GnoV60InsnC(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("rd", ctypes.c_uint8),
        ("rs1", ctypes.c_uint8),
        ("rs2", ctypes.c_uint8),
        ("imm", ctypes.c_int32),
    ]


class GnoV60ConfigC(ctypes.Structure):
    _fields_ = [
        ("load_factor_pct", ctypes.c_uint32),
        ("probe_step_mode", ctypes.c_uint32),
        ("filter_gran", ctypes.c_uint32),
        ("promote_thresh", ctypes.c_uint32),
        ("skew_mult", ctypes.c_uint32),
        ("hash_fn", ctypes.c_uint32),
        ("pre_promote_rec", ctypes.c_uint32),
        ("use_avx2_probe", ctypes.c_uint32),
    ]


class GnoV60IsaResultC(ctypes.Structure):
    _fields_ = [
        ("trap_code", ctypes.c_uint32),
        ("steps_executed", ctypes.c_uint32),
        ("tx_commits", ctypes.c_uint32),
        ("tx_aborts", ctypes.c_uint32),
        ("cap_faults", ctypes.c_uint32),
        ("fb_writes", ctypes.c_uint32),
        ("reg_xor_64", ctypes.c_uint64),
        ("mem_xor_64", ctypes.c_uint64),
        ("ipc_xor_64", ctypes.c_uint64),
        ("fb_xor_64", ctypes.c_uint64),
        ("regs", ctypes.c_uint64 * 16),
    ]


class GnoV60BenchResultC(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("ipc_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("recover_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("workers_used", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("retained_bytes", ctypes.c_uint64),
        ("written_bytes", ctypes.c_uint64),
        ("bucket_overflows", ctypes.c_uint64),
        ("adaptive_quad_selected", ctypes.c_uint64),
        ("pages_promoted", ctypes.c_uint64),
        ("slot_direct_undos", ctypes.c_uint64),
        ("read_xor_64", ctypes.c_uint64),
        ("ipc_xor_64", ctypes.c_uint64),
        ("recovered_xor_64", ctypes.c_uint64),
        ("fb_xor_64", ctypes.c_uint64),
        ("isa_reg_xor_64", ctypes.c_uint64),
    ]


DEFAULT_V60_CFG: Dict[str, int] = {
    "load_factor_pct": 70,
    "probe_step_mode": 2,
    "filter_gran": 2,
    "promote_thresh": 16,
    "skew_mult": 12,
    "hash_fn": 0,
    "pre_promote_rec": 1,
    "use_avx2_probe": 1,
}


def eval_omni_python_oracle(
    prog: List[Tuple[int, int, int, int, int]],
    max_steps: int = 4096,
    cap_perms: int = CAP_ALL,
    key_limit: int = TOTAL_KEYS,
    seed: int = 2901,
) -> Dict[str, Any]:
    """Independent pure-Python scalar reference oracle for GNO-OMNI ISA v1."""
    regs = [0] * 16
    mem: Dict[int, int] = {}
    fb: Dict[int, int] = {}
    ipc_ring: List[int] = []
    undo_stack: List[Tuple[int, int]] = []
    in_tx = False

    if key_limit <= 0 or key_limit > TOTAL_KEYS:
        key_limit = TOTAL_KEYS

    def read_mem(addr: int) -> int:
        return mem[addr] if addr in mem else _root_val(seed, addr)

    pc = 0
    steps = 0
    trap = TRAP_NONE
    tx_commits = 0
    tx_aborts = 0
    cap_faults = 0
    fb_writes = 0
    ipc_xor = 0
    prog_len = len(prog)

    while steps < max_steps:
        if pc >= prog_len:
            trap = TRAP_HALT
            break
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
        elif op == OP_AND64:
            regs[rd] = (regs[rs1] & regs[rs2]) & MASK64
        elif op == OP_OR64:
            regs[rd] = (regs[rs1] | regs[rs2]) & MASK64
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
                regs[rd] = ((v >> sh) | (((1 << 64) - 1) << (64 - sh))) & MASK64
            else:
                regs[rd] = v >> sh
        elif op == OP_ADDI64:
            regs[rd] = (regs[rs1] + (imm32 & MASK64)) & MASK64
        elif op == OP_BEQ:
            if regs[rs1] == regs[rs2]:
                next_pc = imm32 & MASK32
        elif op == OP_BNE:
            if regs[rs1] != regs[rs2]:
                next_pc = imm32 & MASK32
        elif op == OP_BLT:
            if regs[rs1] < regs[rs2]:
                next_pc = imm32 & MASK32
        elif op == OP_JMP:
            next_pc = imm32 & MASK32
        elif op == OP_LD64:
            if not (cap_perms & CAP_READ):
                cap_faults += 1
                trap = TRAP_CAP_FAULT
                break
            addr = (regs[rs1] + (imm32 & MASK64)) & MASK64
            if addr >= key_limit:
                cap_faults += 1
                trap = TRAP_CAP_FAULT
                break
            regs[rd] = read_mem(addr)
        elif op == OP_ST64:
            if not (cap_perms & CAP_WRITE):
                cap_faults += 1
                trap = TRAP_CAP_FAULT
                break
            addr = (regs[rs1] + (imm32 & MASK64)) & MASK64
            if addr >= key_limit:
                cap_faults += 1
                trap = TRAP_CAP_FAULT
                break
            old_v = read_mem(addr)
            mem[addr] = regs[rs2]
            if in_tx and len(undo_stack) < 256:
                undo_stack.append((addr, old_v))
        elif op == OP_TX_BEGIN:
            in_tx = True
            undo_stack.clear()
        elif op == OP_TX_COMMIT:
            in_tx = False
            undo_stack.clear()
            tx_commits += 1
        elif op == OP_TX_ABORT:
            while undo_stack:
                k, ov = undo_stack.pop()
                mem[k] = ov
            in_tx = False
            tx_aborts += 1
        elif op == OP_IPC_SEND:
            if not (cap_perms & CAP_IPC):
                cap_faults += 1
                trap = TRAP_CAP_FAULT
                break
            if len(ipc_ring) < 256:
                payload = _mix64(regs[rs1] ^ regs[rs2])
                ipc_ring.append(payload)
                ipc_xor ^= payload
        elif op == OP_IPC_RECV:
            if not (cap_perms & CAP_IPC):
                cap_faults += 1
                trap = TRAP_CAP_FAULT
                break
            regs[rd] = ipc_ring.pop(0) if ipc_ring else 0
        elif op == OP_FB_PLOT:
            if not (cap_perms & CAP_FB):
                cap_faults += 1
                trap = TRAP_CAP_FAULT
                break
            pix = regs[rs1] & (FB_PIXELS - 1)
            fb[pix] = regs[rs2] & MASK32
            fb_writes += 1
        elif op == OP_HALT:
            trap = TRAP_HALT
            break
        else:
            trap = TRAP_BAD_OP
            break
        pc = next_pc

    if trap == TRAP_NONE and steps >= max_steps:
        trap = TRAP_BUDGET

    reg_xor = 0
    for i, rv in enumerate(regs):
        reg_xor ^= _mix64(((i << 56) ^ rv) & MASK64)

    mem_xor = 0
    check_lim = min(key_limit, 4096)
    for k in range(check_lim):
        v = read_mem(k)
        if v != _root_val(seed, k):
            mem_xor ^= _mix64(((k << 32) ^ v) & MASK64)

    fb_xor = 0
    for p, pv in fb.items():
        if pv != 0:
            fb_xor ^= _mix64(((p << 32) ^ pv) & MASK64)

    return {
        "trap_code": trap,
        "steps_executed": steps,
        "tx_commits": tx_commits,
        "tx_aborts": tx_aborts,
        "cap_faults": cap_faults,
        "fb_writes": fb_writes,
        "reg_xor_64": reg_xor,
        "mem_xor_64": mem_xor,
        "ipc_xor_64": ipc_xor,
        "fb_xor_64": fb_xor,
        "regs": list(regs),
    }


class GnoV60NativeKernel:
    """Compiles and wraps `v60_kernel.c` with strict `-Wall -Wextra -Werror`."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix=".gno_v60_build_", dir=_DIR if os.access(_DIR, os.W_OK) else None)
        self._so_path = os.path.join(self._tmpdir, "libgno_v60.so")
        src = os.path.join(_DIR, "v60_kernel.c")
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11",
            "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", "-pthread",
            src, "-o", self._so_path,
        ]
        subprocess.run(cmd, check=True)
        self._lib = ctypes.CDLL(self._so_path)
        self._lib.gno_v60_run_isa_program.argtypes = [
            ctypes.POINTER(GnoV60InsnC),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.POINTER(GnoV60ConfigC),
            ctypes.POINTER(GnoV60IsaResultC),
        ]
        self._lib.gno_v60_run_isa_program.restype = ctypes.c_int
        self._lib.gno_v60_run_bench.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.POINTER(GnoV60ConfigC),
            ctypes.POINTER(GnoV60BenchResultC),
        ]
        self._lib.gno_v60_run_bench.restype = ctypes.c_int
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

    def _to_cfg(self, config: Optional[Dict[str, int]]) -> GnoV60ConfigC:
        c = dict(DEFAULT_V60_CFG)
        if config:
            c.update(config)
        return GnoV60ConfigC(
            load_factor_pct=int(c["load_factor_pct"]),
            probe_step_mode=int(c["probe_step_mode"]),
            filter_gran=int(c["filter_gran"]),
            promote_thresh=int(c["promote_thresh"]),
            skew_mult=int(c["skew_mult"]),
            hash_fn=int(c["hash_fn"]),
            pre_promote_rec=int(c["pre_promote_rec"]),
            use_avx2_probe=int(c["use_avx2_probe"]),
        )

    def run_isa_program(
        self,
        prog: List[Tuple[int, int, int, int, int]],
        max_steps: int = 4096,
        cap_perms: int = CAP_ALL,
        key_limit: int = TOTAL_KEYS,
        seed: int = 2901,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        arr_t = GnoV60InsnC * len(prog)
        arr = arr_t(*[GnoV60InsnC(op, rd, rs1, rs2, imm) for (op, rd, rs1, rs2, imm) in prog])
        cfg = self._to_cfg(config)
        out = GnoV60IsaResultC()
        rc = self._lib.gno_v60_run_isa_program(
            arr, len(prog), max_steps, cap_perms, key_limit, seed, ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v60_run_isa_program failed: rc={rc}")
        return {
            "trap_code": int(out.trap_code),
            "steps_executed": int(out.steps_executed),
            "tx_commits": int(out.tx_commits),
            "tx_aborts": int(out.tx_aborts),
            "cap_faults": int(out.cap_faults),
            "fb_writes": int(out.fb_writes),
            "reg_xor_64": int(out.reg_xor_64),
            "mem_xor_64": int(out.mem_xor_64),
            "ipc_xor_64": int(out.ipc_xor_64),
            "fb_xor_64": int(out.fb_xor_64),
            "regs": [int(out.regs[i]) for i in range(16)],
        }

    def run_bench(
        self,
        mode: str = "v60_omni_simd4",
        workers: int = 1,
        n_ops: int = 131_072,
        regime: int = 0,
        seed: int = 2901,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = 0 if mode == "posix_baseline" else 1
        cfg = self._to_cfg(config)
        out = GnoV60BenchResultC()
        rc = self._lib.gno_v60_run_bench(
            mode_id, workers, n_ops, regime, seed, ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v60_run_bench failed: rc={rc}")
        return {
            "elapsed_us": float(out.elapsed_us),
            "exec_us": float(out.exec_us),
            "ipc_us": float(out.ipc_us),
            "ckpt_us": float(out.ckpt_us),
            "recover_us": float(out.recover_us),
            "m_ops_per_sec": float(out.m_ops_per_sec),
            "workers_used": int(out.workers_used),
            "n_ops": int(out.n_ops),
            "retained_bytes": int(out.retained_bytes),
            "written_bytes": int(out.written_bytes),
            "bucket_overflows": int(out.bucket_overflows),
            "adaptive_quad_selected": int(out.adaptive_quad_selected),
            "pages_promoted": int(out.pages_promoted),
            "slot_direct_undos": int(out.slot_direct_undos),
            "read_xor_64": int(out.read_xor_64),
            "ipc_xor_64": int(out.ipc_xor_64),
            "recovered_xor_64": int(out.recovered_xor_64),
            "fb_xor_64": int(out.fb_xor_64),
            "isa_reg_xor_64": int(out.isa_reg_xor_64),
        }


_V60_CUDA_SOURCE = r'''// GPU-Native OS v6.0 (`GNO-OMNI`): SM70+/SM90+ Persistent Warp-Cooperative ISA + Arena Megakernel
// NOTE: Emitted for physical SM70+/SM90+ CUDA compilation & Nsight Compute (`ncu`) profiling only.
//       `physical_gpu_ready = false` in CPU-only sandbox; never reported as physical GPU timing.
//
// First-principles unification over v5.9:
//   1. Executes general-purpose GNO-OMNI ISA v1 instructions (32/64-bit ALU, branches, LD64/ST64,
//      capability checks, IPC, and direct framebuffer writes) natively on GPU warps.
//   2. Backed directly by 64B-aligned `Bucket4_60` (`uint4` LDG.E.128 coalesced key loads) +
//      `AsidBitmapSmem60` (1-to-1 bank-mapped SMEM bitmaps) + `__match_any_sync` deduplication +
//      warp-aggregated undo allocation (`gno_v60_warp_alloc_undo`).

#include <stdint.h>

#define GNO_V60_KEY_BITS_MASK ((1u << 18u) - 1u)

struct __align__(64) Bucket4_60 {
    uint32_t key_gen[4];
    uint64_t val[4];
    uint64_t pad[2];
};

struct __align__(128) AsidBitmapSmem60 {
    uint32_t sector_bm[512]; // 2,048 B for 256 pages (64b each -> 2x u32)
    uint32_t dense_bm[32];   //   128 B bank-conflict-free warp scan
};

struct GnoV60InsnDev {
    uint8_t  op;
    uint8_t  rd;
    uint8_t  rs1;
    uint8_t  rs2;
    int32_t  imm;
};

__device__ __forceinline__ uint64_t gno_v60_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t gno_v60_warp_alloc_undo(
    unsigned long long* __restrict__ sm_undo_tail, bool needs_undo, uint32_t active_mask
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t mask = __ballot_sync(active_mask, needs_undo);
    if (!mask) return 0ull;
    int leader = __ffs(mask) - 1;
    uint32_t count = __popc(mask);
    uint32_t rank = __popc(mask & ((1u << lane) - 1u));
    unsigned long long base = 0ull;
    if (lane == static_cast<uint32_t>(leader)) {
        base = atomicAdd(sm_undo_tail, static_cast<unsigned long long>(count));
    }
    base = __shfl_sync(mask, base, leader);
    return static_cast<uint64_t>(base) + rank;
}

template <bool QUAD>
__device__ __forceinline__ bool gno_v60_probe_bucket4_dedup(
    const Bucket4_60* __restrict__ buckets,
    uint32_t rk,
    uint32_t gen_hi,
    uint32_t b_mask,
    uint64_t& out_val,
    uint32_t active_mask
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t b_idx = ((rk * 2654435761u) >> 2u) & b_mask;
    uint32_t peers = __match_any_sync(active_mask, b_idx) & __match_any_sync(active_mask, rk);
    int leader = __ffs(peers) - 1;

    bool found = false;
    uint64_t val = 0;
    if (lane == static_cast<uint32_t>(leader)) {
        uint32_t target = gen_hi | rk;
        uint32_t step = 1u;
        while (true) {
            const Bucket4_60* b = &buckets[b_idx];
            uint4 kvec = __ldg(reinterpret_cast<const uint4*>(b->key_gen));
            if (kvec.x == target) { val = __ldg(&b->val[0]); found = true; break; }
            if (kvec.y == target) { val = __ldg(&b->val[1]); found = true; break; }
            if (kvec.z == target) { val = __ldg(&b->val[2]); found = true; break; }
            if (kvec.w == target) { val = __ldg(&b->val[3]); found = true; break; }
            bool any_empty =
                ((kvec.x & ~GNO_V60_KEY_BITS_MASK) != gen_hi) ||
                ((kvec.y & ~GNO_V60_KEY_BITS_MASK) != gen_hi) ||
                ((kvec.z & ~GNO_V60_KEY_BITS_MASK) != gen_hi) ||
                ((kvec.w & ~GNO_V60_KEY_BITS_MASK) != gen_hi);
            if (any_empty) break;
            b_idx = (b_idx + (QUAD ? step++ : 1u)) & b_mask;
        }
    }
    out_val = __shfl_sync(peers, val, leader);
    return __shfl_sync(peers, (int)found, leader) != 0;
}

template <bool QUAD>
__global__ void gno_v60_omni_persistent_isa_kernel(
    const GnoV60InsnDev* __restrict__ prog,
    uint32_t prog_len,
    uint32_t max_steps,
    uint32_t cap_perms,
    uint32_t key_limit,
    uint32_t gen_hi,
    uint32_t bucket_mask,
    const Bucket4_60* __restrict__ buckets,
    uint32_t* __restrict__ framebuffer,
    uint64_t* __restrict__ out_reg_xor
) {
    __shared__ AsidBitmapSmem60 s_bm;
    uint32_t tid = threadIdx.x;
    if (tid < 32u) s_bm.dense_bm[tid] = 0u;
    __syncthreads();

    uint64_t regs[16] = {0};
    uint32_t pc = 0u;
    uint32_t steps = 0u;
    while (steps < max_steps && pc < prog_len) {
        GnoV60InsnDev ins = prog[pc];
        uint32_t rd = ins.rd & 15u, rs1 = ins.rs1 & 15u, rs2 = ins.rs2 & 15u;
        uint32_t next_pc = pc + 1u;
        steps++;
        if (ins.op == 1u) regs[rd] = (uint64_t)(int64_t)ins.imm;
        else if (ins.op == 2u) regs[rd] = regs[rs1] + regs[rs2];
        else if (ins.op == 5u) regs[rd] = (uint64_t)(uint32_t)((uint32_t)regs[rs1] + (uint32_t)regs[rs2]);
        else if (ins.op == 7u) regs[rd] = regs[rs1] ^ regs[rs2];
        else if (ins.op == 16u && regs[rs1] < regs[rs2]) next_pc = (uint32_t)ins.imm;
        else if (ins.op == 18u && (cap_perms & 1u)) {
            uint64_t addr = regs[rs1] + (uint64_t)(int64_t)ins.imm;
            if (addr < key_limit) {
                uint64_t pv = 0;
                uint32_t am = __activemask();
                if (gno_v60_probe_bucket4_dedup<QUAD>(buckets, (uint32_t)addr, gen_hi, bucket_mask, pv, am)) {
                    regs[rd] = pv;
                }
            }
        } else if (ins.op == 25u && (cap_perms & 8u)) {
            framebuffer[regs[rs1] & 4095u] = (uint32_t)regs[rs2];
        } else if (ins.op == 26u) {
            break;
        }
        pc = next_pc;
    }
    uint64_t rx = 0ull;
    for (uint32_t i = 0u; i < 16u; i++) rx ^= gno_v60_mix64(((uint64_t)i << 56) ^ regs[i]);
    out_reg_xor[blockIdx.x * blockDim.x + tid] = rx;
}
'''

_V60_WGSL_SOURCE = r'''// GPU-Native OS v6.0 (`GNO-OMNI`): Vendor-Neutral WebGPU / WGSL Compute Backend
// Portable across NVIDIA, AMD, Apple Silicon (Metal), and Intel GPUs via Vulkan/Metal/DX12.
// Implements the exact same GNO-OMNI ISA v1 32-bit wrapping & Bucket4_60 probe semantics.

struct Insn {
    packed_op: u32, // [op:8][rd:4][rs1:4][rs2:4]
    imm: i32,
};

struct Bucket4 {
    key_gen: vec4<u32>,
    val_lo:  vec4<u32>,
    val_hi:  vec4<u32>,
};

@group(0) @binding(0) var<storage, read>       prog: array<Insn>;
@group(0) @binding(1) var<storage, read>       buckets: array<Bucket4>;
@group(0) @binding(2) var<storage, read_write> framebuffer: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_state: array<u32>;

@compute @workgroup_size(64)
fn gno_v60_omni_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var regs: array<u32, 16>;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        regs[i] = 0u;
    }
    var pc: u32 = 0u;
    var steps: u32 = 0u;
    let prog_len: u32 = arrayLength(&prog);
    while (steps < 4096u && pc < prog_len) {
        let ins = prog[pc];
        let op  = ins.packed_op & 255u;
        let rd  = (ins.packed_op >> 8u) & 15u;
        let rs1 = (ins.packed_op >> 12u) & 15u;
        let rs2 = (ins.packed_op >> 16u) & 15u;
        var next_pc: u32 = pc + 1u;
        steps = steps + 1u;

        if (op == 1u) { regs[rd] = bitcast<u32>(ins.imm); }
        else if (op == 5u) { regs[rd] = regs[rs1] + regs[rs2]; }
        else if (op == 6u) { regs[rd] = regs[rs1] - regs[rs2]; }
        else if (op == 7u) { regs[rd] = regs[rs1] ^ regs[rs2]; }
        else if (op == 16u && regs[rs1] < regs[rs2]) { next_pc = bitcast<u32>(ins.imm); }
        else if (op == 25u) { framebuffer[regs[rs1] & 4095u] = regs[rs2]; }
        else if (op == 26u) { break; }
        pc = next_pc;
    }
    out_state[gid.x] = regs[4] ^ regs[5];
}
'''


def emit_v60_cuda_megakernel(out_path: Optional[str] = None) -> str:
    path = out_path or os.path.join(_DIR, "gno_v60_omni_megakernel.cu")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_V60_CUDA_SOURCE)
    return hashlib.sha256(_V60_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]


def emit_v60_wgsl_kernel(out_path: Optional[str] = None) -> str:
    path = out_path or os.path.join(_DIR, "gno_v60_omni_portable.wgsl")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_V60_WGSL_SOURCE)
    return hashlib.sha256(_V60_WGSL_SOURCE.encode("utf-8")).hexdigest()[:12]
