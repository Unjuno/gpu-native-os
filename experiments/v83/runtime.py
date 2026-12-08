"""Runtime wrapper, independent pure-Python exact Z/2^64Z 12-opcode scalar oracle,
and SM80+/SM90+ CUDA warp-per-block-diagonal specification emitter for v8.3 (`GNO-BLOCKDIAG-IR`).
"""
import ctypes
import hashlib
import os
import random
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

DIR = os.path.dirname(os.path.abspath(__file__))
SRC_C = os.path.join(DIR, "gno_v83_blockdiag_ir.c")
HDR_H = os.path.join(DIR, "gno_v83_blockdiag_ir.h")
LIB_SO = os.path.join(DIR, "libgno_v83_blockdiag_ir.so")

DIM = 64
CONST_LANE = 63
MASK64 = (1 << 64) - 1

OP_MOV, OP_ADD, OP_SUB, OP_ADDI, OP_MULI, OP_MAC, OP_SWAP, OP_LOADI = range(8)
OP_XOR, OP_SHR, OP_ANDI, OP_CMOV_NZ = 8, 9, 10, 11

MODE_MAP = {
    "direct": 0,
    "v82_subblock": 1,
    "blockdiag": 2,
    "auto": 3,
}
MODE_NAMES = {v: k for k, v in MODE_MAP.items()}


class GnoV83InstrC(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class GnoV83BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_instr", ctypes.c_uint32),
        ("iters", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("active_dim", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("max_block_dim", ctypes.c_uint32),
        ("n_segments", ctypes.c_uint32),
        ("n_fused_segments", ctypes.c_uint32),
        ("n_gate_skipped", ctypes.c_uint32),
        ("compile_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("g_eff_ops_per_sec", ctypes.c_double),
        ("state_xor_64", ctypes.c_uint64),
        ("avx512_active", ctypes.c_uint32),
    ]


def _ensure_built() -> str:
    need = not os.path.exists(LIB_SO)
    if not need:
        m = os.path.getmtime(LIB_SO)
        if os.path.getmtime(SRC_C) > m or os.path.getmtime(HDR_H) > m:
            need = True
    if need:
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", SRC_C, "-o", LIB_SO],
            check=True,
        )
    return LIB_SO


class GnoV83BlockDiagIR:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL(_ensure_built())
        self.lib.gno_v83_run_loop_bench.argtypes = [
            ctypes.POINTER(GnoV83InstrC), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(GnoV83BenchResultC),
        ]
        self.lib.gno_v83_run_loop_bench.restype = ctypes.c_int
        self.lib.gno_v83_run_mixed_ir_bench.argtypes = [
            ctypes.POINTER(GnoV83InstrC), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(GnoV83BenchResultC),
        ]
        self.lib.gno_v83_run_mixed_ir_bench.restype = ctypes.c_int

    def _to_c(self, prog: List[Tuple[int, int, int, int]]):
        arr = (GnoV83InstrC * len(prog))()
        for i, (op, dst, src, imm) in enumerate(prog):
            arr[i].op = op; arr[i].dst = dst; arr[i].src = src; arr[i].pad = 0; arr[i].imm = imm & MASK64
        return arr

    def run_loop_bench(
        self, prog: List[Tuple[int, int, int, int]], iters: int = 256, batch_size: int = 1024,
        mode: str = "auto", tx_abort_every: int = 10, seed: int = 8301,
    ) -> Dict[str, Any]:
        out = GnoV83BenchResultC()
        rc = self.lib.gno_v83_run_loop_bench(
            self._to_c(prog), len(prog), iters, batch_size, MODE_MAP[mode], tx_abort_every, seed, ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v83_run_loop_bench failed rc={rc}")
        return {k: getattr(out, k) for k, _ in GnoV83BenchResultC._fields_}

    def run_mixed_ir_bench(
        self, prog: List[Tuple[int, int, int, int]], batch_size: int = 1024,
        mode: str = "auto", tx_abort_every: int = 10, seed: int = 8301,
    ) -> Dict[str, Any]:
        out = GnoV83BenchResultC()
        rc = self.lib.gno_v83_run_mixed_ir_bench(
            self._to_c(prog), len(prog), batch_size, MODE_MAP[mode], tx_abort_every, seed, ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v83_run_mixed_ir_bench failed rc={rc}")
        return {k: getattr(out, k) for k, _ in GnoV83BenchResultC._fields_}


def generate_blockdiag_loop_body(
    n_instr: int, block_sizes: Sequence[int], seed: int = 8301, permute: bool = True
) -> List[Tuple[int, int, int, int]]:
    assert sum(block_sizes) <= CONST_LANE
    rng = random.Random(seed)
    regs = list(range(CONST_LANE))
    if permute:
        rng.shuffle(regs)
    blocks: List[List[int]] = []
    pos = 0
    for sz in block_sizes:
        blocks.append(regs[pos:pos + sz])
        pos += sz

    prog: List[Tuple[int, int, int, int]] = []
    # First ensure every block is connected internally (spanning chain)
    for blk in blocks:
        if len(blk) == 1:
            prog.append((OP_ADDI, blk[0], 0, (rng.getrandbits(64) | 1) & MASK64))
        else:
            for j in range(len(blk) - 1):
                op = rng.choice([OP_ADD, OP_SUB, OP_MAC])
                prog.append((op, blk[j + 1], blk[j], (rng.getrandbits(64) | 1) & MASK64))
    while len(prog) < n_instr:
        blk = blocks[len(prog) % len(blocks)]
        if len(blk) == 1:
            op = rng.choice([OP_ADDI, OP_MULI])
            dst = blk[0]; src = blk[0]
        else:
            op = rng.choice([OP_ADD, OP_SUB, OP_MAC, OP_MULI, OP_ADDI, OP_SWAP])
            dst = rng.choice(blk)
            src = rng.choice(blk)
        imm = (rng.getrandbits(64) | 1) & MASK64
        prog.append((op, dst, src, imm))
    return prog[:n_instr]


def generate_blockdiag_mixed_program(
    n_segments: int, lin_len: int, block_sizes: Sequence[int], nl_len: int = 4, seed: int = 8301
) -> List[Tuple[int, int, int, int]]:
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    for s in range(n_segments):
        seg = generate_blockdiag_loop_body(lin_len, block_sizes, seed=seed + s * 37, permute=True)
        prog.extend(seg)
        active_pool = list(range(min(CONST_LANE, sum(block_sizes))))
        for _ in range(nl_len):
            op = rng.choice([OP_XOR, OP_SHR, OP_ANDI, OP_CMOV_NZ])
            dst = rng.choice(active_pool)
            src = rng.choice(active_pool)
            imm = rng.randint(1, 31) if op == OP_SHR else ((rng.getrandbits(64) | 1) & MASK64)
            prog.append((op, dst, src, imm))
    return prog


def eval_v83_python_oracle(
    prog: List[Tuple[int, int, int, int]], iters: int = 1, batch_size: int = 16,
    tx_abort_every: int = 10, seed: int = 8301,
) -> int:
    rng = (seed * 0x9E3779B97F4A7C15 + 1) & MASK64

    def splitmix64() -> int:
        nonlocal rng
        rng = (rng + 0x9E3779B97F4A7C15) & MASK64
        z = rng
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    S = [[0] * batch_size for _ in range(DIM)]
    for r in range(CONST_LANE):
        for b in range(batch_size):
            S[r][b] = splitmix64()
    for b in range(batch_size):
        S[CONST_LANE][b] = 1
    snap = [row[:] for row in S]

    for _ in range(iters):
        for op, dst, src, imm in prog:
            if dst >= CONST_LANE:
                continue
            imm &= MASK64
            rd = S[dst]; rs = S[src]
            if op == OP_MOV:
                if dst != src and src < DIM:
                    S[dst] = rs[:]
            elif op == OP_ADD:
                for b in range(batch_size): rd[b] = (rd[b] + rs[b]) & MASK64
            elif op == OP_SUB:
                for b in range(batch_size): rd[b] = (rd[b] - rs[b]) & MASK64
            elif op == OP_ADDI:
                for b in range(batch_size): rd[b] = (rd[b] + imm) & MASK64
            elif op == OP_MULI:
                for b in range(batch_size): rd[b] = (rd[b] * imm) & MASK64
            elif op == OP_MAC:
                for b in range(batch_size): rd[b] = (rd[b] + imm * rs[b]) & MASK64
            elif op == OP_SWAP:
                if dst != src and src < CONST_LANE:
                    S[dst], S[src] = rs, rd
            elif op == OP_LOADI:
                for b in range(batch_size): rd[b] = imm
            elif op == OP_XOR:
                for b in range(batch_size): rd[b] ^= rs[b]
            elif op == OP_SHR:
                sh = imm & 63
                for b in range(batch_size): rd[b] >>= sh
            elif op == OP_ANDI:
                for b in range(batch_size): rd[b] &= imm
            elif op == OP_CMOV_NZ:
                for b in range(batch_size):
                    if rs[b] != 0:
                        rd[b] = imm

    if tx_abort_every > 0:
        for b in range(0, batch_size, tx_abort_every):
            for r in range(DIM):
                S[r][b] = snap[r][b]

    x = 0
    for r in range(DIM):
        for b in range(batch_size):
            x ^= (S[r][b] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64
            x &= MASK64
    return x


CUDA_BLOCKDIAG_V83 = r"""// GPU-Native OS v8.3 (`GNO-BLOCKDIAG-IR`): SM80+/SM90+ Multi-Block-Diagonal Zero-Sync Kernel
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
#include <stdint.h>
#define GNO_V83_MAX_DIM 64u

// Grid.y = block_id (decoupled WCC subsystem), Grid.x = batch tile (zero cross-block sync required)
__global__ void gno_v83_apply_blockdiag_inplace_kernel(
    const uint64_t * __restrict__ M_pool,
    const uint32_t * __restrict__ pool_offsets,
    const uint32_t * __restrict__ block_dims,
    const uint8_t  * __restrict__ active_regs_flat, // [block_id * 64 + idx]
    uint64_t * __restrict__ S,
    uint32_t B
) {
    const uint32_t blk = blockIdx.y;
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t d = block_dims[blk];
    if (b >= B || d == 0u || d >= GNO_V83_MAX_DIM) return;
    const uint32_t ds = d + 1u;
    const uint64_t *M = &M_pool[pool_offsets[blk]];
    const uint8_t *regs = &active_regs_flat[blk * GNO_V83_MAX_DIM];
    uint64_t loc[GNO_V83_MAX_DIM];
    for (uint32_t c = 0u; c < d; c++) loc[c] = S[(size_t)regs[c] * B + b];
    loc[d] = 1ULL;
    for (uint32_t r = 0u; r < d; r++) {
        uint64_t acc = 0ULL;
        const uint64_t *mr = &M[r * ds];
        for (uint32_t c = 0u; c < ds; c++) acc += mr[c] * loc[c];
        S[(size_t)regs[r] * B + b] = acc;
    }
}
"""


def emit_v83_cuda_spec(out_path: Optional[str] = None) -> Dict[str, Any]:
    path = out_path or os.path.join(DIR, "gno_v83_blockdiag_megakernel.cu")
    with open(path, "w", encoding="utf-8") as f:
        f.write(CUDA_BLOCKDIAG_V83)
    return {
        "cuda_path": path,
        "sha256_12": hashlib.sha256(CUDA_BLOCKDIAG_V83.encode("utf-8")).hexdigest()[:12],
        "lines": len(CUDA_BLOCKDIAG_V83.splitlines()),
        "physical_gpu_ready": False,
    }
