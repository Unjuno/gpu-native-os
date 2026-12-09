"""Runtime wrapper, independent pure-Python exact Z/2^64Z scalar ISA oracle,
program generator, and SM80+/SM90+ CUDA tensor-ISA megakernel emitter for v8.0 (`GNO-TENSOR-ISA`).
"""
import ctypes
import hashlib
import os
import random
import subprocess
from typing import Any, Dict, List, Optional, Tuple

DIR = os.path.dirname(os.path.abspath(__file__))
SRC_C = os.path.join(DIR, "gno_v80_tensor_isa.c")
HDR_H = os.path.join(DIR, "gno_v80_tensor_isa.h")
LIB_SO = os.path.join(DIR, "libgno_v80_tensor_isa.so")

DIM = 64
CONST_LANE = 63
MASK64 = (1 << 64) - 1

OP_MOV = 0
OP_ADD = 1
OP_SUB = 2
OP_ADDI = 3
OP_MULI = 4
OP_MAC = 5
OP_SWAP = 6
OP_LOADI = 7

MODE_MAP = {
    "scalar": 0,
    "sparse_csr": 1,
    "dense_simd": 2,
    "auto": 3,
}
MODE_NAMES = {v: k for k, v in MODE_MAP.items()}


class GnoV80InstrC(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class GnoV80BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_instr", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("nnz", ctypes.c_uint32),
        ("density", ctypes.c_double),
        ("compile_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("tx_abort_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("g_eff_ops_per_sec", ctypes.c_double),
        ("state_xor_64", ctypes.c_uint64),
        ("avx512_active", ctypes.c_uint32),
        ("tx_aborted", ctypes.c_uint32),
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


class GnoV80TensorISA:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL(_ensure_built())
        self.lib.gno_v80_run_bench.argtypes = [
            ctypes.POINTER(GnoV80InstrC),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(GnoV80BenchResultC),
        ]
        self.lib.gno_v80_run_bench.restype = ctypes.c_int

    def run_bench(
        self,
        prog: List[Tuple[int, int, int, int]],
        batch_size: int = 1024,
        mode: str = "auto",
        density_thresh_permille: int = 400,
        tx_abort_every: int = 10,
        seed: int = 8001,
    ) -> Dict[str, Any]:
        arr = (GnoV80InstrC * len(prog))()
        for i, (op, dst, src, imm) in enumerate(prog):
            arr[i].op = op
            arr[i].dst = dst
            arr[i].src = src
            arr[i].pad = 0
            arr[i].imm = imm & MASK64
        out = GnoV80BenchResultC()
        rc = self.lib.gno_v80_run_bench(
            arr, len(prog), batch_size, MODE_MAP[mode], density_thresh_permille, tx_abort_every, seed, ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v80_run_bench failed rc={rc}")
        return {k: getattr(out, k) for k, _ in GnoV80BenchResultC._fields_}


def generate_program(n_instr: int, mix_profile: str = "sparse", seed: int = 8001) -> List[Tuple[int, int, int, int]]:
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    for i in range(n_instr):
        if mix_profile == "sparse":
            op = rng.choice([OP_ADDI, OP_MULI, OP_ADD, OP_SWAP, OP_MOV])
            dst = rng.randint(0, 62)
            src = rng.randint(0, 62)
        elif mix_profile == "medium":
            op = rng.choice([OP_ADD, OP_SUB, OP_MAC, OP_MULI, OP_ADDI])
            dst = rng.randint(0, 31)
            src = rng.randint(0, 62)
        elif mix_profile == "hot16":
            op = rng.choice([OP_ADD, OP_SUB, OP_MAC, OP_MULI, OP_ADDI])
            dst = rng.randint(0, 15)
            src = rng.randint(0, 15)
        else:
            op = rng.choice([OP_ADD, OP_SUB, OP_MAC])
            dst = i % 63
            src = (i + rng.randint(1, 15)) % 63
        imm = (rng.getrandbits(64) | 1) & MASK64
        prog.append((op, dst, src, imm))
    return prog


def eval_v80_python_oracle(
    prog: List[Tuple[int, int, int, int]],
    batch_size: int = 16,
    tx_abort_every: int = 10,
    seed: int = 8001,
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

    for op, dst, src, imm in prog:
        if dst >= CONST_LANE:
            continue
        imm &= MASK64
        rd = S[dst]
        rs = S[src]
        if op == OP_MOV:
            if dst != src and src < DIM:
                S[dst] = rs[:]
        elif op == OP_ADD:
            for b in range(batch_size):
                rd[b] = (rd[b] + rs[b]) & MASK64
        elif op == OP_SUB:
            for b in range(batch_size):
                rd[b] = (rd[b] - rs[b]) & MASK64
        elif op == OP_ADDI:
            for b in range(batch_size):
                rd[b] = (rd[b] + imm) & MASK64
        elif op == OP_MULI:
            for b in range(batch_size):
                rd[b] = (rd[b] * imm) & MASK64
        elif op == OP_MAC:
            for b in range(batch_size):
                rd[b] = (rd[b] + imm * rs[b]) & MASK64
        elif op == OP_SWAP:
            if dst != src and src < CONST_LANE:
                S[dst], S[src] = rs, rd
        elif op == OP_LOADI:
            for b in range(batch_size):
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


CUDA_TENSOR_ISA_V80 = r"""// GPU-Native OS v8.0 (`GNO-TENSOR-ISA`): SM80+/SM90+ Exact Z/2^64Z Fused Basic-Block Matrix Execution Kernel
// NOTE: Compiled & profiled on physical SM80+/SM90+ GPU only (`physical_gpu_ready = false` in CPU sandbox).
//
// First-principles GPU-Native OS ISA execution:
//   Each warp executes a fused K-instruction basic block M_block in (Z/2^64Z)^{64x64} across 32 OS task contexts
//   in lockstep (zero branch divergence, zero per-instruction decode, coalesced SoA register-state loads).

#include <stdint.h>

#define GNO_V80_DIM 64u

__global__ void gno_v80_csr_fused_block_kernel(
    const uint32_t * __restrict__ row_ptr,
    const uint16_t * __restrict__ col_idx,
    const uint64_t * __restrict__ val,
    const uint64_t * __restrict__ S_in,
    uint64_t * __restrict__ S_out,
    uint32_t B
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    for (uint32_t r = 0u; r < GNO_V80_DIM; r++) {
        const uint32_t p0 = row_ptr[r];
        const uint32_t p1 = row_ptr[r + 1u];
        uint64_t acc = 0ULL;
        for (uint32_t p = p0; p < p1; p++) {
            acc += val[p] * S_in[(size_t)col_idx[p] * B + b];
        }
        S_out[(size_t)r * B + b] = acc;
    }
}
"""


def emit_v80_cuda_spec(out_path: Optional[str] = None) -> Dict[str, Any]:
    path = out_path or os.path.join(DIR, "gno_v80_tensor_isa_megakernel.cu")
    with open(path, "w", encoding="utf-8") as f:
        f.write(CUDA_TENSOR_ISA_V80)
    return {
        "cuda_path": path,
        "sha256_12": hashlib.sha256(CUDA_TENSOR_ISA_V80.encode("utf-8")).hexdigest()[:12],
        "lines": len(CUDA_TENSOR_ISA_V80.splitlines()),
        "physical_gpu_ready": False,
    }
