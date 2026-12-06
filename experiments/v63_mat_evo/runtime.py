"""GPU-Native OS v6.3 Runtime (`GNO-MAT-EVO`):
Hierarchical Exact-Integer Matrix/Sparse-Delta ISA over Z/2^64Z +
Independent Pure-Python Scalar Oracle + SymPy Formal Ring Verification +
Portable CUDA SM90+ & WebGPU/WGSL Backends.
"""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

_DIR = os.path.dirname(os.path.abspath(__file__))

EXEC_SCALAR = 0
EXEC_DENSE = 1
EXEC_SPARSE = 2
EXEC_AUTO = 3

OP_NOP = 0
OP_MOVI = 1
OP_COPY = 2
OP_ADD64 = 3
OP_SUB64 = 4
OP_ADDI64 = 5
OP_MULI64 = 6
OP_MACI64 = 7
OP_ADD32 = 8
OP_XOR64 = 9
OP_SHR64 = 10
OP_LD64 = 11
OP_ST64 = 12
OP_TX_BEGIN = 13
OP_TX_COMMIT = 14
OP_TX_ABORT = 15
OP_HALT = 16

MEM_WORDS = 256
MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1


def _mix64(z: int) -> int:
    z &= MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


class GnoV63InsnC(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("rd", ctypes.c_uint8),
        ("rs1", ctypes.c_uint8),
        ("rs2", ctypes.c_uint8),
        ("imm", ctypes.c_int32),
    ]


class GnoV63ConfigC(ctypes.Structure):
    _fields_ = [
        ("exec_mode", ctypes.c_uint32),
        ("fusion_window", ctypes.c_uint32),
        ("sparsity_pct", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("simd_width", ctypes.c_uint32),
        ("workers", ctypes.c_uint32),
    ]


class GnoV63BatchResultC(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("compile_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("num_procs", ctypes.c_uint32),
        ("total_insns_executed", ctypes.c_uint32),
        ("blocks_compiled", ctypes.c_uint32),
        ("blocks_dense", ctypes.c_uint32),
        ("blocks_sparse", ctypes.c_uint32),
        ("total_nnz", ctypes.c_uint32),
        ("total_tx_aborts", ctypes.c_uint32),
        ("peak_mem_bytes", ctypes.c_uint64),
        ("reg_xor_64", ctypes.c_uint64),
        ("mem_xor_64", ctypes.c_uint64),
    ]


DEFAULT_V63_CFG: Dict[str, int] = {
    "exec_mode": EXEC_AUTO,
    "fusion_window": 16,
    "sparsity_pct": 35,
    "batch_size": 32,
    "simd_width": 8,
    "workers": 2,
}


def verify_formal_ring_equivalence_sympy() -> Dict[str, Any]:
    """Symbolically verifies ring associativity (M2 * M1) * s == M2 * (M1 * s)
    and sparse delta decomposition (I + dM) * s == s + dM * s over integer symbols.
    """
    try:
        import sympy as sp
    except ImportError:
        return {"sympy_available": False, "proved": False}

    s0, s1, s2 = sp.symbols("s0 s1 s2", integer=True)
    a, b, c = sp.symbols("a b c", integer=True)
    s = sp.Matrix([s0, s1, s2, 1])

    M1 = sp.Matrix([
        [1, a, 0, b],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])
    M2 = sp.Matrix([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [c, 0, -1, 0],
        [0, 0, 0, 1],
    ])
    M_fused = M2 * M1
    I4 = sp.eye(4)
    dM = M_fused - I4

    diff_assoc = sp.simplify((M_fused * s) - (M2 * (M1 * s)))
    diff_sparse = sp.simplify((M_fused * s) - (s + dM * s))
    proved = (diff_assoc == sp.zeros(4, 1)) and (diff_sparse == sp.zeros(4, 1))
    return {
        "sympy_available": True,
        "proved": bool(proved),
        "identities_checked": ["(M2*M1)*s == M2*(M1*s)", "(I+dM)*s == s + dM*s"],
    }


def eval_mat_evo_python_oracle(
    prog: List[Tuple[int, int, int, int, int]],
    num_procs: int = 16,
    seed: int = 2901,
) -> Dict[str, Any]:
    """Independent pure-Python scalar reference oracle (Level 0, zero matrix fusion)."""
    reg_xor_all = 0
    mem_xor_all = 0
    total_aborts = 0

    for pid in range(num_procs):
        regs = [_mix64((seed ^ (pid << 32) ^ r) & MASK64) for r in range(16)]
        mem = [_mix64((seed ^ (pid << 40) ^ (m << 8)) & MASK64) for m in range(MEM_WORDS)]
        undo: List[Tuple[int, int]] = []
        in_tx = False

        for op, rd, rs1, rs2, imm in prog:
            rd &= 15
            rs1 &= 15
            rs2 &= 15
            imm32 = ctypes.c_int32(imm).value
            uimm = imm32 & MASK64
            if op == OP_NOP:
                pass
            elif op == OP_MOVI:
                regs[rd] = uimm
            elif op == OP_COPY:
                regs[rd] = regs[rs1]
            elif op == OP_ADD64:
                regs[rd] = (regs[rs1] + regs[rs2]) & MASK64
            elif op == OP_SUB64:
                regs[rd] = (regs[rs1] - regs[rs2]) & MASK64
            elif op == OP_ADDI64:
                regs[rd] = (regs[rs1] + uimm) & MASK64
            elif op == OP_MULI64:
                regs[rd] = (regs[rs1] * uimm) & MASK64
            elif op == OP_MACI64:
                regs[rd] = (regs[rd] + regs[rs1] * uimm) & MASK64
            elif op == OP_ADD32:
                regs[rd] = ((regs[rs1] & MASK32) + (regs[rs2] & MASK32)) & MASK32
            elif op == OP_XOR64:
                regs[rd] = (regs[rs1] ^ regs[rs2]) & MASK64
            elif op == OP_SHR64:
                regs[rd] = (regs[rs1] >> (imm32 & 63)) & MASK64
            elif op == OP_LD64:
                addr = (regs[rs1] + uimm) & (MEM_WORDS - 1)
                regs[rd] = mem[addr]
            elif op == OP_ST64:
                addr = (regs[rs1] + uimm) & (MEM_WORDS - 1)
                if in_tx and len(undo) < 32:
                    undo.append((addr, mem[addr]))
                mem[addr] = regs[rs2]
            elif op == OP_TX_BEGIN:
                in_tx = True
                undo.clear()
            elif op == OP_TX_COMMIT:
                in_tx = False
                undo.clear()
            elif op == OP_TX_ABORT:
                while undo:
                    a, ov = undo.pop()
                    mem[a] = ov
                in_tx = False
                total_aborts += 1
            elif op == OP_HALT:
                break

        for r, rv in enumerate(regs):
            reg_xor_all ^= _mix64(((pid << 40) ^ (r << 32) ^ rv) & MASK64)
        for m, mv in enumerate(mem):
            mem_xor_all ^= _mix64(((pid << 40) ^ (m << 20) ^ mv) & MASK64)

    return {
        "num_procs": num_procs,
        "total_tx_aborts": total_aborts,
        "reg_xor_64": reg_xor_all,
        "mem_xor_64": mem_xor_all,
    }


class GnoV63NativeKernel:
    """Compiles and wraps `v63_kernel.c` with `-O3 -march=native -Wall -Wextra -Werror`."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix=".gno_v63_build_", dir=_DIR if os.access(_DIR, os.W_OK) else None)
        self._so_path = os.path.join(self._tmpdir, "libgno_v63.so")
        src = os.path.join(_DIR, "v63_kernel.c")
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11",
            "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", "-pthread",
            src, "-o", self._so_path,
        ]
        subprocess.run(cmd, check=True)
        self._lib = ctypes.CDLL(self._so_path)
        self._lib.gno_v63_run_batch.argtypes = [
            ctypes.POINTER(GnoV63InsnC), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint64, ctypes.POINTER(GnoV63ConfigC), ctypes.POINTER(GnoV63BatchResultC),
        ]
        self._lib.gno_v63_run_batch.restype = ctypes.c_int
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

    def run_batch(
        self,
        prog: List[Tuple[int, int, int, int, int]],
        num_procs: int = 256,
        seed: int = 2901,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = dict(DEFAULT_V63_CFG)
        if config:
            c.update(config)
        arr = (GnoV63InsnC * len(prog))(*[GnoV63InsnC(op, rd, rs1, rs2, imm) for (op, rd, rs1, rs2, imm) in prog])
        cfg = GnoV63ConfigC(
            exec_mode=int(c["exec_mode"]),
            fusion_window=int(c["fusion_window"]),
            sparsity_pct=int(c["sparsity_pct"]),
            batch_size=int(c["batch_size"]),
            simd_width=int(c["simd_width"]),
            workers=int(c["workers"]),
        )
        out = GnoV63BatchResultC()
        rc = self._lib.gno_v63_run_batch(arr, len(prog), num_procs, seed, ctypes.byref(cfg), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"gno_v63_run_batch failed: rc={rc}")
        return {
            "elapsed_us": float(out.elapsed_us),
            "compile_us": float(out.compile_us),
            "exec_us": float(out.exec_us),
            "m_ops_per_sec": float(out.m_ops_per_sec),
            "num_procs": int(out.num_procs),
            "total_insns_executed": int(out.total_insns_executed),
            "blocks_compiled": int(out.blocks_compiled),
            "blocks_dense": int(out.blocks_dense),
            "blocks_sparse": int(out.blocks_sparse),
            "total_nnz": int(out.total_nnz),
            "total_tx_aborts": int(out.total_tx_aborts),
            "peak_mem_bytes": int(out.peak_mem_bytes),
            "reg_xor_64": int(out.reg_xor_64),
            "mem_xor_64": int(out.mem_xor_64),
        }


_V63_CUDA_SOURCE = r'''// GPU-Native OS v6.3 (`GNO-MAT-EVO`): SM70+/SM90+ Sparse Delta-CSR Matrix ISA Megakernel
// NOTE: `physical_gpu_ready = false` in CPU-only sandbox; emitted for physical GPU ncu profiling only.

#include <stdint.h>

struct SparseDeltaBlockDev {
    uint8_t  num_dirty_rows;
    uint8_t  dirty_row[16];
    uint16_t row_ptr[17];
    uint8_t  col_idx[289];
    uint64_t coeffs[289];
};

__global__ void gno_v63_sparse_delta_warp_kernel(
    const SparseDeltaBlockDev* __restrict__ blocks,
    uint32_t num_blocks,
    uint64_t* __restrict__ reg_soa,
    uint32_t num_procs
) {
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= num_procs) return;

    uint64_t s[17];
    #pragma unroll
    for (int r = 0; r < 16; r++) s[r] = reg_soa[(size_t)r * num_procs + pid];
    s[16] = 1ULL;

    for (uint32_t b = 0u; b < num_blocks; b++) {
        const SparseDeltaBlockDev& blk = blocks[b];
        uint64_t tmp[16];
        for (uint8_t di = 0u; di < blk.num_dirty_rows; di++) {
            uint8_t r = blk.dirty_row[di];
            uint64_t acc = s[r];
            for (uint16_t nz = blk.row_ptr[di]; nz < blk.row_ptr[di + 1u]; nz++) {
                acc += s[blk.col_idx[nz]] * blk.coeffs[nz];
            }
            tmp[di] = acc;
        }
        for (uint8_t di = 0u; di < blk.num_dirty_rows; di++) {
            s[blk.dirty_row[di]] = tmp[di];
        }
    }
    #pragma unroll
    for (int r = 0; r < 16; r++) reg_soa[(size_t)r * num_procs + pid] = s[r];
}
'''

_V63_WGSL_SOURCE = r'''// GPU-Native OS v6.3 (`GNO-MAT-EVO`): Vendor-Neutral WebGPU/WGSL Sparse Delta-CSR Kernel
struct SparseEntry { row: u32, col: u32, coeff: u32, pad: u32 };

@group(0) @binding(0) var<storage, read>       entries: array<SparseEntry>;
@group(0) @binding(1) var<storage, read_write> reg_soa: array<u32>;

@compute @workgroup_size(64)
fn gno_v63_sparse_delta_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    let n = arrayLength(&entries);
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        let e = entries[i];
        let src = reg_soa[e.col * 64u + pid];
        reg_soa[e.row * 64u + pid] = reg_soa[e.row * 64u + pid] + src * e.coeff;
    }
}
'''


def emit_v63_cuda_megakernel(out_path: Optional[str] = None) -> str:
    path = out_path or os.path.join(_DIR, "gno_v63_mat_evo_megakernel.cu")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_V63_CUDA_SOURCE)
    return hashlib.sha256(_V63_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]


def emit_v63_wgsl_kernel(out_path: Optional[str] = None) -> str:
    path = out_path or os.path.join(_DIR, "gno_v63_mat_evo_portable.wgsl")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_V63_WGSL_SOURCE)
    return hashlib.sha256(_V63_WGSL_SOURCE.encode("utf-8")).hexdigest()[:12]
