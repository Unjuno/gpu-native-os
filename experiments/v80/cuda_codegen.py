"""GPU-Native OS v8.0 (`GNO-V80-AUTONOMOUS-GPU-MEGAKERNEL`):
Emits standalone dual-target SM80/SM90 CUDA + C++17 host-verifiable persistent megakernel `.cu` programs
from any raw 18-opcode flat bytecode stream (algebraic OS DCE + monoid coalescing + recursive super-matrix collapse).
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Sequence, Tuple

from experiments.v60.oracle_v60 import (
    MASK64,
    OP_ADD,
    OP_CAS,
    OP_CRASH_RECOVER,
    OP_DEL,
    OP_GET,
    OP_IPC_PUSH,
    OP_PUT,
    OP_SNAPSHOT,
    OP_TX_ABORT,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
    rotl64,
    splitmix64,
)
from experiments.v73.dag_compiler import (
    OP_BRIDGE_HASH_TO_REGS,
    OP_BRIDGE_REGS_TO_KV,
    OP_MAT_BASE,
    OP_MAT_END,
    FlatInst,
)

OP_IPC_XOR_CONST = 11


def _mat_identity(n: int) -> List[List[int]]:
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def _mat_mul_mod64(A: List[List[int]], B: List[List[int]]) -> List[List[int]]:
    n = len(A)
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        ar = A[i]
        cr = C[i]
        for k in range(n):
            aik = ar[k]
            if aik == 0:
                continue
            br = B[k]
            for j in range(n):
                cr[j] = (cr[j] + aik * br[j]) & MASK64
    return C


def _mat_left_apply_ops(M: List[List[int]], ops: Sequence[FlatInst], reg_dim: int) -> None:
    n = reg_dim + 1
    for oc, a, b, _c, kc, vi, _aux in ops:
        moc = oc - OP_MAT_BASE
        dst = a % reg_dim
        src = b % reg_dim
        coeff = kc & MASK64
        imm = vi & MASK64
        if moc == 0:
            M[dst] = [0] * n
            M[dst][reg_dim] = imm
        elif moc == 1:
            M[dst][reg_dim] = (M[dst][reg_dim] + imm) & MASK64
        elif moc == 2:
            sr = M[src]
            dr = M[dst]
            for j in range(n):
                dr[j] = (dr[j] + coeff * sr[j]) & MASK64
        elif moc == 3:
            if dst != src:
                M[dst] = list(M[src])
            M[dst][reg_dim] = (M[dst][reg_dim] + imm) & MASK64
        elif moc == 4:
            dr = M[dst]
            for j in range(n):
                dr[j] = (dr[j] * coeff) & MASK64
            dr[reg_dim] = (dr[reg_dim] + imm) & MASK64


def _mat_pow_mod64(M: List[List[int]], e: int) -> List[List[int]]:
    n = len(M)
    P = _mat_identity(n)
    B = [list(r) for r in M]
    while e > 0:
        if e & 1:
            P = _mat_mul_mod64(P, B)
        e >>= 1
        if e > 0:
            B = _mat_mul_mod64(B, B)
    return P


def _mat_key(ins: FlatInst) -> Tuple[int, int, int, int, int]:
    return (ins[0], ins[1], ins[2], ins[4] & MASK64, ins[5] & MASK64)


def _decompose_affine_py(blk: Sequence[FlatInst], depth: int = 0) -> List[Tuple[Sequence[FlatInst], int]]:
    """Recursive multi-loop extractor producing exact [(body_ops, repeats), ...]."""
    n = len(blk)
    if n < 16 or depth >= 10:
        return [(blk, 1)]
    keys = [_mat_key(x) for x in blk]
    # Try full-block divisor period first
    divs: List[int] = []
    d = 1
    while d * d <= n:
        if n % d == 0:
            if d <= n // 2:
                divs.append(d)
            q = n // d
            if q != d and q <= n // 2:
                divs.append(q)
        d += 1
    divs.sort()
    k0 = keys[0]
    for p in divs:
        if keys[p] == k0 and keys[n - p] == k0 and keys[p - 1] == keys[n - 1]:
            if keys[:-p] == keys[p:]:
                return [(blk[:p], n // p)]

    # Anchor-guided interior loop extraction
    if n >= 64:
        for a in (n // 2, n // 4, (3 * n) // 4):
            if a + 4 >= n:
                continue
            max_p = min(2048, (n - a) // 2)
            ka = keys[a]
            for p in range(1, max_p + 1):
                if keys[a + p] != ka:
                    continue
                if p > 1 and keys[a + 1] != keys[a + p + 1]:
                    continue
                if keys[a : a + p] != keys[a + p : a + 2 * p]:
                    continue
                rs = a
                while rs > 0 and keys[rs - 1] == keys[rs - 1 + p]:
                    rs -= 1
                re = a + 2 * p
                while re < n and keys[re - p] == keys[re]:
                    re += 1
                reps = (re - rs) // p
                if reps >= 4:
                    core_end = rs + reps * p
                    out: List[Tuple[Sequence[FlatInst], int]] = []
                    if rs > 0:
                        out.extend(_decompose_affine_py(blk[:rs], depth + 1))
                    out.append((blk[rs : rs + p], reps))
                    if core_end < n:
                        out.extend(_decompose_affine_py(blk[core_end:], depth + 1))
                    return out
    return [(blk, 1)]


def compile_stream_to_v80_ir(insts: Sequence[FlatInst], reg_dim: int) -> Dict[str, Any]:
    """Compiles raw 18-op flat bytecode into algebraic OS IR + exact uint64 super-matrices for GPU megakernel codegen."""
    nodes: List[Dict[str, Any]] = []
    opt_os_buf: List[FlatInst] = []
    raw_affine_buf: List[FlatInst] = []
    super_mats: List[List[int]] = []
    total_os_raw = 0
    total_affine_raw = 0
    detected_loops = 0

    n = len(insts)
    i = 0
    while i < n:
        oc = insts[i][0]
        if oc <= OP_CRASH_RECOVER:
            start = i
            while i < n and insts[i][0] <= OP_CRASH_RECOVER:
                i += 1
            total_os_raw += (i - start)

            # Pass 1: TX_ABORT & SNAPSHOT..CRASH_RECOVER dead-epoch annihilation
            p1: List[int] = []
            in_tx = False
            tx_mark = 0
            snap_pos = -1
            tx_commits = 0
            tx_aborts = 0
            for j in range(start, i):
                jop = insts[j][0]
                if jop == OP_GET:
                    continue
                elif jop == OP_TX_BEGIN:
                    if not in_tx:
                        in_tx = True
                        tx_mark = len(p1)
                elif jop == OP_TX_COMMIT:
                    if in_tx:
                        in_tx = False
                        tx_commits += 1
                elif jop == OP_TX_ABORT:
                    if in_tx:
                        del p1[tx_mark:]
                        in_tx = False
                        tx_aborts += 1
                elif jop == OP_SNAPSHOT:
                    if in_tx:
                        del p1[tx_mark:]
                        in_tx = False
                        tx_aborts += 1
                    p1.append(j)
                    snap_pos = len(p1)
                elif jop == OP_CRASH_RECOVER:
                    in_tx = False
                    if snap_pos >= 0:
                        del p1[snap_pos:]
                    else:
                        p1 = [j]
                else:
                    p1.append(j)

            # Pass 2: Intra-epoch monoid coalescing + static IPC XOR folding
            opt_off = len(opt_os_buf)
            epoch_ipc = 0
            coal: Dict[int, Tuple[int, int]] = {}  # key -> (state: 1=PUT,2=ADD,3=DEL, val)

            def _flush() -> None:
                nonlocal epoch_ipc
                if epoch_ipc != 0:
                    opt_os_buf.append((OP_IPC_XOR_CONST, 0, 0, 0, 0, epoch_ipc & MASK64, 0))
                    epoch_ipc = 0
                for k, (st, val) in coal.items():
                    if st == 1:
                        opt_os_buf.append((OP_PUT, 0, 0, 0, k, val & MASK64, 0))
                    elif st == 2:
                        opt_os_buf.append((OP_ADD, 0, 0, 0, k, val & MASK64, 0))
                    elif st == 3:
                        opt_os_buf.append((OP_DEL, 0, 0, 0, k, 0, 0))
                coal.clear()

            limit = tx_mark if in_tx else len(p1)
            for idx_k in range(limit):
                gidx = p1[idx_k]
                ins = insts[gidx]
                iop, a, b, _c, kc, vi, aux = ins
                if iop in (OP_SNAPSHOT, OP_CRASH_RECOVER):
                    _flush()
                    opt_os_buf.append(ins)
                elif iop == OP_IPC_PUSH:
                    hdr = (((gidx << 16) | ((a & 0xFF) << 8) | (b & 0xFF)) & MASK64)
                    epoch_ipc ^= splitmix64(hdr) ^ rotl64(vi & MASK64, 23)
                elif iop == OP_PUT:
                    coal[kc] = (1, vi & MASK64)
                elif iop == OP_ADD:
                    cur = coal.get(kc)
                    if cur is None:
                        coal[kc] = (2, vi & MASK64)
                    elif cur[0] == 1:
                        coal[kc] = (1, (cur[1] + vi) & MASK64)
                    elif cur[0] == 2:
                        coal[kc] = (2, (cur[1] + vi) & MASK64)
                    else:
                        coal[kc] = (1, vi & MASK64)
                elif iop == OP_DEL:
                    coal[kc] = (3, 0)
                elif iop == OP_CAS:
                    cur = coal.get(kc)
                    if cur is not None and cur[0] == 1:
                        if cur[1] == (aux & MASK64):
                            coal[kc] = (1, vi & MASK64)
                    elif cur is not None and cur[0] == 3:
                        pass
                    else:
                        if cur is not None and cur[0] == 2:
                            opt_os_buf.append((OP_ADD, 0, 0, 0, kc, cur[1] & MASK64, 0))
                            del coal[kc]
                        opt_os_buf.append(ins)
            _flush()
            if in_tx:
                opt_os_buf.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
                for idx_k in range(tx_mark, len(p1)):
                    gidx = p1[idx_k]
                    ins = insts[gidx]
                    if ins[0] == OP_IPC_PUSH:
                        hdr = (((gidx << 16) | ((ins[1] & 0xFF) << 8) | (ins[2] & 0xFF)) & MASK64)
                        val = splitmix64(hdr) ^ rotl64(ins[5] & MASK64, 23)
                        opt_os_buf.append((OP_IPC_XOR_CONST, 0, 0, 0, 0, val & MASK64, 0))
                    else:
                        opt_os_buf.append(ins)

            nodes.append({
                "kind": 0,
                "off": opt_off,
                "len": len(opt_os_buf) - opt_off,
                "aux_id": 0,
                "bridge_arg": 0,
                "tx_commits_delta": tx_commits,
                "tx_aborts_delta": tx_aborts,
            })
        elif OP_MAT_BASE <= oc <= OP_MAT_END:
            start = i
            while i < n and OP_MAT_BASE <= insts[i][0] <= OP_MAT_END:
                i += 1
            blk = insts[start:i]
            total_affine_raw += len(blk)
            segs = _decompose_affine_py(blk)
            loops_in_blk = sum(1 for _b, r in segs if r > 1)
            detected_loops += loops_in_blk
            if loops_in_blk > 0:
                M = _mat_identity(reg_dim + 1)
                for body, reps in segs:
                    if reps == 1:
                        _mat_left_apply_ops(M, body, reg_dim)
                    else:
                        B = _mat_identity(reg_dim + 1)
                        _mat_left_apply_ops(B, body, reg_dim)
                        P = _mat_pow_mod64(B, reps)
                        M = _mat_mul_mod64(P, M)
                flat_m = [v for row in M for v in row]
                mat_id = len(super_mats)
                super_mats.append(flat_m)
                nodes.append({
                    "kind": 2, "off": 0, "len": 0, "aux_id": mat_id,
                    "bridge_arg": 0, "tx_commits_delta": 0, "tx_aborts_delta": 0,
                })
            else:
                off = len(raw_affine_buf)
                raw_affine_buf.extend(blk)
                nodes.append({
                    "kind": 1, "off": off, "len": len(blk), "aux_id": 0,
                    "bridge_arg": 0, "tx_commits_delta": 0, "tx_aborts_delta": 0,
                })
        elif oc in (OP_BRIDGE_HASH_TO_REGS, OP_BRIDGE_REGS_TO_KV):
            nodes.append({
                "kind": 3, "off": 0, "len": 1, "aux_id": oc,
                "bridge_arg": insts[i][1] & 0xFF, "tx_commits_delta": 0, "tx_aborts_delta": 0,
            })
            i += 1
        else:
            i += 1

    return {
        "reg_dim": reg_dim,
        "nodes": nodes,
        "opt_os_buf": opt_os_buf,
        "raw_affine_buf": raw_affine_buf,
        "super_mats": super_mats,
        "total_os_raw": total_os_raw,
        "total_os_compiled": len(opt_os_buf),
        "total_affine_raw": total_affine_raw,
        "detected_loops": detected_loops,
    }


def _fmt_inst_array(name: str, arr: Sequence[FlatInst]) -> str:
    if not arr:
        return f"static const GnoV80Inst {name}[1] = {{{{0,0,0,0,0ULL,0ULL,0ULL}}}};"
    lines = [f"static const GnoV80Inst {name}[{len(arr)}] = {{"]
    for oc, a, b, c, kc, vi, aux in arr:
        lines.append(f"  {{{oc}u,{a}u,{b}u,{c}u,{kc & MASK64}ULL,{vi & MASK64}ULL,{aux & MASK64}ULL}},")
    lines.append("};")
    return "\n".join(lines)


def emit_autonomous_cu_source(ir: Dict[str, Any], kv_cap: int = 8192) -> str:
    """Emits a standalone dual-target SM80/SM90 CUDA + C++17 host-verifiable `.cu` program."""
    reg_dim = ir["reg_dim"]
    nodes = ir["nodes"]
    opt_os = ir["opt_os_buf"]
    raw_af = ir["raw_affine_buf"]
    super_mats = ir["super_mats"]
    undo_cap = max(1024, len(opt_os) + 256)

    node_lines = [f"static const GnoV80DagNode G_NODES[{len(nodes)}] = {{"]
    for nd in nodes:
        node_lines.append(
            f"  {{{nd['kind']}u,{nd['off']}u,{nd['len']}u,{nd['aux_id']}u,"
            f"{nd['bridge_arg']}u,{nd['tx_commits_delta']}u,{nd['tx_aborts_delta']}u}},"
        )
    node_lines.append("};")

    flat_mats = [v for m in super_mats for v in m]
    if not flat_mats:
        mat_block = "static const uint64_t G_SUPER_MATS[1] = {0ULL};"
    else:
        mat_vals = ",".join(f"{v}ULL" for v in flat_mats)
        mat_block = f"static const uint64_t G_SUPER_MATS[{len(flat_mats)}] = {{{mat_vals}}};"

    return f"""// Auto-generated by GPU-Native OS v8.0 (`GNO-V80-AUTONOMOUS-GPU-MEGAKERNEL`)
#include "gno_v80_sm90_megakernel.cuh"
#include <cstdio>
#include <cstdlib>
#include <chrono>

{chr(10).join(node_lines)}
{_fmt_inst_array("G_OPT_OS", opt_os)}
{_fmt_inst_array("G_RAW_AFFINE", raw_af)}
{mat_block}

int main() {{
    const uint32_t kv_cap = {kv_cap}u;
    const uint32_t undo_cap = {undo_cap}u;
    const uint32_t reg_dim = {reg_dim}u;
    const uint32_t n_nodes = {len(nodes)}u;

#ifdef __CUDACC__
    GnoV80DagNode *d_nodes = nullptr;
    GnoV80Inst *d_os = nullptr, *d_af = nullptr;
    uint64_t *d_mats = nullptr;
    GnoV80KvSlot *d_slots = nullptr;
    GnoV80Undo *d_undo = nullptr;
    GnoV80DeviceState *d_st = nullptr;

    cudaMalloc(&d_nodes, sizeof(G_NODES));
    cudaMalloc(&d_os, sizeof(G_OPT_OS));
    cudaMalloc(&d_af, sizeof(G_RAW_AFFINE));
    cudaMalloc(&d_mats, sizeof(G_SUPER_MATS));
    cudaMalloc(&d_slots, kv_cap * sizeof(GnoV80KvSlot));
    cudaMalloc(&d_undo, undo_cap * sizeof(GnoV80Undo));
    cudaMalloc(&d_st, sizeof(GnoV80DeviceState));

    cudaMemcpy(d_nodes, G_NODES, sizeof(G_NODES), cudaMemcpyHostToDevice);
    cudaMemcpy(d_os, G_OPT_OS, sizeof(G_OPT_OS), cudaMemcpyHostToDevice);
    cudaMemcpy(d_af, G_RAW_AFFINE, sizeof(G_RAW_AFFINE), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mats, G_SUPER_MATS, sizeof(G_SUPER_MATS), cudaMemcpyHostToDevice);
    cudaMemset(d_slots, 0, kv_cap * sizeof(GnoV80KvSlot));

    GnoV80DeviceState h_st;
    memset(&h_st, 0, sizeof(h_st));
    h_st.slots = d_slots; h_st.cap = kv_cap; h_st.mask = kv_cap - 1u;
    h_st.undo = d_undo; h_st.undo_cap = undo_cap;
    cudaMemcpy(d_st, &h_st, sizeof(h_st), cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    gno_v80_autonomous_megakernel<<<1, 64>>>(d_nodes, n_nodes, d_os, d_af, d_mats, reg_dim, d_st);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    double exec_us = static_cast<double>(ms) * 1000.0;
    cudaMemcpy(&h_st, d_st, sizeof(h_st), cudaMemcpyDeviceToHost);
    const char *domain = "physical_cuda_gpu";
#else
    GnoV80KvSlot *slots = static_cast<GnoV80KvSlot *>(calloc(kv_cap, sizeof(GnoV80KvSlot)));
    GnoV80Undo *undo = static_cast<GnoV80Undo *>(calloc(undo_cap, sizeof(GnoV80Undo)));
    GnoV80DeviceState h_st;
    memset(&h_st, 0, sizeof(h_st));
    h_st.slots = slots; h_st.cap = kv_cap; h_st.mask = kv_cap - 1u;
    h_st.undo = undo; h_st.undo_cap = undo_cap;

    auto t0 = std::chrono::steady_clock::now();
    gno_v80_autonomous_megakernel(G_NODES, n_nodes, G_OPT_OS, G_RAW_AFFINE, G_SUPER_MATS, reg_dim, &h_st);
    auto t1 = std::chrono::steady_clock::now();
    double exec_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    free(slots);
    free(undo);
    const char *domain = "cpu_emulated_x86_64_dual_target";
#endif

    std::printf(
        "{{\\"domain\\":\\"%s\\",\\"exec_us\\":%.3f,\\"kv_hash\\":%llu,\\"reg_hash\\":%llu,"
        "\\"vm_digest\\":%llu,\\"ipc_xor\\":%llu,\\"tx_commits\\":%u,\\"tx_aborts\\":%u}}\\n",
        domain, exec_us,
        static_cast<unsigned long long>(h_st.final_kv_hash),
        static_cast<unsigned long long>(h_st.final_reg_hash),
        static_cast<unsigned long long>(h_st.final_vm_digest),
        static_cast<unsigned long long>(h_st.final_ipc_xor),
        h_st.tx_commits, h_st.tx_aborts
    );
    return 0;
}}
"""


def compile_and_run_dual_target(
    insts: Sequence[FlatInst],
    reg_dim: int,
    kv_cap: int = 8192,
    use_asan: bool = False,
    save_cu_path: str | None = None,
) -> Dict[str, Any]:
    """Compiles raw bytecode -> v8.0 `.cu` megakernel -> compiles with g++ (-Wall -Wextra -Werror) -> executes and returns parsed JSON."""
    ir = compile_stream_to_v80_ir(insts, reg_dim)
    cu_src = emit_autonomous_cu_source(ir, kv_cap=kv_cap)
    hdr_dir = os.path.dirname(os.path.abspath(__file__))

    if save_cu_path is not None:
        with open(save_cu_path, "w") as f:
            f.write(cu_src)

    with tempfile.TemporaryDirectory(dir=hdr_dir) as td:
        cpp_path = os.path.join(td, "megakernel_prog.cpp")
        bin_path = os.path.join(td, "megakernel_bin")
        with open(cpp_path, "w") as f:
            f.write(cu_src)
        cmd = ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{hdr_dir}"]
        if use_asan:
            cmd += ["-O1", "-g", "-fsanitize=address,undefined"]
        else:
            cmd += ["-O3", "-march=native"]
        cmd += [cpp_path, "-o", bin_path]
        subprocess.run(cmd, check=True)
        out = subprocess.check_output([bin_path], text=True).strip()
        res = json.loads(out)
        res["total_os_raw"] = ir["total_os_raw"]
        res["total_os_compiled"] = ir["total_os_compiled"]
        res["super_matrices_built"] = len(ir["super_mats"])
        res["detected_loops"] = ir["detected_loops"]
        res["dag_nodes"] = len(ir["nodes"])
        return res
