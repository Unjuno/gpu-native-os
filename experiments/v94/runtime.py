"""GPU-Native OS v9.4 (`GNO-V94-SPECULATIVE-TX-CONFLICT-OS`):
ctypes Runtime Wrapper, Dual-Target CUDA/C++17 Standalone Generator, and ASan/UBSan Verifier.
"""
from __future__ import annotations

import ctypes
import os
import statistics
import subprocess
import tempfile
from typing import Any, Dict, Sequence

from experiments.v60.oracle_v60 import MASK64
from experiments.v73.dag_compiler import FlatInst
from experiments.v86.runtime import _GnoV86InstC
from experiments.v92.runtime import (
    SIMD_MODE_NAMES,
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
)

V94_ENGINE_SERIAL_BARRIER = 0
V94_ENGINE_STATIC_SPEC = 1
V94_ENGINE_ADAPTIVE_SPEC = 2

V94_ENGINE_NAMES = {
    V94_ENGINE_SERIAL_BARRIER: "serial_tx_barrier_baseline",
    V94_ENGINE_STATIC_SPEC: "static_spec_batch",
    V94_ENGINE_ADAPTIVE_SPEC: "v94_speculative_adaptive",
}


class _GnoV94RunResultC(ctypes.Structure):
    _fields_ = [
        ("kv_hash", ctypes.c_uint64),
        ("reg_hash", ctypes.c_uint64),
        ("vm_digest", ctypes.c_uint64),
        ("ipc_xor", ctypes.c_uint64),
        ("tx_commits", ctypes.c_uint32),
        ("tx_aborts", ctypes.c_uint32),
        ("total_txs", ctypes.c_uint32),
        ("spec_batches_committed", ctypes.c_uint32),
        ("spec_txs_attempted", ctypes.c_uint32),
        ("spec_txs_committed_parallel", ctypes.c_uint32),
        ("spec_txs_rolled_back", ctypes.c_uint32),
        ("conflict_abort_count", ctypes.c_uint32),
        ("explicit_abort_count", ctypes.c_uint32),
        ("bloom_false_positives", ctypes.c_uint32),
        ("adaptive_throttles", ctypes.c_uint32),
        ("final_batch_size", ctypes.c_uint32),
        ("simd_mode_used", ctypes.c_uint32),
        ("dropped_inserts", ctypes.c_uint32),
        ("grow_count", ctypes.c_uint32),
        ("shrink_count", ctypes.c_uint32),
        ("scrub_count", ctypes.c_uint32),
        ("max_probe_steps", ctypes.c_uint32),
        ("total_probes", ctypes.c_uint64),
        ("kv_ops_exec", ctypes.c_uint64),
        ("recomputation_rate", ctypes.c_double),
        ("conflict_rate", ctypes.c_double),
        ("exec_p50_us", ctypes.c_double),
        ("exec_p95_us", ctypes.c_double),
        ("exec_p99_us", ctypes.c_double),
        ("simd_backend_name", ctypes.c_char * 16),
    ]


_LIB_CACHE: ctypes.CDLL | None = None


def _get_v94_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(exp_dir, "libgno_v94.so")
    src_path = os.path.join(exp_dir, "gno_v94_bridge.cpp")
    hdr_path = os.path.join(exp_dir, "gno_v94_speculative_tx_os.cuh")

    need_build = not os.path.exists(so_path)
    if not need_build:
        so_mtime = os.path.getmtime(so_path)
        if os.path.getmtime(src_path) > so_mtime or os.path.getmtime(hdr_path) > so_mtime:
            need_build = True

    if need_build:
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-pthread",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{exp_dir}",
            src_path,
            "-o",
            so_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"v9.4 shared lib compile failed:\n{res.stderr}")

    lib = ctypes.CDLL(so_path)
    lib.gno_v94_test_conflict_primitives.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.gno_v94_test_conflict_primitives.restype = ctypes.c_uint32

    lib.gno_v94_test_rollback_isolation.argtypes = [
        ctypes.POINTER(_GnoV86InstC),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.gno_v94_test_rollback_isolation.restype = ctypes.c_uint32

    lib.gno_v94_run_benchmark.argtypes = [
        ctypes.POINTER(_GnoV86InstC),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV94RunResultC),
    ]
    lib.gno_v94_run_benchmark.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def test_v94_conflict_primitives(a16: bytes, b16: bytes) -> Dict[str, int]:
    if len(a16) != 16 or len(b16) != 16:
        raise ValueError("a16 and b16 must be exactly 16 bytes")
    lib = _get_v94_lib()
    sc = ctypes.c_uint32()
    sw = ctypes.c_uint32()
    nt = ctypes.c_uint32()
    rc = lib.gno_v94_test_conflict_primitives(a16, b16, ctypes.byref(sc), ctypes.byref(sw), ctypes.byref(nt))
    if rc != 0:
        raise RuntimeError(f"gno_v94_test_conflict_primitives failed rc={rc}")
    return {"scalar": int(sc.value), "swar64": int(sw.value), "native": int(nt.value)}


def test_v94_rollback_isolation(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 4,
) -> bool:
    lib = _get_v94_lib()
    n = len(insts)
    arr_t = _GnoV86InstC * max(1, n)
    arr = arr_t()
    for i, (oc, a, b, c, kc, vi, aux) in enumerate(insts):
        arr[i] = _GnoV86InstC(
            oc & 0xFF, a & 0xFF, b & 0xFFFF, c & 0xFFFFFFFF,
            kc & MASK64, vi & MASK64, aux & MASK64,
        )
    zero_leak = ctypes.c_uint32(0)
    rc = lib.gno_v94_test_rollback_isolation(arr, n, reg_dim, n_shards, ctypes.byref(zero_leak))
    if rc != 0:
        raise RuntimeError(f"gno_v94_test_rollback_isolation failed rc={rc}")
    return bool(zero_leak.value == 1)


def run_v94_spec_tx_bench(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 4,
    init_total_cap: int = 4096,
    max_total_cap: int = 65536,
    engine_mode: int = V94_ENGINE_ADAPTIVE_SPEC,
    spec_batch_size: int = 8,
    conflict_abort_thresh: int = 35,
    simd_mode: int = SIMD_MODE_SSE2_128,
    min_par_ops: int = 4096,
    n_exec_trials: int = 15,
    n_repeats: int = 1,
) -> Dict[str, Any]:
    lib = _get_v94_lib()
    n = len(insts)
    arr_t = _GnoV86InstC * max(1, n)
    arr = arr_t()
    for i, (oc, a, b, c, kc, vi, aux) in enumerate(insts):
        arr[i] = _GnoV86InstC(
            oc & 0xFF, a & 0xFF, b & 0xFFFF, c & 0xFFFFFFFF,
            kc & MASK64, vi & MASK64, aux & MASK64,
        )

    runs = []
    for _ in range(max(1, n_repeats)):
        out = _GnoV94RunResultC()
        rc = lib.gno_v94_run_benchmark(
            arr, n, reg_dim, n_shards, init_total_cap, max_total_cap,
            engine_mode, spec_batch_size, conflict_abort_thresh, simd_mode,
            min_par_ops, n_exec_trials, ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v94_run_benchmark failed with rc={rc}")
        avg_probes = float(out.total_probes) / max(1, int(out.kv_ops_exec))
        runs.append({
            "kv_hash": int(out.kv_hash),
            "reg_hash": int(out.reg_hash),
            "vm_digest": int(out.vm_digest),
            "ipc_xor": int(out.ipc_xor),
            "tx_commits": int(out.tx_commits),
            "tx_aborts": int(out.tx_aborts),
            "total_txs": int(out.total_txs),
            "spec_batches_committed": int(out.spec_batches_committed),
            "spec_txs_attempted": int(out.spec_txs_attempted),
            "spec_txs_committed_parallel": int(out.spec_txs_committed_parallel),
            "spec_txs_rolled_back": int(out.spec_txs_rolled_back),
            "conflict_abort_count": int(out.conflict_abort_count),
            "explicit_abort_count": int(out.explicit_abort_count),
            "bloom_false_positives": int(out.bloom_false_positives),
            "adaptive_throttles": int(out.adaptive_throttles),
            "final_batch_size": int(out.final_batch_size),
            "simd_mode_used": int(out.simd_mode_used),
            "simd_backend_name": out.simd_backend_name.decode("utf-8", errors="replace"),
            "dropped_inserts": int(out.dropped_inserts),
            "grow_count": int(out.grow_count),
            "shrink_count": int(out.shrink_count),
            "scrub_count": int(out.scrub_count),
            "max_probe_steps": int(out.max_probe_steps),
            "avg_probe_steps": round(avg_probes, 4),
            "total_probes": int(out.total_probes),
            "kv_ops_exec": int(out.kv_ops_exec),
            "recomputation_rate": round(float(out.recomputation_rate), 4),
            "conflict_rate": round(float(out.conflict_rate), 4),
            "exec_p50_us": float(out.exec_p50_us),
            "exec_p95_us": float(out.exec_p95_us),
            "exec_p99_us": float(out.exec_p99_us),
        })

    for r in runs[1:]:
        if r["vm_digest"] != runs[0]["vm_digest"] or r["kv_hash"] != runs[0]["kv_hash"]:
            raise RuntimeError("Non-deterministic digest across repeated v9.4 runs!")

    res = dict(runs[0])
    if len(runs) > 1:
        for k in ("exec_p50_us", "exec_p95_us", "exec_p99_us"):
            res[k] = statistics.median([r[k] for r in runs])
    return res


def emit_v94_standalone_cu_source(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 4,
    init_total_cap: int = 2048,
    max_total_cap: int = 32768,
) -> str:
    """Generates a self-contained dual-target C++17 / CUDA SM80/SM90 verifier for v9.4."""
    lines = [f"static const GnoV86Inst G_IN_INSTS[{max(1, len(insts))}] = {{"]
    for i, (oc, a, b, c, kc, vi, aux) in enumerate(insts):
        c_val = i if oc == 5 else (c & 0xFFFFFFFF)
        lines.append(f"  {{{oc}u,{a}u,{b}u,{c_val}u,{kc & MASK64}ULL,{vi & MASK64}ULL,{aux & MASK64}ULL}},")
    lines.append("};")
    init_sc = max(256, init_total_cap // n_shards)
    max_sc = max(init_sc, max_total_cap // n_shards)
    return f"""// Auto-generated by GPU-Native OS v9.4 (`GNO-V94-SPECULATIVE-TX-CONFLICT-OS`)
#include "gno_v94_speculative_tx_os.cuh"
#include <cstdio>
#include <vector>

{chr(10).join(lines)}

template <uint32_t SIMD_MODE>
static GnoV86GlobalState run_spec_mode(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t batch_size,
    bool needs_undo,
    const GnoV87ShardMap &smap,
    uint32_t n_shards,
    uint32_t reg_dim,
    uint32_t init_sc,
    uint32_t max_sc,
    uint32_t *conflicts_out
) {{
    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = n_ops + reg_dim + 256u;
    std::vector<uint8_t> ctrl(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV86Undo> undo(static_cast<size_t>(n_shards) * undo_cap);
    std::vector<GnoV94KeySlot> cslots(8192u, GnoV94KeySlot{{}});
    std::vector<uint64_t> bhashes(16384u, 0ULL);
    GnoV94ConflictScratch sc{{}};
    sc.slots = cslots.data();
    sc.batch_hashes = bhashes.data();
    sc.cap = 8192u;
    sc.mask = 8191u;
    sc.hashes_cap = 16384u;
    sc.gen = 1u;
    std::vector<GnoV86Inst> shard_buf[GNO_V86_MAX_SHARDS];

    GnoV86GlobalState st{{}};
    st.n_shards = n_shards;
    st.reg_dim = reg_dim;
    for (uint32_t s = 0u; s < n_shards; s++) {{
        st.shards[s].buf_ctrl[0] = ctrl.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
        st.shards[s].buf_ctrl[1] = ctrl.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
        st.shards[s].buf_pairs[0] = pairs.data() + static_cast<size_t>(s * 2u) * max_sc;
        st.shards[s].buf_pairs[1] = pairs.data() + static_cast<size_t>(s * 2u + 1u) * max_sc;
        st.shards[s].cap = init_sc;
        st.shards[s].mask = init_sc - 1u;
        st.shards[s].min_cap = init_sc;
        st.shards[s].max_cap = max_sc;
        st.shards[s].peak_cap = init_sc;
        st.shards[s].undo = undo.data() + static_cast<size_t>(s) * undo_cap;
        st.shards[s].undo_cap = undo_cap;
    }}

    const uint8_t *v2s = smap.vbucket_to_shard;
    GnoV94TxSpan spans[GNO_V94_MAX_SPEC_BATCH];
    uint32_t total_conf = 0u;
    uint32_t i = 0u;
    while (i < n_ops) {{
        if (!st.in_tx && ops[i].op == GNO_V86_OP_TX_BEGIN && batch_size > 1u) {{
            uint32_t nb = 0u;
            uint32_t cursor = i;
            while (nb < batch_size && cursor < n_ops && ops[cursor].op == GNO_V86_OP_TX_BEGIN) {{
                if (!gno_v94_try_parse_spec_tx(ops, n_ops, cursor, &spans[nb])) break;
                cursor = spans[nb].end_idx + 1u;
                nb++;
            }}
            if (nb >= 2u) {{
                uint32_t nc = 0u, nfp = 0u;
                gno_v94_detect_tx_conflicts<SIMD_MODE>(ops, spans, nb, &sc, &nc, &nfp);
                total_conf += nc;
                for (uint32_t s = 0u; s < n_shards; s++) shard_buf[s].clear();
                uint32_t n_par = 0u;
                for (uint32_t t = 0u; t < nb; t++) {{
                    if (spans[t].status == GNO_V94_TX_CONFLICT_FREE && spans[t].explicit_abort == 0u) {{
                        n_par++;
                        for (uint32_t j = 0u; j < spans[t].body_len; j++) {{
                            const GnoV86Inst &bi = ops[spans[t].body_start + j];
                            if (bi.op <= GNO_V86_OP_DEL) {{
                                uint64_t h = gno_v86_splitmix64(bi.key_or_coeff);
                                uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
                                shard_buf[s].push_back(bi);
                            }} else if (bi.op == GNO_V86_OP_IPC_PUSH) {{
                                gno_v87_exec_seq_slice(&bi, 1u, &st);
                            }}
                        }}
                    }}
                }}
                if (n_par > 0u) {{
                    for (uint32_t s = 0u; s < n_shards; s++) {{
                        if (!shard_buf[s].empty()) {{
                            if (needs_undo) gno_v92_exec_shard_slice_simd<80u, 12u, true, 0u, SIMD_MODE>(shard_buf[s].data(), static_cast<uint32_t>(shard_buf[s].size()), &st.shards[s]);
                            else gno_v92_exec_shard_slice_simd<80u, 12u, false, 0u, SIMD_MODE>(shard_buf[s].data(), static_cast<uint32_t>(shard_buf[s].size()), &st.shards[s]);
                        }}
                        gno_v86_maybe_rehash<80u, 12u>(&st.shards[s]);
                    }}
                    st.tx_commits += n_par;
                }}
                for (uint32_t t = 0u; t < nb; t++) {{
                    if (spans[t].status == GNO_V94_TX_CONFLICT_FREE && spans[t].explicit_abort != 0u) {{
                        if (needs_undo) gno_v94_exec_single_tx_serial<80u, 12u, true, SIMD_MODE>(ops, spans[t], &smap, &st);
                        else gno_v94_exec_single_tx_serial<80u, 12u, false, SIMD_MODE>(ops, spans[t], &smap, &st);
                    }}
                }}
                for (uint32_t t = 0u; t < nb; t++) {{
                    if (spans[t].status == GNO_V94_TX_CONFLICTING) {{
                        if (needs_undo) gno_v94_exec_single_tx_serial<80u, 12u, true, SIMD_MODE>(ops, spans[t], &smap, &st);
                        else gno_v94_exec_single_tx_serial<80u, 12u, false, SIMD_MODE>(ops, spans[t], &smap, &st);
                    }}
                }}
                i = spans[nb - 1u].end_idx + 1u;
                continue;
            }}
        }}
        const GnoV86Inst &ins = ops[i];
        if (ins.op <= GNO_V86_OP_DEL) {{
            uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            if (needs_undo || st.in_tx) gno_v92_shard_op_simd<80u, 12u, true, SIMD_MODE>(&st.shards[s], ins, h);
            else gno_v92_shard_op_simd<80u, 12u, false, SIMD_MODE>(&st.shards[s], ins, h);
        }} else if (ins.op == GNO_V86_OP_IPC_PUSH || (ins.op >= GNO_V86_OP_MAT_BASE && ins.op <= GNO_V86_OP_MAT_END)) {{
            gno_v87_exec_seq_slice(&ins, 1u, &st);
        }} else {{
            if (needs_undo) gno_v92_exec_barrier_simd<80u, 12u, true, SIMD_MODE>(ins, &smap, &st);
            else gno_v92_exec_barrier_simd<80u, 12u, false, SIMD_MODE>(ins, &smap, &st);
        }}
        i++;
    }}
    gno_v87_finalize_digest(&st);
    if (conflicts_out) *conflicts_out = total_conf;
    return st;
}}

int main() {{
    const uint32_t n_in = {len(insts)}u;
    const uint32_t n_shards = {n_shards}u;
    const uint32_t reg_dim = {reg_dim}u;
    const uint32_t init_sc = {init_sc}u;
    const uint32_t max_sc = {max_sc}u;

    bool needs_undo = false;
    for (uint32_t i = 0u; i < n_in; i++) {{
        if (G_IN_INSTS[i].op == GNO_V86_OP_CRASH_RECOVER) needs_undo = true;
    }}

    GnoV90ProbeFeatures feat{{}};
    GnoV87ShardMap smap{{}};
    gno_v90_probe_and_build_map(G_IN_INSTS, n_in, n_shards, GNO_V87_REMAP_LPT64, &feat, &smap);

    uint32_t c1 = 0u, c8 = 0u, c16 = 0u;
    auto s_ser = run_spec_mode<GNO_V92_SIMD_SCALAR>(G_IN_INSTS, n_in, 1u, needs_undo, smap, n_shards, reg_dim, init_sc, max_sc, &c1);
    auto s_sw8 = run_spec_mode<GNO_V92_SIMD_SWAR64>(G_IN_INSTS, n_in, 8u, needs_undo, smap, n_shards, reg_dim, init_sc, max_sc, &c8);
    auto s_n16 = run_spec_mode<GNO_V92_SIMD_NATIVE>(G_IN_INSTS, n_in, 16u, needs_undo, smap, n_shards, reg_dim, init_sc, max_sc, &c16);

    if (s_ser.final_vm_digest != s_sw8.final_vm_digest ||
        s_ser.final_vm_digest != s_n16.final_vm_digest ||
        s_ser.final_kv_hash != s_n16.final_kv_hash ||
        s_ser.tx_commits != s_n16.tx_commits ||
        s_ser.tx_aborts != s_n16.tx_aborts) {{
        fprintf(stderr, "MISMATCH across speculative TX batch modes!\\n");
        return 1;
    }}
    printf("HOST_V94 digest=%llu kv=%llu commits=%u aborts=%u conflicts_b8=%u conflicts_b16=%u backend=%s\\n",
           static_cast<unsigned long long>(s_n16.final_vm_digest),
           static_cast<unsigned long long>(s_n16.final_kv_hash),
           s_n16.tx_commits,
           s_n16.tx_aborts,
           c8,
           c16,
#if defined(__SSE2__)
           "SSE2_128"
#else
           "SWAR64"
#endif
    );
    return 0;
}}
"""


def emit_standalone_cu(out_path: str) -> None:
    insts: list[FlatInst] = []
    # 32 TXs: mix of disjoint, conflicting, explicit abort, snapshot, and crash recovery
    for tx in range(32):
        insts.append((6, 0, 0, 0, 0, 0, 0))  # TX_BEGIN
        base = (tx * 16) if (tx % 4 != 3) else 1  # every 4th TX overlaps hot keys 1..16
        for j in range(16):
            k = base + j + 1
            insts.append((0, 0, 0, 0, k, (tx + 1) * 100 + j, 0))
            insts.append((2, 0, 0, 0, k, 7, 0))
        if tx % 7 == 5:
            insts.append((8, 0, 0, 0, 0, 0, 0))  # TX_ABORT
        else:
            insts.append((7, 0, 0, 0, 0, 0, 0))  # TX_COMMIT
        if tx == 15:
            insts.append((9, 0, 0, 0, 0, 0, 0))  # SNAPSHOT
        elif tx == 23:
            insts.append((10, 0, 0, 0, 0, 0, 0))  # CRASH_RECOVER
    src = emit_v94_standalone_cu_source(insts, reg_dim=16, n_shards=4)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(src)


def run_v94_asan_ubsan_check(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 4,
) -> Dict[str, Any]:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    src = emit_v94_standalone_cu_source(insts, reg_dim=reg_dim, n_shards=n_shards)
    with tempfile.TemporaryDirectory() as td:
        cpp_path = os.path.join(td, "v94_asan.cpp")
        bin_path = os.path.join(td, "v94_asan_bin")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(src)
        cc = subprocess.run(
            [
                "g++", "-std=c++17", "-O1", "-g", "-pthread",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                "-Wall", "-Wextra", "-Werror",
                f"-I{exp_dir}", cpp_path, "-o", bin_path,
            ],
            capture_output=True, text=True, check=False,
        )
        if cc.returncode != 0:
            return {"pass": False, "stage": "compile", "stderr": cc.stderr}
        run = subprocess.run([bin_path], capture_output=True, text=True, check=False)
        return {
            "pass": run.returncode == 0 and "HOST_V94" in run.stdout,
            "stage": "run",
            "stdout": run.stdout.strip(),
            "stderr": run.stderr.strip(),
        }
