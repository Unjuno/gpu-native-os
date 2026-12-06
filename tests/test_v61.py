"""Formal Invariant, Online Locality-Gate, Deferred Dirty-List & ASan/UBSan Tests for GPU-Native OS v6.1 (`GNO-ADAPT-L1`)."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest

from experiments.v60.oracle_v60 import (
    OP_ADD, OP_CRASH_RECOVER, OP_GET, OP_PUT, OP_SNAPSHOT,
    REGIME_NAMES, eval_v60_python_oracle, generate_v60_trace, make_key, pack_ops,
)
from experiments.v61.runtime import GnoV61NativeKernel


class TestGnoV61AdaptL1(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV61NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v61_bit_exact_all_six_regimes_and_locality_gate(self) -> None:
        for r_id, r_name in enumerate(REGIME_NAMES):
            ops, packed, est_u = generate_v60_trace(r_id, n_ops=16_384, seed=6101, ood=True)
            oracle = eval_v60_python_oracle(ops)
            for cfg in (
                {"probe_mode": 0, "prefetch_k": 1, "l2_gate_kb": 1024, "reuse_thresh_pct": 65},
                {"probe_mode": 2, "prefetch_k": 8, "l2_gate_kb": 1024, "reuse_thresh_pct": 65},
            ):
                r = self.k.run_trace(packed, len(ops), est_u, config=cfg)
                self.assertEqual(r["kv_hash"], oracle["kv_hash"], f"{r_name} kv")
                self.assertEqual(r["ipc_hash"], oracle["ipc_hash"], f"{r_name} ipc")
                self.assertEqual(r["out_hash"], oracle["out_hash"], f"{r_name} out")
                self.assertEqual(r["final_hash"], oracle["final_hash"], f"{r_name} final")

        _, p_sp, u_sp = generate_v60_trace(0, n_ops=65_536, seed=9001, ood=True)
        _, p_hot, u_hot = generate_v60_trace(1, n_ops=65_536, seed=9001, ood=True)
        _, p_mix, u_mix = generate_v60_trace(2, n_ops=65_536, seed=9001, ood=True)
        _, p_rd, u_rd = generate_v60_trace(3, n_ops=65_536, seed=9001, ood=True)
        cfg = {"probe_mode": 2, "prefetch_k": 8, "l2_gate_kb": 1024, "reuse_thresh_pct": 65}
        r_sp = self.k.run_trace(p_sp, 65_536, u_sp, config=cfg)
        r_hot = self.k.run_trace(p_hot, 65_536, u_hot, config=cfg)
        r_mix = self.k.run_trace(p_mix, 65_536, u_mix, config=cfg)
        r_rd = self.k.run_trace(p_rd, 65_536, u_rd, config=cfg)
        self.assertEqual(r_sp["prefetch_k_used"], 8)
        self.assertEqual(r_rd["prefetch_k_used"], 8)
        self.assertEqual(r_hot["prefetch_k_used"], 1)
        self.assertEqual(r_mix["prefetch_k_used"], 1)
        self.assertGreater(r_hot["slot0_fast_hits"], 0)

    def test_v61_deferred_dirty_list_o_dirty_and_asan_ubsan(self) -> None:
        ops = []
        n_preload = 4_096
        for rk in range(1, n_preload + 1):
            ops.append((OP_PUT, 0, 0, 0, make_key(0, rk), rk * 5, 0))
        ops.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 1))
        D = 24
        for rk in range(1, D + 1):
            ops.append((OP_ADD, 0, 0, 0, make_key(0, rk), 19, 0))
        ops.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 2))
        for rk in range(100, 200):
            ops.append((OP_PUT, 0, 0, 0, make_key(0, rk), 777, 0))
        ops.append((OP_CRASH_RECOVER, 0, 0, 0, 0, 0, 2))
        ops.append((OP_GET, 0, 0, 0, make_key(0, 1), 0, 0))
        ops.append((OP_GET, 0, 0, 0, make_key(0, 150), 0, 0))

        oracle = eval_v60_python_oracle(ops)
        r = self.k.run_trace(pack_ops(ops), len(ops), n_preload)
        self.assertEqual(r["final_hash"], oracle["final_hash"])
        self.assertLessEqual(r["last_ckpt_dirty_slots"], D)

        v61_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "v61")
        v60_dir = os.path.join(os.path.dirname(v61_dir), "v60")
        c_src = os.path.join(v61_dir, "v61_kernel.c")
        harness_c = r"""
#include "kernel_abi_v61.h"
int main(void) {
    enum { N = 256 };
    GnoOp60 ops[N];
    for (uint32_t i = 0; i < N; i++) {
        ops[i].opcode = (uint8_t)(i % 6);
        ops[i].asid = (uint8_t)(i & 7);
        ops[i].flags = (uint16_t)((i + 1) & 7);
        ops[i].tx_id = 0;
        ops[i].key = ((uint64_t)(i & 7) << 48) | ((i % 32) + 1);
        ops[i].val = i * 11 + 3;
        ops[i].aux = (i > 0) ? ((i - 1) * 11 + 3) : 0;
    }
    ops[100].opcode = GNO_OP_SNAPSHOT; ops[100].aux = 1;
    ops[150].opcode = GNO_OP_TX_BEGIN; ops[150].tx_id = 3;
    ops[160].opcode = GNO_OP_TX_ABORT; ops[160].tx_id = 3;
    ops[200].opcode = GNO_OP_CRASH_RECOVER; ops[200].aux = 1;
    GnoV61Config cfg = {2, 70, 16, 8, 128, 0, 0, 64};
    GnoV61Result r;
    return gno_v61_run_trace(1, ops, N, 64, &cfg, &r);
}
"""
        with tempfile.TemporaryDirectory(dir=v61_dir) as td:
            h_path = os.path.join(td, "asan61.c")
            bin_path = os.path.join(td, "asan61")
            with open(h_path, "w") as f:
                f.write(harness_c)
            subprocess.run([
                "gcc", "-O1", "-g", "-std=c11", "-pthread",
                "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                f"-I{v61_dir}", f"-I{v60_dir}", h_path, c_src, "-o", bin_path, "-lm",
            ], check=True)
            subprocess.run([bin_path], check=True)


if __name__ == "__main__":
    unittest.main()
