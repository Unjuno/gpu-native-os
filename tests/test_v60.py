"""Formal Invariant Verification (INV-1..INV-6), ASan/UBSan Gate, and MM-NIG-TS-v2 Tests for GPU-Native OS v6.0."""
from __future__ import annotations

import math
import os
import random
import subprocess
import tempfile
import unittest

from experiments.v60.mm_nig_ts_v2 import (
    FEATURE_DIM,
    HierarchicalNIGModel,
    KernelConfig,
    MMNIGTSv2,
    build_v60_search_space,
    extract_physical_features,
)
from experiments.v60.oracle_v60 import (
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
    REGIME_NAMES,
    eval_v60_python_oracle,
    generate_v60_trace,
    make_key,
    pack_ops,
)
from experiments.v60.runtime import GnoV60NativeKernel


class TestGnoV60UniversalOS(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV60NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def _assert_matches_oracle(self, ops, est_u: int, extra_cfgs=None) -> None:
        oracle = eval_v60_python_oracle(ops)
        packed = pack_ops(ops)
        cfgs = extra_cfgs or [
            ("posix_pipe_criu", {"load_factor_pct": 70}),
            ("gno_v60_pipe", {"probe_mode": 0, "load_factor_pct": 70, "prefetch_k": 1, "l2_gate_kb": 0}),
            ("gno_v60_pipe", {"probe_mode": 1, "load_factor_pct": 70, "prefetch_k": 4, "l2_gate_kb": 0}),
            ("gno_v60_pipe", {"probe_mode": 2, "load_factor_pct": 70, "prefetch_k": 8, "l2_gate_kb": 0}),
        ]
        for mode, cfg in cfgs:
            r = self.k.run_trace(packed, len(ops), est_u, mode=mode, config=cfg)
            tag = f"{mode} cfg={cfg}"
            self.assertEqual(r["kv_hash"], oracle["kv_hash"], f"{tag} kv_hash")
            self.assertEqual(r["ipc_hash"], oracle["ipc_hash"], f"{tag} ipc_hash")
            self.assertEqual(r["out_hash"], oracle["out_hash"], f"{tag} out_hash")
            self.assertEqual(r["final_hash"], oracle["final_hash"], f"{tag} final_hash")

    def test_inv1_intra_batch_raw_waw_hazard_equivalence(self) -> None:
        """INV-1: K=4/8 pipelined prefetch must match K=1 scalar and Python oracle bit-for-bit on same-key RAW/WAW/WAR chains."""
        ops = []
        for batch in range(16):
            k = make_key(batch % 4, 100 + batch)
            ops.extend([
                (OP_PUT, batch % 4, 0, 0, k, 1, 0),
                (OP_ADD, batch % 4, 0, 0, k, 5, 0),
                (OP_CAS, batch % 4, 0, 0, k, 9, 6),
                (OP_GET, batch % 4, 0, 0, k, 0, 0),
                (OP_DEL, batch % 4, 0, 0, k, 0, 0),
                (OP_GET, batch % 4, 0, 0, k, 0, 0),
                (OP_PUT, batch % 4, 0, 0, k, 2, 0),
                (OP_ADD, batch % 4, 0, 0, k, 40, 0),
            ])
        self._assert_matches_oracle(ops, est_u=128)
        r8 = self.k.run_trace(
            pack_ops(ops), len(ops), 128, mode="gno_v60_pipe",
            config={"probe_mode": 0, "prefetch_k": 8, "l2_gate_kb": 0},
        )
        self.assertGreater(r8["hazard_reprobes"], 0)

    def test_inv2_tombstone_chain_probe_safety_under_churn(self) -> None:
        """INV-2: High delete/reinsert churn in a small table never drops deep keys or creates duplicate live keys."""
        rng = random.Random(6002)
        ops = []
        live = list(range(1, 301))
        for rk in live:
            ops.append((OP_PUT, 0, 0, 0, make_key(0, rk), rk * 13, 0))
        next_key = 301
        for _ in range(12):
            to_del = rng.sample(live, 120)
            for rk in to_del:
                ops.append((OP_DEL, 0, 0, 0, make_key(0, rk), 0, 0))
                live.remove(rk)
            for _ in range(120):
                ops.append((OP_PUT, 0, 0, 0, make_key(0, next_key), next_key * 17, 0))
                live.append(next_key)
                next_key += 1
            for rk in live:
                ops.append((OP_GET, 0, 0, 0, make_key(0, rk), 0, 0))
        cfgs = [
            ("posix_pipe_criu", {"table_buckets": 128}),
            ("gno_v60_pipe", {"probe_mode": 0, "prefetch_k": 1, "table_buckets": 128}),
            ("gno_v60_pipe", {"probe_mode": 1, "prefetch_k": 4, "table_buckets": 128}),
            ("gno_v60_pipe", {"probe_mode": 2, "prefetch_k": 8, "table_buckets": 128, "l2_gate_kb": 0}),
        ]
        self._assert_matches_oracle(ops, est_u=300, extra_cfgs=cfgs)
        r = self.k.run_trace(
            pack_ops(ops), len(ops), 300, mode="gno_v60_pipe",
            config={"probe_mode": 1, "prefetch_k": 4, "table_buckets": 128},
        )
        self.assertGreater(r["tombstones_reclaimed"], 0)

    def test_inv3_cas_absent_vs_zero_and_aba_atomicity(self) -> None:
        """INV-3: CAS on absent or deleted key never matches expected=0; failed CAS never marks dirty."""
        k = make_key(1, 777)
        ops = [
            (OP_SNAPSHOT, 0, 0, 0, 0, 0, 1),
            (OP_CAS, 1, 0, 0, k, 1, 0),
            (OP_SNAPSHOT, 0, 0, 0, 0, 0, 2),
            (OP_PUT, 1, 0, 0, k, 0, 0),
            (OP_CAS, 1, 0, 0, k, 10, 0),
            (OP_CAS, 1, 0, 0, k, 20, 10),
            (OP_CAS, 1, 0, 0, k, 10, 20),
            (OP_CAS, 1, 0, 0, k, 30, 10),
            (OP_DEL, 1, 0, 0, k, 0, 0),
            (OP_CAS, 1, 0, 0, k, 99, 0),
            (OP_GET, 1, 0, 0, k, 0, 0),
        ]
        self._assert_matches_oracle(ops, est_u=64)
        ops_fail_only = [
            (OP_SNAPSHOT, 0, 0, 0, 0, 0, 1),
            (OP_CAS, 1, 0, 0, k, 1, 0),
            (OP_SNAPSHOT, 0, 0, 0, 0, 0, 2),
        ]
        r = self.k.run_trace(pack_ops(ops_fail_only), len(ops_fail_only), 64, mode="gno_v60_pipe")
        self.assertEqual(r["last_ckpt_dirty_slots"], 0)

    def test_inv4_tx_abort_undo_log_atomicity(self) -> None:
        """INV-4: Multi-op TX with repeated mutations, CAS, DEL, and IPC_PUSH rolls back bit-for-bit on TX_ABORT."""
        k1 = make_key(2, 11)
        k2 = make_key(2, 22)
        ops = [
            (OP_PUT, 2, 0, 0, k1, 100, 0),
            (OP_IPC_PUSH, 2, 3, 0, 0, 0xABCD, 0),
            (OP_TX_BEGIN, 2, 0, 1, 0, 0, 0),
            (OP_ADD, 2, 0, 1, k1, 50, 0),
            (OP_CAS, 2, 0, 1, k1, 200, 150),
            (OP_DEL, 2, 0, 1, k1, 0, 0),
            (OP_PUT, 2, 0, 1, k1, 999, 0),
            (OP_PUT, 2, 0, 1, k2, 555, 0),
            (OP_IPC_PUSH, 2, 3, 1, 0, 0xDEAD, 0),
            (OP_TX_ABORT, 2, 0, 1, 0, 0, 0),
            (OP_GET, 2, 0, 0, k1, 0, 0),
            (OP_GET, 2, 0, 0, k2, 0, 0),
        ]
        self._assert_matches_oracle(ops, est_u=64)

    def test_inv5_o_dirty_incremental_checkpoint_and_crash_recovery(self) -> None:
        """INV-5: Incremental checkpoint flushes <= D dirty slots independent of table size N, and crash recovery is bit-exact."""
        ops = []
        n_preload = 8_192
        for rk in range(1, n_preload + 1):
            ops.append((OP_PUT, 0, 0, 0, make_key(0, rk), rk * 3, 0))
        ops.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 1))

        D = 32
        for rk in range(1, D + 1):
            ops.append((OP_ADD, 0, 0, 0, make_key(0, rk), 77, 0))
        for rk in range(100, 200):
            ops.append((OP_GET, 0, 0, 0, make_key(0, rk), 0, 0))
        ops.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 2))

        for rk in range(500, 700):
            ops.append((OP_PUT, 0, 0, 0, make_key(0, rk), 999999, 0))
        ops.append((OP_CRASH_RECOVER, 0, 0, 0, 0, 0, 2))
        for rk in (1, 16, 32, 500, 699):
            ops.append((OP_GET, 0, 0, 0, make_key(0, rk), 0, 0))

        self._assert_matches_oracle(ops, est_u=n_preload)
        r = self.k.run_trace(
            pack_ops(ops), len(ops), n_preload, mode="gno_v60_pipe",
            config={"probe_mode": 2, "prefetch_k": 8, "l2_gate_kb": 0},
        )
        self.assertLessEqual(r["last_ckpt_dirty_slots"], D)
        self.assertGreater(r["last_ckpt_dirty_slots"], 0)

    def test_inv6_cross_kernel_six_regimes_and_asan_ubsan(self) -> None:
        """INV-6: All 6 regimes match Python oracle 0/N across POSIX, K=1, K=4, K=8, and ASan/UBSan exits 0."""
        for r_id in range(len(REGIME_NAMES)):
            ops, _, est_u = generate_v60_trace(r_id, n_ops=4_096, seed=6099, ood=(r_id >= 3))
            self._assert_matches_oracle(ops, est_u=est_u)

        v60_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "v60")
        c_src = os.path.join(v60_dir, "v60_kernel.c")
        harness_c = r"""
#include "kernel_abi_v60.h"
#include <stdio.h>
#include <stdlib.h>
int main(void) {
    enum { N = 256 };
    GnoOp60 ops[N];
    for (uint32_t i = 0; i < N; i++) {
        ops[i].opcode = (uint8_t)(i % 6);
        ops[i].asid = (uint8_t)(i & 7);
        ops[i].flags = (uint16_t)((i + 1) & 7);
        ops[i].tx_id = 0;
        ops[i].key = ((uint64_t)(i & 7) << 48) | ((i % 32) + 1);
        ops[i].val = i * 17 + 1;
        ops[i].aux = (i > 0) ? ((i - 1) * 17 + 1) : 0;
    }
    ops[100].opcode = GNO_OP_SNAPSHOT; ops[100].aux = 1;
    ops[150].opcode = GNO_OP_TX_BEGIN; ops[150].tx_id = 7;
    ops[160].opcode = GNO_OP_TX_ABORT; ops[160].tx_id = 7;
    ops[200].opcode = GNO_OP_CRASH_RECOVER; ops[200].aux = 1;
    GnoV60Config cfg = {2, 70, 16, 8, 128, 0, 64};
    GnoV60Result r0, r1;
    if (gno_v60_run_trace(0, ops, N, 64, &cfg, &r0) != 0) return 1;
    if (gno_v60_run_trace(1, ops, N, 64, &cfg, &r1) != 0) return 2;
    if (r0.final_hash != r1.final_hash) return 3;
    return 0;
}
"""
        with tempfile.TemporaryDirectory(dir=v60_dir) as td:
            h_path = os.path.join(td, "asan_harness.c")
            bin_path = os.path.join(td, "asan_harness")
            with open(h_path, "w") as f:
                f.write(harness_c)
            cmd = [
                "gcc", "-O1", "-g", "-std=c11", "-pthread",
                "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                f"-I{v60_dir}", h_path, c_src, "-o", bin_path, "-lm",
            ]
            subprocess.run(cmd, check=True)
            subprocess.run([bin_path], check=True)

    def test_mm_nig_ts_v2_features_and_posterior_exactness(self) -> None:
        """Verify d=10 physical features, Sherman-Morrison exactness vs batch normal equations, and B=18 determinism."""
        cands = build_v60_search_space()
        self.assertGreater(len(cands), 50)
        for c in cands[:10]:
            phi = extract_physical_features(c)
            self.assertEqual(len(phi), FEATURE_DIM)
            self.assertEqual(FEATURE_DIM, 10)
            if c.probe_mode != "adapt":
                self.assertEqual(phi[5], 0.0)

        model = HierarchicalNIGModel(num_regimes=2, d=FEATURE_DIM)
        rng = random.Random(123)
        obs_pairs = []
        for step in range(12):
            cfg = rng.choice(cands)
            r = step % 2
            z = 7.5 + 0.1 * r + rng.gauss(0.0, 0.05)
            phi = extract_physical_features(cfg)
            model.update(phi, r, z)
            obs_pairs.append((model.psi(phi, r), z))

        D = model.D
        diag_p = [1e-3] + [0.5] * (FEATURE_DIM - 1)
        for _ in range(2):
            diag_p.append(0.05)
            diag_p.extend([3.0] * (FEATURE_DIM - 1))
        for i in range(D):
            lhs = diag_p[i] * model.mu[i]
            rhs = 0.0
            for psi, z in obs_pairs:
                dot_p = sum(psi[j] * model.mu[j] for j in range(D))
                lhs += psi[i] * dot_p
                rhs += psi[i] * z
            self.assertAlmostEqual(lhs, rhs, places=6)

        opt1 = MMNIGTSv2(cands, num_regimes=2, budget=18, seed=42)
        opt2 = MMNIGTSv2(cands, num_regimes=2, budget=18, seed=42)
        for _ in range(18):
            i1, r1, _ = opt1.suggest()
            i2, r2, _ = opt2.suggest()
            self.assertEqual((i1, r1), (i2, r2))
            lat = 2000.0 + 10.0 * i1 + 500.0 * r1
            opt1.observe(i1, r1, lat)
            opt2.observe(i2, r2, lat)
        self.assertEqual(opt1.recommend(), opt2.recommend())


if __name__ == "__main__":
    unittest.main()
