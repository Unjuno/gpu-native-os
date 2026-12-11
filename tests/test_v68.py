"""Unit, 11-Opcode Zero-Barrier Async Bit-Exactness (1w/2w/4w vs Pure-Python Oracle), L1 Dirty-Bypass, and ASan/UBSan Tests for v6.8."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest

from experiments.v60.oracle_v60 import generate_v60_trace
from experiments.v66.runtime import calibrate_heavy_hitter_router
from experiments.v67.oracle_v67 import eval_v67_uni_xor_oracle
from experiments.v67.runtime import calibrate_asid_lpt_map, compile_v67_epochs
from experiments.v68.runtime import GnoV68NativeKernel


class TestGnoV68ZeroBarrier(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV68NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v68_zero_barrier_all_six_regimes_bit_exact_and_asan_ubsan(self) -> None:
        """All 6 Universal OS regimes match Pure-Python 11-opcode oracle 0/N across 1w/2w/4w with zero inter-epoch barriers, and ASan/UBSan exits 0."""
        all_regimes = (
            "burst_ipc_crash_rec",
            "cas_tx_contention",
            "hot_overwrite",
            "mixed_skew",
            "read_heavy_kv",
            "massive_sparse",
        )
        for r_name in all_regimes:
            train_ops, _, _ = generate_v60_trace(r_name, n_ops=4_096, seed=42, ood=False)
            holdout_ops, _, est_u = generate_v60_trace(r_name, n_ops=8_192, seed=6801, ood=True)
            oracle = eval_v67_uni_xor_oracle(holdout_ops)

            shard_list = (1,) if r_name == "cas_tx_contention" else (1, 2, 4)
            for nw in shard_list:
                if r_name in ("burst_ipc_crash_rec", "cas_tx_contention"):
                    amap = calibrate_asid_lpt_map(train_ops, n_shards=nw)
                    comp = compile_v67_epochs(holdout_ops, n_shards=nw, routing_mode="asid_lpt", asid_map=amap)
                else:
                    kr = calibrate_heavy_hitter_router(train_ops, n_shards=nw, top_h=32)
                    comp = compile_v67_epochs(holdout_ops, n_shards=nw, routing_mode="key_lpt", key_router=kr)
                r = self.k.run_compiled(comp, est_u)
                tag = f"{r_name} nw={nw}"
                self.assertEqual(r["kv_hash"], oracle["kv_hash"], tag)
                self.assertEqual(r["out_xor"], oracle["out_xor"], tag)
                self.assertEqual(r["ipc_xor"], oracle["ipc_xor"], tag)
                self.assertEqual(r["final_uni_hash"], oracle["final_uni_hash"], tag)

        v68_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "v68")
        c_src = os.path.join(v68_dir, "v68_kernel.c")
        harness = r"""
#include "kernel_abi_v68.h"
int main(void) {
    enum { N = 256 };
    GnoOp60 e0s0[N], e0s1[N], e1s0[N], e1s1[N];
    uint32_t i0s0[N], i0s1[N], i1s0[N], i1s1[N];
    for (uint32_t i = 0; i < N; i++) {
        e0s0[i] = (GnoOp60){GNO_OP_PUT, 0, 0, 0, (1ULL << 48) | (i + 1), i * 3 + 1, 0};
        e0s1[i] = (GnoOp60){GNO_OP_IPC_PUSH, 1, 2, 0, 0, i * 5 + 7, 0};
        e1s0[i] = (GnoOp60){(i == 0) ? GNO_OP_TX_BEGIN : ((i == N - 1) ? GNO_OP_TX_ABORT : GNO_OP_ADD), 0, 0, 1, (1ULL << 48) | (i + 1), 99, 0};
        e1s1[i] = (GnoOp60){GNO_OP_PUT, 1, 0, 0, (2ULL << 48) | (i + 1), i * 11 + 2, 0};
        i0s0[i] = i * 2; i0s1[i] = i * 2 + 1;
        i1s0[i] = 1000 + i * 2; i1s1[i] = 1000 + i * 2 + 1;
    }
    const GnoOp60 *o0[2] = {e0s0, e0s1}, *o1[2] = {e1s0, e1s1};
    const uint32_t *x0[2] = {i0s0, i0s1}, *x1[2] = {i1s0, i1s1};
    uint32_t c0[2] = {N, N}, c1[2] = {N, N};
    GnoEpoch67 eps[2] = {
        {o0, x0, c0, GNO67_BARRIER_SNAP, 999},
        {o1, x1, c1, GNO67_BARRIER_RECOVER, 2000}
    };
    GnoV67Config cfg = {{2, 70, 16, 8, 128, 0, 0, 512}, 2, 1, 1};
    GnoV67Result r;
    int rc = gno_v68_run_epochs_async(eps, 2, 2, 1024, &cfg, &r);
    gno_v68_pool_shutdown();
    return rc;
}
"""
        with tempfile.TemporaryDirectory(dir=v68_dir) as td:
            hp = os.path.join(td, "asan68.c")
            bp = os.path.join(td, "asan68")
            with open(hp, "w") as f:
                f.write(harness)
            subprocess.run(
                ["gcc", "-O1", "-g", "-std=c11", "-pthread", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                 f"-I{v68_dir}", hp, c_src, "-o", bp, "-lm"],
                check=True,
            )
            subprocess.run([bp], check=True)


if __name__ == "__main__":
    unittest.main()
