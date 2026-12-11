"""Fast unittest-compatible regression suite for GPU-Native OS v8.3 (`GNO-V83-PAIR-SOA-HYBRID-MEGAKERNEL`)."""
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v81.experiment import _check_oracle, generate_unique_os_stream
from experiments.v83.experiment import select_v83_hybrid_config
from experiments.v83.hybrid_codegen import compile_and_run_v83_hybrid


class TestV83PairSoaHybridMegakernel(unittest.TestCase):
    def test_aos_and_pair_soa_bit_exact(self) -> None:
        insts, dim = generate_unique_os_stream(n_unique_keys=256, reg_dim=16, seed=8301)
        oracle = eval_v76_flat_vm_oracle(insts, dim)
        for lay, s, pf in (("aos", 2, 0), ("swiss16_pair", 4, 4)):
            r = compile_and_run_v83_hybrid(
                insts, dim, layout=lay, n_shards=s, prefetch_dist=pf,
                total_kv_cap=1024, enable_undo_elision=True, n_warm_trials=3, use_asan=False,
            )
            self.assertTrue(_check_oracle(r, oracle), f"Oracle mismatch on {lay}")
            self.assertEqual(r["mem_undo_bytes"], 0)

    def test_pair_soa_tx_crash_rollback_and_asan(self) -> None:
        insts, dim = generate_v76_tx_holdout(seed=83042)
        oracle = eval_v76_flat_vm_oracle(insts, dim)
        r = compile_and_run_v83_hybrid(
            insts, dim, layout="swiss16_pair", n_shards=4, prefetch_dist=4,
            total_kv_cap=2048, enable_undo_elision=True, n_warm_trials=3, use_asan=True,
        )
        self.assertTrue(_check_oracle(r, oracle))
        self.assertGreater(r["mem_undo_bytes"], 0)

    def test_hybrid_policy_routing(self) -> None:
        x = [0.4, 0.3, 0.4, 0.8]
        self.assertEqual(select_v83_hybrid_config(500, x), "aos_S2_PF0")
        self.assertEqual(select_v83_hybrid_config(500_000, x), "pair_S4_PF8")


if __name__ == "__main__":
    unittest.main()
