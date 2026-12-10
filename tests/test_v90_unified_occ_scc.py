"""Independent Pure-Python bit-exact Z/2^64Z oracle and invariant test suite for v9.0."""

from __future__ import annotations

import unittest
from pathlib import Path

from experiments.v90_unified_occ_scc.experiment import (
    _make_atomic_hotkey,
    _make_kv_killed_taint,
    _make_kv_postmem_branch,
    _make_kv_tainted_br,
    _make_kv_untainted,
    _make_scc_chain_cycle_tx,
    _make_scc_dense_cycle_tx,
    _make_scc_wcc_cycle_tx,
)
from experiments.v90_unified_occ_scc.runtime import (
    CU_SRC,
    MODE_AUTO,
    MODE_OCC_FIXED_FULL,
    MODE_OCC_INDEP_V86,
    MODE_OCC_PREFIX_V85,
    MODE_SCALAR_SERIAL,
    MODE_UNIFIED_V90,
    default_policy,
    pure_python_oracle_hash,
    run_v90,
)

ALL_MODES = (
    MODE_SCALAR_SERIAL,
    MODE_OCC_FIXED_FULL,
    MODE_OCC_PREFIX_V85,
    MODE_OCC_INDEP_V86,
    MODE_UNIFIED_V90,
    MODE_AUTO,
)


class TestV90UnifiedOccScc(unittest.TestCase):
    def _assert_matches_oracle(self, wl, tiers=("native", "avx2", "scalar")):
        expected = pure_python_oracle_hash(
            wl.blocks,
            wl.init_pc,
            wl.mem_words,
            wl.max_steps,
            init_loop_cnt=wl.init_loop_cnt,
            seed=wl.seed,
        )
        for tier in tiers:
            for mode in ALL_MODES:
                res = run_v90(
                    wl.blocks,
                    wl.init_pc,
                    wl.mem_words,
                    wl.max_steps,
                    mode,
                    init_loop_cnt=wl.init_loop_cnt,
                    seed=wl.seed,
                    tier=tier,
                )
                self.assertEqual(
                    res.state_xor_64,
                    expected,
                    f"Bit-exact mismatch on {wl.name} tier={tier} mode={mode}",
                )

    def test_postmem_branch_taint_unlock_and_oracle(self):
        """v8.6 falsely flags post-memory load branch as tainted; v9.0 proves untainted and unlocks OOO."""
        wl = _make_kv_postmem_branch("postmem_unit", B=97, mem_words=32, seed=701)
        self._assert_matches_oracle(wl)
        res = run_v90(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, MODE_AUTO, seed=wl.seed)
        self.assertEqual(res.addr_load_tainted_v86, 1)
        self.assertEqual(res.addr_load_tainted_v90, 0)
        self.assertEqual(res.used_indep_set, 1)
        self.assertGreater(res.ooo_commits, 0)

    def test_killed_taint_unlock_and_oracle(self):
        """v8.6 never kills taint on MOV; v9.0 kills taint and safely unlocks OOO independent-set."""
        wl = _make_kv_killed_taint("killed_unit", B=97, mem_words=32, seed=702)
        self._assert_matches_oracle(wl)
        res = run_v90(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, MODE_AUTO, seed=wl.seed)
        self.assertEqual(res.addr_load_tainted_v86, 1)
        self.assertEqual(res.addr_load_tainted_v90, 0)
        self.assertEqual(res.used_indep_set, 1)
        self.assertGreater(res.ooo_commits, 0)

    def test_true_premem_tainted_branch_stays_safe(self):
        """True load-tainted pre-memory branch stays tainted in v9.0 and falls back to prefix-commit."""
        wl = _make_kv_tainted_br("tainted_unit", B=81, mem_words=16, seed=703)
        self._assert_matches_oracle(wl)
        res = run_v90(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, MODE_AUTO, seed=wl.seed)
        self.assertEqual(res.addr_load_tainted_v86, 1)
        self.assertEqual(res.addr_load_tainted_v90, 1)
        self.assertEqual(res.mode_selected, MODE_OCC_PREFIX_V85)

    def test_scc_wcc_fused_and_chain_staged_dispatch_oracle(self):
        """WCC cycle (rho=1.00) routes to fused SCC; transitive chain (rho>2.5) routes to staged SCC."""
        wl_wcc = _make_scc_wcc_cycle_tx("wcc_unit", B=65, mem_words=32, seed=704)
        self._assert_matches_oracle(wl_wcc)
        res_wcc = run_v90(
            wl_wcc.blocks,
            wl_wcc.init_pc,
            wl_wcc.mem_words,
            wl_wcc.max_steps,
            MODE_AUTO,
            init_loop_cnt=wl_wcc.init_loop_cnt,
            seed=wl_wcc.seed,
        )
        self.assertGreater(res_wcc.cycle_collapses, 0)
        self.assertGreater(res_wcc.scc_fused_applies, 0)
        self.assertEqual(res_wcc.scc_staged_applies, 0)
        self.assertEqual(res_wcc.max_gather_amp_milli_seen, 1000)

        wl_chain = _make_scc_chain_cycle_tx("chain_unit", B=65, mem_words=32, seed=705)
        self._assert_matches_oracle(wl_chain)
        res_chain = run_v90(
            wl_chain.blocks,
            wl_chain.init_pc,
            wl_chain.mem_words,
            wl_chain.max_steps,
            MODE_AUTO,
            init_loop_cnt=wl_chain.init_loop_cnt,
            seed=wl_chain.seed,
        )
        self.assertGreater(res_chain.cycle_collapses, 0)
        self.assertGreater(res_chain.scc_staged_applies, 0)
        self.assertGreater(res_chain.max_gather_amp_milli_seen, 2500)

    def test_dense_scc_cycle_and_commutative_atomic_oracle(self):
        """Dense 16-reg SCC cycle and blind commutative atomic fast path match oracle across all 3 tiers."""
        wl_dense = _make_scc_dense_cycle_tx("dense_unit", B=49, mem_words=16, seed=706)
        self._assert_matches_oracle(wl_dense)

        wl_atom = _make_atomic_hotkey("atom_unit", B=65, mem_words=4, seed=707)
        self._assert_matches_oracle(wl_atom)
        res_atom = run_v90(wl_atom.blocks, wl_atom.init_pc, wl_atom.mem_words, wl_atom.max_steps, MODE_AUTO, seed=wl_atom.seed)
        self.assertEqual(res_atom.used_blind_fastpath, 1)
        self.assertEqual(res_atom.waves, 1)
        self.assertEqual(res_atom.total_aborts, 0)

    def test_cuda_megakernel_spec_marks_cpu_only_boundary(self):
        text = Path(CU_SRC).read_text(encoding="utf-8")
        self.assertIn("physical_gpu_ready = false", text)
        self.assertIn("gno_v90_unified_occ_scc_megakernel", text)


if __name__ == "__main__":
    unittest.main()
