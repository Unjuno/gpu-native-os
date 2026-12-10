"""Unit and exact strict-serial 23-opcode oracle-equivalence tests for
v8.7 GNO-PATH-TAINT-CVAR-TENSOR-ISA.
"""

from __future__ import annotations

import unittest

from experiments.v87_path_taint_cvar.runtime import (
    ALL_MODES,
    MODE_AUTO,
    MODE_OCC_INDEP_V86,
    MODE_OCC_PATH_TAINT,
    PolicyV87,
    WorkloadSpec,
    build_and_load_lib_v87,
    build_atomic_min_max_watermark,
    build_cas_lockfree_claim,
    build_cycle3_untainted,
    build_kv_cold_tainted_mixed,
    build_kv_post_load_compute_branch,
    build_kv_tainted_mem_branch,
    build_kv_untainted,
    run_python_oracle_v87,
    run_workload_v87,
)


class TestV87PathTaintCVarTensorISA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_native = build_and_load_lib_v87(("-march=native",), tag="test_native")

    def _verify_all_modes(
        self,
        wl: WorkloadSpec,
        policy: PolicyV87 | None = None,
        lib=None,
    ):
        target_lib = lib or self.lib_native
        py_dg = run_python_oracle_v87(
            wl.blocks,
            wl.init_pc,
            mem_words=wl.mem_words,
            max_steps=wl.max_steps,
            init_loop_cnt=wl.init_loop_cnt,
            seed=wl.seed,
        )
        results = {}
        for mode in ALL_MODES:
            res = run_workload_v87(wl, mode=mode, policy=policy, lib=target_lib)
            self.assertEqual(
                res.state_xor_64,
                py_dg,
                f"Oracle mismatch on {wl.name} mode={mode} (mem_words={wl.mem_words}, B={len(wl.init_pc)})",
            )
            self.assertEqual(res.committed_tx, len(wl.init_pc))
            results[mode] = res
        return results

    def test_all_seven_workloads_all_six_modes_oracle_parity(self) -> None:
        """All 7 v8.7 workloads match the 23-opcode Pure-Python strict-serial oracle across all 6 modes."""
        workloads = [
            build_kv_untainted(mem_words=128, batch_size=96),
            build_kv_post_load_compute_branch(mem_words=128, batch_size=96),
            build_kv_tainted_mem_branch(mem_words=64, batch_size=96),
            build_kv_cold_tainted_mixed(mem_words=128, batch_size=128),
            build_atomic_min_max_watermark(mem_words=32, batch_size=96),
            build_cas_lockfree_claim(mem_words=32, batch_size=96),
            build_cycle3_untainted(mem_words=32, batch_size=64),
        ]
        for wl in workloads:
            with self.subTest(workload=wl.name):
                self._verify_all_modes(wl)

    def test_post_load_compute_branch_refines_static_taint(self) -> None:
        """Load-tainted branch with pure-register targets proves static_taint_v86 == 1 and static_taint_refined == 0."""
        wl = build_kv_post_load_compute_branch(mem_words=128, batch_size=128)
        results = self._verify_all_modes(
            wl,
            policy=PolicyV87(indep_init_window=128, serial_fallback_thresh=0),
        )
        for mode in (MODE_OCC_PATH_TAINT, MODE_AUTO):
            res = results[mode]
            self.assertEqual(res.static_taint_v86, 1)
            self.assertEqual(res.static_taint_refined, 0)
            self.assertEqual(res.used_indep_set, 1)

    def test_tainted_mem_branch_dynamic_path_taint_and_barrier(self) -> None:
        """Load-tainted branch with memory-writing target sets static_taint_refined == 1 and matches oracle."""
        wl = build_kv_tainted_mem_branch(mem_words=32, batch_size=96)
        results = self._verify_all_modes(
            wl,
            policy=PolicyV87(indep_init_window=96, serial_fallback_thresh=0),
        )
        res_pt = results[MODE_OCC_PATH_TAINT]
        self.assertEqual(res_pt.static_taint_v86, 1)
        self.assertEqual(res_pt.static_taint_refined, 1)
        self.assertEqual(res_pt.used_path_taint, 1)

    def test_cold_tainted_mixed_unlocks_path_taint_ooo_commits(self) -> None:
        """~85% hot untainted / ~15% cold tainted CFG unlocks used_path_taint == 1 and ooo_commits > 0."""
        wl = build_kv_cold_tainted_mixed(mem_words=32, batch_size=128)
        results = self._verify_all_modes(
            wl,
            policy=PolicyV87(indep_init_window=128, serial_fallback_thresh=0),
        )
        res_v86 = results[MODE_OCC_INDEP_V86]
        self.assertEqual(res_v86.static_taint_v86, 1)
        self.assertEqual(res_v86.used_indep_set, 0)

        res_pt = results[MODE_OCC_PATH_TAINT]
        self.assertEqual(res_pt.static_taint_v86, 1)
        self.assertEqual(res_pt.static_taint_refined, 1)
        self.assertEqual(res_pt.used_path_taint, 1)
        self.assertGreater(res_pt.ooo_commits, 0)

    def test_atomic_min_max_watermark_blind_fastpath_and_cross_tier_isa(self) -> None:
        """Blind ATOMIC_MIN/MAX/ADD/XOR watermark kernel uses L1-tiled blind fast path with 0.0 recompute across ISA tiers."""
        lib_avx2 = build_and_load_lib_v87(("-mavx2", "-mno-avx512f"), tag="test_avx2")
        lib_scalar = build_and_load_lib_v87(("-mno-avx", "-mno-avx2", "-mno-avx512f"), tag="test_scalar")

        wl = build_atomic_min_max_watermark(mem_words=8, batch_size=96)
        for tag, lib in (("native", self.lib_native), ("avx2", lib_avx2), ("scalar", lib_scalar)):
            with self.subTest(isa_tier=tag):
                results = self._verify_all_modes(wl, lib=lib)
                res_auto = results[MODE_AUTO]
                self.assertEqual(res_auto.used_blind_fastpath, 1)
                self.assertEqual(res_auto.recompute_ratio, 0.0)

    def test_direct_serial_gate_on_small_mem_untainted_kv(self) -> None:
        """MODE_AUTO engages used_direct_serial_gate == 1 on build_kv_untainted(mem_words=64)."""
        wl = build_kv_untainted(mem_words=64, batch_size=128)
        results = self._verify_all_modes(wl)
        self.assertEqual(results[MODE_AUTO].used_direct_serial_gate, 1)

    def test_cas_lockfree_claim_high_contention_exact_parity(self) -> None:
        """Exact OP_CAS_IND bit-for-bit strict-serial parity under high contention (mem_words=16, B=128)."""
        wl = build_cas_lockfree_claim(mem_words=16, batch_size=128)
        results = self._verify_all_modes(
            wl,
            policy=PolicyV87(indep_init_window=128, serial_fallback_thresh=0),
        )
        self.assertEqual(results[MODE_AUTO].used_direct_serial_gate, 1)

    def test_cas_density_gate_crossover(self) -> None:
        """CAS-density gate engages at mem_words=256 (256/(1+3)=64<=64) and disengages at mem_words=4096."""
        wl_hot = build_cas_lockfree_claim(mem_words=256, batch_size=64)
        res_hot = self._verify_all_modes(wl_hot)
        self.assertEqual(res_hot[MODE_AUTO].used_direct_serial_gate, 1)

        wl_low = build_cas_lockfree_claim(mem_words=4096, batch_size=64)
        res_low = self._verify_all_modes(wl_low)
        self.assertEqual(res_low[MODE_AUTO].used_direct_serial_gate, 0)

    def test_cycle3_untainted_collapse_and_parity(self) -> None:
        """3-block affine cycle + indirect RMW collapses cycles and matches oracle across all 6 modes."""
        wl = build_cycle3_untainted(mem_words=16, batch_size=64)
        results = self._verify_all_modes(
            wl,
            policy=PolicyV87(indep_init_window=64, serial_fallback_thresh=0),
        )
        res_auto = results[MODE_AUTO]
        self.assertEqual(res_auto.used_direct_serial_gate, 0)
        self.assertGreaterEqual(res_auto.cycle_collapses, 1)


if __name__ == "__main__":
    unittest.main()
