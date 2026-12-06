"""Unit and differential verification tests for GPU-Native OS v6.0 (`GNO-OMNI`)."""
import os
import tempfile
import unittest

from experiments.v60.experiment import (
    COMPACT_DIM,
    ONEHOT_DIM,
    build_differential_isa_suite,
)
from experiments.v60.runtime import (
    DEFAULT_V60_CFG,
    TRAP_BUDGET,
    TRAP_CAP_FAULT,
    TRAP_HALT,
    GnoV60NativeKernel,
    emit_v60_cuda_megakernel,
    emit_v60_wgsl_kernel,
    eval_omni_python_oracle,
)


class TestV60GnoOmni(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernel = GnoV60NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.kernel.close()

    def test_compact_feature_dimension(self) -> None:
        self.assertLessEqual(COMPACT_DIM, 12)
        self.assertEqual(COMPACT_DIM, 9)
        self.assertGreater(ONEHOT_DIM, COMPACT_DIM)

    def test_differential_isa_against_python_oracle(self) -> None:
        suite = build_differential_isa_suite()
        self.assertEqual(len(suite), 6)
        for name, prog, max_steps, perms, klimit in suite:
            ref = eval_omni_python_oracle(prog, max_steps=max_steps, cap_perms=perms, key_limit=klimit, seed=2901)
            for pmode in (0, 1):
                cfg = dict(DEFAULT_V60_CFG, probe_step_mode=pmode)
                got = self.kernel.run_isa_program(
                    prog, max_steps=max_steps, cap_perms=perms, key_limit=klimit, seed=2901, config=cfg
                )
                for field in (
                    "trap_code", "steps_executed", "tx_commits", "tx_aborts",
                    "cap_faults", "fb_writes", "reg_xor_64", "mem_xor_64",
                    "ipc_xor_64", "fb_xor_64", "regs",
                ):
                    self.assertEqual(got[field], ref[field], f"{name} pmode={pmode} mismatch on {field}")

            if name == "cap_fault_write_denied":
                self.assertEqual(ref["trap_code"], TRAP_CAP_FAULT)
                self.assertEqual(ref["cap_faults"], 1)
            elif name == "budget_exhaustion_trap":
                self.assertEqual(ref["trap_code"], TRAP_BUDGET)
                self.assertEqual(ref["steps_executed"], 50)
            else:
                self.assertEqual(ref["trap_code"], TRAP_HALT)

    def test_cross_mode_bit_exactness_all_regimes(self) -> None:
        for regime in (0, 1, 2, 3):
            ref = self.kernel.run_bench("posix_baseline", 1, 8192, regime, 2901, DEFAULT_V60_CFG)
            for pmode in (0, 1, 2):
                cfg = dict(DEFAULT_V60_CFG, probe_step_mode=pmode, use_avx2_probe=1)
                got = self.kernel.run_bench("v60_omni_simd4", 1, 8192, regime, 2901, cfg)
                self.assertEqual(got["read_xor_64"], ref["read_xor_64"], f"regime={regime} pmode={pmode} read_xor")
                self.assertEqual(got["ipc_xor_64"], ref["ipc_xor_64"], f"regime={regime} pmode={pmode} ipc_xor")
                self.assertEqual(got["recovered_xor_64"], ref["recovered_xor_64"], f"regime={regime} pmode={pmode} rec_xor")
                self.assertEqual(got["fb_xor_64"], ref["fb_xor_64"], f"regime={regime} pmode={pmode} fb_xor")
                self.assertEqual(got["isa_reg_xor_64"], ref["isa_reg_xor_64"], f"regime={regime} pmode={pmode} isa_xor")

    def test_portable_cuda_and_wgsl_emission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cu_path = os.path.join(td, "test.cu")
            wgsl_path = os.path.join(td, "test.wgsl")
            cu_sha = emit_v60_cuda_megakernel(cu_path)
            wgsl_sha = emit_v60_wgsl_kernel(wgsl_path)
            self.assertEqual(len(cu_sha), 12)
            self.assertEqual(len(wgsl_sha), 12)
            with open(cu_path, "r", encoding="utf-8") as f:
                cu_txt = f.read()
            with open(wgsl_path, "r", encoding="utf-8") as f:
                wgsl_txt = f.read()
            self.assertIn("gno_v60_omni_persistent_isa_kernel", cu_txt)
            self.assertIn("__match_any_sync", cu_txt)
            self.assertIn("gno_v60_warp_alloc_undo", cu_txt)
            self.assertIn("gno_v60_omni_main", wgsl_txt)


if __name__ == "__main__":
    unittest.main()
