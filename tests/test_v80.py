"""Unit & differential fuzzing tests for GPU-Native OS v8.0 (`GNO-TENSOR-ISA`).
Verifies exact ring associativity over (Z/2^64Z)^{64x64} across all 8 opcodes,
all 4 execution granularities (scalar, sparse_csr, dense_simd, auto), and transactional rollback.
"""
import unittest

from experiments.v80.runtime import (
    GnoV80TensorISA,
    emit_v80_cuda_spec,
    eval_v80_python_oracle,
    generate_program,
)


class TestV80TensorISA(unittest.TestCase):
    def test_exact_ring_equivalence_all_modes_and_tx_rollback(self) -> None:
        isa = GnoV80TensorISA()
        for idx, (k_len, prof, abort_ev) in enumerate([
            (16, "sparse", 0),
            (32, "sparse", 5),
            (64, "medium", 7),
            (128, "dense", 10),
            (256, "dense", 3),
        ]):
            prog = generate_program(k_len, mix_profile=prof, seed=9000 + idx)
            oracle = eval_v80_python_oracle(prog, batch_size=24, tx_abort_every=abort_ev, seed=9100 + idx)
            for mode in ("scalar", "sparse_csr", "dense_simd", "auto"):
                res = isa.run_bench(prog, batch_size=24, mode=mode, tx_abort_every=abort_ev, seed=9100 + idx)
                self.assertEqual(
                    res["state_xor_64"], oracle,
                    f"Bit-exact mismatch k={k_len} prof={prof} abort={abort_ev} mode={mode}",
                )

    def test_auto_granularity_selector_switches_all_three_tiers(self) -> None:
        isa = GnoV80TensorISA()
        p_fillin = generate_program(384, mix_profile="dense", seed=8100)
        p_hot16  = generate_program(1024, mix_profile="hot16", seed=8101)
        p_dense  = generate_program(8192, mix_profile="dense", seed=8102)
        r_f = isa.run_bench(p_fillin, batch_size=64, mode="auto", density_thresh_permille=400, seed=8100)
        r_s = isa.run_bench(p_hot16, batch_size=64, mode="auto", density_thresh_permille=400, seed=8101)
        r_d = isa.run_bench(p_dense, batch_size=64, mode="auto", density_thresh_permille=400, seed=8102)
        self.assertEqual(r_f["mode_selected"], 0)
        self.assertEqual(r_s["mode_selected"], 1)
        self.assertEqual(r_d["mode_selected"], 2)

    def test_cuda_spec_emitter(self) -> None:
        meta = emit_v80_cuda_spec()
        self.assertFalse(meta["physical_gpu_ready"])
        self.assertGreater(meta["lines"], 25)


if __name__ == "__main__":
    unittest.main()
