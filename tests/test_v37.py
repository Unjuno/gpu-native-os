"""Unit and integration tests for GPU-Native OS v3.7 (GNO-SCHED + GNO-SHM)."""
import unittest

from experiments.v33.runtime import compile_gnoc_v33
from experiments.v34.runtime import eval_nstage_ast_reference
from experiments.v37.runtime import GnoV37NativeKernel, emit_v37_preemptive_cuda_source
from experiments.v37.shell import GnoShellV37


class TestV37PreemptiveScheduler(unittest.TestCase):
    def test_bit_exact_multi_tenant_oracle_and_preemption(self):
        k = GnoV37NativeKernel(mode="opt")
        try:
            sh = GnoShellV37(k, boot_banner=False, use_native_exec=True)
            p0_src = k.read_file("/home/clamp.gnoc").decode("ascii")
            p3_srcs = [
                k.read_file("/home/producer.gnoc").decode("ascii"),
                k.read_file("/home/consumer.gnoc").decode("ascii"),
                k.read_file("/home/scorer.gnoc").decode("ascii"),
            ]
            p0_blob = compile_gnoc_v33(p0_src)
            p3_blobs = [compile_gnoc_v33(s) for s in p3_srcs]

            oracle_p0 = eval_nstage_ast_reference([p0_src], n_tasks=4096)
            oracle_p3 = eval_nstage_ast_reference(p3_srcs, n_tasks=16384)

            for mode in ("fifo", "preemptive", "static"):
                r = k.run_sched_scenario(
                    [p0_blob], p3_blobs, mode=mode,
                    bg_tasks=16384, rt_tasks=4096, quantum=2048,
                    inject_pct=25, publish_shm=True,
                )
                self.assertEqual(r["p0"]["sum"], oracle_p0["r0_sum"])
                self.assertEqual(r["p0"]["xor"], oracle_p0["r0_xor"])
                self.assertEqual(r["p0"]["min"], oracle_p0["r0_min"])
                self.assertEqual(r["p0"]["max"], oracle_p0["r0_max"])
                self.assertEqual(r["p0"]["count_nz"], oracle_p0["r0_count_nz"])

                self.assertEqual(r["p3"]["sum"], oracle_p3["r0_sum"])
                self.assertEqual(r["p3"]["xor"], oracle_p3["r0_xor"])
                self.assertEqual(r["p3"]["min"], oracle_p3["r0_min"])
                self.assertEqual(r["p3"]["max"], oracle_p3["r0_max"])
                self.assertEqual(r["p3"]["count_nz"], oracle_p3["r0_count_nz"])

                if mode == "preemptive":
                    self.assertGreaterEqual(r["p3_preemptions"], 1)

            ch_p0 = k.shm_read("p0_preemptive")
            ch_p3 = k.shm_read("p3_preemptive")
            self.assertIsNotNone(ch_p0)
            self.assertIsNotNone(ch_p3)
            self.assertEqual(ch_p0["sum"], oracle_p0["r0_sum"])
            self.assertEqual(ch_p3["sum"], oracle_p3["r0_sum"])
            self.assertGreaterEqual(len(k.shm_list()), 4)
        finally:
            k.close()

    def test_shell_commands_and_hol_reduction(self):
        k = GnoV37NativeKernel(mode="opt")
        try:
            sh = GnoShellV37(k, boot_banner=True, use_native_exec=True)
            out_sched = sh.execute("sched", echo_prompt=False)
            self.assertIn("GNO-SCHED", out_sched)
            out_demo = sh.execute("sh /home/sched_demo.sh", echo_prompt=True)
            self.assertIn("GNO-SCHED Preempt", out_demo)
            self.assertIn("Bit-exact=True", out_demo)
            self.assertIn("GNO-SHM channels", out_demo)

            out_shm = sh.execute("shm p0_preemptive", echo_prompt=False)
            self.assertIn("shm/p0_preemptive", out_shm)
            out_top = sh.execute("top", echo_prompt=False)
            self.assertIn("last=preemptive", out_top)
        finally:
            k.close()

    def test_cuda_preemptive_megakernel_emission(self):
        cu = emit_v37_preemptive_cuda_source()
        self.assertIn("gno_v37_preemptive_megakernel", cu)
        self.assertIn("__ffs(", cu)
        self.assertIn("__shfl_down_sync", cu)
        self.assertIn("physical_gpu_ready = false", cu)


if __name__ == "__main__":
    unittest.main()
