"""Unit, bit-exactness, custom GNO-ISA v2 bytecode VM, capability isolation, and shell tests for v6.1 (`GNO-UNI`)."""
import unittest

from experiments.v61.runtime import (
    GNO_OP_ADD,
    GNO_OP_CAP_REVOKE,
    GNO_OP_EPOCH_SNAP,
    GNO_OP_FB_PLOT,
    GNO_OP_HALT,
    GNO_OP_IPC_RECV,
    GNO_OP_IPC_SEND,
    GNO_OP_KV_GET,
    GNO_OP_KV_PUT,
    GNO_OP_MOVI,
    GNO_OP_MUL,
    GNO_OP_TENSOR_MAC,
    GNO_OP_TX_ABORT,
    GNO_OP_TX_BEGIN,
    GNO_OP_TX_COMMIT,
    GnoV61NativeKernel,
    eval_program_python_oracle,
    eval_uni_python_oracle,
    get_backend_digests,
    pack_insn,
)
from experiments.v61.shell import GnoShellV61


class TestGnoV61Uni(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV61NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v61_bit_exact_across_all_workloads_and_modes(self) -> None:
        for wl in ("tx_kv", "ipc_pipe", "fb_render", "tensor_svc", "mixed_os"):
            oracle = eval_uni_python_oracle(workload=wl, n_ops=1024, seed=4101, num_epochs=4)
            for mode in ("posix_emu", "uni_scalar", "uni_simd16"):
                for probe_quad in (0, 1):
                    if mode == "posix_emu" and probe_quad == 1:
                        continue
                    r = self.k.run_uni_bench(
                        mode=mode,
                        workload=wl,
                        n_ops=1024,
                        seed=4101,
                        config={"num_buckets": 512, "probe_quad": probe_quad, "num_epochs": 4},
                    )
                    tag = f"{wl}/{mode}/q={probe_quad}"
                    self.assertEqual(r["kv_xor_64"], oracle["kv_xor_64"], f"{tag} kv_xor")
                    self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"{tag} ipc_xor")
                    self.assertEqual(r["fb_xor_64"], oracle["fb_xor_64"], f"{tag} fb_xor")
                    self.assertEqual(r["tensor_xor_64"], oracle["tensor_xor_64"], f"{tag} tensor_xor")
                    self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"{tag} rec_xor")
                    self.assertEqual(r["cap_faults"], oracle["cap_faults"], f"{tag} cap_faults")
                    self.assertEqual(r["committed_tx"], oracle["committed_tx"], f"{tag} committed_tx")
                    self.assertEqual(r["aborted_tx"], oracle["aborted_tx"], f"{tag} aborted_tx")
                    self.assertEqual(r["fb_pixels_written"], oracle["fb_pixels_written"], f"{tag} fb_px")
                    self.assertEqual(r["tensor_macs"], oracle["tensor_macs"], f"{tag} tensor_macs")
                    if mode != "posix_emu":
                        self.assertEqual(r["ipc_payload_copied_bytes"], 0, f"{tag} zero-copy")
                        self.assertEqual(r["hot_alloc_calls"], 0, f"{tag} zero-alloc")

    def test_v61_custom_gno_isa_program_tx_abort_and_cap_revocation(self) -> None:
        prog = [
            # Write key=42, val=100*3 + 7 = 307 inside committed TX
            pack_insn(GNO_OP_TX_BEGIN),
            pack_insn(GNO_OP_MOVI, rd=1, imm32=42),
            pack_insn(GNO_OP_MOVI, rd=2, imm32=100),
            pack_insn(GNO_OP_MOVI, rd=3, imm32=3),
            pack_insn(GNO_OP_MUL, rd=2, rs1=2, rs2=3),
            pack_insn(GNO_OP_MOVI, rd=4, imm32=7),
            pack_insn(GNO_OP_ADD, rd=2, rs1=2, rs2=4),
            pack_insn(GNO_OP_KV_PUT, rs1=1, rs2=2, cap_id=1),
            pack_insn(GNO_OP_TX_COMMIT),
            # Overwrite key=42 with 999 inside aborted TX -> must roll back to 307
            pack_insn(GNO_OP_TX_BEGIN),
            pack_insn(GNO_OP_MOVI, rd=5, imm32=999),
            pack_insn(GNO_OP_KV_PUT, rs1=1, rs2=5, cap_id=1),
            pack_insn(GNO_OP_TX_ABORT),
            # Read key=42 back (must see 307)
            pack_insn(GNO_OP_KV_GET, rd=6, rs1=1, cap_id=1),
            # Zero-copy IPC send on cap 5, then revoke cap 5 BEFORE recv -> must fault
            pack_insn(GNO_OP_IPC_SEND, rs1=1, cap_id=5, imm32=4),
            pack_insn(GNO_OP_CAP_REVOKE, cap_id=5),
            pack_insn(GNO_OP_IPC_RECV, rd=7),
            # Direct framebuffer plot & unified tensor MAC
            pack_insn(GNO_OP_MOVI, rd=8, imm32=0xFF112233),
            pack_insn(GNO_OP_FB_PLOT, rs1=1, rs2=8, cap_id=10),
            pack_insn(GNO_OP_TENSOR_MAC, rd=9, rs1=1, rs2=4, cap_id=11, imm32=16),
            pack_insn(GNO_OP_EPOCH_SNAP),
            pack_insn(GNO_OP_HALT),
        ]
        oracle = eval_program_python_oracle(prog, seed=777)
        r = self.k.exec_program(prog, mode="uni_simd16", seed=777)
        self.assertEqual(r["kv_xor_64"], oracle["kv_xor_64"])
        self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"])
        self.assertEqual(r["fb_xor_64"], oracle["fb_xor_64"])
        self.assertEqual(r["tensor_xor_64"], oracle["tensor_xor_64"])
        self.assertEqual(r["cap_faults"], 1)
        self.assertEqual(r["committed_tx"], 1)
        self.assertEqual(r["aborted_tx"], 1)
        self.assertEqual(r["slot_direct_undos"], 1)
        self.assertEqual(r["ipc_payload_copied_bytes"], 0)
        self.assertEqual(r["hot_alloc_calls"], 0)

    def test_v61_backends_and_shell(self) -> None:
        digests = get_backend_digests()
        self.assertEqual(set(digests.keys()), {"c11_simd", "cuda_sm70_sm90", "webgpu_wgsl"})
        sh = GnoShellV61(self.k, boot_banner=False)
        s1 = sh.execute("unistat", echo_prompt=False)
        s2 = sh.execute("uni_backends", echo_prompt=False)
        s3 = sh.execute("uni_bench mixed_os 1024 4101", echo_prompt=False)
        self.assertIn("GNO-UNI v6.1", s1)
        self.assertIn("webgpu_wgsl=", s2)
        self.assertIn("Bit-exact=True", s3)
        self.assertIn("Zero-Copy=True", s3)
        self.assertIn("Zero-Alloc=True", s3)


if __name__ == "__main__":
    unittest.main()
