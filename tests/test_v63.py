"""Unit, property-based randomized differential fuzzing, superinstruction fusion, and multi-worker actor tests for v6.3 (`GNO-UNI-SUPER`)."""
import random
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
    GNO_OP_MIX64,
    GNO_OP_MOVI,
    GNO_OP_MUL,
    GNO_OP_SUB,
    GNO_OP_TENSOR_MAC,
    GNO_OP_TX_ABORT,
    GNO_OP_TX_BEGIN,
    GNO_OP_TX_COMMIT,
    GNO_OP_XOR,
)
from experiments.v63.runtime import (
    GnoV63NativeKernel,
    eval_multi_actor_python_oracle,
    eval_program_python_oracle,
    pack_insn,
)


class TestGnoV63UniSuper(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV63NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v63_property_based_fuzzing_40_random_programs(self) -> None:
        """Property-based differential fuzz test: 40 random GNO-ISA v2 programs (with 64-bit overflows,
        TX aborts, cap revocations, IPC slices, and fusible superinstruction idioms) vs independent Python oracle."""
        for trial in range(40):
            rng = random.Random(9000 + trial)
            prog = []
            in_tx = False
            for _ in range(64):
                kind = rng.randint(0, 9)
                if kind == 0:
                    # Fusible KV_PUT_MIX idiom
                    k = rng.randint(1, 512)
                    v = rng.choice([0, 1, 0xFFFFFFFF, rng.randint(0, 0xFFFFFFFF)])
                    prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=k))
                    prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=v))
                    prog.append(pack_insn(GNO_OP_MIX64, rd=2, rs1=2, imm32=k))
                    prog.append(pack_insn(GNO_OP_KV_PUT, rs1=1, rs2=2, cap_id=1))
                elif kind == 1:
                    # Fusible KV_GET_MIX idiom
                    k = rng.randint(1, 512)
                    v = rng.randint(0, 0xFFFFFFFF)
                    prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=k))
                    prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=v))
                    prog.append(pack_insn(GNO_OP_MIX64, rd=2, rs1=2, imm32=k))
                    prog.append(pack_insn(GNO_OP_KV_GET, rd=3, rs1=1, cap_id=1))
                elif kind == 2:
                    # 64-bit modular arithmetic edge cases
                    op = rng.choice([GNO_OP_ADD, GNO_OP_SUB, GNO_OP_MUL, GNO_OP_XOR])
                    prog.append(pack_insn(op, rd=rng.randint(0, 7), rs1=rng.randint(0, 7), rs2=rng.randint(0, 7)))
                elif kind == 3:
                    if not in_tx:
                        prog.append(pack_insn(GNO_OP_TX_BEGIN))
                        in_tx = True
                    else:
                        prog.append(pack_insn(rng.choice([GNO_OP_TX_COMMIT, GNO_OP_TX_ABORT])))
                        in_tx = False
                elif kind == 4:
                    # Zero-copy IPC send + recv (16-word AVX-512 slice)
                    k = rng.randint(1, 512)
                    cid = rng.randint(2, 6)
                    prog.append(pack_insn(GNO_OP_MOVI, rd=4, imm32=k))
                    prog.append(pack_insn(GNO_OP_IPC_SEND, rs1=4, cap_id=cid, imm32=16))
                    prog.append(pack_insn(GNO_OP_IPC_RECV, rd=5))
                elif kind == 5:
                    # Fusible FB_PLOT_IMM
                    prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=rng.randint(0, 4095)))
                    prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=rng.randint(1, 0xFFFFFFFF)))
                    prog.append(pack_insn(GNO_OP_FB_PLOT, rs1=1, rs2=2, cap_id=10))
                elif kind == 6:
                    # Fusible TENSOR_MAC_IMM
                    prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=rng.randint(0, 4095)))
                    prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=rng.randint(0, 0xFFFFFFFF)))
                    prog.append(pack_insn(GNO_OP_TENSOR_MAC, rd=6, rs1=1, rs2=2, cap_id=11, imm32=rng.choice([8, 16, 32])))
                elif kind == 7:
                    prog.append(pack_insn(GNO_OP_CAP_REVOKE, cap_id=rng.choice([3, 4])))
                else:
                    if in_tx:
                        prog.append(pack_insn(GNO_OP_TX_COMMIT))
                        in_tx = False
                    prog.append(pack_insn(GNO_OP_EPOCH_SNAP))

            if in_tx:
                prog.append(pack_insn(GNO_OP_TX_COMMIT))
            prog.append(pack_insn(GNO_OP_EPOCH_SNAP))
            prog.append(pack_insn(GNO_OP_HALT))

            oracle = eval_program_python_oracle(prog, seed=7000 + trial)
            r = self.k.exec_program(prog, mode="v63_super", seed=7000 + trial)
            self.assertEqual(r["kv_xor_64"], oracle["kv_xor_64"], f"trial={trial} kv_xor")
            self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"trial={trial} ipc_xor")
            self.assertEqual(r["fb_xor_64"], oracle["fb_xor_64"], f"trial={trial} fb_xor")
            self.assertEqual(r["tensor_xor_64"], oracle["tensor_xor_64"], f"trial={trial} tensor_xor")
            self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"trial={trial} rec_xor")
            self.assertEqual(r["cap_faults"], oracle["cap_faults"], f"trial={trial} cap_faults")
            self.assertEqual(r["hot_alloc_calls"], 0)
            self.assertEqual(r["ipc_payload_copied_bytes"], 0)

    def test_v63_multi_actor_parallel_equivalence(self) -> None:
        for wl in ("tx_kv", "ipc_pipe", "tensor_svc", "mixed_os"):
            oracle = eval_multi_actor_python_oracle(workload=wl, n_ops=4096, num_actors=8, seed=4301, num_epochs=4)
            for w in (1, 2):
                r = self.k.run_super_bench(
                    mode="v63_super", workload=wl, n_ops=4096, seed=4301,
                    config={"num_buckets": 512, "probe_quad": 1, "use_vec_ipc": 1, "use_superinsn": 1,
                            "use_rev_rec": 1, "use_vec_tensor": 1, "num_actors": 8, "workers": w, "num_epochs": 4},
                )
                self.assertEqual(r["kv_xor_64"], oracle["kv_xor_64"])
                self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"])
                self.assertEqual(r["fb_xor_64"], oracle["fb_xor_64"])
                self.assertEqual(r["tensor_xor_64"], oracle["tensor_xor_64"])
                self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"])
                self.assertEqual(r["hot_alloc_calls"], 0)
                self.assertEqual(r["ipc_payload_copied_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
