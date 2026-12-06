"""Unit, property-based randomized differential fuzzing, Pattern-5 IPC fusion, and persistent pool tests for v6.4 (`GNO-UNI-LAZY-POOL`)."""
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
from experiments.v64.runtime import (
    GnoV64NativeKernel,
    eval_multi_actor_python_oracle,
    eval_program_python_oracle,
    pack_insn,
)


class TestGnoV64UniLazyPool(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV64NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v64_property_based_fuzzing_40_random_programs_with_ipc_fusion(self) -> None:
        """Property-based differential fuzz test: 40 random GNO-ISA v2 programs including fusible
        Pattern-5 `MOVI+MOVI+KV_PUT+IPC_SEND+IPC_RECV` sequences, TX aborts, and live CAP_REVOKE."""
        for trial in range(40):
            rng = random.Random(10000 + trial)
            prog = []
            in_tx = False
            for _ in range(64):
                kind = rng.randint(0, 10)
                if kind == 0:
                    # Fusible Pattern-5: MOVI r1,k + MOVI r2,v + KV_PUT + IPC_SEND + IPC_RECV
                    k = rng.randint(1, 256)
                    v = rng.choice([0, 1, 0xFFFFFFFF, rng.randint(0, 0xFFFFFFFF)])
                    cid = rng.randint(2, 6)
                    slen = rng.choice([8, 16, 24])
                    prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=k))
                    prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=v))
                    prog.append(pack_insn(GNO_OP_KV_PUT, rs1=1, rs2=2, cap_id=1))
                    prog.append(pack_insn(GNO_OP_IPC_SEND, rs1=1, cap_id=cid, imm32=slen))
                    prog.append(pack_insn(GNO_OP_IPC_RECV, rd=5))
                elif kind == 1:
                    # Fusible KV_PUT_MIX idiom
                    k = rng.randint(1, 256)
                    v = rng.randint(0, 0xFFFFFFFF)
                    prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=k))
                    prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=v))
                    prog.append(pack_insn(GNO_OP_MIX64, rd=2, rs1=2, imm32=k))
                    prog.append(pack_insn(GNO_OP_KV_PUT, rs1=1, rs2=2, cap_id=1))
                elif kind == 2:
                    # Fusible KV_GET_MIX idiom
                    k = rng.randint(1, 256)
                    v = rng.randint(0, 0xFFFFFFFF)
                    prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=k))
                    prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=v))
                    prog.append(pack_insn(GNO_OP_MIX64, rd=2, rs1=2, imm32=k))
                    prog.append(pack_insn(GNO_OP_KV_GET, rd=3, rs1=1, cap_id=1))
                elif kind == 3:
                    op = rng.choice([GNO_OP_ADD, GNO_OP_SUB, GNO_OP_MUL, GNO_OP_XOR])
                    prog.append(pack_insn(op, rd=rng.randint(0, 7), rs1=rng.randint(0, 7), rs2=rng.randint(0, 7)))
                elif kind == 4:
                    if not in_tx:
                        prog.append(pack_insn(GNO_OP_TX_BEGIN))
                        in_tx = True
                    else:
                        prog.append(pack_insn(rng.choice([GNO_OP_TX_COMMIT, GNO_OP_TX_ABORT])))
                        in_tx = False
                elif kind == 5:
                    # Standalone IPC_SEND without immediate RECV (tests non-empty ring fallback!)
                    k = rng.randint(1, 256)
                    cid = rng.randint(2, 6)
                    prog.append(pack_insn(GNO_OP_MOVI, rd=4, imm32=k))
                    prog.append(pack_insn(GNO_OP_IPC_SEND, rs1=4, cap_id=cid, imm32=16))
                elif kind == 6:
                    prog.append(pack_insn(GNO_OP_IPC_RECV, rd=5))
                elif kind == 7:
                    prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=rng.randint(0, 4095)))
                    prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=rng.randint(1, 0xFFFFFFFF)))
                    prog.append(pack_insn(GNO_OP_FB_PLOT, rs1=1, rs2=2, cap_id=10))
                elif kind == 8:
                    prog.append(pack_insn(GNO_OP_MOVI, rd=1, imm32=rng.randint(0, 4095)))
                    prog.append(pack_insn(GNO_OP_MOVI, rd=2, imm32=rng.randint(0, 0xFFFFFFFF)))
                    prog.append(pack_insn(GNO_OP_TENSOR_MAC, rd=6, rs1=1, rs2=2, cap_id=11, imm32=rng.choice([8, 16, 32])))
                elif kind == 9:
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

            oracle = eval_program_python_oracle(prog, seed=8000 + trial)
            r = self.k.exec_program(
                prog, mode="v64_opt", seed=8000 + trial,
                config={"use_lazy_vec_ipc": 1, "use_ipc_fusion": 1},
            )
            self.assertEqual(r["kv_xor_64"], oracle["kv_xor_64"], f"trial={trial} kv_xor")
            self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"trial={trial} ipc_xor")
            self.assertEqual(r["fb_xor_64"], oracle["fb_xor_64"], f"trial={trial} fb_xor")
            self.assertEqual(r["tensor_xor_64"], oracle["tensor_xor_64"], f"trial={trial} tensor_xor")
            self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"trial={trial} rec_xor")
            self.assertEqual(r["cap_faults"], oracle["cap_faults"], f"trial={trial} cap_faults")
            self.assertEqual(r["hot_alloc_calls"], 0)
            self.assertEqual(r["ipc_payload_copied_bytes"], 0)

    def test_v64_lazy_vdef_and_pattern5_fusion_active(self) -> None:
        r = self.k.run_bench(
            mode="v64_opt", workload="ipc_pipe", n_ops=4096, seed=4401,
            config={"use_lazy_vec_ipc": 1, "use_ipc_fusion": 1},
        )
        self.assertGreater(r["superinsns_fused"], 0)
        self.assertLess(r["n_insns_fused"], r["n_insns_orig"])
        self.assertGreater(r["lazy_vdef_skipped"], 0)
        self.assertEqual(r["hot_alloc_calls"], 0)
        self.assertEqual(r["ipc_payload_copied_bytes"], 0)

    def test_v64_persistent_pool_multi_actor_equivalence(self) -> None:
        for wl in ("tx_kv", "ipc_pipe", "tensor_svc", "mixed_os"):
            oracle = eval_multi_actor_python_oracle(workload=wl, n_ops=4096, num_actors=8, seed=4401, num_epochs=4)
            for w in (1, 2):
                r = self.k.run_bench(
                    mode="v64_opt", workload=wl, n_ops=4096, seed=4401,
                    config={"num_buckets": 512, "probe_quad": 1, "use_lazy_vec_ipc": 1, "use_ipc_fusion": 1,
                            "num_actors": 8, "workers": w, "num_epochs": 4},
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
