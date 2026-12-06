"""Independent Pure-Python Universal OS XOR Oracle for v6.7 (`GNO-UNI-SHARD-67`).

Supports all 11 Universal OS Micro-ISA opcodes:
  PUT, GET, ADD, CAS, DEL, IPC_PUSH, TX_BEGIN, TX_COMMIT, TX_ABORT, SNAPSHOT, CRASH_RECOVER
with strict 64-bit unsigned integer arithmetic and commutative/associative XOR digests
(`kv_hash`, `out_xor`, `ipc_xor`, `final_uni_hash`).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from experiments.v60.oracle_v60 import (
    MASK64,
    OP_ADD,
    OP_CAS,
    OP_CRASH_RECOVER,
    OP_DEL,
    OP_GET,
    OP_IPC_PUSH,
    OP_PUT,
    OP_SNAPSHOT,
    OP_TX_ABORT,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
    OpTuple,
    rotl64,
    splitmix64,
)


def eval_v67_uni_xor_oracle(ops: Sequence[OpTuple]) -> Dict[str, int]:
    """Independent Pure-Python reference oracle for all 11 Universal OS opcodes."""
    kv: Dict[int, int] = {}
    snap_kv: Dict[int, int] = {}
    out_xor = 0
    ipc_xor = 0
    snap_ipc_xor = 0

    in_tx = False
    undo_kv: List[Tuple[int, Optional[int]]] = []
    tx_saved_ipc_xor = 0

    for idx, (opcode, asid, flags, _tx_id, key, val, aux) in enumerate(ops):
        st = 0
        rv = 0
        val &= MASK64
        aux &= MASK64

        if opcode == OP_PUT:
            if in_tx:
                undo_kv.append((key, kv.get(key)))
            kv[key] = val
            st, rv = 1, 0
        elif opcode == OP_GET:
            if key in kv:
                st, rv = 1, kv[key]
        elif opcode == OP_ADD:
            if in_tx:
                undo_kv.append((key, kv.get(key)))
            nv = (kv.get(key, 0) + val) & MASK64
            kv[key] = nv
            st, rv = 1, nv
        elif opcode == OP_CAS:
            if key in kv and kv[key] == aux:
                if in_tx:
                    undo_kv.append((key, kv[key]))
                kv[key] = val
                st, rv = 1, aux
            else:
                st, rv = 0, kv.get(key, 0)
        elif opcode == OP_DEL:
            if key in kv:
                if in_tx:
                    undo_kv.append((key, kv[key]))
                del kv[key]
                st, rv = 1, 1
        elif opcode == OP_IPC_PUSH:
            dst_asid = flags & 0xFFFF
            term = splitmix64((((idx << 16) | ((asid & 0xFF) << 8) | (dst_asid & 0xFF)) & MASK64)) ^ rotl64(val, 23)
            ipc_xor ^= term
            st, rv = 1, 0
        elif opcode == OP_TX_BEGIN:
            in_tx = True
            undo_kv.clear()
            tx_saved_ipc_xor = ipc_xor
            st, rv = 1, 0
        elif opcode == OP_TX_COMMIT:
            in_tx = False
            undo_kv.clear()
            st, rv = 1, 0
        elif opcode == OP_TX_ABORT:
            if in_tx:
                for k_u, prev_v in reversed(undo_kv):
                    if prev_v is None:
                        kv.pop(k_u, None)
                    else:
                        kv[k_u] = prev_v
                ipc_xor = tx_saved_ipc_xor
                undo_kv.clear()
                in_tx = False
            st, rv = 1, 0
        elif opcode == OP_SNAPSHOT:
            snap_kv = dict(kv)
            snap_ipc_xor = ipc_xor
            st, rv = 1, 0
        elif opcode == OP_CRASH_RECOVER:
            kv = dict(snap_kv)
            ipc_xor = snap_ipc_xor
            in_tx = False
            undo_kv.clear()
            st, rv = 1, 0

        out_xor ^= splitmix64(((idx << 8) | st) & MASK64) ^ rotl64(rv, 13)

    kv_hash = 0
    for k, v in kv.items():
        kv_hash ^= splitmix64(k ^ rotl64(v, 17))
    final_uni_hash = splitmix64(kv_hash ^ rotl64(out_xor, 29) ^ rotl64(ipc_xor, 43))
    return {
        "kv_hash": kv_hash,
        "out_xor": out_xor,
        "ipc_xor": ipc_xor,
        "final_uni_hash": final_uni_hash,
    }
