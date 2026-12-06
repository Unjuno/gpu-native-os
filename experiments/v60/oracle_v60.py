"""Independent Pure-Python Formal Reference Oracle & 6-Regime Universal OS Workload Suite (v6.0)."""
from __future__ import annotations

import math
import random
import struct
from typing import Any, Dict, List, Sequence, Tuple

MASK64 = (1 << 64) - 1
FNV_BASIS = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
IPC_CAP = 1024
MAX_ASIDS = 64

OP_PUT = 0
OP_GET = 1
OP_ADD = 2
OP_CAS = 3
OP_DEL = 4
OP_IPC_PUSH = 5
OP_TX_BEGIN = 6
OP_TX_COMMIT = 7
OP_TX_ABORT = 8
OP_SNAPSHOT = 9
OP_CRASH_RECOVER = 10

REGIME_NAMES: Tuple[str, ...] = (
    "massive_sparse",
    "hot_overwrite",
    "mixed_skew",
    "read_heavy_kv",
    "cas_tx_contention",
    "burst_ipc_crash_rec",
)

OP_STRUCT = struct.Struct("<BBHIQQQ")
assert OP_STRUCT.size == 32

OpTuple = Tuple[int, int, int, int, int, int, int]


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & MASK64


def fnv1a_u64(h: int, v: int) -> int:
    return ((h ^ (v & MASK64)) * FNV_PRIME) & MASK64


def make_key(asid: int, raw_key: int) -> int:
    assert 0 <= asid < MAX_ASIDS
    assert 1 <= raw_key < (1 << 48) - 1
    return ((asid & 0x3F) << 48) | raw_key


def pack_ops(ops: Sequence[OpTuple]) -> bytes:
    buf = bytearray(len(ops) * 32)
    pack_into = OP_STRUCT.pack_into
    for idx, op in enumerate(ops):
        pack_into(buf, idx * 32, *op)
    return bytes(buf)


def eval_v60_python_oracle(ops: Sequence[OpTuple]) -> Dict[str, int]:
    """Exact Pure-Python reference semantics for all 11 Universal OS opcodes."""
    kv: Dict[int, int] = {}
    ipc: List[List[int]] = [[] for _ in range(MAX_ASIDS)]
    drops: List[int] = [0] * MAX_ASIDS

    snap_kv: Dict[int, int] = {}
    snap_ipc: List[List[int]] = [[] for _ in range(MAX_ASIDS)]
    snap_drops: List[int] = [0] * MAX_ASIDS

    undo: List[Tuple[str, int, int]] | None = None
    out_hash = FNV_BASIS

    cas_ok = 0
    cas_fail = 0
    tx_commits = 0
    tx_aborts = 0
    ipc_pushed = 0
    ipc_dropped = 0
    snapshots_taken = 0
    recoveries_done = 0

    def _abort_tx() -> None:
        nonlocal undo
        if undo is None:
            return
        while undo:
            kind, a, b = undo.pop()
            if kind == "SET":
                kv[a] = b
            elif kind == "DEL":
                kv.pop(a, None)
            elif kind == "IPC_POP":
                if ipc[a]:
                    ipc[a].pop()
            elif kind == "IPC_UNDROP":
                if drops[a] > 0:
                    drops[a] -= 1
        undo = None

    for idx, (opcode, asid, flags, tx_id, key, val, aux) in enumerate(ops):
        st = 0
        rv = 0
        val &= MASK64
        aux &= MASK64

        if opcode == OP_PUT:
            if undo is not None:
                if key in kv:
                    undo.append(("SET", key, kv[key]))
                else:
                    undo.append(("DEL", key, 0))
            kv[key] = val
            st, rv = 1, 0

        elif opcode == OP_GET:
            if key in kv:
                st, rv = 1, kv[key]
            else:
                st, rv = 0, 0

        elif opcode == OP_ADD:
            if undo is not None:
                if key in kv:
                    undo.append(("SET", key, kv[key]))
                else:
                    undo.append(("DEL", key, 0))
            nv = (kv.get(key, 0) + val) & MASK64
            kv[key] = nv
            st, rv = 1, nv

        elif opcode == OP_CAS:
            if key in kv and kv[key] == aux:
                if undo is not None:
                    undo.append(("SET", key, aux))
                kv[key] = val
                cas_ok += 1
                st, rv = 1, aux
            else:
                cas_fail += 1
                st, rv = 0, kv.get(key, 0)

        elif opcode == OP_DEL:
            if key in kv:
                if undo is not None:
                    undo.append(("SET", key, kv[key]))
                del kv[key]
                st, rv = 1, 1
            else:
                st, rv = 0, 0

        elif opcode == OP_IPC_PUSH:
            dst = flags & 63
            entry = ((asid & 0xFF) << 56) | (val & 0x00FFFFFFFFFFFFFF)
            if len(ipc[dst]) < IPC_CAP:
                ipc[dst].append(entry)
                if undo is not None:
                    undo.append(("IPC_POP", dst, 0))
                ipc_pushed += 1
                st, rv = 1, len(ipc[dst])
            else:
                drops[dst] += 1
                if undo is not None:
                    undo.append(("IPC_UNDROP", dst, 0))
                ipc_dropped += 1
                st, rv = 0, IPC_CAP

        elif opcode == OP_TX_BEGIN:
            undo = []
            st, rv = 1, tx_id

        elif opcode == OP_TX_COMMIT:
            undo = None
            tx_commits += 1
            st, rv = 1, tx_id

        elif opcode == OP_TX_ABORT:
            _abort_tx()
            tx_aborts += 1
            st, rv = 1, tx_id

        elif opcode == OP_SNAPSHOT:
            if undo is not None:
                _abort_tx()
            snap_kv = dict(kv)
            snap_ipc = [list(q) for q in ipc]
            snap_drops = list(drops)
            snapshots_taken += 1
            st, rv = 1, aux

        elif opcode == OP_CRASH_RECOVER:
            undo = None
            kv = dict(snap_kv)
            ipc = [list(q) for q in snap_ipc]
            drops = list(snap_drops)
            recoveries_done += 1
            st, rv = 1, aux

        out_hash = fnv1a_u64(out_hash, ((idx << 8) | st) & MASK64)
        out_hash = fnv1a_u64(out_hash, rv)

    kv_hash = 0
    for k, v in kv.items():
        kv_hash ^= splitmix64(k ^ rotl64(v, 17))

    ipc_hash = FNV_BASIS
    for a in range(MAX_ASIDS):
        ipc_hash = fnv1a_u64(ipc_hash, a)
        ipc_hash = fnv1a_u64(ipc_hash, len(ipc[a]))
        ipc_hash = fnv1a_u64(ipc_hash, drops[a])
        for item in ipc[a]:
            ipc_hash = fnv1a_u64(ipc_hash, item)

    final_hash = splitmix64(kv_hash ^ rotl64(ipc_hash, 21) ^ rotl64(out_hash, 43))
    return {
        "kv_hash": kv_hash,
        "ipc_hash": ipc_hash,
        "out_hash": out_hash,
        "final_hash": final_hash,
        "cas_ok": cas_ok,
        "cas_fail": cas_fail,
        "tx_commits": tx_commits,
        "tx_aborts": tx_aborts,
        "ipc_pushed": ipc_pushed,
        "ipc_dropped": ipc_dropped,
        "snapshots_taken": snapshots_taken,
        "recoveries_done": recoveries_done,
    }


def _zipf_table(n_keys: int, alpha: float) -> List[float]:
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n_keys)]
    total = sum(weights)
    cdf: List[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


def _sample_cdf(cdf: Sequence[float], u: float) -> int:
    lo = 0
    hi = len(cdf) - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if cdf[mid] < u:
            lo = mid + 1
        else:
            hi = mid
    return lo


def generate_v60_trace(
    regime: int | str,
    n_ops: int = 131_072,
    seed: int = 6001,
    ood: bool = False,
) -> Tuple[List[OpTuple], bytes, int]:
    """Generates a deterministic 6-regime universal OS trace (ops, packed_bytes, est_unique_keys)."""
    if isinstance(regime, str):
        regime_id = REGIME_NAMES.index(regime)
    else:
        regime_id = int(regime)

    rng = random.Random(seed + regime_id * 1009 + (7919 if ood else 0))
    ops: List[OpTuple] = []

    if regime_id == 0:
        key_space = (1 << 19) if not ood else (1 << 20)
        est_unique = min(n_ops, key_space)
        for i in range(n_ops):
            rk = rng.randint(1, key_space)
            op = OP_PUT if (rng.random() < 0.60) else OP_ADD
            val = splitmix64(i ^ seed) & 0xFFFFFFFF
            ops.append((op, 0, 0, 0, make_key(0, rk), val, 0))

    elif regime_id == 1:
        n_keys = 256 if not ood else 512
        alpha = 1.2 if not ood else 1.35
        cdf = _zipf_table(n_keys, alpha)
        est_unique = max(n_keys * 4, 1024)
        for i in range(n_ops):
            rk = _sample_cdf(cdf, rng.random()) + 1
            op = OP_PUT if (rng.random() < 0.50) else OP_ADD
            val = (i * 2654435761) & 0xFFFFFFFF
            ops.append((op, 0, 0, 0, make_key(0, rk), val, 0))

    elif regime_id == 2:
        n_keys = 32_768 if not ood else 65_536
        alpha = 0.9 if not ood else 0.75
        est_unique = min(n_ops, n_keys)
        inv_a = 1.0 / alpha
        for i in range(n_ops):
            u = max(rng.random(), 1e-9)
            rank = int((u ** (-inv_a)) - 1.0) % n_keys
            rk = rank + 1
            op = OP_PUT if (rng.random() < 0.55) else OP_ADD
            val = splitmix64((i << 3) ^ seed) & 0xFFFFFFFF
            ops.append((op, 0, 0, 0, make_key(0, rk), val, 0))

    elif regime_id == 3:
        preload = max(min(n_ops // 4, 32_768), 64)
        est_unique = preload * 2
        for i in range(preload):
            rk = i + 1
            ops.append((OP_PUT, 0, 0, 0, make_key(0, rk), splitmix64(rk ^ seed), 0))
        rem = n_ops - preload
        for i in range(rem):
            r = rng.random()
            if r < 0.80:
                if rng.random() < 0.20:
                    rk = preload + rng.randint(1, preload)
                else:
                    rk = rng.randint(1, preload)
                ops.append((OP_GET, 0, 0, 0, make_key(0, rk), 0, 0))
            elif r < 0.95:
                rk = rng.randint(1, preload + (preload // 2))
                ops.append((OP_PUT, 0, 0, 0, make_key(0, rk), splitmix64(i ^ seed), 0))
            else:
                rk = rng.randint(1, preload)
                ops.append((OP_DEL, 0, 0, 0, make_key(0, rk), 0, 0))

    elif regime_id == 4:
        n_keys = 128 if not ood else 256
        est_unique = max(n_keys * 8, 1024)
        shadow: Dict[int, int] = {}
        for rk in range(1, n_keys + 1):
            ops.append((OP_PUT, 0, 0, 0, make_key(0, rk), rk * 7, 0))
            shadow[rk] = rk * 7
        tx_id = 1
        while len(ops) + 10 < n_ops:
            tx_len = rng.randint(4, 12)
            will_abort = rng.random() < 0.35
            ops.append((OP_TX_BEGIN, 0, 0, tx_id, 0, 0, 0))
            tx_backup = dict(shadow) if will_abort else None
            for _ in range(tx_len):
                if len(ops) + 2 >= n_ops:
                    break
                rk = rng.randint(1, n_keys)
                k = make_key(0, rk)
                r = rng.random()
                if r < 0.45:
                    exp = shadow.get(rk, 0) if rng.random() < 0.65 else (shadow.get(rk, 0) + 1)
                    nv = (exp + 3) & MASK64
                    ops.append((OP_CAS, 0, 0, tx_id, k, nv, exp))
                    if rk in shadow and shadow[rk] == exp:
                        shadow[rk] = nv
                elif r < 0.80:
                    delta = rng.randint(1, 17)
                    ops.append((OP_ADD, 0, 0, tx_id, k, delta, 0))
                    shadow[rk] = (shadow.get(rk, 0) + delta) & MASK64
                else:
                    nv = rng.randint(1, 10_000)
                    ops.append((OP_PUT, 0, 0, tx_id, k, nv, 0))
                    shadow[rk] = nv
            if will_abort:
                ops.append((OP_TX_ABORT, 0, 0, tx_id, 0, 0, 0))
                assert tx_backup is not None
                shadow = tx_backup
            else:
                ops.append((OP_TX_COMMIT, 0, 0, tx_id, 0, 0, 0))
            tx_id += 1
        while len(ops) < n_ops:
            rk = rng.randint(1, n_keys)
            ops.append((OP_GET, 0, 0, 0, make_key(0, rk), 0, 0))

    elif regime_id == 5:
        n_asids = 16 if not ood else 32
        key_space = 512
        est_unique = n_asids * key_space
        epoch = 1
        snap_interval = max(n_ops // 12, 256)
        crash_offset = max(snap_interval // 4, 64)
        since_snap = 0
        ops.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 0))
        while len(ops) < n_ops:
            if since_snap >= snap_interval:
                ops.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, epoch))
                epoch += 1
                since_snap = 0
                continue
            if since_snap == crash_offset and epoch > 1 and (epoch % 2 == 0):
                ops.append((OP_CRASH_RECOVER, 0, 0, 0, 0, 0, epoch - 1))
                since_snap += 1
                continue
            r = rng.random()
            src = rng.randrange(n_asids)
            if r < 0.55:
                dst = rng.randrange(n_asids)
                payload = splitmix64(len(ops) ^ seed) & 0x00FFFFFFFFFFFFFF
                ops.append((OP_IPC_PUSH, src, dst, 0, 0, payload, 0))
            elif r < 0.85:
                rk = rng.randint(1, key_space)
                op = OP_PUT if rng.random() < 0.6 else OP_ADD
                ops.append((op, src, 0, 0, make_key(src, rk), splitmix64(len(ops)), 0))
            else:
                rk = rng.randint(1, key_space)
                ops.append((OP_DEL, src, 0, 0, make_key(src, rk), 0, 0))
            since_snap += 1
    else:
        raise ValueError(f"Unknown regime: {regime}")

    return ops, pack_ops(ops), est_unique
