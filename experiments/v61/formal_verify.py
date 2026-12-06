#!/usr/bin/env python3
"""GPU-Native OS v6.1 Pure-Python Formal Invariant & Bounded State-Space Verifier.

Verifies four core architectural invariants without external SMT solver dependencies:
  (a) Exact 64-bit modular `mix64` bijection certificate + exhaustive 16-bit analogue +
      100,000 64-bit round-trips + scalar vs 8-wide SIMD XOR commutativity/associativity.
  (b) Exhaustive bounded TX atomicity & rollback idempotence across sparse/dense/promoted states.
  (c) Exhaustive 864-state capability non-interference hyperproperty (zero payload leakage on
      revoked, gen-tag-mismatched, or missing-CAP_R descriptors) + 20,000 random trials.
  (d) Exhaustive sparse-to-dense promotion bisimulation + live C kernel (`GnoV61NativeKernel`)
      differential promotion-threshold & prefetch/bucket-mode invariance.

Any failure writes a reproducible JSON counterexample under `experiments/v61/counterexamples/`
and exits non-zero.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import pathlib
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MASK64 = (1 << 64) - 1
C1 = 0xBF58476D1CE4E5B9
C2 = 0x94D049BB133111EB
S1, S2, S3 = 30, 27, 31

CAP_R, CAP_W, CAP_CONSUME = 1, 2, 4
COUNTEREXAMPLE_DIR = pathlib.Path(__file__).resolve().parent / "counterexamples"


class VerifyFailure(AssertionError):
    def __init__(self, invariant: str, payload: Dict[str, Any]) -> None:
        super().__init__(f"[{invariant}] verification failed: {payload.get('reason')}")
        self.invariant = invariant
        self.payload = payload


def dump_counterexample(invariant: str, payload: Dict[str, Any]) -> pathlib.Path:
    COUNTEREXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out = COUNTEREXAMPLE_DIR / f"{invariant}_counterexample.json"
    record = {
        "invariant": invariant,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **payload,
    }
    out.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# (a) Exact 64-bit mix64 Bijection & 8-Wide SIMD XOR Equivalence
# ---------------------------------------------------------------------------
def mix64_scalar(x: int) -> int:
    z = x & MASK64
    z = ((z ^ (z >> S1)) * C1) & MASK64
    z = ((z ^ (z >> S2)) * C2) & MASK64
    return (z ^ (z >> S3)) & MASK64


def inv_xorshift_r(y: int, s: int, bits: int = 64) -> int:
    mask = (1 << bits) - 1
    z = y & mask
    shift = s
    while shift < bits:
        z = (z ^ (z >> shift)) & mask
        shift <<= 1
    return z


def unmix64_scalar(y: int) -> int:
    c1_inv = pow(C1, -1, 1 << 64)
    c2_inv = pow(C2, -1, 1 << 64)
    z = inv_xorshift_r(y, S3, 64)
    z = (z * c2_inv) & MASK64
    z = inv_xorshift_r(z, S2, 64)
    z = (z * c1_inv) & MASK64
    return inv_xorshift_r(z, S1, 64)


def mix64_simd8_xor(keys: np.ndarray, vals: np.ndarray) -> int:
    k = np.asarray(keys, dtype=np.uint64)
    v = np.asarray(vals, dtype=np.uint64)
    n = k.size
    if n == 0:
        return 0
    pad = (-n) % 8
    if pad:
        k = np.concatenate([k, np.zeros(pad, dtype=np.uint64)])
        v = np.concatenate([v, np.zeros(pad, dtype=np.uint64)])
    kl = k.reshape(-1, 8)
    vl = v.reshape(-1, 8)
    with np.errstate(over="ignore"):
        z = (kl ^ (kl >> np.uint64(S1))) * np.uint64(C1)
        z = (z ^ (z >> np.uint64(S2))) * np.uint64(C2)
        z = (z ^ (z >> np.uint64(S3))) ^ vl
    if pad:
        z[-1, 8 - pad :] = np.uint64(0)
    lane_acc = np.bitwise_xor.reduce(z, axis=0)
    return int(np.bitwise_xor.reduce(lane_acc))


def verify_mix64_and_simd8(seed: int = 6101) -> Dict[str, Any]:
    for name, s in [("S1", S1), ("S2", S2), ("S3", S3)]:
        if not (1 <= s < 64):
            raise VerifyFailure("mix64_bijection", {"reason": f"invalid shift {name}={s}"})
    for name, c in [("C1", C1), ("C2", C2)]:
        if (c & 1) == 0 or ((c * pow(c, -1, 1 << 64)) & MASK64) != 1:
            raise VerifyFailure("mix64_bijection", {"reason": f"non-invertible multiplier {name}={hex(c)}"})

    u16 = np.arange(1 << 16, dtype=np.uint16)
    with np.errstate(over="ignore"):
        m16 = (u16 ^ (u16 >> np.uint16(7))) * np.uint16((C1 & 0xFFFF) | 1)
        m16 = (m16 ^ (m16 >> np.uint16(9))) * np.uint16((C2 & 0xFFFF) | 1)
        m16 = m16 ^ (m16 >> np.uint16(8))
    if np.unique(m16).size != (1 << 16):
        raise VerifyFailure("mix64_bijection", {"reason": "16-bit analogue failed surjectivity"})

    rng = np.random.default_rng(seed)
    edges = [0, 1, 2, (1 << 63) - 1, 1 << 63, MASK64 - 1, MASK64, 0xAAAAAAAAAAAAAAAA, 0x5555555555555555]
    samples = edges + rng.integers(0, 1 << 64, size=100_000, dtype=np.uint64).tolist()
    for x in samples:
        y = mix64_scalar(x)
        x_back = unmix64_scalar(y)
        if x_back != x or mix64_scalar(unmix64_scalar(x)) != x:
            raise VerifyFailure(
                "mix64_bijection",
                {"reason": "round-trip mismatch", "x": hex(x), "y": hex(y), "x_back": hex(x_back)},
            )

    for length in [0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 129]:
        kb = rng.integers(0, 1 << 64, size=length, dtype=np.uint64)
        vb = rng.integers(0, 1 << 64, size=length, dtype=np.uint64)
        scalar_acc = 0
        for kk, vv in zip(kb.tolist(), vb.tolist()):
            scalar_acc ^= mix64_scalar(kk) ^ vv
        simd_acc = mix64_simd8_xor(kb, vb)
        perm = rng.permutation(length)
        perm_acc = mix64_simd8_xor(kb[perm], vb[perm])
        split = length // 2
        assoc_acc = mix64_simd8_xor(kb[:split], vb[:split]) ^ mix64_simd8_xor(kb[split:], vb[split:])
        if not (scalar_acc == simd_acc == perm_acc == assoc_acc):
            raise VerifyFailure(
                "mix64_simd8_xor",
                {
                    "reason": "scalar/SIMD8/commutativity/associativity mismatch",
                    "length": length,
                    "scalar": hex(scalar_acc),
                    "simd8": hex(simd_acc),
                    "perm": hex(perm_acc),
                    "assoc": hex(assoc_acc),
                },
            )
    return {"checked_64bit_roundtrips": len(samples), "exhaustive_16bit_states": 65536, "tail_lengths_checked": 14}


# ---------------------------------------------------------------------------
# Reference Kernel State Machine (Sparse/Dense Pages + TX + Capabilities)
# ---------------------------------------------------------------------------
@dataclass
class CapEntry:
    page_id: int
    perms: int
    gen: int
    revoked: bool = False


@dataclass
class Page:
    cap: int
    dense: bool = False
    sparse_map: Dict[int, int] = field(default_factory=dict)
    dense_arr: List[Optional[int]] = field(default_factory=list)

    def get(self, k: int) -> Optional[int]:
        return self.dense_arr[k] if self.dense else self.sparse_map.get(k)

    def put(self, k: int, v: int) -> None:
        v &= MASK64
        if self.dense:
            self.dense_arr[k] = v
        else:
            self.sparse_map[k] = v

    def delete(self, k: int) -> None:
        if self.dense:
            self.dense_arr[k] = None
        else:
            self.sparse_map.pop(k, None)

    def promote(self) -> None:
        if not self.dense:
            arr: List[Optional[int]] = [None] * self.cap
            for k, v in self.sparse_map.items():
                arr[k] = v
            self.dense_arr = arr
            self.sparse_map.clear()
            self.dense = True

    def logical_items(self) -> List[Tuple[int, int]]:
        if self.dense:
            return [(k, v) for k, v in enumerate(self.dense_arr) if v is not None]
        return sorted(self.sparse_map.items())


class KernelModel:
    def __init__(self, num_pages: int, page_cap: int) -> None:
        self.num_pages = num_pages
        self.page_cap = page_cap
        self.pages = [Page(page_cap) for _ in range(num_pages)]
        self.caps: Dict[int, CapEntry] = {
            p: CapEntry(page_id=p, perms=CAP_R | CAP_W | CAP_CONSUME, gen=1, revoked=False)
            for p in range(num_pages)
        }
        self.ipc_xor: int = 0
        self.cap_fault_cnt: int = 0
        self._tx_snapshot: Optional[bytes] = None

    def put(self, page_id: int, key: int, val: int) -> None:
        self.pages[page_id].put(key, val)

    def delete(self, page_id: int, key: int) -> None:
        self.pages[page_id].delete(key)

    def get(self, page_id: int, key: int) -> Optional[int]:
        return self.pages[page_id].get(key)

    def promote(self, page_id: int) -> None:
        self.pages[page_id].promote()

    def ipc_read(self, cap_id: int, desc_gen: int, payload: int) -> Optional[int]:
        entry = self.caps.get(cap_id)
        authorized = (
            entry is not None
            and (not entry.revoked)
            and (desc_gen == entry.gen)
            and ((entry.perms & CAP_R) != 0)
        )
        if not authorized:
            self.cap_fault_cnt += 1
            return None
        val = payload & MASK64
        self.ipc_xor ^= mix64_scalar(val)
        return val

    def physical_snapshot(self) -> bytes:
        obj = {
            "pages": [
                {"dense": p.dense, "sparse": sorted(p.sparse_map.items()), "dense_arr": p.dense_arr}
                for p in self.pages
            ],
            "caps": {
                str(cid): [c.page_id, c.perms, c.gen, c.revoked] for cid, c in sorted(self.caps.items())
            },
            "ipc_xor": self.ipc_xor,
            "cap_fault_cnt": self.cap_fault_cnt,
        }
        return json.dumps(obj, sort_keys=True).encode("utf-8")

    def restore_physical(self, snap: bytes) -> None:
        obj = json.loads(snap.decode("utf-8"))
        self.pages = []
        for pd in obj["pages"]:
            p = Page(self.page_cap, dense=pd["dense"])
            p.sparse_map = {int(k): int(v) for k, v in pd["sparse"]}
            p.dense_arr = pd["dense_arr"]
            self.pages.append(p)
        self.caps = {int(cid): CapEntry(*vals) for cid, vals in obj["caps"].items()}
        self.ipc_xor = int(obj["ipc_xor"])
        self.cap_fault_cnt = int(obj["cap_fault_cnt"])

    def tx_begin(self) -> None:
        if self._tx_snapshot is not None:
            raise RuntimeError("nested tx not supported")
        self._tx_snapshot = self.physical_snapshot()

    def tx_commit(self) -> None:
        self._tx_snapshot = None

    def tx_abort(self) -> None:
        if self._tx_snapshot is not None:
            self.restore_physical(self._tx_snapshot)
            self._tx_snapshot = None

    def logical_checkpoint(self) -> bytes:
        obj = {
            "num_pages": self.num_pages,
            "page_cap": self.page_cap,
            "pages": [p.logical_items() for p in self.pages],
            "ipc_xor": self.ipc_xor,
            "cap_fault_cnt": self.cap_fault_cnt,
        }
        return json.dumps(obj, sort_keys=True).encode("utf-8")

    @classmethod
    def recover(cls, ckpt: bytes) -> "KernelModel":
        obj = json.loads(ckpt.decode("utf-8"))
        st = cls(obj["num_pages"], obj["page_cap"])
        for pid, items in enumerate(obj["pages"]):
            for k, v in items:
                st.put(pid, int(k), int(v))
        st.ipc_xor = int(obj["ipc_xor"])
        st.cap_fault_cnt = int(obj["cap_fault_cnt"])
        return st

    def observe(self) -> Dict[str, Any]:
        ckpt = self.logical_checkpoint()
        rec = KernelModel.recover(ckpt)
        return {
            "reads": [[self.get(p, k) for k in range(self.page_cap)] for p in range(self.num_pages)],
            "ipc_xor": self.ipc_xor,
            "cap_fault_cnt": self.cap_fault_cnt,
            "ckpt_sha256": hashlib.sha256(ckpt).hexdigest(),
            "rec_reads": [[rec.get(p, k) for k in range(self.page_cap)] for p in range(self.num_pages)],
            "rec_ipc_xor": rec.ipc_xor,
        }


def _apply_op(st: KernelModel, op: tuple) -> None:
    kind = op[0]
    if kind == "PUT":
        st.put(op[1], op[2], op[3])
    elif kind == "DEL":
        st.delete(op[1], op[2])
    elif kind == "PROMOTE":
        st.promote(op[1])
    elif kind == "IPC":
        st.ipc_read(op[1], op[2], op[3])


# ---------------------------------------------------------------------------
# (b) Transaction Atomicity & Rollback Idempotence
# ---------------------------------------------------------------------------
def verify_tx_atomicity(seed: int = 6102) -> Dict[str, Any]:
    ops_alphabet = [
        ("PUT", 0, 0, 11),
        ("PUT", 0, 1, 22),
        ("DEL", 0, 0),
        ("PROMOTE", 0),
        ("IPC", 0, 1, 0xCAFE),
        ("IPC", 0, 99, 0xDEAD),
    ]
    exhaustive_checked = 0
    for init_dense in (False, True):
        base = KernelModel(num_pages=1, page_cap=2)
        base.put(0, 0, 7)
        if init_dense:
            base.promote(0)
        s0 = base.physical_snapshot()
        for length in (1, 2, 3):
            for seq in itertools.product(ops_alphabet, repeat=length):
                st = copy.deepcopy(base)
                st.tx_begin()
                for op in seq:
                    _apply_op(st, op)
                st.tx_abort()
                after_a1 = st.physical_snapshot()
                st.tx_abort()
                after_a2 = st.physical_snapshot()
                if after_a1 != s0 or after_a2 != s0:
                    raise VerifyFailure(
                        "tx_atomicity",
                        {"reason": "abort did not restore bit-identical pre-TX state", "seq": seq},
                    )
                oracle = copy.deepcopy(base)
                for op in seq:
                    _apply_op(oracle, op)
                st.tx_begin()
                for op in seq:
                    _apply_op(st, op)
                st.tx_commit()
                committed = st.physical_snapshot()
                st.tx_abort()
                if committed != oracle.physical_snapshot() or st.physical_snapshot() != committed:
                    raise VerifyFailure(
                        "tx_atomicity",
                        {"reason": "commit or post-commit abort mismatch", "seq": seq},
                    )
                exhaustive_checked += 1

    rng = random.Random(seed)
    fuzz_trials = 300
    for trial in range(fuzz_trials):
        st = KernelModel(num_pages=4, page_cap=16)
        for _ in range(10):
            st.put(rng.randrange(4), rng.randrange(16), rng.getrandbits(64))
        s0 = st.physical_snapshot()
        seq = []
        for _ in range(rng.randint(1, 32)):
            kind = rng.choice(["PUT", "DEL", "PROMOTE", "IPC"])
            p = rng.randrange(4)
            if kind == "PUT":
                seq.append((kind, p, rng.randrange(16), rng.getrandbits(64)))
            elif kind == "DEL":
                seq.append((kind, p, rng.randrange(16)))
            elif kind == "PROMOTE":
                seq.append((kind, p))
            else:
                seq.append((kind, p, rng.choice([0, 1, 2]), rng.getrandbits(64)))
        st.tx_begin()
        for op in seq:
            _apply_op(st, op)
        st.tx_abort()
        if st.physical_snapshot() != s0:
            raise VerifyFailure("tx_atomicity_fuzz", {"reason": "fuzz abort mismatch", "trial": trial})
    return {"exhaustive_sequences": exhaustive_checked, "fuzz_trials": fuzz_trials}


# ---------------------------------------------------------------------------
# (c) Capability Non-Interference Hyperproperty
# ---------------------------------------------------------------------------
def verify_capability_noninterference(seed: int = 6103) -> Dict[str, Any]:
    exhaustive_states = 0
    for revoked, dgen, tgen, perms, payload, init_xor in itertools.product(
        (False, True), (0, 1, 2), (0, 1, 2), range(8), (0, 0x123456789ABCDEF0, MASK64), (0, 0xA5A5A5A5A5A5A5A5)
    ):
        st1 = KernelModel(num_pages=1, page_cap=2)
        st2 = KernelModel(num_pages=1, page_cap=2)
        st1.caps[0] = CapEntry(page_id=0, perms=perms, gen=tgen, revoked=revoked)
        st2.caps[0] = CapEntry(page_id=0, perms=perms, gen=tgen, revoked=revoked)
        st1.ipc_xor = init_xor
        st2.ipc_xor = init_xor

        r1 = st1.ipc_read(0, dgen, payload)
        r2 = st2.ipc_read(0, dgen, payload ^ 0xF0F0F0F0F0F0F0F0)
        authorized = (not revoked) and (dgen == tgen) and ((perms & CAP_R) != 0)
        if not authorized:
            if r1 is not None or r2 is not None:
                raise VerifyFailure("cap_noninterference", {"reason": "unauthorized read returned payload"})
            if st1.ipc_xor != init_xor or st2.ipc_xor != init_xor or st1.ipc_xor != st2.ipc_xor:
                raise VerifyFailure("cap_noninterference", {"reason": "unauthorized read leaked into ipc_xor"})
            if st1.cap_fault_cnt != 1 or st2.cap_fault_cnt != 1:
                raise VerifyFailure("cap_noninterference", {"reason": "unauthorized read missed cap_fault_cnt"})
        else:
            if r1 != payload or st1.cap_fault_cnt != 0:
                raise VerifyFailure("cap_noninterference", {"reason": "authorized read failed"})
        exhaustive_states += 1

    rng = random.Random(seed)
    fuzz_trials = 20_000
    for _ in range(fuzz_trials):
        st = KernelModel(num_pages=1, page_cap=2)
        revoked = rng.choice([False, True])
        tgen = rng.randint(1, 256)
        dgen = tgen if rng.random() < 0.5 else rng.randint(1, 256)
        perms = rng.randint(0, 7)
        init_xor = rng.getrandbits(64)
        payload = rng.getrandbits(64)
        st.caps[0] = CapEntry(page_id=0, perms=perms, gen=tgen, revoked=revoked)
        st.ipc_xor = init_xor
        res = st.ipc_read(0, dgen, payload)
        authorized = (not revoked) and (dgen == tgen) and ((perms & CAP_R) != 0)
        if not authorized and (res is not None or st.ipc_xor != init_xor or st.cap_fault_cnt != 1):
            raise VerifyFailure("cap_noninterference_fuzz", {"reason": "fuzz violation"})
    return {"exhaustive_states": exhaustive_states, "fuzz_trials": fuzz_trials}


# ---------------------------------------------------------------------------
# (d) Sparse-to-Dense Promotion Bisimulation + Live C Kernel Invariance
# ---------------------------------------------------------------------------
def verify_promotion_bisimulation(seed: int = 6104) -> Dict[str, Any]:
    ops_alphabet = [
        ("PUT", 0, 0, 101),
        ("PUT", 0, 1, 202),
        ("DEL", 0, 0),
        ("IPC", 0, 1, 0xBEEF),
    ]
    exhaustive_pairs = 0
    for length in (1, 2, 3):
        for seq in itertools.product(ops_alphabet, repeat=length):
            ref = KernelModel(num_pages=1, page_cap=2)
            for op in seq:
                _apply_op(ref, op)
            ref_obs = ref.observe()
            for promo_t in range(length + 1):
                st = KernelModel(num_pages=1, page_cap=2)
                for step_i, op in enumerate(seq):
                    if step_i == promo_t:
                        st.promote(0)
                    _apply_op(st, op)
                if promo_t == length:
                    st.promote(0)
                if st.observe() != ref_obs:
                    raise VerifyFailure(
                        "promotion_bisimulation",
                        {"reason": "sparse/dense observable divergence", "seq": seq, "promo_t": promo_t},
                    )
                exhaustive_pairs += 1

    # Live C kernel differential check: promotion threshold & prefetch/bucket-mode invariance
    from experiments.v61.runtime import GnoV61NativeKernel, eval_pf_python_oracle

    k = GnoV61NativeKernel()
    live_checks = 0
    try:
        for regime in (0, 1, 2):
            oracle = eval_pf_python_oracle(n_ops=9_600, regime=regime, seed=3101)
            for pt in (8, 16, 64, 512):
                for mode, pf, ab8 in (
                    ("v61_pf_b4", 0, 0),
                    ("v61_pf_b4", 4, 0),
                    ("v61_pf_b8", 8, 1),
                    ("v61_pf_adapt", 4, 2),
                ):
                    r = k.run_pf_bench(
                        mode=mode,
                        workers=2,
                        n_ops=9_600,
                        regime=regime,
                        seed=3101,
                        config={
                            "promote_thresh": pt,
                            "skew_mult": 8,
                            "load_factor_pct": 80,
                            "probe_step_mode": 2,
                            "prefetch_dist": pf,
                            "adaptive_b8_mode": ab8,
                        },
                    )
                    if (
                        r["read_xor_64"] != oracle["read_xor_64"]
                        or r["ipc_xor_64"] != oracle["ipc_xor_64"]
                        or r["recovered_xor_64"] != oracle["recovered_xor_64"]
                        or r["fault_cnt"] != oracle["fault_cnt"]
                        or r["cap_fault_cnt"] != oracle["cap_fault_cnt"]
                    ):
                        raise VerifyFailure(
                            "live_kernel_invariance",
                            {
                                "reason": "C kernel diverged from Python oracle",
                                "regime": regime,
                                "promote_thresh": pt,
                                "mode": mode,
                                "prefetch_dist": pf,
                                "adaptive_b8_mode": ab8,
                            },
                        )
                    live_checks += 1
    finally:
        k.close()
    return {"exhaustive_promotion_pairs": exhaustive_pairs, "live_c_kernel_checks": live_checks}


def run_all_verifications() -> Dict[str, Any]:
    t0 = time.perf_counter()
    report: Dict[str, Any] = {}
    for name, fn in [
        ("mix64_bijection_and_simd8", verify_mix64_and_simd8),
        ("tx_atomicity_and_rollback", verify_tx_atomicity),
        ("capability_noninterference", verify_capability_noninterference),
        ("promotion_bisimulation_and_live_kernel", verify_promotion_bisimulation),
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
