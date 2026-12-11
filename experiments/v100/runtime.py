"""GPU-Native OS v10.0 (`GNO-V100-PERSISTENT-WAL-CHECKPOINT-OS`):
ctypes Runtime Wrapper, Independent Pure-Python CRC64-ECMA + WAL/Checkpoint
Durability Oracle (`eval_v100_wal_durability_oracle`), Dual-Target CUDA
SM80/SM90 / C++17 Standalone Generator, and ASan/UBSan Verifier.
"""
from __future__ import annotations

import ctypes
import os
import struct
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    rotl64,
    splitmix64,
)
from experiments.v73.dag_compiler import (
    OP_BRIDGE_HASH_TO_REGS,
    OP_BRIDGE_REGS_TO_KV,
    OP_MAT_BASE,
    OP_MAT_END,
    FlatInst,
)
from experiments.v86.runtime import _GnoV86InstC
from experiments.v92.runtime import (
    SIMD_MODE_NAMES,
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
)

V100_MODE_UNLOGGED = 0
V100_MODE_WAL_SYNC_K1 = 1
V100_MODE_WAL_GC_K16 = 2
V100_MODE_WAL_GC_K64_CKPT = 3

V100_MODE_NAMES = {
    V100_MODE_UNLOGGED: "unlogged_v92_baseline",
    V100_MODE_WAL_SYNC_K1: "wal_sync_k1",
    V100_MODE_WAL_GC_K16: "wal_group_commit_k16",
    V100_MODE_WAL_GC_K64_CKPT: "wal_group_commit_k64_ckpt",
}

V100_FAULT_NONE = 0
V100_FAULT_TORN_WRITE = 1
V100_FAULT_BITFLIP_HEADER = 2
V100_FAULT_BITFLIP_PAYLOAD = 3
V100_FAULT_UNCOMMITTED_TAIL = 4

V100_FAULT_NAMES = {
    V100_FAULT_NONE: "none",
    V100_FAULT_TORN_WRITE: "torn_write",
    V100_FAULT_BITFLIP_HEADER: "bitflip_header",
    V100_FAULT_BITFLIP_PAYLOAD: "bitflip_payload",
    V100_FAULT_UNCOMMITTED_TAIL: "uncommitted_tail",
}

V100_WAL_MAGIC = 0x31574E47
V100_WAL_MAGIC_UNCOMMITTED = 0x55574E47
V100_CRC64_ECMA_POLY_REF = 0xC96C5795D7870F42

_HDR_STRUCT = struct.Struct("<IIQQIIQQ")
_HDR_NO_CRC_STRUCT = struct.Struct("<IIQQIIQ")
_REC_STRUCT = struct.Struct("<BBBBIQQQ")

assert _HDR_STRUCT.size == 48
assert _HDR_NO_CRC_STRUCT.size == 40
assert _REC_STRUCT.size == 32


def _build_crc64_table() -> Tuple[int, ...]:
    tbl: List[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            if c & 1:
                c = (c >> 1) ^ V100_CRC64_ECMA_POLY_REF
            else:
                c >>= 1
        tbl.append(c & MASK64)
    return tuple(tbl)


_CRC64_LUT = _build_crc64_table()


def crc64_ecma_py(data: bytes) -> int:
    """Pure-Python CRC64-ECMA-182 (reflected, poly=0xC96C5795D7870F42, init=~0, xorout=~0)."""
    crc = MASK64
    lut = _CRC64_LUT
    for b in data:
        crc = lut[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & MASK64


def _frame_crc64_py(hdr_no_crc: bytes, payload: bytes) -> int:
    crc = MASK64
    lut = _CRC64_LUT
    for b in hdr_no_crc:
        crc = lut[(crc ^ b) & 0xFF] ^ (crc >> 8)
    for b in payload:
        crc = lut[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & MASK64


def _is_mutating_op(oc: int) -> bool:
    return (
        oc in (OP_PUT, OP_ADD, OP_CAS, OP_DEL, OP_IPC_PUSH, OP_BRIDGE_HASH_TO_REGS, OP_BRIDGE_REGS_TO_KV)
        or (OP_MAT_BASE <= oc <= OP_MAT_END)
    )


def _compute_hashes(kv: Dict[int, int], regs: Sequence[int]) -> Tuple[int, int, int]:
    kv_h = 0
    for k, v in kv.items():
        kv_h ^= splitmix64((k ^ rotl64(v & MASK64, 17)) & MASK64)
    reg_h = 0x9E3779B97F4A7C15
    for i, val in enumerate(regs):
        reg_h ^= splitmix64(((i << 32) ^ rotl64(val & MASK64, (i & 31) + 1)) & MASK64)
    final_reg_hash = splitmix64(reg_h & MASK64)
    vm_digest = splitmix64((kv_h ^ rotl64(final_reg_hash, 23)) & MASK64)
    return kv_h, final_reg_hash, vm_digest


def _apply_vm_op(
    kv: Dict[int, int],
    regs: List[int],
    ipc_xor: int,
    reg_dim: int,
    oc: int,
    a: int,
    b: int,
    c: int,
    kc: int,
    vi: int,
    aux: int,
) -> int:
    if oc == OP_PUT:
        kv[kc] = vi & MASK64
    elif oc == OP_ADD:
        kv[kc] = (kv.get(kc, 0) + (vi & MASK64)) & MASK64
    elif oc == OP_CAS:
        if kc in kv and kv[kc] == (aux & MASK64):
            kv[kc] = vi & MASK64
    elif oc == OP_DEL:
        kv.pop(kc, None)
    elif oc == OP_IPC_PUSH:
        term = splitmix64((((c << 16) | ((a & 0xFF) << 8) | (b & 0xFF)) & MASK64)) ^ rotl64(vi & MASK64, 23)
        ipc_xor ^= term
    elif OP_MAT_BASE <= oc <= OP_MAT_END:
        moc = oc - OP_MAT_BASE
        dst = a % reg_dim
        src = b % reg_dim
        coeff = kc & MASK64
        imm = vi & MASK64
        if moc == 0:
            regs[dst] = imm
        elif moc == 1:
            regs[dst] = (regs[dst] + imm) & MASK64
        elif moc == 2:
            regs[dst] = (regs[dst] + coeff * regs[src]) & MASK64
        elif moc == 3:
            regs[dst] = (regs[src] + imm) & MASK64
        elif moc == 4:
            regs[dst] = (coeff * regs[dst] + imm) & MASK64
    elif oc == OP_BRIDGE_HASH_TO_REGS:
        kh = 0
        for k, v in kv.items():
            kh ^= splitmix64((k ^ rotl64(v & MASK64, 17)) & MASK64)
        for i in range(reg_dim):
            regs[i] = splitmix64((kh ^ ((i + 1) * 0x9E3779B97F4A7C15)) & MASK64)
    elif oc == OP_BRIDGE_REGS_TO_KV:
        phase_tag = a & 0xFF
        for i, val in enumerate(regs):
            kv[(1 << 48) | ((phase_tag + 1) << 16) | i] = val & MASK64
    return ipc_xor


def eval_v100_wal_durability_oracle(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    wal_mode: int = V100_MODE_WAL_SYNC_K1,
    group_commit_k: int = 1,
    flush_bytes: int = 1 << 20,
    ckpt_interval_tx: int = 0,
    simulate_crash: bool = True,
    fault_mode: int = V100_FAULT_NONE,
    fault_frame_idx: int = 0,
    fault_byte_offset: int = 0,
    fault_bit_mask: int = 1,
) -> Dict[str, Any]:
    """Independent Pure-Python CRC64-ECMA Binary WAL + Checkpoint + Fault-Injection Oracle."""
    group_commit_k = max(1, int(group_commit_k))
    flush_bytes = max(32, int(flush_bytes))

    kv: Dict[int, int] = {}
    snap_kv: Dict[int, int] = {}
    tx_kv: Optional[Dict[int, int]] = None
    regs = [0] * reg_dim
    ipc_xor = 0
    snap_ipc_xor = 0
    tx_ipc_xor = 0
    tx_commits = 0
    tx_aborts = 0

    wal_buf = bytearray()
    tx_stage: List[Tuple[int, int, int, int, int, int, int]] = []
    gc_stage: List[Tuple[int, int, int, int, int, int, int]] = []
    gc_tx_count = 0
    next_lsn = 1
    committed_lsn = 0
    tx_seq = 0
    epoch = 1
    tx_since_ckpt = 0

    frames_written = 0
    records_logged = 0
    peak_wal_bytes = 0
    checkpoints_taken = 0
    truncations = 0

    ckpt_valid = False
    ckpt_kv: Dict[int, int] = {}
    ckpt_regs = [0] * reg_dim
    ckpt_ipc_xor = 0
    ckpt_lsn = 0

    def _flush_group() -> None:
        nonlocal gc_stage, gc_tx_count, next_lsn, committed_lsn
        nonlocal frames_written, records_logged, peak_wal_bytes
        if wal_mode == V100_MODE_UNLOGGED or not gc_stage:
            return
        n_rec = len(gc_stage)
        payload = bytearray(n_rec * 32)
        for j, (op, a, b, c, key, val, aux) in enumerate(gc_stage):
            _REC_STRUCT.pack_into(payload, j * 32, op & 0xFF, a & 0xFF, b & 0xFF, 0, c & 0xFFFFFFFF, key & MASK64, val & MASK64, aux & MASK64)
        payload_bytes = n_rec * 32
        lsn_start = next_lsn
        lsn_end = next_lsn + n_rec - 1
        hdr_no_crc = _HDR_NO_CRC_STRUCT.pack(
            V100_WAL_MAGIC, n_rec, lsn_start, lsn_end, payload_bytes, epoch, tx_seq
        )
        crc = _frame_crc64_py(hdr_no_crc, payload)
        wal_buf.extend(hdr_no_crc)
        wal_buf.extend(struct.pack("<Q", crc))
        wal_buf.extend(payload)

        next_lsn += n_rec
        committed_lsn = lsn_end
        frames_written += 1
        records_logged += n_rec
        if len(wal_buf) > peak_wal_bytes:
            peak_wal_bytes = len(wal_buf)
        gc_stage = []
        gc_tx_count = 0

    def _take_checkpoint() -> None:
        nonlocal ckpt_valid, ckpt_kv, ckpt_regs, ckpt_ipc_xor, ckpt_lsn
        nonlocal epoch, tx_since_ckpt, checkpoints_taken, truncations
        if wal_mode == V100_MODE_UNLOGGED or tx_kv is not None:
            return
        _flush_group()
        ckpt_kv = dict(kv)
        ckpt_regs = list(regs)
        ckpt_ipc_xor = ipc_xor
        ckpt_lsn = committed_lsn
        ckpt_valid = True
        wal_buf.clear()
        truncations += 1
        epoch += 1
        tx_since_ckpt = 0
        checkpoints_taken += 1

    def _log_op(rec: Tuple[int, int, int, int, int, int, int]) -> None:
        nonlocal gc_tx_count, tx_seq, tx_since_ckpt
        if wal_mode == V100_MODE_UNLOGGED:
            return
        if tx_kv is not None:
            tx_stage.append(rec)
            return
        gc_stage.append(rec)
        gc_tx_count += 1
        tx_seq += 1
        tx_since_ckpt += 1
        if gc_tx_count >= group_commit_k or len(gc_stage) * 32 >= flush_bytes:
            _flush_group()
        if ckpt_interval_tx > 0 and tx_since_ckpt >= ckpt_interval_tx:
            _take_checkpoint()

    for idx, (oc, a, b, c, kc, vi, aux) in enumerate(insts):
        if oc in (OP_PUT, OP_ADD, OP_CAS, OP_DEL):
            ipc_xor = _apply_vm_op(kv, regs, ipc_xor, reg_dim, oc, a, b, c, kc, vi, aux)
            _log_op((oc, a, b, c, kc, vi, aux))
        elif oc == OP_GET:
            _ = kv.get(kc, 0)
        elif oc == OP_IPC_PUSH:
            ipc_xor = _apply_vm_op(kv, regs, ipc_xor, reg_dim, oc, a, b, idx, kc, vi, aux)
            _log_op((oc, a, b, idx, kc, vi, aux))
        elif OP_MAT_BASE <= oc <= OP_MAT_END:
            ipc_xor = _apply_vm_op(kv, regs, ipc_xor, reg_dim, oc, a, b, c, kc, vi, aux)
            _log_op((oc, a, b, c, kc, vi, aux))
        elif oc == OP_TX_BEGIN:
            if tx_kv is None:
                tx_kv = dict(kv)
                tx_ipc_xor = ipc_xor
        elif oc == OP_TX_COMMIT:
            if tx_kv is not None:
                tx_kv = None
                tx_commits += 1
                if wal_mode != V100_MODE_UNLOGGED:
                    tx_seq += 1
                    tx_since_ckpt += 1
                    if tx_stage:
                        gc_stage.extend(tx_stage)
                        tx_stage = []
                        gc_tx_count += 1
                        if gc_tx_count >= group_commit_k or len(gc_stage) * 32 >= flush_bytes:
                            _flush_group()
                    if ckpt_interval_tx > 0 and tx_since_ckpt >= ckpt_interval_tx:
                        _take_checkpoint()
        elif oc == OP_TX_ABORT:
            if tx_kv is not None:
                kv = tx_kv
                ipc_xor = tx_ipc_xor
                tx_kv = None
                tx_aborts += 1
                tx_stage = []
        elif oc == OP_SNAPSHOT:
            if tx_kv is not None:
                kv = tx_kv
                ipc_xor = tx_ipc_xor
                tx_kv = None
                tx_aborts += 1
                tx_stage = []
            snap_kv = dict(kv)
            snap_ipc_xor = ipc_xor
            _take_checkpoint()
        elif oc == OP_CRASH_RECOVER:
            tx_kv = None
            tx_stage = []
            kv = dict(snap_kv)
            ipc_xor = snap_ipc_xor
        elif oc in (OP_BRIDGE_HASH_TO_REGS, OP_BRIDGE_REGS_TO_KV):
            ipc_xor = _apply_vm_op(kv, regs, ipc_xor, reg_dim, oc, a, b, c, kc, vi, aux)
            _log_op((oc, a, b, c, kc, vi, aux))

    _flush_group()
    live_kv_hash, live_reg_hash, live_vm_digest = _compute_hashes(kv, regs)

    fault_injected = 0
    corruption_detected = 0
    frames_recovered = 0
    records_replayed = 0
    ckpt_kv_restored = 0
    last_valid_lsn = 0
    wal_bytes_at_crash = len(wal_buf)

    if simulate_crash and wal_mode != V100_MODE_UNLOGGED:
        # Inject fault identically to C++
        if fault_mode == V100_FAULT_UNCOMMITTED_TAIL:
            hdr_no_crc = _HDR_NO_CRC_STRUCT.pack(
                V100_WAL_MAGIC_UNCOMMITTED, 1, next_lsn, next_lsn, 32, epoch, tx_seq + 1
            )
            dummy = _REC_STRUCT.pack(OP_PUT, 0, 0, 0, 0, 0xDEADBEEF, 0xBAD0C0DE, 0)
            crc = _frame_crc64_py(hdr_no_crc, dummy)
            wal_buf.extend(hdr_no_crc)
            wal_buf.extend(struct.pack("<Q", crc))
            wal_buf.extend(dummy)
            fault_injected = 1
        elif fault_mode in (V100_FAULT_TORN_WRITE, V100_FAULT_BITFLIP_HEADER, V100_FAULT_BITFLIP_PAYLOAD):
            pos = 0
            n_frames = 0
            target_off = 0
            target_total = 0
            target_payload = 0
            found_exact = False
            while pos + 48 <= len(wal_buf):
                magic, _nrec, _ls, _le, pbytes, _ep, _tid, _crc = _HDR_STRUCT.unpack_from(wal_buf, pos)
                flen = 48 + pbytes
                if magic != V100_WAL_MAGIC or pos + flen > len(wal_buf):
                    break
                if not found_exact:
                    target_off = pos
                    target_total = flen
                    target_payload = pbytes
                    if n_frames == fault_frame_idx:
                        found_exact = True
                n_frames += 1
                pos += flen
            if n_frames > 0 and target_total > 1:
                mask = (fault_bit_mask & 0xFF) or 0x01
                if fault_mode == V100_FAULT_TORN_WRITE:
                    cut = target_off + 1 + (fault_byte_offset % (target_total - 1))
                    del wal_buf[cut:]
                    fault_injected = 1
                elif fault_mode == V100_FAULT_BITFLIP_HEADER:
                    bpos = target_off + (fault_byte_offset % 48)
                    wal_buf[bpos] ^= mask
                    fault_injected = 1
                elif fault_mode == V100_FAULT_BITFLIP_PAYLOAD:
                    if target_payload == 0:
                        bpos = target_off + (fault_byte_offset % 48)
                    else:
                        bpos = target_off + 48 + (fault_byte_offset % target_payload)
                    wal_buf[bpos] ^= mask
                    fault_injected = 1

        wal_bytes_at_crash = len(wal_buf)

        # Wiped-RAM ARIES redo recovery
        rec_kv: Dict[int, int] = dict(ckpt_kv) if ckpt_valid else {}
        rec_regs = list(ckpt_regs) if ckpt_valid else [0] * reg_dim
        rec_ipc_xor = ckpt_ipc_xor if ckpt_valid else 0
        min_lsn = ckpt_lsn if ckpt_valid else 0
        if ckpt_valid:
            ckpt_kv_restored = len(ckpt_kv)
            last_valid_lsn = ckpt_lsn

        pos = 0
        wlen = len(wal_buf)
        while pos < wlen:
            if wlen - pos < 48:
                corruption_detected = 1
                break
            magic, n_rec, lsn_start, lsn_end, pbytes, _ep, _tid, stored_crc = _HDR_STRUCT.unpack_from(wal_buf, pos)
            if magic != V100_WAL_MAGIC:
                corruption_detected = 1
                break
            if n_rec * 32 != pbytes:
                corruption_detected = 1
                break
            flen = 48 + pbytes
            if flen > wlen - pos:
                corruption_detected = 1
                break
            calc_crc = _frame_crc64_py(bytes(wal_buf[pos : pos + 40]), bytes(wal_buf[pos + 48 : pos + flen]))
            if calc_crc != stored_crc:
                corruption_detected = 1
                break
            for j in range(n_rec):
                lsn = lsn_start + j
                if lsn <= min_lsn:
                    continue
                op, a, b, _fl, c, key, val, aux = _REC_STRUCT.unpack_from(wal_buf, pos + 48 + j * 32)
                rec_ipc_xor = _apply_vm_op(rec_kv, rec_regs, rec_ipc_xor, reg_dim, op, a, b, c, key, val, aux)
                records_replayed += 1
            frames_recovered += 1
            last_valid_lsn = lsn_end
            pos += flen

        rec_kv_hash, rec_reg_hash, rec_vm_digest = _compute_hashes(rec_kv, rec_regs)
    else:
        rec_kv_hash, rec_reg_hash, rec_vm_digest = live_kv_hash, live_reg_hash, live_vm_digest
        rec_ipc_xor = ipc_xor

    return {
        "live_kv_hash": live_kv_hash,
        "live_reg_hash": live_reg_hash,
        "live_vm_digest": live_vm_digest,
        "live_ipc_xor": ipc_xor,
        "tx_commits": tx_commits,
        "tx_aborts": tx_aborts,
        "rec_kv_hash": rec_kv_hash,
        "rec_reg_hash": rec_reg_hash,
        "rec_vm_digest": rec_vm_digest,
        "rec_ipc_xor": rec_ipc_xor,
        "fault_injected": fault_injected,
        "corruption_detected": corruption_detected,
        "frames_written": frames_written,
        "records_logged": records_logged,
        "frames_recovered": frames_recovered,
        "records_replayed": records_replayed,
        "ckpt_kv_restored": ckpt_kv_restored,
        "last_valid_lsn": last_valid_lsn,
        "wal_bytes_at_crash": wal_bytes_at_crash,
        "peak_wal_bytes": peak_wal_bytes,
        "checkpoints_taken": checkpoints_taken,
        "truncations": truncations,
    }


class _GnoV100RunResultC(ctypes.Structure):
    _fields_ = [
        ("live_kv_hash", ctypes.c_uint64),
        ("live_reg_hash", ctypes.c_uint64),
        ("live_vm_digest", ctypes.c_uint64),
        ("live_ipc_xor", ctypes.c_uint64),
        ("tx_commits", ctypes.c_uint32),
        ("tx_aborts", ctypes.c_uint32),
        ("rec_kv_hash", ctypes.c_uint64),
        ("rec_reg_hash", ctypes.c_uint64),
        ("rec_vm_digest", ctypes.c_uint64),
        ("rec_ipc_xor", ctypes.c_uint64),
        ("wal_mode", ctypes.c_uint32),
        ("group_commit_k", ctypes.c_uint32),
        ("ckpt_interval_tx", ctypes.c_uint32),
        ("simd_mode_used", ctypes.c_uint32),
        ("heap_allocs_during_exec", ctypes.c_uint32),
        ("dropped_inserts", ctypes.c_uint32),
        ("fault_injected", ctypes.c_uint32),
        ("corruption_detected", ctypes.c_uint32),
        ("torn_frames_detected", ctypes.c_uint32),
        ("crc_or_magic_errors", ctypes.c_uint32),
        ("uncommitted_tails_detected", ctypes.c_uint32),
        ("pad0", ctypes.c_uint32),
        ("frames_written", ctypes.c_uint64),
        ("records_logged", ctypes.c_uint64),
        ("total_wal_bytes_written", ctypes.c_uint64),
        ("peak_wal_bytes", ctypes.c_uint64),
        ("wal_bytes_at_crash", ctypes.c_uint64),
        ("fence_count", ctypes.c_uint64),
        ("truncations", ctypes.c_uint64),
        ("bytes_truncated", ctypes.c_uint64),
        ("checkpoints_taken", ctypes.c_uint64),
        ("ckpt_kv_restored", ctypes.c_uint64),
        ("frames_recovered", ctypes.c_uint64),
        ("records_replayed", ctypes.c_uint64),
        ("last_valid_lsn", ctypes.c_uint64),
        ("wal_overflows", ctypes.c_uint64),
        ("exec_p50_us", ctypes.c_double),
        ("exec_p95_us", ctypes.c_double),
        ("exec_p99_us", ctypes.c_double),
        ("recovery_p50_us", ctypes.c_double),
        ("recovery_p95_us", ctypes.c_double),
        ("throughput_mops", ctypes.c_double),
        ("tx_commit_latency_us", ctypes.c_double),
        ("simd_backend_name", ctypes.c_char * 16),
    ]


_LIB_CACHE: Optional[ctypes.CDLL] = None


def _load_v100_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    exp_dir = os.path.dirname(os.path.abspath(__file__))
    src_cpp = os.path.join(exp_dir, "gno_v100_bridge.cpp")
    hdr_cuh = os.path.join(exp_dir, "gno_v100_wal_checkpoint_os.cuh")
    so_path = os.path.join(exp_dir, "libgno_v100.so")

    need_build = not os.path.exists(so_path)
    if not need_build:
        so_m = os.path.getmtime(so_path)
        if os.path.getmtime(src_cpp) > so_m or os.path.getmtime(hdr_cuh) > so_m:
            need_build = True

    if need_build:
        cmd = [
            "g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread",
            "-Wall", "-Wextra", "-Werror",
            src_cpp, "-o", so_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile libgno_v100.so:\n{res.stderr}")

    lib = ctypes.CDLL(so_path)
    lib.gno_v100_test_wal_primitives.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.gno_v100_test_wal_primitives.restype = ctypes.c_uint32

    lib.gno_v100_run_benchmark.argtypes = [
        ctypes.POINTER(_GnoV86InstC),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV100RunResultC),
    ]
    lib.gno_v100_run_benchmark.restype = ctypes.c_int

    _LIB_CACHE = lib
    return lib


def test_v100_wal_primitives() -> Dict[str, Any]:
    lib = _load_v100_lib()
    passed = ctypes.c_uint32(0)
    rc = lib.gno_v100_test_wal_primitives(ctypes.byref(passed))
    return {"pass": bool(rc == 0 and passed.value == 1), "rc": int(rc)}


def run_v100_wal_bench(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 8,
    init_total_cap: int = 65536,
    max_total_cap: int = 262144,
    wal_mode: int = V100_MODE_WAL_SYNC_K1,
    group_commit_k: int = 1,
    flush_bytes: int = 1 << 20,
    ckpt_interval_tx: int = 0,
    commit_fence_cycles: int = 0,
    simd_mode: int = SIMD_MODE_SSE2_128,
    simulate_crash: bool = True,
    fault_mode: int = V100_FAULT_NONE,
    fault_frame_idx: int = 0,
    fault_byte_offset: int = 0,
    fault_bit_mask: int = 1,
    n_exec_trials: int = 5,
) -> Dict[str, Any]:
    lib = _load_v100_lib()
    n_ops = len(insts)
    arr = (_GnoV86InstC * max(1, n_ops))()
    for i, (oc, a, b, c, kc, vi, aux) in enumerate(insts):
        arr[i].op = oc & 0xFF
        arr[i].a = a & 0xFF
        arr[i].b = b & 0xFF
        arr[i].c = c & 0xFF
        arr[i].key_or_coeff = kc & MASK64
        arr[i].val_or_imm = vi & MASK64
        arr[i].aux = aux & MASK64

    res = _GnoV100RunResultC()
    rc = lib.gno_v100_run_benchmark(
        arr,
        n_ops,
        reg_dim,
        n_shards,
        init_total_cap,
        max_total_cap,
        wal_mode,
        group_commit_k,
        flush_bytes,
        ckpt_interval_tx,
        commit_fence_cycles,
        simd_mode,
        1 if simulate_crash else 0,
        fault_mode,
        fault_frame_idx,
        fault_byte_offset,
        fault_bit_mask,
        n_exec_trials,
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v100_run_benchmark failed with rc={rc}")

    return {
        "live_kv_hash": int(res.live_kv_hash),
        "live_reg_hash": int(res.live_reg_hash),
        "live_vm_digest": int(res.live_vm_digest),
        "live_ipc_xor": int(res.live_ipc_xor),
        "tx_commits": int(res.tx_commits),
        "tx_aborts": int(res.tx_aborts),
        "rec_kv_hash": int(res.rec_kv_hash),
        "rec_reg_hash": int(res.rec_reg_hash),
        "rec_vm_digest": int(res.rec_vm_digest),
        "rec_ipc_xor": int(res.rec_ipc_xor),
        "wal_mode": int(res.wal_mode),
        "wal_mode_name": V100_MODE_NAMES.get(int(res.wal_mode), "unknown"),
        "group_commit_k": int(res.group_commit_k),
        "ckpt_interval_tx": int(res.ckpt_interval_tx),
        "simd_mode_used": int(res.simd_mode_used),
        "simd_mode_name": SIMD_MODE_NAMES.get(int(res.simd_mode_used), "unknown"),
        "simd_backend_name": res.simd_backend_name.decode("ascii", errors="replace"),
        "heap_allocs_during_exec": int(res.heap_allocs_during_exec),
        "dropped_inserts": int(res.dropped_inserts),
        "fault_injected": int(res.fault_injected),
        "corruption_detected": int(res.corruption_detected),
        "torn_frames_detected": int(res.torn_frames_detected),
        "crc_or_magic_errors": int(res.crc_or_magic_errors),
        "uncommitted_tails_detected": int(res.uncommitted_tails_detected),
        "frames_written": int(res.frames_written),
        "records_logged": int(res.records_logged),
        "total_wal_bytes_written": int(res.total_wal_bytes_written),
        "peak_wal_bytes": int(res.peak_wal_bytes),
        "wal_bytes_at_crash": int(res.wal_bytes_at_crash),
        "fence_count": int(res.fence_count),
        "truncations": int(res.truncations),
        "bytes_truncated": int(res.bytes_truncated),
        "checkpoints_taken": int(res.checkpoints_taken),
        "ckpt_kv_restored": int(res.ckpt_kv_restored),
        "frames_recovered": int(res.frames_recovered),
        "records_replayed": int(res.records_replayed),
        "last_valid_lsn": int(res.last_valid_lsn),
        "wal_overflows": int(res.wal_overflows),
        "exec_p50_us": float(res.exec_p50_us),
        "exec_p95_us": float(res.exec_p95_us),
        "exec_p99_us": float(res.exec_p99_us),
        "recovery_p50_us": float(res.recovery_p50_us),
        "recovery_p95_us": float(res.recovery_p95_us),
        "throughput_mops": float(res.throughput_mops),
        "tx_commit_latency_us": float(res.tx_commit_latency_us),
    }


def emit_v100_standalone_cu_source(
    all_ops: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 4,
    init_sc: int = 1024,
    max_sc: int = 2048,
) -> str:
    rows = []
    for oc, a, b, c, kc, vi, aux in all_ops:
        rows.append(
            f"    {{{oc}u, {a}u, {b}u, {c}u, {kc & MASK64}ULL, {vi & MASK64}ULL, {aux & MASK64}ULL}}"
        )
    ops_init = ",\n".join(rows) if rows else "    {0u, 0u, 0u, 0u, 0ULL, 0ULL, 0ULL}"

    return f"""// Auto-generated GPU-Native OS v10.0 (`GNO-V100-PERSISTENT-WAL-CHECKPOINT-OS`)
// Dual-target CUDA SM80/SM90 & Host C++17 verifier
#include "gno_v100_wal_checkpoint_os.cuh"
#include <cstdio>
#include <cstring>
#include <vector>

static const GnoV86Inst G_IN_OPS[{max(1, len(all_ops))}] = {{
{ops_init}
}};

static void reset_st(
    GnoV86GlobalState *st,
    uint32_t n_shards,
    uint32_t reg_dim,
    uint32_t init_sc,
    uint32_t max_sc,
    size_t ctrl_stride,
    uint32_t undo_cap,
    uint8_t *ctrl_buf,
    GnoV86KvPair *pairs_buf,
    GnoV86Undo *undo_buf
) {{
    memset(st, 0, sizeof(GnoV86GlobalState));
    st->n_shards = n_shards;
    st->reg_dim = reg_dim;
    for (uint32_t s = 0u; s < n_shards; s++) {{
        uint8_t *c0 = ctrl_buf + static_cast<size_t>(s * 2u) * ctrl_stride;
        uint8_t *c1 = ctrl_buf + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
        memset(c0, 0, static_cast<size_t>(init_sc) + 16u);
        memset(c1, 0, static_cast<size_t>(init_sc) + 16u);
        st->shards[s].buf_ctrl[0] = c0;
        st->shards[s].buf_ctrl[1] = c1;
        st->shards[s].buf_pairs[0] = pairs_buf + static_cast<size_t>(s * 2u) * max_sc;
        st->shards[s].buf_pairs[1] = pairs_buf + static_cast<size_t>(s * 2u + 1u) * max_sc;
        st->shards[s].cap = init_sc;
        st->shards[s].mask = init_sc - 1u;
        st->shards[s].min_cap = init_sc;
        st->shards[s].max_cap = max_sc;
        st->shards[s].peak_cap = init_sc;
        st->shards[s].undo = undo_buf + static_cast<size_t>(s) * undo_cap;
        st->shards[s].undo_cap = undo_cap;
    }}
}}

template <uint32_t SIMD_MODE>
static int verify_mode(
    uint32_t wal_mode,
    uint32_t gc_k,
    uint32_t ckpt_int,
    const GnoV87ShardMap &smap,
    uint32_t n_ops,
    uint32_t n_shards,
    uint32_t reg_dim,
    uint32_t init_sc,
    uint32_t max_sc,
    uint64_t *digest_out,
    uint64_t *rec_digest_out,
    uint64_t *replayed_out
) {{
    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = n_ops + reg_dim + 256u;
    std::vector<uint8_t> ctrl0(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs0(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV86Undo> undo0(static_cast<size_t>(n_shards) * undo_cap);
    std::vector<uint8_t> ctrl1(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs1(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV86Undo> undo1(static_cast<size_t>(n_shards) * 16u);

    std::vector<uint8_t> wal_buf(static_cast<size_t>(n_ops) * 80u + 65536u, 0u);
    std::vector<GnoV100WalRecord> tx_stage(n_ops + 256u);
    std::vector<GnoV100WalRecord> gc_stage(n_ops + 256u);
    std::vector<GnoV86KvPair> ckpt_kv(static_cast<size_t>(n_shards) * max_sc);

    GnoV86GlobalState st{{}};
    reset_st(&st, n_shards, reg_dim, init_sc, max_sc, ctrl_stride, undo_cap, ctrl0.data(), pairs0.data(), undo0.data());

    GnoV100WalArena wal{{}};
    wal.buf = wal_buf.data();
    wal.buf_cap = wal_buf.size();
    wal.tx_stage = tx_stage.data();
    wal.tx_stage_cap = static_cast<uint32_t>(tx_stage.size());
    wal.gc_stage = gc_stage.data();
    wal.gc_stage_cap = static_cast<uint32_t>(gc_stage.size());
    gno_v100_wal_reset(&wal, wal_mode, gc_k, 1u << 20, ckpt_int, 0u);

    GnoV100CheckpointArena ckpt{{}};
    ckpt.kv_entries = ckpt_kv.data();
    ckpt.kv_cap = static_cast<uint32_t>(ckpt_kv.size());
    gno_v100_ckpt_reset(&ckpt, reg_dim);

    const uint8_t *v2s = smap.vbucket_to_shard;
    for (uint32_t i = 0u; i < n_ops; i++) {{
        const GnoV86Inst &ins = G_IN_OPS[i];
        const uint8_t oc = ins.op;
        if (oc <= GNO_V86_OP_DEL) {{
            const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            gno_v92_shard_op_simd<80u, 12u, true, SIMD_MODE>(&st.shards[s], ins, h);
            gno_v100_wal_log_op(&wal, &ckpt, &st, ins, i);
        }} else if (oc == GNO_V86_OP_IPC_PUSH) {{
            GnoV86Inst ipc_ins = ins;
            ipc_ins.c = i;
            gno_v87_exec_seq_slice(&ipc_ins, 1u, &st);
            gno_v100_wal_log_op(&wal, &ckpt, &st, ins, i);
        }} else if (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END) {{
            gno_v87_exec_seq_slice(&ins, 1u, &st);
            gno_v100_wal_log_op(&wal, &ckpt, &st, ins, i);
        }} else if (oc == GNO_V86_OP_TX_BEGIN) {{
            gno_v87_exec_barrier<80u, 12u, true>(ins, &smap, &st);
        }} else if (oc == GNO_V86_OP_TX_COMMIT) {{
            const bool was = (st.in_tx != 0u);
            gno_v87_exec_barrier<80u, 12u, true>(ins, &smap, &st);
            if (was) gno_v100_wal_on_tx_commit(&wal, &ckpt, &st);
        }} else if (oc == GNO_V86_OP_TX_ABORT) {{
            const bool was = (st.in_tx != 0u);
            gno_v87_exec_barrier<80u, 12u, true>(ins, &smap, &st);
            if (was) gno_v100_wal_on_tx_abort(&wal);
        }} else if (oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {{
            gno_v87_exec_barrier<80u, 12u, true>(ins, &smap, &st);
            gno_v100_wal_log_op(&wal, &ckpt, &st, ins, i);
        }}
    }}
    gno_v100_wal_flush_group(&wal);
    gno_v87_finalize_digest(&st);

    GnoV86GlobalState st_rec{{}};
    reset_st(&st_rec, n_shards, reg_dim, init_sc, max_sc, ctrl_stride, 16u, ctrl1.data(), pairs1.data(), undo1.data());
    GnoV100RecoveryStats rstat{{}};
    gno_v100_wal_recover_and_replay<SIMD_MODE>(&wal, &ckpt, &smap, &st_rec, &rstat);

    if (wal.wal_overflows != 0ULL || rstat.corruption_detected != 0u) return 1;
    if (st_rec.final_vm_digest != st.final_vm_digest || st_rec.final_kv_hash != st.final_kv_hash) return 2;

    /* Also test fault injection (silent bitflip) on a copy of the WAL */
    if (wal.write_pos > sizeof(GnoV100WalFrameHeader)) {{
        wal.buf[sizeof(GnoV100WalFrameHeader)] ^= 0x80u;
        GnoV86GlobalState st_bad{{}};
        reset_st(&st_bad, n_shards, reg_dim, init_sc, max_sc, ctrl_stride, 16u, ctrl1.data(), pairs1.data(), undo1.data());
        GnoV100RecoveryStats bstat{{}};
        gno_v100_wal_recover_and_replay<SIMD_MODE>(&wal, &ckpt, &smap, &st_bad, &bstat);
        if (bstat.corruption_detected != 1u) return 3;
    }}

    *digest_out = st.final_vm_digest;
    *rec_digest_out = st_rec.final_vm_digest;
    *replayed_out = rstat.records_replayed;
    return 0;
}}

int main() {{
    const uint8_t tv[9] = {{'1', '2', '3', '4', '5', '6', '7', '8', '9'}};
    if (gno_v100_crc64_ecma(tv, 9u) != 0x995DC9BBDF1939FAULL) {{
        fprintf(stderr, "CRC64-ECMA test vector mismatch!\\n");
        return 1;
    }}

    const uint32_t n_ops = {len(all_ops)}u;
    const uint32_t n_shards = {n_shards}u;
    const uint32_t reg_dim = {reg_dim}u;
    const uint32_t init_sc = {init_sc}u;
    const uint32_t max_sc = {max_sc}u;

    GnoV90ProbeFeatures feat{{}};
    GnoV87ShardMap smap{{}};
    gno_v90_probe_and_build_map(G_IN_OPS, n_ops, n_shards, GNO_V87_REMAP_LPT64, &feat, &smap);

    uint64_t d1 = 0, r1 = 0, rep1 = 0;
    uint64_t d2 = 0, r2 = 0, rep2 = 0;
    uint64_t d3 = 0, r3 = 0, rep3 = 0;
    if (verify_mode<GNO_V92_SIMD_SCALAR>(GNO_V100_MODE_WAL_SYNC_K1, 1u, 0u, smap, n_ops, n_shards, reg_dim, init_sc, max_sc, &d1, &r1, &rep1) != 0) return 2;
    if (verify_mode<GNO_V92_SIMD_SWAR64>(GNO_V100_MODE_WAL_GC_K16, 16u, 0u, smap, n_ops, n_shards, reg_dim, init_sc, max_sc, &d2, &r2, &rep2) != 0) return 3;
    if (verify_mode<GNO_V92_SIMD_NATIVE>(GNO_V100_MODE_WAL_GC_K64_CKPT, 8u, 4u, smap, n_ops, n_shards, reg_dim, init_sc, max_sc, &d3, &r3, &rep3) != 0) return 4;

    if (d1 != d2 || d1 != d3 || r1 != r2 || r1 != r3) {{
        fprintf(stderr, "DIGEST MISMATCH across WAL modes!\\n");
        return 5;
    }}

    printf("HOST_V100 digest=%llu rec_digest=%llu rep_full=%llu rep_ckpt=%llu crc64_tv=PASS backend=%s\\n",
           static_cast<unsigned long long>(d3),
           static_cast<unsigned long long>(r3),
           static_cast<unsigned long long>(rep1),
           static_cast<unsigned long long>(rep3),
#if defined(__SSE2__)
           "SSE2_128"
#else
           "SWAR64"
#endif
    );
    return 0;
}}
"""


def emit_standalone_cu(out_path: str) -> None:
    """Emits a standalone dual-target verifier exercising WAL, group commit, checkpoint, and fault detection."""
    ops: List[FlatInst] = []
    for tx in range(16):
        ops.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
        for j in range(16):
            k = 100 + ((tx * 11 + j) % 128)
            ops.append((OP_PUT if j % 3 != 2 else OP_ADD, 0, 0, 0, k, (tx + 1) * 100 + j, 0))
        if tx % 4 == 3:
            ops.append((OP_TX_ABORT, 0, 0, 0, 0, 0, 0))
        else:
            ops.append((OP_TX_COMMIT, 0, 0, 0, 0, 0, 0))
    src = emit_v100_standalone_cu_source(ops, reg_dim=16, n_shards=4)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(src)


def run_v100_asan_ubsan_check(
    all_ops: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 4,
) -> Dict[str, Any]:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    src = emit_v100_standalone_cu_source(all_ops, reg_dim=reg_dim, n_shards=n_shards)
    with tempfile.TemporaryDirectory() as td:
        cpp_path = os.path.join(td, "v100_asan.cpp")
        bin_path = os.path.join(td, "v100_asan_bin")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(src)
        cc = subprocess.run(
            [
                "g++", "-std=c++17", "-O1", "-g", "-pthread",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                "-Wall", "-Wextra", "-Werror",
                f"-I{exp_dir}", cpp_path, "-o", bin_path,
            ],
            capture_output=True, text=True, check=False,
        )
        if cc.returncode != 0:
            return {"pass": False, "stage": "compile", "stderr": cc.stderr}
        run = subprocess.run([bin_path], capture_output=True, text=True, check=False)
        return {
            "pass": run.returncode == 0 and "HOST_V100" in run.stdout,
            "stage": "run",
            "stdout": run.stdout.strip(),
            "stderr": run.stderr.strip(),
        }
