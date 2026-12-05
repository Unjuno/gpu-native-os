"""GNO-FSIMG v1: Persistent Disk Image Serialization & Cold-Boot Loader for GNO-VFS.

Provides:
  - `save_raw_image` / `load_raw_image`: Baseline full-state dump (145,568 B + 32 B SHA-256).
  - `save_sparse_image` / `load_sparse_image`: Bitmask-compacted sparse image serializing ONLY
    allocated inodes and allocated 256B blocks, with SHA-256 integrity verification on boot.
  - Works identically on `GnoV30NativeKernel` (C11 flat struct) and `V30ReferenceOS` (Python oracle).
"""
import ctypes
import hashlib
import struct

from experiments.v30.runtime import (
    GNO_BLOCK_SIZE,
    GNO_DIRECT_BLOCKS,
    GNO_MAX_BLOCKS,
    GNO_MAX_INODES,
    GNO_NAME_MAX,
    GnoV30NativeKernel,
    _CInode,
)

MAGIC_RAW    = b'GNOR'
MAGIC_SPARSE = b'GNOI'
HEADER_FMT   = '<4sIIIIII'
HEADER_SIZE  = struct.calcsize(HEADER_FMT)
INODE_FMT    = f'<HBBHII{GNO_DIRECT_BLOCKS}H{GNO_NAME_MAX}s'
INODE_SIZE   = struct.calcsize(INODE_FMT)


def save_raw_image(kernel: GnoV30NativeKernel) -> bytes:
    """Baseline full raw dump of GnoVfsState + SHA-256 trailer."""
    raw_struct = ctypes.string_at(ctypes.byref(kernel.vfs), ctypes.sizeof(kernel.vfs))
    hdr = struct.pack(HEADER_FMT, MAGIC_RAW, 1, kernel.vfs.epoch, kernel.vfs.cwd_inode,
                      GNO_MAX_INODES, GNO_MAX_BLOCKS, 0)
    body = hdr + raw_struct
    digest = hashlib.sha256(body).digest()
    return body + digest


def load_raw_image(kernel: GnoV30NativeKernel, blob: bytes) -> None:
    """Restore raw full-state dump with SHA-256 integrity verification."""
    if len(blob) < HEADER_SIZE + 32:
        raise ValueError('Truncated GNO raw image')
    body, digest = blob[:-32], blob[-32:]
    if hashlib.sha256(body).digest() != digest:
        raise ValueError('Corrupted GNO raw image: SHA-256 mismatch')
    magic, ver, epoch, cwd, ni, nb, flags = struct.unpack(HEADER_FMT, body[:HEADER_SIZE])
    if magic != MAGIC_RAW or ver != 1:
        raise ValueError(f'Invalid GNO raw magic/version: {magic!r} v{ver}')
    payload = body[HEADER_SIZE:]
    if len(payload) != ctypes.sizeof(kernel.vfs):
        raise ValueError('Raw image struct size mismatch')
    ctypes.memmove(ctypes.byref(kernel.vfs), payload, len(payload))
    kernel.wal_commit_sparse()


def save_sparse_image(kernel: GnoV30NativeKernel) -> bytes:
    """Bitmask-compacted sparse image: serializes ONLY allocated inodes & allocated 256B blocks."""
    vfs = kernel.vfs
    active_inodes = []
    for i in range(GNO_MAX_INODES):
        if (vfs.inode_alloc_mask[i >> 6] >> (i & 63)) & 1:
            ino = vfs.inodes[i]
            blks = tuple(int(ino.blocks[s]) for s in range(GNO_DIRECT_BLOCKS))
            name_b = bytes(ino.name).ljust(GNO_NAME_MAX, b'\x00')[:GNO_NAME_MAX]
            active_inodes.append(struct.pack(
                INODE_FMT, i, ino.type, ino.flags, ino.parent_id, ino.size, ino.mtime_epoch, *blks, name_b))

    active_blocks = []
    for b in range(GNO_MAX_BLOCKS):
        if (vfs.block_alloc_mask[b >> 6] >> (b & 63)) & 1:
            active_blocks.append(struct.pack('<H', b) + bytes(vfs.blocks[b]))

    hdr = struct.pack(HEADER_FMT, MAGIC_SPARSE, 1, vfs.epoch, vfs.cwd_inode,
                      len(active_inodes), len(active_blocks), 1)
    body = b''.join([hdr] + active_inodes + active_blocks)
    digest = hashlib.sha256(body).digest()
    return body + digest


def load_sparse_image(kernel: GnoV30NativeKernel, blob: bytes) -> dict:
    """Cold-boot GnoVfsState from a sparse `GNOI` disk image with SHA-256 verification."""
    if len(blob) < HEADER_SIZE + 32:
        raise ValueError('Truncated GNOI sparse image')
    body, digest = blob[:-32], blob[-32:]
    if hashlib.sha256(body).digest() != digest:
        raise ValueError('Corrupted GNOI sparse image: SHA-256 mismatch')
    magic, ver, epoch, cwd, n_inodes, n_blocks, flags = struct.unpack(HEADER_FMT, body[:HEADER_SIZE])
    if magic != MAGIC_SPARSE or ver != 1:
        raise ValueError(f'Invalid GNOI magic/version: {magic!r} v{ver}')

    kernel.lib.gno_vfs_init(ctypes.byref(kernel.vfs))
    vfs = kernel.vfs
    for w in range(4):
        vfs.inode_alloc_mask[w] = 0
    for w in range(8):
        vfs.block_alloc_mask[w] = 0
    vfs.used_inodes = 0
    vfs.used_blocks = 0

    off = HEADER_SIZE
    for _ in range(n_inodes):
        vals = struct.unpack(INODE_FMT, body[off:off + INODE_SIZE])
        off += INODE_SIZE
        idx, itype, iflags, pid, sz, mtime = vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]
        blks = vals[6:6 + GNO_DIRECT_BLOCKS]
        name_b = vals[6 + GNO_DIRECT_BLOCKS]
        vfs.inode_alloc_mask[idx >> 6] |= (1 << (idx & 63))
        vfs.used_inodes += 1
        ino = vfs.inodes[idx]
        ino.type = itype
        ino.flags = iflags
        ino.parent_id = pid
        ino.size = sz
        ino.mtime_epoch = mtime
        for s in range(GNO_DIRECT_BLOCKS):
            ino.blocks[s] = blks[s]
        ino.name = name_b.split(b'\x00', 1)[0]

    for _ in range(n_blocks):
        blk_id = struct.unpack('<H', body[off:off + 2])[0]
        off += 2
        data = body[off:off + GNO_BLOCK_SIZE]
        off += GNO_BLOCK_SIZE
        vfs.block_alloc_mask[blk_id >> 6] |= (1 << (blk_id & 63))
        vfs.used_blocks += 1
        ctypes.memmove(vfs.blocks[blk_id], data, GNO_BLOCK_SIZE)

    vfs.epoch = epoch
    vfs.cwd_inode = cwd
    kernel.wal_commit_sparse()
    return {'epoch': epoch, 'inodes': n_inodes, 'blocks': n_blocks, 'bytes': len(blob)}


def emit_v35_cuda_megakernel() -> str:
    """Emit unified v3.5 SM70+ CUDA Megakernel with warp-cooperative active-block image compaction."""
    from experiments.v34.runtime import emit_v34_cuda_megakernel
    base = emit_v34_cuda_megakernel()
    extra = """
/* 10. Warp-Cooperative Active-Block Compaction for GPUDirect Storage (`GNO-FSIMG`) */
extern "C" __global__ void gno_vfs_compact_image_cuda(
    const GnoVfsState* __restrict__ vfs,
    uint16_t*          __restrict__ out_blk_ids,
    uint8_t*           __restrict__ out_blk_data,
    uint32_t*          __restrict__ out_count)
{
    const uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= GNO_MAX_BLOCKS) return;
    const int active = (int)((vfs->block_alloc_mask[blk >> 6] >> (blk & 63u)) & 1ULL);
    const unsigned ballot = __ballot_sync(__activemask(), active);
    if (ballot == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_cnt = __popc(ballot);
    uint32_t warp_base = 0u;
    if (lane == 0u) warp_base = atomicAdd(out_count, warp_cnt);
    warp_base = __shfl_sync(__activemask(), warp_base, 0);

    if (active) {
        const uint32_t slot = warp_base + __popc(ballot & ((1u << lane) - 1u));
        out_blk_ids[slot] = (uint16_t)blk;
        const uint32_t* src = reinterpret_cast<const uint32_t*>(vfs->blocks[blk]);
        uint32_t*       dst = reinterpret_cast<uint32_t*>(out_blk_data + (size_t)slot * GNO_BLOCK_SIZE);
        for (uint32_t i = 0; i < GNO_BLOCK_SIZE / 4u; i++) dst[i] = src[i];
    }
}
"""
    return base + extra
