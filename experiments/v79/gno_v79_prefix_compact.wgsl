// GPU-Native OS v7.9 (`GNO-PREFIX-COMPACT-GPU`) -- Reference WebGPU WGSL Blelloch Prefix-Sum Compaction
// Hardware honesty: Reference GPU shader (physical_gpu_ready = false in CPU CI container).

struct U64 {
    lo: u32,
    hi: u32,
};

@group(0) @binding(0) var<storage, read> live_flags: array<u32>;
@group(0) @binding(1) var<storage, read> sparse_v: array<U64>;
@group(0) @binding(2) var<storage, read> sparse_w: array<U64>;
@group(0) @binding(3) var<storage, read_write> dense_v: array<U64>;
@group(0) @binding(4) var<storage, read_write> dense_w: array<U64>;
@group(0) @binding(5) var<storage, read_write> dense_h: array<u32>;
@group(0) @binding(6) var<storage, read> block_offsets: array<u32>;

var<workgroup> scan_buf: array<u32, 64>;

@compute @workgroup_size(64, 1, 1)
fn gno_v79_blelloch_compact_u64(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tid = lid.x;
    let h = wg_id.x * 64u + tid;
    let alive = live_flags[h];
    scan_buf[tid] = alive;
    workgroupBarrier();

    for (var stride = 1u; stride < 64u; stride = stride << 1u) {
        var val = scan_buf[tid];
        if (tid >= stride) {
            val = val + scan_buf[tid - stride];
        }
        workgroupBarrier();
        scan_buf[tid] = val;
        workgroupBarrier();
    }

    if (alive != 0u) {
        let local_excl = select(0u, scan_buf[tid - 1u], tid > 0u);
        let dst = block_offsets[wg_id.x] + local_excl;
        dense_v[dst] = sparse_v[h];
        dense_w[dst] = sparse_w[h];
        dense_h[dst] = h;
    }
}
