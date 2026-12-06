// GPU-Native OS v7.2 (`GNO-BSR-CODEGEN`) -- Reference WebGPU WGSL BSR-8x8 Kernel
// Hardware honesty: Reference GPU shader (physical_gpu_ready = false in CPU CI container).
// Emulates exact mod-2^64 unsigned arithmetic via (lo: u32, hi: u32) pairs for core WebGPU portability.

struct U64 {
    lo: u32,
    hi: u32,
};

fn u64_add(a: U64, b: U64) -> U64 {
    let lo = a.lo + b.lo;
    let carry = select(0u, 1u, lo < a.lo);
    return U64(lo, a.hi + b.hi + carry);
}

fn u64_mul(a: U64, b: U64) -> U64 {
    let a0 = a.lo & 0xffffu;
    let a1 = a.lo >> 16u;
    let b0 = b.lo & 0xffffu;
    let b1 = b.lo >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi_lo = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    let hi = hi_lo + a.lo * b.hi + a.hi * b.lo;
    return U64(lo, hi);
}

@group(0) @binding(0) var<storage, read> bsr_row_ptr: array<u32>;
@group(0) @binding(1) var<storage, read> bsr_col_idx: array<u32>;
@group(0) @binding(2) var<storage, read> bsr_vals: array<U64>;
@group(0) @binding(3) var<storage, read> x_vec: array<U64>;
@group(0) @binding(4) var<storage, read_write> y_vec: array<U64>;

var<workgroup> smem: array<U64, 64>;

@compute @workgroup_size(64, 1, 1)
fn gno_v72_bsr8_spmv_u64(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let br = wg_id.x;
    let tid = lid.x;
    let local_row = tid >> 3u;
    let lane = tid & 7u;

    var acc = U64(0u, 0u);
    let start = bsr_row_ptr[br];
    let end = bsr_row_ptr[br + 1u];

    for (var bp = start; bp < end; bp = bp + 1u) {
        let bc = bsr_col_idx[bp];
        let a_val = bsr_vals[bp * 64u + local_row * 8u + lane];
        let x_val = x_vec[bc * 8u + lane];
        acc = u64_add(acc, u64_mul(a_val, x_val));
    }

    smem[tid] = acc;
    workgroupBarrier();

    if (lane == 0u) {
        var row_sum = U64(0u, 0u);
        let base = local_row * 8u;
        for (var k = 0u; k < 8u; k = k + 1u) {
            row_sum = u64_add(row_sum, smem[base + k]);
        }
        y_vec[br * 8u + local_row] = row_sum;
    }
}
