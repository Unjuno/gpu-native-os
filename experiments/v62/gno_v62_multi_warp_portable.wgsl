// GPU-Native OS v6.2 (`GNO-MULTI-WARP`): Vendor-Neutral WebGPU / WGSL Multi-ASID 16-Way SoA Kernel
struct KeyBlock16 { key_gen: array<u32, 16> };
struct ValBlock16 { val_lo: array<u32, 16>, val_hi: array<u32, 16> };

@group(0) @binding(0) var<storage, read>       kblocks: array<KeyBlock16>;
@group(0) @binding(1) var<storage, read>       vblocks: array<ValBlock16>;
@group(0) @binding(2) var<storage, read_write> out_asid_xor: array<u32>;

@compute @workgroup_size(64)
fn gno_v62_multi_asid_probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let asid = gid.x >> 4u;
    let lane = gid.x & 15u;
    let kg = kblocks[asid].key_gen[lane];
    out_asid_xor[gid.x] = kg ^ vblocks[asid].val_lo[lane];
}
