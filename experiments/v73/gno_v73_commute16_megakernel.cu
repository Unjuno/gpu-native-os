/* GPU-Native OS v7.3 (`GNO-COMMUTE16`) Reference CUDA Megakernel Specification
 *
 * NOTE: Uncompiled / unmeasured reference specification (`physical_gpu_ready = false`
 * in this CPU-only sandbox). No physical GPU timings are claimed or implied.
 *
 * Maps the three v7.3 hypotheses directly to SM80+/SM90+ warp primitives:
 *   H1 (`mask_rw_mode=1`): Tail-free predicated warp read gather (`lane < r_cnt`),
 *       eliminating scalar tail divergence on active-lane read waves.
 *   H2 (`rec_commute_mode=1`, OFF on CPU / retained for GPU HBM):
 *       Order-free warp stream compaction (`__ballot_sync` + warp prefix sum) of
 *       m4-miss recovery probes into 16/32-lane coalesced HBM hash+probe waves,
 *       followed by commutative `REDUX.SYNC.XOR.B32` reduction.
 *   H3 (`dense_hot_loop_mode=1`, ADOPTED):
 *       16-op half-warp single-register R/W partition (`__ballot_sync` +
 *       `__match_any_sync` over 16 lanes) on promoted dense pages, reducing RAW/WAR
 *       hazard probability by 16x vs 64-op batches and eliminating Read/Write
 *       warp branch divergence in both Phase-0 and Phase-1.
 */
#include <stdint.h>

#ifdef __CUDACC__
__device__ __forceinline__ int gno_v73_halfwarp_rw_hazard16(
    uint32_t key_op, unsigned half_mask, uint32_t *out_is_write, uint32_t *out_rk
) {
    uint32_t is_w = (key_op >> 31u) & 1u;
    uint32_t rk   = key_op & 0x7FFFFu;
    *out_is_write = is_w;
    *out_rk       = rk;
    unsigned w_mask = __ballot_sync(half_mask, is_w != 0u);
    unsigned r_mask = half_mask & ~w_mask;
    if (w_mask == 0u || r_mask == 0u) return 0;
    unsigned peers = __match_any_sync(half_mask, rk);
    int cross = ((peers & w_mask) != 0u) && ((peers & r_mask) != 0u);
    return __any_sync(half_mask, cross);
}
#endif
