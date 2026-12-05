/* GPU-Native OS v3.9 ABI: Zero-Copy Flat-SoA Networking Dataplane (GNO-NET)
 *
 * First-principles design:
 *   - Eliminates `sk_buff` allocations, kernel/user copies, per-packet IRQs, and AoS cache waste.
 *   - Packet descriptors live in 64B-aligned Flat-SoA arrays (`src_ip`, `dst_ip`, `ports`,
 *     `meta`, `payload_w0`) matching GPUDirect RDMA / NIC DMA ring layouts.
 *   - Stateless 4-rule firewall + DDoS SYN-flood filter + 5-tuple RSS flow-hash executes
 *     completely branchless (predicated SIMD / warp-uniform) with zero branch mispredictions.
 */
#ifndef GNO_KERNEL_ABI_V39_H
#define GNO_KERNEL_ABI_V39_H

#include <stdint.h>

#define GNO_NET_MAX_WORKERS  64u
#define GNO_NET_PROTO_ICMP   1u
#define GNO_NET_PROTO_TCP    6u
#define GNO_NET_PROTO_UDP    17u
#define GNO_NET_FLAG_SYN     0x02u
#define GNO_NET_FLAG_ACK     0x10u

/* Actions: 0 = DROP, 1 = ALLOW, 2 = REDIRECT (to local control plane / SHM) */
#define GNO_NET_ACT_DROP     0u
#define GNO_NET_ACT_ALLOW    1u
#define GNO_NET_ACT_REDIRECT 2u

typedef struct {
    uint32_t src_ip;
    uint32_t dst_ip;
    uint32_t ports;      /* (src_port << 16) | dst_port */
    uint32_t meta;       /* (proto << 24) | (flags << 16) | pkt_len */
    uint32_t payload_w0; /* first payload word / L4 checksum seed */
    uint32_t _pad[3];    /* realistic 32B sk_buff-like descriptor footprint */
} GnoNetAosPkt;

typedef struct {
    uint32_t mode;       /* 0 = aos_scalar_branch, 1 = soa_predicated_1t, 2 = soa_predicated_mp */
    uint32_t workers_used;
    uint32_t n_packets;
    double   elapsed_us;
    double   mpps;       /* million packets per second */
    uint32_t allow_cnt;
    uint32_t drop_cnt;
    uint32_t redir_cnt;
    uint64_t allow_bytes;
    uint32_t flow_xor;
} GnoNetBenchResult;

#endif /* GNO_KERNEL_ABI_V39_H */
