/*
 * GPU-Native OS v8.1 (GNO-DAG-SCHED-OPT)
 * Exact mod-2^64 Dependency-Graph Super-Wavefront Scheduler & Bounded Vertical Fusion Engine
 *
 * Compiles with: gcc -O3 -march=native -shared -fPIC gno_v81_dag_sched.c -o libgno_v81.so
 *
 * Modes:
 *   0 = naive_topo_1by1         (1 node per barrier, full global read+write per node)
 *   1 = level_barrier_wave      (BFS topological level packing, full global read+write per level)
 *   2 = greedy_fuse_unbounded   (Unbounded fan-out duplication + full-vector fusion; exposes recompute & L1 spill cliff)
 *   3 = bounded_tile_fuse       (Parameterized: tile_len, max_fuse_depth, max_dup_fanout — L1-resident vertical fusion)
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_HAS_AVX512DQ 1
#else
#define GNO_HAS_AVX512DQ 0
#endif

typedef struct {
    int32_t op_type;   /* 0=affine(a*x+b), 1=xormix((x^a)*b+c), 2=merge_add(x0+x1+a), 3=cap_mask((x&c)*a+b) */
    int32_t in0;       /* predecessor node id, or -1 for root input bank 0 */
    int32_t in1;       /* second predecessor node id for op_type==2, or -1 */
    int32_t level;     /* topological level */
    int32_t fanout;    /* number of consumers in DAG */
    int32_t is_sink;   /* 1 if live-out sink node */
    uint64_t a;
    uint64_t b;
    uint64_t c;
} DagNode;

typedef struct {
    double elapsed_us;
    uint64_t sink_digest;
    uint64_t global_mem_bytes;
    uint64_t total_elem_ops;
    uint64_t min_elem_ops;
    uint32_t barriers;
    uint32_t fused_chains;
} DagRunResult;

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline void eval_node_slice(
    const DagNode *node,
    const uint64_t *in0_ptr,
    const uint64_t *in1_ptr,
    uint64_t *out_ptr,
    int32_t len
) {
    int32_t i = 0;
    const uint64_t a = node->a;
    const uint64_t b = node->b;
    const uint64_t c = node->c;
    const int32_t op = node->op_type;

#if GNO_HAS_AVX512DQ
    if (op == 0) {
        __m512i va = _mm512_set1_epi64((long long)a);
        __m512i vb = _mm512_set1_epi64((long long)b);
        for (; i + 8 <= len; i += 8) {
            __m512i vx = _mm512_loadu_si512((const void *)(in0_ptr + i));
            __m512i vr = _mm512_add_epi64(_mm512_mullo_epi64(vx, va), vb);
            _mm512_storeu_si512((void *)(out_ptr + i), vr);
        }
    } else if (op == 1) {
        __m512i va = _mm512_set1_epi64((long long)a);
        __m512i vb = _mm512_set1_epi64((long long)b);
        __m512i vc = _mm512_set1_epi64((long long)c);
        for (; i + 8 <= len; i += 8) {
            __m512i vx = _mm512_loadu_si512((const void *)(in0_ptr + i));
            __m512i vr = _mm512_add_epi64(_mm512_mullo_epi64(_mm512_xor_si512(vx, va), vb), vc);
            _mm512_storeu_si512((void *)(out_ptr + i), vr);
        }
    } else if (op == 2) {
        __m512i va = _mm512_set1_epi64((long long)a);
        for (; i + 8 <= len; i += 8) {
            __m512i vx0 = _mm512_loadu_si512((const void *)(in0_ptr + i));
            __m512i vx1 = _mm512_loadu_si512((const void *)(in1_ptr + i));
            __m512i vr = _mm512_add_epi64(_mm512_add_epi64(vx0, vx1), va);
            _mm512_storeu_si512((void *)(out_ptr + i), vr);
        }
    } else {
        __m512i va = _mm512_set1_epi64((long long)a);
        __m512i vb = _mm512_set1_epi64((long long)b);
        __m512i vc = _mm512_set1_epi64((long long)c);
        for (; i + 8 <= len; i += 8) {
            __m512i vx = _mm512_loadu_si512((const void *)(in0_ptr + i));
            __m512i vr = _mm512_add_epi64(_mm512_mullo_epi64(_mm512_and_si512(vx, vc), va), vb);
            _mm512_storeu_si512((void *)(out_ptr + i), vr);
        }
    }
#endif

    for (; i < len; ++i) {
        uint64_t x = in0_ptr[i];
        if (op == 0) {
            out_ptr[i] = x * a + b;
        } else if (op == 1) {
            out_ptr[i] = (x ^ a) * b + c;
        } else if (op == 2) {
            out_ptr[i] = x + in1_ptr[i] + a;
        } else {
            out_ptr[i] = (x & c) * a + b;
        }
    }
}

static uint64_t compute_sink_digest(
    const DagNode *nodes,
    int32_t num_nodes,
    const uint64_t *global_buf,
    int32_t vec_len
) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int32_t u = 0; u < num_nodes; ++u) {
        if (!nodes[u].is_sink) continue;
        const uint64_t *p = global_buf + (size_t)u * (size_t)vec_len;
        for (int32_t i = 0; i < vec_len; ++i) {
            h ^= p[i] + (uint64_t)u * 0x9e3779b97f4a7c15ULL;
            h *= 0x100000001b3ULL;
        }
    }
    return h;
}

static void eval_fused_tile(
    int32_t u,
    const DagNode *nodes,
    const uint8_t *materialized,
    const uint64_t *root_in,
    const uint64_t *global_buf,
    int32_t vec_len,
    int32_t tile_off,
    int32_t tile_len,
    uint64_t *scratch_pool,
    size_t scratch_stride,
    int32_t scratch_top,
    uint64_t *out_tile,
    uint64_t *total_ops,
    uint64_t *gmem_bytes
) {
    const DagNode *nd = &nodes[u];
    const uint64_t *p0 = NULL;
    const uint64_t *p1 = NULL;
    int32_t next_top = scratch_top;

    if (nd->in0 < 0) {
        p0 = root_in + tile_off;
        *gmem_bytes += (uint64_t)tile_len * 8ULL;
    } else if (materialized[nd->in0]) {
        p0 = global_buf + (size_t)nd->in0 * (size_t)vec_len + tile_off;
        *gmem_bytes += (uint64_t)tile_len * 8ULL;
    } else {
        uint64_t *tmp0 = scratch_pool + (size_t)next_top * scratch_stride;
        next_top += 1;
        eval_fused_tile(
            nd->in0, nodes, materialized, root_in, global_buf,
            vec_len, tile_off, tile_len, scratch_pool, scratch_stride,
            next_top, tmp0, total_ops, gmem_bytes
        );
        p0 = tmp0;
    }

    if (nd->op_type == 2) {
        if (nd->in1 < 0) {
            p1 = root_in + tile_off;
            *gmem_bytes += (uint64_t)tile_len * 8ULL;
        } else if (materialized[nd->in1]) {
            p1 = global_buf + (size_t)nd->in1 * (size_t)vec_len + tile_off;
            *gmem_bytes += (uint64_t)tile_len * 8ULL;
        } else {
            uint64_t *tmp1 = scratch_pool + (size_t)next_top * scratch_stride;
            next_top += 1;
            eval_fused_tile(
                nd->in1, nodes, materialized, root_in, global_buf,
                vec_len, tile_off, tile_len, scratch_pool, scratch_stride,
                next_top, tmp1, total_ops, gmem_bytes
            );
            p1 = tmp1;
        }
    }

    eval_node_slice(nd, p0, p1, out_tile, tile_len);
    *total_ops += (uint64_t)tile_len;
}

int gno_v81_run_dag(
    const DagNode *nodes,
    int32_t num_nodes,
    const uint64_t *root_in,
    int32_t vec_len,
    int32_t mode,
    int32_t tile_len,
    int32_t max_fuse_depth,
    int32_t max_dup_fanout,
    int32_t repeats,
    DagRunResult *out_res
) {
    if (num_nodes <= 0 || vec_len <= 0 || repeats <= 0) return -1;
    if (tile_len <= 0 || tile_len > vec_len) tile_len = vec_len;
    if (max_fuse_depth < 1) max_fuse_depth = 1;
    if (max_dup_fanout < 0) max_dup_fanout = 0;

    int32_t active_tile = (mode == 2) ? vec_len : tile_len;

    uint64_t *global_buf = (uint64_t *)aligned_alloc(64, (size_t)num_nodes * (size_t)vec_len * sizeof(uint64_t));
    if (!global_buf) return -2;

    uint8_t *materialized = (uint8_t *)calloc((size_t)num_nodes, 1);
    int32_t *chain_depth = (int32_t *)calloc((size_t)num_nodes, sizeof(int32_t));
    if (!materialized || !chain_depth) {
        free(global_buf);
        free(materialized);
        free(chain_depth);
        return -3;
    }

    int32_t max_level = 0;
    for (int32_t u = 0; u < num_nodes; ++u) {
        if (nodes[u].level > max_level) max_level = nodes[u].level;
    }

    uint32_t fused_chains = 0;
    if (mode == 0 || mode == 1) {
        for (int32_t u = 0; u < num_nodes; ++u) materialized[u] = 1;
    } else if (mode == 2) {
        for (int32_t u = 0; u < num_nodes; ++u) {
            materialized[u] = (uint8_t)(nodes[u].is_sink ? 1 : 0);
            if (nodes[u].is_sink) fused_chains++;
        }
    } else {
        for (int32_t u = 0; u < num_nodes; ++u) {
            int32_t d0 = (nodes[u].in0 >= 0 && !materialized[nodes[u].in0]) ? chain_depth[nodes[u].in0] : 0;
            int32_t d1 = (nodes[u].op_type == 2 && nodes[u].in1 >= 0 && !materialized[nodes[u].in1]) ? chain_depth[nodes[u].in1] : 0;
            int32_t d = (d0 > d1 ? d0 : d1) + 1;
            chain_depth[u] = d;

            if (nodes[u].is_sink || nodes[u].fanout > max_dup_fanout || d >= max_fuse_depth) {
                materialized[u] = 1;
                chain_depth[u] = 0;
                if (d > 1) fused_chains++;
            } else {
                materialized[u] = 0;
            }
        }
    }

    int32_t max_scratch_slots = num_nodes * 2 + 8;
    size_t scratch_stride = (size_t)((active_tile + 7) & ~7);
    uint64_t *scratch_pool = (uint64_t *)aligned_alloc(64, (size_t)max_scratch_slots * scratch_stride * sizeof(uint64_t));
    if (!scratch_pool) {
        free(global_buf);
        free(materialized);
        free(chain_depth);
        return -4;
    }

    uint64_t gmem_bytes = 0;
    uint64_t total_ops = 0;
    uint32_t barriers = 0;

    double t0 = now_us();
    for (int32_t r = 0; r < repeats; ++r) {
        gmem_bytes = 0;
        total_ops = 0;
        barriers = 0;

        if (mode == 0) {
            for (int32_t u = 0; u < num_nodes; ++u) {
                const DagNode *nd = &nodes[u];
                const uint64_t *p0 = (nd->in0 < 0) ? root_in : (global_buf + (size_t)nd->in0 * (size_t)vec_len);
                const uint64_t *p1 = NULL;
                if (nd->op_type == 2) {
                    p1 = (nd->in1 < 0) ? root_in : (global_buf + (size_t)nd->in1 * (size_t)vec_len);
                    gmem_bytes += (uint64_t)vec_len * 8ULL;
                }
                uint64_t *outp = global_buf + (size_t)u * (size_t)vec_len;
                eval_node_slice(nd, p0, p1, outp, vec_len);
                gmem_bytes += (uint64_t)vec_len * 16ULL;
                total_ops += (uint64_t)vec_len;
                barriers += 1;
                __asm__ volatile("" ::: "memory");
            }
        } else if (mode == 1) {
            for (int32_t lvl = 0; lvl <= max_level; ++lvl) {
                for (int32_t u = 0; u < num_nodes; ++u) {
                    if (nodes[u].level != lvl) continue;
                    const DagNode *nd = &nodes[u];
                    const uint64_t *p0 = (nd->in0 < 0) ? root_in : (global_buf + (size_t)nd->in0 * (size_t)vec_len);
                    const uint64_t *p1 = NULL;
                    if (nd->op_type == 2) {
                        p1 = (nd->in1 < 0) ? root_in : (global_buf + (size_t)nd->in1 * (size_t)vec_len);
                        gmem_bytes += (uint64_t)vec_len * 8ULL;
                    }
                    uint64_t *outp = global_buf + (size_t)u * (size_t)vec_len;
                    eval_node_slice(nd, p0, p1, outp, vec_len);
                    gmem_bytes += (uint64_t)vec_len * 16ULL;
                    total_ops += (uint64_t)vec_len;
                }
                barriers += 1;
                __asm__ volatile("" ::: "memory");
            }
        } else {
            for (int32_t lvl = 0; lvl <= max_level; ++lvl) {
                int32_t launched_in_lvl = 0;
                for (int32_t u = 0; u < num_nodes; ++u) {
                    if (!materialized[u] || nodes[u].level != lvl) continue;
                    launched_in_lvl = 1;
                    uint64_t *outp = global_buf + (size_t)u * (size_t)vec_len;
                    for (int32_t off = 0; off < vec_len; off += active_tile) {
                        int32_t tlen = (off + active_tile <= vec_len) ? active_tile : (vec_len - off);
                        eval_fused_tile(
                            u, nodes, materialized, root_in, global_buf,
                            vec_len, off, tlen, scratch_pool, scratch_stride,
                            0, outp + off, &total_ops, &gmem_bytes
                        );
                        gmem_bytes += (uint64_t)tlen * 8ULL;
                    }
                }
                if (launched_in_lvl) {
                    barriers += 1;
                    __asm__ volatile("" ::: "memory");
                }
            }
        }
    }
    double t1 = now_us();

    out_res->elapsed_us = (t1 - t0) / (double)repeats;
    out_res->sink_digest = compute_sink_digest(nodes, num_nodes, global_buf, vec_len);
    out_res->global_mem_bytes = gmem_bytes;
    out_res->total_elem_ops = total_ops;
    out_res->min_elem_ops = (uint64_t)num_nodes * (uint64_t)vec_len;
    out_res->barriers = barriers;
    out_res->fused_chains = fused_chains;

    free(scratch_pool);
    free(global_buf);
    free(materialized);
    free(chain_depth);
    return 0;
}
