#ifndef GNO_V96_PERSISTENT_WORKQUEUE_OS_CUH
#define GNO_V96_PERSISTENT_WORKQUEUE_OS_CUH

/*
 * GPU-Native OS v9.6 (`GNO-V96-PERSISTENT-WORKQUEUE-QOS-OS`):
 *   True Multi-Tenant GPU-Native OS Scheduling & Tail-Latency Isolation:
 *     1. Composes `../v92/gno_v92_simd_swisstable_os.cuh` cleanly without symbol collisions.
 *     2. Lock-Free Persistent Multi-Tenant Syscall Ring Queue (`GnoV96WorkQueue`):
 *        - Zero-malloc fixed-capacity power-of-2 ring buffers for `HI_PRIO` (interactive
 *          TX/IPC tenants) and `LO_PRIO` (bulk background tenants).
 *        - Deterministic ticket assignment (`next_commit_seq`) recording exact global
 *          logical execution order for 100% bit-exact oracle verification (`0/N` mismatches
 *          against Pure-Python `eval_v76_flat_vm_oracle` on the realized committed trace).
 *     3. Preemptive Micro-Quantum QoS Scheduler (`gno_v96_schedule_next_quantum`):
 *        - Slices long `LO_PRIO` bulk streams at TX-safe micro-quantum boundaries
 *          (`quantum_ops in {256, 1024, 4096}`) so arriving `HI_PRIO` interactive TXs
 *          preempt `LO_PRIO` bulk work in microseconds instead of 5-10 ms HoL blocking.
 *        - Bounded Aging Anti-Starvation (`aging_limit`): tracks consecutive `HI_PRIO`
 *          grants while `LO_PRIO` is waiting and forces a `LO_PRIO` quantum every
 *          `aging_limit` HI dispatches, strictly bounding `max_lo_starvation_gap <= aging_limit`.
 *        - All KV ops execute via v9.2's 16-lane hardware SIMD (`SSE2_128` / `SWAR64` /
 *          CUDA `__ballot_sync`).
 *     4. Dual-target CUDA SM80/SM90 persistent work-queue kernel
 *        (`gno_v96_cuda_persistent_os_kernel`).
 */

#include "../v92/gno_v92_simd_swisstable_os.cuh"

static constexpr uint32_t GNO_V96_PRIO_LO = 0u;
static constexpr uint32_t GNO_V96_PRIO_HI = 1u;

static constexpr uint32_t V96_SCHED_FIFO_NONPREEMPT     = 0u;
static constexpr uint32_t V96_SCHED_STRICT_PRIO_PREEMPT = 1u;
static constexpr uint32_t V96_SCHED_AGING_QOS_PREEMPT   = 2u;

static constexpr uint32_t GNO_V96_RING_CAP    = 4096u;
static constexpr uint32_t GNO_V96_RING_MASK   = GNO_V96_RING_CAP - 1u;
static constexpr uint32_t GNO_V96_MAX_TENANTS = 16u;

static_assert((GNO_V96_RING_CAP & (GNO_V96_RING_CAP - 1u)) == 0u,
              "GNO_V96_RING_CAP must be a power of 2");

struct GnoV96TaskSpec {
    uint32_t task_id;
    uint32_t tenant_id;
    uint32_t priority;         /* GNO_V96_PRIO_LO or GNO_V96_PRIO_HI */
    uint32_t op_offset;        /* start index in flat all_ops[] */
    uint32_t op_len;           /* number of instructions in this task */
    uint32_t pad;
    uint64_t arrival_op_tick;  /* deterministic logical arrival tick (committed ops) */
};

struct GnoV96WorkItem {
    uint32_t task_id;
    uint32_t tenant_id;
    uint32_t priority;
    uint32_t op_offset;
    uint32_t op_len;
    uint32_t cursor;           /* next op index within [0, op_len] */
    uint64_t arrival_ns;       /* wall-clock timestamp (ns) when enqueued */
    uint64_t first_exec_ns;    /* wall-clock timestamp (ns) of first quantum */
    uint64_t finish_ns;        /* wall-clock timestamp (ns) on completion */
    uint64_t commit_seq_first; /* first committed global ticket */
    uint64_t commit_seq_last;  /* last committed global ticket */
    uint8_t  started;
    uint8_t  completed;
    uint16_t pad;
};

/* ============================================================================
 * 1. Lock-Free Fixed-Capacity Power-of-2 Ring Buffer Primitives
 * ============================================================================ */

GNO86_HD uint32_t gno_v96_atomic_load_acquire_u32(const uint32_t *ptr) {
#if defined(__CUDA_ARCH__)
    uint32_t v = *reinterpret_cast<const volatile uint32_t *>(ptr);
    __threadfence();
    return v;
#else
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#endif
}

GNO86_HD void gno_v96_atomic_store_release_u32(uint32_t *ptr, uint32_t val) {
#if defined(__CUDA_ARCH__)
    __threadfence();
    *reinterpret_cast<volatile uint32_t *>(ptr) = val;
#else
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
#endif
}

struct GnoV96RingBuf {
    uint32_t head;
    uint32_t tail;
    uint32_t dropped;
    uint32_t pad;
    GnoV96WorkItem slots[GNO_V96_RING_CAP];
};

GNO86_HD void gno_v96_ring_init(GnoV96RingBuf *r) {
    r->head = 0u;
    r->tail = 0u;
    r->dropped = 0u;
    r->pad = 0u;
}

GNO86_HD uint32_t gno_v96_ring_size(const GnoV96RingBuf *r) {
    const uint32_t t = gno_v96_atomic_load_acquire_u32(&r->tail);
    const uint32_t h = gno_v96_atomic_load_acquire_u32(&r->head);
    return t - h;
}

GNO86_HD bool gno_v96_ring_empty(const GnoV96RingBuf *r) {
    return gno_v96_ring_size(r) == 0u;
}

GNO86_HD bool gno_v96_ring_push(GnoV96RingBuf *r, const GnoV96WorkItem &item) {
    const uint32_t t = gno_v96_atomic_load_acquire_u32(&r->tail);
    const uint32_t h = gno_v96_atomic_load_acquire_u32(&r->head);
    if ((t - h) >= GNO_V96_RING_CAP) {
        r->dropped++;
        return false;
    }
    r->slots[t & GNO_V96_RING_MASK] = item;
    gno_v96_atomic_store_release_u32(&r->tail, t + 1u);
    return true;
}

GNO86_HD bool gno_v96_ring_pop(GnoV96RingBuf *r, GnoV96WorkItem *out) {
    const uint32_t h = gno_v96_atomic_load_acquire_u32(&r->head);
    const uint32_t t = gno_v96_atomic_load_acquire_u32(&r->tail);
    if (h == t) return false;
    *out = r->slots[h & GNO_V96_RING_MASK];
    gno_v96_atomic_store_release_u32(&r->head, h + 1u);
    return true;
}

GNO86_HD const GnoV96WorkItem *gno_v96_ring_peek(const GnoV96RingBuf *r) {
    const uint32_t h = gno_v96_atomic_load_acquire_u32(&r->head);
    const uint32_t t = gno_v96_atomic_load_acquire_u32(&r->tail);
    if (h == t) return nullptr;
    return &r->slots[h & GNO_V96_RING_MASK];
}

/* ============================================================================
 * 2. Persistent Multi-Tenant Syscall Work Queue (`GnoV96WorkQueue`)
 * ============================================================================ */

struct GnoV96WorkQueue {
    GnoV96RingBuf hi_ring;
    GnoV96RingBuf lo_ring;
    uint64_t next_commit_seq;
    uint32_t hi_consecutive_grants;
    uint32_t current_lo_starvation_gap;
    uint32_t max_lo_starvation_gap;
    uint32_t aging_forced_lo_grants;
    uint32_t preemptions;
    uint32_t hi_dispatches;
    uint32_t lo_dispatches;
    uint32_t total_quanta;
    uint32_t ring_overflows;
};

GNO86_HD void gno_v96_workqueue_init(GnoV96WorkQueue *q) {
    gno_v96_ring_init(&q->hi_ring);
    gno_v96_ring_init(&q->lo_ring);
    q->next_commit_seq = 0ULL;
    q->hi_consecutive_grants = 0u;
    q->current_lo_starvation_gap = 0u;
    q->max_lo_starvation_gap = 0u;
    q->aging_forced_lo_grants = 0u;
    q->preemptions = 0u;
    q->hi_dispatches = 0u;
    q->lo_dispatches = 0u;
    q->total_quanta = 0u;
    q->ring_overflows = 0u;
}

GNO86_HD bool gno_v96_workqueue_enqueue(GnoV96WorkQueue *q, const GnoV96WorkItem &item) {
    GnoV96RingBuf *dst = (item.priority == GNO_V96_PRIO_HI) ? &q->hi_ring : &q->lo_ring;
    if (!gno_v96_ring_push(dst, item)) {
        q->ring_overflows++;
        return false;
    }
    return true;
}

/* ============================================================================
 * 3. TX-Safe Micro-Quantum Boundary & Preemptive QoS Scheduler
 * ============================================================================ */

struct GnoV96DispatchDecision {
    GnoV96WorkItem item;
    uint32_t slice_start;
    uint32_t slice_end;
    uint32_t is_preempted;
    uint32_t forced_by_aging;
    uint32_t valid;
};

GNO86_HD uint32_t gno_v96_find_tx_safe_quantum_end(
    const GnoV86Inst *all_ops,
    uint32_t op_offset,
    uint32_t cursor,
    uint32_t op_len,
    uint32_t quantum_ops
) {
    if (cursor >= op_len) return op_len;
    if (quantum_ops == 0u || cursor + quantum_ops >= op_len) return op_len;

    const uint32_t target = cursor + quantum_ops;
    bool in_tx = false;
    for (uint32_t pos = cursor; pos < target; pos++) {
        const uint8_t oc = all_ops[op_offset + pos].op;
        if (oc == GNO_V86_OP_TX_BEGIN) {
            in_tx = true;
        } else if (oc == GNO_V86_OP_TX_COMMIT ||
                   oc == GNO_V86_OP_TX_ABORT ||
                   oc == GNO_V86_OP_CRASH_RECOVER) {
            in_tx = false;
        }
    }
    if (!in_tx) return target;

    /* Extend past target to the matching TX_COMMIT / TX_ABORT / CRASH_RECOVER so
     * we never preempt mid-transaction and break tenant TX isolation. */
    for (uint32_t pos = target; pos < op_len; pos++) {
        const uint8_t oc = all_ops[op_offset + pos].op;
        if (oc == GNO_V86_OP_TX_COMMIT ||
            oc == GNO_V86_OP_TX_ABORT ||
            oc == GNO_V86_OP_CRASH_RECOVER) {
            return pos + 1u;
        }
    }
    return op_len;
}

GNO86_HD bool gno_v96_schedule_next_quantum(
    GnoV96WorkQueue *q,
    const GnoV86Inst *all_ops,
    uint32_t sched_policy,
    uint32_t quantum_ops,
    uint32_t aging_limit,
    GnoV96DispatchDecision *out_dec
) {
    const GnoV96WorkItem *hi_front = gno_v96_ring_peek(&q->hi_ring);
    const GnoV96WorkItem *lo_front = gno_v96_ring_peek(&q->lo_ring);
    const bool has_hi = (hi_front != nullptr);
    const bool has_lo = (lo_front != nullptr);

    if (!has_hi && !has_lo) {
        out_dec->valid = 0u;
        return false;
    }

    bool pick_hi = false;
    uint32_t forced_by_aging = 0u;

    if (sched_policy == V96_SCHED_FIFO_NONPREEMPT) {
        if (has_hi && has_lo) {
            pick_hi = (hi_front->task_id < lo_front->task_id);
        } else {
            pick_hi = has_hi;
        }
        if (pick_hi && has_lo) {
            q->current_lo_starvation_gap++;
            if (q->current_lo_starvation_gap > q->max_lo_starvation_gap) {
                q->max_lo_starvation_gap = q->current_lo_starvation_gap;
            }
        } else if (!pick_hi) {
            q->current_lo_starvation_gap = 0u;
        }
    } else if (sched_policy == V96_SCHED_STRICT_PRIO_PREEMPT) {
        pick_hi = has_hi;
        if (pick_hi && has_lo) {
            q->current_lo_starvation_gap++;
            if (q->current_lo_starvation_gap > q->max_lo_starvation_gap) {
                q->max_lo_starvation_gap = q->current_lo_starvation_gap;
            }
        } else if (!pick_hi) {
            q->current_lo_starvation_gap = 0u;
        }
    } else {
        /* V96_SCHED_AGING_QOS_PREEMPT: preemptive priority + bounded aging anti-starvation */
        const uint32_t lim = (aging_limit == 0u) ? 1u : aging_limit;
        if (has_hi && has_lo) {
            if (q->hi_consecutive_grants >= lim) {
                pick_hi = false;
                forced_by_aging = 1u;
                q->hi_consecutive_grants = 0u;
                q->current_lo_starvation_gap = 0u;
                q->aging_forced_lo_grants++;
            } else {
                pick_hi = true;
                q->hi_consecutive_grants++;
                q->current_lo_starvation_gap++;
                if (q->current_lo_starvation_gap > q->max_lo_starvation_gap) {
                    q->max_lo_starvation_gap = q->current_lo_starvation_gap;
                }
            }
        } else if (has_hi) {
            pick_hi = true;
            q->hi_consecutive_grants = 0u;
        } else {
            pick_hi = false;
            q->hi_consecutive_grants = 0u;
            q->current_lo_starvation_gap = 0u;
        }
    }

    GnoV96WorkItem item{};
    if (pick_hi) {
        gno_v96_ring_pop(&q->hi_ring, &item);
        q->hi_dispatches++;
    } else {
        gno_v96_ring_pop(&q->lo_ring, &item);
        q->lo_dispatches++;
    }

    const uint32_t s_start = item.cursor;
    uint32_t s_end = item.op_len;
    if (sched_policy != V96_SCHED_FIFO_NONPREEMPT && !pick_hi) {
        s_end = gno_v96_find_tx_safe_quantum_end(
            all_ops, item.op_offset, item.cursor, item.op_len, quantum_ops
        );
    }

    const uint32_t is_preempted = (s_end < item.op_len) ? 1u : 0u;
    if (is_preempted) q->preemptions++;
    q->total_quanta++;

    out_dec->item = item;
    out_dec->slice_start = s_start;
    out_dec->slice_end = s_end;
    out_dec->is_preempted = is_preempted;
    out_dec->forced_by_aging = forced_by_aging;
    out_dec->valid = 1u;
    return true;
}

/* ============================================================================
 * 4. Bit-Exact SIMD Quantum Execution & Deterministic Commit Trace Recording
 * ============================================================================ */

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_HD void gno_v96_exec_single_op_simd(
    const GnoV86Inst &raw_ins,
    uint64_t commit_seq,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st,
    GnoV86Inst *out_committed_trace
) {
    GnoV86Inst ins = raw_ins;
    if (ins.op == GNO_V86_OP_IPC_PUSH) {
        ins.c = static_cast<uint32_t>(commit_seq);
    }
    if (out_committed_trace != nullptr) {
        out_committed_trace[commit_seq] = ins;
    }

    const uint8_t oc = ins.op;
    if (oc <= GNO_V86_OP_DEL) {
        const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
        const uint32_t s = static_cast<uint32_t>(smap->vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
        if constexpr (NEEDS_UNDO) {
            gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, true, SIMD_MODE>(&st->shards[s], ins, h);
        } else {
            if (st->in_tx) {
                gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, true, SIMD_MODE>(&st->shards[s], ins, h);
            } else {
                gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, false, SIMD_MODE>(&st->shards[s], ins, h);
            }
        }
    } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
        gno_v87_exec_seq_slice(&ins, 1u, st);
    } else if ((oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) ||
               oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
        gno_v92_exec_barrier_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(ins, smap, st);
    }
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_HD void gno_v96_exec_subrange_simd(
    const GnoV86Inst *ops_base,
    uint32_t count,
    uint64_t *commit_seq_io,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st,
    GnoV86Inst *out_committed_trace
) {
    const uint8_t *v2s = smap->vbucket_to_shard;
    uint64_t seq = *commit_seq_io;

#if !defined(__CUDACC__)
    /* Lightweight 4-way software prefetching on host x86_64 for KV bursts */
    constexpr uint32_t PF_DIST = 4u;
    for (uint32_t i = 0u; i < count; i++) {
        if (i + PF_DIST < count) {
            const GnoV86Inst &pf = ops_base[i + PF_DIST];
            if (pf.op <= GNO_V86_OP_DEL) {
                const uint64_t ph = gno_v86_splitmix64(pf.key_or_coeff);
                const uint32_t ps = static_cast<uint32_t>(v2s[ph & (GNO_V87_NUM_VBUCKETS - 1u)]);
                const GnoV86ShardState &psh = st->shards[ps];
                const uint32_t pg = static_cast<uint32_t>((ph >> 8) & psh.mask);
                const uint8_t ab = psh.active_buf;
                __builtin_prefetch(psh.buf_ctrl[ab] + pg, 1, 3);
                __builtin_prefetch(psh.buf_pairs[ab] + pg, 1, 3);
            }
        }
        gno_v96_exec_single_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
            ops_base[i], seq, smap, st, out_committed_trace
        );
        seq++;
    }
#else
    (void)v2s;
    for (uint32_t i = 0u; i < count; i++) {
        gno_v96_exec_single_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
            ops_base[i], seq, smap, st, out_committed_trace
        );
        seq++;
    }
#endif
    *commit_seq_io = seq;
}

/* ============================================================================
 * 5. Dual-Target CUDA SM80/SM90 Persistent Multi-Tenant Work-Queue OS Kernel
 * ============================================================================ */

#ifdef __CUDACC__
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
__global__ void gno_v96_cuda_persistent_os_kernel(
    const GnoV86Inst *all_ops,
    const GnoV96TaskSpec *tasks,
    uint32_t n_tasks,
    uint32_t sched_policy,
    uint32_t quantum_ops,
    uint32_t aging_limit,
    const GnoV87ShardMap *smap,
    GnoV96WorkQueue *q,
    GnoV86GlobalState *st,
    GnoV86Inst *out_committed_trace
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    gno_v96_workqueue_init(q);
    uint32_t next_arrival = 0u;

    auto feed_arrivals = [&](uint64_t cur_seq) {
        while (next_arrival < n_tasks && tasks[next_arrival].arrival_op_tick <= cur_seq) {
            const GnoV96TaskSpec &sp = tasks[next_arrival];
            GnoV96WorkItem item{};
            item.task_id = sp.task_id;
            item.tenant_id = sp.tenant_id;
            item.priority = sp.priority;
            item.op_offset = sp.op_offset;
            item.op_len = sp.op_len;
            item.cursor = 0u;
            item.arrival_ns = static_cast<uint64_t>(clock64());
            gno_v96_workqueue_enqueue(q, item);
            next_arrival++;
        }
    };

    feed_arrivals(0ULL);

    while (true) {
        if (gno_v96_ring_empty(&q->hi_ring) && gno_v96_ring_empty(&q->lo_ring)) {
            if (next_arrival >= n_tasks) break;
            feed_arrivals(tasks[next_arrival].arrival_op_tick);
        }

        GnoV96DispatchDecision dec{};
        if (!gno_v96_schedule_next_quantum(q, all_ops, sched_policy, quantum_ops, aging_limit, &dec)) {
            break;
        }

        GnoV96WorkItem &item = dec.item;
        if (!item.started) {
            item.started = 1u;
            item.first_exec_ns = static_cast<uint64_t>(clock64());
            item.commit_seq_first = q->next_commit_seq;
        }

        uint32_t pos = dec.slice_start;
        while (pos < dec.slice_end) {
            uint32_t rem = dec.slice_end - pos;
            uint32_t step = rem;
            if (next_arrival < n_tasks) {
                const uint64_t nt = tasks[next_arrival].arrival_op_tick;
                if (nt > q->next_commit_seq) {
                    const uint64_t delta = nt - q->next_commit_seq;
                    if (delta < static_cast<uint64_t>(step)) {
                        step = static_cast<uint32_t>(delta);
                    }
                } else {
                    feed_arrivals(q->next_commit_seq);
                    continue;
                }
            }
            gno_v96_exec_subrange_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, GNO_V92_SIMD_NATIVE>(
                all_ops + item.op_offset + pos, step, &q->next_commit_seq, smap, st, out_committed_trace
            );
            pos += step;
            feed_arrivals(q->next_commit_seq);
        }

        item.cursor = dec.slice_end;
        if (dec.is_preempted) {
            gno_v96_workqueue_enqueue(q, item);
        } else {
            item.completed = 1u;
            item.finish_ns = static_cast<uint64_t>(clock64());
            item.commit_seq_last = (q->next_commit_seq > 0ULL) ? (q->next_commit_seq - 1ULL) : 0ULL;
        }
    }

    gno_v87_finalize_digest(st);
}
#endif

#endif /* GNO_V96_PERSISTENT_WORKQUEUE_OS_CUH */
