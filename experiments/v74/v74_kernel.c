/* GPU-Native OS v7.4 Kernel (`GNO-PHB16`) — Translation Unit Entry */
#include "kernel_abi_v74.h"
#include "../v73/v73_workload_posix.h"
#include "../v73/v73_arena_slab.h"

/* Reuse v7.3 workload/POSIX and Split-SoA arena slab without code duplication */
typedef V73Op V74Op;
typedef V73Workload V74Workload;
typedef DensePage73 DensePage74;
typedef ExecMeta73 ExecMeta74;
typedef SoaSlab73 SoaSlab74;
typedef PackedArena73 PackedArena74;
typedef VecRing73 VecRing74;
typedef VecCkptRec73 VecCkptRec74;
typedef CkptSlab73 CkptSlab74;
#define init_workload_v74 init_workload_v73
#define build_workload_v74 build_workload_v73
#define free_workload_v74 free_workload_v73
#define run_posix_v74 run_posix_v73
#define should_promote_v74 should_promote_v73
#define hash_bucket_v74_c hash_bucket_v73_c
#define hash_batch16_fib_high_v74 hash_batch16_fib_high_v73
#define derive_ipc_base_key74 derive_ipc_base_key73
#define pa74_init pa73_init
#define pa74_free pa73_free
#define pa74_reset pa73_reset
#define pa74_sync_dense_meta pa73_sync_dense_meta
#define pa74_copy_parent_page pa73_copy_parent_page
#define pa74_exec_put_dense_ptr pa73_exec_put_dense_ptr
#define pa74_exec_put_prehashed_impl pa73_exec_put_prehashed_impl
#define pa74_exec_put_impl pa73_exec_put_impl
#define pa74_read_with_parent_prehashed_impl pa73_read_with_parent_prehashed_impl
#define pa74_read_with_parent_impl pa73_read_with_parent_impl
#define pa74_sparse_probe_prehashed_impl pa73_sparse_probe_prehashed_impl
#define pa74_sparse_probe_impl pa73_sparse_probe_impl
#define pa74_rec_put_unique_prehashed_impl pa73_rec_put_unique_prehashed_impl
#define pa74_rec_put_unique_impl pa73_rec_put_unique_impl
#define pa74_rec_put_if_absent_prehashed_impl pa73_rec_put_if_absent_prehashed_impl
#define pa74_rec_put_if_absent_impl pa73_rec_put_if_absent_impl
#define pa74_rec_put_impl pa73_rec_put_impl
#define pa74_total_unique_dirty pa73_total_unique_dirty
#define pa74_prefetch_op_sparse pa73_prefetch_op_sparse
#define pa74_slot_rk pa73_slot_rk
#define pa74_slot_val pa73_slot_val
#define pa74_slot_epoch pa73_slot_epoch
#define ckpt74_slab_init ckpt73_slab_init
#define ckpt74_slab_free ckpt73_slab_free
#define ckpt74_slab_reset ckpt73_slab_reset
#define ckpt74_slab_ensure ckpt73_slab_ensure

#include "v74_ckpt_shared.h"
#include "v74_exec_p0.h"
#include "v74_exec_p1.h"
#include "v74_ipc_dag.h"
#include "v74_rec_phase_a.h"
#include "v74_rec_phase_b.h"

static void *persistent_worker_v74(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint64_t last_epoch = 0;
    while (1) {
        uint64_t ep = atomic_load_explicit(&g_pool74.job_epoch, memory_order_acquire);
        if (ep == last_epoch) {
            for (int spin = 0; spin < 4000; spin++) {
                ep = atomic_load_explicit(&g_pool74.job_epoch, memory_order_acquire);
                if (ep != last_epoch || atomic_load_explicit(&g_pool74.shutdown, memory_order_acquire)) break;
#if defined(__SSE2__)
                _mm_pause();
#endif
            }
            if (ep == last_epoch) {
                pthread_mutex_lock(&g_pool74.mu);
                while ((ep = atomic_load_explicit(&g_pool74.job_epoch, memory_order_acquire)) == last_epoch &&
                       !atomic_load_explicit(&g_pool74.shutdown, memory_order_acquire)) {
                    pthread_cond_wait(&g_pool74.cv, &g_pool74.mu);
                }
                pthread_mutex_unlock(&g_pool74.mu);
            }
        }
        if (atomic_load_explicit(&g_pool74.shutdown, memory_order_acquire)) break;
        last_epoch = ep;

        uint32_t aw = atomic_load_explicit(&g_pool74.active_workers, memory_order_acquire);
        if (tid < aw) {
            V74Shared *sh = g_pool74.cur_sh;
            uint32_t kind = atomic_load_explicit(&g_pool74.job_kind, memory_order_acquire);
            if (kind == 1u) {
                exec_dag_loop_v74(sh, &g_pool74.worker_arenas[tid]);
            } else if (kind == 2u) {
                while (1) {
                    uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                    if (a >= GNO_GT_NUM_ASIDS) break;
                    recover_asid_v74(sh, a, &g_pool74.worker_arenas[tid]);
                }
            }
            atomic_fetch_add_explicit(&g_pool74.workers_done, 1u, memory_order_release);
        }
    }
    return NULL;
}

static void pool73_ensure(uint32_t workers) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_GT_MAX_WORKERS) workers = GNO_GT_MAX_WORKERS;
    if (!g_pool74.initialized) {
        memset(&g_pool74, 0, sizeof(g_pool74));
        pthread_mutex_init(&g_pool74.mu, NULL);
        pthread_cond_init(&g_pool74.cv, NULL);
        for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) pa74_init(&g_pool74.gen1_bank[a]);
        for (uint32_t a = 1; a < GNO_GT_NUM_ASIDS; a++) ckpt74_slab_init(&g_pool74.ckpt_slabs[a]);
        pa74_init(&g_pool74.worker_arenas[0]);
        g_pool74.n_spawned = 1u;
        g_pool74.initialized = 1;
    }
    while (g_pool74.n_spawned < workers) {
        uint32_t tid = g_pool74.n_spawned;
        pa74_init(&g_pool74.worker_arenas[tid]);
        pthread_create(&g_pool74.threads[tid], NULL, persistent_worker_v74, (void *)(uintptr_t)tid);
        g_pool74.n_spawned++;
    }
}

void gno_gt_shutdown_v74(void) {
    if (!g_pool74.initialized) return;
    pthread_mutex_lock(&g_pool74.mu);
    atomic_store_explicit(&g_pool74.shutdown, 1, memory_order_release);
    pthread_cond_broadcast(&g_pool74.cv);
    pthread_mutex_unlock(&g_pool74.mu);
    for (uint32_t t = 1; t < g_pool74.n_spawned; t++) {
        pthread_join(g_pool74.threads[t], NULL);
        pa74_free(&g_pool74.worker_arenas[t]);
    }
    pa74_free(&g_pool74.worker_arenas[0]);
    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) pa74_free(&g_pool74.gen1_bank[a]);
    for (uint32_t a = 1; a < GNO_GT_NUM_ASIDS; a++) ckpt74_slab_free(&g_pool74.ckpt_slabs[a]);
    pthread_cond_destroy(&g_pool74.cv);
    pthread_mutex_destroy(&g_pool74.mu);
    g_pool74.initialized = 0;
    g_pool74.n_spawned = 0;
}

static void pool73_dispatch(V74Shared *sh, uint32_t workers, uint32_t kind) {
    if (workers <= 1u) {
        if (kind == 1u) {
            exec_dag_loop_v74(sh, &g_pool74.worker_arenas[0]);
        } else {
            while (1) {
                uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
                if (a >= GNO_GT_NUM_ASIDS) break;
                recover_asid_v74(sh, a, &g_pool74.worker_arenas[0]);
            }
        }
        return;
    }
    g_pool74.cur_sh = sh;
    atomic_store_explicit(&g_pool74.job_kind, kind, memory_order_relaxed);
    atomic_store_explicit(&g_pool74.active_workers, workers, memory_order_relaxed);
    atomic_store_explicit(&g_pool74.workers_done, 0u, memory_order_release);

    pthread_mutex_lock(&g_pool74.mu);
    atomic_fetch_add_explicit(&g_pool74.job_epoch, 1ULL, memory_order_release);
    pthread_cond_broadcast(&g_pool74.cv);
    pthread_mutex_unlock(&g_pool74.mu);

    if (kind == 1u) {
        exec_dag_loop_v74(sh, &g_pool74.worker_arenas[0]);
    } else {
        while (1) {
            uint32_t a = atomic_fetch_add_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
            if (a >= GNO_GT_NUM_ASIDS) break;
            recover_asid_v74(sh, a, &g_pool74.worker_arenas[0]);
        }
    }
    uint32_t need = workers - 1u;
    uint32_t spins = 0;
    while (atomic_load_explicit(&g_pool74.workers_done, memory_order_acquire) < need) {
#if defined(__SSE2__)
        _mm_pause();
#endif
        if (++spins > 512u) { sched_yield(); spins = 0; }
    }
}

static void run_v74_kernel(const V74Workload *w, const GnoGtConfig *cfg, uint32_t mode,
                           uint32_t workers, GnoGtBenchResult *res) {
    if (workers < 1u) workers = 1u;
    if (workers > GNO_GT_MAX_WORKERS) workers = GNO_GT_MAX_WORKERS;
    pool73_ensure(workers);

    uint64_t sparse_resets_before = 0, wraps_before = 0, overflows_before = 0, zeroed_before = 0;
    uint64_t dense_ep_hits_before = 0;
    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) {
        sparse_resets_before += g_pool74.gen1_bank[a].sparse_resets;
        wraps_before += g_pool74.gen1_bank[a].gen_wraps;
        overflows_before += g_pool74.gen1_bank[a].bucket_overflows;
        zeroed_before += g_pool74.gen1_bank[a].slab_zeroed_bytes;
        dense_ep_hits_before += g_pool74.gen1_bank[a].dense_epoch_fast_hits;
        g_pool74.gen1_bank[a].run_bshift_min = 64u;
        g_pool74.gen1_bank[a].run_bshift_max = 0u;
        g_pool74.gen1_bank[a].dense_meta_syncs = 0ULL;
        g_pool74.gen1_bank[a].epoch_bm_marks = 0ULL;
        g_pool74.gen1_bank[a].epoch_bm_sparse_clears = 0ULL;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_before += g_pool74.worker_arenas[t].sparse_resets;
        wraps_before += g_pool74.worker_arenas[t].gen_wraps;
        overflows_before += g_pool74.worker_arenas[t].bucket_overflows;
        zeroed_before += g_pool74.worker_arenas[t].slab_zeroed_bytes;
        dense_ep_hits_before += g_pool74.worker_arenas[t].dense_epoch_fast_hits;
        g_pool74.worker_arenas[t].run_bshift_min = 64u;
        g_pool74.worker_arenas[t].run_bshift_max = 0u;
        g_pool74.worker_arenas[t].dense_meta_syncs = 0ULL;
        g_pool74.worker_arenas[t].epoch_bm_marks = 0ULL;
        g_pool74.worker_arenas[t].epoch_bm_sparse_clears = 0ULL;
    }

    double t0 = now_us();
    void *sh_mem = NULL;
    if (posix_memalign(&sh_mem, 64u, sizeof(V74Shared)) != 0 || sh_mem == NULL) abort();
    memset(sh_mem, 0, sizeof(V74Shared));
    V74Shared *sh = (V74Shared *)sh_mem;
    sh->w = w;
    sh->cfg = *cfg;
    sh->mode = mode;
    sh->filter_gran = cfg->filter_gran;
    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) sh->gen1_pa[a] = &g_pool74.gen1_bank[a];
    for (uint32_t a = 1; a < GNO_GT_NUM_ASIDS; a++) {
        sh->chains[a] = &g_pool74.ckpt_slabs[a];
        ckpt74_slab_reset(sh->chains[a]);
    }

    uint32_t max_tx_p0 = (w->p0_len[1] + GNO_GT_TX_BATCH - 1u) / GNO_GT_TX_BATCH;
    uint32_t max_caps = max_tx_p0 * 4u + 16u;
    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) {
        sh->caps[a] = (GnoGtCapEntry *)malloc(max_caps * sizeof(GnoGtCapEntry));
    }
    for (uint32_t c = GNO_GT_GEN1_END; c < GNO_GT_NUM_ASIDS; c++) {
        vec_ring_init(&sh->rings[c], cfg->ipc_ring_bits);
    }
    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) {
        dag_enqueue_v74(sh, 0x100u | a);
    }

    pool73_dispatch(sh, workers, 1u);

    double tr0 = now_us();
    atomic_store_explicit(&sh->rec_next_asid, 1u, memory_order_relaxed);
    pool73_dispatch(sh, workers, 2u);
    double t_rec = now_us() - tr0;

    uint64_t read_xor = 0, ipc_xor = 0, rec_xor = 0, faults = 0, cap_faults = 0;
    uint64_t comm_w = 0, abort_w = 0, ipc_comm = 0, ipc_abort = 0;
    uint64_t prom_ex = 0, prom_rec = 0, pass0_skips = 0;
    uint64_t ipc_skips = 0, rec_skips = 0, slot_undos = 0, adapt_quad = 0, adapt_b16 = 0, vec_blocks = 0, exec_rvec = 0;
    uint64_t retained_b = 0, written_b = 0, compactions = 0, ckpt_allocs = 0;
    uint64_t pf_en = 0, pf_byp = 0, pf_tx_byp = 0, rec_pf_b = 0;
    uint64_t hash_fp = 0, hash_fb = 0;
    uint64_t ipc_fp_slices = 0, df_tx_batches = 0, b16_gate_trig = 0, b16_exec = 0;
    uint64_t pipe_prehash_b = 0, rec_unique_ins = 0, rec_pf_pgs = 0;
    uint64_t cmpge_fp = 0, flat_reads = 0;
    uint64_t parent_df_spec = 0, rec_b16_ms = 0, rec_rev_skips = 0, rec_ver_m4_skips = 0;
    uint64_t ipc_inc_hash_sec = 0, rec_sr_ver_pgs = 0;
    uint64_t dense_hot_batches = 0, rec_bl_commits = 0, rec_dense_rev_skips = 0, rec_ver_df_blks = 0;
    uint64_t dense_ptr_batches = 0, dense_ptr_w = 0, dense_ptr_ep_misses = 0;
    uint64_t rec_pf_dec_batches = 0, rec_pf_val_lines = 0;
    uint64_t dense_lazy_w = 0;
    uint64_t pred_dense_ops = 0, pred_dense_batches = 0, rec_pf_older_val_lines = 0;
    uint64_t perm_elide_dense_ops = 0, rec_phb_pf_blks = 0, rec_phb_hoisted_vecs = 0;
    double t_ipc = 0.0, t_ckpt = 0.0;

    for (uint32_t a = 1; a < GNO_GT_NUM_ASIDS; a++) {
        read_xor ^= sh->asid_read_xor[a];
        ipc_xor ^= sh->asid_ipc_xor[a];
        rec_xor ^= sh->asid_rec_xor[a];
        faults += sh->asid_faults[a];
        cap_faults += sh->asid_cap_faults[a];
        comm_w += sh->asid_comm_w[a];
        abort_w += sh->asid_abort_w[a];
        ipc_comm += sh->asid_ipc_comm[a];
        ipc_abort += sh->asid_ipc_abort[a];
        prom_ex += sh->asid_exec_promoted[a];
        prom_rec += sh->asid_rec_promoted[a];
        pass0_skips += sh->asid_pass0_skips[a];
        ipc_skips += sh->asid_filter_ipc_skips[a];
        rec_skips += sh->asid_filter_rec_skips[a];
        slot_undos += sh->asid_slot_undos[a];
        adapt_quad += sh->asid_adaptive_quad[a];
        adapt_b16 += sh->asid_adaptive_b16[a];
        vec_blocks += sh->asid_vec_blocks[a];
        exec_rvec += sh->asid_exec_read_vec[a];
        pf_en += sh->asid_pf_gate_enabled[a];
        pf_byp += sh->asid_pf_gate_bypassed[a];
        pf_tx_byp += sh->asid_pf_tx_bypassed[a];
        rec_pf_b += sh->asid_rec_pf_batches[a];
        hash_fp += sh->asid_hash_fastpath[a];
        hash_fb += sh->asid_hash_fallback[a];
        ipc_fp_slices += sh->asid_ipc_fastpath_slices[a];
        df_tx_batches += sh->asid_dense_free_tx_batches[a];
        b16_gate_trig += sh->asid_b16_gate_triggered[a];
        b16_exec += sh->asid_b16_executed[a];
        pipe_prehash_b += sh->asid_pipe_prehash_batches[a];
        rec_unique_ins += sh->asid_rec_unique_inserts[a];
        rec_pf_pgs += sh->asid_rec_pf_pages[a];
        cmpge_fp += sh->asid_cmpge_fastpath[a];
        flat_reads += sh->asid_flat_root_reads[a];
        parent_df_spec += sh->asid_parent_df_spec[a];
        rec_b16_ms += sh->asid_rec_batch16_multiseg[a];
        rec_rev_skips += sh->asid_rec_rev_hit_skips[a];
        rec_ver_m4_skips += sh->asid_rec_ver_m4_fast_skips[a];
        ipc_inc_hash_sec += sh->asid_ipc_inc_hash_sectors[a];
        rec_sr_ver_pgs += sh->asid_rec_sr_ver_pages[a];
        dense_hot_batches += sh->asid_dense_hot_spec_batches[a];
        rec_bl_commits += sh->asid_rec_branchless_commits[a];
        rec_dense_rev_skips += sh->asid_rec_dense_rev_skips[a];
        rec_ver_df_blks += sh->asid_rec_ver_dense_free_blks[a];
        dense_ptr_batches += sh->asid_dense_ptr_spec_batches[a];
        dense_ptr_w += sh->asid_dense_ptr_writes[a];
        dense_ptr_ep_misses += sh->asid_dense_ptr_epoch_misses[a];
        rec_pf_dec_batches += sh->asid_rec_pf_decoupled_batches[a];
        rec_pf_val_lines += sh->asid_rec_pf_val_lines[a];
        dense_lazy_w += sh->asid_dense_lazy_writes[a];
        pred_dense_ops += sh->asid_pred_dense_ops[a];
        pred_dense_batches += sh->asid_pred_dense_batches[a];
        rec_pf_older_val_lines += sh->asid_rec_pf_older_val_lines[a];
        perm_elide_dense_ops += sh->asid_perm_elide_dense_ops[a];
        rec_phb_pf_blks += sh->asid_rec_phb_pf_blks[a];
        rec_phb_hoisted_vecs += sh->asid_rec_phb_hoisted_vecs[a];
        retained_b += (uint64_t)sh->chains[a]->total_recs * 16ULL;
        written_b += sh->chains[a]->written_bytes;
        compactions += sh->chains[a]->compactions;
        ckpt_allocs += sh->chains[a]->alloc_calls;
        t_ipc += sh->asid_ipc_us[a];
        t_ckpt += sh->asid_ckpt_us[a];
    }
    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) free(sh->caps[a]);
    for (uint32_t c = GNO_GT_GEN1_END; c < GNO_GT_NUM_ASIDS; c++) vec_ring_free(&sh->rings[c]);
    free(sh);

    uint64_t sparse_resets_after = 0, wraps_after = 0, overflows_after = 0, zeroed_after = 0, hwm_max = 0;
    uint64_t dense_ep_hits_after = 0;
    uint64_t dense_meta_syncs = 0, epoch_bm_marks = 0, epoch_bm_sparse_clears = 0;
    uint32_t bshift_min = 64u, bshift_max = 0u;
    for (uint32_t a = 1; a < GNO_GT_GEN1_END; a++) {
        sparse_resets_after += g_pool74.gen1_bank[a].sparse_resets;
        wraps_after += g_pool74.gen1_bank[a].gen_wraps;
        overflows_after += g_pool74.gen1_bank[a].bucket_overflows;
        zeroed_after += g_pool74.gen1_bank[a].slab_zeroed_bytes;
        dense_ep_hits_after += g_pool74.gen1_bank[a].dense_epoch_fast_hits;
        dense_meta_syncs += g_pool74.gen1_bank[a].dense_meta_syncs;
        epoch_bm_marks += g_pool74.gen1_bank[a].epoch_bm_marks;
        epoch_bm_sparse_clears += g_pool74.gen1_bank[a].epoch_bm_sparse_clears;
        if ((uint64_t)g_pool74.gen1_bank[a].kg_hwm_bytes > hwm_max) {
            hwm_max = (uint64_t)g_pool74.gen1_bank[a].kg_hwm_bytes;
        }
        if (g_pool74.gen1_bank[a].run_bshift_min < bshift_min) bshift_min = g_pool74.gen1_bank[a].run_bshift_min;
        if (g_pool74.gen1_bank[a].run_bshift_max > bshift_max) bshift_max = g_pool74.gen1_bank[a].run_bshift_max;
    }
    for (uint32_t t = 0; t < workers; t++) {
        sparse_resets_after += g_pool74.worker_arenas[t].sparse_resets;
        wraps_after += g_pool74.worker_arenas[t].gen_wraps;
        overflows_after += g_pool74.worker_arenas[t].bucket_overflows;
        zeroed_after += g_pool74.worker_arenas[t].slab_zeroed_bytes;
        dense_ep_hits_after += g_pool74.worker_arenas[t].dense_epoch_fast_hits;
        dense_meta_syncs += g_pool74.worker_arenas[t].dense_meta_syncs;
        epoch_bm_marks += g_pool74.worker_arenas[t].epoch_bm_marks;
        epoch_bm_sparse_clears += g_pool74.worker_arenas[t].epoch_bm_sparse_clears;
        if ((uint64_t)g_pool74.worker_arenas[t].kg_hwm_bytes > hwm_max) {
            hwm_max = (uint64_t)g_pool74.worker_arenas[t].kg_hwm_bytes;
        }
        if (g_pool74.worker_arenas[t].run_bshift_min < bshift_min) bshift_min = g_pool74.worker_arenas[t].run_bshift_min;
        if (g_pool74.worker_arenas[t].run_bshift_max > bshift_max) bshift_max = g_pool74.worker_arenas[t].run_bshift_max;
    }
    if (bshift_min == 64u) bshift_min = 0u;

    double elapsed = now_us() - t0;
    double ipc_norm = t_ipc / (double)workers;
    double ckpt_norm = t_ckpt / (double)workers;
    double exec_only = elapsed - t_rec - ipc_norm - ckpt_norm;
    if (exec_only < 0.0) exec_only = 0.0;

    memset(res, 0, sizeof(*res));
    res->mode = mode;
    res->workers_used = workers;
    res->n_ops = w->n_ops;
    res->regime = w->regime;
    res->elapsed_us = elapsed;
    res->exec_us = exec_only;
    res->ipc_us = ipc_norm;
    res->ckpt_us = ckpt_norm;
    res->recover_us = t_rec;
    res->m_ops_per_sec = (elapsed > 0.0) ? ((double)w->n_ops / elapsed) : 0.0;
    res->read_xor_64 = read_xor;
    res->ipc_xor_64 = ipc_xor;
    res->recovered_xor_64 = rec_xor;
    res->retained_bytes = retained_b;
    res->written_bytes = written_b;
    res->ipc_payload_copied_bytes = 0ULL;
    res->arena_slab_bytes = (uint64_t)sizeof(SoaSlab74);
    res->pages_promoted_exec = prom_ex;
    res->pages_promoted_rec = prom_rec;
    res->ckpt_alloc_calls = ckpt_allocs;
    res->rec_pass0_skips = pass0_skips;
    res->filter_ipc_chunks_skipped = ipc_skips;
    res->filter_rec_probes_skipped = rec_skips;
    res->slot_direct_undos = slot_undos;
    res->sparse_resets = sparse_resets_after - sparse_resets_before;
    res->gen_wraps = wraps_after - wraps_before;
    res->bucket_overflows = overflows_after - overflows_before;
    res->adaptive_quad_selected = adapt_quad;
    res->adaptive_b16_selected = adapt_b16;
    res->avx512_mix_batches = vec_blocks;
    res->exec_read_vec_batches = exec_rvec;
    res->ipc_msgs_committed = ipc_comm;
    res->ipc_msgs_aborted = ipc_abort;
    res->cap_fault_cnt = cap_faults;
    res->compactions = compactions;
    res->fault_cnt = faults;
    res->committed_writes = comm_w;
    res->aborted_writes = abort_w;
    res->slab_zeroed_bytes = zeroed_after - zeroed_before;
    res->slab_hwm_max_bytes = hwm_max;
    res->pf_gate_enabled_asids = pf_en;
    res->pf_gate_bypassed_asids = pf_byp;
    res->pf_tx_bypassed = pf_tx_byp;
    res->rec_pf_batches = rec_pf_b;
    res->hash_fn_used = (uint64_t)cfg->hash_fn;
    res->hash_fastpath_dispatches = hash_fp;
    res->hash_fallback_dispatches = hash_fb;
    res->bucket_shift_min = (uint64_t)bshift_min;
    res->bucket_shift_max = (uint64_t)bshift_max;
    res->ipc_fastpath_slices = ipc_fp_slices;
    res->dense_free_tx_batches = df_tx_batches;
    res->b16_gate_triggered = b16_gate_trig;
    res->b16_asids_executed = b16_exec;
    res->pipe_prehash_batches = pipe_prehash_b;
    res->rec_unique_inserts = rec_unique_ins;
    res->rec_pf_pages = rec_pf_pgs;
    res->cmpge_fastpath_asids = cmpge_fp;
    res->flat_root_reads = flat_reads;
    res->parent_df_spec_asids = parent_df_spec;
    res->rec_batch16_multiseg_batches = rec_b16_ms;
    res->rec_rev_hit_skips = rec_rev_skips;
    res->rec_ver_m4_fast_skips = rec_ver_m4_skips;
    res->dense_epoch_fast_hits = dense_ep_hits_after - dense_ep_hits_before;
    res->ipc_inc_hash_sectors = ipc_inc_hash_sec;
    res->rec_sr_ver_pages = rec_sr_ver_pgs;
    res->dense_hot_spec_batches = dense_hot_batches;
    res->rec_branchless_commits = rec_bl_commits;
    res->rec_dense_rev_skips = rec_dense_rev_skips;
    res->rec_ver_dense_free_blks = rec_ver_df_blks;
    res->dense_ptr_spec_batches = dense_ptr_batches;
    res->dense_ptr_writes = dense_ptr_w;
    res->dense_ptr_epoch_misses = dense_ptr_ep_misses;
    res->rec_pf_decoupled_batches = rec_pf_dec_batches;
    res->rec_pf_val_lines = rec_pf_val_lines;
    res->dense_lazy_writes = dense_lazy_w;
    res->dense_meta_syncs = dense_meta_syncs;
    res->epoch_bm_marks = epoch_bm_marks;
    res->epoch_bm_sparse_clears = epoch_bm_sparse_clears;
    res->pred_dense_ops = pred_dense_ops;
    res->pred_dense_batches = pred_dense_batches;
    res->rec_pf_older_val_lines = rec_pf_older_val_lines;
    res->perm_elide_dense_ops = perm_elide_dense_ops;
    res->rec_phb_pf_blks = rec_phb_pf_blks;
    res->rec_phb_hoisted_vecs = rec_phb_hoisted_vecs;
}

int gno_gt_run_bench_v74(uint32_t mode, uint32_t workers, uint32_t n_ops, uint32_t regime,
                         uint32_t seed, const GnoGtConfig *cfg, GnoGtBenchResult *out) {
    V74Workload w;
    build_workload_v74(&w, n_ops, regime, seed);
    if (mode == GNO_GT_MODE_POSIX) {
        run_posix_v74(&w, out);
    } else {
        run_v74_kernel(&w, cfg, mode, workers, out);
    }
    free_workload_v74(&w);
    return 0;
}
