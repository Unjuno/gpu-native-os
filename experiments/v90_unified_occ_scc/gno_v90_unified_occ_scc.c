/* Modularized translation unit: compiler & wave executor in local .inc files */
#include "gno_v90_scc_compiler.inc"
#include "gno_v90_occ_wave.inc"

/* =========================================================================
 * Apply Ordered TxLog Memory Ops (STORE / ATOMIC_ADD / ATOMIC_XOR)
 * ========================================================================= */
static inline void apply_tx_ops(const TxLog *lg, uint64_t *mem, uint32_t *comm_wr_gen, uint32_t gen, uint32_t *any_write) {
    for (uint32_t o = 0u; o < lg->n_ops; o++) {
        uint32_t a = lg->op_addr[o];
        uint8_t  k = lg->op_kind[o];
        if (k == TX_OP_STORE)           mem[a]  = lg->op_val[o];
        else if (k == TX_OP_ATOMIC_ADD) mem[a] += lg->op_val[o];
        else if (k == TX_OP_ATOMIC_XOR) mem[a] ^= lg->op_val[o];
        if (comm_wr_gen) comm_wr_gen[a] = gen;
        if (any_write)   *any_write = 1u;
    }
}

/* Prefix-commit validator (v8.5 & load-tainted fallback) */
static uint32_t validate_and_commit_prefix(
    const TxLog *tx_w,
    uint32_t W,
    uint64_t *mem,
    uint32_t *comm_wr_gen,
    uint32_t mem_words,
    uint32_t *cur_gen_io,
    int *first_overflow_out
) {
    *first_overflow_out = 0;
    (*cur_gen_io)++;
    if (*cur_gen_io == 0u) {
        memset(comm_wr_gen, 0, (size_t)mem_words * sizeof(uint32_t));
        *cur_gen_io = 1u;
    }
    uint32_t gen = *cur_gen_io;
    uint32_t any_write = 0u;
    uint32_t commit_cnt = 0u;

    for (uint32_t i = 0u; i < W; i++) {
        const TxLog *lg = &tx_w[i];
        if (lg->op_overflow) {
            if (i == 0u) *first_overflow_out = 1;
            break;
        }
        if (lg->read_overflow && any_write) break;
        int conflict = 0;
        for (uint32_t r = 0u; r < lg->n_reads; r++) {
            if (comm_wr_gen[lg->r_addr[r]] == gen) { conflict = 1; break; }
        }
        if (conflict) break;
        apply_tx_ops(lg, mem, comm_wr_gen, gen, &any_write);
        commit_cnt++;
    }
    return commit_cnt;
}

/* 3-Channel Generation-Stamped OOO Independent-Set Validator */
static uint32_t validate_and_commit_indep_set(
    const TxLog *tx_w,
    uint32_t W,
    uint64_t *mem,
    WaveWorkspace *ws,
    uint32_t mem_words,
    uint32_t *cur_gen_io,
    int *first_overflow_out,
    uint32_t *out_ooo_commits
) {
    *first_overflow_out = 0;
    (*cur_gen_io)++;
    if (*cur_gen_io == 0u) {
        memset(ws->comm_wr_gen,  0, (size_t)mem_words * sizeof(uint32_t));
        memset(ws->abort_rd_gen, 0, (size_t)mem_words * sizeof(uint32_t));
        memset(ws->abort_wr_gen, 0, (size_t)mem_words * sizeof(uint32_t));
        *cur_gen_io = 1u;
    }
    uint32_t gen = *cur_gen_io;
    uint32_t *comm_wr_gen   = ws->comm_wr_gen;
    uint32_t *abort_rd_gen  = ws->abort_rd_gen;
    uint32_t *abort_wr_gen  = ws->abort_wr_gen;
    uint8_t  *abort_wr_kind = ws->abort_wr_kind;
    uint8_t  *comm_flags    = ws->comm_flags;

    uint32_t any_comm_write = 0u;
    uint32_t any_abort_write = 0u;
    uint32_t any_abort_rd_ovf = 0u;
    uint32_t any_abort_op_ovf = 0u;
    uint32_t seen_abort = 0u;
    uint32_t commit_cnt = 0u;

    for (uint32_t i = 0u; i < W; i++) {
        const TxLog *lg = &tx_w[i];
        int conflict = 0;

        if (lg->op_overflow) {
            if (i == 0u) { *first_overflow_out = 1; comm_flags[0] = 0u; return 0u; }
            conflict = 1;
        }
        if (!conflict && lg->read_overflow && (any_comm_write || any_abort_write)) conflict = 1;
        if (!conflict && any_abort_op_ovf && (lg->n_reads > 0u || lg->n_ops > 0u)) conflict = 1;
        if (!conflict && any_abort_rd_ovf && lg->n_ops > 0u) conflict = 1;

        for (uint32_t r = 0u; !conflict && r < lg->n_reads; r++) {
            uint32_t a = lg->r_addr[r];
            if (comm_wr_gen[a] == gen || abort_wr_gen[a] == gen) conflict = 1;
        }

        for (uint32_t o = 0u; !conflict && o < lg->n_ops; o++) {
            uint32_t a = lg->op_addr[o];
            uint8_t  k = lg->op_kind[o];
            if (abort_rd_gen[a] == gen) { conflict = 1; break; }
            if (abort_wr_gen[a] == gen) {
                uint8_t ak = abort_wr_kind[a];
                if (k == TX_OP_STORE)                                      conflict = 1;
                else if (k == TX_OP_ATOMIC_ADD && ak != ABORT_KIND_ADD_ONLY) conflict = 1;
                else if (k == TX_OP_ATOMIC_XOR && ak != ABORT_KIND_XOR_ONLY) conflict = 1;
            }
        }

        if (!conflict) {
            apply_tx_ops(lg, mem, comm_wr_gen, gen, &any_comm_write);
            comm_flags[i] = 1u;
            commit_cnt++;
            if (seen_abort) (*out_ooo_commits)++;
        } else {
            comm_flags[i] = 0u;
            seen_abort = 1u;
            if (lg->read_overflow) any_abort_rd_ovf = 1u;
            if (lg->op_overflow)   any_abort_op_ovf = 1u;
            for (uint32_t r = 0u; r < lg->n_reads; r++) abort_rd_gen[lg->r_addr[r]] = gen;
            for (uint32_t o = 0u; o < lg->n_ops; o++) {
                uint32_t a = lg->op_addr[o];
                uint8_t  k = lg->op_kind[o];
                uint8_t want = (k == TX_OP_ATOMIC_ADD) ? ABORT_KIND_ADD_ONLY :
                               (k == TX_OP_ATOMIC_XOR ? ABORT_KIND_XOR_ONLY : ABORT_KIND_NON_COMM);
                if (abort_wr_gen[a] != gen) {
                    abort_wr_gen[a]  = gen;
                    abort_wr_kind[a] = want;
                } else if (abort_wr_kind[a] != want) {
                    abort_wr_kind[a] = ABORT_KIND_NON_COMM;
                }
                any_abort_write = 1u;
            }
        }
    }
    return commit_cnt;
}

static uint64_t hash_state_mem(const uint64_t *S, const uint32_t *pc, const uint64_t *mem, uint32_t B, uint32_t mem_words) {
    uint64_t h = 0x517CC1B727220A95ULL;
    for (uint32_t r = 0u; r < GNO_V90_CONST_LANE; r++) {
        const uint64_t *row = S + (size_t)r * B;
        for (uint32_t b = 0u; b < B; b++) {
            uint64_t x = row[b] ^ ((uint64_t)r * 0x9E3779B97F4A7C15ULL + (uint64_t)b * 0xBF58476D1CE4E5B9ULL);
            h ^= x;
            h = (h << 13) | (h >> 51);
            h *= 0x94D049BB133111EBULL;
        }
    }
    for (uint32_t b = 0u; b < B; b++) {
        h ^= ((uint64_t)pc[b] + 0xD1B54A32D192ED03ULL * (uint64_t)(b + 1u));
        h = (h << 7) | (h >> 57);
    }
    for (uint32_t w = 0u; w < mem_words; w++) {
        h ^= mem[w] + 0x9E3779B97F4A7C15ULL * (uint64_t)(w + 1u);
        h = (h << 11) | (h >> 53);
        h *= 0xBF58476D1CE4E5B9ULL;
    }
    return h;
}

/* =========================================================================
 * Main Entry Point
 * ========================================================================= */
int gno_v90_run_unified_occ_scc(
    const GnoV90Instr *instrs,
    uint32_t n_instrs,
    const GnoV90BlockDesc *blocks,
    uint32_t n_blocks,
    const uint32_t *init_pc,
    const uint32_t *init_loop_cnt,
    uint32_t batch_size,
    uint32_t mem_words,
    uint32_t max_steps,
    uint32_t mode,
    const GnoV90Policy *policy,
    uint32_t seed,
    GnoV90BenchResult *out
) {
    if (!instrs || !blocks || !init_pc || !out || n_blocks == 0u || n_blocks > GNO_V90_MAX_BLOCKS || batch_size == 0u) {
        return -1;
    }
    if (mem_words == 0u || (mem_words & (mem_words - 1u)) != 0u) return -2;
    (void)n_instrs;

    GnoV90Policy pol;
    if (policy) {
        pol = *policy;
    } else {
        pol.density_thresh_permille = 350u;
        pol.min_blk_instr_for_fuse  = 8u;
        pol.min_t_for_dyadic        = 2u;
        pol.init_window             = 128u;
        pol.min_window              = 16u;
        pol.headroom_permille       = 1500u;
        pol.grow_permille           = 2000u;
        pol.serial_fallback_thresh  = 12u;
        pol.enable_prefix_hoist     = 1u;
        pol.indep_init_window       = 512u;
        pol.indep_shrink_permille   = 400u;
        pol.enable_blind_fastpath   = 1u;
        pol.enable_scc_ir           = 1u;
        pol.max_gather_amp_milli    = 2500u;
        pol.enable_flow_taint       = 1u;
    }
    if (pol.min_window == 0u) pol.min_window = 8u;
    if (pol.init_window < pol.min_window) pol.init_window = pol.min_window;
    if (pol.indep_init_window < pol.min_window) pol.indep_init_window = pol.min_window;
    if (pol.headroom_permille < 1000u) pol.headroom_permille = 1000u;
    if (pol.grow_permille < 1000u) pol.grow_permille = 1000u;
    if (pol.min_t_for_dyadic < 2u) pol.min_t_for_dyadic = 2u;

    const uint32_t B = batch_size;
    const uint32_t mem_mask = mem_words - 1u;

    uint64_t *S   = (uint64_t *)malloc((size_t)GNO_V90_DIM * B * sizeof(uint64_t));
    uint64_t *mem = (uint64_t *)malloc((size_t)mem_words * sizeof(uint64_t));
    uint32_t *pc  = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    if (!S || !mem || !pc) { free(S); free(mem); free(pc); return -3; }

    uint64_t rng = 0x123456789ABCDEF0ULL ^ ((uint64_t)seed * 0x9E3779B97F4A7C15ULL);
    for (uint32_t r = 0u; r < GNO_V90_CONST_LANE; r++) {
        uint64_t *row = S + (size_t)r * B;
        for (uint32_t b = 0u; b < B; b++) row[b] = splitmix64_next(&rng);
    }
    for (uint32_t b = 0u; b < B; b++) S[(size_t)GNO_V90_CONST_LANE * B + b] = 1ULL;
    if (init_loop_cnt) {
        for (uint32_t b = 0u; b < B; b++) S[b] = (uint64_t)init_loop_cnt[b];
    }
    for (uint32_t w = 0u; w < mem_words; w++) mem[w] = splitmix64_next(&rng);
    memcpy(pc, init_pc, (size_t)B * sizeof(uint32_t));

    memset(out, 0, sizeof(*out));
    out->mode_requested = mode;
    out->n_blocks       = n_blocks;
    out->batch_size     = B;
    out->mem_words      = mem_words;
    out->max_steps      = max_steps;
    out->avx512_active  = GNO_V90_HAS_AVX512;

    double t_start = now_us();

    int use_scc_ir    = (mode == GNO_V90_MODE_UNIFIED_V90 || mode == GNO_V90_MODE_AUTO) ? (pol.enable_scc_ir ? 1 : 0) : 0;
    int use_flow_taint = (mode == GNO_V90_MODE_UNIFIED_V90 || mode == GNO_V90_MODE_AUTO) ? (pol.enable_flow_taint ? 1 : 0) : 0;

    CompiledBlock *cblocks = NULL;
    uint64_t global_live_mask = 0ULL;
    uint64_t global_dirty_mask = 0ULL;
    uint8_t  has_any_mem = 0u;
    uint8_t  has_any_load = 0u;
    uint8_t  has_any_store = 0u;
    uint8_t  has_pure_reg_block = 0u;
    uint8_t  has_any_cycle = 0u;
    uint8_t  block_has_mem[GNO_V90_MAX_BLOCKS];
    memset(block_has_mem, 0, sizeof(block_has_mem));

    uint32_t taint_v86 = 0u;
    uint32_t taint_v90 = 0u;
    uint32_t addr_load_tainted = 0u;
    uint32_t max_amp_seen = 1000u;
    uint32_t max_act_dim_seen = 0u;

    if (mode != GNO_V90_MODE_SCALAR_SERIAL) {
        cblocks = (CompiledBlock *)calloc(n_blocks, sizeof(CompiledBlock));
        if (!cblocks) { free(S); free(mem); free(pc); return -3; }
        for (uint32_t k = 0u; k < n_blocks; k++) {
            compile_block(instrs, &blocks[k], &pol, use_scc_ir, &cblocks[k], &max_amp_seen, &max_act_dim_seen);
            global_live_mask  |= cblocks[k].read_mask | cblocks[k].dirty_mask;
            global_dirty_mask |= cblocks[k].dirty_mask;
            block_has_mem[k] = cblocks[k].has_mem_op;
            if (cblocks[k].has_mem_op)   has_any_mem = 1u;
            if (cblocks[k].has_load_op)  has_any_load = 1u;
            if (cblocks[k].has_store_op) has_any_store = 1u;
            if (!cblocks[k].has_mem_op)  has_pure_reg_block = 1u;
        }
        detect_multiblock_affine_cycles(instrs, blocks, n_blocks, cblocks);
        for (uint32_t k = 0u; k < n_blocks; k++) {
            if (cblocks[k].is_cycle_entry) has_any_cycle = 1u;
        }
        taint_v86 = analyze_addr_load_taint_v86(instrs, blocks, n_blocks, has_any_mem);
        taint_v90 = analyze_addr_load_taint_v90(instrs, blocks, n_blocks, block_has_mem, has_any_mem);
        addr_load_tainted = use_flow_taint ? taint_v90 : taint_v86;
        global_live_mask  &= ~(1ULL << GNO_V90_CONST_LANE);
        global_dirty_mask &= ~(1ULL << GNO_V90_CONST_LANE);
    }

    uint32_t sel_mode = mode;
    if (mode == GNO_V90_MODE_AUTO) {
        if (!has_any_store) {
            sel_mode = GNO_V90_MODE_OCC_FIXED_FULL;
        } else if (!has_any_load && pol.enable_blind_fastpath) {
            sel_mode = GNO_V90_MODE_UNIFIED_V90;
        } else if (!addr_load_tainted) {
            sel_mode = GNO_V90_MODE_UNIFIED_V90;
        } else {
            sel_mode = GNO_V90_MODE_OCC_PREFIX_V85;
        }
    }
    out->mode_selected         = sel_mode;
    out->addr_load_tainted_v86 = taint_v86;
    out->addr_load_tainted_v90 = taint_v90;
    out->addr_load_tainted     = addr_load_tainted;

    double t_after_compile = now_us();
    out->compile_us = t_after_compile - t_start;

    uint32_t waves = 0u;
    uint32_t supersteps = 0u;
    uint32_t cycle_collapses = 0u;
    uint32_t max_cycle_len = 0u;
    uint32_t scc_fused_applies = 0u;
    uint32_t scc_staged_applies = 0u;
    uint32_t ooo_commits = 0u;
    uint32_t serial_fallback_tx = 0u;
    uint64_t total_spec_execs = 0ULL;
    uint64_t total_aborts = 0ULL;
    uint64_t total_instr_execs = 0ULL;
    uint64_t total_mem_ops = 0ULL;
    double   phase0_us = 0.0;
    double   exec_us_acc = 0.0;
    double   commit_us_acc = 0.0;

    int is_indep_mode = (sel_mode == GNO_V90_MODE_OCC_INDEP_V86 || sel_mode == GNO_V90_MODE_UNIFIED_V90);

    if (sel_mode == GNO_V90_MODE_SCALAR_SERIAL) {
        double te0 = now_us();
        for (uint32_t b = 0u; b < B; b++) {
            exec_single_context_direct(instrs, blocks, n_blocks, S, pc, b, B, mem, mem_mask, 0u, max_steps,
                                       &total_instr_execs, &total_mem_ops);
        }
        exec_us_acc = now_us() - te0;
        waves = B;
        total_spec_execs = B;
    } else if (!has_any_store) {
        WaveWorkspace ws;
        if (alloc_wave_workspace(&ws, B, mem_words) != 0) {
            free_wave_workspace(&ws); free_compiled_blocks(cblocks, n_blocks);
            free(S); free(mem); free(pc); return -4;
        }
        double te0 = now_us();
        memset(ws.steps_w, 0, (size_t)B * sizeof(uint32_t));
        for (uint32_t i = 0u; i < B; i++) {
            ws.tx_w[i].n_reads = 0u; ws.tx_w[i].n_ops = 0u;
            ws.tx_w[i].read_overflow = 0u; ws.tx_w[i].op_overflow = 0u;
        }
        run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, S, ws.Sw_tmp, pc, ws.steps_w, ws.tx_w,
                               B, mem, mem_mask, max_steps, &pol, use_scc_ir, 0, &ws,
                               &supersteps, &cycle_collapses, &max_cycle_len,
                               &scc_fused_applies, &scc_staged_applies, &max_amp_seen, &max_act_dim_seen,
                               &total_instr_execs, &total_mem_ops);
        exec_us_acc = now_us() - te0;
        waves = 1u;
        total_spec_execs = B;
        free_wave_workspace(&ws);
    } else if (is_indep_mode && !has_any_load && pol.enable_blind_fastpath) {
        out->used_blind_fastpath = 1u;
        WaveWorkspace ws;
        if (alloc_wave_workspace(&ws, B, mem_words) != 0) {
            free_wave_workspace(&ws); free_compiled_blocks(cblocks, n_blocks);
            free(S); free(mem); free(pc); return -4;
        }
        const uint32_t tile_cap = (B <= 256u) ? B : 256u;
        for (uint32_t base = 0u; base < B; base += tile_cap) {
            uint32_t W = (base + tile_cap <= B) ? tile_cap : (B - base);
            double te0 = now_us();
            uint64_t lm = global_live_mask;
            while (lm) {
                uint32_t r = (uint32_t)__builtin_ctzll(lm);
                lm &= lm - 1ULL;
                memcpy(ws.Sw + (size_t)r * W, S + (size_t)r * B + base, (size_t)W * sizeof(uint64_t));
            }
            memcpy(ws.pc_w, pc + base, (size_t)W * sizeof(uint32_t));
            memset(ws.steps_w, 0, (size_t)W * sizeof(uint32_t));
            for (uint32_t i = 0u; i < W; i++) {
                ws.tx_w[i].n_reads = 0u; ws.tx_w[i].n_ops = 0u;
                ws.tx_w[i].read_overflow = 0u; ws.tx_w[i].op_overflow = 0u;
            }
            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, ws.Sw, ws.Sw_tmp, ws.pc_w, ws.steps_w, ws.tx_w,
                                   W, mem, mem_mask, max_steps, &pol, use_scc_ir, 0, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len,
                                   &scc_fused_applies, &scc_staged_applies, &max_amp_seen, &max_act_dim_seen,
                                   &total_instr_execs, &total_mem_ops);
            double te1 = now_us();
            exec_us_acc += (te1 - te0);
            for (uint32_t i = 0u; i < W; i++) apply_tx_ops(&ws.tx_w[i], mem, NULL, 0u, NULL);
            uint64_t dm = global_dirty_mask;
            while (dm) {
                uint32_t r = (uint32_t)__builtin_ctzll(dm);
                dm &= dm - 1ULL;
                memcpy(S + (size_t)r * B + base, ws.Sw + (size_t)r * W, (size_t)W * sizeof(uint64_t));
            }
            memcpy(pc + base, ws.pc_w, (size_t)W * sizeof(uint32_t));
            commit_us_acc += (now_us() - te1);
        }
        waves = 1u;
        total_spec_execs = B;
        free_wave_workspace(&ws);
    } else if (is_indep_mode && !addr_load_tainted) {
        out->used_indep_set = 1u;
        WaveWorkspace ws;
        if (alloc_wave_workspace(&ws, B, mem_words) != 0) {
            free_wave_workspace(&ws); free_compiled_blocks(cblocks, n_blocks);
            free(S); free(mem); free(pc); return -4;
        }

        if (pol.enable_prefix_hoist && has_pure_reg_block) {
            double tp0 = now_us();
            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, S, ws.Sw_tmp, pc, ws.steps_ckpt, ws.tx_w,
                                   B, mem, mem_mask, max_steps, &pol, use_scc_ir, 1, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len,
                                   &scc_fused_applies, &scc_staged_applies, &max_amp_seen, &max_act_dim_seen,
                                   &total_instr_execs, &total_mem_ops);
            phase0_us = now_us() - tp0;
        }

        uint32_t rem = B;
        for (uint32_t i = 0u; i < B; i++) ws.active_ids[i] = i;
        uint32_t mem_cap = (mem_words / 2u);
        if (mem_cap < pol.min_window) mem_cap = pol.min_window;
        uint32_t cur_W = pol.indep_init_window;
        if (cur_W > mem_cap) cur_W = mem_cap;
        if (cur_W > B) cur_W = B;
        uint32_t cur_gen = 0u;
        uint32_t low_commit_streak = 0u;
        /* Work-weighted fallback: heavy cycles keep SIMD waves longer */
        uint32_t eff_fb_thresh = pol.serial_fallback_thresh;
        if (use_scc_ir && has_any_cycle && eff_fb_thresh > 4u) eff_fb_thresh = 4u;

        while (rem > 0u) {
            if (eff_fb_thresh > 0u && low_commit_streak >= 2u) {
                double te0 = now_us();
                for (uint32_t i = 0u; i < rem; i++) {
                    uint32_t b = ws.active_ids[i];
                    exec_single_context_direct(instrs, blocks, n_blocks, S, pc, b, B, mem, mem_mask,
                                               ws.steps_ckpt[b], max_steps, &total_instr_execs, &total_mem_ops);
                }
                exec_us_acc += (now_us() - te0);
                serial_fallback_tx += rem;
                total_spec_execs += rem;
                waves += 1u;
                rem = 0u;
                break;
            }

            uint32_t W = (cur_W < rem) ? cur_W : rem;
            if (W == 0u) W = 1u;
            waves++;
            total_spec_execs += W;

            double te0 = now_us();
            uint64_t lm = global_live_mask;
            while (lm) {
                uint32_t r = (uint32_t)__builtin_ctzll(lm);
                lm &= lm - 1ULL;
                const uint64_t *src_r = S + (size_t)r * B;
                uint64_t *dst_r = ws.Sw + (size_t)r * W;
                for (uint32_t i = 0u; i < W; i++) dst_r[i] = src_r[ws.active_ids[i]];
            }
            for (uint32_t i = 0u; i < W; i++) {
                uint32_t b = ws.active_ids[i];
                ws.pc_w[i] = pc[b];
                ws.steps_w[i] = ws.steps_ckpt[b];
                ws.tx_w[i].n_reads = 0u; ws.tx_w[i].n_ops = 0u;
                ws.tx_w[i].read_overflow = 0u; ws.tx_w[i].op_overflow = 0u;
            }

            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, ws.Sw, ws.Sw_tmp, ws.pc_w, ws.steps_w, ws.tx_w,
                                   W, mem, mem_mask, max_steps, &pol, use_scc_ir, 0, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len,
                                   &scc_fused_applies, &scc_staged_applies, &max_amp_seen, &max_act_dim_seen,
                                   &total_instr_execs, &total_mem_ops);
            double te1 = now_us();
            exec_us_acc += (te1 - te0);

            int first_ovf = 0;
            uint32_t commit_cnt = validate_and_commit_indep_set(
                ws.tx_w, W, mem, &ws, mem_words, &cur_gen, &first_ovf, &ooo_commits);

            if (first_ovf) {
                uint32_t b0 = ws.active_ids[0];
                exec_single_context_direct(instrs, blocks, n_blocks, S, pc, b0, B, mem, mem_mask,
                                           ws.steps_ckpt[b0], max_steps, &total_instr_execs, &total_mem_ops);
                ws.comm_flags[0] = 1u;
                commit_cnt = 1u;
            } else if (commit_cnt > 0u) {
                uint32_t n_c = 0u;
                uint32_t *c_src = ws.sorted_idx;
                uint32_t *c_dst = ws.act_idx;
                for (uint32_t i = 0u; i < W; i++) {
                    if (ws.comm_flags[i]) {
                        uint32_t b = ws.active_ids[i];
                        c_src[n_c] = i;
                        c_dst[n_c] = b;
                        pc[b] = ws.pc_w[i];
                        n_c++;
                    }
                }
                uint64_t dm = global_dirty_mask;
                while (dm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(dm);
                    dm &= dm - 1ULL;
                    uint64_t *dst_r = S + (size_t)r * B;
                    const uint64_t *src_r = ws.Sw + (size_t)r * W;
                    for (uint32_t j = 0u; j < n_c; j++) dst_r[c_dst[j]] = src_r[c_src[j]];
                }
            }

            uint32_t aborts = W - commit_cnt;
            total_aborts += aborts;

            uint32_t new_rem = 0u;
            for (uint32_t i = 0u; i < W; i++) {
                if (!ws.comm_flags[i]) ws.active_ids[new_rem++] = ws.active_ids[i];
            }
            for (uint32_t i = W; i < rem; i++) {
                ws.active_ids[new_rem++] = ws.active_ids[i];
            }
            rem = new_rem;
            commit_us_acc += (now_us() - te1);

            if (eff_fb_thresh > 0u && commit_cnt < eff_fb_thresh && W >= pol.min_window) {
                low_commit_streak++;
            } else {
                low_commit_streak = 0u;
            }

            if (aborts == 0u) {
                uint64_t grown = ((uint64_t)cur_W * pol.grow_permille) / 1000ULL;
                if (grown < (uint64_t)cur_W + 16ULL) grown = (uint64_t)cur_W + 16ULL;
                if (grown > (uint64_t)B) grown = (uint64_t)B;
                cur_W = (uint32_t)grown;
            } else if ((uint64_t)commit_cnt * 1000ULL < (uint64_t)W * pol.indep_shrink_permille) {
                uint64_t next_w = ((uint64_t)commit_cnt * pol.headroom_permille) / 1000ULL;
                if (next_w < (uint64_t)pol.min_window) next_w = (uint64_t)pol.min_window;
                if (next_w > (uint64_t)B) next_w = (uint64_t)B;
                cur_W = (uint32_t)next_w;
            }
        }
        free_wave_workspace(&ws);
    } else {
        /* Prefix-commit OCC wave path (FIXED_FULL or PREFIX_V85 / load-tainted fallback) */
        WaveWorkspace ws;
        if (alloc_wave_workspace(&ws, B, mem_words) != 0) {
            free_wave_workspace(&ws); free_compiled_blocks(cblocks, n_blocks);
            free(S); free(mem); free(pc); return -4;
        }
        int use_aimd  = (sel_mode != GNO_V90_MODE_OCC_FIXED_FULL);
        int use_hoist = (use_aimd && pol.enable_prefix_hoist && has_pure_reg_block);

        if (use_hoist) {
            double tp0 = now_us();
            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, S, ws.Sw_tmp, pc, ws.steps_ckpt, ws.tx_w,
                                   B, mem, mem_mask, max_steps, &pol, use_scc_ir, 1, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len,
                                   &scc_fused_applies, &scc_staged_applies, &max_amp_seen, &max_act_dim_seen,
                                   &total_instr_execs, &total_mem_ops);
            phase0_us = now_us() - tp0;
        }

        uint32_t committed = 0u;
        uint32_t cur_W = use_aimd ? ((pol.init_window < B) ? pol.init_window : B) : B;
        uint32_t cur_gen = 0u;
        uint32_t low_commit_streak = 0u;

        while (committed < B) {
            uint32_t rem = B - committed;
            if (use_aimd && pol.serial_fallback_thresh > 0u && low_commit_streak >= 2u) {
                double te0 = now_us();
                for (uint32_t b = committed; b < B; b++) {
                    exec_single_context_direct(instrs, blocks, n_blocks, S, pc, b, B, mem, mem_mask,
                                               ws.steps_ckpt[b], max_steps, &total_instr_execs, &total_mem_ops);
                }
                exec_us_acc += (now_us() - te0);
                serial_fallback_tx += rem;
                total_spec_execs += rem;
                waves += 1u;
                committed = B;
                break;
            }

            uint32_t W = use_aimd ? ((cur_W < rem) ? cur_W : rem) : rem;
            if (W == 0u) W = 1u;
            waves++;
            total_spec_execs += W;

            double te0 = now_us();
            uint64_t lm = global_live_mask;
            while (lm) {
                uint32_t r = (uint32_t)__builtin_ctzll(lm);
                lm &= lm - 1ULL;
                memcpy(ws.Sw + (size_t)r * W, S + (size_t)r * B + committed, (size_t)W * sizeof(uint64_t));
            }
            memcpy(ws.pc_w, pc + committed, (size_t)W * sizeof(uint32_t));
            memcpy(ws.steps_w, ws.steps_ckpt + committed, (size_t)W * sizeof(uint32_t));
            for (uint32_t i = 0u; i < W; i++) {
                ws.tx_w[i].n_reads = 0u; ws.tx_w[i].n_ops = 0u;
                ws.tx_w[i].read_overflow = 0u; ws.tx_w[i].op_overflow = 0u;
            }

            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, ws.Sw, ws.Sw_tmp, ws.pc_w, ws.steps_w, ws.tx_w,
                                   W, mem, mem_mask, max_steps, &pol, use_scc_ir, 0, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len,
                                   &scc_fused_applies, &scc_staged_applies, &max_amp_seen, &max_act_dim_seen,
                                   &total_instr_execs, &total_mem_ops);
            double te1 = now_us();
            exec_us_acc += (te1 - te0);

            int first_ovf = 0;
            uint32_t commit_cnt = validate_and_commit_prefix(ws.tx_w, W, mem, ws.comm_wr_gen, mem_words, &cur_gen, &first_ovf);
            if (first_ovf) {
                exec_single_context_direct(instrs, blocks, n_blocks, S, pc, committed, B, mem, mem_mask,
                                           ws.steps_ckpt[committed], max_steps, &total_instr_execs, &total_mem_ops);
                commit_cnt = 1u;
            } else if (commit_cnt > 0u) {
                uint64_t dm = global_dirty_mask;
                while (dm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(dm);
                    dm &= dm - 1ULL;
                    memcpy(S + (size_t)r * B + committed, ws.Sw + (size_t)r * W, (size_t)commit_cnt * sizeof(uint64_t));
                }
                memcpy(pc + committed, ws.pc_w, (size_t)commit_cnt * sizeof(uint32_t));
            }
            commit_us_acc += (now_us() - te1);

            uint32_t aborts = W - commit_cnt;
            total_aborts += aborts;
            committed += commit_cnt;

            if (use_aimd) {
                if (pol.serial_fallback_thresh > 0u && commit_cnt < pol.serial_fallback_thresh && W >= pol.min_window) {
                    low_commit_streak++;
                } else {
                    low_commit_streak = 0u;
                }
                if (aborts == 0u) {
                    uint64_t grown = ((uint64_t)cur_W * pol.grow_permille) / 1000ULL;
                    if (grown < (uint64_t)cur_W + 16ULL) grown = (uint64_t)cur_W + 16ULL;
                    if (grown > (uint64_t)B) grown = (uint64_t)B;
                    cur_W = (uint32_t)grown;
                } else {
                    uint64_t next_w = ((uint64_t)commit_cnt * pol.headroom_permille) / 1000ULL;
                    if (next_w < (uint64_t)pol.min_window) next_w = (uint64_t)pol.min_window;
                    if (next_w > (uint64_t)B) next_w = (uint64_t)B;
                    cur_W = (uint32_t)next_w;
                }
            }
        }
        free_wave_workspace(&ws);
    }

    double t_end = now_us();
    double total_us = t_end - t_start;
    if (total_us < 1e-6) total_us = 1e-6;

    out->scc_fused_applies         = scc_fused_applies;
    out->scc_staged_applies        = scc_staged_applies;
    out->max_gather_amp_milli_seen = max_amp_seen;
    out->max_scc_active_dim        = max_act_dim_seen;
    out->waves                     = waves;
    out->supersteps                = supersteps;
    out->cycle_collapses           = cycle_collapses;
    out->max_cycle_len_collapsed   = max_cycle_len;
    out->committed_tx              = B;
    out->ooo_commits               = ooo_commits;
    out->serial_fallback_tx        = serial_fallback_tx;
    out->total_spec_execs          = total_spec_execs;
    out->total_aborts              = total_aborts;
    out->total_instr_execs         = total_instr_execs;
    out->total_mem_ops             = total_mem_ops;
    out->recompute_ratio           = (B > 0u) ? ((double)total_aborts / (double)B) : 0.0;
    out->avg_window_size           = (waves > 0u) ? ((double)total_spec_execs / (double)waves) : (double)B;
    out->phase0_us                 = phase0_us;
    out->exec_us                   = exec_us_acc;
    out->commit_us                 = commit_us_acc;
    out->total_us                  = total_us;
    out->m_committed_tx_per_sec    = ((double)B / total_us);
    out->g_eff_ops_per_sec         = ((double)total_instr_execs / (total_us * 1e3));
    out->state_xor_64              = hash_state_mem(S, pc, mem, B, mem_words);

    free_compiled_blocks(cblocks, n_blocks);
    free(S); free(mem); free(pc);
    return 0;
}
