#include "gno_v87_compiler_kernels.inc"
#include "gno_v87_wave_occ.inc"

int gno_v87_run_path_taint(
    const GnoV87Instr *instrs,
    uint32_t n_instrs,
    const GnoV87BlockDesc *blocks,
    uint32_t n_blocks,
    const uint32_t *init_pc,
    const uint32_t *init_loop_cnt,
    uint32_t batch_size,
    uint32_t mem_words,
    uint32_t max_steps,
    uint32_t mode,
    const GnoV87Policy *policy,
    uint32_t seed,
    GnoV87BenchResult *out
) {
    if (!instrs || !blocks || !init_pc || !out || n_blocks == 0u || n_blocks > GNO_V87_MAX_BLOCKS ||
        batch_size == 0u || mem_words == 0u || (mem_words & (mem_words - 1u)) != 0u) {
        return -1;
    }
    (void)n_instrs;

    GnoV87Policy pol;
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
        pol.enable_path_taint       = 1u;
        pol.direct_serial_mem_thresh = 64u;
    }
    if (pol.min_window == 0u) pol.min_window = 1u;
    if (pol.init_window == 0u) pol.init_window = 1u;
    if (pol.indep_init_window == 0u) pol.indep_init_window = 1u;
    if (pol.headroom_permille < 1000u) pol.headroom_permille = 1000u;
    if (pol.grow_permille < 1100u) pol.grow_permille = 1100u;

    uint32_t B = batch_size;
    uint32_t mem_mask = mem_words - 1u;

    uint64_t *S   = (uint64_t *)malloc((size_t)GNO_V87_DIM * B * sizeof(uint64_t));
    uint64_t *mem = (uint64_t *)malloc((size_t)mem_words * sizeof(uint64_t));
    uint32_t *pc  = (uint32_t *)malloc((size_t)B * sizeof(uint32_t));
    if (!S || !mem || !pc) {
        free(S); free(mem); free(pc);
        return -2;
    }

    uint64_t rng = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) + 1ULL;
    for (uint32_t r = 0u; r < GNO_V87_CONST_LANE; r++) {
        uint64_t *row = S + (size_t)r * B;
        for (uint32_t b = 0u; b < B; b++) row[b] = splitmix64_next(&rng);
    }
    for (uint32_t b = 0u; b < B; b++) S[(size_t)GNO_V87_CONST_LANE * B + b] = 1ULL;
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
    out->avx512_active  = GNO_V87_HAS_AVX512;

    double t_start = now_us();

    CompiledBlock *cblocks = NULL;
    uint64_t global_live_mask = 0ULL;
    uint64_t global_dirty_mask = 0ULL;
    uint8_t  has_any_mem = 0u;
    uint8_t  has_any_load = 0u;
    uint8_t  has_any_store = 0u;
    uint8_t  has_pure_reg_block = 0u;
    uint32_t static_taint_v86 = 0u;
    uint32_t static_taint_refined = 0u;
    uint8_t  block_has_mem[GNO_V87_MAX_BLOCKS];
    uint8_t  block_reaches_mem[GNO_V87_MAX_BLOCKS];
    memset(block_has_mem, 0, sizeof(block_has_mem));
    memset(block_reaches_mem, 0, sizeof(block_reaches_mem));
    uint8_t  has_any_cycle = 0u;
    uint32_t total_cas_ops = 0u;

    if (mode != GNO_V87_MODE_SCALAR_SERIAL) {
        cblocks = (CompiledBlock *)calloc(n_blocks, sizeof(CompiledBlock));
        if (!cblocks) { free(S); free(mem); free(pc); return -3; }
        for (uint32_t k = 0u; k < n_blocks; k++) {
            compile_block(instrs, &blocks[k], &pol, &cblocks[k]);
            global_live_mask  |= cblocks[k].read_mask | cblocks[k].dirty_mask;
            global_dirty_mask |= cblocks[k].dirty_mask;
            block_has_mem[k] = cblocks[k].has_mem_op;
            if (cblocks[k].has_mem_op)   has_any_mem = 1u;
            if (cblocks[k].has_load_op)  has_any_load = 1u;
            if (cblocks[k].has_store_op) has_any_store = 1u;
            if (!cblocks[k].has_mem_op)  has_pure_reg_block = 1u;
            total_cas_ops += cblocks[k].cas_op_count;
        }
        detect_multiblock_affine_cycles(instrs, blocks, n_blocks, cblocks);
        for (uint32_t k = 0u; k < n_blocks; k++) {
            if (cblocks[k].is_cycle_entry) has_any_cycle = 1u;
        }
        compute_block_reaches_mem(blocks, block_has_mem, n_blocks, block_reaches_mem);
        static_taint_v86 = analyze_addr_load_taint(instrs, blocks, n_blocks, has_any_mem, NULL);
        static_taint_refined = analyze_addr_load_taint(instrs, blocks, n_blocks, has_any_mem, block_reaches_mem);
        global_live_mask  &= ~(1ULL << GNO_V87_CONST_LANE);
        global_dirty_mask &= ~(1ULL << GNO_V87_CONST_LANE);
    }

    uint32_t sel_mode = mode;
    int use_dynamic_taint = 0;
    if (mode == GNO_V87_MODE_AUTO) {
        if (!has_any_store) {
            sel_mode = GNO_V87_MODE_OCC_FIXED_FULL;
        } else if (!has_any_load && pol.enable_blind_fastpath) {
            sel_mode = GNO_V87_MODE_OCC_PATH_TAINT;
        } else if (has_any_load && !has_any_cycle &&
                   pol.direct_serial_mem_thresh > 0u &&
                   (mem_words / (1u + total_cas_ops)) <= pol.direct_serial_mem_thresh) {
            sel_mode = GNO_V87_MODE_SCALAR_SERIAL;
            out->used_direct_serial_gate = 1u;
        } else if (!static_taint_refined) {
            sel_mode = GNO_V87_MODE_OCC_PATH_TAINT;
            use_dynamic_taint = 0;
        } else if (pol.enable_path_taint) {
            sel_mode = GNO_V87_MODE_OCC_PATH_TAINT;
            use_dynamic_taint = 1;
        } else {
            sel_mode = GNO_V87_MODE_OCC_PREFIX_V85;
        }
    } else if (mode == GNO_V87_MODE_OCC_INDEP_V86) {
        if (static_taint_v86) sel_mode = GNO_V87_MODE_OCC_PREFIX_V85;
    } else if (mode == GNO_V87_MODE_OCC_PATH_TAINT) {
        if (static_taint_refined) use_dynamic_taint = 1;
    }
    out->mode_selected        = sel_mode;
    out->static_taint_v86     = static_taint_v86;
    out->static_taint_refined = static_taint_refined;

    double t_after_compile = now_us();
    out->compile_us = t_after_compile - t_start;

    uint32_t waves = 0u;
    uint32_t supersteps = 0u;
    uint32_t cycle_collapses = 0u;
    uint32_t max_cycle_len = 0u;
    uint32_t ooo_commits = 0u;
    uint32_t tainted_barriers_hit = 0u;
    uint32_t serial_fallback_tx = 0u;
    uint64_t total_spec_execs = 0ULL;
    uint64_t total_aborts = 0ULL;
    uint64_t total_instr_execs = 0ULL;
    uint64_t total_mem_ops = 0ULL;
    double   phase0_us = 0.0;
    double   exec_us_acc = 0.0;
    double   commit_us_acc = 0.0;

    if (sel_mode == GNO_V87_MODE_SCALAR_SERIAL) {
        double te0 = now_us();
        for (uint32_t b = 0u; b < B; b++) {
            exec_single_context_direct(instrs, blocks, n_blocks, S, pc, b, B, mem, mem_mask, 0u, max_steps,
                                       &total_instr_execs, &total_mem_ops);
        }
        exec_us_acc = now_us() - te0;
        waves = B;
        total_spec_execs = B;
    } else if (!has_any_store) {
        /* Store-free single-wave zero-copy fast path */
        WaveWorkspace ws;
        if (alloc_wave_workspace(&ws, B, mem_words) != 0) {
            free_wave_workspace(&ws); free_compiled_blocks(cblocks, n_blocks);
            free(S); free(mem); free(pc); return -4;
        }
        double te0 = now_us();
        memset(ws.steps_w, 0, (size_t)B * sizeof(uint32_t));
        for (uint32_t i = 0u; i < B; i++) {
            ws.tx_w[i].n_reads = 0u; ws.tx_w[i].n_ops = 0u;
            ws.tx_w[i].read_overflow = 0u; ws.tx_w[i].op_overflow = 0u; ws.tx_w[i].tainted_barrier = 0u;
        }
        run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, block_reaches_mem, S, ws.Sw_tmp, pc, ws.steps_w, ws.tx_w, NULL,
                               B, mem, mem_mask, max_steps, &pol, 0, &ws,
                               &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
        exec_us_acc = now_us() - te0;
        waves = 1u;
        total_spec_execs = B;
        free_wave_workspace(&ws);
    } else if ((sel_mode == GNO_V87_MODE_OCC_INDEP_V86 || sel_mode == GNO_V87_MODE_OCC_PATH_TAINT) && !has_any_load && pol.enable_blind_fastpath) {
        /* Blind-Write / Commutative-Atomic Single-Wave Zero-Copy Fast Path (0 LOAD_IND -> 0 RAW!) */
        out->used_blind_fastpath = 1u;
        WaveWorkspace ws;
        if (alloc_wave_workspace(&ws, B, mem_words) != 0) {
            free_wave_workspace(&ws); free_compiled_blocks(cblocks, n_blocks);
            free(S); free(mem); free(pc); return -4;
        }
        /* L1-cache-friendly tiled single-pass blind-write/commutative-atomic execution (0 aborts) */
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
                ws.tx_w[i].read_overflow = 0u; ws.tx_w[i].op_overflow = 0u; ws.tx_w[i].tainted_barrier = 0u;
            }
            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, block_reaches_mem, ws.Sw, ws.Sw_tmp, ws.pc_w, ws.steps_w, ws.tx_w, NULL,
                                   W, mem, mem_mask, max_steps, &pol, 0, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
            double te1 = now_us();
            exec_us_acc += (te1 - te0);
            for (uint32_t i = 0u; i < W; i++) {
                apply_tx_ops(&ws.tx_w[i], mem, NULL, 0u, NULL);
            }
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
    } else if (sel_mode == GNO_V87_MODE_OCC_INDEP_V86 || sel_mode == GNO_V87_MODE_OCC_PATH_TAINT) {
        /* v8.6 Out-of-Order Conflict-Graph Independent-Set + Commutative-Atomic Wave Engine */
        out->used_indep_set = 1u;
        out->used_path_taint = use_dynamic_taint ? 1u : 0u;
        WaveWorkspace ws;
        if (alloc_wave_workspace(&ws, B, mem_words) != 0) {
            free_wave_workspace(&ws); free_compiled_blocks(cblocks, n_blocks);
            free(S); free(mem); free(pc); return -4;
        }

        if (pol.enable_prefix_hoist && has_pure_reg_block) {
            double tp0 = now_us();
            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, block_reaches_mem, S, ws.Sw_tmp, pc, ws.steps_ckpt, ws.tx_w, NULL,
                                   B, mem, mem_mask, max_steps, &pol, 1, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
            phase0_us = now_us() - tp0;
        }

        uint32_t rem = B;
        for (uint32_t i = 0u; i < B; i++) ws.active_ids[i] = i;
        uint32_t mem_cap = (mem_words / 2u);
        if (mem_cap < pol.min_window) mem_cap = pol.min_window;
        uint32_t cur_W = use_dynamic_taint ? pol.init_window : pol.indep_init_window;
        if (cur_W > mem_cap) cur_W = mem_cap;
        if (cur_W > B) cur_W = B;
        uint32_t cur_gen = 0u;
        uint32_t low_commit_streak = 0u;
        int demoted_to_prefix = 0;

        while (rem > 0u) {
            if (pol.serial_fallback_thresh > 0u && low_commit_streak >= 2u) {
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
            if (demoted_to_prefix) {
                /* Contiguous suffix [cursor .. B-1] invariant holds because ooo_commits == 0 */
                uint32_t cursor = B - rem;
                uint64_t lm = global_live_mask;
                while (lm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(lm);
                    lm &= lm - 1ULL;
                    memcpy(ws.Sw + (size_t)r * W, S + (size_t)r * B + cursor, (size_t)W * sizeof(uint64_t));
                }
                memcpy(ws.pc_w, pc + cursor, (size_t)W * sizeof(uint32_t));
                memcpy(ws.steps_w, ws.steps_ckpt + cursor, (size_t)W * sizeof(uint32_t));
                for (uint32_t i = 0u; i < W; i++) {
                    ws.tx_w[i].n_reads = 0u;
                    ws.tx_w[i].n_ops = 0u;
                    ws.tx_w[i].read_overflow = 0u;
                    ws.tx_w[i].op_overflow = 0u;
                    ws.tx_w[i].tainted_barrier = 0u;
                }
                run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, block_reaches_mem, ws.Sw, ws.Sw_tmp, ws.pc_w, ws.steps_w, ws.tx_w, NULL,
                                       W, mem, mem_mask, max_steps, &pol, 0, &ws,
                                       &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
                double te1 = now_us();
                exec_us_acc += (te1 - te0);

                int first_ovf = 0;
                uint32_t commit_cnt = validate_and_commit_prefix(ws.tx_w, W, mem, ws.comm_wr_gen, mem_words, &cur_gen, &first_ovf);
                if (commit_cnt == 0u && first_ovf) {
                    exec_single_context_direct(instrs, blocks, n_blocks, S, pc, cursor, B, mem, mem_mask,
                                               ws.steps_ckpt[cursor], max_steps, &total_instr_execs, &total_mem_ops);
                    commit_cnt = 1u;
                } else if (commit_cnt > 0u) {
                    uint64_t dm = global_dirty_mask;
                    while (dm) {
                        uint32_t r = (uint32_t)__builtin_ctzll(dm);
                        dm &= dm - 1ULL;
                        memcpy(S + (size_t)r * B + cursor, ws.Sw + (size_t)r * W, (size_t)commit_cnt * sizeof(uint64_t));
                    }
                    memcpy(pc + cursor, ws.pc_w, (size_t)commit_cnt * sizeof(uint32_t));
                }
                if (commit_cnt < rem) {
                    memmove(ws.active_ids, ws.active_ids + commit_cnt, (size_t)(rem - commit_cnt) * sizeof(uint32_t));
                }
                rem -= commit_cnt;
                double te2 = now_us();
                commit_us_acc += (te2 - te1);

                total_aborts += (uint64_t)(W - commit_cnt);
                if (commit_cnt < pol.serial_fallback_thresh && W > commit_cnt) {
                    low_commit_streak++;
                } else {
                    low_commit_streak = 0u;
                }
                if (commit_cnt == W) {
                    uint64_t grown = ((uint64_t)W * pol.grow_permille) / 1000ULL;
                    if (grown <= W) grown = (uint64_t)W + 8ULL;
                    cur_W = (grown > B) ? B : (uint32_t)grown;
                } else {
                    uint64_t target = ((uint64_t)commit_cnt * pol.headroom_permille) / 1000ULL;
                    if (target < pol.min_window) target = pol.min_window;
                    if (target >= 8ULL) target = (target + 7ULL) & ~7ULL;
                    cur_W = (target > B) ? B : (uint32_t)target;
                }
                continue;
            }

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
                ws.tx_w[i].n_reads = 0u;
                ws.tx_w[i].n_ops = 0u;
                ws.tx_w[i].read_overflow = 0u;
                ws.tx_w[i].op_overflow = 0u;
                ws.tx_w[i].tainted_barrier = 0u;
                if (use_dynamic_taint) ws.rtaint_w[i] = 0ULL;
            }

            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, block_reaches_mem, ws.Sw, ws.Sw_tmp, ws.pc_w, ws.steps_w, ws.tx_w, use_dynamic_taint ? ws.rtaint_w : NULL,
                                   W, mem, mem_mask, max_steps, &pol, 0, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
            double te1 = now_us();
            exec_us_acc += (te1 - te0);

            int first_ovf = 0;
            uint32_t commit_cnt = validate_and_commit_indep_set(ws.tx_w, W, mem, &ws, mem_words, &cur_gen, &first_ovf, &ooo_commits, &tainted_barriers_hit, use_dynamic_taint);

            if (commit_cnt == 0u && first_ovf) {
                uint32_t b0 = ws.active_ids[0];
                exec_single_context_direct(instrs, blocks, n_blocks, S, pc, b0, B, mem, mem_mask,
                                           ws.steps_ckpt[b0], max_steps, &total_instr_execs, &total_mem_ops);
                ws.comm_flags[0] = 1u;
                commit_cnt = 1u;
            } else {
                /* Pre-compact committed (src, dst) pairs ONCE to eliminate inner-loop branch mispredictions */
                uint32_t *c_src = ws.sorted_idx;
                uint32_t *c_dst = ws.act_idx;
                uint32_t c_n = 0u;
                for (uint32_t i = 0u; i < W; i++) {
                    if (ws.comm_flags[i]) {
                        uint32_t dst_id = ws.active_ids[i];
                        c_src[c_n] = i;
                        c_dst[c_n] = dst_id;
                        pc[dst_id] = ws.pc_w[i];
                        c_n++;
                    }
                }
                if (c_n > 0u) {
                    uint64_t dm = global_dirty_mask;
                    while (dm) {
                        uint32_t r = (uint32_t)__builtin_ctzll(dm);
                        dm &= dm - 1ULL;
                        uint64_t *dst_r = S + (size_t)r * B;
                        const uint64_t *src_r = ws.Sw + (size_t)r * W;
                        for (uint32_t j = 0u; j < c_n; j++) {
                            dst_r[c_dst[j]] = src_r[c_src[j]];
                        }
                    }
                }
            }

            /* Compact aborted contexts from [0..W-1] + untouched [W..rem-1] in ascending order */
            uint32_t new_rem = 0u;
            for (uint32_t i = 0u; i < W; i++) {
                if (!ws.comm_flags[i]) ws.active_ids[new_rem++] = ws.active_ids[i];
            }
            if (W < rem) {
                memmove(ws.active_ids + new_rem, ws.active_ids + W, (size_t)(rem - W) * sizeof(uint32_t));
                new_rem += (rem - W);
            }
            rem = new_rem;

            double te2 = now_us();
            commit_us_acc += (te2 - te1);

            total_aborts += (uint64_t)(W - commit_cnt);

            if (commit_cnt < pol.serial_fallback_thresh && W > commit_cnt) {
                low_commit_streak++;
            } else {
                low_commit_streak = 0u;
            }
            /* Adaptive dense-taint demotion: if a tainted barrier fired with zero OOO commits,
             * remaining contexts form a contiguous suffix [B-rem..B-1]; demote to fast contiguous prefix-commit. */
            if (use_dynamic_taint && tainted_barriers_hit > 0u && ooo_commits == 0u) {
                demoted_to_prefix = 1;
                use_dynamic_taint = 0;
                uint64_t target = ((uint64_t)commit_cnt * pol.headroom_permille) / 1000ULL;
                if (target < pol.min_window) target = pol.min_window;
                if (target >= 8ULL) target = (target + 7ULL) & ~7ULL;
                cur_W = (target > B) ? B : (uint32_t)target;
            } else if (commit_cnt * 1000u < W * pol.indep_shrink_permille) {
                uint64_t target = ((uint64_t)commit_cnt * pol.headroom_permille) / 1000ULL;
                if (target < pol.min_window) target = pol.min_window;
                if (target >= 8ULL) target = (target + 7ULL) & ~7ULL;
                cur_W = (target > B) ? B : (uint32_t)target;
            } else if (commit_cnt == W) {
                uint64_t grown = ((uint64_t)W * pol.grow_permille) / 1000ULL;
                if (grown <= W) grown = (uint64_t)W + 8ULL;
                cur_W = (grown > B) ? B : (uint32_t)grown;
            }
        }
        free_wave_workspace(&ws);
    } else {
        /* Prefix-Commit Wave Engine (OCC_FIXED_FULL or v8.5 OCC_PREFIX_V85 / tainted fallback) */
        int is_adaptive = (sel_mode != GNO_V87_MODE_OCC_FIXED_FULL);
        WaveWorkspace ws;
        if (alloc_wave_workspace(&ws, B, mem_words) != 0) {
            free_wave_workspace(&ws); free_compiled_blocks(cblocks, n_blocks);
            free(S); free(mem); free(pc); return -4;
        }

        if (is_adaptive && pol.enable_prefix_hoist && has_pure_reg_block) {
            double tp0 = now_us();
            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, block_reaches_mem, S, ws.Sw_tmp, pc, ws.steps_ckpt, ws.tx_w, NULL,
                                   B, mem, mem_mask, max_steps, &pol, 1, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
            phase0_us = now_us() - tp0;
        }

        uint32_t cursor = 0u;
        uint32_t cur_W = is_adaptive ? (pol.init_window < B ? pol.init_window : B) : B;
        uint32_t cur_gen = 0u;
        uint32_t low_commit_streak = 0u;

        while (cursor < B) {
            if (is_adaptive && pol.serial_fallback_thresh > 0u && low_commit_streak >= 2u) {
                double te0 = now_us();
                for (uint32_t b = cursor; b < B; b++) {
                    exec_single_context_direct(instrs, blocks, n_blocks, S, pc, b, B, mem, mem_mask,
                                               ws.steps_ckpt[b], max_steps, &total_instr_execs, &total_mem_ops);
                }
                exec_us_acc += (now_us() - te0);
                uint32_t rem = B - cursor;
                serial_fallback_tx += rem;
                total_spec_execs += rem;
                waves += 1u;
                cursor = B;
                break;
            }

            uint32_t rem = B - cursor;
            uint32_t W = is_adaptive ? (cur_W < rem ? cur_W : rem) : rem;
            if (W == 0u) W = 1u;
            waves++;
            total_spec_execs += W;

            double te0 = now_us();
            uint64_t lm = global_live_mask;
            while (lm) {
                uint32_t r = (uint32_t)__builtin_ctzll(lm);
                lm &= lm - 1ULL;
                memcpy(ws.Sw + (size_t)r * W, S + (size_t)r * B + cursor, (size_t)W * sizeof(uint64_t));
            }
            memcpy(ws.pc_w, pc + cursor, (size_t)W * sizeof(uint32_t));
            memcpy(ws.steps_w, ws.steps_ckpt + cursor, (size_t)W * sizeof(uint32_t));
            for (uint32_t i = 0u; i < W; i++) {
                ws.tx_w[i].n_reads = 0u;
                ws.tx_w[i].n_ops = 0u;
                ws.tx_w[i].read_overflow = 0u;
                ws.tx_w[i].op_overflow = 0u; ws.tx_w[i].tainted_barrier = 0u;
            }

            run_cfg_on_wave_tensor(instrs, blocks, n_blocks, cblocks, block_reaches_mem, ws.Sw, ws.Sw_tmp, ws.pc_w, ws.steps_w, ws.tx_w, NULL,
                                   W, mem, mem_mask, max_steps, &pol, 0, &ws,
                                   &supersteps, &cycle_collapses, &max_cycle_len, &total_instr_execs, &total_mem_ops);
            double te1 = now_us();
            exec_us_acc += (te1 - te0);

            int first_ovf = 0;
            uint32_t commit_cnt = validate_and_commit_prefix(ws.tx_w, W, mem, ws.comm_wr_gen, mem_words, &cur_gen, &first_ovf);

            if (commit_cnt == 0u && first_ovf) {
                exec_single_context_direct(instrs, blocks, n_blocks, S, pc, cursor, B, mem, mem_mask,
                                           ws.steps_ckpt[cursor], max_steps, &total_instr_execs, &total_mem_ops);
                commit_cnt = 1u;
            } else {
                uint64_t dm = global_dirty_mask;
                while (dm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(dm);
                    dm &= dm - 1ULL;
                    memcpy(S + (size_t)r * B + cursor, ws.Sw + (size_t)r * W, (size_t)commit_cnt * sizeof(uint64_t));
                }
                memcpy(pc + cursor, ws.pc_w, (size_t)commit_cnt * sizeof(uint32_t));
            }
            double te2 = now_us();
            commit_us_acc += (te2 - te1);

            total_aborts += (uint64_t)(W - commit_cnt);
            cursor += commit_cnt;

            if (is_adaptive) {
                if (commit_cnt < pol.serial_fallback_thresh && W > commit_cnt) low_commit_streak++;
                else low_commit_streak = 0u;

                if (commit_cnt == W) {
                    uint64_t grown = ((uint64_t)W * pol.grow_permille) / 1000ULL;
                    if (grown <= W) grown = (uint64_t)W + 8ULL;
                    cur_W = (grown > B) ? B : (uint32_t)grown;
                } else {
                    uint64_t target = ((uint64_t)commit_cnt * pol.headroom_permille) / 1000ULL;
                    if (target < pol.min_window) target = pol.min_window;
                    if (target >= 8ULL) target = (target + 7ULL) & ~7ULL;
                    cur_W = (target > B) ? B : (uint32_t)target;
                }
            }
        }
        free_wave_workspace(&ws);
    }

    double t_end = now_us();
    out->waves                   = waves;
    out->supersteps              = supersteps;
    out->cycle_collapses         = cycle_collapses;
    out->max_cycle_len_collapsed = max_cycle_len;
    out->committed_tx            = B;
    out->ooo_commits             = ooo_commits;
    out->tainted_barriers_hit    = tainted_barriers_hit;
    out->serial_fallback_tx      = serial_fallback_tx;
    out->total_spec_execs        = total_spec_execs;
    out->total_aborts            = total_aborts;
    out->total_instr_execs       = total_instr_execs;
    out->total_mem_ops           = total_mem_ops;
    out->recompute_ratio         = (double)(total_spec_execs - B) / (double)B;
    out->avg_window_size         = (waves > 0u) ? ((double)total_spec_execs / (double)waves) : (double)B;
    out->phase0_us               = phase0_us;
    out->exec_us                 = exec_us_acc;
    out->commit_us               = commit_us_acc;
    out->total_us                = t_end - t_start;
    out->m_committed_tx_per_sec  = (out->total_us > 0.0) ? ((double)B / out->total_us) : 0.0;
    out->g_eff_ops_per_sec       = (out->total_us > 0.0) ? ((double)total_instr_execs / (out->total_us * 1e3)) : 0.0;
    out->state_xor_64            = hash_state_mem(S, pc, mem, B, mem_words);

    if (cblocks) free_compiled_blocks(cblocks, n_blocks);
    free(S);
    free(mem);
    free(pc);
    return 0;
}
