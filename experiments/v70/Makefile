# GPU-Native OS v7.0 (`GNO-V70-UNIFIED-SM90`) Physical GPU Build & Profiling Makefile
# Requires NVIDIA CUDA Toolkit (`nvcc`) and physical SM80/SM89/SM90 GPU silicon.

NVCC ?= nvcc
ARCH ?= sm_90a
CXXFLAGS := -O3 -std=c++17 -maxrregcount=64 -Xptxas=-v,-warn-spills

.PHONY: sm90 sm80 ncu clean

sm90: gno_v70_unified_sm90_bench.cu
	$(NVCC) -arch=$(ARCH) $(CXXFLAGS) $< -o gno_v70_bench

sm80: gno_v70_unified_sm90_bench.cu
	$(NVCC) -arch=sm_80 $(CXXFLAGS) $< -o gno_v70_bench

ncu: sm90
	ncu --kernel-name gno_v70_unified_sm90_megakernel \
	  --metrics launch__registers_per_thread,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct \
	  ./gno_v70_bench

clean:
	rm -f gno_v70_bench
