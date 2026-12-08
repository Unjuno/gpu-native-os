# GPU-Native OS v8.0 Autonomous Persistent Megakernel Build Targets
NVCC ?= nvcc
CXX  ?= g++

.PHONY: host_verify sm80 sm90 clean

host_verify:
	PYTHONPATH=../.. python3 -m experiments.v80.experiment

sm80: gno_v80_generated_bench.cu gno_v80_sm90_megakernel.cuh
	$(NVCC) -O3 -std=c++17 -arch=sm_80 -lineinfo gno_v80_generated_bench.cu -o gno_v80_sm80_bench

sm90: gno_v80_generated_bench.cu gno_v80_sm90_megakernel.cuh
	$(NVCC) -O3 -std=c++17 -arch=sm_90 -lineinfo gno_v80_generated_bench.cu -o gno_v80_sm90_bench

clean:
	rm -f gno_v80_sm80_bench gno_v80_sm90_bench gno_v80_host_bench
