# GPU-Native OS v8.2 SoA SwissTable-16 Megakernel Build Targets
NVCC ?= nvcc
CXX  ?= g++

.PHONY: host_verify sm80 sm90 clean

host_verify:
	PYTHONPATH=../.. python3 -m experiments.v82.experiment

sm80: gno_v82_generated_bench.cu gno_v82_swisstable_megakernel.cuh
	$(NVCC) -O3 -std=c++17 -arch=sm_80 -rdc=true -lineinfo gno_v82_generated_bench.cu -o gno_v82_sm80_bench

sm90: gno_v82_generated_bench.cu gno_v82_swisstable_megakernel.cuh
	$(NVCC) -O3 -std=c++17 -arch=sm_90 -rdc=true -lineinfo gno_v82_generated_bench.cu -o gno_v82_sm90_bench

clean:
	rm -f gno_v82_sm80_bench gno_v82_sm90_bench gno_v82_host_bench
