# GPU-Native OS v8.1 Multi-SM Spatial Persistent Megakernel Build Targets
NVCC ?= nvcc
CXX  ?= g++

.PHONY: host_verify sm80 sm90 clean

host_verify:
	PYTHONPATH=../.. python3 -m experiments.v81.experiment

sm80: gno_v81_generated_bench.cu gno_v81_multism_megakernel.cuh
	$(NVCC) -O3 -std=c++17 -arch=sm_80 -rdc=true -lineinfo gno_v81_generated_bench.cu -o gno_v81_sm80_bench

sm90: gno_v81_generated_bench.cu gno_v81_multism_megakernel.cuh
	$(NVCC) -O3 -std=c++17 -arch=sm_90 -rdc=true -lineinfo gno_v81_generated_bench.cu -o gno_v81_sm90_bench

clean:
	rm -f gno_v81_sm80_bench gno_v81_sm90_bench gno_v81_host_bench
