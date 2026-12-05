NVCC ?= nvcc
ARCH ?= sm_70

.PHONY: all cpu-bench gpu-bench test clean

all: cpu-bench

cpu-bench:
	cd ../.. && python3 experiments/v40/experiment.py

gpu-bench: gno_v40_gpu_bench
	./gno_v40_gpu_bench

gno_v40_gpu_bench: gno_v40_gpu_bench.cu
	$(NVCC) -O3 -arch=$(ARCH) gno_v40_gpu_bench.cu -o gno_v40_gpu_bench

test:
	cd ../.. && python3 -m unittest discover -s tests -v

clean:
	rm -f gno_v40_gpu_bench
