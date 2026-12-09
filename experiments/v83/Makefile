CXX      ?= g++
NVCC     ?= nvcc
CXXFLAGS := -std=c++17 -O3 -march=native -Wall -Wextra -Werror
NVFLAGS  := -std=c++17 -O3 --use_fast_math

.PHONY: host_verify sm80 sm90 clean

host_verify: gno_v83_generated_bench.cu
	$(CXX) $(CXXFLAGS) -x c++ -I. gno_v83_generated_bench.cu -o gno_v83_host_bench
	./gno_v83_host_bench

sm80: gno_v83_generated_bench.cu
	$(NVCC) $(NVFLAGS) -arch=sm_80 -I. gno_v83_generated_bench.cu -o gno_v83_sm80_bench
	./gno_v83_sm80_bench

sm90: gno_v83_generated_bench.cu
	$(NVCC) $(NVFLAGS) -arch=sm_90 -I. gno_v83_generated_bench.cu -o gno_v83_sm90_bench
	./gno_v83_sm90_bench

clean:
	rm -f gno_v83_host_bench gno_v83_sm80_bench gno_v83_sm90_bench
