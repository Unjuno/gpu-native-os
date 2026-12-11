NVCC ?= nvcc
CXX  ?= g++
CXXFLAGS := -O3 -std=c++17 -pthread -Wall -Wextra -Werror

.PHONY: host_verify sm80 sm90 clean

host_verify:
	@PYTHONPATH=../.. python3 -c "from experiments.v100.runtime import emit_standalone_cu; emit_standalone_cu('gno_v100_generated_bench.cu')"
	$(CXX) $(CXXFLAGS) -x c++ gno_v100_generated_bench.cu -o gno_v100_host_bench
	./gno_v100_host_bench

sm80:
	@PYTHONPATH=../.. python3 -c "from experiments.v100.runtime import emit_standalone_cu; emit_standalone_cu('gno_v100_generated_bench.cu')"
	$(NVCC) -O3 -std=c++17 -arch=sm_80 gno_v100_generated_bench.cu -o gno_v100_sm80_bench

sm90:
	@PYTHONPATH=../.. python3 -c "from experiments.v100.runtime import emit_standalone_cu; emit_standalone_cu('gno_v100_generated_bench.cu')"
	$(NVCC) -O3 -std=c++17 -arch=sm_90 gno_v100_generated_bench.cu -o gno_v100_sm90_bench

clean:
	rm -f gno_v100_generated_bench.cu gno_v100_host_bench gno_v100_sm80_bench gno_v100_sm90_bench
