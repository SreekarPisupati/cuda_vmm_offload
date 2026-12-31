NVCC ?= nvcc
ARCH ?= -arch=sm_80
CXXFLAGS = -std=c++17 -O2 $(ARCH) -Icsrc

all: build/libvmm_core.so build/dma_profiler

.PHONY: all clean ipc-test

build:
	mkdir -p build

build/libvmm_core.so: csrc/vmm_core.cu csrc/vmm_core.h csrc/vmm_ipc_linux.cpp | build
	$(NVCC) $(CXXFLAGS) -Xcompiler -fPIC -shared csrc/vmm_core.cu csrc/vmm_ipc_linux.cpp -lcuda -lcudart -o $@

build/dma_profiler: csrc/dma_profiler.cu | build
	$(NVCC) $(CXXFLAGS) csrc/dma_profiler.cu -lcuda -lcudart -o $@

ipc-test: build/libvmm_core.so
	PYTHONPATH=src python3 scripts/ipc_roundtrip.py

clean:
	rm -rf build
