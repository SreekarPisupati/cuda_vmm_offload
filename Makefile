NVCC ?= nvcc
ARCH ?= -arch=sm_80
CXXFLAGS = -std=c++17 -O2 $(ARCH) -Icsrc

all: build/libvmm_core.so build/dma_profiler

build:
	mkdir -p build

build/libvmm_core.so: csrc/vmm_core.cu csrc/vmm_core.h csrc/vmm_ipc_linux.cpp | build
	$(NVCC) $(CXXFLAGS) -Xcompiler -fPIC -shared csrc/vmm_core.cu csrc/vmm_ipc_linux.cpp -lcuda -lcudart -o $@

build/dma_profiler: csrc/dma_profiler.cu | build
	$(NVCC) $(CXXFLAGS) csrc/dma_profiler.cu -lcuda -lcudart -o $@

clean:
	rm -rf build
