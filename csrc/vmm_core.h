#pragma once

#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime_api.h>

#ifdef _WIN32
#define VMM_EXPORT extern "C" __declspec(dllexport)
#else
#define VMM_EXPORT extern "C" __attribute__((visibility("default")))
#endif

enum VmmStatus {
    VMM_OK = 0,
    VMM_ERR_INIT = 1,
    VMM_ERR_UNSUPPORTED = 2,
    VMM_ERR_CUDA = 3,
    VMM_ERR_NOT_FOUND = 4,
    VMM_ERR_UNSUPPORTED_OS = 5
};

struct VmmStats {
    size_t granularity_bytes;
    size_t total_va_reserved_bytes;
    size_t total_physical_mapped_bytes;
    size_t active_block_count;
    size_t sleeping_block_count;
    size_t imported_block_count;  // subset of active blocks mapped from another process;
                                  // excluded from vmm_sleep_all / vmm_wake_all and re-export
    size_t cuda_free_bytes;
    size_t cuda_total_bytes;
    double last_sleep_ms;
    double last_wake_ms;
};

VMM_EXPORT int vmm_init(int device_id);
VMM_EXPORT int vmm_is_supported(int device_id);
VMM_EXPORT size_t vmm_get_granularity(void);

// Raw VMM allocation API
VMM_EXPORT void* vmm_alloc_raw(size_t size_bytes);
VMM_EXPORT int vmm_free_raw(void* ptr);

// PyTorch CUDAPluggableAllocator C ABI
VMM_EXPORT void* vmm_malloc(long long size, int device, cudaStream_t stream);
VMM_EXPORT void vmm_free(void* ptr, long long size, int device, cudaStream_t stream);

// Sleep / Wake transitions (keeps VA alive, releases/re-creates physical handles)
VMM_EXPORT int vmm_sleep_all(void);
VMM_EXPORT int vmm_wake_all(void);

// Stats & physical VRAM accounting
VMM_EXPORT int vmm_get_stats(VmmStats* out_stats);
VMM_EXPORT const char* vmm_last_error(void);

// Cross-process POSIX FD IPC (implemented on Linux, stubbed on Windows)
VMM_EXPORT int vmm_ipc_export_fd(void* ptr, int* out_fd);
VMM_EXPORT int vmm_ipc_import_fd(int fd, size_t aligned_size, void** out_ptr);
VMM_EXPORT int vmm_ipc_send_fd(const char* socket_path, int fd, size_t aligned_size);
VMM_EXPORT int vmm_ipc_recv_fd(const char* socket_path, int* out_fd, size_t* out_aligned_size);
