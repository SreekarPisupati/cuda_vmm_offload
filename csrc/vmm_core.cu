#include "vmm_core.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct VmmBlock {
    CUdeviceptr va_ptr = 0;
    size_t aligned_size = 0;
    size_t requested_size = 0;
    CUmemGenericAllocationHandle handle = 0;
    bool is_sleeping = false;
    bool is_imported = false;
};

struct VmmState {
    std::mutex mu;
    bool initialized = false;
    int device_id = 0;
    CUdevice cu_dev = 0;
    CUcontext cu_ctx = nullptr;
    size_t granularity = 0;
    double last_sleep_ms = 0.0;
    double last_wake_ms = 0.0;
    std::string last_err;
    std::unordered_map<uintptr_t, VmmBlock> blocks;
};

VmmState g_vmm;

void set_cu_error(const char* prefix, CUresult res) {
    const char* name = nullptr;
    const char* desc = nullptr;
    cuGetErrorName(res, &name);
    cuGetErrorString(res, &desc);
    char buf[512];
    std::snprintf(
        buf,
        sizeof(buf),
        "%s: %s (%s)",
        prefix,
        name ? name : "UNKNOWN",
        desc ? desc : "no description"
    );
    g_vmm.last_err = buf;
}

CUmemAllocationProp make_alloc_prop(CUdevice dev) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = static_cast<int>(dev);
#ifdef __linux__
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
#else
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
#endif
    return prop;
}

size_t align_up(size_t size, size_t gran) {
    if (size == 0) return gran;
    return ((size + gran - 1) / gran) * gran;
}

int ensure_init_locked(int device_id) {
    if (g_vmm.initialized) {
        cuCtxSetCurrent(g_vmm.cu_ctx);
        return VMM_OK;
    }
    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuInit", res);
        return VMM_ERR_INIT;
    }
    res = cuDeviceGet(&g_vmm.cu_dev, device_id);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuDeviceGet", res);
        return VMM_ERR_INIT;
    }
    int supported = 0;
    res = cuDeviceGetAttribute(
        &supported,
        CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
        g_vmm.cu_dev
    );
    if (res != CUDA_SUCCESS || !supported) {
        g_vmm.last_err = "CUDA Virtual Memory Management not supported on device";
        return VMM_ERR_UNSUPPORTED;
    }
    res = cuDevicePrimaryCtxRetain(&g_vmm.cu_ctx, g_vmm.cu_dev);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuDevicePrimaryCtxRetain", res);
        return VMM_ERR_INIT;
    }
    res = cuCtxSetCurrent(g_vmm.cu_ctx);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuCtxSetCurrent", res);
        return VMM_ERR_INIT;
    }
    CUmemAllocationProp prop = make_alloc_prop(g_vmm.cu_dev);
    res = cuMemGetAllocationGranularity(
        &g_vmm.granularity,
        &prop,
        CU_MEM_ALLOC_GRANULARITY_MINIMUM
    );
    if (res != CUDA_SUCCESS || g_vmm.granularity == 0) {
        set_cu_error("cuMemGetAllocationGranularity", res);
        return VMM_ERR_CUDA;
    }
    g_vmm.device_id = device_id;
    g_vmm.initialized = true;
    return VMM_OK;
}

int map_and_set_access(CUdeviceptr va_ptr, size_t aligned_size, CUmemGenericAllocationHandle handle) {
    CUresult res = cuMemMap(va_ptr, aligned_size, 0, handle, 0);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuMemMap", res);
        return VMM_ERR_CUDA;
    }
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = static_cast<int>(g_vmm.cu_dev);
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    res = cuMemSetAccess(va_ptr, aligned_size, &accessDesc, 1);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuMemSetAccess", res);
        cuMemUnmap(va_ptr, aligned_size);
        return VMM_ERR_CUDA;
    }
    return VMM_OK;
}

// Unmap and release one owned block's physical backing, keeping its VA reserved.
int sleep_block_locked(VmmBlock& blk) {
    CUresult res = cuMemUnmap(blk.va_ptr, blk.aligned_size);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuMemUnmap", res);
        return VMM_ERR_CUDA;
    }
    res = cuMemRelease(blk.handle);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuMemRelease", res);
        // cuMemRelease failed, so the handle should still be valid: remap to leave the
        // block in its original active state instead of a half-unmapped one.
        map_and_set_access(blk.va_ptr, blk.aligned_size, blk.handle);
        return VMM_ERR_CUDA;
    }
    blk.handle = 0;
    blk.is_sleeping = true;
    return VMM_OK;
}

// Allocate fresh physical memory and map it onto an already-reserved sleeping VA range.
int wake_block_locked(VmmBlock& blk, const CUmemAllocationProp& prop) {
    CUmemGenericAllocationHandle handle = 0;
    CUresult res = cuMemCreate(&handle, blk.aligned_size, &prop, 0);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuMemCreate(wake)", res);
        return VMM_ERR_CUDA;
    }
    int rc = map_and_set_access(blk.va_ptr, blk.aligned_size, handle);
    if (rc != VMM_OK) {
        cuMemRelease(handle);
        return rc;
    }
    blk.handle = handle;
    blk.is_sleeping = false;
    return VMM_OK;
}

}  // namespace

VMM_EXPORT int vmm_init(int device_id) {
    std::lock_guard<std::mutex> lock(g_vmm.mu);
    return ensure_init_locked(device_id);
}

VMM_EXPORT int vmm_is_supported(int device_id) {
    std::lock_guard<std::mutex> lock(g_vmm.mu);
    return ensure_init_locked(device_id) == VMM_OK ? 1 : 0;
}

VMM_EXPORT size_t vmm_get_granularity(void) {
    std::lock_guard<std::mutex> lock(g_vmm.mu);
    if (ensure_init_locked(0) != VMM_OK) return 0;
    return g_vmm.granularity;
}

VMM_EXPORT void* vmm_alloc_raw(size_t size_bytes) {
    if (size_bytes == 0) return nullptr;
    std::lock_guard<std::mutex> lock(g_vmm.mu);
    if (ensure_init_locked(0) != VMM_OK) return nullptr;

    size_t aligned = align_up(size_bytes, g_vmm.granularity);
    CUdeviceptr va_ptr = 0;
    CUresult res = cuMemAddressReserve(&va_ptr, aligned, 0, 0, 0);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuMemAddressReserve", res);
        return nullptr;
    }

    CUmemAllocationProp prop = make_alloc_prop(g_vmm.cu_dev);
    CUmemGenericAllocationHandle handle = 0;
    res = cuMemCreate(&handle, aligned, &prop, 0);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuMemCreate", res);
        cuMemAddressFree(va_ptr, aligned);
        return nullptr;
    }

    if (map_and_set_access(va_ptr, aligned, handle) != VMM_OK) {
        cuMemRelease(handle);
        cuMemAddressFree(va_ptr, aligned);
        return nullptr;
    }

    VmmBlock blk;
    blk.va_ptr = va_ptr;
    blk.aligned_size = aligned;
    blk.requested_size = size_bytes;
    blk.handle = handle;
    blk.is_sleeping = false;
    g_vmm.blocks[static_cast<uintptr_t>(va_ptr)] = blk;
    return reinterpret_cast<void*>(va_ptr);
}

VMM_EXPORT int vmm_free_raw(void* ptr) {
    if (!ptr) return VMM_OK;
    std::lock_guard<std::mutex> lock(g_vmm.mu);
    if (ensure_init_locked(0) != VMM_OK) return VMM_ERR_INIT;

    auto it = g_vmm.blocks.find(reinterpret_cast<uintptr_t>(ptr));
    if (it == g_vmm.blocks.end()) {
        g_vmm.last_err = "Pointer not found in VMM registry";
        return VMM_ERR_NOT_FOUND;
    }

    VmmBlock& blk = it->second;
    if (!blk.is_sleeping) {
        CUresult res = cuMemUnmap(blk.va_ptr, blk.aligned_size);
        if (res != CUDA_SUCCESS) {
            set_cu_error("cuMemUnmap(free)", res);
            return VMM_ERR_CUDA;
        }
        res = cuMemRelease(blk.handle);
        if (res != CUDA_SUCCESS) {
            set_cu_error("cuMemRelease(free)", res);
            // Restore the mapping so the registered block stays usable on error.
            map_and_set_access(blk.va_ptr, blk.aligned_size, blk.handle);
            return VMM_ERR_CUDA;
        }
        blk.handle = 0;
        blk.is_sleeping = true;  // physical backing released; only VA remains to free.
    }

    CUresult res = cuMemAddressFree(blk.va_ptr, blk.aligned_size);
    if (res != CUDA_SUCCESS) {
        // Keep the sleeping entry registered so a retry can free the VA range.
        set_cu_error("cuMemAddressFree", res);
        return VMM_ERR_CUDA;
    }
    g_vmm.blocks.erase(it);
    return VMM_OK;
}

VMM_EXPORT void* vmm_malloc(long long size, int device, cudaStream_t /*stream*/) {
    if (size <= 0) return nullptr;
    std::lock_guard<std::mutex> lock(g_vmm.mu);
    if (ensure_init_locked(device) != VMM_OK) return nullptr;

    size_t req = static_cast<size_t>(size);
    size_t aligned = align_up(req, g_vmm.granularity);
    CUdeviceptr va_ptr = 0;
    CUresult res = cuMemAddressReserve(&va_ptr, aligned, 0, 0, 0);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuMemAddressReserve(vmm_malloc)", res);
        return nullptr;
    }
    CUmemAllocationProp prop = make_alloc_prop(g_vmm.cu_dev);
    CUmemGenericAllocationHandle handle = 0;
    res = cuMemCreate(&handle, aligned, &prop, 0);
    if (res != CUDA_SUCCESS) {
        set_cu_error("cuMemCreate(vmm_malloc)", res);
        cuMemAddressFree(va_ptr, aligned);
        return nullptr;
    }
    if (map_and_set_access(va_ptr, aligned, handle) != VMM_OK) {
        cuMemRelease(handle);
        cuMemAddressFree(va_ptr, aligned);
        return nullptr;
    }

    VmmBlock blk;
    blk.va_ptr = va_ptr;
    blk.aligned_size = aligned;
    blk.requested_size = req;
    blk.handle = handle;
    blk.is_sleeping = false;
    g_vmm.blocks[static_cast<uintptr_t>(va_ptr)] = blk;
    return reinterpret_cast<void*>(va_ptr);
}

VMM_EXPORT void vmm_free(void* ptr, long long /*size*/, int /*device*/, cudaStream_t /*stream*/) {
    vmm_free_raw(ptr);
}

VMM_EXPORT int vmm_sleep_all(void) {
    std::lock_guard<std::mutex> lock(g_vmm.mu);
    if (ensure_init_locked(0) != VMM_OK) return VMM_ERR_INIT;

    CUmemAllocationProp prop = make_alloc_prop(g_vmm.cu_dev);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<uintptr_t> slept;
    slept.reserve(g_vmm.blocks.size());
    for (auto& kv : g_vmm.blocks) {
        VmmBlock& blk = kv.second;
        // Imported blocks are owned by the exporting process; do not release their
        // handles or replace them with fresh local memory on wake.
        if (blk.is_sleeping || blk.is_imported) continue;
        if (sleep_block_locked(blk) != VMM_OK) {
            std::string err = g_vmm.last_err;
            // Roll back blocks already slept so the caller sees a consistent all-active state.
            for (auto it = slept.rbegin(); it != slept.rend(); ++it) {
                auto rb = g_vmm.blocks.find(*it);
                if (rb == g_vmm.blocks.end()) continue;
                if (wake_block_locked(rb->second, prop) != VMM_OK) {
                    err += "; sleep rollback wake failed for block";
                }
            }
            g_vmm.last_err = err;
            return VMM_ERR_CUDA;
        }
        slept.push_back(kv.first);
    }
    auto t1 = std::chrono::steady_clock::now();
    g_vmm.last_sleep_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return VMM_OK;
}

VMM_EXPORT int vmm_wake_all(void) {
    std::lock_guard<std::mutex> lock(g_vmm.mu);
    if (ensure_init_locked(0) != VMM_OK) return VMM_ERR_INIT;

    CUmemAllocationProp prop = make_alloc_prop(g_vmm.cu_dev);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<uintptr_t> woken;
    woken.reserve(g_vmm.blocks.size());
    for (auto& kv : g_vmm.blocks) {
        VmmBlock& blk = kv.second;
        if (!blk.is_sleeping || blk.is_imported) continue;
        if (wake_block_locked(blk, prop) != VMM_OK) {
            std::string err = g_vmm.last_err;
            // Roll back blocks already woken so the caller sees a consistent all-sleeping state.
            for (auto it = woken.rbegin(); it != woken.rend(); ++it) {
                auto rb = g_vmm.blocks.find(*it);
                if (rb == g_vmm.blocks.end()) continue;
                if (sleep_block_locked(rb->second) != VMM_OK) {
                    err += "; wake rollback sleep failed for block: ";
                    err += g_vmm.last_err;
                }
            }
            g_vmm.last_err = err;
            return VMM_ERR_CUDA;
        }
        woken.push_back(kv.first);
    }
    auto t1 = std::chrono::steady_clock::now();
    g_vmm.last_wake_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return VMM_OK;
}

VMM_EXPORT int vmm_get_stats(VmmStats* out_stats) {
    if (!out_stats) return VMM_ERR_CUDA;
    std::lock_guard<std::mutex> lock(g_vmm.mu);
    if (ensure_init_locked(0) != VMM_OK) return VMM_ERR_INIT;

    VmmStats stats = {};
    stats.granularity_bytes = g_vmm.granularity;
    stats.last_sleep_ms = g_vmm.last_sleep_ms;
    stats.last_wake_ms = g_vmm.last_wake_ms;
    for (const auto& kv : g_vmm.blocks) {
        const VmmBlock& blk = kv.second;
        stats.total_va_reserved_bytes += blk.aligned_size;
        if (blk.is_imported) stats.imported_block_count += 1;
        if (blk.is_sleeping) {
            stats.sleeping_block_count += 1;
        } else {
            stats.active_block_count += 1;
            stats.total_physical_mapped_bytes += blk.aligned_size;
        }
    }
    cuMemGetInfo(&stats.cuda_free_bytes, &stats.cuda_total_bytes);
    *out_stats = stats;
    return VMM_OK;
}

VMM_EXPORT const char* vmm_last_error(void) {
    std::lock_guard<std::mutex> lock(g_vmm.mu);
    thread_local std::string buf;
    buf = g_vmm.last_err;
    return buf.c_str();
}

#ifdef __linux__
// Helper hooks used by vmm_ipc_linux.cpp to look up handles cleanly
int vmm_internal_lookup_handle(void* ptr, CUmemGenericAllocationHandle* out_handle) {
    std::lock_guard<std::mutex> lock(g_vmm.mu);
    auto it = g_vmm.blocks.find(reinterpret_cast<uintptr_t>(ptr));
    if (it == g_vmm.blocks.end() || it->second.is_sleeping) return VMM_ERR_NOT_FOUND;
    if (it->second.is_imported) {
        g_vmm.last_err = "Cannot re-export an imported VMM block";
        return VMM_ERR_UNSUPPORTED;
    }
    *out_handle = it->second.handle;
    return VMM_OK;
}

int vmm_internal_register_imported(CUdeviceptr va_ptr, size_t aligned_size, CUmemGenericAllocationHandle handle) {
    std::lock_guard<std::mutex> lock(g_vmm.mu);
    if (ensure_init_locked(0) != VMM_OK) return VMM_ERR_INIT;
    if (g_vmm.blocks.find(static_cast<uintptr_t>(va_ptr)) != g_vmm.blocks.end()) {
        g_vmm.last_err = "VA range already registered";
        return VMM_ERR_CUDA;
    }
    int rc = map_and_set_access(va_ptr, aligned_size, handle);
    if (rc != VMM_OK) return rc;
    VmmBlock blk;
    blk.va_ptr = va_ptr;
    blk.aligned_size = aligned_size;
    blk.requested_size = aligned_size;
    blk.handle = handle;
    blk.is_sleeping = false;
    blk.is_imported = true;
    g_vmm.blocks[static_cast<uintptr_t>(va_ptr)] = blk;
    return VMM_OK;
}
#endif
