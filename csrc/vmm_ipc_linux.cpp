#include "vmm_core.h"

#ifdef __linux__
#include <cuda.h>
#include <cstring>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

extern int vmm_internal_lookup_handle(void* ptr, CUmemGenericAllocationHandle* out_handle);
extern int vmm_internal_register_imported(CUdeviceptr va_ptr, size_t aligned_size, CUmemGenericAllocationHandle handle);

VMM_EXPORT int vmm_ipc_export_fd(void* ptr, int* out_fd) {
    if (!ptr || !out_fd) return VMM_ERR_CUDA;
    CUmemGenericAllocationHandle handle = 0;
    int rc = vmm_internal_lookup_handle(ptr, &handle);
    if (rc != VMM_OK) return rc;

    int fd = -1;
    CUresult res = cuMemExportToShareableHandle(
        &fd,
        handle,
        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
        0
    );
    if (res != CUDA_SUCCESS) return VMM_ERR_CUDA;
    *out_fd = fd;
    return VMM_OK;
}

VMM_EXPORT int vmm_ipc_import_fd(int fd, size_t aligned_size, void** out_ptr) {
    if (fd < 0 || aligned_size == 0 || !out_ptr) return VMM_ERR_CUDA;
    if (vmm_init(0) != VMM_OK) return VMM_ERR_INIT;

    CUmemGenericAllocationHandle handle = 0;
    CUresult res = cuMemImportFromShareableHandle(
        &handle,
        reinterpret_cast<void*>(static_cast<uintptr_t>(fd)),
        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    );
    if (res != CUDA_SUCCESS) return VMM_ERR_CUDA;

    CUdeviceptr va_ptr = 0;
    res = cuMemAddressReserve(&va_ptr, aligned_size, 0, 0, 0);
    if (res != CUDA_SUCCESS) {
        cuMemRelease(handle);
        return VMM_ERR_CUDA;
    }

    int rc = vmm_internal_register_imported(va_ptr, aligned_size, handle);
    if (rc != VMM_OK) {
        cuMemAddressFree(va_ptr, aligned_size);
        cuMemRelease(handle);
        return rc;
    }
    *out_ptr = reinterpret_cast<void*>(va_ptr);
    return VMM_OK;
}

VMM_EXPORT int vmm_ipc_send_fd(const char* socket_path, int fd, size_t aligned_size) {
    int sock = socket(AF_UNIX, SOCK_STREAM, 0);
    if (sock < 0) return VMM_ERR_CUDA;

    struct sockaddr_un addr = {};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, socket_path, sizeof(addr.sun_path) - 1);
    if (connect(sock, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
        close(sock);
        return VMM_ERR_CUDA;
    }

    struct msghdr msg = {};
    struct iovec iov = {};
    iov.iov_base = &aligned_size;
    iov.iov_len = sizeof(aligned_size);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    char cmsg_buf[CMSG_SPACE(sizeof(int))] = {};
    msg.msg_control = cmsg_buf;
    msg.msg_controllen = sizeof(cmsg_buf);

    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(cmsg), &fd, sizeof(int));

    ssize_t sent = sendmsg(sock, &msg, 0);
    close(sock);
    return sent > 0 ? VMM_OK : VMM_ERR_CUDA;
}

VMM_EXPORT int vmm_ipc_recv_fd(const char* socket_path, int* out_fd, size_t* out_aligned_size) {
    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) return VMM_ERR_CUDA;

    unlink(socket_path);
    struct sockaddr_un addr = {};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, socket_path, sizeof(addr.sun_path) - 1);
    if (bind(srv, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0 || listen(srv, 1) < 0) {
        close(srv);
        return VMM_ERR_CUDA;
    }

    int cli = accept(srv, nullptr, nullptr);
    if (cli < 0) {
        close(srv);
        return VMM_ERR_CUDA;
    }

    struct msghdr msg = {};
    struct iovec iov = {};
    size_t sz = 0;
    iov.iov_base = &sz;
    iov.iov_len = sizeof(sz);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;

    char cmsg_buf[CMSG_SPACE(sizeof(int))] = {};
    msg.msg_control = cmsg_buf;
    msg.msg_controllen = sizeof(cmsg_buf);

    ssize_t recvd = recvmsg(cli, &msg, 0);
    close(cli);
    close(srv);
    if (recvd <= 0) return VMM_ERR_CUDA;

    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    if (!cmsg || cmsg->cmsg_type != SCM_RIGHTS) return VMM_ERR_CUDA;
    int fd = -1;
    std::memcpy(&fd, CMSG_DATA(cmsg), sizeof(int));
    *out_fd = fd;
    *out_aligned_size = sz;
    return VMM_OK;
}

#else

VMM_EXPORT int vmm_ipc_export_fd(void* /*ptr*/, int* /*out_fd*/) {
    return VMM_ERR_UNSUPPORTED_OS;
}

VMM_EXPORT int vmm_ipc_import_fd(int /*fd*/, size_t /*aligned_size*/, void** /*out_ptr*/) {
    return VMM_ERR_UNSUPPORTED_OS;
}

VMM_EXPORT int vmm_ipc_send_fd(const char* /*socket_path*/, int /*fd*/, size_t /*aligned_size*/) {
    return VMM_ERR_UNSUPPORTED_OS;
}

VMM_EXPORT int vmm_ipc_recv_fd(const char* /*socket_path*/, int* /*out_fd*/, size_t* /*out_aligned_size*/) {
    return VMM_ERR_UNSUPPORTED_OS;
}

#endif
