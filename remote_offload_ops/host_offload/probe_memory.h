// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cerrno>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <unistd.h>
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sched.h>
#endif

namespace host_probe {
// 显式启用的穿刺/生产工作区：不是 mlock，失败不回退普通内存。
// 针对 openEuler hisi_soc_cache_mgmt 的 mmap ABI；不猜测不同版本的 ioctl。
class Memory {
public:
    Memory() = default;
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
    // 仅分配期间改变当前线程 affinity，避免改变后续 worker 继承的 cpuset。
    void AllocateOnCpu(size_t bytes, bool locked, const std::string& device, int cpu) {
#ifdef __linux__
        struct Restore {
            cpu_set_t previous{}; bool active=false;
            ~Restore() { if(active && sched_setaffinity(0,sizeof(previous),&previous)) std::terminate(); }
        } restore;
        if(cpu>=0) {
            if(cpu>=CPU_SETSIZE || sched_getaffinity(0,sizeof(restore.previous),&restore.previous) ||
                !CPU_ISSET(cpu,&restore.previous)) throw std::runtime_error("allocation CPU outside allowed affinity");
            cpu_set_t one; CPU_ZERO(&one); CPU_SET(cpu,&one);
            if(sched_setaffinity(0,sizeof(one),&one)) throw std::runtime_error("cannot bind allocation CPU");
            restore.active=true;
        }
#else
        if(cpu>=0) throw std::runtime_error("allocation CPU requires Linux");
#endif
        // 本机驱动部分配置拒绝512KiB；normal/L3使用同样的最小容量及向上取整。
        Allocate(bytes < (1U<<20) ? (1U<<20) : bytes,locked,device);
        std::memset(data_,0,bytes_); // 在所选CPU上首次触页；不是对未来DMA进行cache maintenance。
    }
    ~Memory() {
#ifdef __linux__
        if (locked_) { if (data_) munmap(data_, bytes_); return; }
#endif
        std::free(data_);
    }
    void Allocate(size_t bytes, bool locked, const std::string& device) {
        if (data_ || !bytes) throw std::invalid_argument("invalid probe allocation");
        const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0) throw std::runtime_error("cannot determine page size");
        // 同一尺寸、同一对齐的 A/B。L3 驱动通常要求连续且按长度对齐的区域。
        bytes_ = size_t(page);
        while (bytes_ < bytes) {
            if (bytes_ > SIZE_MAX / 2) throw std::overflow_error("probe allocation overflow");
            bytes_ *= 2;
        }
        if (!locked) {
            const int rc = posix_memalign(&data_, size_t(page), bytes_);
            if (rc) throw std::runtime_error("probe posix_memalign: " + std::string(std::strerror(rc)));
            return;
        }
#ifdef __linux__
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(allowed), &allowed) || CPU_COUNT(&allowed) != 1)
            throw std::runtime_error("L3 mmap requires allocating thread bound to exactly one CPU");
        const int fd = open(device.c_str(), O_RDWR | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("open " + device + ": " + std::strerror(errno));
        void* mapped = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        const int error = errno;
        close(fd);
        if (mapped == MAP_FAILED)
            throw std::runtime_error("L3 mmap " + device + " bytes=" + std::to_string(bytes_) + ": " + std::strerror(error));
        data_ = mapped;
        locked_ = true;
#else
        (void)device;
        throw std::runtime_error("L3 probe requires Linux hisi_soc_cache_mgmt; no RAM fallback");
#endif
    }
    void* data() const { return data_; }
    size_t bytes() const { return bytes_; }
private:
    void* data_ = nullptr;
    size_t bytes_ = 0;
#ifdef __linux__
    bool locked_ = false;
#endif
};
} // namespace host_probe
