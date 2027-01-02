// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/magic.h>
#include <linux/memfd.h>
#include <sys/syscall.h>
#include <sys/vfs.h>
#endif

namespace remote_du {
// 生产 WRITE 源区固定使用真实 2MiB hugetlb；不改变 reply wire stride，不设小页回退。
// 所有映射/预触必须先于 MR 注册；调用方先排空 DMA、注销 MR，再销毁本对象。
class ReplyMemory {
public:
    static constexpr uint64_t kPageBytes=2ULL*1024*1024;
    static constexpr uint64_t RoundBytes(uint64_t bytes) {
        return !bytes || bytes>UINT64_MAX-(kPageBytes-1)
            ? throw std::invalid_argument("invalid hugetlb reply size")
            : (bytes+kPageBytes-1)&~(kPageBytes-1);
    }
    static std::unique_ptr<ReplyMemory> Create(uint64_t logicalBytes) {
        auto memory=std::unique_ptr<ReplyMemory>(new ReplyMemory(RoundBytes(logicalBytes)));
#ifdef __linux__
        memory->fd_=int(syscall(SYS_memfd_create,"du-reply-hugetlb-2m",
            MFD_CLOEXEC|MFD_HUGETLB|MFD_HUGE_2MB));
        if(memory->fd_<0) memory->Fail("memfd_create",errno);
        if(ftruncate(memory->fd_,off_t(memory->bytes_))!=0) memory->Fail("ftruncate",errno);
        memory->Inspect();
        memory->MapAndPopulate();
        memory->Log("create",logicalBytes);
        return memory;
#else
        memory->Fail("Linux hugetlb memfd required",ENOTSUP);
#endif
    }
    // wrapper 持有 fd；child 打开同一物理 backing，而不是为每个端口复制一份 reply。
    // dev/inode/尺寸检查拒绝 wrapper 退出后的陈旧 /proc/PID/fd 路径被意外复用。
    static std::unique_ptr<ReplyMemory> Open(const std::string& path,uint64_t mappedBytes,
        uint64_t expectedDevice,uint64_t expectedInode) {
        if(mappedBytes!=RoundBytes(mappedBytes))
            throw std::invalid_argument("shared hugetlb reply size must be 2MiB aligned");
        auto memory=std::unique_ptr<ReplyMemory>(new ReplyMemory(mappedBytes));
#ifdef __linux__
        memory->fd_=open(path.c_str(),O_RDWR|O_CLOEXEC);
        if(memory->fd_<0) memory->Fail("open shared reply",errno);
        memory->Inspect();
        if(memory->device_!=expectedDevice || memory->inode_!=expectedInode)
            memory->Fail("shared reply device/inode mismatch (stale wrapper)",EINVAL);
        memory->MapAndPopulate();
        memory->Log("attach",mappedBytes);
        return memory;
#else
        (void)path; (void)expectedDevice; (void)expectedInode;
        memory->Fail("Linux hugetlb memfd required",ENOTSUP);
#endif
    }
    ~ReplyMemory() {
        if(data_) munmap(data_,size_t(bytes_));
        if(fd_>=0) close(fd_);
    }
    ReplyMemory(const ReplyMemory&)=delete;
    ReplyMemory& operator=(const ReplyMemory&)=delete;
    uint8_t* data() const { return static_cast<uint8_t*>(data_); }
    uint64_t bytes() const { return bytes_; }
    uint64_t device() const { return device_; }
    uint64_t inode() const { return inode_; }
    std::string path() const { return "/proc/"+std::to_string(getpid())+"/fd/"+std::to_string(fd_); }
private:
    explicit ReplyMemory(uint64_t bytes):bytes_(bytes) {
        if(bytes>uint64_t(std::numeric_limits<size_t>::max()) ||
            bytes>uint64_t(std::numeric_limits<off_t>::max()))
            throw std::invalid_argument("hugetlb reply size exceeds address/file range");
    }
    [[noreturn]] void Fail(const char* stage,int error) const {
        throw std::runtime_error(std::string("DU reply hugetlb-2m ")+stage+
            " failed: mapped_bytes="+std::to_string(bytes_)+
            " pages_2m="+std::to_string(bytes_/kPageBytes)+
            " errno="+std::to_string(error)+" ("+std::strerror(error)+
            "); reserve sufficient 2MiB hugepages in the selected NUMA/cpuset; check hugetlb cgroup quota, "
            "CAP_IPC_LOCK/hugetlb_shm_group and MADV_POPULATE_WRITE (Linux 5.14+ or backport); no small-page fallback");
    }
#ifdef __linux__
    void Inspect() {
        struct stat st{};
        struct statfs fs{};
        if(fstat(fd_,&st)!=0) Fail("fstat",errno);
        if(st.st_size<0 || uint64_t(st.st_size)!=bytes_) Fail("backing size mismatch",EINVAL);
        if(fstatfs(fd_,&fs)!=0) Fail("fstatfs",errno);
        if(uint64_t(fs.f_type)!=uint64_t(HUGETLBFS_MAGIC) || uint64_t(fs.f_bsize)!=kPageBytes)
            Fail("backing is not 2MiB hugetlbfs",EINVAL);
        device_=uint64_t(st.st_dev); inode_=uint64_t(st.st_ino);
    }
    void MapAndPopulate() {
        data_=mmap(nullptr,size_t(bytes_),PROT_READ|PROT_WRITE,MAP_SHARED,fd_,0);
        if(data_==MAP_FAILED) { data_=nullptr; Fail("mmap",errno); }
        // 先安装所有 PTE 并暴露 node/cgroup 大页不足错误，不能等 memset 首触发 SIGBUS。
        // 只继承调用线程内存策略，不修改 Store 的 interleave 或已注册映射。
#ifdef MADV_POPULATE_WRITE
        if(madvise(data_,size_t(bytes_),MADV_POPULATE_WRITE)!=0) Fail("MADV_POPULATE_WRITE",errno);
#else
        Fail("headers lack MADV_POPULATE_WRITE",ENOTSUP);
#endif
    }
    void Log(const char* action,uint64_t logicalBytes) const {
        std::printf("DU_REPLY_MEMORY action=%s pages=hugetlb-2m logical_bytes=%llu mapped_bytes=%llu "
            "pages_2m=%llu va=%p backing_dev=%llu backing_inode=%llu prefault=populate_write fallback=off\n",
            action,(unsigned long long)logicalBytes,(unsigned long long)bytes_,
            (unsigned long long)(bytes_/kPageBytes),data_,
            (unsigned long long)device_,(unsigned long long)inode_);
        std::fflush(stdout);
    }
#endif
    void* data_=nullptr;
    int fd_=-1;
    uint64_t bytes_=0,device_=0,inode_=0;
};
} // namespace remote_du
