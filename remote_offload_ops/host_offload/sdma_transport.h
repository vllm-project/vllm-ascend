// SPDX-License-Identifier: Apache-2.0
/**
 * @file sdma_transport.h
 * @brief 将多个 Host Context 的锁页回包异步搬到调用方提供的设备内存。
 *
 * 每个 Context 独占一段源区和一个尾事件，所有 Context 共用一条专用流。
 * 由单一线程推进传输。创建、推进和销毁须使用同一 ACL 上下文，并串行交接所有权。
 * 本模块不管理进程的 ACL 生命周期，也不决定设备槽位或回包协议。
 */
#pragma once

#include <acl/acl.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sdma {
struct DeviceRegion {
    void* data = nullptr;
    size_t bytes = 0;
};

/// 两个目标区可以来自不同分配。owner 持有两者的生命周期，例如包含两个 Tensor 的对象。
/// 仅搬运连续数据时可以省略 completion。调用方负责保证设备消费者已归还待写槽位。
struct DeviceTargets {
    DeviceRegion staging;
    DeviceRegion completion;
    std::shared_ptr<void> owner;
};

enum class Target { Staging, Completion };

/// 偏移和长度均以字节为单位。源偏移相对本 Context，目标偏移相对选定设备区。
struct CopyRange {
    size_t source;
    size_t destination;
    size_t bytes;
    Target target = Target::Staging;
};

class SdmaTransport {
public:
    /// 分配连续的 contexts × stride 字节锁页源区，供 Gather Worker 就地写入。
    SdmaTransport(size_t contexts, size_t stride, DeviceTargets targets);
    ~SdmaTransport();
    SdmaTransport(const SdmaTransport&) = delete;
    SdmaTransport& operator=(const SdmaTransport&) = delete;

    /// 仅在本 Context 空闲时借出地址。缓存该地址的 Worker 也必须遵守相同的复用限制。
    [[nodiscard]] uint8_t* HostData(size_t id);

    /// Begin 后仍可填充未提交的区间。已入队区间只读，直到尾事件完成。
    void Begin(size_t id);
    void Enqueue(size_t id, const CopyRange* ranges, size_t count);
    void RecordDone(size_t id);
    [[nodiscard]] bool Completed(size_t id);
    void Wait(size_t id);

    /// 最终停用并排空专用流，包含尚未记录事件的部分提交。失败时不能回收或改写目标区。
    /// 排空仅确认 DMA 不再访问内存，不代表未完整提交的回包成功。
    [[nodiscard]] aclError Drain() noexcept;

private:
    enum class State { Idle, Open, Submitted, Pending, Done };
    struct Context {
        aclrtEvent event = nullptr;
        State state = State::Idle;
    };

    Context& Active(size_t id);
    const DeviceRegion& Region(Target target) const;
    void CheckTransfer(aclError rc, const char* operation);
    void Release() noexcept;

    const size_t stride_;
    std::unique_ptr<DeviceTargets> targets_;
    std::vector<Context> contexts_;
    void* host_ = nullptr;
    aclrtStream stream_ = nullptr;
    bool stopped_ = false;
    bool drained_ = false;
};
}  // namespace sdma
