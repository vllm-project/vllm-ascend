// SPDX-License-Identifier: Apache-2.0
/**
 * @file sdma_transport.cpp
 * @brief 管理共享 H2D 流、锁页源区和每个 Context 的提交与完成状态。
 *
 * 同流内的拷贝按入队顺序执行。尾事件只标记本次提交的终点，不要求其它 Context
 * 同时结束。若 ACL 报错，流上可能已有部分拷贝，立即停止接单，退出时统一排空。
 */
#include "sdma_transport.h"

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace sdma {
namespace {
/// 将初始化或传输错误连同 ACL 操作名交给调用方处理。
void Check(aclError rc, const char* operation)
{
    if (rc != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed, ACL error " + std::to_string(rc));
    }
}

/// 清理阶段仅记录错误，保证其余已创建的资源仍有机会释放。
void CheckCleanup(aclError rc, const char* operation) noexcept
{
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "%s failed during cleanup, ACL error %d\n", operation, rc);
    }
}

/// 校验非空设备区间及其最后一个字节的地址是否可表示。
bool ValidRegion(const DeviceRegion& region)
{
    return region.data && region.bytes &&
           region.bytes - 1 <= std::numeric_limits<uintptr_t>::max() - reinterpret_cast<uintptr_t>(region.data);
}

/// 检查非空拷贝区间是否越界，先减后比以避免 offset + bytes 回绕。
bool Fits(size_t capacity, size_t offset, size_t bytes)
{
    return bytes && bytes <= capacity && offset <= capacity - bytes;
}
}  // namespace

/// 为所有 Context 分配一块按 stride 切分的锁页内存，共用一条 H2D 流，各自持有尾事件。
SdmaTransport::SdmaTransport(size_t contexts, size_t stride, DeviceTargets targets)
    : stride_(stride), targets_(std::make_unique<DeviceTargets>(std::move(targets)))
{
    if (!contexts || !stride || contexts > std::numeric_limits<size_t>::max() / stride) {
        throw std::invalid_argument("invalid SDMA source dimensions");
    }
    const auto& completion = targets_->completion;
    if (!targets_->owner || !ValidRegion(targets_->staging) ||
        ((completion.data || completion.bytes) && !ValidRegion(completion))) {
        throw std::invalid_argument("invalid SDMA device regions or missing owner");
    }
    contexts_.resize(contexts);
    try {
        Check(aclrtMallocHost(&host_, contexts * stride), "aclrtMallocHost");
        Check(aclrtCreateStream(&stream_), "aclrtCreateStream");
        for (auto& context : contexts_) {
            Check(aclrtCreateEventWithFlag(&context.event, ACL_EVENT_SYNC), "aclrtCreateEventWithFlag");
        }
    } catch (...) {
        // 初始化期间尚未提交任何 DMA，可直接回收已创建的资源。
        Release();
        throw;
    }
}

/// 销毁前排空所有已提交的拷贝，包括因异常而未能记录尾事件的批次。
SdmaTransport::~SdmaTransport()
{
    const auto rc = Drain();
    if (rc != ACL_SUCCESS) {
        // 无法确认 DMA 已停止。保留源区、流、事件和目标持有者，避免异步访问已释放的内存。
        CheckCleanup(rc, "aclrtSynchronizeStream");
        (void)targets_.release();
        return;
    }
    Release();
}

/// 只在尚未提交过搬运或流已排空时调用，按事件、流、锁页内存的顺序释放。
void SdmaTransport::Release() noexcept
{
    for (auto& context : contexts_) {
        if (context.event) {
            CheckCleanup(aclrtDestroyEvent(context.event), "aclrtDestroyEvent");
        }
    }
    if (stream_) {
        CheckCleanup(aclrtDestroyStream(stream_), "aclrtDestroyStream");
    }
    if (host_) {
        CheckCleanup(aclrtFreeHost(host_), "aclrtFreeHost");
    }
}

/// 停止接收新任务并等待整条流。成功只保证 DMA 已停止访问内存，不能替代设备消费确认。
aclError SdmaTransport::Drain() noexcept
{
    stopped_ = true;
    if (drained_) {
        return ACL_SUCCESS;
    }
    const auto rc = aclrtSynchronizeStreamWithTimeout(stream_, 30000);
    drained_ = rc == ACL_SUCCESS;
    return rc;
}

/// 提交或查询失败时停用整条共享流，避免其他 Context 继续使用状态未知的传输资源。
void SdmaTransport::CheckTransfer(aclError rc, const char* operation)
{
    if (rc != ACL_SUCCESS) {
        stopped_ = true;
        Check(rc, operation);
    }
}

/// 检查传输模块是否仍可用，再按 id 取得对应 Context。
SdmaTransport::Context& SdmaTransport::Active(size_t id)
{
    if (stopped_) {
        throw std::logic_error("SDMA transport stopped");
    }
    return contexts_.at(id);
}

/// 返回空闲 Context 的锁页起始地址。已提交区间在尾事件完成前不可写。
uint8_t* SdmaTransport::HostData(size_t id)
{
    const auto state = Active(id).state;
    if (state != State::Idle && state != State::Done) {
        throw std::logic_error("SDMA source context still in use");
    }
    return static_cast<uint8_t*>(host_) + id * stride_;
}

/// 开启一个回包的提交窗口，仅允许首次使用或上一轮已确认完成的 Context 进入。
void SdmaTransport::Begin(size_t id)
{
    auto& context = Active(id);
    if (context.state != State::Idle && context.state != State::Done) {
        throw std::logic_error("SDMA context already in use");
    }
    context.state = State::Open;
}

/// 选择回包区或独立的完成标记区，目标偏移按所选区域分别计算。
const DeviceRegion& SdmaTransport::Region(Target target) const
{
    switch (target) {
        case Target::Staging:
            return targets_->staging;
        case Target::Completion:
            return targets_->completion;
    }
    throw std::invalid_argument("invalid SDMA target");
}

/// 整批检查边界后按顺序异步提交，允许后续追加分段。返回时源区仍可能被 SDMA 读取。
void SdmaTransport::Enqueue(size_t id, const CopyRange* ranges, size_t count)
{
    auto& context = Active(id);
    if (context.state != State::Open && context.state != State::Submitted) {
        throw std::logic_error("SDMA context is not open for submission");
    }
    if (!ranges || !count) {
        throw std::invalid_argument("empty SDMA batch");
    }
    // 先检查整批，避免第二个区间越界时，第一个区间已经提交。
    for (size_t i = 0; i < count; ++i) {
        const auto& r = ranges[i];
        if (!Fits(stride_, r.source, r.bytes) || !Fits(Region(r.target).bytes, r.destination, r.bytes)) {
            throw std::invalid_argument("invalid SDMA range " + std::to_string(i));
        }
    }
    const auto* source = static_cast<const uint8_t*>(host_) + id * stride_;
    for (size_t i = 0; i < count; ++i) {
        const auto& r = ranges[i];
        const auto& region = Region(r.target);
        auto* destination = static_cast<uint8_t*>(region.data) + r.destination;
        CheckTransfer(aclrtMemcpyAsync(destination, region.bytes - r.destination, source + r.source, r.bytes,
                                      ACL_MEMCPY_HOST_TO_DEVICE, stream_), "aclrtMemcpyAsync H2D");
    }
    context.state = State::Submitted;
}

/// 在最后一次拷贝之后记录尾事件，封闭本轮提交窗口，等待 Completed 或 Wait 确认。
void SdmaTransport::RecordDone(size_t id)
{
    auto& context = Active(id);
    if (context.state != State::Submitted) {
        throw std::logic_error("SDMA context requires copies before recording its event");
    }
    CheckTransfer(aclrtRecordEvent(context.event, stream_), "aclrtRecordEvent");
    context.state = State::Pending;
}

/// 供 Pump 非阻塞轮询。返回 false 时可继续推进其他组，返回 true 时本轮源区已读完。
bool SdmaTransport::Completed(size_t id)
{
    auto& context = Active(id);
    if (context.state == State::Done) {
        return true;
    }
    if (context.state != State::Pending) {
        throw std::logic_error("SDMA context has no recorded event");
    }
    aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
    CheckTransfer(aclrtQueryEventStatus(context.event, &status), "aclrtQueryEventStatus");
    if (status != ACL_EVENT_RECORDED_STATUS_COMPLETE) {
        return false;
    }
    context.state = State::Done;
    return true;
}

/// 阻塞等待指定 Context 的尾事件，无需等待排在它之后的其他拷贝。
void SdmaTransport::Wait(size_t id)
{
    auto& context = Active(id);
    if (context.state == State::Done) {
        return;
    }
    if (context.state != State::Pending) {
        throw std::logic_error("SDMA context has no recorded event");
    }
    CheckTransfer(aclrtSynchronizeEvent(context.event), "aclrtSynchronizeEvent");
    context.state = State::Done;
}
}  // namespace sdma
