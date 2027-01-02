// SPDX-License-Identifier: Apache-2.0
/**
 * @file sdma_selection.h
 * @brief 将生产 SelectionPump 的分段、回包和完成回调绑定到专用 SDMA 流。
 *
 * 一次 Run 处理同一 Full 层的所有活跃组。输入只需 CPU 可读，不要求使用锁页内存。
 * 成功返回后可复用 TopK。异常时先销毁 Selection 以停止 Worker，再释放输入。
 */
#pragma once

#include "remote_selection_session.h"
#include "sdma_transport.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sdma {
/// 一组已就绪的 v5 请求。TopK 按 [batch, kQueries, kTopk] 连续存放，长度以元素计。
struct Command {
    remote_du::Request request{};
    std::array<remote_du::DescriptorV4, remote_du::kMaxGroup> rows{};
    const int32_t* topk = nullptr;
    size_t topkCount = 0;
};

class Selection {
public:
    Selection(const remote_du::Init& init, const remote_du::SelectionTopology& topology,
              const std::vector<int32_t>& owners, std::shared_ptr<const remote_du::PageSource> source,
              const remote_du::ExecutionOptions& options, const std::vector<uint32_t>& cpus,
              const std::vector<uint32_t>& siblings, DeviceTargets targets);

    /// 单线程调用。所有层的尾事件和 CPU 收尾完成后返回，设备消费由调用方确认。
    void Run(const std::vector<Command>& commands);
    /// 沿用已有的 Quiescent 和 RefreshSource 接口，消费确认与页表由上游提供。
    remote_du::SelectionSession& Session() { return session_; }
    aclError Drain() noexcept { return transport_.Drain(); }

private:
    void Validate(const std::vector<Command>& commands) const;
    void Begin(uint32_t id);
    void Payload(uint32_t id, size_t offset, size_t bytes);
    void Submit(uint32_t id, size_t payload, size_t metadata);

    struct Progress {
        size_t slot = 0, sent = 0;
    };
    std::array<Progress, 2> progress_{};
    std::array<uint64_t, kRawUbCommandSlots> generations_{};
    bool failed_ = false;
    SdmaTransport transport_;
    remote_du::SelectionSession session_;
    remote_du::SelectionPump pump_;
};
}  // namespace sdma
