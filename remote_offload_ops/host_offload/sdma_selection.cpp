// SPDX-License-Identifier: Apache-2.0
/**
 * @file sdma_selection.cpp
 * @brief 推进真实 DU 和跨层 Gather，按设备代次发布回包，再由尾事件放行 CPU Commit。
 */
#include "sdma_selection.h"

#include <chrono>
#include <limits>
#include <utility>

namespace sdma {
using namespace remote_du;

/// 在派发任何任务前检查完整的设备环，避免运行到后续层才发现回包区不足。
static DeviceTargets CheckTargets(DeviceTargets targets)
{
    if (!targets.completion.data || targets.completion.bytes < kRawUbCommandSlots * kRawUbCompletionStride ||
        targets.staging.bytes < kRawUbCommandSlots * kReplyStride) {
        throw std::invalid_argument("SDMA requires full staging and Completion rings");
    }
    return targets;
}

/// 只调整当前会话的副本，让分段 Gather 直接向 SDMA 锁页源区流式写入。
static ExecutionOptions SdmaOptions(ExecutionOptions options)
{
    options.streamingGather = true;
    return options;
}

/// 将 Store 页表交给生产 Session，将锁页源区和三个传输回调交给 Pump。
/// Worker 直接把选中的 KV 写到 SDMA 源区，生命周期由 transport_ 覆盖。
Selection::Selection(const Init& init, const SelectionTopology& topology, const std::vector<int32_t>& owners,
                     std::shared_ptr<const PageSource> source, const ExecutionOptions& options,
                     const std::vector<uint32_t>& cpus, const std::vector<uint32_t>& siblings, DeviceTargets targets)
    : transport_(options.concurrency, kReplyStride, CheckTargets(std::move(targets))),
      session_(init, owners, DecodeTopology(init, topology), options.concurrency, cpus, SdmaOptions(options), siblings, source),
      // Pump 按 id * kReplyStride 切分锁页源区。Gather 写入的地址也是 SDMA 读取的地址。
      pump_(session_, transport_.HostData(0),
            [this](auto id, auto payload, auto metadata) { Submit(id, payload, metadata); },
            [this](auto id) { return transport_.Completed(id); },
            [this](auto id, auto offset, auto bytes) { Payload(id, offset, bytes); })
{
    if (!source || init.version != kSelectionVersion || (init.reserved & ~kInitReserved) != kInitGroupGather ||
        !options.validateTopk) {
        throw std::invalid_argument("SDMA requires bound pages, v5 group Gather and validated TopK");
    }
    session_.BeginStep({});  // 首条命令到达前，让常驻 Worker 和 Helper 休眠。
}

/// 为当前层开启一次传输。id 选择 Host 源区，generation 选择 HBM 回包槽，二者独立复用。
void Selection::Begin(uint32_t id)
{
    // Context 属于 CPU Worker，槽号由每层的 transfer generation 决定。
    const auto generation = session_.request(id).generation;
    const auto slot = (generation - 1) % kRawUbCommandSlots;
    if (generation <= generations_[slot]) {
        throw std::logic_error("stale SDMA reply generation");
    }
    generations_[slot] = generation;
    progress_[id].slot = slot;
    progress_[id].sent = 0;
    transport_.Begin(id);
}

/// 提交 Gather 已完成的连续 KV 区间。offset 相对 payload 起点，必须与上次提交的末尾相接。
void Selection::Payload(uint32_t id, size_t offset, size_t bytes)
{
    auto& p = progress_[id];
    const auto total = size_t(session_.response(id).missCount) * kTokenBytes;
    if (offset != p.sent || offset > total || bytes > total - offset) {
        throw std::logic_error("non-contiguous SDMA payload");
    }
    const CopyRange copy{kPayloadOffset + offset, p.slot * kReplyStride + kPayloadOffset + offset, bytes};
    transport_.Enqueue(id, &copy, 1);
    p.sent += bytes;
}

/// 补交剩余 payload，再发布元数据、Completion 和尾事件。即使没有 Miss 也要通知设备。
/// 返回表示已入队，Pump 还需轮询尾事件才能完成本次 CPU 任务。
void Selection::Submit(uint32_t id, size_t payload, size_t metadata)
{
    static_assert(offsetof(Response, generation) == 0 && offsetof(RawUbCompletionSlot, observedGeneration) == 0);
    const auto& r = session_.response(id);
    const auto& p = progress_[id];
    if (r.status != OK || r.generation != generations_[p.slot] || metadata < sizeof(Response) ||
        metadata > kPayloadOffset || p.sent + payload != size_t(r.missCount) * kTokenBytes) {
        throw std::runtime_error("invalid DU reply for SDMA");
    }
    if (payload) {
        Payload(id, p.sent, payload);
    }
    // 同一条流先向设备写入元数据和 8 字节完成代次，再记录供 CPU 查询的尾事件。零 Miss 也要发布。
    const CopyRange tail[] = {{0, p.slot * kReplyStride, metadata},
                              {0, p.slot * kRawUbCompletionStride, sizeof(uint64_t), Target::Completion}};
    transport_.Enqueue(id, tail, 2);
    transport_.RecordDone(id);
}

/// 在派发任何 Worker 前检查整批形状，防止跨组重复行、截断的 TopK 或不同层的命令混用。
void Selection::Validate(const std::vector<Command>& commands) const
{
    if (commands.empty() || commands.size() > session_.concurrency()) {
        throw std::invalid_argument("invalid active group count");
    }
    const auto& first = commands.front().request;
    const auto& init = session_.config();
    if (!first.generation || first.generation > std::numeric_limits<uint64_t>::max() - (kRawUbCommandSlots - 1)) {
        throw std::invalid_argument("invalid SDMA generation");
    }
    uint32_t seen = 0;
    size_t batch = 0;
    for (size_t id = 0; id < commands.size(); ++id) {
        const auto& cmd = commands[id];
        const auto& r = cmd.request;
        batch += r.batch;
        if (r.group != id || r.layer != first.layer || r.generation != first.generation + id ||
            !r.batch || r.batch > kMaxGroup || batch > init.batch || !cmd.topk ||
            cmd.topkCount != size_t(r.batch) * kQueries * kTopk) {
            throw std::invalid_argument("invalid SDMA request group or TopK length");
        }
        for (uint32_t i = 0; i < r.batch; ++i) {
            const auto row = cmd.rows[i].row;
            if (row >= init.requests || (seen & (1U << row))) {
                throw std::invalid_argument("invalid or duplicate SDMA request row");
            }
            seen |= 1U << row;
        }
    }
}

/// 每个活跃组执行一次 DU，后继共享层沿用该组的选择结果，从各自的 KV 页重新 Gather。
/// 每组独立提交和收尾，设备按各自的 Completion 取数。
void Selection::Run(const std::vector<Command>& commands)
{
    if (failed_) throw std::logic_error("cannot reuse a failed SDMA selection");
    Validate(commands);
    // 派发后若中途失败，可能仍有 Worker 或拷贝在途。仅整批收尾成功才能再次运行。
    failed_ = true;
    const auto count = commands.size();
    for (uint32_t id = 0; id < count; ++id) {
        const auto& cmd = commands[id];
        const auto& r = cmd.request;
        if (!pump_.Start(id, r, cmd.rows.data(), cmd.topk)) {
            throw std::runtime_error("selection plan still busy or invalid command");
        }
        Begin(id);
    }

    const auto layers = session_.payloadLayers(0).size();
    // 命令已唤醒 Worker。最后一层的所有活跃组完成后，允许它们再次休眠。
    StepBegin step{};
    step.epoch = commands.front().request.generation;
    step.groups = count;
    for (uint32_t id = 0; id < count; ++id) {
        step.finalGeneration[id] = commands[id].request.generation + (layers - 1) * session_.concurrency();
    }
    session_.BeginStep(step);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    std::array<uint32_t, 2> finished{};
    size_t remaining = count * layers;
    while (remaining) {
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("DU/Gather/SDMA timed out");
        }
        for (uint32_t id = 0; id < count; ++id) {
            if (finished[id] == layers) {
                continue;
            }
            pump_.Tick(id);
            if (session_.active(id)) {
                continue;
            }
            ++finished[id];
            --remaining;
            if (finished[id] < layers) {
                if (!pump_.StartNext(id)) {
                    throw std::logic_error("missing successor Gather");
                }
                Begin(id);
            }
        }
    }
    failed_ = false;
}
}  // namespace sdma
