// SPDX-License-Identifier: Apache-2.0
/**
 * @file gather_fixture.h
 * @brief 为 SDMA 基准准备可重复的 CPU Gather 输入，并使用生产 Session 聚合 KV 数据。
 *
 * FrozenGroup 保存一组请求的 Miss 计划，代替模型运行时的 TopK 和 DU 分类。
 * GatherStore 提供只读 KV 和页表，GatherFixture 负责冻结计划和 Worker。
 * 每轮由 Worker 从页表定位离散 Token，直接写入调用方提供的锁页回包区。
 * 本文件负责计时和校验聚合结果，H2D 的提交与等待由调用方控制。
 */
#pragma once

#include "../frozen_fixture.h"
#include "../../../test/remote_du_interval_gather.h"
#include "../../../host_offload/remote_du_session.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include <sys/statvfs.h>

namespace sdma {
/// batch 是总请求数，misses 是每个请求需要从 CPU 取回的 Token 数。
struct GatherOptions {
    uint32_t batch = 16;
    uint32_t misses = 400;
    uint32_t workers = 7;
    uint32_t capacity = 131072;
    uint32_t chunkKiB = 512;
    std::vector<uint32_t> cpus;
    std::vector<uint32_t> siblings;

    // 协议限制每组最多 kMaxGroup 个请求，基准为每个组分配一个 Session Context。
    uint32_t Groups() const
    {
        return (batch + remote_du::kMaxGroup - 1) / remote_du::kMaxGroup;
    }

    size_t PayloadBytes(uint32_t group) const
    {
        const auto rows = std::min(remote_du::kMaxGroup, batch - group * remote_du::kMaxGroup);
        return size_t(rows) * misses * remote_du::kTokenBytes;
    }

    void Validate() const
    {
        using namespace remote_du;
        if (!batch || batch > 2 * kMaxGroup || misses > kTopk ||
            !workers || workers > Groups() * kMaxGroup) {
            throw std::invalid_argument("need bs 1..32, misses 0..2048, workers 1..16 (1..32 for bs > 16)");
        }
        if (chunkKiB != 512 && (!chunkKiB || chunkKiB % 1024 || chunkKiB > 64 * 1024)) {
            throw std::invalid_argument("chunk must be 512 KiB or 1..64 whole MiB");
        }
        if (capacity < 8192 || capacity > 262144 || capacity % kPageTokens) {
            throw std::invalid_argument("source-capacity must be a multiple of 128 in [8192, 262144]");
        }
        // Session 缺省会用主核编号 + 1 推导兄弟核。x86 编号不保证连续，必须显式配对。
        if (!cpus.empty() || !siblings.empty()) {
            if (cpus.size() != workers || siblings.size() != workers) {
                throw std::invalid_argument("provide both --cpus and --sibling-cpus with one pair per worker");
            }
            CheckCpuList(cpus);
            CheckSiblingCpus(cpus, siblings, workers);
        }
    }
};

/// 每组最多 16 个请求。保留独立的原始 Token 列表，校验不依赖生产代码解析出的地址或偏移。
struct FrozenGroup {
    static constexpr uint8_t kGuard = 0xa5;
    remote_du::Request request{};
    std::array<uint32_t, remote_du::kMaxGroup> rows{};
    std::vector<std::vector<int32_t>> tokens;
    std::vector<uint8_t> snapshot;
    uint8_t* reply;
    size_t payloadBytes;

    FrozenGroup(const GatherOptions& options, uint32_t group, std::mt19937& rng, uint8_t* buffer)
        : snapshot(remote_du::kPayloadOffset), reply(buffer + group * remote_du::kReplyStride),
          payloadBytes(options.PayloadBytes(group))
    {
        using namespace remote_du;
        request.version = kSharedVersion;
        request.mode = kMode;
        request.group = group;
        request.batch = std::min(kMaxGroup, options.batch - group * kMaxGroup);
        // 每行从全量 Token 中无放回抽样，按升序写入 Install，保持与生产 Gather 的输入顺序一致。
        auto* records = reinterpret_cast<Install*>(snapshot.data() + kRecordsOffset);
        tokens.resize(request.batch);
        for (uint32_t b = 0; b < request.batch; ++b) {
            rows[b] = group * kMaxGroup + b;
            auto& selected = tokens[b];
            selected.resize(options.capacity);
            std::iota(selected.begin(), selected.end(), 0);
            std::shuffle(selected.begin(), selected.end(), rng);
            selected.resize(options.misses);
            std::sort(selected.begin(), selected.end());
            for (uint32_t i = 0; i < options.misses; ++i) {
                // 每个请求从第 0 个槽位开始安装，-1 表示没有被替换的旧 Token。
                *records++ = {selected[i], static_cast<int32_t>(i), -1};
            }
        }
        // 补齐每行的起止偏移和路由信息，StartFrozen 据此划分各请求的输出区间。
        component_bench::FinishSnapshot(snapshot, std::vector<uint32_t>(request.batch, options.misses));
    }

    // 冻结计划只保存固定字段。每轮的代次来自本组 Request，校验时独立还原预期响应头。
    remote_du::Response ExpectedResponse() const
    {
        remote_du::Response header{};
        std::memcpy(&header, snapshot.data(), sizeof(header));
        header.generation = request.generation;
        return header;
    }

    void Verify() const
    {
        using namespace remote_du;
        const auto header = ExpectedResponse();
        if (std::memcmp(reply, &header, sizeof(header)) != 0 ||
            std::memcmp(reply + sizeof(header), snapshot.data() + sizeof(header),
                        header.metadataBytes - sizeof(header)) != 0) {
            throw std::runtime_error("frozen metadata mismatch in group " + std::to_string(request.group));
        }
        const auto* payload = reply + kPayloadOffset;
        for (uint32_t b = 0; b < request.batch; ++b) {
            for (const auto token : tokens[b]) {
                for (uint32_t byte = 0; byte < kTokenBytes; ++byte) {
                    if (*payload++ != interval_gather_bench::Value(0, rows[b], token, byte)) {
                        throw std::runtime_error("Gather mismatch: row=" + std::to_string(rows[b]) +
                            " token=" + std::to_string(token) + " byte=" + std::to_string(byte));
                    }
                }
            }
        }
        if (*payload != kGuard) {
            throw std::runtime_error("Gather wrote past payload in group " + std::to_string(request.group));
        }
    }
};

struct GatherTimes {
    double frozenToReadyUs = 0;  ///< 从首组 StartFrozen 到全部组的 Payload 就绪。
    double gatherUs = 0;         ///< 仅含派发与等待 Worker 完成的时间。
};

/// 同一 BS 下只读页布局固定。切换 Miss 数或分段大小时，无需重建整份 KV。
struct GatherStore {
    interval_gather_bench::Scratch scratch{""};
    interval_gather_bench::Options store;
    std::unique_ptr<interval_gather_bench::StoreSource> source;

    explicit GatherStore(const GatherOptions& options)
    {
        store.batch = options.batch;
        store.layers = 1;
        store.capacity = options.capacity;
        store.slots = 8192;
        store.seed = 41;
        // Store 使用文件映射。提前检查剩余空间，避免小容量 tmpfs 在首次写入时触发 SIGBUS。
        struct statvfs space{};
        if (statvfs(scratch.directory.c_str(), &space) != 0) {
            throw std::system_error(errno, std::generic_category(), "statvfs Gather store");
        }
        const auto storeBytes = uint64_t(store.batch) * store.capacity * remote_du::kTokenBytes;
        if (uint64_t(space.f_bavail) * space.f_frsize < storeBytes) {
            throw std::runtime_error("insufficient space for KV Store, check TMPDIR or --source-capacity");
        }
        source = std::make_unique<interval_gather_bench::StoreSource>(store, scratch);
    }
};

/// 每项重新创建 Session 和冻结计划，避免前一项的 Worker 状态影响下一项。
class GatherFixture {
public:
    GatherFixture(const GatherOptions& options, uint8_t* reply, size_t replyBytes, const GatherStore& data)
    {
        const auto& store = data.store;
        if (!reply || replyBytes < options.Groups() * remote_du::kReplyStride ||
            options.batch != store.batch || options.capacity != store.capacity) {
            throw std::invalid_argument("incompatible Gather store or reply buffer");
        }
        std::mt19937 rng(store.seed);
        for (uint32_t g = 0; g < options.Groups(); ++g) {
            groups_.emplace_back(options, g, rng, reply);
        }

        remote_du::Init init{};
        init.version = remote_du::kSharedVersion;
        init.layers = store.layers;
        init.batch = init.requests = store.batch;
        init.sourceCapacity = store.capacity;
        init.slots = store.slots;
        init.tailTokens = 256;
        init.seed = store.seed;
        std::vector<int32_t> owners(size_t(init.batch) * init.slots, -1);
        remote_du::ExecutionOptions execution;
        execution.workers = options.workers;
        execution.concurrency = options.Groups();
        execution.gatherPipelineBytes = options.chunkKiB * 1024;
        execution.streamingGather = true;  // 与生产入口相同，Worker 直接写入传输模块的锁页源区。
        session_ = std::make_unique<remote_du::Session>(init, owners, options.cpus, execution,
                                                        options.siblings, data.source->pages);
    }

    const std::vector<FrozenGroup>& Groups() const { return groups_; }

    /// 所有组使用相同的流水粒度。直接复用 Session 的取整结果，保证传输与聚合边界一致。
    uint32_t ChunkTokens() const { return session_->payloadChunkTokens(0); }

    /// 准备本组的冻结计划和回包区。调用方可立即派发本组，再准备下一组。
    void StartFrozen(uint32_t id)
    {
        auto& group = groups_[id];
        group.request.generation = ++generation_;
        if (!session_->StartFrozen(id, group.request, group.rows.data(), group.snapshot.data(), group.reply)) {
            throw std::logic_error("Gather context still active");
        }
    }

    void StartGather(uint32_t id)
    {
        if (session_->response(id).missCount) {
            session_->StartGather(id);
        }
    }

    /// begin 和 count 均以本组 Payload 中的 Token 为单位。
    bool PayloadReady(uint32_t group, uint32_t begin, uint32_t count) const
    {
        return session_->PayloadReady(group, begin, count);
    }

    bool PollGather(uint32_t group)
    {
        return !session_->response(group).missCount || session_->PollGather(group);
    }

    /// StartFrozen 复制的是静态快照。聚合完成后，发布带有本轮 Generation 的响应头。
    void RefreshResponse(uint32_t group)
    {
        const auto& response = session_->response(group);
        std::memcpy(groups_[group].reply, &response, sizeof(response));
    }

    void Finish()
    {
        using Clock = std::chrono::steady_clock;
        const auto deadline = Clock::now() + std::chrono::seconds(30);
        // 冻结计划无 DU 状态变更，仍按生产生命周期归还 Context，零 Miss 也必须 Finish。
        for (uint32_t g = 0; g < groups_.size(); ++g) {
            session_->StartCommit(g);
            while (!session_->PollCommit(g)) {
                if (Clock::now() > deadline) {
                    throw std::runtime_error("Gather commit timed out");
                }
            }
            session_->Finish(g);
        }
    }

    /// 独立 Gather 模式没有在途 H2D，聚合完成即可归还 Context。
    GatherTimes Run()
    {
        using Clock = std::chrono::steady_clock;
        const auto begin = Clock::now();
        // 纯 Gather 模式先准备全部组，排除第二组准备时间对 Worker 计时的影响。
        for (uint32_t g = 0; g < groups_.size(); ++g) {
            StartFrozen(g);
        }
        const auto start = Clock::now();
        const auto deadline = start + std::chrono::seconds(30);
        for (uint32_t g = 0; g < groups_.size(); ++g) {
            StartGather(g);
        }
        for (uint32_t g = 0; g < groups_.size(); ++g) {
            while (!PollGather(g)) {
                if (Clock::now() > deadline) {
                    throw std::runtime_error("Gather timed out");
                }
            }
        }
        const auto ready = Clock::now();
        for (uint32_t g = 0; g < groups_.size(); ++g) {
            RefreshResponse(g);
        }
        Finish();
        return {interval_gather_bench::Us(begin, ready), interval_gather_bench::Us(start, ready)};
    }

    // 在计时区间外覆盖旧数据再跑一轮，防止固定输入掩盖漏写。额外检查 Payload 后的首字节。
    void Verify()
    {
        for (auto& group : groups_) {
            std::memset(group.reply, FrozenGroup::kGuard, remote_du::kPayloadOffset + group.payloadBytes + 1);
        }
        Run();
        for (const auto& group : groups_) {
            group.Verify();
        }
    }

private:
    std::vector<FrozenGroup> groups_;
    uint64_t generation_ = 0;
    // 最后声明，保证异常退出时先停止 Worker，再释放它们借用的页表和冻结计划。
    std::unique_ptr<remote_du::Session> session_;
};
}  // namespace sdma
