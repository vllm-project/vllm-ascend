// SPDX-License-Identifier: Apache-2.0
/**
 * @file reply_plan.h
 * @brief 将冻结的 Gather 回包按生产 staging 布局拆成 H2D 拷贝，并校验设备回读结果。
 *
 * 每组独占一个 kReplyStride 回包区。所有回包区之后是按组排列的 Completion 槽。
 * 计划仅保存偏移和长度，跨轮复用。每轮读取的 Generation 来自更新后的 Response。
 */
#pragma once

#include "benchmark_device.h"
#include "gather_fixture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace sdma {
struct ReplyPlan {
    static constexpr uint8_t kDeviceGuard = 0x5a;
    static_assert(offsetof(remote_du::Response, generation) == 0);
    static_assert(offsetof(RawUbCompletionSlot, observedGeneration) == 0);

    // copies[first, tail) 为本组 Payload，tail 起的两项依次为 Metadata 和 Completion。
    struct GroupRange {
        size_t first;
        size_t tail;
    };
    std::vector<GroupRange> ranges;
    std::vector<CopyRange> copies;
    const size_t chunkTokens;
    size_t payloadBytes = 0;
    size_t metadataBytes = 0;
    size_t completionBytes = 0;
    size_t segments = 0;

    static size_t BufferBytes(size_t groups)
    {
        return groups * (remote_du::kReplyStride + kRawUbCompletionStride);
    }

    static size_t CompletionOffset(size_t groups, uint32_t group)
    {
        return groups * remote_du::kReplyStride + group * kRawUbCompletionStride;
    }

    explicit ReplyPlan(const GatherFixture& fixture) : chunkTokens(fixture.ChunkTokens())
    {
        using namespace remote_du;
        const auto& groups = fixture.Groups();
        // 按完整 Token 向下取整。512 KiB 容纳 799 个 Token，尾段只提交剩余字节。
        const size_t chunkBytes = chunkTokens * kTokenBytes;
        if (!chunkBytes) {
            throw std::invalid_argument("chunk must fit one token");
        }
        for (const auto& group : groups) {
            const size_t base = group.request.group * kReplyStride;
            const size_t first = copies.size();
            for (size_t pos = 0; pos < group.payloadBytes; pos += chunkBytes) {
                // 源偏移从当前 Context 开始，设备偏移从 staging 起点开始。
                const size_t offset = kPayloadOffset + pos;
                copies.push_back({offset, base + offset, std::min(chunkBytes, group.payloadBytes - pos)});
                ++segments;
            }

            // 先传有效 Metadata，再用 8 字节代次通知设备。零 Miss 也需要这两次拷贝。
            ranges.push_back({first, copies.size()});
            const auto header = group.ExpectedResponse();
            copies.push_back({0, base, header.metadataBytes});
            copies.push_back({0, group.request.group * kRawUbCompletionStride, sizeof(header.generation),
                              Target::Completion});
            payloadBytes += group.payloadBytes;
            metadataBytes += header.metadataBytes;
            completionBytes += sizeof(header.generation);
        }
    }

    // 直接按协议计算预期范围，不复用 copies，避免错误的分段表同时影响传输和校验。
    void Verify(const BenchmarkDevice& device, const std::vector<FrozenGroup>& groups) const
    {
        using namespace remote_du;
        std::vector<uint8_t> result(BufferBytes(groups.size()));
        device.ReadBack(result.data(), result.size());
        for (const auto& group : groups) {
            group.Verify();  // 先用原始 Token 索引逐字节检查 Host 上的聚合结果。
            const auto id = group.request.group;
            const auto* reply = result.data() + id * kReplyStride;
            const auto* completion = result.data() + CompletionOffset(groups.size(), id);
            const auto header = group.ExpectedResponse();
            if (std::memcmp(reply, group.reply, header.metadataBytes) != 0 ||
                std::memcmp(reply + kPayloadOffset, group.reply + kPayloadOffset, group.payloadBytes) != 0) {
                throw std::runtime_error("HBM reply mismatch in group " + std::to_string(id));
            }
            if (std::memcmp(completion, &header.generation, sizeof(header.generation)) != 0) {
                throw std::runtime_error("stale or invalid Completion in group " + std::to_string(id));
            }
            // HBM 初始值与 Host 不同。检查整个预留空洞、Payload 尾部和 Completion 剩余区域。
            const auto untouched = [](uint8_t byte) { return byte == kDeviceGuard; };
            if (!std::all_of(reply + header.metadataBytes, reply + kPayloadOffset, untouched) ||
                !std::all_of(reply + kPayloadOffset + group.payloadBytes, reply + kReplyStride, untouched) ||
                !std::all_of(completion + sizeof(header.generation), completion + kRawUbCompletionStride, untouched)) {
                throw std::runtime_error("HBM guard overwritten in group " + std::to_string(id));
            }
        }
    }
};
}  // namespace sdma
