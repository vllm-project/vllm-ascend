// SPDX-License-Identifier: Apache-2.0
/**
 * @file pipeline.h
 * @brief 在同一条 ACL 流上按组调度已就绪的 Gather 分段，记录 Host 观察到的时间线。
 *
 * ready_write 和 serial 等全部聚合完成，pipeline 按段就绪即提交。每组先提交 Payload，
 * 再发布 Metadata 和 Completion。所有尾事件完成后，调用方才能归还 Context。
 */
#pragma once

#include "gather_fixture.h"
#include "reply_plan.h"
#include "../../../host_offload/sdma_transport.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace sdma {
struct ReplyTimes {
    double firstDispatchUs = 0;
    double firstReadyUs = 0;   ///< 零 Miss 无 Payload，首段就绪和提交时间均记为 0。
    double firstSubmitUs = 0;
    double lastGatherUs = 0;
    double doneUs = 0;
    bool earlySubmit = false;  ///< 首段入队返回后，仍观察到至少一组 Gather 未完成。
};

struct GroupProgress {
    size_t next = 0;           ///< 本组下一段在 ReplyPlan::copies 中的下标。
    bool gathered = false;
    bool tailSubmitted = false;
    bool completed = false;
};

/// serial 和 pipeline 从首组 StartFrozen 前计时，ready_write 从所有组聚合完成后计时。
inline ReplyTimes RunReplyRound(GatherFixture& fixture, SdmaTransport& transport, const ReplyPlan& plan,
                                std::string_view mode)
{
    using Clock = std::chrono::steady_clock;
    using interval_gather_bench::Us;
    const bool pipeline = mode == "pipeline";
    const bool readyWrite = mode == "ready_write";
    const auto groups = plan.ranges.size();
    std::array<GroupProgress, 2> progress{};  // Session 最多支持两个并发 Context。
    for (size_t g = 0; g < groups; ++g) {
        progress.at(g).next = plan.ranges[g].first;
        transport.Begin(g);
    }

    ReplyTimes times;
    bool submitted = false;
    size_t gathered = 0;
    size_t completed = 0;
    const auto begin = Clock::now();
    auto timingBegin = begin;
    const auto deadline = begin + std::chrono::seconds(30);
    for (uint32_t g = 0; g < groups; ++g) {
        fixture.StartFrozen(g);
        if (g == 0) {
            times.firstDispatchUs = Us(begin, Clock::now());
        }
        fixture.StartGather(g);
    }

    const auto pollGather = [&]() {
        for (uint32_t g = 0; g < groups; ++g) {
            if (!progress[g].gathered && fixture.PollGather(g)) {
                progress[g].gathered = true;
                ++gathered;
                const auto ready = Clock::now();
                times.lastGatherUs = Us(begin, ready);
                // ready_write 保留分段和尾部开销，计时起点移至所有组聚合结束。
                if (readyWrite && gathered == groups) {
                    timingBegin = ready;
                }
            }
        }
    };
    while (completed < groups) {
        if (Clock::now() > deadline) {
            throw std::runtime_error("Gather + H2D timed out");
        }
        pollGather();
        // 串行和流水只在这里决定能否提前发送，其余分段、尾部和完成检测完全共用。
        if (!pipeline && gathered < groups) {
            continue;
        }
        for (uint32_t g = 0; g < groups; ++g) {
            auto& current = progress[g];
            if (current.completed) {
                continue;
            }
            const auto& range = plan.ranges[g];
            while (current.next < range.tail) {
                const auto& copy = plan.copies[current.next];
                const uint32_t first = (current.next - range.first) * plan.chunkTokens;
                const uint32_t count = copy.bytes / remote_du::kTokenBytes;
                if (!fixture.PayloadReady(g, first, count)) {
                    break;
                }
                if (!submitted) {
                    times.firstReadyUs = Us(timingBegin, Clock::now());
                }
                transport.Enqueue(g, &copy, 1);
                ++current.next;
                if (!submitted) {
                    submitted = true;
                    times.firstSubmitUs = Us(timingBegin, Clock::now());
                    // 入队本身也耗时，返回后再确认是否仍有 Worker 未完成。
                    pollGather();
                    times.earlySubmit = gathered < groups;
                }
            }

            // 零 Miss 跳过 Payload。各组可交错提交数据，但按组号依次发布完成标记。
            const bool previousPosted = g == 0 || progress[g - 1].tailSubmitted;
            if (current.gathered && current.next == range.tail && previousPosted && !current.tailSubmitted) {
                fixture.RefreshResponse(g);
                transport.Enqueue(g, &plan.copies[range.tail], 2);
                transport.RecordDone(g);
                current.tailSubmitted = true;
            }
            if (current.tailSubmitted && transport.Completed(g)) {
                current.completed = true;
                ++completed;
            }
        }
    }
    times.doneUs = Us(timingBegin, Clock::now());
    return times;
}
}  // namespace sdma
