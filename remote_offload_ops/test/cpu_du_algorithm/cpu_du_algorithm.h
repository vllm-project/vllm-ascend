// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace cpu_du_algorithm {

constexpr int32_t kTopk = 2048;
constexpr int32_t kMaxQueries = 4;
constexpr int32_t kUnionCapacity = kTopk * kMaxQueries;

// 纯POD地址视图，不拥有内存，也不进行分配。
struct MutableI32Buffer {
    int32_t* data{nullptr};
    int32_t length{0};
};

struct ConstI32Matrix {
    const int32_t* data{nullptr};
    int32_t rows{0};
    int32_t columns{0};
    int32_t rowStride{0};

    const int32_t* Row(int32_t row) const
    {
        return data + static_cast<int64_t>(row) * rowStride;
    }
};

struct MutableI32Matrix {
    int32_t* data{nullptr};
    int32_t rows{0};
    int32_t columns{0};
    int32_t rowStride{0};

    int32_t* Row(int32_t row) const
    {
        return data + static_cast<int64_t>(row) * rowStride;
    }
};

struct Input {
    int32_t cacheBudget{0};
    // 长度就是candidate length。该buffer是in/out state；成功返回前必须
    // 原地提交本轮eviction/load。
    MutableI32Buffer tokenToSlot;
    // MTP的1~4路query；每路有效列固定为2048。
    ConstI32Matrix topkRows;
};

struct Output {
    // destinationSlots是当前SFA核心输出，每路固定写满2048项，且允许
    // rowStride>2048以直接映射attention_slots[..., :2048]。
    MutableI32Matrix destinationSlots;

    // 可选legacy/诊断输出。每项是该query的miss occurrence数；同一个miss
    // 出现在多路query时会分别计数。
    MutableI32Buffer queryMissCounts;

    // 以下三个buffer共享*uniqueMissCount这一request级有效前缀长度。
    MutableI32Buffer uniqueMissSourceIds;
    MutableI32Buffer uniqueMissDestinationSlots;
    // uniqueMissQueryMasks只供union-aware CopySFA使用，允许data==nullptr。
    // 被destination slot替换的旧owner不是Get/SFA接口的一部分；尾块卸载
    // 由独立流程管理，不在DU热路径生成eviction journal。
    MutableI32Buffer uniqueMissQueryMasks;
    int32_t* uniqueMissCount{nullptr};

    // 以下union metadata整体可选，只供union-aware CopySFA使用；不请求时
    // 所有data和unionHitCount都可为nullptr。
    MutableI32Buffer unionHitSourceIds;
    MutableI32Buffer unionHitSlots;
    MutableI32Buffer unionHitRefCounts;
    MutableI32Buffer unionHitQueryMasks;
    int32_t* unionHitCount{nullptr};
};

// 每个request独占的持久化scratch。buffer由caller预分配，PrepareCandidate
// 只在绑定新state或测试重置state时调用；RunCandidate热路径不分配内存。
struct Scratch {
    MutableI32Buffer slotOwner;
    MutableI32Buffer freeSlots;
    MutableI32Buffer hitOrdinalBySlot;
    int32_t freeCount{0};
    int32_t victimHand{0};
};

// correctness judge串行调用且不要求在函数内部启动线程；请避免全局可变状态，
// 使production wrapper可以让32个常驻worker并发处理独立request。
// 所有内存均由caller提供，函数内不应为输出分配内存。
void PrepareCandidate(const Input& input, Scratch& scratch);
void RunCandidate(const Input& input, const Output& output, Scratch& scratch);

}  // namespace cpu_du_algorithm
