// SPDX-License-Identifier: Apache-2.0

#include "cpu_du_algorithm.h"
#include "../../host_offload/cpu_du.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using AlgorithmInput = cpu_du_algorithm::Input;
using AlgorithmOutput = cpu_du_algorithm::Output;
using AlgorithmScratch = cpu_du_algorithm::Scratch;

// 测试代码可以拥有内存；传给candidate的公开接口仍然只有POD裸地址视图。
struct CaseInput {
    int32_t candidateLength{0};
    int32_t cacheBudget{0};
    std::vector<int32_t> tokenToSlot;
    std::vector<std::vector<int32_t>> topkRows;
    std::vector<int32_t> flatTopk;

    void PrepareFlatTopk()
    {
        flatTopk.clear();
        flatTopk.reserve(topkRows.size() * cpu_du_algorithm::kTopk);
        for (const auto& row : topkRows) {
            flatTopk.insert(flatTopk.end(), row.begin(), row.end());
        }
    }

    AlgorithmInput View()
    {
        return AlgorithmInput{
            cacheBudget,
            {tokenToSlot.data(), static_cast<int32_t>(tokenToSlot.size())},
            {flatTopk.data(), static_cast<int32_t>(topkRows.size()),
                cpu_du_algorithm::kTopk, cpu_du_algorithm::kTopk},
        };
    }
};

// 仅供semantic judge和文本输出使用，不进入candidate计时区。
struct Result {
    std::vector<std::vector<int32_t>> destinationSlots;
    std::vector<int32_t> missCounts;
    std::vector<int32_t> uniqueMissSourceIds;
    std::vector<int32_t> uniqueMissDestinationSlots;
    std::vector<int32_t> uniqueMissQueryMasks;
    std::vector<int32_t> unionHitSourceIds;
    std::vector<int32_t> unionHitSlots;
    std::vector<int32_t> unionHitRefCounts;
    std::vector<int32_t> unionHitQueryMasks;
};

struct CandidateBuffers {
    explicit CandidateBuffers(int32_t queries)
        : queryCount(queries),
          destinationSlots(
              static_cast<size_t>(queries) * cpu_du_algorithm::kTopk),
          queryMissCounts(queries),
          uniqueMissSourceIds(cpu_du_algorithm::kUnionCapacity),
          uniqueMissDestinationSlots(cpu_du_algorithm::kUnionCapacity),
          uniqueMissQueryMasks(cpu_du_algorithm::kUnionCapacity),
          unionHitSourceIds(cpu_du_algorithm::kUnionCapacity),
          unionHitSlots(cpu_du_algorithm::kUnionCapacity),
          unionHitRefCounts(cpu_du_algorithm::kUnionCapacity),
          unionHitQueryMasks(cpu_du_algorithm::kUnionCapacity)
    {
    }

    void ResetCounts()
    {
        uniqueMissCount = 0;
        unionHitCount = 0;
    }

    AlgorithmOutput View()
    {
        const auto matrix = [this](std::vector<int32_t>& values) {
            return cpu_du_algorithm::MutableI32Matrix{
                values.data(), queryCount, cpu_du_algorithm::kTopk,
                cpu_du_algorithm::kTopk};
        };
        const auto buffer = [](std::vector<int32_t>& values) {
            return cpu_du_algorithm::MutableI32Buffer{
                values.data(), static_cast<int32_t>(values.size())};
        };
        return AlgorithmOutput{
            matrix(destinationSlots), buffer(queryMissCounts),
            buffer(uniqueMissSourceIds), buffer(uniqueMissDestinationSlots),
            buffer(uniqueMissQueryMasks), &uniqueMissCount,
            buffer(unionHitSourceIds), buffer(unionHitSlots),
            buffer(unionHitRefCounts), buffer(unionHitQueryMasks),
            &unionHitCount};
    }

    Result Snapshot() const
    {
        if (uniqueMissCount < 0 ||
            uniqueMissCount > cpu_du_algorithm::kUnionCapacity ||
            unionHitCount < 0 ||
            unionHitCount > cpu_du_algorithm::kUnionCapacity) {
            throw std::runtime_error("candidate输出的显式count越界");
        }
        auto matrix = [this](const std::vector<int32_t>& values) {
            std::vector<std::vector<int32_t>> rows(
                static_cast<size_t>(queryCount));
            for (int32_t query = 0; query < queryCount; ++query) {
                const auto begin = values.begin() +
                    static_cast<int64_t>(query) * cpu_du_algorithm::kTopk;
                rows[static_cast<size_t>(query)].assign(
                    begin, begin + cpu_du_algorithm::kTopk);
            }
            return rows;
        };
        const auto prefix = [](const std::vector<int32_t>& values,
                                int32_t count) {
            return std::vector<int32_t>(values.begin(), values.begin() + count);
        };
        Result result;
        result.destinationSlots = matrix(destinationSlots);
        result.missCounts = queryMissCounts;
        result.uniqueMissSourceIds = prefix(
            uniqueMissSourceIds, uniqueMissCount);
        result.uniqueMissDestinationSlots = prefix(
            uniqueMissDestinationSlots, uniqueMissCount);
        result.uniqueMissQueryMasks = prefix(
            uniqueMissQueryMasks, uniqueMissCount);
        result.unionHitSourceIds = prefix(unionHitSourceIds, unionHitCount);
        result.unionHitSlots = prefix(unionHitSlots, unionHitCount);
        result.unionHitRefCounts = prefix(unionHitRefCounts, unionHitCount);
        result.unionHitQueryMasks = prefix(unionHitQueryMasks, unionHitCount);
        return result;
    }

    int32_t queryCount;
    std::vector<int32_t> destinationSlots;
    std::vector<int32_t> queryMissCounts;
    std::vector<int32_t> uniqueMissSourceIds;
    std::vector<int32_t> uniqueMissDestinationSlots;
    std::vector<int32_t> uniqueMissQueryMasks;
    int32_t uniqueMissCount{0};
    std::vector<int32_t> unionHitSourceIds;
    std::vector<int32_t> unionHitSlots;
    std::vector<int32_t> unionHitRefCounts;
    std::vector<int32_t> unionHitQueryMasks;
    int32_t unionHitCount{0};
};

struct CandidateScratchBuffers {
    explicit CandidateScratchBuffers(int32_t cacheBudget)
        : slotOwner(static_cast<size_t>(cacheBudget)),
          freeSlots(static_cast<size_t>(cacheBudget)),
          hitOrdinalBySlot(static_cast<size_t>(cacheBudget))
    {
    }

    AlgorithmScratch View()
    {
        const auto buffer = [](std::vector<int32_t>& values) {
            return cpu_du_algorithm::MutableI32Buffer{
                values.data(), static_cast<int32_t>(values.size())};
        };
        return {buffer(slotOwner), buffer(freeSlots),
            buffer(hitOrdinalBySlot), 0, 0};
    }

    std::vector<int32_t> slotOwner;
    std::vector<int32_t> freeSlots;
    std::vector<int32_t> hitOrdinalBySlot;
};

struct TestCase {
    std::string name;
    CaseInput input;
    std::vector<int32_t> expectedMissCounts;
    int32_t expectedUniqueMisses{-1};
    int32_t expectedUnionHits{-1};
    int32_t expectedSharedHits{-1};
    int32_t expectedFreeAssignments{-1};
};

std::vector<int32_t> State(
    int32_t candidateLength, int32_t residentTokens)
{
    std::vector<int32_t> state(static_cast<size_t>(candidateLength), -1);
    for (int32_t token = 0; token < residentTokens; ++token) {
        state[static_cast<size_t>(token)] = token;
    }
    return state;
}

std::vector<int32_t> Row(
    int32_t hitBegin, int32_t hitCount, int32_t missBegin, int32_t missCount)
{
    if (hitCount + missCount != cpu_du_algorithm::kTopk) {
        throw std::logic_error("测试数据的 hit+miss 必须等于 2048");
    }
    std::vector<int32_t> row;
    row.reserve(cpu_du_algorithm::kTopk);
    for (int32_t index = 0; index < hitCount; ++index) {
        row.push_back(hitBegin + index);
    }
    for (int32_t index = 0; index < missCount; ++index) {
        row.push_back(missBegin + index);
    }
    return row;
}

TestCase SharedMiss100()
{
    CaseInput input{131072, 8192, State(131072, 8192), {}, {}};
    const auto row = Row(0, 1948, 8192, 100);
    input.topkRows.assign(4, row);
    return {"shared_miss_100", std::move(input), {100, 100, 100, 100},
        100, 1948, 1948, 0};
}

TestCase StaircaseMisses()
{
    CaseInput input{131072, 8192, State(131072, 8192), {}, {}};
    input.topkRows = {
        Row(0, 2048, 8192, 0),
        Row(0, 1948, 8192, 100),
        Row(0, 1848, 8192, 200),
        Row(0, 1748, 8192, 300),
    };
    return {"staircase_miss_0_100_200_300", std::move(input),
        {0, 100, 200, 300}, 300, 2048, 1948, 0};
}

TestCase LowOverlapMiss100()
{
    CaseInput input{131072, 8192, State(131072, 8192), {}, {}};
    for (int32_t query = 0; query < 4; ++query) {
        input.topkRows.push_back(Row(query * 1948, 1948, 8192, 100));
    }
    return {"low_overlap_miss_100", std::move(input),
        {100, 100, 100, 100}, 100, 7792, 0, 0};
}

TestCase FreeSlotsFirst()
{
    CaseInput input{131072, 8192, State(131072, 4096), {}, {}};
    const auto row = Row(0, 1948, 8192, 100);
    input.topkRows.assign(4, row);
    return {"free_slots_first", std::move(input), {100, 100, 100, 100},
        100, 1948, 1948, 100};
}

TestCase RandomOverlap()
{
    CaseInput input{131072, 8192, State(131072, 8192), {}, {}};
    std::mt19937 generator(20260901);
    std::vector<int32_t> hitPool(8192);
    std::vector<int32_t> missPool(4096);
    std::iota(hitPool.begin(), hitPool.end(), 0);
    std::iota(missPool.begin(), missPool.end(), 8192);
    for (int32_t query = 0; query < 4; ++query) {
        std::shuffle(hitPool.begin(), hitPool.end(), generator);
        std::shuffle(missPool.begin(), missPool.end(), generator);
        std::vector<int32_t> row;
        row.insert(row.end(), hitPool.begin(), hitPool.begin() + 1848);
        row.insert(row.end(), missPool.begin(), missPool.begin() + 200);
        input.topkRows.push_back(std::move(row));
    }
    return {"random_overlap_seed_20260901", std::move(input),
        {200, 200, 200, 200}, -1, -1, -1, 0};
}

std::vector<TestCase> Cases()
{
    std::vector<TestCase> cases;
    cases.push_back(SharedMiss100());
    cases.push_back(StaircaseMisses());
    cases.push_back(LowOverlapMiss100());
    cases.push_back(FreeSlotsFirst());
    cases.push_back(RandomOverlap());
    return cases;
}

Result RunReference(CaseInput& input)
{
    remote_offload::CpuDuState state(input.cacheBudget, input.tokenToSlot);
    const auto result = state.Update(input.topkRows, input.candidateLength,
        remote_offload::DuOutputOrder::kHitsThenMisses, true);
    Result output;
    output.destinationSlots = result.destinationSlots;
    output.missCounts = result.missCounts;
    output.uniqueMissSourceIds = result.uniqueMissSourceIds;
    output.uniqueMissDestinationSlots = result.uniqueMissDestinationSlots;
    output.uniqueMissQueryMasks = result.uniqueMissQueryMasks;
    output.unionHitSourceIds = result.unionHitSourceIds;
    output.unionHitSlots = result.unionHitSlots;
    output.unionHitRefCounts = result.unionHitRefCounts;
    output.unionHitQueryMasks = result.unionHitQueryMasks;
    input.tokenToSlot = state.token_to_slot();
    return output;
}

void Require(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void CheckKnown(const TestCase& test, const Result& output)
{
    Require(output.missCounts == test.expectedMissCounts,
        test.name + ": missCounts 不符合固定预期");
    if (test.expectedUniqueMisses >= 0) {
        Require(static_cast<int32_t>(output.uniqueMissSourceIds.size()) ==
                test.expectedUniqueMisses,
            test.name + ": unique miss 数不符合固定预期");
    }
    if (test.expectedUnionHits >= 0) {
        Require(static_cast<int32_t>(output.unionHitSourceIds.size()) ==
                test.expectedUnionHits,
            test.name + ": union hit 数不符合固定预期");
    }
    if (test.expectedSharedHits >= 0) {
        const int32_t shared = static_cast<int32_t>(std::count_if(
            output.unionHitRefCounts.begin(), output.unionHitRefCounts.end(),
            [](int32_t count) { return count > 1; }));
        Require(shared == test.expectedSharedHits,
            test.name + ": shared hit 数不符合固定预期");
    }
    if (test.expectedFreeAssignments >= 0) {
        std::vector<uint8_t> initiallyOccupied(
            static_cast<size_t>(test.input.cacheBudget), 0);
        for (const int32_t slot : test.input.tokenToSlot) {
            if (slot >= 0) {
                initiallyOccupied[static_cast<size_t>(slot)] = 1;
            }
        }
        const int32_t freeAssignments = static_cast<int32_t>(std::count_if(
            output.uniqueMissDestinationSlots.begin(),
            output.uniqueMissDestinationSlots.end(),
            [&initiallyOccupied](int32_t slot) {
                return initiallyOccupied[static_cast<size_t>(slot)] == 0;
            }));
        Require(freeAssignments == test.expectedFreeAssignments,
            test.name + ": free-slot 分配数不符合固定预期");
    }
}

void CheckSize(const std::string& name, const std::string& field,
    size_t actual, size_t expected)
{
    Require(actual == expected, name + ": " + field + " size actual=" +
        std::to_string(actual) + " expected=" + std::to_string(expected));
}

// 验证算法语义而不是 reference 的物理排列。unique miss/union hit 可以任意
// 重排，victim也可以不同；关联buffer按照candidate自己的排列共同解释。
void ValidateSemantic(const std::string& name, const CaseInput& before,
    const Result& output, const std::vector<int32_t>& afterState)
{
    const size_t queryCount = before.topkRows.size();
    const size_t candidateLength = static_cast<size_t>(before.candidateLength);
    const size_t cacheBudget = static_cast<size_t>(before.cacheBudget);
    CheckSize(name, "initial state", before.tokenToSlot.size(),
        candidateLength);
    CheckSize(name, "updated state", afterState.size(), candidateLength);
    Require(queryCount >= 1 && queryCount <= cpu_du_algorithm::kMaxQueries,
        name + ": query count 越界");

    std::vector<int32_t> initialOwner(cacheBudget, -1);
    size_t freeSlotCount = cacheBudget;
    for (size_t token = 0; token < candidateLength; ++token) {
        const int32_t slot = before.tokenToSlot[token];
        if (slot < 0) {
            Require(slot == -1, name + ": initial state 包含非法负数");
            continue;
        }
        Require(static_cast<size_t>(slot) < cacheBudget,
            name + ": initial slot 越界");
        Require(initialOwner[static_cast<size_t>(slot)] == -1,
            name + ": initial slot 不唯一");
        initialOwner[static_cast<size_t>(slot)] = static_cast<int32_t>(token);
        --freeSlotCount;
    }

    std::vector<int32_t> hitRefCount(candidateLength, 0);
    std::vector<int32_t> hitMask(candidateLength, 0);
    std::vector<int32_t> missMask(candidateLength, 0);
    std::vector<uint8_t> protectedSlots(cacheBudget, 0);
    std::vector<int32_t> expectedMissCounts(queryCount, 0);
    for (size_t query = 0; query < queryCount; ++query) {
        CheckSize(name, "input TopK row", before.topkRows[query].size(),
            cpu_du_algorithm::kTopk);
        std::vector<uint8_t> seen(candidateLength, 0);
        for (const int32_t tokenValue : before.topkRows[query]) {
            Require(tokenValue >= 0 &&
                    static_cast<size_t>(tokenValue) < candidateLength,
                name + ": input TopK token 越界");
            const size_t token = static_cast<size_t>(tokenValue);
            Require(seen[token] == 0, name + ": input TopK row 内 token 重复");
            seen[token] = 1;
            const int32_t slot = before.tokenToSlot[token];
            if (slot >= 0) {
                ++hitRefCount[token];
                hitMask[token] |= 1 << query;
                protectedSlots[static_cast<size_t>(slot)] = 1;
            } else {
                missMask[token] |= 1 << query;
                ++expectedMissCounts[query];
            }
        }
    }
    const size_t expectedHitCount = static_cast<size_t>(std::count_if(
        hitRefCount.begin(), hitRefCount.end(),
        [](int32_t value) { return value != 0; }));
    const size_t expectedMissCount = static_cast<size_t>(std::count_if(
        missMask.begin(), missMask.end(),
        [](int32_t value) { return value != 0; }));

    CheckSize(name, "missCounts", output.missCounts.size(), queryCount);
    Require(output.missCounts == expectedMissCounts,
        name + ": 每路 miss count 错误");
    CheckSize(name, "per-query output", output.destinationSlots.size(),
        queryCount);
    for (const auto& row : output.destinationSlots) {
        CheckSize(name, "per-query output row", row.size(),
            cpu_du_algorithm::kTopk);
    }

    for (const auto* values : {&output.uniqueMissSourceIds,
             &output.uniqueMissDestinationSlots,
             &output.uniqueMissQueryMasks}) {
        CheckSize(name, "unique miss metadata", values->size(),
            expectedMissCount);
    }
    std::vector<uint8_t> missSeen(candidateLength, 0);
    std::vector<uint8_t> destinationUsed(cacheBudget, 0);
    std::vector<int32_t> expectedState = before.tokenToSlot;
    size_t freeAssignments = 0;
    for (size_t index = 0; index < expectedMissCount; ++index) {
        const int32_t tokenValue = output.uniqueMissSourceIds[index];
        Require(tokenValue >= 0 &&
                static_cast<size_t>(tokenValue) < candidateLength,
            name + ": unique miss token 越界");
        const size_t token = static_cast<size_t>(tokenValue);
        Require(missMask[token] != 0,
            name + ": unique miss 中包含 hit/无关 token");
        Require(missSeen[token] == 0,
            name + ": unique miss token 重复");
        missSeen[token] = 1;
        Require(output.uniqueMissQueryMasks[index] == missMask[token],
            name + ": unique miss query mask 错误");

        const int32_t slotValue = output.uniqueMissDestinationSlots[index];
        Require(slotValue >= 0 && static_cast<size_t>(slotValue) < cacheBudget,
            name + ": unique miss destination slot 越界");
        const size_t slot = static_cast<size_t>(slotValue);
        Require(destinationUsed[slot] == 0,
            name + ": 两个 unique miss 使用了同一 slot");
        destinationUsed[slot] = 1;
        const int32_t oldOwner = initialOwner[slot];
        if (oldOwner < 0) {
            ++freeAssignments;
        } else {
            Require(protectedSlots[slot] == 0,
                name + ": candidate 淘汰了本轮 hit token");
            expectedState[static_cast<size_t>(oldOwner)] = -1;
        }
        expectedState[token] = slotValue;
    }
    Require(freeAssignments == std::min(freeSlotCount, expectedMissCount),
        name + ": 没有优先使用所有可用 free slot");
    Require(afterState == expectedState,
        name + ": 原地提交后的 tokenToSlot 与 metadata 不一致");

    // sourceIds不是数据面必需输出。最终state仍是一一映射，因此从每个
    // destination slot反建token，就能完整验证per-query输出语义。
    std::vector<int32_t> finalOwner(cacheBudget, -1);
    for (size_t token = 0; token < candidateLength; ++token) {
        const int32_t slot = afterState[token];
        if (slot < 0) {
            continue;
        }
        Require(static_cast<size_t>(slot) < cacheBudget,
            name + ": updated slot 越界");
        Require(finalOwner[static_cast<size_t>(slot)] == -1,
            name + ": updated slot 不唯一");
        finalOwner[static_cast<size_t>(slot)] = static_cast<int32_t>(token);
    }

    for (const auto* values : {&output.unionHitSourceIds,
             &output.unionHitSlots, &output.unionHitRefCounts,
             &output.unionHitQueryMasks}) {
        CheckSize(name, "union hit metadata", values->size(),
            expectedHitCount);
    }
    std::vector<uint8_t> hitSeen(candidateLength, 0);
    for (size_t index = 0; index < expectedHitCount; ++index) {
        const int32_t tokenValue = output.unionHitSourceIds[index];
        Require(tokenValue >= 0 &&
                static_cast<size_t>(tokenValue) < candidateLength,
            name + ": union hit token 越界");
        const size_t token = static_cast<size_t>(tokenValue);
        Require(hitRefCount[token] != 0,
            name + ": union hit 中包含 miss/无关 token");
        Require(hitSeen[token] == 0,
            name + ": union hit token 重复");
        hitSeen[token] = 1;
        Require(output.unionHitSlots[index] == before.tokenToSlot[token],
            name + ": union hit slot 错误");
        Require(output.unionHitRefCounts[index] == hitRefCount[token],
            name + ": union hit ref count 错误");
        Require(output.unionHitQueryMasks[index] == hitMask[token],
            name + ": union hit query mask 错误");
    }

    for (size_t query = 0; query < queryCount; ++query) {
        std::vector<uint8_t> seen(candidateLength, 0);
        const size_t hitCount = cpu_du_algorithm::kTopk -
            static_cast<size_t>(output.missCounts[query]);
        for (size_t position = 0; position < cpu_du_algorithm::kTopk;
             ++position) {
            const int32_t slotValue =
                output.destinationSlots[query][position];
            Require(slotValue >= 0 &&
                    static_cast<size_t>(slotValue) < cacheBudget,
                name + ": per-query destination slot 越界");
            const int32_t tokenValue =
                finalOwner[static_cast<size_t>(slotValue)];
            Require(tokenValue >= 0,
                name + ": destination slot 没有最终owner");
            const size_t token = static_cast<size_t>(tokenValue);
            Require(seen[token] == 0,
                name + ": destinationSlots row 映射到重复token");
            seen[token] = 1;
            const bool isHit = before.tokenToSlot[token] >= 0;
            Require(isHit == (position < hitCount),
                name + ": destinationSlots 没有保持 [hits][misses] 分区");
        }
        for (const int32_t tokenValue : before.topkRows[query]) {
            Require(seen[static_cast<size_t>(tokenValue)] != 0,
                name + ": destinationSlots 没有覆盖输入 TopK");
        }
    }
}

// 构造一个与 reference 语义相同但union物理顺序和victim都不同的结果，
// 防止 judge 不小心退化回逐元素比较。仅用于没有 free slot 的内置 case。
void MakeSemanticVariant(const CaseInput& before, Result& output,
    std::vector<int32_t>& afterState)
{
    // 从reference的最终slot反建每个位置的token身份；公开接口无需额外输出
    // per-query source或union映射。
    std::vector<int32_t> currentState = before.tokenToSlot;
    std::vector<int32_t> initialOwner(
        static_cast<size_t>(before.cacheBudget), -1);
    for (size_t token = 0; token < before.tokenToSlot.size(); ++token) {
        const int32_t slot = before.tokenToSlot[token];
        if (slot >= 0) {
            initialOwner[static_cast<size_t>(slot)] =
                static_cast<int32_t>(token);
        }
    }
    for (size_t index = 0; index < output.uniqueMissSourceIds.size(); ++index) {
        const int32_t token = output.uniqueMissSourceIds[index];
        const int32_t slot = output.uniqueMissDestinationSlots[index];
        const int32_t oldOwner = initialOwner[static_cast<size_t>(slot)];
        if (oldOwner >= 0) {
            currentState[static_cast<size_t>(oldOwner)] = -1;
        }
        currentState[static_cast<size_t>(token)] = slot;
    }
    std::vector<int32_t> finalOwner(
        static_cast<size_t>(before.cacheBudget), -1);
    for (size_t token = 0; token < currentState.size(); ++token) {
        const int32_t slot = currentState[token];
        if (slot >= 0) {
            finalOwner[static_cast<size_t>(slot)] =
                static_cast<int32_t>(token);
        }
    }
    std::vector<std::vector<int32_t>> positionTokens(
        output.destinationSlots.size());
    for (size_t query = 0; query < output.destinationSlots.size(); ++query) {
        positionTokens[query].reserve(output.destinationSlots[query].size());
        for (const int32_t slot : output.destinationSlots[query]) {
            positionTokens[query].push_back(
                finalOwner[static_cast<size_t>(slot)]);
        }
    }
    std::reverse(output.uniqueMissSourceIds.begin(),
        output.uniqueMissSourceIds.end());
    std::reverse(output.uniqueMissDestinationSlots.begin(),
        output.uniqueMissDestinationSlots.end());
    std::reverse(output.uniqueMissQueryMasks.begin(),
        output.uniqueMissQueryMasks.end());
    std::reverse(output.unionHitSourceIds.begin(),
        output.unionHitSourceIds.end());
    std::reverse(output.unionHitSlots.begin(), output.unionHitSlots.end());
    std::reverse(output.unionHitRefCounts.begin(),
        output.unionHitRefCounts.end());
    std::reverse(output.unionHitQueryMasks.begin(),
        output.unionHitQueryMasks.end());

    std::vector<uint8_t> protectedSlots(
        static_cast<size_t>(before.cacheBudget), 0);
    for (const auto& row : before.topkRows) {
        for (const int32_t token : row) {
            const int32_t slot = before.tokenToSlot[static_cast<size_t>(token)];
            if (slot >= 0) {
                protectedSlots[static_cast<size_t>(slot)] = 1;
            }
        }
    }
    std::vector<int32_t> alternativeVictims;
    for (size_t token = before.tokenToSlot.size(); token-- > 0;) {
        const int32_t slot = before.tokenToSlot[token];
        if (slot >= 0 && protectedSlots[static_cast<size_t>(slot)] == 0) {
            alternativeVictims.push_back(static_cast<int32_t>(token));
            if (alternativeVictims.size() ==
                output.uniqueMissSourceIds.size()) {
                break;
            }
        }
    }
    Require(alternativeVictims.size() == output.uniqueMissSourceIds.size(),
        "semantic variant 没有足够 victim");
    afterState = before.tokenToSlot;
    for (size_t index = 0; index < output.uniqueMissSourceIds.size(); ++index) {
        const int32_t victim = alternativeVictims[index];
        const int32_t slot = before.tokenToSlot[static_cast<size_t>(victim)];
        const int32_t miss = output.uniqueMissSourceIds[index];
        output.uniqueMissDestinationSlots[index] = slot;
        afterState[static_cast<size_t>(victim)] = -1;
        afterState[static_cast<size_t>(miss)] = slot;
    }
    for (size_t query = 0; query < positionTokens.size(); ++query) {
        for (size_t position = 0; position < positionTokens[query].size();
             ++position) {
            const int32_t token = positionTokens[query][position];
            output.destinationSlots[query][position] =
                afterState[static_cast<size_t>(token)];
        }
    }
}

void WriteVector(const std::vector<int32_t>& values)
{
    std::cout << values.size();
    for (const int32_t value : values) {
        std::cout << ' ' << value;
    }
    std::cout << '\n';
}

void WriteInput(const CaseInput& input)
{
    std::cout << "CPU_DU_INPUT_V1\n";
    std::cout << input.candidateLength << ' ' << input.cacheBudget << ' '
              << input.topkRows.size() << '\n';
    WriteVector(input.tokenToSlot);
    for (const auto& row : input.topkRows) {
        WriteVector(row);
    }
}

CaseInput ReadInput()
{
    std::string magic;
    CaseInput input;
    size_t queryCount = 0;
    if (!(std::cin >> magic) || magic != "CPU_DU_INPUT_V1" ||
        !(std::cin >> input.candidateLength >> input.cacheBudget >> queryCount)) {
        throw std::runtime_error("stdin 不是 CPU_DU_INPUT_V1");
    }
    auto readVector = []() {
        size_t size = 0;
        if (!(std::cin >> size)) {
            throw std::runtime_error("读取 vector size 失败");
        }
        std::vector<int32_t> values(size);
        for (int32_t& value : values) {
            if (!(std::cin >> value)) {
                throw std::runtime_error("读取 vector value 失败");
            }
        }
        return values;
    };
    input.tokenToSlot = readVector();
    input.topkRows.resize(queryCount);
    for (auto& row : input.topkRows) {
        row = readVector();
    }
    return input;
}

void WriteNamedVector(const std::string& name,
    const std::vector<int32_t>& values)
{
    std::cout << name << ' ';
    WriteVector(values);
}

void WriteNamedMatrix(const std::string& name,
    const std::vector<std::vector<int32_t>>& values)
{
    std::cout << name << ' ' << values.size() << '\n';
    for (const auto& row : values) {
        WriteVector(row);
    }
}

void WriteOutput(const Result& output, const std::vector<int32_t>& nextState)
{
    std::cout << "CPU_DU_OUTPUT_V1\n";
    WriteNamedMatrix("destination_slots", output.destinationSlots);
    WriteNamedVector("miss_counts", output.missCounts);
    WriteNamedVector("unique_miss_source_ids", output.uniqueMissSourceIds);
    WriteNamedVector("unique_miss_destination_slots",
        output.uniqueMissDestinationSlots);
    WriteNamedVector("unique_miss_query_masks", output.uniqueMissQueryMasks);
    WriteNamedVector("union_hit_source_ids", output.unionHitSourceIds);
    WriteNamedVector("union_hit_slots", output.unionHitSlots);
    WriteNamedVector("union_hit_ref_counts", output.unionHitRefCounts);
    WriteNamedVector("union_hit_query_masks", output.unionHitQueryMasks);
    WriteNamedVector("next_token_to_slot", nextState);
}

const TestCase& FindCase(
    const std::vector<TestCase>& cases, const std::string& name)
{
    const auto found = std::find_if(cases.begin(), cases.end(),
        [&name](const TestCase& item) { return item.name == name; });
    if (found == cases.end()) {
        throw std::invalid_argument("未知 case: " + name);
    }
    return *found;
}

double MedianUs(std::vector<double> samples)
{
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

double PercentileUs(std::vector<double> samples, double percentile)
{
    std::sort(samples.begin(), samples.end());
    const size_t index = std::min(samples.size() - 1,
        static_cast<size_t>(std::ceil(
            percentile * static_cast<double>(samples.size()))) - 1);
    return samples[index];
}

inline void CpuRelax()
{
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("pause" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

struct alignas(64) EpochSignal {
    std::atomic<uint64_t> value{0};
};

// worker在整个case期间持续busy-poll epoch。调用线程也作为worker 0执行任务，
// 因此workers=32只需要32个执行核，不会额外占用一个协调核。
class EpochThreadPool {
public:
    using Task = std::function<void(size_t)>;

    EpochThreadPool(size_t workerCount, Task task)
        : task_(std::move(task)), workerCount_(workerCount),
          doneEpochs_(std::make_unique<EpochSignal[]>(workerCount))
    {
        if (workerCount_ == 0) {
            throw std::invalid_argument("线程池worker数必须大于0");
        }
        workers_.reserve(workerCount_ - 1);
        for (size_t worker = 1; worker < workerCount_; ++worker) {
            workers_.emplace_back(
                &EpochThreadPool::WorkerMain, this, worker);
        }
        while (workerStarts_.load(std::memory_order_acquire) !=
               workerCount_ - 1) {
            CpuRelax();
        }
    }

    ~EpochThreadPool()
    {
        stopping_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
        for (std::thread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    EpochThreadPool(const EpochThreadPool&) = delete;
    EpochThreadPool& operator=(const EpochThreadPool&) = delete;

    void RunEpoch(size_t taskCount)
    {
        if (taskCount == 0) {
            throw std::invalid_argument("epoch task数必须大于0");
        }
        if (epochActive_) {
            throw std::logic_error("同一个线程池不能并发发布两个epoch");
        }
        epochActive_ = true;
        taskCount_ = taskCount;
        nextTask_.store(0, std::memory_order_relaxed);
        failure_ = nullptr;
        failed_.store(false, std::memory_order_relaxed);
        const uint64_t epoch =
            epoch_.fetch_add(1, std::memory_order_release) + 1;

        RunWorker(0, taskCount);
        for (size_t worker = 1; worker < workerCount_; ++worker) {
            while (doneEpochs_[worker].value.load(
                       std::memory_order_acquire) != epoch) {
                CpuRelax();
            }
        }
        epochActive_ = false;
        if (failure_ != nullptr) {
            std::rethrow_exception(failure_);
        }
    }

    size_t worker_count() const { return workerCount_; }
    size_t worker_start_count() const
    {
        return workerStarts_.load(std::memory_order_acquire);
    }

private:
    void RecordFailure()
    {
        bool expected = false;
        if (failed_.compare_exchange_strong(expected, true,
                std::memory_order_acq_rel)) {
            failure_ = std::current_exception();
        }
    }

    void RunWorker(size_t worker, size_t taskCount)
    {
        if (taskCount == workerCount_) {
            if (!failed_.load(std::memory_order_acquire)) {
                try {
                    task_(worker);
                } catch (...) {
                    RecordFailure();
                }
            }
            return;
        }

        while (!failed_.load(std::memory_order_acquire)) {
            const size_t task =
                nextTask_.fetch_add(1, std::memory_order_relaxed);
            if (task >= taskCount) {
                return;
            }
            try {
                task_(task);
            } catch (...) {
                RecordFailure();
            }
        }
    }

    void WorkerMain(size_t worker)
    {
        uint64_t seenEpoch = epoch_.load(std::memory_order_acquire);
        workerStarts_.fetch_add(1, std::memory_order_release);
        while (true) {
            uint64_t epoch;
            while ((epoch = epoch_.load(std::memory_order_acquire)) ==
                   seenEpoch) {
                if (stopping_.load(std::memory_order_acquire)) {
                    return;
                }
                CpuRelax();
            }
            if (stopping_.load(std::memory_order_acquire)) {
                return;
            }
            seenEpoch = epoch;
            RunWorker(worker, taskCount_);
            doneEpochs_[worker].value.store(epoch, std::memory_order_release);
        }
    }

    Task task_;
    size_t workerCount_;
    std::vector<std::thread> workers_;
    std::unique_ptr<EpochSignal[]> doneEpochs_;
    std::atomic<size_t> nextTask_{0};
    std::atomic<size_t> workerStarts_{0};
    std::atomic<bool> failed_{false};
    std::atomic<bool> stopping_{false};
    std::atomic<uint64_t> epoch_{0};
    size_t taskCount_{0};
    bool epochActive_{false};
    std::exception_ptr failure_;
};

struct ParallelPerf {
    double epochP50Us{0.0};
    double epochP90Us{0.0};
};

void CheckPersistentPool(const EpochThreadPool& pool)
{
    if (pool.worker_start_count() + 1 != pool.worker_count()) {
        throw std::runtime_error("线程池在epoch期间重复启动了worker");
    }
}

ParallelPerf MakeParallelPerf(std::vector<double> samples)
{
    return {PercentileUs(samples, 0.5), PercentileUs(samples, 0.9)};
}

Result RunCandidateForValidation(CaseInput& input)
{
    input.PrepareFlatTopk();
    CandidateBuffers buffers(static_cast<int32_t>(input.topkRows.size()));
    CandidateScratchBuffers scratchBuffers(input.cacheBudget);
    buffers.ResetCounts();
    const AlgorithmInput inputView = input.View();
    const AlgorithmOutput outputView = buffers.View();
    AlgorithmScratch scratch = scratchBuffers.View();
    cpu_du_algorithm::PrepareCandidate(inputView, scratch);
    cpu_du_algorithm::RunCandidate(inputView, outputView, scratch);
    return buffers.Snapshot();
}

double BenchmarkReference(const CaseInput& baseline, int32_t warmup,
    int32_t iterations)
{
    uint64_t checksum = 0;
    CaseInput input = baseline;
    for (int32_t index = 0; index < warmup; ++index) {
        std::copy(baseline.tokenToSlot.begin(), baseline.tokenToSlot.end(),
            input.tokenToSlot.begin());
        checksum += RunReference(input).uniqueMissSourceIds.size();
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iterations));
    for (int32_t index = 0; index < iterations; ++index) {
        std::copy(baseline.tokenToSlot.begin(), baseline.tokenToSlot.end(),
            input.tokenToSlot.begin());
        const auto begin = std::chrono::steady_clock::now();
        const Result output = RunReference(input);
        const auto end = std::chrono::steady_clock::now();
        checksum += output.uniqueMissSourceIds.size();
        samples.push_back(std::chrono::duration<double, std::micro>(
            end - begin).count());
    }
    if (checksum == 0) {
        std::cerr << "benchmark checksum=0\n";
    }
    return MedianUs(std::move(samples));
}

double BenchmarkCandidate(const CaseInput& baseline, int32_t warmup,
    int32_t iterations)
{
    uint64_t checksum = 0;
    CaseInput input = baseline;
    input.PrepareFlatTopk();
    CandidateBuffers buffers(static_cast<int32_t>(input.topkRows.size()));
    CandidateScratchBuffers scratchBuffers(input.cacheBudget);
    const AlgorithmInput inputView = input.View();
    const AlgorithmOutput outputView = buffers.View();
    AlgorithmScratch scratch = scratchBuffers.View();
    for (int32_t index = 0; index < warmup; ++index) {
        std::copy(baseline.tokenToSlot.begin(), baseline.tokenToSlot.end(),
            input.tokenToSlot.begin());
        buffers.ResetCounts();
        cpu_du_algorithm::PrepareCandidate(inputView, scratch);
        cpu_du_algorithm::RunCandidate(inputView, outputView, scratch);
        checksum += static_cast<uint32_t>(buffers.uniqueMissCount);
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iterations));
    for (int32_t index = 0; index < iterations; ++index) {
        // state复位和显式count重置在计时区外；预分配buffer不做memset。
        std::copy(baseline.tokenToSlot.begin(), baseline.tokenToSlot.end(),
            input.tokenToSlot.begin());
        buffers.ResetCounts();
        cpu_du_algorithm::PrepareCandidate(inputView, scratch);
        const auto begin = std::chrono::steady_clock::now();
        cpu_du_algorithm::RunCandidate(inputView, outputView, scratch);
        const auto end = std::chrono::steady_clock::now();
        checksum += static_cast<uint32_t>(buffers.uniqueMissCount);
        samples.push_back(std::chrono::duration<double, std::micro>(
            end - begin).count());
    }
    if (checksum == 0) {
        std::cerr << "benchmark checksum=0\n";
    }
    return MedianUs(std::move(samples));
}

std::vector<CaseInput> MakeParallelInputs(
    const CaseInput& baseline, int32_t batchSize, bool prepareFlatTopk)
{
    std::vector<CaseInput> inputs(
        static_cast<size_t>(batchSize), baseline);
    if (prepareFlatTopk) {
        for (CaseInput& input : inputs) {
            input.PrepareFlatTopk();
        }
    }
    return inputs;
}

void ResetParallelInputs(
    const CaseInput& baseline, std::vector<CaseInput>& inputs)
{
    for (CaseInput& input : inputs) {
        std::copy(baseline.tokenToSlot.begin(), baseline.tokenToSlot.end(),
            input.tokenToSlot.begin());
    }
}

ParallelPerf BenchmarkParallelReference(const TestCase& test,
    int32_t batchSize, int32_t workers, int32_t warmup, int32_t iterations,
    bool validateFinal)
{
    auto inputs = MakeParallelInputs(test.input, batchSize, false);
    std::vector<Result> outputs(static_cast<size_t>(batchSize));
    EpochThreadPool pool(static_cast<size_t>(workers),
        [&inputs, &outputs](size_t request) {
            outputs[request] = RunReference(inputs[request]);
        });
    uint64_t checksum = 0;
    for (int32_t epoch = 0; epoch < warmup; ++epoch) {
        ResetParallelInputs(test.input, inputs);
        pool.RunEpoch(static_cast<size_t>(batchSize));
    }

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iterations));
    for (int32_t epoch = 0; epoch < iterations; ++epoch) {
        // 输入state复位在计时区外；计时只覆盖整批request发布、执行和epoch barrier。
        ResetParallelInputs(test.input, inputs);
        const auto begin = std::chrono::steady_clock::now();
        pool.RunEpoch(static_cast<size_t>(batchSize));
        const auto end = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(
            end - begin).count());
        for (const Result& output : outputs) {
            checksum += output.uniqueMissSourceIds.size();
        }
    }
    CheckPersistentPool(pool);
    if (validateFinal) {
        for (int32_t request = 0; request < batchSize; ++request) {
            ValidateSemantic(test.name + "/parallel_reference/request_" +
                    std::to_string(request),
                test.input, outputs[static_cast<size_t>(request)],
                inputs[static_cast<size_t>(request)].tokenToSlot);
        }
    }
    if (checksum == 0) {
        std::cerr << "parallel reference benchmark checksum=0\n";
    }
    return MakeParallelPerf(std::move(samples));
}

ParallelPerf BenchmarkParallelCandidate(const TestCase& test,
    int32_t batchSize, int32_t workers, int32_t warmup, int32_t iterations,
    bool validateFinal)
{
    auto inputs = MakeParallelInputs(test.input, batchSize, true);
    std::vector<std::unique_ptr<CandidateBuffers>> buffers;
    std::vector<std::unique_ptr<CandidateScratchBuffers>> scratchBuffers;
    std::vector<AlgorithmInput> inputViews;
    std::vector<AlgorithmOutput> outputViews;
    std::vector<AlgorithmScratch> scratchViews;
    buffers.reserve(static_cast<size_t>(batchSize));
    scratchBuffers.reserve(static_cast<size_t>(batchSize));
    inputViews.reserve(static_cast<size_t>(batchSize));
    outputViews.reserve(static_cast<size_t>(batchSize));
    scratchViews.reserve(static_cast<size_t>(batchSize));
    for (int32_t request = 0; request < batchSize; ++request) {
        buffers.push_back(std::make_unique<CandidateBuffers>(
            static_cast<int32_t>(test.input.topkRows.size())));
        scratchBuffers.push_back(std::make_unique<CandidateScratchBuffers>(
            test.input.cacheBudget));
    }
    // 所有持有内存的容器已经完成扩容，之后保存的POD view在全部epoch中保持稳定。
    for (int32_t request = 0; request < batchSize; ++request) {
        inputViews.push_back(inputs[static_cast<size_t>(request)].View());
        outputViews.push_back(
            buffers[static_cast<size_t>(request)]->View());
        scratchViews.push_back(
            scratchBuffers[static_cast<size_t>(request)]->View());
    }
    EpochThreadPool pool(static_cast<size_t>(workers),
        [&inputViews, &outputViews, &scratchViews](size_t request) {
            cpu_du_algorithm::RunCandidate(
                inputViews[request], outputViews[request],
                scratchViews[request]);
        });
    const auto reset = [&] {
        ResetParallelInputs(test.input, inputs);
        for (const auto& buffer : buffers) {
            buffer->ResetCounts();
        }
        for (size_t request = 0; request < inputViews.size(); ++request) {
            cpu_du_algorithm::PrepareCandidate(
                inputViews[request], scratchViews[request]);
        }
    };

    uint64_t checksum = 0;
    for (int32_t epoch = 0; epoch < warmup; ++epoch) {
        reset();
        pool.RunEpoch(static_cast<size_t>(batchSize));
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iterations));
    for (int32_t epoch = 0; epoch < iterations; ++epoch) {
        // state和显式count复位在计时区外；不清零预分配的大输出buffer。
        reset();
        const auto begin = std::chrono::steady_clock::now();
        pool.RunEpoch(static_cast<size_t>(batchSize));
        const auto end = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(
            end - begin).count());
        for (const auto& buffer : buffers) {
            checksum += static_cast<uint32_t>(buffer->uniqueMissCount);
        }
    }
    CheckPersistentPool(pool);
    if (validateFinal) {
        for (int32_t request = 0; request < batchSize; ++request) {
            const size_t index = static_cast<size_t>(request);
            const Result output = buffers[index]->Snapshot();
            ValidateSemantic(test.name + "/parallel_candidate/request_" +
                    std::to_string(request),
                test.input, output, inputs[index].tokenToSlot);
        }
    }
    if (checksum == 0) {
        std::cerr << "parallel candidate benchmark checksum=0\n";
    }
    return MakeParallelPerf(std::move(samples));
}

void PrintParallelPerf(const TestCase& test, const char* implementation,
    const ParallelPerf& perf, int32_t batchSize, int32_t workers,
    int32_t warmup, int32_t iterations, double speedup = 0.0)
{
    const double throughput = perf.epochP50Us == 0.0 ? 0.0 :
        static_cast<double>(batchSize) * 1.0e6 / perf.epochP50Us;
    std::cout << std::fixed << std::setprecision(3)
              << "CPU_DU_ALGORITHM_PARALLEL_PERF case=" << test.name
              << " implementation=" << implementation
              << " batch_size=" << batchSize
              << " workers=" << workers
              << " warmup_epochs=" << warmup
              << " measured_epochs=" << iterations
              << " epoch_p50_us=" << perf.epochP50Us
              << " epoch_p90_us=" << perf.epochP90Us
              << " amortized_request_p50_us="
              << perf.epochP50Us / static_cast<double>(batchSize)
              << " throughput_requests_per_s=" << throughput;
    if (speedup != 0.0) {
        std::cout << " speedup=" << speedup;
    }
    std::cout << '\n';
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        bool compare = false;
        bool benchmark = false;
        bool candidateOnly = false;
        bool stdinReference = false;
        bool stdinCandidate = false;
        std::string selectedCase;
        std::string dumpInput;
        std::string dumpReference;
        int32_t warmup = 3;
        int32_t iterations = 20;
        int32_t batchSize = 1;
        int32_t workers = 0;
        for (int index = 1; index < argc; ++index) {
            const std::string argument = argv[index];
            auto value = [&](const char* option) -> std::string {
                if (++index >= argc) {
                    throw std::invalid_argument(
                        std::string(option) + " 缺少参数");
                }
                return argv[index];
            };
            if (argument == "--compare") {
                compare = true;
            } else if (argument == "--candidate-only") {
                candidateOnly = true;
            } else if (argument == "--benchmark") {
                benchmark = true;
            } else if (argument == "--case") {
                selectedCase = value("--case");
            } else if (argument == "--dump-input") {
                dumpInput = value("--dump-input");
            } else if (argument == "--dump-reference") {
                dumpReference = value("--dump-reference");
            } else if (argument == "--stdin-reference") {
                stdinReference = true;
            } else if (argument == "--stdin-candidate") {
                stdinCandidate = true;
            } else if (argument == "--warmup") {
                warmup = std::stoi(value("--warmup"));
            } else if (argument == "--iterations") {
                iterations = std::stoi(value("--iterations"));
            } else if (argument == "--batch-size") {
                batchSize = std::stoi(value("--batch-size"));
            } else if (argument == "--workers") {
                workers = std::stoi(value("--workers"));
            } else if (argument == "--list") {
                for (const auto& test : Cases()) {
                    std::cout << test.name << '\n';
                }
                return 0;
            } else if (argument == "--reference-only") {
                // 默认行为，保留此选项使运行命令更明确。
            } else {
                throw std::invalid_argument("未知参数: " + argument);
            }
        }

        if (warmup < 0 || iterations <= 0 || batchSize <= 0 || workers < 0) {
            throw std::invalid_argument(
                "要求 warmup>=0、iterations>0、batch-size>0 且 workers>=0");
        }
        if (workers == 0) {
            workers = batchSize;
        }
        if (workers > batchSize) {
            throw std::invalid_argument("workers不能大于batch-size");
        }
        if (candidateOnly && (compare || !benchmark)) {
            throw std::invalid_argument(
                "--candidate-only 必须与 --benchmark 一起单独使用");
        }
        if (stdinReference || stdinCandidate) {
            if (stdinReference == stdinCandidate) {
                throw std::invalid_argument(
                    "stdin 模式必须且只能选择 reference/candidate 之一");
            }
            CaseInput input = ReadInput();
            const Result output = stdinReference ? RunReference(input) :
                RunCandidateForValidation(input);
            WriteOutput(output, input.tokenToSlot);
            return 0;
        }

        const auto cases = Cases();
        if (!dumpInput.empty()) {
            WriteInput(FindCase(cases, dumpInput).input);
            return 0;
        }
        if (!dumpReference.empty()) {
            CaseInput input = FindCase(cases, dumpReference).input;
            const Result output = RunReference(input);
            WriteOutput(output, input.tokenToSlot);
            return 0;
        }

        int32_t checked = 0;
        for (const auto& test : cases) {
            if (!selectedCase.empty() && test.name != selectedCase) {
                continue;
            }
            if (candidateOnly) {
                if (batchSize == 1) {
                    const double candidateUs = BenchmarkCandidate(
                        test.input, warmup, iterations);
                    std::cout << std::fixed << std::setprecision(3)
                              << "CPU_DU_ALGORITHM_PERF case=" << test.name
                              << " implementation=candidate_unvalidated p50_us="
                              << candidateUs << '\n';
                } else {
                    const ParallelPerf candidatePerf =
                        BenchmarkParallelCandidate(test, batchSize, workers,
                            warmup, iterations, false);
                    PrintParallelPerf(test, "candidate_unvalidated",
                        candidatePerf, batchSize, workers, warmup, iterations);
                }
                ++checked;
                continue;
            }
            CaseInput referenceInput = test.input;
            const Result reference = RunReference(referenceInput);
            CheckKnown(test, reference);
            ValidateSemantic(test.name + "/reference", test.input,
                reference, referenceInput.tokenToSlot);
            if (test.name == "shared_miss_100") {
                Result variant = reference;
                std::vector<int32_t> variantState;
                MakeSemanticVariant(test.input, variant, variantState);
                ValidateSemantic(test.name + "/reordered_different_victim",
                    test.input, variant, variantState);
            }
            if (compare) {
                CaseInput candidateInput = test.input;
                const Result candidate =
                    RunCandidateForValidation(candidateInput);
                ValidateSemantic(test.name + "/candidate", test.input,
                    candidate, candidateInput.tokenToSlot);
            }
            if (!benchmark && batchSize > 1) {
                (void)BenchmarkParallelReference(
                    test, batchSize, workers, 0, 1, true);
                if (compare) {
                    (void)BenchmarkParallelCandidate(
                        test, batchSize, workers, 0, 1, true);
                }
                std::cout << "CPU_DU_ALGORITHM_PARALLEL_TEST case="
                          << test.name << " batch_size=" << batchSize
                          << " workers=" << workers
                          << " epochs=1 passed=1 failed=0\n";
            }
            if (benchmark) {
                if (batchSize == 1) {
                    const double referenceUs = BenchmarkReference(
                        test.input, warmup, iterations);
                    std::cout << std::fixed << std::setprecision(3)
                              << "CPU_DU_ALGORITHM_PERF case=" << test.name
                              << " implementation=reference p50_us="
                              << referenceUs << '\n';
                    if (compare) {
                        const double candidateUs = BenchmarkCandidate(
                            test.input, warmup, iterations);
                        std::cout << "CPU_DU_ALGORITHM_PERF case=" << test.name
                                  << " implementation=candidate p50_us="
                                  << candidateUs << " speedup="
                                  << referenceUs / candidateUs << '\n';
                    }
                } else {
                    const ParallelPerf referencePerf =
                        BenchmarkParallelReference(test, batchSize, workers,
                            warmup, iterations, true);
                    PrintParallelPerf(test, "reference", referencePerf,
                        batchSize, workers, warmup, iterations);
                    if (compare) {
                        const ParallelPerf candidatePerf =
                            BenchmarkParallelCandidate(test, batchSize,
                                workers, warmup, iterations, true);
                        PrintParallelPerf(test, "candidate", candidatePerf,
                            batchSize, workers, warmup, iterations,
                            referencePerf.epochP50Us /
                                candidatePerf.epochP50Us);
                    }
                }
            }
            ++checked;
        }
        if (checked == 0) {
            throw std::invalid_argument("--case 未匹配任何测试");
        }
        std::cout << "CPU_DU_ALGORITHM_TEST mode="
                  << (candidateOnly ? "candidate_unvalidated" :
                      (compare ? "compare" : "reference_only"))
                  << " batch_size=" << batchSize
                  << " workers=" << workers
                  << " passed=" << checked << " failed=0\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CPU_DU_ALGORITHM_TEST failed: " << error.what() << '\n';
        return 1;
    }
}
