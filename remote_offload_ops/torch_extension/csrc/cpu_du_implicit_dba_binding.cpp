// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__linux__)
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#endif

#include <torch/extension.h>

#include "cpu_du.h"

#ifndef CPU_DU_SKIP_SOURCE_IDS
#define CPU_DU_SKIP_SOURCE_IDS 0
#endif
#ifndef CPU_DU_COMPACT_ATTENTION
#define CPU_DU_COMPACT_ATTENTION 0
#endif
#ifndef CPU_DU_NONTEMPORAL_OUTPUT
#define CPU_DU_NONTEMPORAL_OUTPUT 0
#endif
#ifndef CPU_DU_STREAM_ATTENTION
#define CPU_DU_STREAM_ATTENTION 0
#endif

namespace custom {
namespace {

namespace py = pybind11;

constexpr int64_t kBatch = 32;
constexpr int64_t kQueries = 4;
constexpr int64_t kRows = kBatch * kQueries;
constexpr int64_t kTopk = remote_offload::kSparseCount;
constexpr int64_t kIoUbatch = 16;
constexpr int64_t kIoGroups = kBatch / kIoUbatch;
constexpr int64_t kHcommCapacity = 16384;
constexpr int64_t kUnionCapacity =
    remote_offload::kSparseCount * remote_offload::kMaxMtpQueries;
constexpr int32_t kInvalidTopk = -1;
constexpr int32_t kUnvisited = -1;
constexpr int32_t kAllocated = -2;
constexpr int32_t kRadixMaxBits = 11;
constexpr int32_t kRadixBuckets = 1 << kRadixMaxBits;
#if CPU_DU_COMPACT_ATTENTION
using AttentionScratchValue = uint16_t;
#else
using AttentionScratchValue = int32_t;
#endif

inline void StoreInt32OutputBlock(int32_t* destination,
    const int32_t* source)
{
#if CPU_DU_NONTEMPORAL_OUTPUT && defined(__aarch64__)
    asm volatile(
        "ldp q0, q1, [%[input]]\n"
        "ldp q2, q3, [%[input], #32]\n"
        "stnp q0, q1, [%[output]]\n"
        "stnp q2, q3, [%[output], #32]\n"
        :
        : [input] "r"(source), [output] "r"(destination)
        : "v0", "v1", "v2", "v3", "memory");
#else
    std::memcpy(destination, source, 64);
#endif
}

inline void CopyInt32OutputRow(int32_t* destination,
    const int32_t* source)
{
    for (int32_t offset = 0; offset < kTopk; offset += 16) {
        StoreInt32OutputBlock(destination + offset, source + offset);
    }
}

inline void CopyAttentionOutputRow(int32_t* destination,
    const AttentionScratchValue* source)
{
#if CPU_DU_COMPACT_ATTENTION
#if CPU_DU_NONTEMPORAL_OUTPUT && defined(__aarch64__)
    for (int32_t offset = 0; offset < kTopk; offset += 16) {
        const AttentionScratchValue* input = source + offset;
        int32_t* output = destination + offset;
        asm volatile(
            "ldp q0, q1, [%[input]]\n"
            "uxtl v2.4s, v0.4h\n"
            "uxtl2 v3.4s, v0.8h\n"
            "uxtl v4.4s, v1.4h\n"
            "uxtl2 v5.4s, v1.8h\n"
            "stnp q2, q3, [%[output]]\n"
            "stnp q4, q5, [%[output], #32]\n"
            :
            : [input] "r"(input), [output] "r"(output)
            : "v0", "v1", "v2", "v3", "v4", "v5", "memory");
    }
#else
    for (int32_t index = 0; index < kTopk; ++index) {
        destination[index] = static_cast<int32_t>(source[index]);
    }
#endif
#else
    CopyInt32OutputRow(destination, source);
#endif
}

constexpr int64_t kProfilePollStart = 0;
constexpr int64_t kProfileTopkReady = 1;
constexpr int64_t kProfileClassifyDone = 2;
constexpr int64_t kProfileVictimDone = 3;
constexpr int64_t kProfileLegacyDone = 4;
constexpr int64_t kProfileUnionMetadataDone = 5;
constexpr int64_t kProfileStateCommitStart = 6;
constexpr int64_t kProfileStateCommitDone = 7;
constexpr int64_t kProfilePublishStart = 8;
constexpr int64_t kProfilePublishDone = 9;
constexpr int64_t kProfileCommitThreadCpuStart = 10;
constexpr int64_t kProfileCommitThreadCpuDone = 11;
constexpr int64_t kProfileCriticalThreadCpuStart = 12;
constexpr int64_t kProfileCriticalThreadCpuDone = 13;
constexpr int64_t kProfileMappedFlushStart = 14;
constexpr int64_t kProfileMappedFlushDone = 15;
constexpr int64_t kRequestProfileFields = 16;
// 每个 worker 占两个完整 cache line，避免相邻 worker 共享 profile cache line。
constexpr int64_t kRequestProfileStride = 16;
constexpr int64_t kStateCommitBeforePublish = 0;
constexpr int64_t kStateCommitAfterPublish = 1;
constexpr int64_t kStateCommitSkip = 2;
constexpr int64_t kDefaultCommitPrefetchDistance = 8;
constexpr int64_t kAbFull = 0;
constexpr int64_t kAbCommOnly = 1;
constexpr int64_t kAbKernelLocal = 2;
constexpr int64_t kAbKernelSwappedNoCommit = 3;
constexpr int64_t kLookupDense = 0;
constexpr int64_t kLookupSlotScalar = 1;
constexpr int64_t kLookupSlotNeon = 2;
constexpr int64_t kLookupSortMerge = 4;
constexpr int64_t kLookupSortedMergeNeon = 5;

struct alignas(64) GroupCompletion {
    std::atomic<uint32_t> value{0};
};

static_assert(sizeof(GroupCompletion) == 64);

inline void CpuRelax()
{
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

uint64_t NowNs()
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

uint64_t ThreadCpuNowNs()
{
#if defined(__linux__)
    struct timespec value {};
    if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) != 0) {
        std::terminate();
    }
    return static_cast<uint64_t>(value.tv_sec) * 1000000000ULL +
        static_cast<uint64_t>(value.tv_nsec);
#else
    return NowNs();
#endif
}

class MstxApi {
public:
    explicit MstxApi(bool enabled)
    {
#if defined(__linux__)
        if (!enabled) return;
        handle_ = dlopen("libms_tools_ext.so", RTLD_NOW | RTLD_LOCAL);
        TORCH_CHECK(handle_ != nullptr,
            "cpu_du_mstx requires libms_tools_ext.so: ", dlerror());
        start_ = reinterpret_cast<StartFn>(
            dlsym(handle_, "mstxRangeStartA"));
        end_ = reinterpret_cast<EndFn>(dlsym(handle_, "mstxRangeEnd"));
        TORCH_CHECK(start_ != nullptr && end_ != nullptr,
            "libms_tools_ext.so does not export mstx range APIs.");
#else
        TORCH_CHECK(!enabled, "cpu_du_mstx is supported only on Linux.");
#endif
    }

    ~MstxApi()
    {
#if defined(__linux__)
        if (handle_ != nullptr) dlclose(handle_);
#endif
    }

    uint64_t Start(const char* message) const
    {
        return start_ == nullptr ? 0 : start_(message, nullptr);
    }

    void End(uint64_t range) const
    {
        if (range != 0 && end_ != nullptr) end_(range);
    }

    bool enabled() const { return start_ != nullptr; }

private:
    using StartFn = uint64_t (*)(const char*, void*);
    using EndFn = void (*)(uint64_t);
    void* handle_{nullptr};
    StartFn start_{nullptr};
    EndFn end_{nullptr};
};

void CheckHostMappedRange(const void* pointer, size_t bytes, const char* name)
{
#if defined(__linux__)
    TORCH_CHECK(pointer != nullptr && bytes != 0, name, " is empty.");
    const long pageSizeValue = sysconf(_SC_PAGESIZE);
    TORCH_CHECK(pageSizeValue > 0, "failed to query host page size.");
    const uintptr_t pageSize = static_cast<uintptr_t>(pageSizeValue);
    const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
    TORCH_CHECK(bytes <= UINTPTR_MAX - address,
        name, " overflows the host address space.");
    const uintptr_t begin = address & ~(pageSize - 1);
    const uintptr_t last = address + bytes;
    TORCH_CHECK(pageSize - 1 <= UINTPTR_MAX - last,
        name, " overflows the host address space.");
    const uintptr_t end = (last + pageSize - 1) & ~(pageSize - 1);
    std::vector<unsigned char> residency(
        static_cast<size_t>((end - begin) / pageSize));
    errno = 0;
    const int result = mincore(
        reinterpret_cast<void*>(begin), end - begin, residency.data());
    TORCH_CHECK(result == 0,
        name, " is not backed by a host-readable swapped-memory VA: ",
        std::strerror(errno));
#else
    (void)pointer;
    (void)bytes;
    (void)name;
    TORCH_CHECK(false,
        "implicit DBA swapped-memory polling is supported only on Linux.");
#endif
}

void CheckCpuInt32(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.device().is_cpu(), name, " must be on CPU.");
    TORCH_CHECK(tensor.scalar_type() == at::kInt && tensor.is_contiguous(),
        name, " must be contiguous int32.");
}

void CheckSwappedInt32(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
        name, " must be a PrivateUse1 swapped-memory tensor.");
    TORCH_CHECK(tensor.scalar_type() == at::kInt && tensor.is_contiguous() &&
        tensor.numel() > 0, name, " must be non-empty contiguous int32.");
    CheckHostMappedRange(tensor.data_ptr<int32_t>(),
        static_cast<size_t>(tensor.numel()) * sizeof(int32_t), name);
}

void CheckSwappedInt64(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1 &&
        tensor.scalar_type() == at::kLong && tensor.is_contiguous() &&
        tensor.numel() > 0, name, " must be non-empty contiguous int64.");
    CheckHostMappedRange(tensor.data_ptr<int64_t>(),
        static_cast<size_t>(tensor.numel()) * sizeof(int64_t), name);
}

void CheckShape(const at::Tensor& tensor,
    std::initializer_list<int64_t> shape, const char* name)
{
    TORCH_CHECK(tensor.dim() == static_cast<int64_t>(shape.size()),
        name, " has an unexpected rank.");
    int64_t dimension = 0;
    for (const int64_t expected : shape) {
        TORCH_CHECK(expected < 0 || tensor.size(dimension) == expected,
            name, " has an unexpected shape at dimension ", dimension, ".");
        ++dimension;
    }
}

struct ResidentEntry {
    int32_t token;
    int32_t slot;
};

struct TopkEntry {
    int32_t token;
    int32_t ordinal;
};

static_assert(sizeof(TopkEntry) == 2 * sizeof(int32_t));
static_assert(kUnionCapacity <= UINT16_MAX);

struct alignas(64) StateAux {
    std::vector<int32_t> freeSlots;
    std::vector<int32_t> slotOwner;
    std::vector<ResidentEntry> sortedResidents;
    int32_t freeCount{0};
    int32_t victimHand{0};
};

struct CommitEntry {
    int32_t source;
    int32_t destination;
    int32_t victim;
};

struct alignas(64) WorkerScratch {
    std::array<int32_t, kQueries> missCounts{};
    alignas(64) std::array<int32_t, kUnionCapacity> hitOrdinalBySlot{};
    alignas(64) std::array<CommitEntry, kUnionCapacity> commitJournal{};
    alignas(64) std::array<int32_t, kUnionCapacity> sourceIds{};
    alignas(64) std::array<AttentionScratchValue,
        kUnionCapacity> attentionSlots{};
    alignas(64) std::array<int32_t, kQueries * 16> attentionBlocks{};
    alignas(64) std::array<TopkEntry, kUnionCapacity> sortedTopk{};
    alignas(64) std::array<TopkEntry, kUnionCapacity> radixTemp{};
    alignas(64) std::array<uint16_t, kRadixBuckets> radixOffsets{};
    alignas(64) std::array<int32_t, kUnionCapacity> resolvedSlots{};
    int32_t unionHitCount{0};
    int32_t unionMissCount{0};
};

struct RequestOutput {
    int32_t* sourceIds;
    int32_t* attentionSlots;
    int32_t* queryMissCounts;
    int32_t* hcommSources;
    int32_t* hcommDestinations;
    int32_t* hcommCount;
    int32_t* evictedSourceIds;
    int32_t* unionMissMasks;
    int32_t* unionHitSourceIds;
    int32_t* unionHitSlots;
    int32_t* unionHitRefCounts;
    int32_t* unionHitMasks;
    int32_t* unionHitCount;
};

struct LocalRequestOutput {
    explicit LocalRequestOutput(int64_t attentionWidth)
        : attentionSlots(static_cast<size_t>(kQueries * attentionWidth))
    {
    }

    RequestOutput View()
    {
        return {
            sourceIds.data(), attentionSlots.data(), queryMissCounts.data(),
            hcommSources.data(), hcommDestinations.data(), &hcommCount,
            evictedSourceIds.data(), unionMissMasks.data(),
            unionHitSourceIds.data(), unionHitSlots.data(),
            unionHitRefCounts.data(), unionHitMasks.data(), &unionHitCount,
        };
    }

    std::array<int32_t, kUnionCapacity> sourceIds{};
    std::vector<int32_t> attentionSlots;
    std::array<int32_t, kQueries> queryMissCounts{};
    std::array<int32_t, kUnionCapacity> hcommSources{};
    std::array<int32_t, kUnionCapacity> hcommDestinations{};
    int32_t hcommCount{0};
    std::array<int32_t, kUnionCapacity> evictedSourceIds{};
    std::array<int32_t, kUnionCapacity> unionMissMasks{};
    std::array<int32_t, kUnionCapacity> unionHitSourceIds{};
    std::array<int32_t, kUnionCapacity> unionHitSlots{};
    std::array<int32_t, kUnionCapacity> unionHitRefCounts{};
    std::array<int32_t, kUnionCapacity> unionHitMasks{};
    int32_t unionHitCount{0};
};

class SwappedCpuDuImplicitDbaRuntime {
public:
    explicit SwappedCpuDuImplicitDbaRuntime(
        int64_t firstCpu, int64_t stateCommitMode,
        int64_t commitPrefetchDistance, bool enableMstx,
        int64_t abMode, int64_t activeWorkers,
        int64_t lookupPrefetchDistance, int64_t cpuStride,
        int64_t lookupAlgorithm)
        : activeWorkers_(CheckActiveWorkers(activeWorkers)),
          firstCpu_(CheckFirstCpu(firstCpu)),
          cpuStride_(CheckCpuStride(cpuStride, firstCpu_, activeWorkers_)),
          stateCommitMode_(CheckStateCommitMode(stateCommitMode)),
          commitPrefetchDistance_(
              CheckCommitPrefetchDistance(commitPrefetchDistance)),
          lookupPrefetchDistance_(
              CheckLookupPrefetchDistance(lookupPrefetchDistance)),
          lookupAlgorithm_(CheckLookupAlgorithm(lookupAlgorithm)),
          abMode_(CheckAbMode(abMode)),
          mstx_(enableMstx)
    {
    }

    ~SwappedCpuDuImplicitDbaRuntime()
    {
        Cancel();
        JoinWorkers();
    }

    SwappedCpuDuImplicitDbaRuntime(
        const SwappedCpuDuImplicitDbaRuntime&) = delete;
    SwappedCpuDuImplicitDbaRuntime& operator=(
        const SwappedCpuDuImplicitDbaRuntime&) = delete;

    void RegisterPipeline(
        const at::Tensor& topkRing,
        const at::Tensor& initialStates,
        const at::Tensor& cacheBudgets,
        const at::Tensor& candidateLengths,
        const at::Tensor& sourceIds,
        const at::Tensor& attentionSlots,
        const at::Tensor& queryMissCounts,
        const at::Tensor& hcommSources,
        const at::Tensor& hcommDestinations,
        const at::Tensor& hcommCounts,
        const at::Tensor& evictedSourceIds,
        const at::Tensor& unionMissMasks,
        const at::Tensor& unionHitSourceIds,
        const at::Tensor& unionHitSlots,
        const at::Tensor& unionHitRefCounts,
        const at::Tensor& unionHitMasks,
        const at::Tensor& unionHitCounts,
        const at::Tensor& readyFlags)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        TORCH_CHECK(!started_, "cannot register after runtime start.");

        CheckSwappedInt32(topkRing, "topk_ring");
        CheckCpuInt32(initialStates, "initial_states");
        CheckCpuInt32(cacheBudgets, "cache_budgets");
        CheckCpuInt32(candidateLengths, "candidate_lengths");
        for (const auto& item : std::array<std::pair<const at::Tensor*, const char*>, 14>{
                 std::make_pair(&sourceIds, "source_ids"),
                 std::make_pair(&attentionSlots, "attention_slots"),
                 std::make_pair(&queryMissCounts, "query_miss_counts"),
                 std::make_pair(&hcommSources, "hcomm_sources"),
                 std::make_pair(&hcommDestinations, "hcomm_destinations"),
                 std::make_pair(&hcommCounts, "hcomm_counts"),
                 std::make_pair(&evictedSourceIds, "evicted_source_ids"),
                 std::make_pair(&unionMissMasks, "union_miss_masks"),
                 std::make_pair(&unionHitSourceIds, "union_hit_source_ids"),
                 std::make_pair(&unionHitSlots, "union_hit_slots"),
                 std::make_pair(&unionHitRefCounts, "union_hit_ref_counts"),
                 std::make_pair(&unionHitMasks, "union_hit_masks"),
                 std::make_pair(&unionHitCounts, "union_hit_counts"),
                 std::make_pair(&readyFlags, "ready_flags")}) {
            CheckSwappedInt32(*item.first, item.second);
        }

        CheckShape(topkRing, {-1, kRows, 1, kTopk}, "topk_ring");
        generations_ = topkRing.size(0);
        TORCH_CHECK(generations_ > 0 &&
            generations_ < static_cast<int64_t>(UINT32_MAX),
            "topk_ring generation count is out of range.");
        CheckShape(initialStates, {generations_, kBatch, -1}, "initial_states");
        sourceCapacity_ = initialStates.size(2);
        TORCH_CHECK(sourceCapacity_ > 0 && sourceCapacity_ <= INT32_MAX,
            "initial state capacity is out of range.");
        CheckShape(cacheBudgets, {kBatch}, "cache_budgets");
        CheckShape(candidateLengths, {kBatch}, "candidate_lengths");
        CheckShape(sourceIds, {kRows, kTopk}, "source_ids");
        TORCH_CHECK(attentionSlots.dim() == 3 &&
            attentionSlots.size(0) == kRows && attentionSlots.size(1) == 1 &&
            attentionSlots.size(2) >= kTopk,
            "attention_slots must be [128,1,width>=2048].");
        attentionWidth_ = attentionSlots.size(2);
        CheckShape(queryMissCounts, {kRows}, "query_miss_counts");
        CheckShape(hcommSources,
            {kBatch, 1, kHcommCapacity}, "hcomm_sources");
        CheckShape(hcommDestinations,
            {kBatch, 1, kHcommCapacity}, "hcomm_destinations");
        CheckShape(hcommCounts, {kBatch}, "hcomm_counts");
        CheckShape(evictedSourceIds,
            {kBatch, kUnionCapacity}, "evicted_source_ids");
        CheckShape(unionMissMasks,
            {kBatch, kUnionCapacity}, "union_miss_masks");
        CheckShape(unionHitSourceIds,
            {kBatch, kUnionCapacity}, "union_hit_source_ids");
        CheckShape(unionHitSlots,
            {kBatch, kUnionCapacity}, "union_hit_slots");
        CheckShape(unionHitRefCounts,
            {kBatch, kUnionCapacity}, "union_hit_ref_counts");
        CheckShape(unionHitMasks,
            {kBatch, kUnionCapacity}, "union_hit_masks");
        CheckShape(unionHitCounts, {kBatch}, "union_hit_counts");
        CheckShape(readyFlags,
            {generations_, kIoGroups}, "ready_flags");

        const int32_t* budgets = cacheBudgets.data_ptr<int32_t>();
        const int32_t* candidates = candidateLengths.data_ptr<int32_t>();
        cacheBudgets_.assign(budgets, budgets + kBatch);
        candidateLengths_.assign(candidates, candidates + kBatch);
        stateAux_.clear();
        stateAux_.resize(static_cast<size_t>(generations_ * kBatch));
        const int32_t* states = initialStates.data_ptr<int32_t>();
        for (int64_t request = 0; request < kBatch; ++request) {
            TORCH_CHECK(cacheBudgets_[request] == kUnionCapacity,
                "implicit DBA requires cache_budget=8192.");
            TORCH_CHECK(candidateLengths_[request] == sourceCapacity_,
                "candidate length must equal state capacity.");
        }
        for (int64_t generation = 0; generation < generations_; ++generation) {
            for (int64_t request = 0; request < kBatch; ++request) {
                const int32_t budget = cacheBudgets_[request];
                StateAux& aux = stateAux_[StateIndex(generation, request)];
                aux.freeSlots.clear();
                aux.freeSlots.reserve(static_cast<size_t>(budget));
                aux.slotOwner.assign(static_cast<size_t>(budget), -1);
                aux.victimHand = 0;
                const int32_t* state = states +
                    (generation * kBatch + request) * sourceCapacity_;
                for (int64_t token = 0; token < sourceCapacity_; ++token) {
                    const int32_t slot = state[token];
                    TORCH_CHECK(slot == -1 || (slot >= 0 && slot < budget),
                        "initial state contains an invalid slot.");
                    if (slot < 0) {
                        continue;
                    }
                    TORCH_CHECK(aux.slotOwner[static_cast<size_t>(slot)] < 0,
                        "initial state contains duplicate slots.");
                    aux.slotOwner[static_cast<size_t>(slot)] =
                        static_cast<int32_t>(token);
                }
                for (int32_t slot = 0; slot < budget; ++slot) {
                    if (aux.slotOwner[static_cast<size_t>(slot)] < 0) {
                        aux.freeSlots.push_back(slot);
                    }
                }
                aux.freeCount = static_cast<int32_t>(aux.freeSlots.size());
                BuildSortedResidents(aux);
            }
        }

        topkRing_ = topkRing;
        initialStates_ = initialStates;
        sourceIds_ = sourceIds;
        attentionSlots_ = attentionSlots;
        queryMissCounts_ = queryMissCounts;
        hcommSources_ = hcommSources;
        hcommDestinations_ = hcommDestinations;
        hcommCounts_ = hcommCounts;
        evictedSourceIds_ = evictedSourceIds;
        unionMissMasks_ = unionMissMasks;
        unionHitSourceIds_ = unionHitSourceIds;
        unionHitSlots_ = unionHitSlots;
        unionHitRefCounts_ = unionHitRefCounts;
        unionHitMasks_ = unionHitMasks;
        unionHitCounts_ = unionHitCounts;
        readyFlags_ = readyFlags;

        scratches_.clear();
        scratches_.resize(kBatch);
        for (WorkerScratch& scratch : scratches_) {
            scratch.hitOrdinalBySlot.fill(kUnvisited);
        }
        PrepareLocalOutputs();
        groupCompleted_ = std::make_unique<GroupCompletion[]>(
            static_cast<size_t>(generations_ * kIoGroups));
        for (int64_t index = 0; index < generations_ * kIoGroups; ++index) {
            groupCompleted_[index].value.store(0, std::memory_order_relaxed);
        }
        requestProfile_ = at::zeros(
            {generations_, kBatch, kRequestProfileStride},
            at::TensorOptions().dtype(at::kLong).device(at::kCPU));
        groupReadyProfile_ = at::zeros({generations_, kIoGroups},
            at::TensorOptions().dtype(at::kLong).device(at::kCPU));
        registered_ = true;
    }

    void RegisterGraphPipeline(
        const at::Tensor& topkRing,
        const at::Tensor& initialStates,
        const at::Tensor& cacheBudgets,
        const at::Tensor& candidateLengths,
        const at::Tensor& sourceIds,
        const at::Tensor& attentionSlots,
        const at::Tensor& queryMissCounts,
        const at::Tensor& hcommSources,
        const at::Tensor& hcommDestinations,
        const at::Tensor& hcommCounts,
        const at::Tensor& evictedSourceIds,
        const at::Tensor& unionMissMasks,
        const at::Tensor& unionHitSourceIds,
        const at::Tensor& unionHitSlots,
        const at::Tensor& unionHitRefCounts,
        const at::Tensor& unionHitMasks,
        const at::Tensor& unionHitCounts,
        const at::Tensor& generations,
        const at::Tensor& readyGenerations,
        int64_t totalSteps)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        TORCH_CHECK(!started_ && totalSteps > 0,
            "cannot register graph pipeline after start.");
        CheckSwappedInt32(topkRing, "topk_ring");
        CheckCpuInt32(initialStates, "initial_states");
        CheckCpuInt32(cacheBudgets, "cache_budgets");
        CheckCpuInt32(candidateLengths, "candidate_lengths");
        for (const auto& item : std::array<std::pair<const at::Tensor*, const char*>, 13>{
                 std::make_pair(&sourceIds, "source_ids"),
                 std::make_pair(&attentionSlots, "attention_slots"),
                 std::make_pair(&queryMissCounts, "query_miss_counts"),
                 std::make_pair(&hcommSources, "hcomm_sources"),
                 std::make_pair(&hcommDestinations, "hcomm_destinations"),
                 std::make_pair(&hcommCounts, "hcomm_counts"),
                 std::make_pair(&evictedSourceIds, "evicted_source_ids"),
                 std::make_pair(&unionMissMasks, "union_miss_masks"),
                 std::make_pair(&unionHitSourceIds, "union_hit_source_ids"),
                 std::make_pair(&unionHitSlots, "union_hit_slots"),
                 std::make_pair(&unionHitRefCounts, "union_hit_ref_counts"),
                 std::make_pair(&unionHitMasks, "union_hit_masks"),
                 std::make_pair(&unionHitCounts, "union_hit_counts")}) {
            CheckSwappedInt32(*item.first, item.second);
        }
        CheckSwappedInt64(generations, "generations");
        CheckSwappedInt64(readyGenerations, "ready_generations");

        CheckShape(topkRing, {2, -1, kRows, 1, kTopk}, "topk_ring");
        layers_ = topkRing.size(1);
        totalSteps_ = totalSteps;
        generations_ = totalSteps * layers_;
        CheckShape(initialStates,
            {totalSteps_, layers_, kBatch, -1}, "initial_states");
        sourceCapacity_ = initialStates.size(3);
        CheckShape(cacheBudgets, {kBatch}, "cache_budgets");
        CheckShape(candidateLengths, {kBatch}, "candidate_lengths");
        CheckShape(sourceIds, {2, layers_, kRows, kTopk}, "source_ids");
        TORCH_CHECK(attentionSlots.dim() == 5 &&
            attentionSlots.size(0) == 2 &&
            attentionSlots.size(1) == layers_ &&
            attentionSlots.size(2) == kRows &&
            attentionSlots.size(3) == 1 &&
            attentionSlots.size(4) >= kTopk,
            "attention_slots must be [2,layers,128,1,width>=2048].");
        attentionWidth_ = attentionSlots.size(4);
        CheckShape(queryMissCounts,
            {2, layers_, kRows}, "query_miss_counts");
        CheckShape(hcommSources,
            {2, layers_, kBatch, 1, kHcommCapacity}, "hcomm_sources");
        CheckShape(hcommDestinations,
            {2, layers_, kBatch, 1, kHcommCapacity}, "hcomm_destinations");
        CheckShape(hcommCounts,
            {2, layers_, kBatch}, "hcomm_counts");
        for (const auto& item : std::array<std::pair<const at::Tensor*, const char*>, 6>{
                 std::make_pair(&evictedSourceIds, "evicted_source_ids"),
                 std::make_pair(&unionMissMasks, "union_miss_masks"),
                 std::make_pair(&unionHitSourceIds, "union_hit_source_ids"),
                 std::make_pair(&unionHitSlots, "union_hit_slots"),
                 std::make_pair(&unionHitRefCounts, "union_hit_ref_counts"),
                 std::make_pair(&unionHitMasks, "union_hit_masks")}) {
            CheckShape(*item.first,
                {2, layers_, kBatch, kUnionCapacity}, item.second);
        }
        CheckShape(unionHitCounts,
            {2, layers_, kBatch}, "union_hit_counts");
        CheckShape(generations,
            {2, layers_, kIoGroups}, "generations");
        CheckShape(readyGenerations,
            {2, layers_, kIoGroups}, "ready_generations");

        const int32_t* budgets = cacheBudgets.data_ptr<int32_t>();
        const int32_t* candidates = candidateLengths.data_ptr<int32_t>();
        cacheBudgets_.assign(budgets, budgets + kBatch);
        candidateLengths_.assign(candidates, candidates + kBatch);
        stateAux_.clear();
        stateAux_.resize(static_cast<size_t>(
            totalSteps_ * layers_ * kBatch));
        const int32_t* states = initialStates.data_ptr<int32_t>();
        for (int64_t step = 0; step < totalSteps_; ++step) {
          for (int64_t layer = 0; layer < layers_; ++layer) {
            for (int64_t request = 0; request < kBatch; ++request) {
                TORCH_CHECK(cacheBudgets_[request] == kUnionCapacity &&
                    candidateLengths_[request] == sourceCapacity_,
                    "graph implicit DBA requires cache_budget=8192 and "
                    "candidate length equal to state capacity.");
                const int64_t stateSet = step * layers_ + layer;
                StateAux& aux = stateAux_[StateIndex(stateSet, request)];
                aux.freeSlots.reserve(kUnionCapacity);
                aux.slotOwner.assign(kUnionCapacity, -1);
                const int32_t* state = states +
                    (stateSet * kBatch + request) * sourceCapacity_;
                for (int64_t token = 0; token < sourceCapacity_; ++token) {
                    const int32_t slot = state[token];
                    if (slot >= 0) {
                        aux.slotOwner[static_cast<size_t>(slot)] = token;
                    }
                }
                for (int32_t slot = 0; slot < kUnionCapacity; ++slot) {
                    if (aux.slotOwner[static_cast<size_t>(slot)] < 0) {
                        aux.freeSlots.push_back(slot);
                    }
                }
                aux.freeCount = static_cast<int32_t>(aux.freeSlots.size());
                BuildSortedResidents(aux);
            }
          }
        }

        topkRing_ = topkRing;
        initialStates_ = initialStates;
        sourceIds_ = sourceIds;
        attentionSlots_ = attentionSlots;
        queryMissCounts_ = queryMissCounts;
        hcommSources_ = hcommSources;
        hcommDestinations_ = hcommDestinations;
        hcommCounts_ = hcommCounts;
        evictedSourceIds_ = evictedSourceIds;
        unionMissMasks_ = unionMissMasks;
        unionHitSourceIds_ = unionHitSourceIds;
        unionHitSlots_ = unionHitSlots;
        unionHitRefCounts_ = unionHitRefCounts;
        unionHitMasks_ = unionHitMasks;
        unionHitCounts_ = unionHitCounts;
        generationValues_ = generations;
        readyFlags_ = readyGenerations;
        scratches_.assign(kBatch, WorkerScratch{});
        for (WorkerScratch& scratch : scratches_) {
            scratch.hitOrdinalBySlot.fill(kUnvisited);
        }
        PrepareLocalOutputs();
        groupCompleted_ = std::make_unique<GroupCompletion[]>(
            static_cast<size_t>(totalSteps_ * layers_ * kIoGroups));
        for (int64_t index = 0;
             index < totalSteps_ * layers_ * kIoGroups; ++index) {
            groupCompleted_[index].value.store(0, std::memory_order_relaxed);
        }
        requestProfile_ = at::zeros(
            {totalSteps_, layers_, kBatch, kRequestProfileStride},
            at::TensorOptions().dtype(at::kLong).device(at::kCPU));
        groupReadyProfile_ = at::zeros(
            {totalSteps_, layers_, kIoGroups},
            at::TensorOptions().dtype(at::kLong).device(at::kCPU));
        graphMode_ = true;
        registered_ = true;
    }

    void Start()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        TORCH_CHECK(registered_, "register_pipeline must be called first.");
        TORCH_CHECK(!started_, "runtime is already started.");
        started_ = true;
        workers_.reserve(activeWorkers_);
        for (int64_t worker = 0; worker < activeWorkers_; ++worker) {
            workers_.emplace_back(graphMode_ ?
                &SwappedCpuDuImplicitDbaRuntime::GraphWorkerMain :
                &SwappedCpuDuImplicitDbaRuntime::WorkerMain, this, worker);
        }
        while (readyWorkers_.load(std::memory_order_acquire) != activeWorkers_) {
            CpuRelax();
        }
    }

    void WaitAll()
    {
        TORCH_CHECK(started_, "runtime is not started.");
        {
            py::gil_scoped_release release;
            while (finishedWorkers_.load(std::memory_order_acquire) !=
                   activeWorkers_) {
                CpuRelax();
            }
        }
        JoinWorkers();
    }

    void Cancel()
    {
        stopRequested_.store(true, std::memory_order_release);
    }

    bool WaitGraphReady(int64_t parity, int64_t layer, int64_t group,
        uint64_t generation, int64_t timeoutMs) const
    {
        TORCH_CHECK(graphMode_, "wait_graph_ready requires graph mode.");
        TORCH_CHECK(parity >= 0 && parity < 2 &&
            layer >= 0 && layer < layers_ &&
            group >= 0 && group < kIoGroups && generation != 0 &&
            timeoutMs > 0, "invalid wait_graph_ready arguments.");
        const uint64_t* ready = reinterpret_cast<const uint64_t*>(
            readyFlags_.data_ptr<int64_t>()) +
            (parity * layers_ + layer) * kIoGroups + group;
        const uint64_t deadline = NowNs() +
            static_cast<uint64_t>(timeoutMs) * 1000000ULL;
        py::gil_scoped_release release;
        while (__atomic_load_n(ready, __ATOMIC_ACQUIRE) != generation) {
            if (NowNs() >= deadline ||
                stopRequested_.load(std::memory_order_acquire)) {
                return false;
            }
            CpuRelax();
        }
        return true;
    }

    py::dict DebugGraphState() const
    {
        TORCH_CHECK(graphMode_, "debug_graph_state requires graph mode.");
        auto generations = at::empty({2, layers_, kIoGroups},
            at::TensorOptions().dtype(at::kLong).device(at::kCPU));
        auto ready = at::empty_like(generations);
        auto completed = at::empty(
            {totalSteps_, layers_, kIoGroups},
            at::TensorOptions().dtype(at::kInt).device(at::kCPU));
        auto workerStages = at::zeros(
            {totalSteps_, layers_, kIoGroups, 4},
            at::TensorOptions().dtype(at::kInt).device(at::kCPU));
        int64_t* generationOut = generations.data_ptr<int64_t>();
        int64_t* readyOut = ready.data_ptr<int64_t>();
        int32_t* completedOut = completed.data_ptr<int32_t>();
        int32_t* stageOut = workerStages.data_ptr<int32_t>();
        const int64_t* generationIn = generationValues_.data_ptr<int64_t>();
        const int64_t* readyIn = readyFlags_.data_ptr<int64_t>();
        for (int64_t index = 0; index < 2 * layers_ * kIoGroups; ++index) {
            generationOut[index] = __atomic_load_n(
                generationIn + index, __ATOMIC_ACQUIRE);
            readyOut[index] = __atomic_load_n(
                readyIn + index, __ATOMIC_ACQUIRE);
        }
        for (int64_t index = 0;
             index < totalSteps_ * layers_ * kIoGroups; ++index) {
            completedOut[index] = static_cast<int32_t>(
                groupCompleted_[index].value.load(std::memory_order_acquire));
        }
        const int64_t* profile = requestProfile_.data_ptr<int64_t>();
        constexpr std::array<int64_t, 4> kStageFields{
            kProfilePollStart, kProfileTopkReady,
            kProfileUnionMetadataDone, kProfilePublishDone};
        for (int64_t step = 0; step < totalSteps_; ++step) {
            for (int64_t layer = 0; layer < layers_; ++layer) {
                for (int64_t request = 0; request < kBatch; ++request) {
                    const int64_t group = request / kIoUbatch;
                    const int64_t profileBase =
                        ((step * layers_ + layer) * kBatch + request) *
                        kRequestProfileStride;
                    const int64_t stageBase =
                        ((step * layers_ + layer) * kIoGroups + group) * 4;
                    for (int64_t field = 0; field < 4; ++field) {
                        if (__atomic_load_n(profile + profileBase +
                                kStageFields[static_cast<size_t>(field)],
                                __ATOMIC_ACQUIRE) != 0) {
                            ++stageOut[stageBase + field];
                        }
                    }
                }
            }
        }
        py::dict result;
        result["ready_workers"] = readyWorkers_.load(
            std::memory_order_acquire);
        result["finished_workers"] = finishedWorkers_.load(
            std::memory_order_acquire);
        result["generations"] = generations;
        result["ready_generations"] = ready;
        result["group_completed"] = completed;
        result["worker_stages"] = workerStages;
        return result;
    }

    py::tuple ProfileRecords() const
    {
        TORCH_CHECK(finishedWorkers_.load(std::memory_order_acquire) ==
            activeWorkers_,
            "profile_records requires a completed runtime.");
        return py::make_tuple(
            requestProfile_.narrow(-1, 0, kRequestProfileFields),
            groupReadyProfile_);
    }

    int64_t generations() const { return generations_; }
    int64_t thread_count() const { return activeWorkers_; }
    int64_t io_ubatch_requests() const { return kIoUbatch; }
    int64_t state_commit_mode() const { return stateCommitMode_; }
    int64_t ab_mode() const { return abMode_; }
    int64_t cpu_stride() const { return cpuStride_; }
    int64_t lookup_algorithm() const { return lookupAlgorithm_; }
    py::dict BuildConfig() const
    {
        py::dict result;
        result["skip_source_ids"] = CPU_DU_SKIP_SOURCE_IDS != 0;
        result["compact_attention"] = CPU_DU_COMPACT_ATTENTION != 0;
        result["nontemporal_output"] = CPU_DU_NONTEMPORAL_OUTPUT != 0;
        result["stream_attention"] = CPU_DU_STREAM_ATTENTION != 0;
        return result;
    }
    int64_t commit_prefetch_distance() const
    {
        return commitPrefetchDistance_;
    }
    int64_t lookup_prefetch_distance() const
    {
        return lookupPrefetchDistance_;
    }

private:
    static int64_t CheckActiveWorkers(int64_t value)
    {
        TORCH_CHECK(value >= 1 && value <= kBatch,
            "active_workers must be in [1,32].");
        return value;
    }

    static int64_t CheckFirstCpu(int64_t value)
    {
        TORCH_CHECK(value >= -1 && value <= INT_MAX,
            "first_cpu must be -1 or a non-negative CPU ID.");
#if defined(__linux__)
#else
        TORCH_CHECK(value == -1,
            "CPU affinity is supported only on Linux.");
#endif
        return value;
    }

    static int64_t CheckCpuStride(
        int64_t value, int64_t firstCpu, int64_t activeWorkers)
    {
        TORCH_CHECK(value >= 1, "cpu_stride must be positive.");
#if defined(__linux__)
        TORCH_CHECK(value <= CPU_SETSIZE,
            "cpu_stride exceeds CPU_SETSIZE.");
        if (firstCpu >= 0) {
            TORCH_CHECK(firstCpu + (activeWorkers - 1) * value < CPU_SETSIZE,
                "implicit DBA strided CPU range exceeds CPU_SETSIZE.");
        }
#else
        (void)firstCpu;
        (void)activeWorkers;
#endif
        return value;
    }

    static int64_t CheckStateCommitMode(int64_t value)
    {
        TORCH_CHECK(value >= kStateCommitBeforePublish &&
            value <= kStateCommitSkip,
            "state_commit_mode must be 0 (before publish), "
            "1 (after publish), or 2 (skip)."
        );
        return value;
    }

    static int64_t CheckCommitPrefetchDistance(int64_t value)
    {
        TORCH_CHECK(value >= 0 && value <= kUnionCapacity,
            "commit_prefetch_distance must be in [0,8192].");
        return value;
    }

    static int64_t CheckLookupPrefetchDistance(int64_t value)
    {
        TORCH_CHECK(value >= 0 && value <= kTopk,
            "lookup_prefetch_distance must be in [0,2048].");
        return value;
    }

    static int64_t CheckLookupAlgorithm(int64_t value)
    {
        TORCH_CHECK(value == kLookupDense || value == kLookupSlotScalar ||
            value == kLookupSlotNeon || value == kLookupSortMerge ||
            value == kLookupSortedMergeNeon,
            "lookup_algorithm must be 0 (dense), 1 (slot_scalar), "
            "2 (slot_neon), 4 (sort_merge), or "
            "5 (sorted_merge_neon)."
        );
        return value;
    }

    static int64_t CheckAbMode(int64_t value)
    {
        TORCH_CHECK(value >= kAbFull && value <= kAbKernelSwappedNoCommit,
            "ab_mode must be 0 (full), 1 (comm_only), "
            "2 (kernel_local), or 3 (kernel_swapped_no_commit).");
        return value;
    }

    void BuildSortedResidents(StateAux& aux) const
    {
        if (lookupAlgorithm_ != kLookupSortMerge &&
            lookupAlgorithm_ != kLookupSortedMergeNeon) return;
        aux.sortedResidents.reserve(aux.slotOwner.size());
        for (int32_t slot = 0;
             slot < static_cast<int32_t>(aux.slotOwner.size()); ++slot) {
            const int32_t token = aux.slotOwner[static_cast<size_t>(slot)];
            if (token >= 0) aux.sortedResidents.push_back({token, slot});
        }
        std::sort(aux.sortedResidents.begin(), aux.sortedResidents.end(),
            [](const ResidentEntry& left, const ResidentEntry& right) {
                return left.token < right.token;
            });
    }

    void PrepareLocalOutputs()
    {
        localOutputs_.clear();
        if (abMode_ != kAbKernelLocal) return;
        localOutputs_.reserve(static_cast<size_t>(activeWorkers_));
        for (int64_t worker = 0; worker < activeWorkers_; ++worker) {
            localOutputs_.push_back(
                std::make_unique<LocalRequestOutput>(attentionWidth_));
        }
    }

    size_t StateIndex(int64_t generation, int64_t request) const
    {
        return static_cast<size_t>(generation * kBatch + request);
    }

    RequestOutput EagerOutput(int64_t request)
    {
        const int64_t row = request * kQueries;
        const int64_t hcomm = request * kHcommCapacity;
        const int64_t unionOffset = request * kUnionCapacity;
        return {
            sourceIds_.data_ptr<int32_t>() + row * kTopk,
            attentionSlots_.data_ptr<int32_t>() + row * attentionWidth_,
            queryMissCounts_.data_ptr<int32_t>() + row,
            hcommSources_.data_ptr<int32_t>() + hcomm,
            hcommDestinations_.data_ptr<int32_t>() + hcomm,
            hcommCounts_.data_ptr<int32_t>() + request,
            evictedSourceIds_.data_ptr<int32_t>() + unionOffset,
            unionMissMasks_.data_ptr<int32_t>() + unionOffset,
            unionHitSourceIds_.data_ptr<int32_t>() + unionOffset,
            unionHitSlots_.data_ptr<int32_t>() + unionOffset,
            unionHitRefCounts_.data_ptr<int32_t>() + unionOffset,
            unionHitMasks_.data_ptr<int32_t>() + unionOffset,
            unionHitCounts_.data_ptr<int32_t>() + request,
        };
    }

    RequestOutput GraphOutput(
        int64_t parity, int64_t layer, int64_t request)
    {
        const int64_t plane = parity * layers_ + layer;
        const int64_t row = plane * kRows + request * kQueries;
        const int64_t hcomm =
            (plane * kBatch + request) * kHcommCapacity;
        const int64_t unionOffset =
            (plane * kBatch + request) * kUnionCapacity;
        const int64_t count = plane * kBatch + request;
        return {
            sourceIds_.data_ptr<int32_t>() + row * kTopk,
            attentionSlots_.data_ptr<int32_t>() + row * attentionWidth_,
            queryMissCounts_.data_ptr<int32_t>() + row,
            hcommSources_.data_ptr<int32_t>() + hcomm,
            hcommDestinations_.data_ptr<int32_t>() + hcomm,
            hcommCounts_.data_ptr<int32_t>() + count,
            evictedSourceIds_.data_ptr<int32_t>() + unionOffset,
            unionMissMasks_.data_ptr<int32_t>() + unionOffset,
            unionHitSourceIds_.data_ptr<int32_t>() + unionOffset,
            unionHitSlots_.data_ptr<int32_t>() + unionOffset,
            unionHitRefCounts_.data_ptr<int32_t>() + unionOffset,
            unionHitMasks_.data_ptr<int32_t>() + unionOffset,
            unionHitCounts_.data_ptr<int32_t>() + count,
        };
    }

    void BindWorker(int64_t worker)
    {
#if defined(__linux__)
        char name[16];
        std::snprintf(name, sizeof(name), "cpu_du_%02lld",
            static_cast<long long>(worker));
        (void)pthread_setname_np(pthread_self(), name);
        if (firstCpu_ < 0) {
            return;
        }
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(static_cast<int>(firstCpu_ + worker * cpuStride_), &set);
        if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
            std::terminate();
        }
#else
        (void)worker;
        if (firstCpu_ >= 0) {
            std::terminate();
        }
#endif
    }

    uint64_t StartMstxStage(const char* stage, int64_t request,
        uint64_t generation, int64_t step = -1, int64_t layer = -1) const
    {
        if (!mstx_.enabled()) return 0;
        char message[160];
        if (step < 0) {
            std::snprintf(message, sizeof(message),
                "cpu_du_%s_request%lld_eager_gen_%llu", stage,
                static_cast<long long>(request),
                static_cast<unsigned long long>(generation));
        } else {
            std::snprintf(message, sizeof(message),
                "cpu_du_%s_request%lld_step_%lld_layer_%lld_gen_%llu", stage,
                static_cast<long long>(request),
                static_cast<long long>(step),
                static_cast<long long>(layer),
                static_cast<unsigned long long>(generation));
        }
        return mstx_.Start(message);
    }

    RequestOutput SelectEagerOutput(int64_t request)
    {
        return abMode_ == kAbKernelLocal ?
            localOutputs_[static_cast<size_t>(request)]->View() :
            EagerOutput(request);
    }

    RequestOutput SelectGraphOutput(
        int64_t parity, int64_t layer, int64_t request)
    {
        return abMode_ == kAbKernelLocal ?
            localOutputs_[static_cast<size_t>(request)]->View() :
            GraphOutput(parity, layer, request);
    }

    void ProfileSkippedKernel(int64_t* profile) const
    {
        const int64_t now = static_cast<int64_t>(NowNs());
        profile[kProfileClassifyDone] = now;
        profile[kProfileVictimDone] = now;
        profile[kProfileLegacyDone] = now;
        profile[kProfileMappedFlushStart] = now;
        profile[kProfileMappedFlushDone] = now;
        profile[kProfileUnionMetadataDone] = now;
    }

    void ProfileSkippedStateUpdate(int64_t* profile) const
    {
        profile[kProfileStateCommitStart] = static_cast<int64_t>(NowNs());
        profile[kProfileCommitThreadCpuStart] =
            static_cast<int64_t>(ThreadCpuNowNs());
        profile[kProfileCommitThreadCpuDone] =
            static_cast<int64_t>(ThreadCpuNowNs());
        profile[kProfileStateCommitDone] = static_cast<int64_t>(NowNs());
    }

    uint32_t GroupWorkerCount(int64_t group) const
    {
        const int64_t begin = group * kIoUbatch;
        return static_cast<uint32_t>(
            std::min<int64_t>(kIoUbatch, activeWorkers_ - begin));
    }

    void WorkerMain(int64_t request)
    {
        BindWorker(request);
        const bool traceMstx =
            request < kIoUbatch && mstx_.enabled();
        readyWorkers_.fetch_add(1, std::memory_order_release);
        WorkerScratch& scratch = scratches_[static_cast<size_t>(request)];
        for (int64_t generation = 0; generation < generations_; ++generation) {
            int64_t* profile = requestProfile_.data_ptr<int64_t>() +
                (generation * kBatch + request) * kRequestProfileStride;
            profile[kProfilePollStart] = static_cast<int64_t>(NowNs());
            const int32_t* topk = topkRing_.data_ptr<int32_t>() +
                (generation * kRows + request * kQueries) * kTopk;
            if (!PollRequest(topk)) {
                break;
            }
            profile[kProfileTopkReady] = static_cast<int64_t>(NowNs());
            const uint64_t mstxTotal = traceMstx ?
                StartMstxStage("li_ready_to_done", request, generation) : 0;
            const uint64_t mstxCritical = traceMstx ?
                StartMstxStage("critical", request, generation) : 0;
            int32_t* state = nullptr;
            profile[kProfileCriticalThreadCpuStart] =
                static_cast<int64_t>(ThreadCpuNowNs());
            if (abMode_ == kAbCommOnly) {
                ProfileSkippedKernel(profile);
            } else {
                state = initialStates_.data_ptr<int32_t>() +
                    (generation * kBatch + request) * sourceCapacity_;
                StateAux& aux = stateAux_[StateIndex(generation, request)];
                ProcessRequest(topk, state, aux,
                    SelectEagerOutput(request),
                    scratch, profile);
            }
            profile[kProfileCriticalThreadCpuDone] =
                static_cast<int64_t>(ThreadCpuNowNs());
            if (traceMstx) mstx_.End(mstxCritical);
            if (abMode_ != kAbFull) {
                ProfileSkippedStateUpdate(profile);
                profile[kProfilePublishStart] =
                    static_cast<int64_t>(NowNs());
                PublishRequest(generation, request);
                profile[kProfilePublishDone] =
                    static_cast<int64_t>(NowNs());
            } else if (stateCommitMode_ == kStateCommitBeforePublish) {
                const uint64_t range = traceMstx ?
                    StartMstxStage("state_commit", request, generation) : 0;
                ProfileStateUpdate(
                    state, scratch, false, profile);
                if (traceMstx) mstx_.End(range);
                const uint64_t publishRange = traceMstx ?
                    StartMstxStage("ready_publish", request, generation) : 0;
                profile[kProfilePublishStart] =
                    static_cast<int64_t>(NowNs());
                PublishRequest(generation, request);
                profile[kProfilePublishDone] =
                    static_cast<int64_t>(NowNs());
                if (traceMstx) mstx_.End(publishRange);
            } else {
                const uint64_t publishRange = traceMstx ?
                    StartMstxStage("ready_publish", request, generation) : 0;
                profile[kProfilePublishStart] =
                    static_cast<int64_t>(NowNs());
                PublishRequest(generation, request);
                profile[kProfilePublishDone] =
                    static_cast<int64_t>(NowNs());
                if (traceMstx) mstx_.End(publishRange);
                const uint64_t range = traceMstx ?
                    StartMstxStage("state_commit", request, generation) : 0;
                ProfileStateUpdate(state, scratch,
                    stateCommitMode_ == kStateCommitSkip, profile);
                if (traceMstx) mstx_.End(range);
            }
            if (traceMstx) mstx_.End(mstxTotal);
        }
        finishedWorkers_.fetch_add(1, std::memory_order_release);
    }

    void GraphWorkerMain(int64_t request)
    {
        BindWorker(request);
        const bool traceMstx =
            request < kIoUbatch && mstx_.enabled();
        readyWorkers_.fetch_add(1, std::memory_order_release);
        WorkerScratch& scratch = scratches_[static_cast<size_t>(request)];
        std::vector<uint64_t> observed(
            static_cast<size_t>(2 * layers_), 0);
        for (int64_t step = 0; step < totalSteps_; ++step) {
            const int64_t parity = step & 1;
            for (int64_t layer = 0; layer < layers_; ++layer) {
                const int64_t plane = parity * layers_ + layer;
                const int64_t group = request / kIoUbatch;
                uint64_t generation = 0;
                if (!WaitGraphGeneration(plane, group,
                        observed[static_cast<size_t>(plane)], generation)) {
                    finishedWorkers_.fetch_add(1, std::memory_order_release);
                    return;
                }
                observed[static_cast<size_t>(plane)] = generation;
                int64_t* profile = requestProfile_.data_ptr<int64_t>() +
                    ((step * layers_ + layer) * kBatch + request) *
                        kRequestProfileStride;
                profile[kProfilePollStart] = static_cast<int64_t>(NowNs());
                const int32_t* topk = topkRing_.data_ptr<int32_t>() +
                    (plane * kRows + request * kQueries) * kTopk;
                if (!PollRequest(topk)) {
                    finishedWorkers_.fetch_add(1, std::memory_order_release);
                    return;
                }
                profile[kProfileTopkReady] = static_cast<int64_t>(NowNs());
                const uint64_t mstxTotal = traceMstx ?
                    StartMstxStage(
                        "li_ready_to_done", request, generation,
                        step, layer) : 0;
                const uint64_t mstxCritical = traceMstx ?
                    StartMstxStage(
                        "critical", request, generation, step, layer) : 0;
                int32_t* state = nullptr;
                profile[kProfileCriticalThreadCpuStart] =
                    static_cast<int64_t>(ThreadCpuNowNs());
                if (abMode_ == kAbCommOnly) {
                    ProfileSkippedKernel(profile);
                } else {
                    const int64_t stateSet = step * layers_ + layer;
                    state = initialStates_.data_ptr<int32_t>() +
                        (stateSet * kBatch + request) * sourceCapacity_;
                    StateAux& aux = stateAux_[StateIndex(stateSet, request)];
                    ProcessRequest(topk, state, aux,
                        SelectGraphOutput(parity, layer, request),
                        scratch, profile);
                }
                profile[kProfileCriticalThreadCpuDone] =
                    static_cast<int64_t>(ThreadCpuNowNs());
                if (traceMstx) mstx_.End(mstxCritical);
                if (abMode_ != kAbFull) {
                    ProfileSkippedStateUpdate(profile);
                    profile[kProfilePublishStart] =
                        static_cast<int64_t>(NowNs());
                    PublishGraph(step, layer, group, generation);
                    profile[kProfilePublishDone] =
                        static_cast<int64_t>(NowNs());
                } else if (stateCommitMode_ == kStateCommitBeforePublish) {
                    const uint64_t range = traceMstx ?
                        StartMstxStage(
                            "state_commit", request, generation,
                            step, layer) : 0;
                    ProfileStateUpdate(state, scratch, false, profile);
                    if (traceMstx) mstx_.End(range);
                    const uint64_t publishRange = traceMstx ?
                        StartMstxStage(
                            "ready_publish", request, generation,
                            step, layer) : 0;
                    profile[kProfilePublishStart] =
                        static_cast<int64_t>(NowNs());
                    PublishGraph(step, layer, group, generation);
                    profile[kProfilePublishDone] =
                        static_cast<int64_t>(NowNs());
                    if (traceMstx) mstx_.End(publishRange);
                } else {
                    const uint64_t publishRange = traceMstx ?
                        StartMstxStage(
                            "ready_publish", request, generation,
                            step, layer) : 0;
                    profile[kProfilePublishStart] =
                        static_cast<int64_t>(NowNs());
                    PublishGraph(step, layer, group, generation);
                    profile[kProfilePublishDone] =
                        static_cast<int64_t>(NowNs());
                    if (traceMstx) mstx_.End(publishRange);
                    const uint64_t range = traceMstx ?
                        StartMstxStage(
                            "state_commit", request, generation,
                            step, layer) : 0;
                    ProfileStateUpdate(state, scratch,
                        stateCommitMode_ == kStateCommitSkip, profile);
                    if (traceMstx) mstx_.End(range);
                }
                if (traceMstx) mstx_.End(mstxTotal);
            }
        }
        finishedWorkers_.fetch_add(1, std::memory_order_release);
    }

    bool WaitGraphGeneration(int64_t plane, int64_t group,
        uint64_t previous, uint64_t& generation) const
    {
        const uint64_t* value =
            reinterpret_cast<const uint64_t*>(
                generationValues_.data_ptr<int64_t>()) +
            plane * kIoGroups + group;
        do {
            if (stopRequested_.load(std::memory_order_acquire)) {
                return false;
            }
            generation = __atomic_load_n(value, __ATOMIC_ACQUIRE);
            if (generation == previous || generation == 0) {
                CpuRelax();
            }
        } while (generation == previous || generation == 0);
        return true;
    }

    bool PollRequest(const int32_t* topk) const
    {
        bool ready = false;
        while (!ready) {
            if (stopRequested_.load(std::memory_order_acquire)) {
                return false;
            }
            ready = true;
            for (int64_t index = 0; index < kQueries * kTopk; ++index) {
                ready = ready &&
                    __atomic_load_n(topk + index, __ATOMIC_ACQUIRE) !=
                        kInvalidTopk;
            }
            if (!ready) {
                CpuRelax();
            }
        }
        return true;
    }

    static int32_t LookupSlotScalar(const StateAux& aux, int32_t token)
    {
        const int32_t count = static_cast<int32_t>(aux.slotOwner.size());
        const int32_t* owners = aux.slotOwner.data();
        for (int32_t slot = 0; slot < count; ++slot) {
            if (owners[slot] == token) return slot;
        }
        return -1;
    }

    static int32_t LookupSlotNeon(const StateAux& aux, int32_t token)
    {
#if defined(__aarch64__)
        const int32_t count = static_cast<int32_t>(aux.slotOwner.size());
        const int32_t* owners = aux.slotOwner.data();
        const int32x4_t target = vdupq_n_s32(token);
        int32_t slot = 0;
        for (; slot + 16 <= count; slot += 16) {
            const uint32x4_t equal0 = vceqq_s32(
                vld1q_s32(owners + slot), target);
            const uint32x4_t equal1 = vceqq_s32(
                vld1q_s32(owners + slot + 4), target);
            const uint32x4_t equal2 = vceqq_s32(
                vld1q_s32(owners + slot + 8), target);
            const uint32x4_t equal3 = vceqq_s32(
                vld1q_s32(owners + slot + 12), target);
            const uint32x4_t any = vorrq_u32(
                vorrq_u32(equal0, equal1), vorrq_u32(equal2, equal3));
            if (vmaxvq_u32(any) == 0) continue;
#define RETURN_MATCH(vector, offset)                                      \
            if (vgetq_lane_u32(vector, 0)) return slot + offset;           \
            if (vgetq_lane_u32(vector, 1)) return slot + offset + 1;       \
            if (vgetq_lane_u32(vector, 2)) return slot + offset + 2;       \
            if (vgetq_lane_u32(vector, 3)) return slot + offset + 3
            RETURN_MATCH(equal0, 0);
            RETURN_MATCH(equal1, 4);
            RETURN_MATCH(equal2, 8);
            RETURN_MATCH(equal3, 12);
#undef RETURN_MATCH
        }
        for (; slot < count; ++slot) {
            if (owners[slot] == token) return slot;
        }
        return -1;
#else
        return LookupSlotScalar(aux, token);
#endif
    }

    static int32_t FindMissOrdinal(
        const WorkerScratch& scratch, int32_t count, int32_t token)
    {
        for (int32_t ordinal = 0; ordinal < count; ++ordinal) {
            if (scratch.commitJournal[ordinal].source == token) {
                return ordinal;
            }
        }
        return -1;
    }

    static const TopkEntry* SortTopkRadix(const int32_t* topk,
        int64_t sourceCapacity, WorkerScratch& scratch)
    {
        uint32_t maximumKey = static_cast<uint32_t>(sourceCapacity - 1);
        int32_t keyBits = 1;
        while (maximumKey >>= 1) ++keyBits;
        const int32_t passes =
            (keyBits + kRadixMaxBits - 1) / kRadixMaxBits;
        const int32_t radixBits = (keyBits + passes - 1) / passes;
        uint16_t* offsets = scratch.radixOffsets.data();
        const int32_t firstBits = std::min(keyBits, radixBits);
        const uint32_t firstMask = (1U << firstBits) - 1;
        const int32_t firstBuckets = 1 << firstBits;
        std::memset(offsets, 0,
            static_cast<size_t>(firstBuckets) * sizeof(*offsets));
        for (int32_t ordinal = 0; ordinal < kUnionCapacity; ++ordinal) {
            ++offsets[static_cast<uint32_t>(topk[ordinal]) & firstMask];
        }
        uint16_t prefix = 0;
        for (int32_t bucket = 0; bucket < firstBuckets; ++bucket) {
            const uint16_t count = offsets[bucket];
            offsets[bucket] = prefix;
            prefix = static_cast<uint16_t>(prefix + count);
        }
        TopkEntry* source = scratch.radixTemp.data();
        for (int32_t ordinal = 0; ordinal < kUnionCapacity; ++ordinal) {
            const int32_t token = topk[ordinal];
            source[offsets[static_cast<uint32_t>(token) & firstMask]++] =
                {token, ordinal};
        }
        TopkEntry* destination = scratch.sortedTopk.data();
        for (int32_t pass = 1; pass < passes; ++pass) {
            const int32_t shift = pass * radixBits;
            const int32_t bits = std::min(keyBits - shift, radixBits);
            const uint32_t mask = (1U << bits) - 1;
            const int32_t buckets = 1 << bits;
            std::memset(offsets, 0,
                static_cast<size_t>(buckets) * sizeof(*offsets));
            for (int32_t index = 0; index < kUnionCapacity; ++index) {
                ++offsets[(static_cast<uint32_t>(source[index].token) >>
                    shift) & mask];
            }
            prefix = 0;
            for (int32_t bucket = 0; bucket < buckets; ++bucket) {
                const uint16_t count = offsets[bucket];
                offsets[bucket] = prefix;
                prefix = static_cast<uint16_t>(prefix + count);
            }
            for (int32_t index = 0; index < kUnionCapacity; ++index) {
                const TopkEntry entry = source[index];
                const uint32_t bucket =
                    (static_cast<uint32_t>(entry.token) >> shift) & mask;
                destination[offsets[bucket]++] = entry;
            }
            std::swap(source, destination);
        }
        return source;
    }

    static void ResolveSlotsSortMerge(const int32_t* topk,
        int64_t sourceCapacity, const StateAux& aux, WorkerScratch& scratch)
    {
        const TopkEntry* sortedTopk =
            SortTopkRadix(topk, sourceCapacity, scratch);
        size_t resident = 0;
        int32_t index = 0;
        while (index < kUnionCapacity) {
            const int32_t token = sortedTopk[index].token;
            while (resident < aux.sortedResidents.size() &&
                   aux.sortedResidents[resident].token < token) {
                ++resident;
            }
            const int32_t slot =
                resident < aux.sortedResidents.size() &&
                aux.sortedResidents[resident].token == token ?
                aux.sortedResidents[resident].slot : -1;
            do {
                scratch.resolvedSlots[
                    sortedTopk[index].ordinal] = slot;
                ++index;
            } while (index < kUnionCapacity &&
                     sortedTopk[index].token == token);
        }
    }

    // 输入的四路TopK均已按token升序排列。四路归并直接生成hit/miss和
    // per-query输出，避免CPU radix sort以及对相同token的重复索引查询。
    static void ClassifySortedTopk(const int32_t* topk,
        const StateAux& aux, const RequestOutput& output,
        WorkerScratch& scratch, int64_t attentionWidth)
    {
        const int32_t* rows[kQueries] = {
            topk, topk + kTopk, topk + 2 * kTopk, topk + 3 * kTopk};
        int32_t positions[kQueries]{};
        int32_t hitCounts[kQueries]{};
        int32_t missCounts[kQueries]{};
#if defined(__aarch64__)
        int32x4_t heads = {
            rows[0][0], rows[1][0], rows[2][0], rows[3][0]};
        const uint32x4_t routeBits = {1, 2, 4, 8};
#else
        int32_t heads[kQueries] = {
            rows[0][0], rows[1][0], rows[2][0], rows[3][0]};
#endif
        size_t resident = 0;
        int32_t unionHitCount = 0;
        int32_t unionMissCount = 0;

        for (;;) {
#if defined(__aarch64__)
            const int32_t token = vminvq_s32(heads);
            if (token == INT32_MAX) break;
            const uint32x4_t selected =
                vceqq_s32(heads, vdupq_n_s32(token));
            const uint32_t mask =
                vaddvq_u32(vandq_u32(selected, routeBits));
#else
            const int32_t token = std::min(
                std::min(heads[0], heads[1]),
                std::min(heads[2], heads[3]));
            if (token == INT32_MAX) break;
            uint32_t mask = 0;
            for (int32_t query = 0; query < kQueries; ++query) {
                mask |= static_cast<uint32_t>(heads[query] == token) << query;
            }
#endif

            while (resident < aux.sortedResidents.size() &&
                   aux.sortedResidents[resident].token < token) {
                ++resident;
            }
            const bool hit = resident < aux.sortedResidents.size() &&
                aux.sortedResidents[resident].token == token;
            const int32_t slot = hit ?
                aux.sortedResidents[resident].slot : -1;
            int32_t ordinal = -1;
            if (hit) {
                ordinal = unionHitCount++;
                output.unionHitSourceIds[ordinal] = token;
                output.unionHitSlots[ordinal] = slot;
                output.unionHitRefCounts[ordinal] = __builtin_popcount(mask);
                output.unionHitMasks[ordinal] = static_cast<int32_t>(mask);
                scratch.hitOrdinalBySlot[static_cast<size_t>(slot)] = ordinal;
                ++resident;
            } else {
                ordinal = unionMissCount++;
                scratch.commitJournal[ordinal].source = token;
                output.hcommSources[ordinal] = token;
                output.unionMissMasks[ordinal] = static_cast<int32_t>(mask);
            }

            for (int32_t query = 0; query < kQueries; ++query) {
                if ((mask & (1U << query)) == 0) continue;
                if (hit) {
                    const int32_t index = hitCounts[query]++;
#if !CPU_DU_SKIP_SOURCE_IDS
                    scratch.sourceIds[query * kTopk + index] = token;
#endif
#if CPU_DU_STREAM_ATTENTION
                    int32_t* block = scratch.attentionBlocks.data() +
                        query * 16;
                    block[index & 15] = slot;
                    if (((index + 1) & 15) == 0) {
                        StoreInt32OutputBlock(
                            output.attentionSlots +
                                query * attentionWidth + index - 15,
                            block);
                    }
#else
                    scratch.attentionSlots[query * kTopk + index] =
                        static_cast<AttentionScratchValue>(slot);
#endif
                } else {
                    const int32_t miss = missCounts[query]++;
#if !CPU_DU_SKIP_SOURCE_IDS
                    scratch.sourceIds[
                        query * kTopk + kTopk - 1 - miss] = token;
#endif
#if CPU_DU_STREAM_ATTENTION
                    scratch.attentionSlots[query * kTopk + miss] =
                        static_cast<AttentionScratchValue>(ordinal);
#else
                    scratch.attentionSlots[
                        query * kTopk + kTopk - 1 - miss] =
                            static_cast<AttentionScratchValue>(ordinal);
#endif
                }

                const int32_t next = ++positions[query];
#if defined(__aarch64__)
                const int32_t nextToken =
                    next < kTopk ? rows[query][next] : INT32_MAX;
                switch (query) {
                    case 0:
                        heads = vsetq_lane_s32(nextToken, heads, 0);
                        break;
                    case 1:
                        heads = vsetq_lane_s32(nextToken, heads, 1);
                        break;
                    case 2:
                        heads = vsetq_lane_s32(nextToken, heads, 2);
                        break;
                    default:
                        heads = vsetq_lane_s32(nextToken, heads, 3);
                        break;
                }
#else
                heads[query] =
                    next < kTopk ? rows[query][next] : INT32_MAX;
#endif
            }
        }

        for (int32_t query = 0; query < kQueries; ++query) {
            scratch.missCounts[query] = missCounts[query];
            output.queryMissCounts[query] = missCounts[query];
        }
        scratch.unionHitCount = unionHitCount;
        scratch.unionMissCount = unionMissCount;
    }

    template<int64_t kLookupAlgorithm, bool kLookupPrefetch>
    __attribute__((noinline)) void ProcessRequestImpl(
        const int32_t* topk, int32_t* state,
        StateAux& aux, const RequestOutput& output,
        WorkerScratch& scratch, int64_t* profile)
    {
        scratch.missCounts.fill(0);
        int32_t unionHitCount = 0;
        int32_t unionMissCount = 0;
#if !CPU_DU_SKIP_SOURCE_IDS
        int32_t* sourceIds = scratch.sourceIds.data();
#endif
        AttentionScratchValue* attention = scratch.attentionSlots.data();
        int32_t* queryMissCounts = output.queryMissCounts;
        int32_t* hcommSources = output.hcommSources;
        int32_t* hcommDestinations = output.hcommDestinations;
        int32_t* evicted = output.evictedSourceIds;
        int32_t* missMasks = output.unionMissMasks;
        int32_t* hitIds = output.unionHitSourceIds;
        int32_t* hitSlots = output.unionHitSlots;
        int32_t* hitRefs = output.unionHitRefCounts;
        int32_t* hitMasks = output.unionHitMasks;
        if constexpr (kLookupAlgorithm == kLookupSortMerge) {
            ResolveSlotsSortMerge(topk, sourceCapacity_, aux, scratch);
        }

        if constexpr (kLookupAlgorithm == kLookupSortedMergeNeon) {
            ClassifySortedTopk(
                topk, aux, output, scratch, attentionWidth_);
            unionHitCount = scratch.unionHitCount;
            unionMissCount = scratch.unionMissCount;
        } else for (int32_t query = 0; query < kQueries; ++query) {
#if !CPU_DU_SKIP_SOURCE_IDS
            const int64_t sourceOffset = query * kTopk;
#endif
            const int64_t attentionOffset = query * kTopk;
            const int64_t topkOffset = query * kTopk;
            int32_t* attentionBlock =
                scratch.attentionBlocks.data() + query * 16;
            int32_t hitCount = 0;
            int32_t missCount = 0;
            for (int32_t position = 0; position < kTopk; ++position) {
#if defined(__GNUC__) || defined(__clang__)
                if constexpr (kLookupAlgorithm == kLookupDense &&
                              kLookupPrefetch) {
                    const int32_t future = position +
                        static_cast<int32_t>(lookupPrefetchDistance_);
                    if (future < kTopk) {
                        __builtin_prefetch(
                            state + topk[topkOffset + future], 0, 1);
                    }
                }
#endif
                const int64_t topkIndex = topkOffset + position;
                const int32_t token = topk[topkIndex];
                if (token < 0 || token >= sourceCapacity_) {
                    std::terminate();
                }
                int32_t tokenState;
                if constexpr (kLookupAlgorithm == kLookupDense) {
                    tokenState = state[token];
                } else if constexpr (
                    kLookupAlgorithm == kLookupSlotScalar) {
                    tokenState = LookupSlotScalar(aux, token);
                } else if constexpr (
                    kLookupAlgorithm == kLookupSlotNeon) {
                    tokenState = LookupSlotNeon(aux, token);
                } else {
                    tokenState = scratch.resolvedSlots[topkIndex];
                }
                if (tokenState >= 0) {
                    const int32_t slot = tokenState;
#if !CPU_DU_SKIP_SOURCE_IDS
                    sourceIds[sourceOffset + hitCount] = token;
#endif
#if CPU_DU_STREAM_ATTENTION
                    attentionBlock[hitCount & 15] = slot;
                    if (((++hitCount) & 15) == 0) {
                        StoreInt32OutputBlock(
                            output.attentionSlots +
                                query * attentionWidth_ + hitCount - 16,
                            attentionBlock);
                    }
#else
                    attention[attentionOffset + hitCount++] =
                        static_cast<AttentionScratchValue>(slot);
#endif
                    int32_t& ordinal =
                        scratch.hitOrdinalBySlot[static_cast<size_t>(slot)];
                    if (ordinal == kUnvisited) {
                        ordinal = unionHitCount++;
                        hitIds[ordinal] = token;
                        hitSlots[ordinal] = slot;
                        hitRefs[ordinal] = 1;
                        hitMasks[ordinal] = 1 << query;
                    } else {
                        ++hitRefs[ordinal];
                        hitMasks[ordinal] |= 1 << query;
                    }
                } else {
                    int32_t ordinal;
                    bool firstMiss;
                    if constexpr (kLookupAlgorithm == kLookupDense) {
                        firstMiss = tokenState == -1;
                        ordinal = firstMiss ? unionMissCount++ :
                            -2 - tokenState;
                        if (firstMiss) state[token] = -2 - ordinal;
                    } else {
                        ordinal = FindMissOrdinal(
                            scratch, unionMissCount, token);
                        firstMiss = ordinal < 0;
                        if (firstMiss) ordinal = unionMissCount++;
                    }
                    if (firstMiss) {
                        scratch.commitJournal[ordinal].source = token;
                        hcommSources[ordinal] = token;
                        missMasks[ordinal] = 1 << query;
                    } else {
                        missMasks[ordinal] |= 1 << query;
                    }
                    const int32_t missIndex = missCount++;
#if !CPU_DU_SKIP_SOURCE_IDS || !CPU_DU_STREAM_ATTENTION
                    const int32_t output = kTopk - 1 - missIndex;
#endif
#if !CPU_DU_SKIP_SOURCE_IDS
                    sourceIds[sourceOffset + output] = token;
#endif
#if CPU_DU_STREAM_ATTENTION
                    attention[attentionOffset + missIndex] =
                        static_cast<AttentionScratchValue>(ordinal);
#else
                    attention[attentionOffset + output] =
                        static_cast<AttentionScratchValue>(ordinal);
#endif
                }
            }
            scratch.missCounts[query] = missCount;
            queryMissCounts[query] = missCount;
        }
        scratch.unionHitCount = unionHitCount;
        scratch.unionMissCount = unionMissCount;
        profile[kProfileClassifyDone] = static_cast<int64_t>(NowNs());

        const int32_t cacheBudget = static_cast<int32_t>(
            aux.slotOwner.size());
        for (int32_t ordinal = 0; ordinal < unionMissCount; ++ordinal) {
            int32_t slot;
            int32_t victim = -1;
            if (aux.freeCount > 0) {
                slot = aux.freeSlots[static_cast<size_t>(--aux.freeCount)];
            } else {
                while (scratch.hitOrdinalBySlot[
                           static_cast<size_t>(aux.victimHand)] != kUnvisited) {
                    if (++aux.victimHand == cacheBudget) {
                        aux.victimHand = 0;
                    }
                }
                slot = aux.victimHand;
                if (++aux.victimHand == cacheBudget) {
                    aux.victimHand = 0;
                }
                victim = aux.slotOwner[static_cast<size_t>(slot)];
            }
            const int32_t token = scratch.commitJournal[ordinal].source;
            scratch.hitOrdinalBySlot[static_cast<size_t>(slot)] = kAllocated;
            aux.slotOwner[static_cast<size_t>(slot)] = token;
            scratch.commitJournal[ordinal].destination = slot;
            scratch.commitJournal[ordinal].victim = victim;
            hcommDestinations[ordinal] = slot;
            evicted[ordinal] = victim;
        }
        profile[kProfileVictimDone] = static_cast<int64_t>(NowNs());

        for (int32_t query = 0; query < kQueries; ++query) {
            const int32_t begin = kTopk - scratch.missCounts[query];
#if !CPU_DU_SKIP_SOURCE_IDS
            int32_t* sourceRow = sourceIds + query * kTopk;
#endif
            AttentionScratchValue* attentionRow = attention + query * kTopk;
#if !CPU_DU_SKIP_SOURCE_IDS
            std::reverse(sourceRow + begin, sourceRow + kTopk);
#endif
#if CPU_DU_STREAM_ATTENTION
            int32_t* attentionBlock =
                scratch.attentionBlocks.data() + query * 16;
            int32_t outputIndex = begin & ~15;
            int32_t buffered = begin & 15;
            for (int32_t index = 0;
                 index < scratch.missCounts[query]; ++index) {
                attentionBlock[buffered++] = scratch.commitJournal[
                    attentionRow[index]].destination;
                if (buffered == 16) {
                    StoreInt32OutputBlock(
                        output.attentionSlots +
                            query * attentionWidth_ + outputIndex,
                        attentionBlock);
                    outputIndex += 16;
                    buffered = 0;
                }
            }
#else
            std::reverse(attentionRow + begin, attentionRow + kTopk);
            for (int32_t index = begin; index < kTopk; ++index) {
                attentionRow[index] = static_cast<AttentionScratchValue>(
                    scratch.commitJournal[attentionRow[index]].destination);
            }
#endif
        }
        profile[kProfileLegacyDone] = static_cast<int64_t>(NowNs());

        profile[kProfileMappedFlushStart] = static_cast<int64_t>(NowNs());
        for (int32_t query = 0; query < kQueries; ++query) {
#if !CPU_DU_SKIP_SOURCE_IDS
            CopyInt32OutputRow(output.sourceIds + query * kTopk,
                sourceIds + query * kTopk);
#endif
#if !CPU_DU_STREAM_ATTENTION
            CopyAttentionOutputRow(
                output.attentionSlots + query * attentionWidth_,
                attention + query * kTopk);
#endif
        }
        profile[kProfileMappedFlushDone] = static_cast<int64_t>(NowNs());

        *output.hcommCount = unionMissCount;
        *output.unionHitCount = unionHitCount;
        for (int32_t index = 0; index < unionHitCount; ++index) {
            scratch.hitOrdinalBySlot[static_cast<size_t>(
                hitSlots[index])] = kUnvisited;
        }
        for (int32_t index = 0; index < unionMissCount; ++index) {
            scratch.hitOrdinalBySlot[static_cast<size_t>(
                scratch.commitJournal[index].destination)] = kUnvisited;
        }
        profile[kProfileUnionMetadataDone] =
            static_cast<int64_t>(NowNs());
    }

    void ProcessRequest(
        const int32_t* topk, int32_t* state,
        StateAux& aux, const RequestOutput& output,
        WorkerScratch& scratch, int64_t* profile)
    {
        if (lookupAlgorithm_ == kLookupSlotScalar) {
            ProcessRequestImpl<kLookupSlotScalar, false>(
                topk, state, aux, output, scratch, profile);
        } else if (lookupAlgorithm_ == kLookupSlotNeon) {
            ProcessRequestImpl<kLookupSlotNeon, false>(
                topk, state, aux, output, scratch, profile);
        } else if (lookupAlgorithm_ == kLookupSortMerge) {
            ProcessRequestImpl<kLookupSortMerge, false>(
                topk, state, aux, output, scratch, profile);
        } else if (lookupAlgorithm_ == kLookupSortedMergeNeon) {
            ProcessRequestImpl<kLookupSortedMergeNeon, false>(
                topk, state, aux, output, scratch, profile);
        } else if (lookupPrefetchDistance_ == 0) {
            ProcessRequestImpl<kLookupDense, false>(
                topk, state, aux, output, scratch, profile);
        } else {
            ProcessRequestImpl<kLookupDense, true>(
                topk, state, aux, output, scratch, profile);
        }
    }

    inline void PrefetchStateEntry(
        int32_t* state, const CommitEntry& entry) const
    {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(state + entry.source, 1, 1);
        if (entry.victim >= 0) {
            __builtin_prefetch(state + entry.victim, 1, 1);
        }
#else
        (void)state;
        (void)entry;
#endif
    }

    void CommitState(int32_t* state, const WorkerScratch& scratch)
    {
        const int32_t count = scratch.unionMissCount;
        const int32_t prefetch = static_cast<int32_t>(
            std::min<int64_t>(commitPrefetchDistance_, count));
        for (int32_t index = 0; index < prefetch; ++index) {
            PrefetchStateEntry(state, scratch.commitJournal[index]);
        }
        for (int32_t index = 0; index < count; ++index) {
            const int32_t future = index + prefetch;
            if (prefetch > 0 && future < count) {
                PrefetchStateEntry(state, scratch.commitJournal[future]);
            }
            const CommitEntry& entry = scratch.commitJournal[index];
            if (entry.victim >= 0) {
                state[entry.victim] = -1;
            }
            state[entry.source] = entry.destination;
        }
    }

    void DiscardState(int32_t* state, const WorkerScratch& scratch)
    {
        for (int32_t index = 0; index < scratch.unionMissCount; ++index) {
            state[scratch.commitJournal[index].source] = -1;
        }
    }

    void ProfileStateUpdate(int32_t* state, const WorkerScratch& scratch,
        bool discard, int64_t* profile)
    {
        profile[kProfileStateCommitStart] = static_cast<int64_t>(NowNs());
        profile[kProfileCommitThreadCpuStart] =
            static_cast<int64_t>(ThreadCpuNowNs());
        if (discard) {
            DiscardState(state, scratch);
        } else {
            CommitState(state, scratch);
        }
        profile[kProfileCommitThreadCpuDone] =
            static_cast<int64_t>(ThreadCpuNowNs());
        profile[kProfileStateCommitDone] = static_cast<int64_t>(NowNs());
    }

    void PublishRequest(int64_t generation, int64_t request)
    {
        const int64_t group = request / kIoUbatch;
        std::atomic<uint32_t>& completed =
            groupCompleted_[generation * kIoGroups + group].value;
        if (completed.fetch_add(1, std::memory_order_acq_rel) + 1 ==
            GroupWorkerCount(group)) {
            groupReadyProfile_.data_ptr<int64_t>()[
                generation * kIoGroups + group] =
                    static_cast<int64_t>(NowNs());
            __atomic_store_n(
                readyFlags_.data_ptr<int32_t>() +
                    generation * kIoGroups + group,
                1, __ATOMIC_RELEASE);
        }
    }

    void PublishGraph(int64_t step, int64_t layer, int64_t group,
        uint64_t generation)
    {
        const int64_t index =
            (step * layers_ + layer) * kIoGroups + group;
        if (groupCompleted_[index].value.fetch_add(
                1, std::memory_order_acq_rel) + 1 ==
            GroupWorkerCount(group)) {
            groupReadyProfile_.data_ptr<int64_t>()[index] =
                static_cast<int64_t>(NowNs());
            const int64_t plane = (step & 1) * layers_ + layer;
            uint64_t* ready = reinterpret_cast<uint64_t*>(
                readyFlags_.data_ptr<int64_t>()) +
                plane * kIoGroups + group;
            __atomic_store_n(ready, generation, __ATOMIC_RELEASE);
        }
    }

    void JoinWorkers()
    {
        if (joined_) {
            return;
        }
        for (std::thread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        joined_ = true;
    }

    const int64_t activeWorkers_;
    const int64_t firstCpu_;
    const int64_t cpuStride_;
    const int64_t stateCommitMode_;
    const int64_t commitPrefetchDistance_;
    const int64_t lookupPrefetchDistance_;
    const int64_t lookupAlgorithm_;
    const int64_t abMode_;
    MstxApi mstx_;
    mutable std::mutex mutex_;
    bool registered_{false};
    bool started_{false};
    bool joined_{false};
    bool graphMode_{false};
    int64_t generations_{0};
    int64_t layers_{0};
    int64_t totalSteps_{0};
    int64_t sourceCapacity_{0};
    int64_t attentionWidth_{0};

    std::vector<std::thread> workers_;
    std::atomic<int64_t> readyWorkers_{0};
    std::atomic<int64_t> finishedWorkers_{0};
    std::atomic<bool> stopRequested_{false};
    std::unique_ptr<GroupCompletion[]> groupCompleted_;
    std::vector<StateAux> stateAux_;
    std::vector<WorkerScratch> scratches_;
    std::vector<std::unique_ptr<LocalRequestOutput>> localOutputs_;
    std::vector<int32_t> cacheBudgets_;
    std::vector<int32_t> candidateLengths_;

    at::Tensor topkRing_;
    at::Tensor initialStates_;
    at::Tensor sourceIds_;
    at::Tensor attentionSlots_;
    at::Tensor queryMissCounts_;
    at::Tensor hcommSources_;
    at::Tensor hcommDestinations_;
    at::Tensor hcommCounts_;
    at::Tensor evictedSourceIds_;
    at::Tensor unionMissMasks_;
    at::Tensor unionHitSourceIds_;
    at::Tensor unionHitSlots_;
    at::Tensor unionHitRefCounts_;
    at::Tensor unionHitMasks_;
    at::Tensor unionHitCounts_;
    at::Tensor readyFlags_;
    at::Tensor generationValues_;
    at::Tensor requestProfile_;
    at::Tensor groupReadyProfile_;
};

}  // namespace

void RegisterCpuDuImplicitDba(pybind11::module& module)
{
    py::class_<SwappedCpuDuImplicitDbaRuntime>(
        module, "SwappedCpuDuImplicitDbaRuntime")
        .def(py::init<int64_t, int64_t, int64_t, bool, int64_t, int64_t,
                int64_t, int64_t, int64_t>(),
            py::arg("first_cpu") = -1,
            py::arg("state_commit_mode") = kStateCommitBeforePublish,
            py::arg("commit_prefetch_distance") =
                kDefaultCommitPrefetchDistance,
            py::arg("enable_mstx") = false,
            py::arg("ab_mode") = kAbFull,
            py::arg("active_workers") = kBatch,
            py::arg("lookup_prefetch_distance") = 0,
            py::arg("cpu_stride") = 1,
            py::arg("lookup_algorithm") = kLookupDense)
        .def("register_pipeline",
            &SwappedCpuDuImplicitDbaRuntime::RegisterPipeline,
            py::arg("topk_ring"), py::arg("initial_states"),
            py::arg("cache_budgets"), py::arg("candidate_lengths"),
            py::arg("source_ids"), py::arg("attention_slots"),
            py::arg("query_miss_counts"),
            py::arg("hcomm_sources"), py::arg("hcomm_destinations"),
            py::arg("hcomm_counts"), py::arg("evicted_source_ids"),
            py::arg("union_miss_masks"),
            py::arg("union_hit_source_ids"), py::arg("union_hit_slots"),
            py::arg("union_hit_ref_counts"), py::arg("union_hit_masks"),
            py::arg("union_hit_counts"), py::arg("ready_flags"))
        .def("register_graph_pipeline",
            &SwappedCpuDuImplicitDbaRuntime::RegisterGraphPipeline,
            py::arg("topk_ring"), py::arg("initial_states"),
            py::arg("cache_budgets"), py::arg("candidate_lengths"),
            py::arg("source_ids"), py::arg("attention_slots"),
            py::arg("query_miss_counts"), py::arg("hcomm_sources"),
            py::arg("hcomm_destinations"), py::arg("hcomm_counts"),
            py::arg("evicted_source_ids"), py::arg("union_miss_masks"),
            py::arg("union_hit_source_ids"), py::arg("union_hit_slots"),
            py::arg("union_hit_ref_counts"), py::arg("union_hit_masks"),
            py::arg("union_hit_counts"), py::arg("generations"),
            py::arg("ready_generations"), py::arg("total_steps"))
        .def("start", &SwappedCpuDuImplicitDbaRuntime::Start)
        .def("wait_all", &SwappedCpuDuImplicitDbaRuntime::WaitAll)
        .def("cancel", &SwappedCpuDuImplicitDbaRuntime::Cancel)
        .def("wait_graph_ready",
            &SwappedCpuDuImplicitDbaRuntime::WaitGraphReady,
            py::arg("parity"), py::arg("layer"), py::arg("group"),
            py::arg("generation"), py::arg("timeout_ms") = 5000)
        .def("debug_graph_state",
            &SwappedCpuDuImplicitDbaRuntime::DebugGraphState)
        .def("profile_records",
            &SwappedCpuDuImplicitDbaRuntime::ProfileRecords)
        .def("build_config",
            &SwappedCpuDuImplicitDbaRuntime::BuildConfig)
        .def_property_readonly("generations",
            &SwappedCpuDuImplicitDbaRuntime::generations)
        .def_property_readonly("thread_count",
            &SwappedCpuDuImplicitDbaRuntime::thread_count)
        .def_property_readonly("io_ubatch_requests",
            &SwappedCpuDuImplicitDbaRuntime::io_ubatch_requests)
        .def_property_readonly("state_commit_mode",
            &SwappedCpuDuImplicitDbaRuntime::state_commit_mode)
        .def_property_readonly("ab_mode",
            &SwappedCpuDuImplicitDbaRuntime::ab_mode)
        .def_property_readonly("cpu_stride",
            &SwappedCpuDuImplicitDbaRuntime::cpu_stride)
        .def_property_readonly("commit_prefetch_distance",
            &SwappedCpuDuImplicitDbaRuntime::commit_prefetch_distance)
        .def_property_readonly("lookup_prefetch_distance",
            &SwappedCpuDuImplicitDbaRuntime::lookup_prefetch_distance)
        .def_property_readonly("lookup_algorithm",
            &SwappedCpuDuImplicitDbaRuntime::lookup_algorithm);
}

}  // namespace custom
