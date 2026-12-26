/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Standalone host-compilable C++17 verification harness for op_api_raii.h and
// OpCommand::RunOpApiV2 / EXECUTE_OPAPI_V2 + pre-resolved cleanup symbols.
// Build & run on any host without CANN or PyTorch:
//   zig c++ -std=c++17 -Wall -Wextra -Werror csrc/aclnn_torch_adapter/tests/test_op_api_raii.cpp -o /tmp/test_op_api_raii && /tmp/test_op_api_raii

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "../op_api_raii.h"

namespace {

std::atomic<bool> g_fail_alloc{false};
std::atomic<int> g_alloc_count{0};

}  // namespace

void *operator new(std::size_t size) {
  g_alloc_count.fetch_add(1, std::memory_order_relaxed);
  if (g_fail_alloc.load(std::memory_order_relaxed)) {
    throw std::bad_alloc();
  }
  void *p = std::malloc(size == 0 ? 1 : size);
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

namespace {

#define TEST_CHECK(cond)                                                     \
  do {                                                                       \
    if (!(cond)) {                                                           \
      g_fail_alloc.store(false, std::memory_order_relaxed);                  \
      std::fprintf(stderr, "TEST_CHECK failed at %s:%d: %s\n", __FILE__,     \
                   __LINE__, #cond);                                         \
      std::abort();                                                          \
    }                                                                        \
  } while (false)

struct ScopedFailAlloc {
  bool prev;
  explicit ScopedFailAlloc(bool enable) noexcept
      : prev(g_fail_alloc.exchange(enable, std::memory_order_relaxed)) {}
  ~ScopedFailAlloc() noexcept {
    g_fail_alloc.store(prev, std::memory_order_relaxed);
  }
};

struct FakeDesc {
  int id;
};

struct FakeExecutor {
  int id;
};

// Mirrors official CANN aclDestroyAclOpExecutor signature (non-const pointer).
using DestroyExecutorFn = int (*)(FakeExecutor *);
using DestroyDescFn = int (*)(const FakeDesc *);
static_assert(
    std::is_same_v<DestroyExecutorFn, int (*)(FakeExecutor *)>,
    "DestroyExecutorFn must accept non-const executor pointer");

struct Tracker {
  int huge_mem_init = 0;
  int huge_mem_release = 0;
  int huge_mem_uninit = 0;
  int desc_created = 0;
  int desc_released = 0;
  int exec_created = 0;
  int exec_destroyed = 0;
  int exec_consumed = 0;
  int ws_allocated = 0;
  int ws_freed = 0;
  int ws_alive_during_exec = 0;
  int consumer_runs = 0;

  void assert_clean(int expected_ops, int expected_consumed,
                    int expected_destroyed) const {
    TEST_CHECK(huge_mem_init == expected_ops);
    TEST_CHECK(huge_mem_release == expected_ops);
    TEST_CHECK(huge_mem_uninit == expected_ops);
    TEST_CHECK(desc_created == desc_released);
    TEST_CHECK(ws_allocated == ws_freed);
    TEST_CHECK(exec_consumed == expected_consumed);
    TEST_CHECK(exec_destroyed == expected_destroyed);
    TEST_CHECK(exec_created == exec_destroyed + exec_consumed);
  }
};

struct FakeWorkspace {
  Tracker *tracker = nullptr;
  int bytes = 0;
  bool alive = false;

  FakeWorkspace() = default;
  FakeWorkspace(Tracker *tr, int b) : tracker(tr), bytes(b), alive(b > 0) {
    if (alive && tracker != nullptr) {
      ++tracker->ws_allocated;
    }
  }
  FakeWorkspace(FakeWorkspace &&other) noexcept
      : tracker(other.tracker), bytes(other.bytes), alive(other.alive) {
    other.tracker = nullptr;
    other.bytes = 0;
    other.alive = false;
  }
  FakeWorkspace &operator=(FakeWorkspace &&other) noexcept {
    if (this != &other) {
      release();
      tracker = other.tracker;
      bytes = other.bytes;
      alive = other.alive;
      other.tracker = nullptr;
      other.bytes = 0;
      other.alive = false;
    }
    return *this;
  }
  ~FakeWorkspace() noexcept { release(); }

  FakeWorkspace(const FakeWorkspace &) = delete;
  FakeWorkspace &operator=(const FakeWorkspace &) = delete;

 private:
  void release() noexcept {
    if (alive && tracker != nullptr) {
      ++tracker->ws_freed;
    }
    tracker = nullptr;
    bytes = 0;
    alive = false;
  }
};

// Models locked torch_npu OpCommand::RunOpApiV2 / EXECUTE_OPAPI_V2 behavior:
//   - Does NOT touch any instance OpCommand pool (instance_pool_offset stays 0)
//   - Supports sync execution, copy-enqueue async, and move-only (zero-copy)
//     async queue (OpCommand.cpp:234-264 / OpParamMaker.cpp:708 / NPUDefine.cpp:48-56)
//   - Models ReleaseQueue on AND off, pre-enqueue throw, and post-enqueue
//     profiler std::bad_alloc throw.
class MockRunOpApiV2Runtime {
 public:
  bool async_mode = true;
  bool release_queue_enabled = true;
  bool move_only_enqueue = true;
  bool throw_pre_enqueue = false;
  bool throw_post_enqueue_profiler_oom = false;
  int instance_pool_offset = 0;

  // Simulates OpCommand::RunOpApiV2(_op_name_str, acl_call).
  void RunOpApiV2(const std::string &op_name,
                  std::function<int()> &acl_call) {
    (void)op_name;
    if (throw_pre_enqueue) {
      throw std::runtime_error("injected pre-enqueue / pre-sync failure");
    }

    if (!async_mode) {
      int rc = acl_call();
      TEST_CHECK(rc == 0);
      return;
    }

    if (move_only_enqueue) {
      // Zero-copy move from caller std::function into queue (EXECUTE_OPAPI_V2).
      async_queue_.push_back(std::move(acl_call));
    } else {
      // Copy-enqueue path.
      async_queue_.push_back(acl_call);
    }

    if (throw_post_enqueue_profiler_oom) {
      // Simulates post-enqueue profiler / record-function OOM after queue
      // already holds the task.
      throw std::bad_alloc();
    }
  }

  std::size_t queued_count() const noexcept { return async_queue_.size(); }

  void drain_all_expect_success(bool pop_by_copy = false) {
    while (!async_queue_.empty()) {
      std::function<int()> task = pop_by_copy
                                      ? async_queue_.front()
                                      : std::move(async_queue_.front());
      async_queue_.pop_front();
      int rc = task();
      TEST_CHECK(rc == 0);
      if (release_queue_enabled) {
        // Simulates ReleaseQueue holding and then releasing the task copy.
        release_queue_.push_back(std::move(task));
        release_queue_.pop_front();
      }
    }
  }

  int drain_all_counting_throws(bool pop_by_copy = false) {
    int throws = 0;
    while (!async_queue_.empty()) {
      std::function<int()> task = pop_by_copy
                                      ? async_queue_.front()
                                      : std::move(async_queue_.front());
      async_queue_.pop_front();
      try {
        (void)task();
      } catch (const std::exception &) {
        ++throws;
      }
      if (release_queue_enabled) {
        release_queue_.push_back(std::move(task));
        release_queue_.pop_front();
      }
    }
    return throws;
  }

  void cancel_all() {
    if (release_queue_enabled) {
      while (!async_queue_.empty()) {
        release_queue_.push_back(std::move(async_queue_.front()));
        async_queue_.pop_front();
      }
      release_queue_.clear();
    } else {
      async_queue_.clear();
    }
  }

 private:
  std::deque<std::function<int()>> async_queue_;
  std::deque<std::function<int()>> release_queue_;
};

enum class FailPoint {
  kNone,
  kMidConvert,
  kPrepare,
  kWorkspaceStatus,
  kWorkspaceOom,
  kTaskSlotOom,
  kExecuteFail,
};

template <typename Tuple, std::size_t... I>
void ReleaseTupleImpl(Tuple &t, Tracker &tr, std::index_sequence<I...>) {
  auto rel = [&tr](auto &v) noexcept {
    if constexpr (std::is_same_v<std::decay_t<decltype(v)>, FakeDesc *>) {
      if (v != nullptr) {
        delete v;
        v = nullptr;
        ++tr.desc_released;
      }
    }
  };
  (rel(std::get<I>(t)), ...);
}

template <typename Tuple>
void ReleaseTuple(Tuple &t, Tracker &tr) noexcept {
  ReleaseTupleImpl(t, tr, std::make_index_sequence<std::tuple_size_v<Tuple>>{});
}

Tracker *g_active_tracker = nullptr;

int MockAclDestroyAclOpExecutor(FakeExecutor *executor) {
  if (executor != nullptr) {
    delete executor;
    if (g_active_tracker != nullptr) {
      ++g_active_tracker->exec_destroyed;
    }
  }
  return 0;
}

int MockAclDestroyTensor(const FakeDesc *desc) {
  if (desc != nullptr) {
    delete desc;
    if (g_active_tracker != nullptr) {
      ++g_active_tracker->desc_released;
    }
  }
  return 0;
}

void RunSimulatedExecV2(FailPoint fp, Tracker &tr,
                        MockRunOpApiV2Runtime &rt,
                        std::vector<std::weak_ptr<void>> *slot_observers = nullptr,
                        bool temp_copy_before_submit = false) {
  g_active_tracker = &tr;
  // Contract 1: pre-construct op-name string before acquiring any resources.
  std::string op_name_str("aclnnGroupedMatmulSwigluQuantWeightNzV2");

  ++tr.huge_mem_init;
  auto huge_mem_uninit_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
      [&tr]() noexcept { ++tr.huge_mem_uninit; });
  auto huge_mem_release_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
      [&tr]() noexcept { ++tr.huge_mem_release; });

  auto convert_one = [&tr, fp](int idx) -> FakeDesc * {
    if (fp == FailPoint::kMidConvert && idx == 2) {
      throw std::runtime_error("injected ConvertType failure");
    }
    ++tr.desc_created;
    return new FakeDesc{idx};
  };
  auto release_one = [&tr](FakeDesc *&p) noexcept {
    if (p != nullptr) {
      delete p;
      p = nullptr;
      ++tr.desc_released;
    }
  };

  using OwnedDesc =
      vllm_ascend::op_api_detail::OwnedConvertedArg<FakeDesc *,
                                                    decltype(release_one)>;
  auto convert_all = [&]() {
    std::tuple<OwnedDesc, OwnedDesc, OwnedDesc, OwnedDesc> owned{
        OwnedDesc(convert_one(0), release_one),
        OwnedDesc(convert_one(1), release_one),
        OwnedDesc(convert_one(2), release_one),
        OwnedDesc(convert_one(3), release_one)};
    return vllm_ascend::op_api_detail::ReleaseOwnedTupleImpl(
        owned, std::make_index_sequence<4>{});
  };

  auto converted_params = convert_all();
  auto params_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
      [&converted_params, &tr]() noexcept {
        ReleaseTuple(converted_params, tr);
      });

  DestroyExecutorFn destroy_fn = &MockAclDestroyAclOpExecutor;
  FakeExecutor *executor = nullptr;
  auto executor_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
      [&executor, destroy_fn]() noexcept {
        if (executor != nullptr) {
          FakeExecutor *e = executor;
          executor = nullptr;
          destroy_fn(e);
        }
      });

  if (fp == FailPoint::kPrepare) {
    throw std::runtime_error("injected prepare_fn failure");
  }

  executor = new FakeExecutor{42};
  ++tr.exec_created;
  if (fp == FailPoint::kWorkspaceStatus) {
    throw std::runtime_error("injected ws_fn non-zero status");
  }

  FakeWorkspace ws;
  if (fp == FailPoint::kWorkspaceOom) {
    throw std::bad_alloc();
  }
  ws = FakeWorkspace(&tr, 1024);

  auto task_owner =
      vllm_ascend::op_api_detail::MakeDeferredExecTaskResourceOwner(
          converted_params, executor, std::move(ws),
          [&tr](auto &p) noexcept { ReleaseTuple(p, tr); },
          [destroy_fn](FakeExecutor *e) noexcept { destroy_fn(e); },
          [&tr]() noexcept { ++tr.huge_mem_release; });

  if (fp == FailPoint::kTaskSlotOom) {
    // Inject OOM while allocating TaskOwnerSlot: deferred owner is still
    // unarmed so caller-side guards clean up executor/params/HugeMem ONCE
    // with zero double-free, and task_owner destroys workspace ONCE.
    ScopedFailAlloc fail_alloc(true);
    auto oom_slot = vllm_ascend::op_api_detail::MakeTaskOwnerSlot(
        std::move(task_owner), [](auto &) -> int { return 0; });
    (void)oom_slot;
  }

  auto task_slot = vllm_ascend::op_api_detail::MakeTaskOwnerSlot(
      std::move(task_owner),
      [fp, &tr](auto &owner) -> int {
        TEST_CHECK(owner.workspace.alive);
        ++tr.ws_alive_during_exec;
        ++tr.consumer_runs;

        owner.mark_executor_consumed();
        delete owner.executor;
        owner.executor = nullptr;
        ++tr.exec_consumed;

        if (fp == FailPoint::kExecuteFail) {
          owner.release_post_exec();
          TEST_CHECK(!owner.workspace.alive);
          throw std::runtime_error("injected execute non-zero status");
        }
        owner.release_post_exec();
        TEST_CHECK(!owner.workspace.alive);
        return 0;
      });

  if (slot_observers != nullptr) {
    slot_observers->emplace_back(task_slot);
  }

  // Contract 2 & 3: verify ExecTaskCallback layout/noexcept properties and
  // zero-allocation copy/move of ExecTaskCallback itself. std::function
  // construction/copy may allocate on libstdc++ (where SBO requires
  // std::is_trivially_copyable), so caller guards stay armed until acl_call
  // construction succeeds.
  auto cb = vllm_ascend::op_api_detail::MakeExecTaskCallback(task_slot);
  using CbType = decltype(cb);
  static_assert(sizeof(CbType) == sizeof(std::shared_ptr<void>),
                "ExecTaskCallback must be exactly sizeof(std::shared_ptr<void>)");
  static_assert(sizeof(void *) != 8 || sizeof(CbType) == 16,
                "ExecTaskCallback must be 16 bytes on 64-bit platforms");
  static_assert(std::is_nothrow_copy_constructible_v<CbType>,
                "ExecTaskCallback must be nothrow copy-constructible");
  static_assert(std::is_nothrow_move_constructible_v<CbType>,
                "ExecTaskCallback must be nothrow move-constructible");

  {
    const int allocs_before_cb = g_alloc_count.load(std::memory_order_relaxed);
    ScopedFailAlloc forbid_cb_alloc(true);
    CbType cb_copy = cb;
    CbType cb_moved = std::move(cb_copy);
    (void)cb_moved;
    const int allocs_after_cb = g_alloc_count.load(std::memory_order_relaxed);
    TEST_CHECK(allocs_after_cb == allocs_before_cb);
  }

  std::function<int()> acl_call(std::move(cb));
  if (temp_copy_before_submit) {
    std::function<int()> discarded = acl_call;
    (void)discarded;
  }

  task_slot->arm();
  executor_guard.dismiss();
  params_guard.dismiss();
  huge_mem_release_guard.dismiss();
  task_slot.reset();

  rt.RunOpApiV2(op_name_str, acl_call);
  {
    const int allocs_before_clear =
        g_alloc_count.load(std::memory_order_relaxed);
    ScopedFailAlloc forbid_clear_alloc(true);
    acl_call = nullptr;
    const int allocs_after_clear =
        g_alloc_count.load(std::memory_order_relaxed);
    TEST_CHECK(allocs_after_clear == allocs_before_clear);
  }
}

void ExpectSingleThrow(FailPoint fp, int expected_desc_created,
                       int expected_exec_created, int expected_consumed,
                       int expected_destroyed) {
  Tracker tr;
  MockRunOpApiV2Runtime rt;
  rt.async_mode = false;
  std::vector<std::weak_ptr<void>> observers;
  bool threw = false;
  try {
    RunSimulatedExecV2(fp, tr, rt, &observers, /*temp_copy_before_submit=*/true);
  } catch (const std::exception &) {
    threw = true;
  }
  TEST_CHECK(threw);
  TEST_CHECK(tr.desc_created == expected_desc_created);
  TEST_CHECK(tr.exec_created == expected_exec_created);
  TEST_CHECK(rt.instance_pool_offset == 0);
  tr.assert_clean(/*expected_ops=*/1, expected_consumed, expected_destroyed);
  for (const auto &obs : observers) {
    TEST_CHECK(obs.expired());
  }
}

// Contract 4(a): ReleaseQueue ON and OFF, 32 tasks dropped/cancelled ->
// 0/32 source-slot retention and 0 leaks.
void TestContract4aCancelReleaseQueueMatrix(bool release_queue_on,
                                            bool move_only_enqueue) {
  constexpr int kOps = 32;
  Tracker tr;
  MockRunOpApiV2Runtime rt;
  rt.async_mode = true;
  rt.release_queue_enabled = release_queue_on;
  rt.move_only_enqueue = move_only_enqueue;
  std::vector<std::weak_ptr<void>> observers;

  for (int i = 0; i < kOps; ++i) {
    RunSimulatedExecV2(FailPoint::kNone, tr, rt, &observers, true);
  }

  TEST_CHECK(rt.queued_count() == kOps);
  TEST_CHECK(rt.instance_pool_offset == 0);
  // Queue holds sole ownership (refcount == 1) before cancel.
  for (const auto &obs : observers) {
    TEST_CHECK(obs.use_count() == 1);
  }

  rt.cancel_all();

  TEST_CHECK(rt.queued_count() == 0);
  TEST_CHECK(tr.ws_alive_during_exec == 0);
  tr.assert_clean(kOps, /*expected_consumed=*/0, /*expected_destroyed=*/kOps);
  for (const auto &obs : observers) {
    TEST_CHECK(obs.expired());
  }
}

// Dev-Sol move-only (zero-copy) RunOpApiV2 async queue path across consume
// (success), failure (error), and cancellation, asserting 0 copies, 0 leaks,
// and 0/32 retention.
struct ZeroCopyAuditCallback {
  static inline int copy_count = 0;
  std::shared_ptr<vllm_ascend::op_api_detail::TaskOwnerSlot<
      FakeExecutor, std::function<int(FakeExecutor &)>>>
      slot;

  explicit ZeroCopyAuditCallback(decltype(slot) s) noexcept
      : slot(std::move(s)) {}
  ZeroCopyAuditCallback(const ZeroCopyAuditCallback &other) noexcept
      : slot(other.slot) {
    ++copy_count;
  }
  ZeroCopyAuditCallback(ZeroCopyAuditCallback &&) noexcept = default;
  ZeroCopyAuditCallback &operator=(const ZeroCopyAuditCallback &other) noexcept {
    slot = other.slot;
    ++copy_count;
    return *this;
  }
  ZeroCopyAuditCallback &operator=(ZeroCopyAuditCallback &&) noexcept = default;
  ~ZeroCopyAuditCallback() noexcept = default;

  int operator()() const {
    if (!slot) {
      return vllm_ascend::op_api_detail::kMissingOwnerError;
    }
    return slot->invoke();
  }
};

static_assert(sizeof(ZeroCopyAuditCallback) == sizeof(std::shared_ptr<void>),
              "ZeroCopyAuditCallback must hit std::function SBO");
static_assert(std::is_nothrow_move_constructible_v<ZeroCopyAuditCallback>,
              "ZeroCopyAuditCallback move ctor must be noexcept");

enum class AsyncOutcome {
  kSuccess,
  kError,
  kCancel,
};

void TestMoveOnlyZeroCopyRunOpApiV2(AsyncOutcome outcome) {
  constexpr int kOps = 32;
  ZeroCopyAuditCallback::copy_count = 0;

  // 1) Prove zero reliance on copy construction (models libstdc++'s zero-copy
  //    std::function move in EXECUTE_OPAPI_V2): move-enqueue + move-pop across
  //    all 32 tasks performs literally 0 copy-ctor calls.
  {
    std::deque<ZeroCopyAuditCallback> move_only_queue;
    int ran = 0;
    std::vector<std::weak_ptr<void>> obs;
    for (int i = 0; i < kOps; ++i) {
      auto slot = vllm_ascend::op_api_detail::MakeTaskOwnerSlot(
          std::make_unique<FakeExecutor>(FakeExecutor{i}),
          std::function<int(FakeExecutor &)>(
              [&ran, outcome](FakeExecutor &) -> int {
                ++ran;
                if (outcome == AsyncOutcome::kError) {
                  throw std::runtime_error("injected move-only exec error");
                }
                return 0;
              }));
      obs.emplace_back(slot);
      ZeroCopyAuditCallback cb(std::move(slot));
      move_only_queue.push_back(std::move(cb));
    }
    TEST_CHECK(ZeroCopyAuditCallback::copy_count == 0);
    for (const auto &w : obs) {
      TEST_CHECK(w.use_count() == 1);
    }
    if (outcome == AsyncOutcome::kSuccess) {
      while (!move_only_queue.empty()) {
        auto task = std::move(move_only_queue.front());
        move_only_queue.pop_front();
        TEST_CHECK(task() == 0);
      }
      TEST_CHECK(ran == kOps);
    } else if (outcome == AsyncOutcome::kError) {
      int throws = 0;
      while (!move_only_queue.empty()) {
        auto task = std::move(move_only_queue.front());
        move_only_queue.pop_front();
        try {
          (void)task();
        } catch (const std::exception &) {
          ++throws;
        }
      }
      TEST_CHECK(throws == kOps);
      TEST_CHECK(ran == kOps);
    } else {
      move_only_queue.clear();
      TEST_CHECK(ran == 0);
    }
    TEST_CHECK(ZeroCopyAuditCallback::copy_count == 0);
    for (const auto &w : obs) {
      TEST_CHECK(w.expired());
    }
  }

  // 2) Verify full ExecTaskResourceOwner + ExecTaskCallback lifecycle via
  //    std::function move-enqueue RunOpApiV2 (0 heap allocs for std::function
  //    SBO, 0 leaks, 0/32 retention).
  {
    Tracker tr;
    MockRunOpApiV2Runtime rt;
    rt.async_mode = true;
    rt.move_only_enqueue = true;
    rt.release_queue_enabled = true;
    std::vector<std::weak_ptr<void>> observers;

    const FailPoint fp = (outcome == AsyncOutcome::kError)
                             ? FailPoint::kExecuteFail
                             : FailPoint::kNone;
    for (int i = 0; i < kOps; ++i) {
      RunSimulatedExecV2(fp, tr, rt, &observers,
                         /*temp_copy_before_submit=*/false);
    }
    TEST_CHECK(rt.queued_count() == kOps);
    TEST_CHECK(rt.instance_pool_offset == 0);
    for (const auto &obs : observers) {
      TEST_CHECK(obs.use_count() == 1);
    }
    if (outcome == AsyncOutcome::kSuccess) {
      rt.drain_all_expect_success(/*pop_by_copy=*/false);
      TEST_CHECK(tr.ws_alive_during_exec == kOps);
      tr.assert_clean(kOps, /*expected_consumed=*/kOps,
                      /*expected_destroyed=*/0);
    } else if (outcome == AsyncOutcome::kError) {
      int throws = rt.drain_all_counting_throws(/*pop_by_copy=*/false);
      TEST_CHECK(throws == kOps);
      TEST_CHECK(tr.ws_alive_during_exec == kOps);
      tr.assert_clean(kOps, /*expected_consumed=*/kOps,
                      /*expected_destroyed=*/0);
    } else {
      rt.cancel_all();
      TEST_CHECK(tr.ws_alive_during_exec == 0);
      tr.assert_clean(kOps, /*expected_consumed=*/0,
                      /*expected_destroyed=*/kOps);
    }
    for (const auto &obs : observers) {
      TEST_CHECK(obs.expired());
    }
  }
}

// Contract 4(b): Post-enqueue profiler throws std::bad_alloc after RunOpApiV2
// enqueued -> consumer still executes normally 1 time returning 0, with 0 leaks.
void TestContract4bPostEnqueueProfilerBadAlloc(bool move_only_enqueue) {
  Tracker tr;
  MockRunOpApiV2Runtime rt;
  rt.async_mode = true;
  rt.move_only_enqueue = move_only_enqueue;
  rt.release_queue_enabled = true;
  rt.throw_post_enqueue_profiler_oom = true;
  std::vector<std::weak_ptr<void>> observers;

  bool caught_bad_alloc = false;
  try {
    RunSimulatedExecV2(FailPoint::kNone, tr, rt, &observers, true);
  } catch (const std::bad_alloc &) {
    caught_bad_alloc = true;
  }
  TEST_CHECK(caught_bad_alloc);
  TEST_CHECK(rt.queued_count() == 1);
  TEST_CHECK(rt.instance_pool_offset == 0);
  // Caller unwound and released its reference; queue still owns task (ref == 1).
  TEST_CHECK(observers.size() == 1 && observers[0].use_count() == 1);
  TEST_CHECK(tr.huge_mem_uninit == 1);
  TEST_CHECK(tr.huge_mem_release == 0);
  TEST_CHECK(tr.exec_destroyed == 0);
  TEST_CHECK(tr.desc_released == 0);
  TEST_CHECK(tr.ws_freed == 0);

  // Consumer drains and executes normally 1 time returning 0.
  rt.drain_all_expect_success(/*pop_by_copy=*/false);
  TEST_CHECK(tr.consumer_runs == 1);
  TEST_CHECK(tr.ws_alive_during_exec == 1);
  tr.assert_clean(/*expected_ops=*/1, /*expected_consumed=*/1,
                  /*expected_destroyed=*/0);
  TEST_CHECK(observers[0].expired());
}

// Contract 4(c): 32 consecutive pre-enqueue / pre-sync throws -> all resources
// return to 0 and zero instance OpCommand pool offset growth.
void TestContract4cPreEnqueueThrows32(bool async_mode) {
  constexpr int kOps = 32;
  Tracker tr;
  MockRunOpApiV2Runtime rt;
  rt.async_mode = async_mode;
  rt.throw_pre_enqueue = true;
  std::vector<std::weak_ptr<void>> observers;

  int throws = 0;
  for (int i = 0; i < kOps; ++i) {
    try {
      RunSimulatedExecV2(FailPoint::kNone, tr, rt, &observers, true);
    } catch (const std::exception &) {
      ++throws;
    }
  }

  TEST_CHECK(throws == kOps);
  TEST_CHECK(rt.queued_count() == 0);
  TEST_CHECK(rt.instance_pool_offset == 0);
  TEST_CHECK(tr.ws_alive_during_exec == 0);
  tr.assert_clean(kOps, /*expected_consumed=*/0, /*expected_destroyed=*/kOps);
  for (const auto &obs : observers) {
    TEST_CHECK(obs.expired());
  }
}

// Contract 4(d): Non-empty custom vendor path first cold call under sustained
// std::bad_alloc -> zero std::terminate and zero leaks.
namespace cold_oom_sim {

struct MockCleanupSymbols {
  DestroyDescFn destroy_tensor = nullptr;
  DestroyExecutorFn destroy_executor = nullptr;
};

// Non-empty custom vendor path matching g_custom_lib_path in op_api_common.h.
const std::vector<std::string> &CustomVendorPaths() {
  static const std::vector<std::string> paths = {
      "/opt/custom_vendor_alpha/op_api/lib",
      "/opt/custom_vendor_beta/op_api/lib",
  };
  return paths;
}

// Models GetOpApiFuncAddr() concatenating std::string paths for custom vendors
// (which allocates on the heap and throws std::bad_alloc under sustained OOM!).
void *MockGetOpApiFuncAddr(const char *api_name) {
  for (const auto &it : CustomVendorPaths()) {
    std::string lib_path = it + "/libcust_opapi.so";
    (void)lib_path;
  }
  if (std::strcmp(api_name, "aclDestroyTensor") == 0) {
    return reinterpret_cast<void *>(&MockAclDestroyTensor);
  }
  if (std::strcmp(api_name, "aclDestroyAclOpExecutor") == 0) {
    return reinterpret_cast<void *>(&MockAclDestroyAclOpExecutor);
  }
  return nullptr;
}

// Models zero-heap-allocation dlsym(RTLD_DEFAULT, api_name).
void *MockZeroAllocDlsymDefault(const char *api_name) noexcept {
  if (std::strcmp(api_name, "aclDestroyTensor") == 0) {
    return reinterpret_cast<void *>(&MockAclDestroyTensor);
  }
  if (std::strcmp(api_name, "aclDestroyAclOpExecutor") == 0) {
    return reinterpret_cast<void *>(&MockAclDestroyAclOpExecutor);
  }
  return nullptr;
}

void *ResolveCleanupSymbolAddrNoexcept(const char *api_name) noexcept {
  void *addr = nullptr;
  try {
    addr = MockGetOpApiFuncAddr(api_name);
  } catch (...) {
    addr = nullptr;
  }
  if (addr == nullptr) {
    addr = MockZeroAllocDlsymDefault(api_name);
  }
  return addr;
}

const MockCleanupSymbols &ColdPreResolveUnderOom() noexcept {
  static const MockCleanupSymbols symbols = []() noexcept {
    MockCleanupSymbols s{};
    s.destroy_tensor = reinterpret_cast<DestroyDescFn>(
        ResolveCleanupSymbolAddrNoexcept("aclDestroyTensor"));
    s.destroy_executor = reinterpret_cast<DestroyExecutorFn>(
        ResolveCleanupSymbolAddrNoexcept("aclDestroyAclOpExecutor"));
    return s;
  }();
  return symbols;
}

void ReleaseDescNoexcept(FakeDesc *p) noexcept {
  if (p == nullptr) {
    return;
  }
  try {
    const auto &symbols = ColdPreResolveUnderOom();
    DestroyDescFn fn = symbols.destroy_tensor;
    if (fn == nullptr) {
      fn = reinterpret_cast<DestroyDescFn>(
          MockZeroAllocDlsymDefault("aclDestroyTensor"));
    }
    if (fn != nullptr) {
      fn(p);
    }
  } catch (...) {
  }
}

void DestroyExecutorNoexcept(FakeExecutor *e) noexcept {
  if (e == nullptr) {
    return;
  }
  try {
    const auto &symbols = ColdPreResolveUnderOom();
    DestroyExecutorFn fn = symbols.destroy_executor;
    if (fn == nullptr) {
      fn = reinterpret_cast<DestroyExecutorFn>(
          MockZeroAllocDlsymDefault("aclDestroyAclOpExecutor"));
    }
    if (fn != nullptr) {
      fn(e);
    }
  } catch (...) {
  }
}

}  // namespace cold_oom_sim

void TestContract4dColdCustomVendorUnderSustainedBadAlloc() {
  // Ensure custom vendor paths are initialized and non-empty BEFORE OOM begins.
  TEST_CHECK(!cold_oom_sim::CustomVendorPaths().empty());

  Tracker tr;
  g_active_tracker = &tr;

  // Allocate descriptors & executor before enabling sustained std::bad_alloc.
  FakeDesc *d0 = new FakeDesc{0};
  FakeDesc *d1 = new FakeDesc{1};
  FakeExecutor *exec = new FakeExecutor{99};
  tr.desc_created = 2;
  tr.exec_created = 1;

  bool caught_oom = false;
  try {
    // Enable sustained std::bad_alloc BEFORE the very first cold call to
    // ColdPreResolveUnderOom(), ReleaseDescNoexcept(), and
    // DestroyExecutorNoexcept()!
    ScopedFailAlloc fail_alloc(true);

    // Verify MockGetOpApiFuncAddr truly throws std::bad_alloc on the non-empty
    // custom vendor path under sustained OOM.
    bool vendor_threw = false;
    try {
      (void)cold_oom_sim::MockGetOpApiFuncAddr("aclDestroyTensor");
    } catch (const std::bad_alloc &) {
      vendor_threw = true;
    }
    TEST_CHECK(vendor_threw);

    // Arm noexcept RAII guards using the cold cleanup path under sustained OOM.
    auto d0_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
        [&d0]() noexcept { cold_oom_sim::ReleaseDescNoexcept(d0); });
    auto d1_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
        [&d1]() noexcept { cold_oom_sim::ReleaseDescNoexcept(d1); });
    auto exec_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
        [&exec]() noexcept { cold_oom_sim::DestroyExecutorNoexcept(exec); });
    (void)d0_guard;
    (void)d1_guard;
    (void)exec_guard;

    // Trigger unwind under sustained std::bad_alloc -> must NOT std::terminate!
    throw std::bad_alloc();
  } catch (const std::bad_alloc &) {
    caught_oom = true;
  }

  TEST_CHECK(caught_oom);
  TEST_CHECK(tr.desc_released == 2);
  TEST_CHECK(tr.exec_destroyed == 1);
}

// Copycheck regression + duplicate / moved-from invoke must return non-zero
// (never silent 0) and never double-free.
void TestCopyCheckAndDuplicateInvoke() {
  using namespace vllm_ascend::op_api_detail;
  struct SimpleOwner {
    int id;
  };
  int launches = 0;
  auto slot = MakeTaskOwnerSlot(
      std::make_unique<SimpleOwner>(SimpleOwner{42}),
      [&](SimpleOwner &owner) -> int {
        ++launches;
        return owner.id;
      });
  std::function<int()> pooled = MakeExecTaskCallback(std::move(slot));
  {
    std::function<int()> discarded = pooled;
    (void)discarded;
  }
  std::function<int()> queued = pooled;
  const int rc1 = queued();
  TEST_CHECK(rc1 == 42);
  TEST_CHECK(launches == 1);

  // Duplicate invocation on queued copy or original copy MUST return -1.
  TEST_CHECK(queued() == kMissingOwnerError);
  TEST_CHECK(pooled() == kMissingOwnerError);
  TEST_CHECK(launches == 1);

  // Moved-from ExecTaskCallback MUST also return -1.
  auto slot2 = MakeTaskOwnerSlot(
      std::make_unique<SimpleOwner>(SimpleOwner{7}),
      [](SimpleOwner &o) -> int { return o.id; });
  auto cb1 = MakeExecTaskCallback(std::move(slot2));
  auto cb2 = std::move(cb1);
  TEST_CHECK(cb1() == kMissingOwnerError);
  TEST_CHECK(cb2() == 7);
  TEST_CHECK(cb2() == kMissingOwnerError);
}

void TestSyncSuccessErrorAndRetry() {
  for (bool fail_exec : {false, true}) {
    Tracker tr;
    g_active_tracker = &tr;
    FakeDesc *d0 = new FakeDesc{0};
    tr.desc_created = 1;
    FakeExecutor *exec = new FakeExecutor{7};
    tr.exec_created = 1;
    {
      ++tr.huge_mem_init;
      auto uninit_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&tr]() noexcept { ++tr.huge_mem_uninit; });
      (void)uninit_guard;

      auto owner = vllm_ascend::op_api_detail::MakeExecTaskResourceOwner(
          std::make_tuple(d0), exec, FakeWorkspace(&tr, 512),
          [&tr](auto &p) noexcept { ReleaseTuple(p, tr); },
          [](FakeExecutor *e) noexcept { MockAclDestroyAclOpExecutor(e); },
          [&tr]() noexcept { ++tr.huge_mem_release; });

      auto slot = vllm_ascend::op_api_detail::MakeTaskOwnerSlot(
          std::move(owner),
          [fail_exec, &tr](auto &o) -> int {
            TEST_CHECK(o.workspace.alive);
            ++tr.ws_alive_during_exec;
            o.mark_executor_consumed();
            delete o.executor;
            o.executor = nullptr;
            ++tr.exec_consumed;
            o.release_post_exec();
            if (fail_exec) {
              throw std::runtime_error("sync exec error");
            }
            return 0;
          });

      std::function<int()> acl_call(
          vllm_ascend::op_api_detail::MakeExecTaskCallback(std::move(slot)));
      bool threw = false;
      try {
        int rc = acl_call();
        TEST_CHECK(rc == 0);
      } catch (const std::exception &) {
        threw = true;
      }
      TEST_CHECK(threw == fail_exec);

      // Sync retry / duplicate invoke: must return -1 and never double-free.
      const int retry_rc = acl_call();
      TEST_CHECK(retry_rc == vllm_ascend::op_api_detail::kMissingOwnerError);
      acl_call = nullptr;
    }
    TEST_CHECK(tr.ws_alive_during_exec == 1);
    tr.assert_clean(/*expected_ops=*/1, /*expected_consumed=*/1,
                    /*expected_destroyed=*/0);
  }
}

void TestCopyEnqueueAsyncSuccessAndError() {
  for (AsyncOutcome outcome : {AsyncOutcome::kSuccess, AsyncOutcome::kError}) {
    constexpr int kOps = 32;
    Tracker tr;
    MockRunOpApiV2Runtime rt;
    rt.async_mode = true;
    rt.move_only_enqueue = false;
    rt.release_queue_enabled = true;
    std::vector<std::weak_ptr<void>> observers;
    const FailPoint fp = (outcome == AsyncOutcome::kError)
                             ? FailPoint::kExecuteFail
                             : FailPoint::kNone;
    for (int i = 0; i < kOps; ++i) {
      RunSimulatedExecV2(fp, tr, rt, &observers, true);
    }
    for (const auto &obs : observers) {
      TEST_CHECK(obs.use_count() == 1);
    }
    if (outcome == AsyncOutcome::kSuccess) {
      rt.drain_all_expect_success(/*pop_by_copy=*/true);
    } else {
      TEST_CHECK(rt.drain_all_counting_throws(/*pop_by_copy=*/true) == kOps);
    }
    TEST_CHECK(tr.ws_alive_during_exec == kOps);
    tr.assert_clean(kOps, /*expected_consumed=*/kOps, /*expected_destroyed=*/0);
    for (const auto &obs : observers) {
      TEST_CHECK(obs.expired());
    }
  }
}

// Strictly asserts 0 heap allocations (portable across GCC 12.3.1 libstdc++ and
// Clang libc++) for:
//   (a) ExecTaskCallback copy/move itself
//   (b) PROC_FUNC std::move into pre-allocated RunOpApiV2 async queue slot
//   (c) discard / cancel / acl_call = nullptr
//   (d) all noexcept cleanup (owner/slot/guards/warm pre-resolved symbols)
void TestZeroAllocGuarantees() {
  constexpr std::size_t kOps = 32;
  Tracker tr;
  g_active_tracker = &tr;

  // Pre-allocate queue slots so container growth cannot allocate during move.
  std::array<std::function<int()>, kOps> preallocated_queue{};
  std::vector<std::weak_ptr<void>> observers;
  observers.reserve(kOps);

  // Warm the pre-resolved cleanup cache before measuring warm noexcept cleanup.
  (void)cold_oom_sim::ColdPreResolveUnderOom();

  for (std::size_t i = 0; i < kOps; ++i) {
    ++tr.huge_mem_init;
    FakeDesc *d0 = new FakeDesc{static_cast<int>(i)};
    FakeDesc *d1 = new FakeDesc{static_cast<int>(i + 100)};
    tr.desc_created += 2;
    FakeExecutor *exec = new FakeExecutor{static_cast<int>(i)};
    ++tr.exec_created;

    auto owner = vllm_ascend::op_api_detail::MakeExecTaskResourceOwner(
        std::make_tuple(d0, d1), exec, FakeWorkspace(&tr, 256),
        [](auto &p) noexcept {
          cold_oom_sim::ReleaseDescNoexcept(std::get<0>(p));
          cold_oom_sim::ReleaseDescNoexcept(std::get<1>(p));
        },
        [](FakeExecutor *e) noexcept {
          cold_oom_sim::DestroyExecutorNoexcept(e);
        },
        [&tr]() noexcept { ++tr.huge_mem_release; });

    auto slot = vllm_ascend::op_api_detail::MakeTaskOwnerSlot(
        std::move(owner), [](auto &) -> int { return 0; });
    observers.emplace_back(slot);

    auto cb = vllm_ascend::op_api_detail::MakeExecTaskCallback(std::move(slot));
    using CbType = decltype(cb);

    // (a) ExecTaskCallback copy/move itself: strictly 0 heap allocations.
    {
      const int before = g_alloc_count.load(std::memory_order_relaxed);
      ScopedFailAlloc forbid_alloc(true);
      CbType copy1(cb);
      CbType copy2 = copy1;
      CbType moved1(std::move(copy1));
      copy2 = std::move(moved1);
      (void)copy2;
      TEST_CHECK(g_alloc_count.load(std::memory_order_relaxed) == before);
    }

    // PROC_FUNC construction is allowed to allocate on libstdc++.
    std::function<int()> acl_call(std::move(cb));

    // (b) PROC_FUNC std::move into RunOpApiV2 async queue + (c) acl_call=nullptr:
    //     strictly 0 heap allocations.
    {
      const int before = g_alloc_count.load(std::memory_order_relaxed);
      ScopedFailAlloc forbid_alloc(true);
      preallocated_queue[i] = std::move(acl_call);
      acl_call = nullptr;
      ++tr.huge_mem_uninit;
      TEST_CHECK(g_alloc_count.load(std::memory_order_relaxed) == before);
    }
  }

  for (const auto &obs : observers) {
    TEST_CHECK(obs.use_count() == 1);
  }

  // (c) Cancel / discard all 32 queued tasks + (d) all noexcept cleanup:
  //     strictly 0 heap allocations under sustained std::bad_alloc.
  {
    const int before = g_alloc_count.load(std::memory_order_relaxed);
    ScopedFailAlloc forbid_alloc(true);
    for (std::size_t i = 0; i < kOps; ++i) {
      preallocated_queue[i] = nullptr;
    }
    TEST_CHECK(g_alloc_count.load(std::memory_order_relaxed) == before);
  }

  tr.assert_clean(static_cast<int>(kOps), /*expected_consumed=*/0,
                  /*expected_destroyed=*/static_cast<int>(kOps));
  for (const auto &obs : observers) {
    TEST_CHECK(obs.expired());
  }
}

// Wrapper exceeding std::function SBO on BOTH libstdc++ (16B) and libc++ (24B)
// so std::function construction and copy MUST call operator new on every STL.
template <typename InnerCb>
struct GuaranteedHeapFunctor {
  std::array<std::uint64_t, 8> pad{};
  InnerCb inner;

  explicit GuaranteedHeapFunctor(InnerCb cb) noexcept
      : inner(std::move(cb)) {}

  int operator()() const { return inner(); }
};

// Failure-injection: PROC_FUNC (std::function<int()>) construction throws
// std::bad_alloc BEFORE arm()/dismiss() -> 0 leaks, exact-once executor
// destroy, 0 std::terminate (verified in both Debug and -DNDEBUG).
void TestProcFuncConstructBadAllocBeforeDismiss() {
  // Subtest 1: guaranteed non-SBO functor so std::function ctor ALWAYS throws
  // std::bad_alloc on both libstdc++ and libc++.
  {
    Tracker tr;
    g_active_tracker = &tr;
    std::weak_ptr<void> obs;
    bool caught_bad_alloc = false;
    try {
      ++tr.huge_mem_init;
      auto huge_mem_uninit_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&tr]() noexcept { ++tr.huge_mem_uninit; });
      auto huge_mem_release_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&tr]() noexcept { ++tr.huge_mem_release; });

      FakeDesc *d0 = new FakeDesc{0};
      FakeDesc *d1 = new FakeDesc{1};
      tr.desc_created = 2;
      auto converted_params = std::make_tuple(d0, d1);
      auto params_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&converted_params, &tr]() noexcept {
            ReleaseTuple(converted_params, tr);
          });

      FakeExecutor *executor = new FakeExecutor{77};
      tr.exec_created = 1;
      auto executor_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&executor]() noexcept {
            if (executor != nullptr) {
              FakeExecutor *e = executor;
              executor = nullptr;
              MockAclDestroyAclOpExecutor(e);
            }
          });

      auto task_owner =
          vllm_ascend::op_api_detail::MakeDeferredExecTaskResourceOwner(
              converted_params, executor, FakeWorkspace(&tr, 1024),
              [&tr](auto &p) noexcept { ReleaseTuple(p, tr); },
              [](FakeExecutor *e) noexcept { MockAclDestroyAclOpExecutor(e); },
              [&tr]() noexcept { ++tr.huge_mem_release; });

      auto task_slot = vllm_ascend::op_api_detail::MakeTaskOwnerSlot(
          std::move(task_owner), [](auto &) -> int { return 0; });
      obs = task_slot;

      auto cb = vllm_ascend::op_api_detail::MakeExecTaskCallback(task_slot);
      GuaranteedHeapFunctor<decltype(cb)> heap_cb(std::move(cb));
      static_assert(sizeof(heap_cb) >= 64,
                    "Must exceed both libstdc++ and libc++ std::function SBO");

      // Inject std::bad_alloc during PROC_FUNC construction before dismiss().
      ScopedFailAlloc fail_alloc(true);
      std::function<int()> acl_call(std::move(heap_cb));
      (void)acl_call;

      // Must not be reached.
      task_slot->arm();
      executor_guard.dismiss();
      params_guard.dismiss();
      huge_mem_release_guard.dismiss();
      (void)huge_mem_uninit_guard;
    } catch (const std::bad_alloc &) {
      caught_bad_alloc = true;
    }

    TEST_CHECK(caught_bad_alloc);
    tr.assert_clean(/*expected_ops=*/1, /*expected_consumed=*/0,
                    /*expected_destroyed=*/1);
    TEST_CHECK(obs.expired());
  }

  // Subtest 2: exact ExecTaskCallback inside std::function<int()> under
  // ScopedFailAlloc(true) (throws std::bad_alloc on libstdc++; hits SBO with 0
  // allocs on libc++ -> both paths clean up with 0 leaks, exact-once destroy).
  {
    Tracker tr;
    g_active_tracker = &tr;
    std::weak_ptr<void> obs;
    bool threw_bad_alloc = false;
    try {
      ++tr.huge_mem_init;
      auto huge_mem_uninit_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&tr]() noexcept { ++tr.huge_mem_uninit; });
      auto huge_mem_release_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&tr]() noexcept { ++tr.huge_mem_release; });

      FakeDesc *d0 = new FakeDesc{0};
      tr.desc_created = 1;
      auto converted_params = std::make_tuple(d0);
      auto params_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&converted_params, &tr]() noexcept {
            ReleaseTuple(converted_params, tr);
          });

      FakeExecutor *executor = new FakeExecutor{78};
      tr.exec_created = 1;
      auto executor_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&executor]() noexcept {
            if (executor != nullptr) {
              FakeExecutor *e = executor;
              executor = nullptr;
              MockAclDestroyAclOpExecutor(e);
            }
          });

      auto task_owner =
          vllm_ascend::op_api_detail::MakeDeferredExecTaskResourceOwner(
              converted_params, executor, FakeWorkspace(&tr, 512),
              [&tr](auto &p) noexcept { ReleaseTuple(p, tr); },
              [](FakeExecutor *e) noexcept { MockAclDestroyAclOpExecutor(e); },
              [&tr]() noexcept { ++tr.huge_mem_release; });

      auto task_slot = vllm_ascend::op_api_detail::MakeTaskOwnerSlot(
          std::move(task_owner), [](auto &) -> int { return 0; });
      obs = task_slot;

      auto cb = vllm_ascend::op_api_detail::MakeExecTaskCallback(task_slot);
      ScopedFailAlloc fail_alloc(true);
      std::function<int()> acl_call(std::move(cb));

      // Reached only when STL stores ExecTaskCallback in SBO (e.g. libc++):
      // arm, dismiss, and drop cleanly under sustained std::bad_alloc.
      task_slot->arm();
      executor_guard.dismiss();
      params_guard.dismiss();
      huge_mem_release_guard.dismiss();
      task_slot.reset();
      acl_call = nullptr;
      (void)huge_mem_uninit_guard;
    } catch (const std::bad_alloc &) {
      threw_bad_alloc = true;
    }
    (void)threw_bad_alloc;
    tr.assert_clean(/*expected_ops=*/1, /*expected_consumed=*/0,
                    /*expected_destroyed=*/1);
    TEST_CHECK(obs.expired());
  }
}

// Failure-injection: std::function<int()> copy throws std::bad_alloc (both
// pre-enqueue sole-owner copy and post-enqueue secondary copy) -> 0 leaks,
// exact-once executor destroy / execution, 0 std::terminate.
void TestStdFunctionCopyBadAlloc() {
  // Subtest 1: sole-owner std::function copy throws std::bad_alloc (guaranteed
  // non-SBO on both libstdc++ and libc++).
  {
    Tracker tr;
    g_active_tracker = &tr;
    std::weak_ptr<void> obs;
    bool caught_bad_alloc = false;
    try {
      ++tr.huge_mem_init;
      auto uninit_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&tr]() noexcept { ++tr.huge_mem_uninit; });
      (void)uninit_guard;

      FakeDesc *d0 = new FakeDesc{0};
      FakeDesc *d1 = new FakeDesc{1};
      tr.desc_created = 2;
      FakeExecutor *exec = new FakeExecutor{88};
      tr.exec_created = 1;

      auto owner = vllm_ascend::op_api_detail::MakeExecTaskResourceOwner(
          std::make_tuple(d0, d1), exec, FakeWorkspace(&tr, 1024),
          [&tr](auto &p) noexcept { ReleaseTuple(p, tr); },
          [](FakeExecutor *e) noexcept { MockAclDestroyAclOpExecutor(e); },
          [&tr]() noexcept { ++tr.huge_mem_release; });

      auto slot = vllm_ascend::op_api_detail::MakeTaskOwnerSlot(
          std::move(owner), [](auto &) -> int { return 0; });
      obs = slot;
      auto cb = vllm_ascend::op_api_detail::MakeExecTaskCallback(
          std::move(slot));
      std::function<int()> acl_call(
          GuaranteedHeapFunctor<decltype(cb)>(std::move(cb)));

      // Copy throws std::bad_alloc; acl_call unwinds under sustained OOM.
      ScopedFailAlloc fail_alloc(true);
      std::function<int()> copy_fail = acl_call;
      (void)copy_fail;
    } catch (const std::bad_alloc &) {
      caught_bad_alloc = true;
    }

    TEST_CHECK(caught_bad_alloc);
    tr.assert_clean(/*expected_ops=*/1, /*expected_consumed=*/0,
                    /*expected_destroyed=*/1);
    TEST_CHECK(obs.expired());
  }

  // Subtest 2: secondary std::function copy throws std::bad_alloc after an
  // async queue already holds a valid copy -> queued consumer still runs once
  // returning 0, with 0 leaks and 0 std::terminate.
  {
    Tracker tr;
    g_active_tracker = &tr;
    std::weak_ptr<void> obs;
    std::function<int()> queued_copy;
    bool caught_bad_alloc = false;
    try {
      ++tr.huge_mem_init;
      auto uninit_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&tr]() noexcept { ++tr.huge_mem_uninit; });
      (void)uninit_guard;

      FakeDesc *d0 = new FakeDesc{0};
      tr.desc_created = 1;
      FakeExecutor *exec = new FakeExecutor{89};
      tr.exec_created = 1;

      auto owner = vllm_ascend::op_api_detail::MakeExecTaskResourceOwner(
          std::make_tuple(d0), exec, FakeWorkspace(&tr, 512),
          [&tr](auto &p) noexcept { ReleaseTuple(p, tr); },
          [](FakeExecutor *e) noexcept { MockAclDestroyAclOpExecutor(e); },
          [&tr]() noexcept { ++tr.huge_mem_release; });

      auto slot = vllm_ascend::op_api_detail::MakeTaskOwnerSlot(
          std::move(owner), [&tr](auto &o) -> int {
            TEST_CHECK(o.workspace.alive);
            ++tr.ws_alive_during_exec;
            ++tr.consumer_runs;
            o.mark_executor_consumed();
            delete o.executor;
            o.executor = nullptr;
            ++tr.exec_consumed;
            o.release_post_exec();
            return 0;
          });
      obs = slot;
      auto cb = vllm_ascend::op_api_detail::MakeExecTaskCallback(
          std::move(slot));
      std::function<int()> acl_call(
          GuaranteedHeapFunctor<decltype(cb)>(std::move(cb)));

      // First copy succeeds into queue; second copy throws std::bad_alloc.
      queued_copy = acl_call;
      ScopedFailAlloc fail_alloc(true);
      std::function<int()> second_copy_fail = acl_call;
      (void)second_copy_fail;
    } catch (const std::bad_alloc &) {
      caught_bad_alloc = true;
    }

    TEST_CHECK(caught_bad_alloc);
    TEST_CHECK(obs.use_count() == 1);
    TEST_CHECK(queued_copy() == 0);
    queued_copy = nullptr;
    TEST_CHECK(tr.consumer_runs == 1);
    TEST_CHECK(tr.ws_alive_during_exec == 1);
    tr.assert_clean(/*expected_ops=*/1, /*expected_consumed=*/1,
                    /*expected_destroyed=*/0);
    TEST_CHECK(obs.expired());
  }

  // Subtest 3: exact ExecTaskCallback inside std::function<int()> copy under
  // ScopedFailAlloc(true) (throws on libstdc++, zero-alloc SBO on libc++).
  {
    Tracker tr;
    g_active_tracker = &tr;
    std::weak_ptr<void> obs;
    try {
      ++tr.huge_mem_init;
      auto uninit_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&tr]() noexcept { ++tr.huge_mem_uninit; });
      (void)uninit_guard;

      FakeDesc *d0 = new FakeDesc{0};
      tr.desc_created = 1;
      FakeExecutor *exec = new FakeExecutor{90};
      tr.exec_created = 1;

      auto owner = vllm_ascend::op_api_detail::MakeExecTaskResourceOwner(
          std::make_tuple(d0), exec, FakeWorkspace(&tr, 256),
          [&tr](auto &p) noexcept { ReleaseTuple(p, tr); },
          [](FakeExecutor *e) noexcept { MockAclDestroyAclOpExecutor(e); },
          [&tr]() noexcept { ++tr.huge_mem_release; });

      auto slot = vllm_ascend::op_api_detail::MakeTaskOwnerSlot(
          std::move(owner), [](auto &) -> int { return 0; });
      obs = slot;
      std::function<int()> acl_call(
          vllm_ascend::op_api_detail::MakeExecTaskCallback(std::move(slot)));

      ScopedFailAlloc fail_alloc(true);
      std::function<int()> maybe_oom_copy = acl_call;
      maybe_oom_copy = nullptr;
      acl_call = nullptr;
    } catch (const std::bad_alloc &) {
    }
    tr.assert_clean(/*expected_ops=*/1, /*expected_consumed=*/0,
                    /*expected_destroyed=*/1);
    TEST_CHECK(obs.expired());
  }
}

}  // namespace

int main() {
  // 1. Pre-handoff failure points (mid-convert, prepare, ws status, ws OOM,
  //    TaskOwnerSlot OOM before dismiss, execute fail)
  ExpectSingleThrow(FailPoint::kMidConvert, 2, 0, 0, 0);
  ExpectSingleThrow(FailPoint::kPrepare, 4, 0, 0, 0);
  ExpectSingleThrow(FailPoint::kWorkspaceStatus, 4, 1, 0, 1);
  ExpectSingleThrow(FailPoint::kWorkspaceOom, 4, 1, 0, 1);
  ExpectSingleThrow(FailPoint::kTaskSlotOom, 4, 1, 0, 1);
  ExpectSingleThrow(FailPoint::kExecuteFail, 4, 1, 1, 0);

  // 2. Contract 4(a): ReleaseQueue ON and OFF, 32 tasks cancelled (both
  //    move-only and copy-enqueue) -> 0/32 retention and 0 leaks.
  TestContract4aCancelReleaseQueueMatrix(/*release_queue_on=*/true,
                                         /*move_only_enqueue=*/true);
  TestContract4aCancelReleaseQueueMatrix(/*release_queue_on=*/false,
                                         /*move_only_enqueue=*/true);
  TestContract4aCancelReleaseQueueMatrix(/*release_queue_on=*/true,
                                         /*move_only_enqueue=*/false);
  TestContract4aCancelReleaseQueueMatrix(/*release_queue_on=*/false,
                                         /*move_only_enqueue=*/false);

  // 3. Dev-Sol move-only (zero-copy) RunOpApiV2 path: success, error, cancel
  TestMoveOnlyZeroCopyRunOpApiV2(AsyncOutcome::kSuccess);
  TestMoveOnlyZeroCopyRunOpApiV2(AsyncOutcome::kError);
  TestMoveOnlyZeroCopyRunOpApiV2(AsyncOutcome::kCancel);

  // 4. Contract 4(b): Post-enqueue profiler throws std::bad_alloc -> consumer
  //    still executes 1 time returning 0, with 0 leaks.
  TestContract4bPostEnqueueProfilerBadAlloc(/*move_only_enqueue=*/true);
  TestContract4bPostEnqueueProfilerBadAlloc(/*move_only_enqueue=*/false);

  // 5. Contract 4(c): 32 consecutive pre-enqueue / pre-sync throws -> 0 leaks
  //    and 0 instance OpCommand pool offset growth.
  TestContract4cPreEnqueueThrows32(/*async_mode=*/true);
  TestContract4cPreEnqueueThrows32(/*async_mode=*/false);

  // 6. Contract 4(d): Non-empty custom vendor path first cold call under
  //    sustained std::bad_alloc -> 0 std::terminate and 0 leaks.
  TestContract4dColdCustomVendorUnderSustainedBadAlloc();

  // 7. Copycheck, sync success/error/retry, and copy-enqueue async tests
  TestCopyCheckAndDuplicateInvoke();
  TestSyncSuccessErrorAndRetry();
  TestCopyEnqueueAsyncSuccessAndError();

  // 8. Portable zero-allocation guarantees (a)-(d) + fallible PROC_FUNC
  //    construction/copy std::bad_alloc failure-injection tests
  TestZeroAllocGuarantees();
  TestProcFuncConstructBadAllocBeforeDismiss();
  TestStdFunctionCopyBadAlloc();

  // 9. Candidate dlopen handle RAII: rejected close, accepted stays resident
  {
    int closed = 0;
    auto close_handle = [&closed](void *h) noexcept {
      if (h != nullptr) {
        ++closed;
      }
    };
    int dummy = 0;
    void *resident = nullptr;
    {
      void *h = nullptr;
      auto guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&h, &close_handle]() noexcept { close_handle(h); });
      (void)guard;
    }
    TEST_CHECK(closed == 0);
    {
      void *h = &dummy;
      auto guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&h, &close_handle]() noexcept { close_handle(h); });
      (void)guard;
    }
    TEST_CHECK(closed == 1);
    {
      void *h = &dummy;
      auto guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&h, &close_handle]() noexcept { close_handle(h); });
      guard.dismiss();
      resident = h;
    }
    TEST_CHECK(resident == &dummy);
    TEST_CHECK(closed == 1);
  }

  std::printf(
      "test_op_api_raii: ALL SE CIRCUIT-BREAKER CONTRACTS (a)-(d), "
      "ZERO-COPY MOVE-ONLY RUNOPAPIV2 & FAILURE-INJECTION TESTS PASSED\n");
  return 0;
}
