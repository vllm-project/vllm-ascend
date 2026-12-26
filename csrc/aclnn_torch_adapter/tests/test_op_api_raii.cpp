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

// Standalone host-compilable C++17 failure-injection & 32-slot OpCommand pool
// retention test for op_api_raii.h.
// Build & run on any Linux host without CANN or PyTorch:
//   g++ -std=c++17 -Wall -Wextra -Werror csrc/aclnn_torch_adapter/tests/test_op_api_raii.cpp -o /tmp/test_op_api_raii && /tmp/test_op_api_raii

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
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

#define TEST_CHECK(cond)                                                     \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "TEST_CHECK failed at %s:%d: %s\n", __FILE__,     \
                   __LINE__, #cond);                                         \
      std::abort();                                                          \
    }                                                                        \
  } while (false)

struct FakeDesc {
  int id;
};

struct FakeExecutor {
  int id;
};

// Mirrors official CANN aclDestroyAclOpExecutor signature (non-const pointer).
using DestroyExecutorFn = int (*)(FakeExecutor *);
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

// Models torch_npu's 32-slot OpCommandImpl pool where source pool slots retain
// custom_handler after Run() and after pre-enqueue exceptions until overwritten
// 32 calls later.
class MockOpCommandPool {
 public:
  static constexpr std::size_t kPoolSize = 32;

  struct Slot {
    std::string name;
    std::function<int()> custom_handler;
  };

  Slot &acquire() {
    Slot &slot = slots_[cursor_];
    cursor_ = (cursor_ + 1) % kPoolSize;
    return slot;
  }

  void enqueue_copy(const Slot &source_slot) {
    // Copy std::function from source pool slot into async queue without
    // clearing source_slot.custom_handler, matching torch_npu async dispatch.
    async_queue_.push_back(source_slot.custom_handler);
  }

  std::size_t queued_count() const noexcept { return async_queue_.size(); }

  void drain_all_expect_success() {
    while (!async_queue_.empty()) {
      auto task = std::move(async_queue_.front());
      async_queue_.pop_front();
      int rc = task();
      TEST_CHECK(rc == 0);
    }
  }

  int drain_all_counting_throws() {
    int throws = 0;
    while (!async_queue_.empty()) {
      auto task = std::move(async_queue_.front());
      async_queue_.pop_front();
      try {
        (void)task();
      } catch (const std::exception &) {
        ++throws;
      }
    }
    return throws;
  }

  void cancel_all() { async_queue_.clear(); }

 private:
  std::array<Slot, kPoolSize> slots_;
  std::size_t cursor_ = 0;
  std::deque<std::function<int()>> async_queue_;
};

enum class FailPoint {
  kNone,
  kMidConvert,
  kPrepare,
  kWorkspaceStatus,
  kWorkspaceOom,
  kOpCommandName,
  kOpCommandSetHandler,
  kOpCommandRunPreEnqueue,
  kExecuteFail,
};

template <typename Tuple, std::size_t... I>
void ReleaseTupleImpl(Tuple &t, Tracker &tr, std::index_sequence<I...>) {
  auto rel = [&tr](auto &v) {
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
void ReleaseTuple(Tuple &t, Tracker &tr) {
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

void RunSimulatedExec(FailPoint fp, Tracker &tr, MockOpCommandPool &pool,
                      bool async_mode,
                      std::vector<std::weak_ptr<void>> *slot_observers = nullptr,
                      std::vector<std::function<bool()>> *owner_probes = nullptr) {
  g_active_tracker = &tr;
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

  // Simulate GetWorkspaceSize producing executor.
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

  auto task_owner = vllm_ascend::op_api_detail::MakeExecTaskResourceOwner(
      converted_params, executor, std::move(ws),
      [&tr](auto &p) noexcept { ReleaseTuple(p, tr); },
      [destroy_fn](FakeExecutor *e) noexcept { destroy_fn(e); },
      [&tr]() noexcept { ++tr.huge_mem_release; });

  executor_guard.dismiss();
  params_guard.dismiss();
  huge_mem_release_guard.dismiss();

  auto task_slot =
      vllm_ascend::op_api_detail::MakeTaskOwnerSlot(std::move(task_owner));
  if (slot_observers != nullptr) {
    slot_observers->emplace_back(task_slot);
  }
  if (owner_probes != nullptr) {
    using SlotT = decltype(task_slot)::element_type;
    std::weak_ptr<SlotT> weak_slot(task_slot);
    owner_probes->emplace_back([weak_slot]() -> bool {
      if (auto locked = weak_slot.lock()) {
        return locked->has_owner();
      }
      return false;
    });
  }

  auto pre_enqueue_abort_guard =
      vllm_ascend::op_api_detail::MakePreEnqueueAbortGuard(task_slot);

  auto acl_call = vllm_ascend::op_api_detail::MakeMoveOnCopyTask(
      std::move(task_slot),
      [fp, &tr](auto &owner) -> int {
        // Verify stream-safe workspace ordering: workspace must still be alive
        // while the CANN execute API launches on the stream, and freed only
        // after execute returns inside release_post_exec().
        TEST_CHECK(owner.workspace.alive);
        ++tr.ws_alive_during_exec;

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

  static_assert(std::is_copy_constructible_v<decltype(acl_call)>,
                "MoveOnCopyTask must be copy-constructible for std::function");
  static_assert(
      std::is_nothrow_copy_constructible_v<decltype(acl_call)>,
      "MoveOnCopyTask copy ctor must be noexcept for exception-safe handoff");

  // Simulate pooled OpCommandImpl (source slot is NOT cleared after Run/throw).
  MockOpCommandPool::Slot &pool_slot = pool.acquire();
  if (fp == FailPoint::kOpCommandName) {
    throw std::runtime_error("injected OpCommand::Name failure");
  }
  pool_slot.name = "aclnnGroupedMatmulSwigluQuantWeightNzV2";

  if (fp == FailPoint::kOpCommandSetHandler) {
    throw std::runtime_error("injected OpCommand::SetCustomHandler failure");
  }
  // Pass by value into std::function, mirroring OpCommand::SetCustomHandler.
  std::function<int()> handler_arg(std::move(acl_call));
  pool_slot.custom_handler = handler_arg;

  if (fp == FailPoint::kOpCommandRunPreEnqueue) {
    throw std::runtime_error("injected OpCommand::Run pre-enqueue failure");
  }

  if (!async_mode) {
    // Sync Run(): invokes pool_slot.custom_handler directly; pool slot retains
    // the std::function object after Run() returns or throws.
    pool_slot.custom_handler();
  } else {
    // Async Run(): copies pool_slot.custom_handler into async queue; source
    // pool slot retains its std::function object until overwritten 32 ops later.
    pool.enqueue_copy(pool_slot);
  }
  pre_enqueue_abort_guard.dismiss();
}

void ExpectSingleThrow(FailPoint fp, int expected_desc_created,
                       int expected_exec_created, int expected_consumed,
                       int expected_destroyed) {
  Tracker tr;
  MockOpCommandPool pool;
  std::vector<std::weak_ptr<void>> slot_observers;
  std::vector<std::function<bool()>> owner_probes;
  bool threw = false;
  try {
    RunSimulatedExec(fp, tr, pool, /*async_mode=*/false, &slot_observers,
                     &owner_probes);
  } catch (const std::exception &) {
    threw = true;
  }
  TEST_CHECK(threw);
  TEST_CHECK(tr.desc_created == expected_desc_created);
  TEST_CHECK(tr.exec_created == expected_exec_created);
  tr.assert_clean(/*expected_ops=*/1, expected_consumed, expected_destroyed);
  for (const auto &probe : owner_probes) {
    TEST_CHECK(!probe());
  }
  if (fp == FailPoint::kExecuteFail || fp == FailPoint::kOpCommandName ||
      fp == FailPoint::kOpCommandSetHandler) {
    for (const auto &obs : slot_observers) {
      TEST_CHECK(obs.expired());
    }
  }
}

void TestSyncPool32(bool inject_exec_fail) {
  constexpr int kOps = 32;
  Tracker tr;
  MockOpCommandPool pool;
  std::vector<std::weak_ptr<void>> slot_observers;
  std::vector<std::function<bool()>> owner_probes;

  int throws = 0;
  for (int i = 0; i < kOps; ++i) {
    try {
      RunSimulatedExec(inject_exec_fail ? FailPoint::kExecuteFail
                                        : FailPoint::kNone,
                       tr, pool, /*async_mode=*/false, &slot_observers,
                       &owner_probes);
    } catch (const std::exception &) {
      ++throws;
    }
  }

  TEST_CHECK(throws == (inject_exec_fail ? kOps : 0));
  TEST_CHECK(tr.desc_created == kOps * 4);
  TEST_CHECK(tr.exec_created == kOps);
  TEST_CHECK(tr.ws_allocated == kOps);
  TEST_CHECK(tr.ws_alive_during_exec == kOps);
  tr.assert_clean(kOps, /*expected_consumed=*/kOps, /*expected_destroyed=*/0);

  // Pool is still alive with all 32 slots intact: assert 0/32 retention.
  for (const auto &obs : slot_observers) {
    TEST_CHECK(obs.expired());
  }
  for (const auto &probe : owner_probes) {
    TEST_CHECK(!probe());
  }
}

enum class AsyncOutcome {
  kSuccess,
  kError,
  kCancel,
};

void TestAsyncPool(int num_ops, AsyncOutcome outcome) {
  Tracker tr;
  MockOpCommandPool pool;
  std::vector<std::weak_ptr<void>> slot_observers;
  std::vector<std::function<bool()>> owner_probes;

  const FailPoint fp = (outcome == AsyncOutcome::kError)
                           ? FailPoint::kExecuteFail
                           : FailPoint::kNone;

  for (int i = 0; i < num_ops; ++i) {
    RunSimulatedExec(fp, tr, pool, /*async_mode=*/true, &slot_observers,
                     &owner_probes);
  }

  TEST_CHECK(static_cast<int>(pool.queued_count()) == num_ops);
  TEST_CHECK(tr.huge_mem_init == num_ops);
  TEST_CHECK(tr.huge_mem_uninit == num_ops);
  // Before draining/cancelling: ONLY the async queue holds each slot (refcount
  // == 1), proving source pool slots already released ownership on enqueue.
  for (const auto &obs : slot_observers) {
    TEST_CHECK(obs.use_count() == 1);
  }

  if (outcome == AsyncOutcome::kSuccess) {
    pool.drain_all_expect_success();
    TEST_CHECK(tr.ws_alive_during_exec == num_ops);
    tr.assert_clean(num_ops, /*expected_consumed=*/num_ops,
                    /*expected_destroyed=*/0);
  } else if (outcome == AsyncOutcome::kError) {
    int throws = pool.drain_all_counting_throws();
    TEST_CHECK(throws == num_ops);
    TEST_CHECK(tr.ws_alive_during_exec == num_ops);
    tr.assert_clean(num_ops, /*expected_consumed=*/num_ops,
                    /*expected_destroyed=*/0);
  } else {
    pool.cancel_all();
    TEST_CHECK(tr.ws_alive_during_exec == 0);
    tr.assert_clean(num_ops, /*expected_consumed=*/0,
                    /*expected_destroyed=*/num_ops);
  }

  // Pool is STILL alive with all 32 source slots intact: assert 0 retention.
  for (const auto &obs : slot_observers) {
    TEST_CHECK(obs.expired());
  }
  for (const auto &probe : owner_probes) {
    TEST_CHECK(!probe());
  }
}

void TestPreEnqueuePool32() {
  constexpr int kOps = 32;
  Tracker tr;
  MockOpCommandPool pool;
  std::vector<std::function<bool()>> owner_probes;

  int throws = 0;
  for (int i = 0; i < kOps; ++i) {
    try {
      RunSimulatedExec(FailPoint::kOpCommandRunPreEnqueue, tr, pool,
                       /*async_mode=*/true, nullptr, &owner_probes);
    } catch (const std::exception &) {
      ++throws;
    }
  }

  TEST_CHECK(throws == kOps);
  TEST_CHECK(pool.queued_count() == 0);
  TEST_CHECK(tr.ws_alive_during_exec == 0);
  TEST_CHECK(tr.ws_allocated == kOps);
  tr.assert_clean(kOps, /*expected_consumed=*/0,
                  /*expected_destroyed=*/kOps);
  for (const auto &probe : owner_probes) {
    TEST_CHECK(!probe());
  }
}

}  // namespace

int main() {
  // 1. Mid-ConvertTypes failure (2 created before 3rd throws)
  ExpectSingleThrow(FailPoint::kMidConvert, 2, 0, 0, 0);
  // 2. prepare_fn failure (all 4 descriptors created, 0 executor)
  ExpectSingleThrow(FailPoint::kPrepare, 4, 0, 0, 0);
  // 3. ws_fn non-zero status with non-null executor (executor destroyed == 1)
  ExpectSingleThrow(FailPoint::kWorkspaceStatus, 4, 1, 0, 1);
  // 4. Workspace OOM after ws_fn succeeded (executor destroyed == 1)
  ExpectSingleThrow(FailPoint::kWorkspaceOom, 4, 1, 0, 1);
  // 5. Pre-enqueue throws at OpCommand::Name, SetCustomHandler, and Run
  ExpectSingleThrow(FailPoint::kOpCommandName, 4, 1, 0, 1);
  ExpectSingleThrow(FailPoint::kOpCommandSetHandler, 4, 1, 0, 1);
  ExpectSingleThrow(FailPoint::kOpCommandRunPreEnqueue, 4, 1, 0, 1);
  // 6. Execute API returns non-zero (executor consumed, destroyed == 0)
  ExpectSingleThrow(FailPoint::kExecuteFail, 4, 1, 1, 0);

  // 7. 32-slot pool: pre-enqueue throws across all 32 pool slots
  TestPreEnqueuePool32();

  // 8. 32-slot pool: sync execution success & sync execution throw (0/32 retention)
  TestSyncPool32(/*inject_exec_fail=*/false);
  TestSyncPool32(/*inject_exec_fail=*/true);

  // 9. 32-slot pool: async queue success, error, cancellation (0/32 retention)
  TestAsyncPool(32, AsyncOutcome::kSuccess);
  TestAsyncPool(32, AsyncOutcome::kError);
  TestAsyncPool(32, AsyncOutcome::kCancel);

  // 10. 40 ops (> 32 slots) async wraparound verifying pool slot overwrite safety
  TestAsyncPool(40, AsyncOutcome::kSuccess);
  TestAsyncPool(40, AsyncOutcome::kError);
  TestAsyncPool(40, AsyncOutcome::kCancel);

  // 11. Candidate dlopen handle RAII: rejected candidates close, accepted stays resident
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
      "test_op_api_raii: ALL FAILURE-INJECTION & 32-SLOT POOL TESTS PASSED\n");
  return 0;
}
