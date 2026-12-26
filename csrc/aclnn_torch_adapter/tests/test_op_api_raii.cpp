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
// Build & run on any host without CANN or PyTorch:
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

  Slot &slot_at(std::size_t idx) { return slots_[idx % kPoolSize]; }

  void enqueue_copy(const Slot &source_slot,
                    bool make_temp_copy_before_enqueue = false) {
    if (make_temp_copy_before_enqueue) {
      // Models an intermediate temporary copy inside cmd.Run() destroyed
      // before enqueue completes.
      std::function<int()> discarded_in_run = source_slot.custom_handler;
      (void)discarded_in_run;
    }
    async_queue_.push_back(source_slot.custom_handler);
  }

  std::size_t queued_count() const noexcept { return async_queue_.size(); }

  void drain_all_expect_success(bool pop_by_copy = false) {
    while (!async_queue_.empty()) {
      std::function<int()> task = pop_by_copy ? async_queue_.front()
                                              : std::move(async_queue_.front());
      async_queue_.pop_front();
      int rc = task();
      TEST_CHECK(rc == 0);
    }
  }

  int drain_all_counting_throws(bool pop_by_copy = false) {
    int throws = 0;
    while (!async_queue_.empty()) {
      std::function<int()> task = pop_by_copy ? async_queue_.front()
                                              : std::move(async_queue_.front());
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

struct RunOptions {
  bool async_mode = false;
  bool temp_copy_before_run = false;
  bool temp_copy_inside_run = false;
  bool cancel_before_commit = false;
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

void RunSimulatedExec(
    FailPoint fp, Tracker &tr, MockOpCommandPool &pool, RunOptions opts,
    std::vector<std::function<bool()>> *owner_probes = nullptr,
    std::vector<std::function<int()>> *queued_count_probes = nullptr) {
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
  using SlotT = decltype(task_slot)::element_type;
  if (owner_probes != nullptr) {
    std::weak_ptr<SlotT> weak_slot(task_slot);
    owner_probes->emplace_back([weak_slot]() -> bool {
      if (auto locked = weak_slot.lock()) {
        return locked->has_owner();
      }
      return false;
    });
  }
  if (queued_count_probes != nullptr) {
    std::weak_ptr<SlotT> weak_slot(task_slot);
    queued_count_probes->emplace_back([weak_slot]() -> int {
      if (auto locked = weak_slot.lock()) {
        return locked->queued_copies();
      }
      return 0;
    });
  }

  auto pre_enqueue_abort_guard =
      vllm_ascend::op_api_detail::MakePreEnqueueAbortGuard(task_slot);

  auto acl_call = vllm_ascend::op_api_detail::MakeExecTaskCallback(
      task_slot,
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
                "ExecTaskCallback must be copy-constructible for std::function");
  static_assert(
      std::is_nothrow_copy_constructible_v<decltype(acl_call)>,
      "ExecTaskCallback copy ctor must be noexcept for exception-safe handoff");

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

  if (opts.temp_copy_before_run) {
    // Regression for copycheck.cpp: temporary copy created and destroyed before
    // cmd.Run() must NOT steal or destroy ownership from pool_slot.
    std::function<int()> discarded_before_run = pool_slot.custom_handler;
    (void)discarded_before_run;
  }

  {
    auto in_run_guard = vllm_ascend::op_api_detail::MakeScopedInRun(task_slot);
    if (fp == FailPoint::kOpCommandRunPreEnqueue) {
      if (opts.temp_copy_inside_run) {
        std::function<int()> discarded_in_run = pool_slot.custom_handler;
        (void)discarded_in_run;
      }
      throw std::runtime_error("injected OpCommand::Run pre-enqueue failure");
    }

    if (!opts.async_mode) {
      int rc = pool_slot.custom_handler();
      TEST_CHECK(rc == 0);
    } else {
      pool.enqueue_copy(pool_slot, opts.temp_copy_inside_run);
      if (opts.cancel_before_commit) {
        // Race regression: worker cancels queued copy before caller reaches
        // task_slot->commit().
        pool.cancel_all();
      }
    }
  }
  task_slot->commit();
  pre_enqueue_abort_guard.dismiss();
}

void ExpectSingleThrow(FailPoint fp, int expected_desc_created,
                       int expected_exec_created, int expected_consumed,
                       int expected_destroyed,
                       bool temp_copy_inside_run = false) {
  Tracker tr;
  MockOpCommandPool pool;
  std::vector<std::function<bool()>> owner_probes;
  bool threw = false;
  try {
    RunOptions opts{};
    opts.temp_copy_before_run = true;
    opts.temp_copy_inside_run = temp_copy_inside_run;
    RunSimulatedExec(fp, tr, pool, opts, &owner_probes);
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
}

void TestSyncPool32(bool inject_exec_fail) {
  constexpr int kOps = 32;
  Tracker tr;
  MockOpCommandPool pool;
  std::vector<std::function<bool()>> owner_probes;

  int throws = 0;
  for (int i = 0; i < kOps; ++i) {
    try {
      RunOptions opts{};
      opts.async_mode = false;
      opts.temp_copy_before_run = true;
      RunSimulatedExec(inject_exec_fail ? FailPoint::kExecuteFail
                                        : FailPoint::kNone,
                       tr, pool, opts, &owner_probes);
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

  // Pool is still alive with all 32 slots intact: assert 0/32 owner retention.
  for (const auto &probe : owner_probes) {
    TEST_CHECK(!probe());
  }
}

enum class AsyncOutcome {
  kSuccess,
  kError,
  kCancel,
};

void TestAsyncPool(int num_ops, AsyncOutcome outcome,
                   bool temp_copy_before_run, bool temp_copy_inside_run,
                   bool pop_by_copy) {
  Tracker tr;
  MockOpCommandPool pool;
  std::vector<std::function<bool()>> owner_probes;
  std::vector<std::function<int()>> queued_count_probes;

  const FailPoint fp = (outcome == AsyncOutcome::kError)
                           ? FailPoint::kExecuteFail
                           : FailPoint::kNone;

  for (int i = 0; i < num_ops; ++i) {
    RunOptions opts{};
    opts.async_mode = true;
    opts.temp_copy_before_run = temp_copy_before_run;
    opts.temp_copy_inside_run = temp_copy_inside_run;
    RunSimulatedExec(fp, tr, pool, opts, &owner_probes, &queued_count_probes);
  }

  TEST_CHECK(static_cast<int>(pool.queued_count()) == num_ops);
  TEST_CHECK(tr.huge_mem_init == num_ops);
  TEST_CHECK(tr.huge_mem_uninit == num_ops);
  // Every queued task must still own its resources and have exactly 1 tracked
  // queued copy (even when >32 ops overwrote earlier source pool slots!).
  for (const auto &probe : owner_probes) {
    TEST_CHECK(probe());
  }
  for (const auto &qprobe : queued_count_probes) {
    TEST_CHECK(qprobe() == 1);
  }

  if (outcome == AsyncOutcome::kSuccess) {
    pool.drain_all_expect_success(pop_by_copy);
    TEST_CHECK(tr.ws_alive_during_exec == num_ops);
    tr.assert_clean(num_ops, /*expected_consumed=*/num_ops,
                    /*expected_destroyed=*/0);
  } else if (outcome == AsyncOutcome::kError) {
    int throws = pool.drain_all_counting_throws(pop_by_copy);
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

  // Pool is STILL alive with all 32 source slots intact: assert 0/32 retention.
  for (const auto &probe : owner_probes) {
    TEST_CHECK(!probe());
  }
  for (const auto &qprobe : queued_count_probes) {
    TEST_CHECK(qprobe() == 0);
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
      RunOptions opts{};
      opts.async_mode = true;
      opts.temp_copy_before_run = true;
      opts.temp_copy_inside_run = true;
      RunSimulatedExec(FailPoint::kOpCommandRunPreEnqueue, tr, pool, opts,
                       &owner_probes);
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

// Exact copycheck.cpp regression: temporary copy + destroy before enqueue must
// NOT steal ownership from the source pool slot, and duplicate/empty invocation
// must fail loudly (non-zero return, never silent 0).
void TestCopyCheckAndDuplicateInvoke() {
  using namespace vllm_ascend::op_api_detail;
  struct SimpleOwner {
    int id;
  };
  int launches = 0;
  auto slot = MakeTaskOwnerSlot(std::make_unique<SimpleOwner>(SimpleOwner{42}));
  std::function<int()> pooled = MakeExecTaskCallback(
      slot, [&](SimpleOwner &owner) -> int {
        ++launches;
        return owner.id;
      });
  // Scenario 1: discarded temporary copy before cmd.Run()
  {
    std::function<int()> discarded = pooled;
    (void)discarded;
  }
  TEST_CHECK(slot->has_owner());
  TEST_CHECK(slot->queued_copies() == 0);

  // Enqueue inside ScopedInRun with an intermediate discarded copy
  std::function<int()> queued;
  {
    auto in_run = MakeScopedInRun(slot);
    {
      std::function<int()> discarded_in_run = pooled;
      (void)discarded_in_run;
    }
    queued = pooled;
  }
  slot->commit();
  TEST_CHECK(slot->has_owner());
  TEST_CHECK(slot->queued_copies() == 1);

  const int rc1 = queued();
  TEST_CHECK(rc1 == 42);
  TEST_CHECK(launches == 1);
  TEST_CHECK(!slot->has_owner());

  // Scenario 8: duplicate invocation on already-consumed callback MUST return
  // non-zero (never silent 0).
  const int rc2 = queued();
  TEST_CHECK(rc2 != 0);
  TEST_CHECK(launches == 1);

  // Invoking the source pool slot copy after consumption must also fail loudly.
  const int rc3 = pooled();
  TEST_CHECK(rc3 != 0);
  TEST_CHECK(launches == 1);

  // Invoking a moved-from ExecTaskCallback (null slot_) must also return non-0.
  auto moved_slot =
      MakeTaskOwnerSlot(std::make_unique<SimpleOwner>(SimpleOwner{7}));
  auto cb1 = MakeExecTaskCallback(
      moved_slot, [](SimpleOwner &o) -> int { return o.id; });
  auto cb2 = std::move(cb1);
  TEST_CHECK(cb1() != 0);
  TEST_CHECK(cb2() == 7);
  TEST_CHECK(cb2() != 0);
}

// Simulates OpParamMaker.cpp:367 sync retry / duplicate invocation on the same
// pool slot handler after either sync success or sync failure: must return
// non-zero (never silent 0) and must NEVER double-free executor, descriptors,
// workspace, or HugeMem.
void TestSyncRetryAndDuplicateInvoke() {
  for (bool fail_first : {false, true}) {
    Tracker tr;
    MockOpCommandPool pool;
    std::vector<std::function<bool()>> owner_probes;
    bool first_threw = false;
    try {
      RunOptions opts{};
      opts.async_mode = false;
      opts.temp_copy_before_run = true;
      RunSimulatedExec(fail_first ? FailPoint::kExecuteFail : FailPoint::kNone,
                       tr, pool, opts, &owner_probes);
    } catch (const std::exception &) {
      first_threw = true;
    }
    TEST_CHECK(first_threw == fail_first);
    // Simulate OpParamMaker.cpp:367 retrying the exact same pooled handler.
    using RetryCb =
        vllm_ascend::op_api_detail::ExecTaskCallback<int,
                                                     std::function<int(int &)>>;
    const int retry_rc = pool.slot_at(0).custom_handler();
    TEST_CHECK(retry_rc == RetryCb::kMissingOwnerError);
    TEST_CHECK(retry_rc != 0);
    TEST_CHECK(tr.ws_alive_during_exec == 1);
    tr.assert_clean(/*expected_ops=*/1, /*expected_consumed=*/1,
                    /*expected_destroyed=*/0);
    for (const auto &probe : owner_probes) {
      TEST_CHECK(!probe());
    }
  }
}

// Worker cancels queued copy BEFORE caller reaches task_slot->commit().
void TestCancelBeforeCommitRace() {
  Tracker tr;
  MockOpCommandPool pool;
  std::vector<std::function<bool()>> owner_probes;
  RunOptions opts{};
  opts.async_mode = true;
  opts.cancel_before_commit = true;
  RunSimulatedExec(FailPoint::kNone, tr, pool, opts, &owner_probes);
  TEST_CHECK(pool.queued_count() == 0);
  TEST_CHECK(tr.ws_alive_during_exec == 0);
  tr.assert_clean(/*expected_ops=*/1, /*expected_consumed=*/0,
                  /*expected_destroyed=*/1);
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
  ExpectSingleThrow(FailPoint::kOpCommandRunPreEnqueue, 4, 1, 0, 1,
                    /*temp_copy_inside_run=*/true);
  // 6. Execute API returns non-zero (executor consumed, destroyed == 0)
  ExpectSingleThrow(FailPoint::kExecuteFail, 4, 1, 1, 0);

  // 7. copycheck.cpp regression + duplicate/moved-from invoke non-zero check
  TestCopyCheckAndDuplicateInvoke();

  // 8. Sync retry / duplicate-invoke check (OpParamMaker.cpp:367 semantics)
  TestSyncRetryAndDuplicateInvoke();

  // 9. Cancel-before-commit race check
  TestCancelBeforeCommitRace();

  // 9. 32-slot pool: pre-enqueue throws across all 32 pool slots
  TestPreEnqueuePool32();

  // 10. 32-slot pool: sync execution success & throw (0/32 retention)
  TestSyncPool32(/*inject_exec_fail=*/false);
  TestSyncPool32(/*inject_exec_fail=*/true);

  // 11. 32-slot pool: async success/error/cancel with temp copies + pop-by-move
  TestAsyncPool(32, AsyncOutcome::kSuccess, true, true, /*pop_by_copy=*/false);
  TestAsyncPool(32, AsyncOutcome::kError, true, true, /*pop_by_copy=*/false);
  TestAsyncPool(32, AsyncOutcome::kCancel, true, true, /*pop_by_copy=*/false);

  // 12. 32-slot pool: queue pop-by-copy (fn = q.front(); q.pop(); fn();)
  TestAsyncPool(32, AsyncOutcome::kSuccess, true, true, /*pop_by_copy=*/true);
  TestAsyncPool(32, AsyncOutcome::kError, true, true, /*pop_by_copy=*/true);

  // 13. 40 ops (> 32 slots): 33rd+ ops overwrite source_slot[0..7] while ops
  //     1..8 are still queued -> must NOT abort queued ops!
  TestAsyncPool(40, AsyncOutcome::kSuccess, true, true, /*pop_by_copy=*/true);
  TestAsyncPool(40, AsyncOutcome::kError, true, true, /*pop_by_copy=*/true);
  TestAsyncPool(40, AsyncOutcome::kCancel, true, true, /*pop_by_copy=*/false);

  // 14. Candidate dlopen handle RAII: rejected close, accepted stays resident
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
      "test_op_api_raii: ALL FAILURE-INJECTION, COPY-SAFETY & 32-SLOT POOL "
      "TESTS PASSED\n");
  return 0;
}
