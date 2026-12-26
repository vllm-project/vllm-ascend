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

// Standalone host-compilable C++17 failure-injection test for op_api_raii.h.
// Build & run on any Linux host without CANN or PyTorch:
//   g++ -std=c++17 -Wall -Wextra -Werror csrc/aclnn_torch_adapter/tests/test_op_api_raii.cpp -o /tmp/test_op_api_raii && /tmp/test_op_api_raii

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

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

struct FakeWorkspace {
  int bytes = 0;
  bool alive = false;
  FakeWorkspace() = default;
  explicit FakeWorkspace(int b) : bytes(b), alive(b > 0) {}
  FakeWorkspace(FakeWorkspace &&other) noexcept
      : bytes(other.bytes), alive(other.alive) {
    other.bytes = 0;
    other.alive = false;
  }
  FakeWorkspace &operator=(FakeWorkspace &&other) noexcept {
    bytes = other.bytes;
    alive = other.alive;
    other.bytes = 0;
    other.alive = false;
    return *this;
  }
  FakeWorkspace(const FakeWorkspace &) = delete;
  FakeWorkspace &operator=(const FakeWorkspace &) = delete;
};

struct Tracker {
  int huge_mem_init = 0;
  int huge_mem_release = 0;
  int huge_mem_uninit = 0;
  int desc_created = 0;
  int desc_released = 0;
  int exec_created = 0;
  int exec_destroyed = 0;
  int exec_consumed = 0;

  void assert_clean(int expected_consumed) const {
    TEST_CHECK(huge_mem_init == 1);
    TEST_CHECK(huge_mem_release == 1);
    TEST_CHECK(huge_mem_uninit == 1);
    TEST_CHECK(desc_created == desc_released);
    TEST_CHECK(exec_consumed == expected_consumed);
    TEST_CHECK(exec_created == exec_destroyed + exec_consumed);
  }
};

enum class FailPoint {
  kNone,
  kMidConvert,
  kPrepare,
  kWorkspaceStatus,
  kWorkspaceOom,
  kOpCommandEnqueue,
  kExecuteFail,
};

template <typename Tuple, std::size_t... I>
void ReleaseTupleImpl(Tuple &t, Tracker &tr, std::index_sequence<I...>) {
  auto rel = [&tr](auto &v) {
    if constexpr (std::is_same_v<std::decay_t<decltype(v)>, FakeDesc *>) {
      if (v != nullptr) {
        delete v;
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

void RunSimulatedExec(FailPoint fp, Tracker &tr, bool async_mode = false) {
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

  FakeExecutor *executor = nullptr;
  auto executor_guard = vllm_ascend::op_api_detail::MakeScopeGuard(
      [&executor, &tr]() noexcept {
        if (executor != nullptr) {
          delete executor;
          executor = nullptr;
          ++tr.exec_destroyed;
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
  ws = FakeWorkspace(1024);

  auto task_owner = vllm_ascend::op_api_detail::MakeExecTaskResourceOwner(
      converted_params, executor, std::move(ws),
      [&tr](auto &p) noexcept { ReleaseTuple(p, tr); },
      [&tr](FakeExecutor *e) noexcept {
        delete e;
        ++tr.exec_destroyed;
      },
      [&tr]() noexcept { ++tr.huge_mem_release; });

  executor_guard.dismiss();
  params_guard.dismiss();
  huge_mem_release_guard.dismiss();

  std::function<int()> acl_call = [task_owner, fp, &tr]() -> int {
    task_owner->mark_executor_consumed();
    // Simulate CANN execute consuming executor.
    delete task_owner->executor;
    ++tr.exec_consumed;
    if (fp == FailPoint::kExecuteFail) {
      task_owner->release_post_exec();
      throw std::runtime_error("injected execute non-zero status");
    }
    task_owner->release_post_exec();
    return 0;
  };

  // Simulate OpCommand::Run()
  if (fp == FailPoint::kOpCommandEnqueue) {
    throw std::runtime_error("injected OpCommand::Run enqueue failure");
  }
  if (!async_mode) {
    acl_call();
  } else {
    // Copy callback as task queue does, run after caller returns.
    auto queued = acl_call;
    queued();
  }
}

void ExpectThrow(FailPoint fp, int expected_desc_created,
                 int expected_exec_created, int expected_consumed) {
  Tracker tr;
  bool threw = false;
  try {
    RunSimulatedExec(fp, tr);
  } catch (const std::exception &) {
    threw = true;
  }
  TEST_CHECK(threw);
  TEST_CHECK(tr.desc_created == expected_desc_created);
  TEST_CHECK(tr.exec_created == expected_exec_created);
  tr.assert_clean(expected_consumed);
}

}  // namespace

int main() {
  // 1. Mid-ConvertTypes failure (2 created before 3rd throws)
  ExpectThrow(FailPoint::kMidConvert, 2, 0, 0);
  // 2. prepare_fn failure (all 4 descriptors created, 0 executor)
  ExpectThrow(FailPoint::kPrepare, 4, 0, 0);
  // 3. ws_fn non-zero status with non-null executor
  ExpectThrow(FailPoint::kWorkspaceStatus, 4, 1, 0);
  // 4. Workspace OOM after ws_fn succeeded with non-null executor
  ExpectThrow(FailPoint::kWorkspaceOom, 4, 1, 0);
  // 5. OpCommand::Run throws BEFORE acl_call runs (after ownership handoff)
  ExpectThrow(FailPoint::kOpCommandEnqueue, 4, 1, 0);
  // 6. Execute API returns non-zero (executor consumed, descriptors + HugeMem released once)
  ExpectThrow(FailPoint::kExecuteFail, 4, 1, 1);

  // 7. Happy path (sync)
  {
    Tracker tr;
    RunSimulatedExec(FailPoint::kNone, tr, false);
    TEST_CHECK(tr.desc_created == 4);
    TEST_CHECK(tr.exec_created == 1);
    tr.assert_clean(1);
  }
  // 8. Happy path (async queue copy)
  {
    Tracker tr;
    RunSimulatedExec(FailPoint::kNone, tr, true);
    TEST_CHECK(tr.desc_created == 4);
    TEST_CHECK(tr.exec_created == 1);
    tr.assert_clean(1);
  }
  // 9. Candidate dlopen handle RAII: rejected candidates close, accepted stays resident
  {
    int closed = 0;
    auto close_handle = [&closed](void *h) noexcept {
      if (h != nullptr) {
        ++closed;
      }
    };
    int dummy = 0;
    void *resident = nullptr;
    // Null candidate: no close
    {
      void *h = nullptr;
      auto guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&h, &close_handle]() noexcept { close_handle(h); });
      (void)guard;
    }
    TEST_CHECK(closed == 0);
    // Rejected candidate (e.g. dlsym/dladdr/origin failure): closed on scope exit
    {
      void *h = &dummy;
      auto guard = vllm_ascend::op_api_detail::MakeScopeGuard(
          [&h, &close_handle]() noexcept { close_handle(h); });
      (void)guard;
    }
    TEST_CHECK(closed == 1);
    // Accepted candidate: disarmed via dismiss(), never closed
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

  std::printf("test_op_api_raii: ALL 9 FAILURE-INJECTION & HANDOFF CASES PASSED\n");
  return 0;
}
