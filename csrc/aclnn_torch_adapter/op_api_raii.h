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

#ifndef OP_API_RAII_H
#define OP_API_RAII_H

#include <cstddef>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

namespace vllm_ascend {
namespace op_api_detail {

// RAII owner for a single converted ACL descriptor during tuple construction.
// Combined with C++17 braced-init-list evaluation order, any exception thrown
// while converting argument k automatically destroys arguments 0..k-1 in
// reverse order.
template <typename T, typename ReleaseFn>
struct OwnedConvertedArg {
  T value{};
  ReleaseFn release_fn;
  bool owned = false;

  OwnedConvertedArg(T v, ReleaseFn fn) noexcept
      : value(v), release_fn(std::move(fn)), owned(true) {}
  OwnedConvertedArg(OwnedConvertedArg &&other) noexcept
      : value(other.value),
        release_fn(std::move(other.release_fn)),
        owned(other.owned) {
    other.owned = false;
  }
  OwnedConvertedArg(const OwnedConvertedArg &) = delete;
  OwnedConvertedArg &operator=(const OwnedConvertedArg &) = delete;
  OwnedConvertedArg &operator=(OwnedConvertedArg &&) = delete;

  ~OwnedConvertedArg() noexcept {
    if (owned) {
      release_fn(value);
    }
  }

  T release() noexcept {
    owned = false;
    return value;
  }
};

template <typename... OwnedArgs, std::size_t... I>
auto ReleaseOwnedTupleImpl(std::tuple<OwnedArgs...> &owned_tuple,
                           std::index_sequence<I...>) noexcept {
  return std::make_tuple(std::get<I>(owned_tuple).release()...);
}

// Generic RAII scope guard with explicit dismiss() on ownership transfer.
template <typename CleanupFn>
class ScopeGuard {
 public:
  explicit ScopeGuard(CleanupFn fn) noexcept
      : fn_(std::move(fn)), active_(true) {}
  ScopeGuard(const ScopeGuard &) = delete;
  ScopeGuard &operator=(const ScopeGuard &) = delete;
  ScopeGuard(ScopeGuard &&other) noexcept
      : fn_(std::move(other.fn_)), active_(other.active_) {
    other.active_ = false;
  }
  ScopeGuard &operator=(ScopeGuard &&) = delete;

  ~ScopeGuard() noexcept {
    if (active_) {
      fn_();
    }
  }

  void dismiss() noexcept { active_ = false; }
  bool active() const noexcept { return active_; }

 private:
  CleanupFn fn_;
  bool active_;
};

template <typename CleanupFn>
ScopeGuard<std::decay_t<CleanupFn>> MakeScopeGuard(CleanupFn &&fn) noexcept {
  return ScopeGuard<std::decay_t<CleanupFn>>(std::forward<CleanupFn>(fn));
}

// Shared ownership state transferred from the caller thread to OpCommand's
// custom handler callback. Guarantees zero leaks and zero double-frees across:
//   1) Exceptions thrown in OpCommand::Name / SetCustomHandler / Run before
//      the callback executes (destructor destroys unconsumed executor, releases
//      converted descriptors, and releases HugeMem).
//   2) Synchronous or asynchronous callback execution (marks executor consumed
//      on CANN launch and releases descriptors + HugeMem before any throw).
template <typename ParamsTuple, typename ExecutorPtr, typename WorkspaceHolder,
          typename ReleaseParamsFn, typename DestroyExecutorFn,
          typename ReleaseHugeMemFn>
struct ExecTaskResourceOwner {
  ParamsTuple params;
  ExecutorPtr executor;
  WorkspaceHolder workspace;
  ReleaseParamsFn release_params_fn;
  DestroyExecutorFn destroy_executor_fn;
  ReleaseHugeMemFn release_huge_mem_fn;
  bool executor_consumed = false;
  bool params_released = false;

  ExecTaskResourceOwner(ParamsTuple p, ExecutorPtr exec, WorkspaceHolder ws,
                        ReleaseParamsFn rel_p, DestroyExecutorFn dest_e,
                        ReleaseHugeMemFn rel_m)
      : params(std::move(p)),
        executor(exec),
        workspace(std::move(ws)),
        release_params_fn(std::move(rel_p)),
        destroy_executor_fn(std::move(dest_e)),
        release_huge_mem_fn(std::move(rel_m)) {}

  ExecTaskResourceOwner(const ExecTaskResourceOwner &) = delete;
  ExecTaskResourceOwner &operator=(const ExecTaskResourceOwner &) = delete;

  void mark_executor_consumed() noexcept { executor_consumed = true; }

  void release_post_exec() noexcept {
    if (!params_released) {
      params_released = true;
      release_params_fn(params);
      release_huge_mem_fn();
    }
  }

  ~ExecTaskResourceOwner() noexcept {
    if (!executor_consumed && executor != nullptr) {
      destroy_executor_fn(executor);
      executor = nullptr;
    }
    release_post_exec();
  }
};

template <typename ParamsTuple, typename ExecutorPtr, typename WorkspaceHolder,
          typename ReleaseParamsFn, typename DestroyExecutorFn,
          typename ReleaseHugeMemFn>
auto MakeExecTaskResourceOwner(ParamsTuple p, ExecutorPtr exec,
                               WorkspaceHolder ws, ReleaseParamsFn rel_p,
                               DestroyExecutorFn dest_e,
                               ReleaseHugeMemFn rel_m) {
  using Owner =
      ExecTaskResourceOwner<ParamsTuple, ExecutorPtr, WorkspaceHolder,
                            ReleaseParamsFn, DestroyExecutorFn,
                            ReleaseHugeMemFn>;
  return std::make_shared<Owner>(std::move(p), exec, std::move(ws),
                                 std::move(rel_p), std::move(dest_e),
                                 std::move(rel_m));
}

}  // namespace op_api_detail
}  // namespace vllm_ascend

#endif
