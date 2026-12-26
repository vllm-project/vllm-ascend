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

#include <atomic>
#include <cstddef>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

namespace vllm_ascend {
namespace op_api_detail {

inline constexpr int kMissingOwnerError = -1;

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

// Exclusive ownership state transferred from the caller thread to
// OpCommand::RunOpApiV2 via TaskOwnerSlot + ExecTaskCallback. Guarantees zero
// leaks, zero double-frees, and zero source-slot retention across sync, async
// move/copy, pre-enqueue throw, post-enqueue throw, and queue cancellation.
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
  bool armed = true;
  bool executor_consumed = false;
  bool resources_released = false;

  ExecTaskResourceOwner(ParamsTuple p, ExecutorPtr exec, WorkspaceHolder ws,
                        ReleaseParamsFn rel_p, DestroyExecutorFn dest_e,
                        ReleaseHugeMemFn rel_m,
                        bool initially_armed = true) noexcept
      : params(std::move(p)),
        executor(exec),
        workspace(std::move(ws)),
        release_params_fn(std::move(rel_p)),
        destroy_executor_fn(std::move(dest_e)),
        release_huge_mem_fn(std::move(rel_m)),
        armed(initially_armed) {}

  ExecTaskResourceOwner(const ExecTaskResourceOwner &) = delete;
  ExecTaskResourceOwner &operator=(const ExecTaskResourceOwner &) = delete;

  void arm() noexcept { armed = true; }

  void mark_executor_consumed() noexcept { executor_consumed = true; }

  // Releases converted ACL descriptors, HugeMem, and workspace tensor in
  // stream-safe order (invoked only after the CANN kernel launch returns, or
  // on abort/cancellation when no kernel was launched).
  void release_post_exec() noexcept {
    if (!armed) {
      workspace = WorkspaceHolder{};
      return;
    }
    if (!resources_released) {
      resources_released = true;
      release_params_fn(params);
      release_huge_mem_fn();
      workspace = WorkspaceHolder{};
    }
  }

  void release_all_resources() noexcept {
    if (!armed) {
      workspace = WorkspaceHolder{};
      return;
    }
    if (!executor_consumed && executor != nullptr) {
      ExecutorPtr unconsumed = executor;
      executor = nullptr;
      destroy_executor_fn(unconsumed);
    }
    release_post_exec();
  }

  ~ExecTaskResourceOwner() noexcept { release_all_resources(); }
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
  return std::make_unique<Owner>(std::move(p), exec, std::move(ws),
                                 std::move(rel_p), std::move(dest_e),
                                 std::move(rel_m), /*initially_armed=*/true);
}

// Constructs an initially unarmed ExecTaskResourceOwner so caller-side scope
// guards retain exclusive responsibility for executor/params/HugeMem until
// both TaskOwnerSlot and std::function<int()> succeed, at which point arm()
// and guard.dismiss() execute atomically without throwing.
template <typename ParamsTuple, typename ExecutorPtr, typename WorkspaceHolder,
          typename ReleaseParamsFn, typename DestroyExecutorFn,
          typename ReleaseHugeMemFn>
auto MakeDeferredExecTaskResourceOwner(ParamsTuple p, ExecutorPtr exec,
                                       WorkspaceHolder ws,
                                       ReleaseParamsFn rel_p,
                                       DestroyExecutorFn dest_e,
                                       ReleaseHugeMemFn rel_m) {
  using Owner =
      ExecTaskResourceOwner<ParamsTuple, ExecutorPtr, WorkspaceHolder,
                            ReleaseParamsFn, DestroyExecutorFn,
                            ReleaseHugeMemFn>;
  return std::make_unique<Owner>(std::move(p), exec, std::move(ws),
                                 std::move(rel_p), std::move(dest_e),
                                 std::move(rel_m), /*initially_armed=*/false);
}

// Minimal atomic single-consumer ownership slot holding an exclusively owned
// Owner and its execution functor. Unclaimed resources are automatically
// destroyed when the last std::shared_ptr<TaskOwnerSlot> drops to zero.
template <typename Owner, typename InvokeFn>
class TaskOwnerSlot {
 public:
  TaskOwnerSlot(std::unique_ptr<Owner> owner, InvokeFn invoke_fn) noexcept(
      std::is_nothrow_move_constructible_v<InvokeFn>)
      : owner_(owner.release()), invoke_fn_(std::move(invoke_fn)) {}

  TaskOwnerSlot(const TaskOwnerSlot &) = delete;
  TaskOwnerSlot &operator=(const TaskOwnerSlot &) = delete;

  ~TaskOwnerSlot() noexcept {
    std::unique_ptr<Owner> remaining = take_owner();
    (void)remaining;
  }

  void arm() noexcept {
    Owner *ptr = owner_.load(std::memory_order_acquire);
    if (ptr != nullptr) {
      ptr->arm();
    }
  }

  std::unique_ptr<Owner> take_owner() noexcept {
    return std::unique_ptr<Owner>(
        owner_.exchange(nullptr, std::memory_order_acq_rel));
  }

  bool has_owner() const noexcept {
    return owner_.load(std::memory_order_acquire) != nullptr;
  }

  int invoke() {
    std::unique_ptr<Owner> owner = take_owner();
    if (!owner) {
      // Never silently return 0 when invoked after consumption or teardown.
      return kMissingOwnerError;
    }
    return invoke_fn_(*owner);
  }

 private:
  std::atomic<Owner *> owner_;
  InvokeFn invoke_fn_;
};

template <typename Owner, typename InvokeFn>
auto MakeTaskOwnerSlot(std::unique_ptr<Owner> owner, InvokeFn &&invoke_fn) {
  using Slot = TaskOwnerSlot<Owner, std::decay_t<InvokeFn>>;
  return std::make_shared<Slot>(std::move(owner),
                                std::forward<InvokeFn>(invoke_fn));
}

// Copy-safe, SBO-sized callable wrapper for std::function<int()>.
// Holds ONLY a single std::shared_ptr<Slot> (16 bytes on 64-bit) with noexcept
// copy/move constructors so std::function copy/move hits SBO with zero heap
// allocation.
template <typename Slot>
class ExecTaskCallback {
 public:
  static constexpr int kMissingOwnerError =
      vllm_ascend::op_api_detail::kMissingOwnerError;

  explicit ExecTaskCallback(std::shared_ptr<Slot> slot) noexcept
      : slot_(std::move(slot)) {}

  ExecTaskCallback(const ExecTaskCallback &) noexcept = default;
  ExecTaskCallback(ExecTaskCallback &&) noexcept = default;
  ExecTaskCallback &operator=(const ExecTaskCallback &) noexcept = default;
  ExecTaskCallback &operator=(ExecTaskCallback &&) noexcept = default;
  ~ExecTaskCallback() noexcept = default;

  int operator()() const {
    if (!slot_) {
      return kMissingOwnerError;
    }
    return slot_->invoke();
  }

 private:
  std::shared_ptr<Slot> slot_;
};

template <typename Slot>
auto MakeExecTaskCallback(std::shared_ptr<Slot> slot) noexcept {
  using Callback = ExecTaskCallback<Slot>;
  static_assert(
      sizeof(Callback) == sizeof(std::shared_ptr<void>),
      "ExecTaskCallback must hold only a single std::shared_ptr for SBO");
  static_assert(
      std::is_nothrow_copy_constructible_v<Callback> &&
          std::is_nothrow_move_constructible_v<Callback>,
      "ExecTaskCallback copy and move constructors must be noexcept");
  return Callback(std::move(slot));
}

}  // namespace op_api_detail
}  // namespace vllm_ascend

#endif
