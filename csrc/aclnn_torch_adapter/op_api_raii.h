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

// Exclusive ownership state transferred from the caller thread to OpCommand's
// custom handler callback via TaskOwnerSlot + MoveOnCopyTask. Guarantees zero
// leaks, zero double-frees, and zero source-pool-slot retention across:
//   1) Exceptions thrown in OpCommand::Name / SetCustomHandler / Run before
//      the callback is executed or enqueued (pre-enqueue abort guard calls
//      TaskOwnerSlot::reset(), immediately destroying the unconsumed executor,
//      releasing descriptors, freeing workspace, and releasing HugeMem).
//   2) Synchronous execution (MoveOnCopyTask::operator() moves the slot out
//      of the pooled OpCommandImpl immediately, executes CANN, and releases
//      descriptors, HugeMem, and workspace before returning or throwing).
//   3) Asynchronous queue execution (MoveOnCopyTask copy ctor transfers the
//      slot from the source pool slot into the queued copy, leaving the source
//      pool slot with nullptr; queued copy releases everything on success,
//      error, or queue cancellation).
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
  bool resources_released = false;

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

  // Releases converted ACL descriptors, HugeMem, and workspace tensor in
  // stream-safe order (invoked only after the CANN kernel launch returns, or
  // on abort/cancellation when no kernel was launched).
  void release_post_exec() noexcept {
    if (!resources_released) {
      resources_released = true;
      release_params_fn(params);
      release_huge_mem_fn();
      workspace = WorkspaceHolder{};
    }
  }

  void release_all_resources() noexcept {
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
                                 std::move(rel_m));
}

// Atomic single-consumer ownership slot for ExecTaskResourceOwner.
// Allows safe immediate teardown via caller-side pre-enqueue abort guard even
// when a pooled OpCommandImpl slot still holds a stale handler copy, with zero
// race or double-free if execution and abort ever contend.
template <typename Owner>
class TaskOwnerSlot {
 public:
  explicit TaskOwnerSlot(std::unique_ptr<Owner> owner) noexcept
      : owner_(owner.release()) {}

  TaskOwnerSlot(const TaskOwnerSlot &) = delete;
  TaskOwnerSlot &operator=(const TaskOwnerSlot &) = delete;

  ~TaskOwnerSlot() noexcept { reset(); }

  std::unique_ptr<Owner> take() noexcept {
    return std::unique_ptr<Owner>(
        owner_.exchange(nullptr, std::memory_order_acq_rel));
  }

  void reset() noexcept {
    std::unique_ptr<Owner> owned = take();
    (void)owned;
  }

  bool has_owner() const noexcept {
    return owner_.load(std::memory_order_acquire) != nullptr;
  }

 private:
  std::atomic<Owner *> owner_;
};

template <typename Owner>
std::shared_ptr<TaskOwnerSlot<Owner>> MakeTaskOwnerSlot(
    std::unique_ptr<Owner> owner) {
  return std::make_shared<TaskOwnerSlot<Owner>>(std::move(owner));
}

template <typename Owner>
auto MakePreEnqueueAbortGuard(
    const std::shared_ptr<TaskOwnerSlot<Owner>> &slot) noexcept {
  std::weak_ptr<TaskOwnerSlot<Owner>> weak_slot = slot;
  return MakeScopeGuard([weak_slot]() noexcept {
    if (auto locked = weak_slot.lock()) {
      locked->reset();
    }
  });
}

// Copyable callable wrapper for std::function<int()> that transfers slot
// ownership on copy (leaving the source OpCommandImpl pool slot with nullptr)
// and on invocation (leaving the invoked slot with nullptr on both sync and
// async paths).
template <typename Owner, typename InvokeFn>
class MoveOnCopyTask {
 public:
  MoveOnCopyTask(std::shared_ptr<TaskOwnerSlot<Owner>> slot,
                 InvokeFn invoke_fn) noexcept(
      std::is_nothrow_move_constructible_v<InvokeFn>)
      : slot_(std::move(slot)), invoke_fn_(std::move(invoke_fn)) {}

  MoveOnCopyTask(const MoveOnCopyTask &other) noexcept(
      std::is_nothrow_copy_constructible_v<InvokeFn>)
      : slot_(std::move(other.slot_)), invoke_fn_(other.invoke_fn_) {}

  MoveOnCopyTask(MoveOnCopyTask &&other) noexcept(
      std::is_nothrow_move_constructible_v<InvokeFn>)
      : slot_(std::move(other.slot_)),
        invoke_fn_(std::move(other.invoke_fn_)) {}

  MoveOnCopyTask &operator=(const MoveOnCopyTask &other) noexcept(
      std::is_nothrow_copy_assignable_v<InvokeFn>) {
    if (this != &other) {
      slot_ = std::move(other.slot_);
      invoke_fn_ = other.invoke_fn_;
    }
    return *this;
  }

  MoveOnCopyTask &operator=(MoveOnCopyTask &&other) noexcept(
      std::is_nothrow_move_assignable_v<InvokeFn>) {
    if (this != &other) {
      slot_ = std::move(other.slot_);
      invoke_fn_ = std::move(other.invoke_fn_);
    }
    return *this;
  }

  int operator()() const {
    std::shared_ptr<TaskOwnerSlot<Owner>> local_slot = std::move(slot_);
    if (!local_slot) {
      return 0;
    }
    std::unique_ptr<Owner> owner = local_slot->take();
    if (!owner) {
      return 0;
    }
    return invoke_fn_(*owner);
  }

 private:
  mutable std::shared_ptr<TaskOwnerSlot<Owner>> slot_;
  mutable InvokeFn invoke_fn_;
};

template <typename Owner, typename InvokeFn>
auto MakeMoveOnCopyTask(std::shared_ptr<TaskOwnerSlot<Owner>> slot,
                        InvokeFn &&invoke_fn) {
  return MoveOnCopyTask<Owner, std::decay_t<InvokeFn>>(
      std::move(slot), std::forward<InvokeFn>(invoke_fn));
}

}  // namespace op_api_detail
}  // namespace vllm_ascend

#endif
