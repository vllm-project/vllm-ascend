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
#include <mutex>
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
// custom handler callback via TaskOwnerSlot + ExecTaskCallback. Guarantees
// zero leaks, zero double-frees, copy-safe std::function semantics, and zero
// source-pool-slot resource retention across:
//   1) Temporary std::function copies made and destroyed before or during
//      OpCommand::Run() (never steals ownership from the source pool slot).
//   2) Exceptions thrown in OpCommand::Name / SetCustomHandler / Run before
//      commit (pre-enqueue abort guard calls abort_if_unclaimed(), immediately
//      destroying the unconsumed executor, releasing descriptors, freeing
//      workspace, and releasing HugeMem).
//   3) Synchronous execution (operator() claims and destroys owner immediately
//      upon completion or error; source pool slot retains zero resources).
//   4) Asynchronous queue execution (copies created while in_run_ or copied
//      from queued copies are refcounted via queued_copies_; overwriting the
//      source pool slot does not affect queued tasks; queue pop-by-copy keeps
//      queued_copies_ > 0; queue cancellation drops queued_copies_ to 0 after
//      commit and destroys the unclaimed owner immediately).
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

// Phase-tracked, thread-safe single-consumer ownership slot for
// ExecTaskResourceOwner. Supports normal non-destructive std::function copying
// while guaranteeing zero resource retention in pooled OpCommandImpl slots.
template <typename Owner>
class TaskOwnerSlot {
 public:
  explicit TaskOwnerSlot(std::unique_ptr<Owner> owner) noexcept
      : owner_(std::move(owner)) {}

  TaskOwnerSlot(const TaskOwnerSlot &) = delete;
  TaskOwnerSlot &operator=(const TaskOwnerSlot &) = delete;

  ~TaskOwnerSlot() noexcept { abort_if_unclaimed(); }

  void enter_run() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    in_run_ = true;
  }

  void exit_run() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    in_run_ = false;
  }

  bool is_in_run() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return in_run_;
  }

  bool is_committed() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return committed_;
  }

  // Atomically decides whether a newly copied callback belongs to the queued
  // set (either copied during cmd.Run() or copied from an existing queued copy)
  // and increments queued_copies_ accordingly.
  bool register_copy(bool parent_is_queued_copy) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    const bool track = parent_is_queued_copy || in_run_;
    if (track) {
      ++queued_copies_;
    }
    return track;
  }

  // Called when a tracked queued copy is destroyed. If this was the last live
  // queued copy and cmd.Run() has already committed, destroy any unclaimed
  // owner immediately outside mu_.
  void on_queued_copy_destroyed() noexcept {
    std::unique_ptr<Owner> to_destroy;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (queued_copies_ > 0) {
        --queued_copies_;
      }
      if (queued_copies_ == 0 && committed_ && owner_ != nullptr) {
        to_destroy = std::move(owner_);
      }
    }
    (void)to_destroy;
  }

  // Called only after cmd.Run() returns normally. If all queued copies were
  // already destroyed before commit (or none existed and owner was unclaimed),
  // destroy any unclaimed owner immediately outside mu_.
  void commit() noexcept {
    std::unique_ptr<Owner> to_destroy;
    {
      std::lock_guard<std::mutex> lock(mu_);
      in_run_ = false;
      committed_ = true;
      if (queued_copies_ == 0 && owner_ != nullptr) {
        to_destroy = std::move(owner_);
      }
    }
    (void)to_destroy;
  }

  // Atomically claims ownership for execution (at most once).
  std::unique_ptr<Owner> take_owner() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return std::move(owner_);
  }

  // Destroys any unclaimed owner immediately outside mu_.
  void abort_if_unclaimed() noexcept {
    std::unique_ptr<Owner> to_destroy;
    {
      std::lock_guard<std::mutex> lock(mu_);
      to_destroy = std::move(owner_);
    }
    (void)to_destroy;
  }

  bool has_owner() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return owner_ != nullptr;
  }

  int queued_copies() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return queued_copies_;
  }

 private:
  mutable std::mutex mu_;
  std::unique_ptr<Owner> owner_;
  bool in_run_ = false;
  bool committed_ = false;
  int queued_copies_ = 0;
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
      locked->abort_if_unclaimed();
    }
  });
}

// Local RAII guard marking the cmd.Run() phase on TaskOwnerSlot.
template <typename Owner>
class ScopedInRun {
 public:
  explicit ScopedInRun(
      const std::shared_ptr<TaskOwnerSlot<Owner>> &slot) noexcept
      : slot_(slot) {
    if (slot_) {
      slot_->enter_run();
    }
  }
  ScopedInRun(const ScopedInRun &) = delete;
  ScopedInRun &operator=(const ScopedInRun &) = delete;
  ScopedInRun(ScopedInRun &&) = delete;
  ScopedInRun &operator=(ScopedInRun &&) = delete;

  ~ScopedInRun() noexcept {
    if (slot_) {
      slot_->exit_run();
    }
  }

 private:
  std::shared_ptr<TaskOwnerSlot<Owner>> slot_;
};

template <typename Owner>
ScopedInRun<Owner> MakeScopedInRun(
    const std::shared_ptr<TaskOwnerSlot<Owner>> &slot) noexcept {
  return ScopedInRun<Owner>(slot);
}

// Copy-safe callable wrapper for std::function<int()> backed by a phase-tracked
// TaskOwnerSlot. Copying never steals or clears other.slot_.
template <typename Owner, typename InvokeFn>
class ExecTaskCallback {
 public:
  static constexpr int kMissingOwnerError = -1;

  ExecTaskCallback(std::shared_ptr<TaskOwnerSlot<Owner>> slot,
                   InvokeFn invoke_fn) noexcept(
      std::is_nothrow_move_constructible_v<InvokeFn>)
      : slot_(std::move(slot)),
        invoke_fn_(std::move(invoke_fn)),
        is_queued_copy_(false) {}

  ExecTaskCallback(const ExecTaskCallback &other) noexcept(
      std::is_nothrow_copy_constructible_v<InvokeFn>)
      : slot_(other.slot_),
        invoke_fn_(other.invoke_fn_),
        is_queued_copy_(slot_ ? slot_->register_copy(other.is_queued_copy_)
                              : false) {}

  ExecTaskCallback(ExecTaskCallback &&other) noexcept(
      std::is_nothrow_move_constructible_v<InvokeFn>)
      : slot_(std::move(other.slot_)),
        invoke_fn_(std::move(other.invoke_fn_)),
        is_queued_copy_(std::exchange(other.is_queued_copy_, false)) {}

  ExecTaskCallback &operator=(const ExecTaskCallback &other) noexcept(
      std::is_nothrow_copy_assignable_v<InvokeFn>) {
    if (this != &other) {
      auto new_slot = other.slot_;
      const bool new_is_queued =
          new_slot ? new_slot->register_copy(other.is_queued_copy_) : false;
      auto old_slot = std::move(slot_);
      const bool old_is_queued = std::exchange(is_queued_copy_, new_is_queued);
      slot_ = std::move(new_slot);
      invoke_fn_ = other.invoke_fn_;
      if (old_is_queued && old_slot) {
        old_slot->on_queued_copy_destroyed();
      }
    }
    return *this;
  }

  ExecTaskCallback &operator=(ExecTaskCallback &&other) noexcept(
      std::is_nothrow_move_assignable_v<InvokeFn>) {
    if (this != &other) {
      if (is_queued_copy_ && slot_) {
        slot_->on_queued_copy_destroyed();
      }
      slot_ = std::move(other.slot_);
      invoke_fn_ = std::move(other.invoke_fn_);
      is_queued_copy_ = std::exchange(other.is_queued_copy_, false);
    }
    return *this;
  }

  ~ExecTaskCallback() noexcept {
    if (is_queued_copy_ && slot_) {
      slot_->on_queued_copy_destroyed();
    }
  }

  int operator()() const {
    if (!slot_) {
      return kMissingOwnerError;
    }
    std::unique_ptr<Owner> owner = slot_->take_owner();
    if (!owner) {
      // Never silently return 0 if invoked after consumption or abort.
      return kMissingOwnerError;
    }
    return invoke_fn_(*owner);
  }

 private:
  std::shared_ptr<TaskOwnerSlot<Owner>> slot_;
  mutable InvokeFn invoke_fn_;
  bool is_queued_copy_ = false;
};

template <typename Owner, typename InvokeFn>
auto MakeExecTaskCallback(std::shared_ptr<TaskOwnerSlot<Owner>> slot,
                          InvokeFn &&invoke_fn) {
  return ExecTaskCallback<Owner, std::decay_t<InvokeFn>>(
      std::move(slot), std::forward<InvokeFn>(invoke_fn));
}

}  // namespace op_api_detail
}  // namespace vllm_ascend

#endif
