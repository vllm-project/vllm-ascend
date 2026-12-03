// SPDX-License-Identifier: Apache-2.0
// Exercise the production EXEC_NPU_CMD macro with a queued OpCommand stub.
// The Python driver extracts the macro verbatim into the generated header.
#include <cassert>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
int liveWorkspaces = 0;
int launches = 0;
std::vector<std::function<int()>> handlers;
struct Workspace {
  Workspace() { ++liveWorkspaces; }
  ~Workspace() { --liveWorkspaces; }
};
}  // namespace

namespace at {
struct TensorOptions {
  explicit TensorOptions(int) {}
  TensorOptions dtype(int) const { return *this; }
};
struct Tensor {
  std::shared_ptr<Workspace> owner;
  struct Storage {
    std::shared_ptr<Workspace> owner;
    const void* data() const { return owner.get(); }
  };
  Storage storage() const { return {owner}; }
};
Tensor empty(std::initializer_list<uint64_t>, TensorOptions) { return {std::make_shared<Workspace>()}; }
}  // namespace at
constexpr int kByte = 0;
namespace torch_npu::utils {
int get_npu_device_type() { return 0; }
}  // namespace torch_npu::utils
using aclrtStream = void*;
struct aclOpExecutor {};
namespace c10_npu {
struct Stream {
  aclrtStream stream(bool) const { return nullptr; }
};
Stream getCurrentNPUStream() { return {}; }
}  // namespace c10_npu
namespace at_npu::native {
struct OpCommand {
  std::function<int()> handler;
  void Name(const char*) {}
  void SetCustomHandler(std::function<int()> callback) { handler = std::move(callback); }
  void Run() { handlers.push_back(handler); }
};
}  // namespace at_npu::native
#define TORCH_CHECK(condition, ...)         \
  do {                                      \
    if (!(condition)) {                     \
      throw std::runtime_error(#condition); \
    }                                       \
  } while (false)
const char* aclGetRecentErrMsg() { return "stub"; }
const char* GetOpApiLibName() { return "stub"; }
using InitHugeMemThreadLocal = int (*)(void*, bool);
using UnInitHugeMemThreadLocal = void (*)(void*, bool);
using ReleaseHugeMem = void (*)(void*, bool);
int GetWorkspace(int, uint64_t* bytes, aclOpExecutor** executor) {
  *bytes = 64;
  *executor = nullptr;
  return 0;
}
int Launch(void* workspace, uint64_t bytes, aclOpExecutor*, aclrtStream) {
  assert(liveWorkspaces == 1);
  assert(workspace != nullptr && bytes == 64);
  ++launches;
  return 0;
}
void* GetOpApiFuncAddr(const char* name) {
  if (std::string(name) == "aclnnLifetimeProbeGetWorkspaceSize") {
    return reinterpret_cast<void*>(&GetWorkspace);
  }
  if (std::string(name) == "aclnnLifetimeProbe") {
    return reinterpret_cast<void*>(&Launch);
  }
  return nullptr;
}
template <typename... Args>
auto ConvertTypes(Args... args) {
  return std::make_tuple(args...);
}
template <typename Tuple>
auto ConvertToOpApiFunc(const Tuple&, void* address) {
  return reinterpret_cast<int (*)(int, uint64_t*, aclOpExecutor**)>(address);
}
template <typename Function, typename Tuple>
auto call(Function function, const Tuple& arguments) {
  return std::apply(function, arguments);
}
template <typename Tuple>
void ReleaseConvertTypes(const Tuple&) {}

#include "exec_npu_cmd_under_test.h"

void QueueLaunch() { EXEC_NPU_CMD(aclnnLifetimeProbe, 0); }

int main() {
  QueueLaunch();
  // The API stack frame and OpCommand have returned; only the queued handler
  // may keep the workspace alive until the actual launch consumes its pointer.
  assert(handlers.size() == 1);
  assert(liveWorkspaces == 1);
  handlers.front()();
  assert(launches == 1);
  handlers.clear();
  assert(liveWorkspaces == 0);
}
