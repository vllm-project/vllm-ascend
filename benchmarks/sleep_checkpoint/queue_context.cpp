// SPDX-License-Identifier: Apache-2.0
// torch_npu (pinned version), private one-device Worker. Invoke only at
// a drained checkpoint boundary. Never change queue policy during inference.
#include <acl/acl.h>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <memory>
#include <sys/syscall.h>
#include <torch_npu/csrc/core/npu/register/OptionsManager.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <unistd.h>

namespace {
struct Result {
  std::atomic<int> status{-EINPROGRESS};
  std::atomic<long> tid{0};
};

// CANN's TLS for resource queries is distinct from the active context.
// Override it with a known live stream before clearing it. Unuse(old)
// alone would require knowing the last stream selected on this thread.
int reset_binding(aclrtContext ctx, aclrtStream stream, bool restore) {
  int rc = restore ? aclrtSetCurrentContext(ctx) : 0;
  if (!rc) rc = aclrtUseStreamResInCurrentThread(stream);
  if (!rc) rc = aclrtUnuseStreamResInCurrentThread(stream);
  uint32_t cube = 0, vector = 0;
  if (!rc && restore) rc = aclrtGetResInCurrentThread(ACL_RT_DEV_RES_CUBE_CORE, &cube);
  if (!rc && restore) rc = aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &vector);
  fprintf(stderr, "ckpt tls phase=%s tid=%ld cube=%u vector=%u rc=%d\n", restore ? "attach" : "detach",
          syscall(SYS_gettid), cube, vector, rc);
  return rc;
}
}  // namespace

extern "C" int ckpt_queue_bind(aclrtStream stream, int restore) {
  try {
    aclrtContext ctx = nullptr;
    int rc = aclrtGetCurrentContext(&ctx);
    if (rc || !ctx) return rc ? rc : -ENODEV;
    const auto mode = c10_npu::option::OptionsManager::GetTaskQueueEnable();
    if (mode > 1) return -ENOTSUP;  // per-stream queue mode needs a different rendezvous
    rc = reset_binding(ctx, stream, restore);
    if (rc || !mode) return rc;
    auto result = std::make_shared<Result>();
    auto owner = syscall(SYS_gettid);
    at_npu::native::OpCommand::RunOpApi(
        "CheckpointRefreshThreadResources",
        [result, ctx, stream, restore] {
          result->tid = syscall(SYS_gettid);
          result->status = reset_binding(ctx, stream, restore);
          return 0;  // propagate error to the checkpoint owner, not the queue
        },
        true);
    if (result->tid == owner) return -ENXIO;
    return result->status.load();
  } catch (const std::exception& e) {
    fprintf(stderr, "ckpt_queue_bind: %s\n", e.what());
    return -EIO;
  } catch (...) {
    return -EIO;
  }
}
