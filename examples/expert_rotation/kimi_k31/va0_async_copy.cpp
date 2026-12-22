// Private offload transport only. Flush the Torch host task queue before using
// its ACL stream; this is not a device/stream completion synchronization.
#include <cstddef>
#include <exception>
#include <string>
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

static thread_local std::string last_error;

extern "C" int k31_va0_copy_h2d(void* dst, size_t capacity, const void* src, size_t count) noexcept {
  try {
    if (!dst || !src || !count || count > capacity) {
      last_error = "invalid physical copy span";
      return -1;
    }
    // stream(true) explicitly empties the host task queue, preserving
    // order with torch Event.record / Stream.wait_event already queued.
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    int rc = static_cast<int>(aclrtMemcpyAsync(dst, capacity, src, count, ACL_MEMCPY_HOST_TO_DEVICE, stream));
    if (rc) {
      last_error = "aclrtMemcpyAsync returned " + std::to_string(rc);
    }
    return rc;
  } catch (const std::exception& error) {
    last_error = error.what();
    return -2;
  } catch (...) {
    last_error = "unknown exception in stream acquisition";
    return -3;
  }
}

extern "C" const char* k31_va0_copy_last_error() noexcept { return last_error.c_str(); }
