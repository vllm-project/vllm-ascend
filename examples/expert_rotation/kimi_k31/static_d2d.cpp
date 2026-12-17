#include <cstddef>
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

struct CopySpan {
  void* dst;
  const void* src;
  std::size_t nbytes;
};

extern "C" int k31_static_d2d_batch(const CopySpan* spans, std::size_t count, std::size_t* failed_index) noexcept {
  if (!spans || !count || !failed_index) return -1;
  *failed_index = count;
  for (std::size_t i = 0; i < count; ++i) {
    if (!spans[i].dst || !spans[i].src || !spans[i].nbytes) {
      *failed_index = i;
      return -1;
    }
  }
  try {
    // Flush the queued PyTorch slot-free wait before submitting raw ACL copies.
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(true);
    for (std::size_t i = 0; i < count; ++i) {
      const auto& span = spans[i];
      const auto rc =
          aclrtMemcpyAsync(span.dst, span.nbytes, span.src, span.nbytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
      if (rc != 0) {
        *failed_index = i;
        return static_cast<int>(rc);
      }
    }
    return 0;
  } catch (...) {
    return -2;
  }
}
