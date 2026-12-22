#include <cstddef>
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

struct Transfer {
  void* dst;
  const void* src;
  std::size_t bytes;
  aclrtStream stream;
  int kind;
};

extern "C" int k31_va0_bound_stream(aclrtStream* stream) noexcept {
  try {
    // Submit the Torch host queue's waits before handing the ACL stream to
    // the copy thread. This does not wait for device work to finish.
    *stream = c10_npu::getCurrentNPUStream().stream(true);
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" int k31_va0_bound_copy(const Transfer* transfers, std::size_t count, std::size_t* failed_index) noexcept {
  for (std::size_t i = 0; i < count; ++i) {
    const auto& copy = transfers[i];
    const auto status = aclrtMemcpyAsync(copy.dst, copy.bytes, copy.src, copy.bytes,
                                         static_cast<aclrtMemcpyKind>(copy.kind), copy.stream);
    if (status != ACL_SUCCESS) {
      *failed_index = i;
      return status;
    }
  }
  return ACL_SUCCESS;
}
