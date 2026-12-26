#pragma once

#include <cstdint>

#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace custom {

c10_npu::NPUStream GraphIoStream(int64_t handle);

}  // namespace custom
