// Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once

namespace vllm_ascend::kv_fp4 {
constexpr int LATENT_WIDTH = 512;
constexpr int ROPE_WIDTH = 64;
constexpr int GROUP_WIDTH = 16;
constexpr int PAYLOAD_BYTES = LATENT_WIDTH / 2;
constexpr int SCALE_BYTES = LATENT_WIDTH / GROUP_WIDTH;
constexpr int NOPE_ROW_BYTES = PAYLOAD_BYTES + SCALE_BYTES;
} // namespace vllm_ascend::kv_fp4
