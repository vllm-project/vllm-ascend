/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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

#pragma once

namespace vllm_ascend {
enum struct AscendType {
    FP16 = 0,
    BF16 = 1,
    FP32 = 2,
};

// Scalar and vector pipelines are independent. On arch 200 (Atlas 310P) they
// are not ordered automatically, so an explicit flag is required before a
// vector op consumes data written by SetValue and before GetValue reads a
// vector op result. On arch 220 this is a no-op in practice but still legal.
// This header is also included from host-only translation units, which have no
// AscendC kernel API, so the helper is device-only.
#if defined(__CCE_AICORE__)
template <AscendC::HardEvent event>
__aicore__ inline void SetWaitFlag()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(eventId);
    AscendC::WaitFlag<event>(eventId);
}
#endif
}