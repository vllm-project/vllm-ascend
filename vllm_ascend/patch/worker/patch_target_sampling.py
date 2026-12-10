# SPDX-License-Identifier: Apache-2.0
"""Install the opt-in MRv2 fused target transform on Ascend workers.

Configuration is checked when verification runs, after worker configuration
initialization. Remove this rebind once upstream exposes a target-transform hook.
"""

from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

from vllm_ascend.worker.v2.spec_decode.rejection_sampler_utils import verify_with_fused_target_sampling

if hasattr(RejectionSampler, "_verify"):
    RejectionSampler._verify = verify_with_fused_target_sampling
