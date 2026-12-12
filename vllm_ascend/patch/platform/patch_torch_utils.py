import vllm.utils.torch_utils as upstream_torch_utils

from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    upstream_torch_utils.get_accelerator_view_from_cpu_tensor = NPUPlatform.get_accelerator_view_from_cpu_tensor
