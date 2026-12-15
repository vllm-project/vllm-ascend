import torch
import vllm.platforms as vllm_platforms
import vllm.utils.torch_utils as upstream_torch_utils

from vllm_ascend.platform import NPUPlatform
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    get_npu_view_from_cpu_tensor = NPUPlatform.get_accelerator_view_from_cpu_tensor
else:

    def get_npu_view_from_cpu_tensor(cpu_tensor: torch.Tensor) -> torch.Tensor:
        """Return an NPU UVA view of a pinned CPU tensor."""
        if not cpu_tensor.is_pinned():
            raise RuntimeError("NPU UVA requires pinned host memory")

        import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401

        view = torch.ops._C_ascend.get_npu_view_from_cpu_tensor(cpu_tensor)
        if view is None:
            raise RuntimeError("NPU UVA requires PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True")
        return view


upstream_torch_utils.get_accelerator_view_from_cpu_tensor = get_npu_view_from_cpu_tensor
if not vllm_version_is("0.34.0"):
    # vLLM main dispatches UVA views through the platform object; write to the
    # instance dict so the platform's inherited classmethod does not shadow it.
    vllm_platforms.current_platform.get_accelerator_view_from_cpu_tensor = get_npu_view_from_cpu_tensor
