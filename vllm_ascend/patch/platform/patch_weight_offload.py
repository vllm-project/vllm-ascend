try:
    from vllm.model_executor.offloader import uva as upstream_uva_offloader
except ImportError:
    upstream_uva_offloader = None


def _supports_weight_uva_offload() -> bool:
    # Pinned host memory does not guarantee an NPU UVA mapping.
    return False


if upstream_uva_offloader is not None:
    upstream_uva_offloader.is_uva_available = _supports_weight_uva_offload
