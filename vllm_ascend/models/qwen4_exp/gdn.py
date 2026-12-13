# SPDX-License-Identifier: Apache-2.0
"""Next-only binding of the optional native GDN prefill implementation."""

from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.chunk_gdn import HEAD_DIM, KEY_HEADS, VALUE_HEADS, fused_prefill, is_supported, prepare_workspace


class NextGDNPrefill:
    """One adapter per target PP stage; tensors and state remain owned by GDN."""

    def __init__(self, fuse_norm: bool):
        self.fuse_norm = fuse_norm

    def can_run(self, layer, metadata, pcp_group) -> bool:
        meta = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
        return (
            layer.model_config.enforce_eager
            and pcp_group is None
            and meta is not None
            and meta.num_decodes == 0
            and meta.num_spec_decodes == 0
            and not getattr(layer, "_ascend_internal_checkpoint_enabled", False)
        )

    def can_skip_output_zero(self, layer, metadata, pcp_group, tokens: int) -> bool:
        if not self.can_run(layer, metadata, pcp_group):
            return False
        meta = metadata[layer.prefix]
        ends = getattr(meta, "cu_seqlens_host", None)
        # Both the native direct-output path and the pure-prefill FLA fallback
        # overwrite [:num_actual_tokens]. No graph, padding or dry-run outputs.
        return (
            tokens > 0
            and meta.num_actual_tokens == tokens
            and meta.num_prefills > 0
            and isinstance(ends, (tuple, list))
            and len(ends) > 1
            and ends[0] == 0
            and ends[-1] == tokens
            and all(a <= b for a, b in zip(ends, ends[1:]))
        )

    def prepare_workspace(self, device):
        prepare_workspace(device)

    def try_prefill(self, layer, q, k, v, g, beta, initial, meta, output, z):
        args = (q, k, v, g, beta, initial, k.shape[-1] ** -0.5, meta)
        supported, reason = is_supported(*args)
        if not supported:
            logger.warning_once("Fused ChunkGDN falls back to FLA: %s", reason)
            return None
        norm = layer.norm
        fuse_norm = (
            self.fuse_norm
            and norm.eps == 1e-6
            and norm.norm_before_gate
            and norm.group_size is None
            and norm.activation == "sigmoid"
        )
        if fuse_norm:
            fuse_norm, _ = is_supported(*args, post_norm=True, z=z, weight=norm.weight)
        result, state = fused_prefill(
            *args, output=output, z=z if fuse_norm else None, weight=norm.weight if fuse_norm else None
        )
        return result, state, fuse_norm


def bind_fused_gdn_prefill(layers, config, vllm_config):
    """Called only by the Next target model, never by the MTP constructor."""
    parallel = vllm_config.parallel_config
    if (
        config.backend != "ascendc"
        or not vllm_config.model_config.enforce_eager
        or parallel.prefill_context_parallel_size != 1
        or parallel.use_ubatching
        or not get_current_hardware_profile().supports(HardwareCapability.ASCENDC_FUSED_GDN_PREFILL)
    ):
        return
    adapter = None
    for decoder in layers:
        layer = getattr(decoder, "linear_attn", None)
        if layer is None or getattr(layer, "_ascend_internal_checkpoint_enabled", False):
            continue
        if (
            layer.num_k_heads != KEY_HEADS * layer.tp_size
            or layer.num_v_heads != VALUE_HEADS * layer.tp_size
            or layer.head_k_dim != HEAD_DIM
            or layer.head_v_dim != HEAD_DIM
        ):
            continue
        if adapter is None:
            adapter = NextGDNPrefill(config.fuse_norm)
        layer._prefill_adapter = adapter
