# SPDX-License-Identifier: Apache-2.0
"""Next-only binding of the optional precompiled GDN prefill implementation."""

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang.gdn.compiler import load_specification
from vllm_ascend.ops.tilelang.gdn.runtime import get_runtime
from vllm_ascend.ops.tilelang.gdn.specification import HEAD_DIM, KEY_HEADS, VALUE_HEADS, is_supported


class NextGDNPrefill:
    """One adapter per target PP stage; tensors and state remain owned by GDN."""

    def __init__(self, artifact_dir: str, fuse_norm: bool):
        self.artifact_dir = artifact_dir
        self.fuse_norm = fuse_norm
        self.spec = load_specification(artifact_dir)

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

    def prepare_workspace(self, device):
        # Idempotent across layers. The runtime owns per-slot/stream resources.
        runtime = get_runtime(self.fuse_norm, self.artifact_dir)
        runtime.prepare_workspace(device, torch.npu.current_stream(device).stream_id)

    def try_prefill(self, layer, q, k, v, g, beta, initial, meta, output, z):
        scale = k.shape[-1] ** -0.5
        supported, reason = is_supported(q, k, v, g, beta, initial, scale, meta, spec=self.spec)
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
            fuse_norm, _ = is_supported(
                q,
                k,
                v,
                g,
                beta,
                initial,
                scale,
                meta,
                post_norm=True,
                z=z,
                weight=norm.weight,
                spec=self.spec,
            )
        result, state = get_runtime(fuse_norm, self.artifact_dir)(
            q,
            k,
            v,
            g,
            beta,
            initial,
            scale,
            meta,
            output=output,
            z=z if fuse_norm else None,
            weight=norm.weight if fuse_norm else None,
            # Projections, gates and gathered state are produced on this stream.
            stream_ordered=True,
        )
        return result, state, fuse_norm


def bind_fused_gdn_prefill(layers, config, vllm_config):
    """Called only by the Next target model, never by the MTP constructor."""
    parallel = vllm_config.parallel_config
    if (
        config.backend != "tilelang_fused"
        or not vllm_config.model_config.enforce_eager
        or parallel.prefill_context_parallel_size != 1
        or parallel.use_ubatching
        or not get_current_hardware_profile().supports(HardwareCapability.TILELANG_FUSED_GDN_PREFILL)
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
            adapter = NextGDNPrefill(config.artifact_dir, config.fuse_norm)
        layer._prefill_adapter = adapter
