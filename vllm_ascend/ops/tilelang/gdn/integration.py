# SPDX-License-Identifier: Apache-2.0
"""Eager pure-prefill integration; unsupported inputs retain the FLA path."""

from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config

from .capabilities import is_supported
from .runtime import get_runtime


def try_fused_prefill(layer, q, k, v, g, beta, initial, meta, output, z):
    config = get_ascend_config().gdn_prefill_config
    scale = k.shape[-1] ** -0.5
    supported, reason = is_supported(q, k, v, g, beta, initial, scale, meta, is_a3=True, eager=True)
    if not supported:
        logger.warning_once("Fused ChunkGDN falls back to FLA: %s", reason)
        return None
    norm = layer.norm
    fuse_norm = (
        config.fuse_norm
        and norm.eps == 1e-6
        and norm.norm_before_gate
        and norm.group_size is None
        and norm.activation == "sigmoid"
    )
    if fuse_norm:
        fuse_norm, _ = is_supported(
            q, k, v, g, beta, initial, scale, meta, is_a3=True, eager=True, post_norm=True, z=z, weight=norm.weight
        )
    result, state = get_runtime(fuse_norm, config.artifact_dir)(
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
    )
    return result, state, fuse_norm
