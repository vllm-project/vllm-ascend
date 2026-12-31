# SPDX-License-Identifier: Apache-2.0
"""Explicit Qwen4 prefill-only canonical convolution-history wire views."""

from dataclasses import replace

import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

OPTION = "qwen4_canonical_conv_history"


def canonical_components(config):
    transfer = getattr(config, "kv_transfer_config", None)
    extra = getattr(transfer, "kv_connector_extra_config", None)
    raw = extra.get(OPTION) if isinstance(extra, dict) else None
    if raw is None:
        return ()
    if extra.get("use_layerwise", False) or transfer.kv_connector not in (
        "MooncakeConnectorV2",
        "MooncakePullConnector",
        "MooncakeConnector",
    ):
        raise ValueError(f"{OPTION} only supports Mooncake pull transfers")
    if (
        not isinstance(raw, dict)
        or set(raw) != {"version", "components"}
        or type(raw["version"]) is not int
        or raw["version"] != 1
    ):
        raise ValueError(f"{OPTION} requires version=1 and explicit components")
    components = raw["components"]
    if (
        not isinstance(components, list)
        or not components
        or any(c not in ("gdn", "ple") for c in components)
        or len(set(components)) != len(components)
    ):
        raise ValueError(f"{OPTION}.components must be a nonempty unique list of gdn/ple")
    model_type = getattr(config.model_config.hf_text_config, "model_type", None)
    if model_type not in ("qwen4_exp", "qwen4_exp_text", "qwen4_exp_mtp"):
        raise ValueError(f"{OPTION} only supports Qwen4Exp")
    parallel = config.parallel_config
    if any(
        getattr(parallel, key, 1) != 1
        for key in ("tensor_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size")
    ):
        raise ValueError(f"{OPTION} requires TP=PCP=DCP=1")
    if getattr(config.cache_config, "use_replayssm", False):
        raise ValueError(f"{OPTION} does not support RecoverSSM")
    speculative = config.speculative_config
    if transfer.is_kv_producer and "tree_spec_config" in (getattr(config, "additional_config", None) or {}):
        raise ValueError("Canonical producer requires target-only or ordinary MTP depth1, without a producer tree")
    if transfer.is_kv_producer and speculative is not None:
        if speculative.method != "mtp" or speculative.num_speculative_tokens != 1:
            raise ValueError("Canonical producer requires target-only or ordinary MTP depth1")
    return tuple(components)


def validate_canonical_producer_request(config, request):
    if not canonical_components(config) or not config.kv_transfer_config.is_kv_producer:
        return
    params = request.kv_transfer_params
    if params is not None and params.get("do_remote_decode"):
        if request.sampling_params is None or request.sampling_params.max_tokens != 1:
            raise ValueError("Canonical Qwen4 history export requires prefill-only producer max_tokens=1")


def canonical_binding(config, layer_name, spec, caches):
    """Return a real H-row view and decoder-local scratch; allocation is intact."""
    components = canonical_components(config)
    if not components or not isinstance(spec, MambaSpec):
        return spec, caches, None
    hf = config.model_config.hf_text_config
    if spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN and "gdn" in components:
        if not layer_name.endswith(".linear_attn") or len(caches) != 2:
            raise ValueError("Canonical GDN requires known Qwen4 linear_attn conv+temporal binding")
        history = hf.linear_conv_kernel_dim - 1
    elif spec.mamba_type == MambaAttentionBackendEnum.SHORT_CONV and "ple" in components:
        if not layer_name.endswith(".ple") or len(caches) != 1:
            raise ValueError("Canonical PLE requires known Qwen4 ple binding")
        history = (hf.ple_conv_kernel_size - 1) * hf.ngram_size
    else:
        return spec, caches, None
    conv = caches[0]
    if len(spec.shapes) != len(caches) or tuple(conv.shape[1:]) != tuple(spec.shapes[0]):
        raise ValueError("Canonical conv binding must match actual native spec")
    if len(spec.dtypes) != len(caches) or any(cache.dtype != dtype for cache, dtype in zip(caches, spec.dtypes)):
        raise ValueError("Canonical conv component dtypes must match the native spec")
    if conv.ndim != 3 or conv.dtype != torch.bfloat16 or conv.stride(2) != 1 or conv.stride(1) != conv.shape[2]:
        raise ValueError("Canonical conv requires contiguous BF16 SD rows within each physical page")
    context = config.compilation_config.static_forward_context
    layer = context.get(layer_name)
    if layer is None:
        raise ValueError("Canonical conv requires the actual registered consumer layer")
    if spec.mamba_type == MambaAttentionBackendEnum.SHORT_CONV:
        if layer.conv_state_len != history:
            raise ValueError("Canonical PLE history disagrees with the consumer")
        depth = layer.num_spec_tokens
    else:
        depth = layer.num_spec
    if type(depth) is not int or depth < 0 or history <= 0 or conv.shape[1] < history + depth:
        raise ValueError("Canonical conv requires a valid consumer H+S window")
    if spec.mamba_type == MambaAttentionBackendEnum.SHORT_CONV:
        # Reproduce the actual PLE forward wrapper, including its suffix origin.
        logical = conv[:, -(history + depth) :, :]
    else:
        if conv.shape[1] != history + depth:
            raise ValueError("Canonical GDN requires native H+S capacity")
        logical = conv
    wire = logical[:, :history, :]
    wire_spec = replace(spec, shapes=(tuple(wire.shape[1:]), *spec.shapes[1:]))
    return wire_spec, (wire, *caches[1:]), logical[:, history:, :]


def clear_loaded_scratch(scratch, block_ids):
    """Complete on the actual cache's device before receive completion is reported."""
    if not block_ids or scratch.shape[1] == 0:
        return
    ids = sorted(set(block_ids))
    if ids[0] <= 0 or ids[-1] >= scratch.shape[0]:
        raise ValueError("Canonical scratch block IDs must be valid non-null physical slots")
    if scratch.device.type == "cpu":
        # Pure CPU tests exercise the same basic view's writeback and aliasing.
        scratch.index_fill_(0, torch.tensor(ids, device=scratch.device), 0)
        return
    if scratch.device.type != "npu":
        raise ValueError("Canonical conv scratch only supports NPU execution or isolated CPU tests")
    with torch.npu.device(scratch.device):
        stream = torch.npu.current_stream(scratch.device)
        scratch.index_fill_(0, torch.tensor(ids, dtype=torch.int64, device=scratch.device), 0)
        ready = torch.npu.Event()
        ready.record(stream)
        ready.synchronize()
