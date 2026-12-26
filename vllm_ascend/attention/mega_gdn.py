# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional FlashInfer projection-to-projection decode for Qwen GDN."""

import json
from functools import lru_cache

import torch
import torch_npu
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention, _get_packed_conv_weights
from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector
from vllm_ascend.models.common.ops.fused_norm_quant import get_ascend_input_quant_key

_ND = 2


@lru_cache(maxsize=1)
def load_mega_gdn():
    """Register the wheel's vendors together before CANN's first custom call."""
    from flashinfer._resources import data_root
    from flashinfer.jit.op_package import load_op_packages

    manifests = sorted((data_root() / "op_packages").glob("*/op-package.json"))
    kernel = "ascendc/qwen/mega_gdn_decode/catlass/op_package/Ascend910C"
    if not any(json.loads(path.read_text())["recipe"]["kernel_id"] == kernel for path in manifests):
        raise RuntimeError(f"Install an A3 FlashInfer wheel containing {kernel}")
    load_op_packages([path.parent for path in manifests], target_soc="Ascend910C")
    from flashinfer.qwen import mega_gdn_decode

    return mega_gdn_decode


def _supports_projection(proj, out_dim: int) -> bool:
    # Binding precedes weight postprocessing. INT8 matrices are transposed later,
    # and static W8A8 has the same tensor shapes but requires different math.
    weight = getattr(proj, "weight", None)
    if weight is None or getattr(proj, "bias", None) is not None:
        return False
    if weight.dtype == torch.bfloat16:
        return isinstance(getattr(proj, "quant_method", None), UnquantizedLinearMethod)
    scale = getattr(proj, "weight_scale", None)
    return (
        weight.dtype == torch.int8
        and get_ascend_input_quant_key(proj) == kInt8DynamicTokenSym
        and scale is not None
        and scale.numel() == out_dim
    )


def supports_mega_gdn(layer) -> bool:
    # The kernel consumes a flat QKVZ projection and fixed head geometry.
    return (
        layer.tp_size == 1
        and layer.hidden_size == 2048
        and (layer.num_k_heads, layer.num_v_heads) == (16, 32)
        and layer.head_k_dim == layer.head_v_dim == 128
        and layer.conv_kernel_size == 4
        and not layer.gqa_interleaved_layout
        and hasattr(layer, "in_proj_qkvz")
        and not hasattr(layer, "in_proj_qkv")
        and getattr(layer.out_proj, "pcp_group", None) is None
        and _supports_projection(layer.in_proj_qkvz, 2 * (layer.key_dim + layer.value_dim))
        and _supports_projection(layer.in_proj_ba, 2 * layer.num_v_heads)
        and _supports_projection(layer.out_proj, layer.hidden_size)
    )


def _nd(x):
    return x if torch_npu.get_npu_format(x) == _ND else torch_npu.npu_format_cast(x, _ND)


def _pack_linear(proj, in_dim, out_dim):
    if not _supports_projection(proj, out_dim):
        raise ValueError("MegaGDN requires bias-free BF16 or dynamic per-token INT8 with per-channel weight scales")
    w = _nd(proj.weight)
    if w.dtype == torch.int8 and w.shape == (in_dim, out_dim):
        # Dynamic INT8 uses 16 input lanes by 32 output lanes per tile.
        tiles = w.reshape(in_dim // 16, 16, out_dim // 32, 32).permute(2, 0, 1, 3)
        scales = proj.weight_scale.reshape(out_dim).bfloat16().contiguous()
        return _nd(tiles.contiguous()), _nd(scales)
    if w.dtype == torch.bfloat16:
        if w.shape == (in_dim, out_dim):
            w = w.T
        if w.shape == (out_dim, in_dim):
            return _nd(w.contiguous()), None
    raise ValueError(f"Unsupported MegaGDN projection {w.dtype} {tuple(w.shape)} for {in_dim} -> {out_dim}")


@torch.no_grad()
def pack_mega_gdn_weights(layer):
    """Materialize during profiling and refresh captured addresses in place on reload."""
    hidden = layer.hidden_size
    qkvz, qs = _pack_linear(layer.in_proj_qkvz, hidden, 2 * (layer.key_dim + layer.value_dim))
    ba, bs = _pack_linear(layer.in_proj_ba, hidden, 2 * layer.num_v_heads)
    out, out_scale = _pack_linear(layer.out_proj, layer.value_dim, hidden)
    weights = (
        qkvz,
        ba,
        out,
        _nd(_get_packed_conv_weights(layer)),
        _nd(layer.A_log.float().contiguous()),
        _nd(layer.dt_bias.float().contiguous()),
        _nd(layer.norm.weight.bfloat16().contiguous()),
        qs,
        bs,
        out_scale,
    )
    if hasattr(layer, "_mega_gdn_weights"):
        for dst, src in zip(layer._mega_gdn_weights, weights, strict=True):
            if dst is not None:
                dst.copy_(src)
    else:
        layer._mega_gdn_weights = weights


def _run_decode(x: torch.Tensor, name: str) -> torch.Tensor:
    # Inspect this step's batch inside the op, never while tracing the caller.
    ctx = get_forward_context()
    layer = ctx.no_compile_layers[name]
    meta = (ctx.attn_metadata or {}).get(name)
    capturing = torch.npu.is_current_stream_capturing()
    if meta is None and capturing:
        raise RuntimeError("Cannot capture MegaGDN without attention metadata")
    if not hasattr(layer, "_mega_gdn_weights"):
        if capturing:
            raise RuntimeError("Profile MegaGDN weights before graph capture")
        pack_mega_gdn_weights(layer)
    if (
        meta is None
        or meta.num_prefills
        or meta.num_decodes
        or not meta.num_spec_decodes
        or meta.num_spec_decode_tokens != x.size(0)
    ):
        return AscendGatedDeltaNetAttention.forward(layer, x)

    # Pure speculative batches have identity token order. Use the same views
    # as commit_recoverssm_state, excluding any padded request slots.
    n = meta.num_spec_decodes
    commit = meta.recoverssm_commit
    if commit is None:
        raise RuntimeError("MegaGDN needs RecoverSSM checkpoint indices")

    wait_for_kv_layer_from_connector(name)
    *weights, qs, bs, out_scale = layer._mega_gdn_weights
    y = load_mega_gdn()(
        _nd(x.contiguous()),
        *weights,
        *layer.kv_cache,
        commit.query_start_loc[: n + 1],
        commit.state_indices[:n, 0],
        qkvz_scale=qs,
        ba_scale=bs,
        o_scale=out_scale,
        gated_eps=layer.layer_norm_epsilon,
        backend="ascendc",
    )
    maybe_save_kv_layer_to_connector(name, [])
    return y


@eager_break_during_capture
def _write_decode(x: torch.Tensor, output: torch.Tensor, name: str) -> None:
    output.copy_(_run_decode(x, name))


def _fake_decode(x: torch.Tensor, name: str) -> torch.Tensor:
    return torch.empty_like(x)


def _fake_write(x: torch.Tensor, output: torch.Tensor, name: str) -> None:
    pass


direct_register_custom_op(
    op_name="mega_gdn_decode", op_func=_run_decode, fake_impl=_fake_decode, mutates_args=[], dispatch_key="PrivateUse1"
)
direct_register_custom_op(
    op_name="mega_gdn_decode_with_output",
    op_func=_write_decode,
    fake_impl=_fake_write,
    mutates_args=["output"],
    dispatch_key="PrivateUse1",
)


def mega_gdn_forward(layer, hidden_states: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
    # Piecewise capture needs a stable destination across the graph break.
    mode = layer.vllm_config.compilation_config.cudagraph_mode
    if output is None and mode == CUDAGraphMode.FULL_DECODE_ONLY:
        return torch.ops.vllm.mega_gdn_decode(hidden_states, layer.prefix)
    dest = torch.empty_like(hidden_states) if output is None else output[: hidden_states.size(0)]
    torch.ops.vllm.mega_gdn_decode_with_output(hidden_states, dest, layer.prefix)
    return dest
