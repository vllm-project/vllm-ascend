import torch
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

from ..base import AscendAttentionScheme


def _quant_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor):
    if param.numel() == 1 and loaded_weight.numel() == 1:
        param.data.fill_(loaded_weight.item())
    else:
        # ModelSlim exports the per-channel V cache scale as a column vector
        # ([hidden, 1]); flatten it first. The loader delivers the FULL-width
        # scale on every rank (attention-module parameters bypass the
        # ColumnParallelLinear sharding), so slice it here following the same
        # rule vLLM uses to replicate KV heads under GQA TP: with
        # num_kv_heads < tp_size each head is replicated across
        # tp_size // num_kv_heads ranks and rank r owns the slice of
        # head r // (tp_size // num_kv_heads); otherwise a plain narrow.
        # Some recipes store one set of per-channel scales shared by every KV
        # head; tile it out to this rank's head count first.
        if loaded_weight.dim() != 1:
            loaded_weight = loaded_weight.flatten()
        if loaded_weight.numel() < param.numel() and param.numel() % loaded_weight.numel() == 0:
            loaded_weight = loaded_weight.repeat(param.numel() // loaded_weight.numel())
        if loaded_weight.numel() != param.numel():
            tp_rank = get_tensor_model_parallel_rank()
            tp_size = get_tensor_model_parallel_world_size()
            head_dim = param.numel()  # this rank's full (possibly replicated) head width
            total = loaded_weight.numel()
            num_heads_total = total // head_dim if total % head_dim == 0 else None
            if num_heads_total is None or num_heads_total < 1:
                raise AssertionError(
                    "[vllm-ascend/MXFP8_PER_CHANNEL] Cannot map V cache scale of "
                    f"{total} elements onto a per-rank head width of {head_dim} "
                    f"(TP size {tp_size}, TP rank {tp_rank})."
                )
            heads_per_rank_group = max(1, tp_size // num_heads_total)
            src_head = tp_rank // heads_per_rank_group
            loaded_weight = loaded_weight.narrow(0, src_head * head_dim, head_dim)
        assert param.numel() == loaded_weight.numel(), (
            "[vllm-ascend/MXFP8_PER_CHANNEL] V cache scale size mismatch: parameter "
            f"has {param.numel()} elements but the sliced weight has "
            f"{loaded_weight.numel()} (TP size "
            f"{get_tensor_model_parallel_world_size()}, TP rank "
            f"{get_tensor_model_parallel_rank()})."
        )
        param.data.copy_(loaded_weight.view_as(param))


def normalize_mxfp_v_scale(raw: torch.Tensor) -> None:
    """Map zero-absmax calibration bytes to E8M0 scale one for both cache and reciprocal."""
    # Ascend MaskedFill supports signed bytes. Zero and 127 have the same bit patterns.
    signed = raw.view(torch.int8)
    signed.masked_fill_(signed == 0, 127)


def update_mxfp_v_scale(layer: torch.nn.Module, raw: torch.Tensor, dtype: torch.dtype, reciprocal_name: str) -> None:
    """Keep runtime scales independent of the discardable checkpoint parameter."""
    normalize_mxfp_v_scale(raw)
    reciprocal = torch.exp2(127 - raw.float()).to(dtype)
    if hasattr(layer, "_v_cache_scale"):
        # Captured graphs and page refillers retain both addresses.
        layer._v_cache_scale.copy_(raw)
        getattr(layer, reciprocal_name).copy_(reciprocal)
    else:
        layer.register_buffer("_v_cache_scale", raw.detach().clone(), persistent=False)
        layer.register_buffer(reciprocal_name, reciprocal, persistent=False)


def refresh_mxfp_v_scale(layer: torch.nn.Module, _kv_resident: bool) -> None:
    # Dense pages can be shared with Mamba. Refill them on KV wake or page reuse.
    dtype = layer.v_cache_scale_float_reciprocal.dtype
    update_mxfp_v_scale(layer, layer.v_cache_scale, dtype, "v_cache_scale_float_reciprocal")


class AscendC8MXFPKVCacheAttentionMethod(AscendAttentionScheme):
    """MXFP8 KV cache storage for dense-attention models.

    K/V are cached as FP8 E4M3 and their E8M0 scales are stored in extra
    cache tensors: K uses dynamic per-token-group scales written at scatter
    time, V uses the static per-channel E8M0 scale stored in the ModelSlim
    checkpoint. Enabled with ``--kv-cache-dtype mxfp8``.
    """

    def __init__(self, quant_description: dict, prefix: str):
        self.quant_description = quant_description
        self.prefix = prefix

    def create_weights(self, layer: torch.nn.Module) -> None:
        layer.kv_cache_torch_dtype = torch.float8_e4m3fn
        if hasattr(layer, "impl"):
            from vllm_ascend.attention.attention_c8_mxfp import (
                AscendC8MXFPAttentionBackend,
                AscendC8MXFPAttentionBackendImpl,
            )

            layer.attn_backend = AscendC8MXFPAttentionBackend
            layer.impl.__class__ = AscendC8MXFPAttentionBackendImpl
            # Changing __class__ does not invoke the new class's __init__, so
            # initialize the state the impl relies on here.
            layer.impl.enable_hamming_sparse = False

        # The checkpoint supplies the static V-cache scale in the fourth cache component.
        layer.static_kv_cache_components = (3,)
        hidden_size = layer.num_kv_heads * layer.head_size_v
        weight_param = torch.nn.Parameter(
            torch.full((hidden_size,), 127, dtype=torch.uint8),
            requires_grad=False,
        )
        layer.register_parameter("v_cache_scale", weight_param)
        # When loading weights, segment them according to TP
        weight_param.weight_loader = _quant_weight_loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        dtype = get_current_vllm_config().model_config.dtype
        update_mxfp_v_scale(layer, layer.v_cache_scale, dtype, "v_cache_scale_float_reciprocal")

    def apply(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache,
        attn_metadata,
        attn_type,
        scale,
        output,
    ) -> torch.Tensor:
        raise RuntimeError(
            "AscendC8MXFPKVCacheAttentionMethod.apply should not be called. "
            "C8_MXFP KV cache quantization is handled by the attention backend."
        )
