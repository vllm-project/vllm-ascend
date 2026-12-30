import torch
from vllm import envs
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.model_executor.models.qwen3 import Qwen3Attention
from vllm.model_executor.models.qwen3_moe import Qwen3MoeAttention
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLForConditionalGeneration,
    pos_embed_interpolate_native,
)
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.ops.layernorm import AscendRMSNorm
from vllm_ascend.ops.rotary_embedding import AscendMRotaryEmbedding, AscendRotaryEmbedding
from vllm_ascend.utils import enable_sp


def tensor_parallel_wrap(func):
    def wrap(*args, **kwargs):
        deepstack_input_embeds = func(*args, **kwargs)
        if deepstack_input_embeds is None or not enable_sp():
            return deepstack_input_embeds
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        deepstack_input_embeds.tensors = {
            k: v.chunk(tp_size)[tp_rank] for k, v in deepstack_input_embeds.tensors.items()
        }
        return deepstack_input_embeds

    return wrap


def _supports_qk_norm_rope(attn: Qwen3Attention) -> bool:
    """Check the layer geometry and worker settings fixed at model construction."""
    rope = attn.rotary_emb
    return (
        HAS_TRITON
        and type(rope) is AscendRotaryEmbedding
        and rope.is_neox_style
        and not rope.use_mtp
        and attn.head_dim == 128
        and rope.rotary_dim == attn.head_dim
        and 0 < attn.num_heads <= 16
        and 0 < attn.num_kv_heads <= 8
        and not envs.VLLM_BATCH_INVARIANT
        and get_current_hardware_profile().device_adaptor_family == DeviceAdaptorFamily.STANDARD
        and get_ascend_config().ascend_compilation_config.fuse_qknorm_rope
    )


def _can_fuse_qk_norm_rope(attn, positions: torch.Tensor, qkv: torch.Tensor) -> bool:
    if type(attn) is not Qwen3Attention:
        return False
    supported = getattr(attn, "_ascend_qk_norm_rope_supported", None)
    if supported is None:
        supported = _supports_qk_norm_rope(attn)
        # Avoid mutating the module while Dynamo traces the forward pass.
        if not torch.compiler.is_compiling():
            attn._ascend_qk_norm_rope_supported = supported
    if not supported:
        return False

    # Input layout and loaded weights (including optional bias) can change independently.
    cache = attn.rotary_emb.cos_sin_cache
    if (
        qkv.ndim != 2
        or qkv.shape[1] != attn.q_size + 2 * attn.kv_size
        or qkv.dtype != torch.bfloat16
        or not qkv.is_contiguous()
        or positions.ndim != 1
        or positions.shape[0] != qkv.shape[0]
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.device != qkv.device
        or not positions.is_contiguous()
        or cache.ndim != 2
        or cache.shape[1] != attn.head_dim
        or cache.dtype != qkv.dtype
        or cache.device != qkv.device
        or not cache.is_contiguous()
    ):
        return False
    for norm in (attn.q_norm, attn.k_norm):
        if type(norm) is not AscendRMSNorm or norm.bias_loaded:
            return False
        weight = norm.weight
        if (
            weight.shape != (attn.head_dim,)
            or weight.dtype != qkv.dtype
            or weight.device != qkv.device
            or not weight.is_contiguous()
        ):
            return False
    return attn.q_norm.variance_epsilon == attn.k_norm.variance_epsilon


def forward_with_split_qkv_rmsnorm_mrope(self, positions: torch.Tensor, hidden_states: torch.Tensor):
    qkv, _ = self.qkv_proj(hidden_states)
    use_qk_norm = getattr(self, "qk_norm", True)
    if use_qk_norm and isinstance(self.rotary_emb, AscendMRotaryEmbedding):
        cos_sin = self.rotary_emb.cos_sin_cache[positions]
        if cos_sin.device != qkv.device:
            cos_sin = cos_sin.to(qkv.device)
        if cos_sin.dtype != qkv.dtype:
            cos_sin = cos_sin.to(qkv.dtype)
        q, k, v, _ = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
            qkv=qkv,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            cos_sin=cos_sin,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            eps=self.q_norm.variance_epsilon,
            mrope_section=self.rotary_emb.mrope_section,
            is_interleaved=self.rotary_emb.mrope_interleaved,
            rope_dim=self.rotary_emb.rotary_dim,
        )
    elif use_qk_norm and _can_fuse_qk_norm_rope(self, positions, qkv):
        q, k, v = DeviceOperator.split_qkv_rmsnorm_rope(
            input=qkv,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            q_hidden_size=self.q_size,
            kv_hidden_size=self.kv_size,
            head_dim=self.head_dim,
            eps=self.q_norm.variance_epsilon,
            q_bias=None,
            k_bias=None,
            cos_sin_cache=self.rotary_emb.cos_sin_cache,
            positions=positions,
        )
    else:
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if use_qk_norm:
            q = self.q_norm(q.view(*q.shape[:-1], -1, self.head_dim)).view(q.shape)
            k = self.k_norm(k.view(*k.shape[:-1], -1, self.head_dim)).view(k.shape)
        q, k = self.rotary_emb(positions, q, k)
    attn_output = self.attn(q, k, v)
    output, _ = self.o_proj(attn_output)
    return output


Qwen3Attention.forward = forward_with_split_qkv_rmsnorm_mrope
Qwen3MoeAttention.forward = forward_with_split_qkv_rmsnorm_mrope
Qwen3VLForConditionalGeneration._get_deepstack_input_embeds = tensor_parallel_wrap(
    Qwen3VLForConditionalGeneration._get_deepstack_input_embeds
)


def _fast_pos_embed_interpolate(self, grid_thw: list[list[int]]) -> torch.Tensor:
    outputs = []
    for t, h, w in grid_thw:
        outputs.append(
            pos_embed_interpolate_native(
                self.pos_embed.weight,
                t,
                h,
                w,
                self.num_grid_per_side,
                self.spatial_merge_size,
                self.dtype,
            )
        )
    return torch.cat(outputs, dim=0)


Qwen3_VisionTransformer.fast_pos_embed_interpolate = _fast_pos_embed_interpolate


def patch_qwen3_vl_moe_pp_layer_range():
    try:
        from vllm.model_executor.models.qwen3_vl_moe import Qwen3MoeLLMForCausalLM
    except Exception:
        return

    if not hasattr(Qwen3MoeLLMForCausalLM, "start_layer"):
        Qwen3MoeLLMForCausalLM.start_layer = property(lambda self: self.model.start_layer)

    if not hasattr(Qwen3MoeLLMForCausalLM, "end_layer"):
        Qwen3MoeLLMForCausalLM.end_layer = property(lambda self: self.model.end_layer)


patch_qwen3_vl_moe_pp_layer_range()
