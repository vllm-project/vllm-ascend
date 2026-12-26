from functools import wraps

from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.third_party.flash_linear_attention.ops import index as fla_index

from vllm_ascend._310p.attention.gdn_310 import AscendGatedDeltaNetAttention310
from vllm_ascend._310p.attention.gdn_checkpoint import initialize_gdn_checkpoints_310
from vllm_ascend._310p.ops.fla.idex import (
    prepare_chunk_indices_310,
    prepare_chunk_offsets_310,
)
from vllm_ascend.utils import is_rc_device

fla_index.prepare_chunk_indices = prepare_chunk_indices_310
fla_index.prepare_chunk_offsets = prepare_chunk_offsets_310

_original_gdn_init = QwenGatedDeltaNetAttention.__init__


@wraps(_original_gdn_init)
def _gdn_init_310(self, *args, **kwargs):
    _original_gdn_init(self, *args, **kwargs)
    initialize_gdn_checkpoints_310(self)


QwenGatedDeltaNetAttention.__init__ = _gdn_init_310
# Patch _warmup_prefill_kernels to no-op on 310P: triton.next_power_of_2 does
# not exist in the triton version used on 310P CI, and NPU does not use these
# CUDA warmup kernel anyway.
QwenGatedDeltaNetAttention._warmup_prefill_kernels = lambda self, qkv_or_qkvz, v_dim: None  # type: ignore[method-assign]
QwenGatedDeltaNetAttention._forward_core = AscendGatedDeltaNetAttention310._forward_core
QwenGatedDeltaNetAttention.get_state_dtype = AscendGatedDeltaNetAttention310.get_state_dtype

# 310P: make Qwen GDN use the 310P attention backend, including the
# MTP ACL graph padding replay fixes provided by gdn_attn_builder_310.py.
QwenGatedDeltaNetAttention.get_attn_backend = AscendGatedDeltaNetAttention310.get_attn_backend

# Vision pos-embed: 310P images do not install Triton, so upstream
# ``HAS_TRITON=False`` already selects ``pos_embed_interpolate_native``.
# No ``fast_pos_embed_interpolate`` rewrite is required.

if is_rc_device():
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend

    from vllm_ascend._310p.attention.gdn_attn_builder_310 import GDNAttentionMetadataBuilder310
    from vllm_ascend._310p.ops.qwen3vl_310 import rot_pos_emb_310

    # 310P RC: use blocking H2D in rot_pos_emb to avoid race with subsequent indexing.
    Qwen3_VisionTransformer.rot_pos_emb = rot_pos_emb_310  # type: ignore[method-assign]

    # Qwen3.5 on 310P RC uses upstream GDNAttentionBackend via MambaBase.get_attn_backend().
    GDNAttentionBackend.get_builder_cls = staticmethod(  # type: ignore[method-assign]
        lambda: GDNAttentionMetadataBuilder310
    )
