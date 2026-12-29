from vllm.third_party.flash_linear_attention.ops import index as fla_index

from vllm_ascend._310p.ops.fla.idex import (
    prepare_chunk_indices_310,
    prepare_chunk_offsets_310,
)
from vllm_ascend.utils import is_rc_device

fla_index.prepare_chunk_indices = prepare_chunk_indices_310
fla_index.prepare_chunk_offsets = prepare_chunk_offsets_310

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
