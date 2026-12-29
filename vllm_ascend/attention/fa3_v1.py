import torch
from flash_attn_npu_v3 import flash_attn_with_kvcache as _fa3_fn  # type: ignore[import-not-found]
from vllm.v1.attention.backend import AttentionBackend  # type: ignore
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
)
from vllm_ascend.attention.utils import KVCacheRuntimeShapes


class AscendFABackend(AttentionBackend):
    def __init__(self):
        super().__init__()

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        # vLLM #60271 added the batch-invariance support check in
        # `init_attn_backend` in both supported vLLM revisions.
        return True

    @staticmethod
    def get_impl_cls() -> type["AscendFAImpl"]:
        return AscendFAImpl

    @staticmethod
    def get_builder_cls() -> type["AscendAttentionMetadataBuilder"]:
        return AscendAttentionMetadataBuilder

    @classmethod
    def get_runtime_shapes_and_dtypes(
        cls,
        spec: AttentionSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
        """Describe FA3 training-consistency K/V views in NHD order."""
        if layout not in (KVCacheLayout.LBNHC, KVCacheLayout.BLNHC):
            raise ValueError(f"{cls.get_name()} only supports NHD KV cache layouts, got {layout.name}.")
        return AscendAttentionBackend.get_runtime_shapes_and_dtypes(
            spec,
            num_blocks,
            layout=layout,
            kernel_block_size=kernel_block_size,
        )

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_type: str = "",
    ) -> tuple[int, ...]:
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [128]


class AscendFAImpl(AscendAttentionBackendImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.sliding_window is not None:
            raise ValueError(
                "AscendFAImpl does not support sliding window attention. "
                "Please disable sliding window or use the default FIA backend."
            )
        if not self.vllm_config.model_config.enforce_eager:
            from vllm.config.compilation import CUDAGraphMode

            cudagraph_mode = self.vllm_config.compilation_config.cudagraph_mode
            if cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY:
                raise ValueError(
                    "AscendFAImpl does not support ACL graph capture with "
                    "FULL_DECODE_ONLY mode. Please set enforce_eager=True or "
                    "not set FULL_DECODE_ONLY or use the default FIA backend."
                )

    def _flash_attn_with_kvcache(
        self,
        query: torch.Tensor,
        block_table: torch.Tensor,
        actual_seq_lengths: torch.Tensor,
        seq_lens: torch.Tensor,
        is_causal: bool,
        max_seq_len: int,
    ):
        num_block, block_size, _, _ = self.key_cache.shape  # type: ignore
        key_fa_blk = self.key_cache.view(  # type: ignore
            num_block, block_size, self.num_kv_heads, self.head_size
        )
        value_fa_blk = self.value_cache.view(  # type: ignore
            num_block, block_size, self.num_kv_heads, self.head_size
        )

        attn_output = _fa3_fn(
            query,
            key_fa_blk,
            value_fa_blk,
            cache_seqlens=seq_lens,  # kv sequence length for each individual request (NOT cumulative)
            page_table=block_table,  # must match the block table for the corresponding q
            cu_seqlens_q=actual_seq_lengths,  # cumulative sequence length for q
            max_seqlen_q=max_seq_len,
            causal=is_causal,
            window_size=[-1, -1],
            rotary_interleaved=False,
            num_splits=1,
            softcap=0.0,
            attention_chunk=0,
            sm_margin=0,
            return_softmax_lse=False,
        )

        return attn_output

    def forward_impl(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor],
        attn_metadata,
        output: torch.Tensor,
    ):
        num_tokens = attn_metadata.actual_seq_lengths_q[-1]
        query = query[:num_tokens]

        num_decodes = attn_metadata.num_decodes
        num_decode_tokens = attn_metadata.num_decode_tokens
        num_prefills = attn_metadata.num_prefills
        outputs = []

        if num_decodes > 0:
            outputs.append(
                self._flash_attn_with_kvcache(
                    query[:num_decode_tokens],
                    attn_metadata.block_tables[:num_decodes, :],
                    attn_metadata.query_start_loc[: num_decodes + 1],
                    attn_metadata.seq_lens[:num_decodes].npu(),
                    num_decode_tokens > num_decodes,
                    max(attn_metadata.seq_lens[:num_decodes]),
                )
            )

        if num_prefills > 0:
            prefill_query_start_loc = attn_metadata.query_start_loc
            if num_decode_tokens > 0:
                prefill_query_start_loc = prefill_query_start_loc[num_decodes:] - num_decode_tokens
            outputs.append(
                self._flash_attn_with_kvcache(
                    query[num_decode_tokens:],
                    attn_metadata.block_tables[num_decodes:, :],
                    prefill_query_start_loc,
                    attn_metadata.seq_lens[num_decodes:].npu(),
                    True,  # enable causal for prefill
                    max(attn_metadata.seq_lens[num_decodes:]),
                )
            )

        if not outputs:
            raise ValueError("No attention output available")

        attn_output_fa = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        output[:num_tokens] = attn_output_fa[:num_tokens]
        return output
