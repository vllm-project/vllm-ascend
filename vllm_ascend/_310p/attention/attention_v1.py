#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from typing import Any

import torch
import torch_npu
from vllm.v1.attention.backends.registry import (  # type: ignore
    AttentionBackendEnum,
    register_backend,
)

from vllm_ascend._310p.attention.attention_mask import (
    AttentionMaskBuilder310,
    is_compressed_mask_supported,
    make_dflash_window_mask,
)
from vllm_ascend._310p.attention.metadata_builder import (
    AscendAttentionMetadataBuilder310,
    get_query_lens_cpu,
)
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendAttentionState,
    AscendMetadata,
)

MASK_TYPE_NORM_COMPRESS_SELF_ATTENTION = 3
MASK_TYPE_NORM_COMPRESS_PAGED_ATTENTION = 5


@register_backend(AttentionBackendEnum.CUSTOM, "ASCEND")
class AscendAttentionBackend310(AscendAttentionBackend):
    def __init__(self, *args, **kwargs):
        """
        Initializes the 310P backend and sets up the device-specific mask builder.
        """
        super().__init__(*args, **kwargs)

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_type: str = "",
    ):
        """
        Determines the shape of the Key-Value (KV) cache tensor.

        The 310P hardware requires specific memory alignment for optimal performance.
        This method defines a 5D tensor shape where the head size dimension is
        split to ensure alignment to multiples of 16.

        Args:
            num_blocks (int): Number of memory blocks.
            block_size (int): Size of each block.
            num_kv_heads (int): Number of KV heads.
            head_size (int): Dimension size of each head.

        Returns:
            tuple: The specific 5D shape required by the hardware
                   (2, num_blocks, hidden_dim_aligned, block_size, 16).
        """
        # Align to a multiple of 16, as required by the 310P device.
        return (2, num_blocks, (num_kv_heads * head_size) // 16, block_size, 16)

    @staticmethod
    def get_impl_cls():
        """
        Returns the implementation class for the attention operations.
        """
        return AscendAttentionBackendImpl310

    @staticmethod
    def get_builder_cls() -> type["AscendAttentionMetadataBuilder"]:
        """
        Returns the metadata builder class specifically for 310P.
        """
        return AscendAttentionMetadataBuilder310

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [128, 64]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        # Keep the 310P default at 128 rather than selecting 64 (the upstream
        # default since vLLM #63231), which regresses paged decode performance.
        # Explicit --block-size values bypass this hook and remain unaffected.
        return 128


class AscendAttentionBackendImpl310(AscendAttentionBackendImpl):
    """
    Implementation of attention operations (Prefill, Decode, Chunked Prefill)
    optimized for the Ascend 310P architecture.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.support_compressed_mask = is_compressed_mask_supported()

    def _flash_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor,
        seq_len: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if not self.support_compressed_mask:
            torch_npu._npu_flash_attention(
                query=query,
                key=key,
                value=value,
                mask=mask,
                seq_len=seq_len,
                scale_value=self.scale,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                out=output,
            )
            return output

        torch_npu._npu_flash_attention_v3(
            query=query,
            key=key,
            value=value,
            mask=mask,
            seq_len=seq_len,
            scale_value=self.scale,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            mask_type=MASK_TYPE_NORM_COMPRESS_SELF_ATTENTION,
            out=output,
        )
        return output

    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        return self._flash_attention(
            query,
            key,
            value,
            attn_metadata.attn_mask,
            attn_metadata.seq_lens,
            output,
        )

    def forward_paged_attention(
        self,
        query: Any,
        attn_metadata: AscendMetadata,
        output: Any | None = None,
    ) -> Any:
        """
        Executes Paged Attention (typically for the decode phase).

        Ensures that the sequence length metadata is on the correct device
        before invoking the base implementation.

        Args:
            query (Any): The query tensor.
            attn_metadata (AscendMetadata): Metadata associated with the attention request.
            output (Any | None): Optional output tensor.

        Returns:
            Any: The result of the attention operation.
        """
        if attn_metadata.seq_lens.device != query.device:
            # Pageable H2D is illegal under NPU GLOBAL ACLGraph capture.
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError(
                    "310P paged attention: seq_lens must already be on-device before "
                    "ACLGraph capture; move it outside torch.npu.graph()."
                )
            attn_metadata.seq_lens = attn_metadata.seq_lens.to(
                device=query.device,
                non_blocking=True,
            )

        torch_npu._npu_paged_attention(
            query=query,
            key_cache=self.key_cache,
            value_cache=self.value_cache,
            num_kv_heads=self.num_kv_heads,
            num_heads=self.num_heads,
            scale_value=self.scale,
            block_table=attn_metadata.block_tables,
            context_lens=attn_metadata.seq_lens,
            out=output,
        )
        return output

    def forward_prefill_310(self, query, key, value, attn_metadata, output):
        """
        Executes Flash Attention for the prefill phase on 310P.

        This method handles memory alignment padding. If the query shape implies
        padding (aligned_tokens > real_tokens), it adjusts the sequence length
        of the last request to account for the delta, ensuring the NPU operator
        processes the data correctly.

        Args:
            query, key, value: Input tensors.
            attn_metadata (AscendMetadata): Attention metadata containing masks and seq_lens.
            output: Output tensor.

        Returns:
            The output tensor after flash attention.
        """
        real_tokens = int(attn_metadata.seq_lens.sum().item())
        seq_len = attn_metadata.seq_lens
        aligned_tokens = int(query.shape[0])
        delta = aligned_tokens - real_tokens

        # Adjust sequence length if padding (alignment) was applied to the inputs
        if delta:
            seq_len = seq_len.clone()
            seq_len[-1] += delta

        mask = attn_metadata.attn_mask
        return self._flash_attention(query, key, value, mask, seq_len, output)

    def forward_chunked_prefill_310(self, query, attn_metadata, output):
        """
        Executes SplitFuse (Chunked Prefill) attention on 310P.

        This handles scenarios where the prefill is split into chunks. It prepares
        the necessary metadata (query lengths, block tables) and generates the
        specific splitfuse mask before calling the NPU operator.

        Args:
            query: The query tensor.
            attn_metadata (AscendMetadata): Metadata containing start locations and block tables.
            output: The output tensor.
        """
        num_actual_tokens = int(attn_metadata.num_actual_tokens)
        query = query[:num_actual_tokens]
        output_slice = output[:num_actual_tokens]

        # Host qLens filled in AscendAttentionMetadataBuilder310.build(); eager fallback only.
        qlens = get_query_lens_cpu(attn_metadata)
        if qlens is None:
            from vllm_ascend.ascend_forward_context import _EXTRA_CTX

            if _EXTRA_CTX.capturing:
                raise RuntimeError(
                    "310P splitfuse requires attn_metadata.query_lens_cpu during graph capture; "
                    "ensure AscendAttentionMetadataBuilder310.build() ran before forward."
                )
            qsl_cpu = attn_metadata.query_start_loc.cpu()
            qlens = qsl_cpu[1:] - qsl_cpu[:-1]

        block_table = attn_metadata.block_tables

        if attn_metadata.seq_lens.device != query.device:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("310P splitfuse: seq_lens must already be on-device before ACLGraph capture.")
            attn_metadata.seq_lens = attn_metadata.seq_lens.to(
                device=query.device,
                non_blocking=True,
            )

        window = getattr(attn_metadata, "dflash_window", None)
        if window is not None:
            mask = getattr(attn_metadata, "dflash_window_mask", None)
            masks = getattr(attn_metadata, "dflash_window_masks", {})
            mask_key = (window, attn_metadata.causal)
            if mask is None:
                mask = masks.get(mask_key)
            if mask is None:
                lengths = attn_metadata.seq_lens_cpu
                width = max(int(lengths.max()), 1) if lengths.numel() else 1
                columns = torch.arange(width, device=query.device, dtype=torch.int32)
                mask = make_dflash_window_mask(
                    attn_metadata.dflash_query_positions, columns, window, attn_metadata.causal
                )
                masks[mask_key] = mask
            torch_npu._npu_paged_attention_splitfuse(
                query=query,
                key_cache=self.key_cache,
                value_cache=self.value_cache,
                mask=mask,
                block_table=block_table,
                seq_len=qlens,
                context_lens=attn_metadata.seq_lens,
                num_kv_heads=self.num_kv_heads,
                num_heads=self.num_heads,
                scale_value=self.scale,
                out=output_slice,
            )
            return output

        non_causal_draft = getattr(attn_metadata, "is_dflash_draft", False) and not attn_metadata.causal
        mask = getattr(attn_metadata, "chunk_causal_mask", None)
        if self.support_compressed_mask and mask is None:
            # splitfuse_v2 requires fixed ND [2048, 2048]; parent build() may set FRACTAL_NZ mask.
            if not non_causal_draft:
                mask = AttentionMaskBuilder310.get_compressed_splitfuse_mask(query.device)
            else:
                if self.sliding_window is not None:
                    raise RuntimeError("Missing 310P DFlash sliding-window metadata.")
                mask = AttentionMaskBuilder310.get_compressed_non_causal_mask(query.device)
            torch_npu._npu_paged_attention_splitfuse_v2(
                query=query,
                key_cache=self.key_cache,
                value_cache=self.value_cache,
                mask=mask,
                block_table=block_table,
                seq_len=qlens,
                context_lens=attn_metadata.seq_lens,
                num_kv_heads=self.num_kv_heads,
                num_heads=self.num_heads,
                scale_value=self.scale,
                mask_type=MASK_TYPE_NORM_COMPRESS_PAGED_ATTENTION,
                out=output_slice,
            )
            return output

        if non_causal_draft:
            raise NotImplementedError("310P non-causal paged attention requires SplitFuse v2.")

        # Generate the specific mask for splitfuse
        if mask is None:
            mask = AttentionMaskBuilder310.get_splitfuse_mask(attn_metadata, query.device)
        torch_npu._npu_paged_attention_splitfuse(
            query=query,
            key_cache=self.key_cache,
            value_cache=self.value_cache,
            mask=mask,
            block_table=block_table,
            seq_len=qlens,
            context_lens=attn_metadata.seq_lens,
            num_kv_heads=self.num_kv_heads,
            num_heads=self.num_heads,
            scale_value=self.scale,
            out=output_slice,
        )

        return output

    def forward_impl(self, query, key, value, kv_cache, attn_metadata, output):
        """
        Main dispatch method for attention operations.

        Routes the execution to Decode, Prefill, or Chunked Prefill methods
        based on the current attention state found in metadata.

        Args:
            query, key, value: Input tensors (Key/Value usually empty for decode/chunked).
            kv_cache: The KV cache structure.
            attn_metadata: Metadata determining the state (Prefill vs Decode).
            output: Tensor to write results to.

        Returns:
            The output tensor.

        Raises:
            NotImplementedError: If the attention state is not supported on 310P.
        """
        state = attn_metadata.attn_state
        # Condition for PrefillNoCache: No previous tokens have been processed yet
        if state == AscendAttentionState.PrefillNoCache:
            output = self.forward_prefill_310(query, key, value, attn_metadata, output)
        # Condition for DecodeOnly: Pure decoding phase where each request generates one token
        elif state == AscendAttentionState.DecodeOnly:
            output = self.forward_paged_attention(query, attn_metadata, output)
        # ChunkedPrefill / PrefillCacheHit: chunked prefill or mixed batches.
        # SpecDecoding: MTP uniform spec verify (splitfuse on 310P).
        elif (
            state in [AscendAttentionState.ChunkedPrefill, AscendAttentionState.PrefillCacheHit]
            or state == AscendAttentionState.SpecDecoding
        ):
            output = self.forward_chunked_prefill_310(query, attn_metadata, output)
        else:
            raise NotImplementedError(f"AscendAttentionState: {state} is not supported for 310P currently.")
        return output
