"""Mistral-only metadata adapter for the queued AscendC prefix prototype."""

import logging
import os
from pathlib import Path

import torch
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend, AscendSFAIndexerMetadataBuilder

from .model import AscendMistralIndexerBackend


LOGGER = logging.getLogger(__name__)
TOPK = 2048
_LIB = os.environ.get("QLI_PREFIX_LIB") or str(
    Path(__file__).resolve().parent / "libqli_prefix_torch.so"
)
if not Path(_LIB).is_file():
    raise RuntimeError(
        f"AscendC QLI prefix library not found at {_LIB}; "
        "build csrc/ or set QLI_PREFIX_LIB"
    )
torch.ops.load_library(_LIB)


class PrefixSelector:
    """Reuse one immutable index tensor within the current metadata instance."""

    def __init__(self, count, first_visible):
        self.count = count
        self.first_visible = first_visible
        self.indices = None

    def __call__(self, query, _weights, _indexer, _metadata, _query_scale):
        if self.indices is None:
            indices = torch.empty((self.count, TOPK), dtype=torch.int32, device=query.device)
            torch.ops.ml4_ascendc_trial.qli_prefix_out(indices, self.first_visible, 1)
            self.indices = indices.unsqueeze(1)
        return self.indices


class MistralPrefixMetadataBuilder(AscendSFAIndexerMetadataBuilder):
    def _build(self, common_attn_metadata, buffer_key, use_cached_rope, copy_rope, **kwargs):
        metadata = super()._build(common_attn_metadata, buffer_key, use_cached_rope, copy_rope, **kwargs)
        common = common_attn_metadata
        if (
            self._track_fp8_decode_tokens
            and self._qli_metadata_buffers is not None
            and self._qli_metadata_buffers.config.topk == TOPK
            and not metadata.pcp_partitioned
            and not self.use_dcp
            and not self.use_sharded_dcp
            and common.num_reqs == 1
            and self.decode_threshold < common.max_query_len
            and common.num_actual_tokens == common.num_input_tokens == common.max_query_len
            and common.seq_lens_cpu_upper_bound is not None
        ):
            visible = int(common.seq_lens_cpu_upper_bound[0])
            rows = common.num_actual_tokens
            if rows <= visible < TOPK:
                metadata.topk_selector = PrefixSelector(rows, visible - rows + 1)
                LOGGER.warning(
                    "Mistral prefix QLI selected rows=%d visible=%d", rows, visible
                )
        return metadata


class MistralPrefixBackend(AscendSFAIndexerBackend):
    @staticmethod
    def get_builder_cls():
        return MistralPrefixMetadataBuilder


class MistralPrefixIndexerBackend(AscendMistralIndexerBackend):
    @staticmethod
    def get_builder_cls():
        return MistralPrefixMetadataBuilder
