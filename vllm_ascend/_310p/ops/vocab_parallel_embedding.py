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

from __future__ import annotations

import torch
import torch.nn.functional as F
import torch_npu
from vllm.logger import logger
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE,
    UnquantizedEmbeddingMethod,
)

from vllm_ascend.ops.vocab_parallel_embedding import AscendParallelLMHead, AscendVocabParallelEmbedding
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ, maybe_trans_nz

_NZ_TILE = 16


class _NZLookup:
    """Read FP16 FRACTAL_NZ tiles without materializing a second vocabulary."""

    def __init__(self, weight: torch.Tensor, view: torch.Tensor):
        # The storage constructed from a raw pointer does not retain its owner.
        self.weight = weight
        vocab_size, hidden_size = weight.shape
        num_tiles = hidden_size // _NZ_TILE
        self.blocks = view.view(num_tiles, vocab_size, _NZ_TILE)
        self.offsets = torch.arange(num_tiles, dtype=torch.int32, device=weight.device) * vocab_size

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        shape = (*ids.shape, self.weight.shape[1])
        if ids.numel() == 1:
            # A single token is already contiguous in tile order during decode.
            return self.blocks.index_select(1, ids.reshape(-1)).reshape(shape)

        # Physical row (tile, token) = tile * vocab_size + token. Gather in
        # output order to avoid a second full-size tensor for transpose + copy.
        indices = ids.reshape(-1, 1).int() + self.offsets
        return self.blocks.view(-1, _NZ_TILE).index_select(0, indices.flatten()).view(shape)


class AscendUnquantizedEmbeddingMethod310(UnquantizedEmbeddingMethod):
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Only the standard 310P embedding is known to use ND lookup exclusively.
        layer.weight_nz = None if type(layer) is AscendVocabParallelEmbedding310 else maybe_trans_nz(layer.weight)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        lookup = getattr(layer, "_nz_lookup", None)
        return super().embedding(layer, input_) if lookup is None else lookup(input_)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = getattr(layer, "weight_nz", None)
        return F.linear(x, layer.weight if weight is None else weight, bias)


class AscendVocabParallelEmbedding310(AscendVocabParallelEmbedding):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        params_dtype: torch.dtype | None = None,
        org_num_embeddings: int | None = None,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(
            num_embeddings, embedding_dim, params_dtype, org_num_embeddings, padding_size, quant_config, prefix
        )
        if quant_config is None:
            self.quant_method = AscendUnquantizedEmbeddingMethod310()


class AscendParallelLMHead310(AscendParallelLMHead):
    """
    Register ParallelLMHead as a custom op for Atlas 310p.
    """

    def __init__(  # type: ignore[misc]
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        params_dtype: torch.dtype | None = None,
        org_num_embeddings: int | None = None,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        disable_tp: bool = False,
        quant_method: QuantizeMethodBase | None = None,
    ):
        super().__init__(
            num_embeddings,
            embedding_dim,
            bias,
            params_dtype,
            org_num_embeddings,
            padding_size,
            quant_config,
            prefix,
            disable_tp=disable_tp,  # type: ignore[call-arg]
            quant_method=quant_method,
        )

        if quant_config is None and quant_method is None:
            self.quant_method = AscendUnquantizedEmbeddingMethod310()


def _make_nz_lookup(weight: torch.Tensor) -> _NZLookup | None:
    """Borrow the NZ allocation with ordinary contiguous tile metadata."""
    vocab_size, hidden_size = weight.shape
    if vocab_size % _NZ_TILE or hidden_size % _NZ_TILE or weight.numel() // _NZ_TILE > torch.iinfo(torch.int32).max:
        return None
    if weight.untyped_storage().nbytes() != weight.nbytes:
        return None

    shape = (hidden_size // _NZ_TILE, vocab_size // _NZ_TILE, _NZ_TILE, _NZ_TILE)
    metadata = {
        "dtype": weight.dtype,
        "size": shape,
        "stride": (vocab_size * _NZ_TILE, _NZ_TILE**2, _NZ_TILE, 1),
        "storage_offset": 0,
        "npu_format": ACL_FORMAT_FRACTAL_ND,
    }
    try:
        # Use separate storage metadata so the LM head still sees FRACTAL_NZ.
        alias = torch_npu._C._construct_storage_from_data_pointer(weight.data_ptr(), weight.device, weight.nbytes)
        view = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(metadata, alias)
    except (AttributeError, TypeError, RuntimeError) as exc:
        logger.warning("Cannot construct a 310P NZ lookup view, keeping ND weights: %s", exc)
        return None
    if view.data_ptr() != weight.data_ptr() or view.shape != shape or view.dtype != weight.dtype:
        return None
    return _NZLookup(weight, view)


def _is_npu_nz(weight: torch.Tensor) -> bool:
    return weight.device.type == "npu" and int(torch_npu.get_npu_format(weight)) == ACL_FORMAT_FRACTAL_NZ


def compact_vocab_weights(model: torch.nn.Module) -> int:
    """Drop the original LM-head ND storage after ordinary loading finishes."""
    language_model = getattr(model, "language_model", model)
    embedding = getattr(getattr(language_model, "model", None), "embed_tokens", None)
    head = getattr(language_model, "lm_head", None)
    if type(embedding) is not AscendVocabParallelEmbedding310 or type(head) is not AscendParallelLMHead310:
        return 0
    if any(type(layer.quant_method) is not AscendUnquantizedEmbeddingMethod310 for layer in (embedding, head)):
        return 0

    weight, nz = head.weight, getattr(head, "weight_nz", None)
    if (
        nz is None
        or weight.device != nz.device
        or weight.dtype != torch.float16
        or nz.dtype != weight.dtype
        or nz.shape != weight.shape
        or weight.ndim != 2
        or not weight.is_contiguous()
        or not nz.is_contiguous()
        or weight.storage_offset()
        or nz.storage_offset()
        or weight.untyped_storage().nbytes() != weight.nbytes
        or nz.data_ptr() == weight.data_ptr()
        or not _is_npu_nz(nz)
    ):
        return 0

    released_bytes = weight.nbytes
    if weight is embedding.weight:
        lookup = _make_nz_lookup(nz)
        if lookup is None:
            return 0
        embedding._nz_lookup = lookup
        released_bytes -= lookup.offsets.nbytes
    elif weight.untyped_storage().data_ptr() == embedding.weight.untyped_storage().data_ptr():
        return 0

    # Preserve Parameter identity, including the tie between embedding and head.
    weight.data = nz
    head.weight_nz = None
    return released_bytes
