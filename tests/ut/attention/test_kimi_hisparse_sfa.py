# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

pytest.importorskip("vllm.v1.hisparse.backend")

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl  # noqa: E402
from vllm_ascend.models.kimi_k3.model_state import AscendKimiModelState  # noqa: E402
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers  # noqa: E402
from vllm_ascend.utils import vllm_version_is  # noqa: E402
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState  # noqa: E402


class _KDALayer(MambaBase):
    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        return ((2, 4), (4,))

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return (torch.float8_e4m3fn, torch.float32)

    @property
    def mamba_type(self):
        return None


@pytest.mark.parametrize(
    ("model_state", "hisparse", "page_dtype"),
    [
        (AscendKimiModelState, True, torch.int8),
        (AscendMambaHybridModelState, True, torch.float8_e4m3fn),
        (AscendMambaHybridModelState, False, torch.int8),
    ],
)
def test_hybrid_model_initializes_kda_state_views(monkeypatch, model_state, hisparse, page_dtype):
    slab = torch.zeros(192, dtype=torch.uint8)
    pages = slab.as_strided((3, 1, 1, 32), (64, 32, 32, 1), storage_offset=16).view(page_dtype)
    allocated = {"raw": pages, "tuple": (torch.empty(1),), "list": [torch.empty(1)]}
    layers = {name: _KDALayer() for name in allocated}
    bind_kv_cache_to_layers(allocated, layers)
    state = object.__new__(model_state)
    state.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=layers),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )
    group = SimpleNamespace(layer_names=[*layers, "connector_only"])
    parent_views = []
    monkeypatch.setattr(
        MambaHybridModelState, "initialize_kv_cache", lambda *_: parent_views.append(layers["raw"].kv_cache)
    )

    state.initialize_kv_cache(
        SimpleNamespace(kv_cache_groups=[group], hisparse_host_num_blocks=4 if hisparse else None), object()
    )

    assert len(parent_views) == 1 and parent_views[0] is layers["raw"].kv_cache
    assert allocated["raw"] is pages
    assert layers["tuple"].kv_cache is allocated["tuple"]
    assert layers["list"].kv_cache is allocated["list"]
    if not hisparse:
        assert layers["raw"].kv_cache is pages
        return

    conv, recurrent = layers["raw"].kv_cache
    assert conv.shape == (3, 2, 4) and conv.dtype == torch.float8_e4m3fn
    assert recurrent.shape == (3, 4) and recurrent.dtype == torch.float32
    conv[1].fill_(2)
    recurrent[2].fill_(3)
    expected = torch.zeros_like(slab)
    expected_pages = expected.as_strided(pages.shape, pages.stride(), pages.storage_offset())
    conv_bytes = conv[0].nbytes
    expected_pages[1, 0, 0, :conv_bytes].view(conv.dtype).fill_(2)
    expected_pages[2, 0, 0, conv_bytes : conv_bytes + recurrent[0].nbytes].view(recurrent.dtype).fill_(3)
    torch.testing.assert_close(slab, expected)


def test_cold_mixed_prefill_masks_padded_topk_during_capture():
    block_size, topk = 128, 2048
    num_input_tokens = 5
    query_start_loc = torch.tensor([0, 1, 2, 4], dtype=torch.int32)
    physical_decode = torch.full((2, topk), -1, dtype=torch.int32)
    physical_decode[:, 0] = torch.tensor([5, 6], dtype=torch.int32)
    slab = torch.empty((2, block_size, 656), dtype=torch.float8_e4m3fn)
    staged_table = torch.tensor([[1]], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_actual_tokens=4,
        num_decode_tokens=2,
        num_decodes=2,
        num_prefills=1,
        num_reqs=3,
        block_size=block_size,
        # Capture uses physical indices for padded rows; eager paged prefill trims them.
        hisparse_for_capture=True,
        query_start_loc=query_start_loc,
        prefill_valid_token_mask=torch.arange(num_input_tokens, dtype=torch.int32)[:, None] < query_start_loc[-1],
        # The metadata builder maps padding to the last request.
        req_id_per_token=torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
        prefill=SimpleNamespace(host_staging_plan=SimpleNamespace(block_size=block_size)),
    )

    def stage_prefill_rows(layer_index, host, metadata):
        reqs = metadata.req_id_per_token[metadata.num_decode_tokens :] - metadata.num_decodes
        return slab, staged_table, reqs

    def read_physical_indices(query, query_rope, packed_cache, physical_topk, **kwargs):
        # Treat the first selected address as the attention result so the test
        # can check the actual address translation without launching QSFA.
        first = physical_topk[:, 0].to(query.dtype)
        return first[:, None, None].expand_as(query)

    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8 = True
    impl.index_group_index = 0
    impl.index_group = SimpleNamespace(
        set_logical_topk_ready=lambda layer_index: None,
        physical_kv_cache=lambda layer_index: slab,
        stage_prefill_rows=stage_prefill_rows,
    )
    impl.hisparse_cache = SimpleNamespace(
        runtime=SimpleNamespace(
            host_cache=slab.view(-1, 656),
            cache_ops=SimpleNamespace(
                attention_lengths=(torch.arange(3, dtype=torch.int32), torch.tensor([256], dtype=torch.int32)),
                attention_capacity=256,
            ),
        ),
    )
    host_block_table = torch.zeros((3, 1), dtype=torch.int32)
    if vllm_version_is("0.35.0"):
        impl.hisparse_cache.source_block_table = host_block_table
        impl.hisparse_cache.swap_in = lambda *args, **kwargs: physical_decode
    else:
        impl.hisparse_cache.host_block_table = host_block_table
        impl.hisparse_cache.resolve_residency = lambda *args, **kwargs: physical_decode
    impl._attention_physical = read_physical_indices

    query = torch.empty((num_input_tokens, 12, 512), dtype=torch.bfloat16)
    query_tail = torch.empty((num_input_tokens, 12, 64), dtype=torch.bfloat16)
    logical = torch.full((num_input_tokens, 1, topk), -1, dtype=torch.int32)
    logical[2:, 0, 0] = torch.tensor([1, 2, 127], dtype=torch.int32)
    result = impl._execute_sparse_flash_attention_process(
        query, query_tail, (), logical, metadata, metadata.query_start_loc[1:], torch.ones(3, dtype=torch.int32)
    )

    torch.testing.assert_close(result[:, 0, 0], torch.tensor([5, 6, 129, 130, -1], dtype=torch.bfloat16))
