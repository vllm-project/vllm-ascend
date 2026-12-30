# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.attention.indexer_row_shard import (
    _PREFILL_SHARD_EXCHANGE_WORKSPACE,
    PREFILL_SHARD_GATHER_MAX_SKEW,
    balanced_indexer_row_shard,
    ensure_prefill_shard_exchange_workspace,
    exchange_prefill_shard_topk,
    get_indexer_prefill_row_shard_policy,
    prefill_shard_exchange_supported,
)
from vllm_ascend.device.device_op import A5DeviceAdaptor, DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.models.deepseek_v4.compressor import AscendCompressorMetadata
from vllm_ascend.models.deepseek_v4.indexer import (
    AscendDeepseekV4IndexerCache,
    AscendIndexerMetadata,
    AscendIndexerOps,
    DeepseekV4Indexer,
    IndexerOverlapPlan,
    get_indexer_kv_format,
    hadamard_linear,
    hadamard_scale,
    rotate_activation,
)
from vllm_ascend.utils import super_kernel_scope
from vllm_ascend.worker.device_metadata import DeviceMetadataStage

# Capabilities the A5 profile exposes for the DeepSeek V4 indexer cache.
_A5_INDEXER_CAPABILITIES = (HardwareCapability.DSV4_COMPRESSED_CACHE,)


def _make_indexer(topk_indices_buffer: torch.Tensor | None) -> DeepseekV4Indexer:
    indexer = DeepseekV4Indexer.__new__(DeepseekV4Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.topk_indices_buffer = topk_indices_buffer
    return indexer


class TestHadamardTransform:
    def test_linear_pads_and_scale_restores_original_shape(self):
        value = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        hadamard = torch.eye(4)

        projected, original_shape, original_dim = hadamard_linear(value, hadamard)
        actual = hadamard_scale(
            projected,
            original_shape,
            original_dim,
            scale=2.0,
        )

        assert projected.shape == (2, 4)
        assert original_shape == value.shape
        assert original_dim == 3
        assert torch.equal(actual, value * 2)

    def test_rotate_activation_uses_original_dimension_scale(self):
        value = torch.tensor([[1.0, 2.0, 3.0]])

        actual = rotate_activation(value, torch.eye(4))

        torch.testing.assert_close(actual, value * (3**-0.5))


class TestIndexerMetadata:
    def test_returns_cache_request_metadata_and_hadamard(self):
        request_metadata = object()
        hadamard = torch.eye(4)
        metadata = AscendIndexerMetadata(
            compressor=AscendCompressorMetadata(
                cache=SimpleNamespace(
                    req_metadata=request_metadata,
                    hadamard=hadamard,
                ),
                state=object(),
            )
        )

        actual_metadata, actual_hadamard = DeepseekV4Indexer._get_indexer_cache_metadata(metadata)

        assert actual_metadata is request_metadata
        assert actual_hadamard is hadamard


class TestIndexerTopKCache:
    def test_update_and_read_respect_offset_and_singleton_head(self):
        buffer = torch.full((4, 3), -1, dtype=torch.int32)
        indexer = _make_indexer(buffer)
        topk_indices = torch.tensor([[[1, 2, 3]], [[4, 5, 6]]], dtype=torch.int32)

        indexer._update_cached_topk_indices(topk_indices, offset=1)
        actual = indexer._get_cached_topk_indices(num_tokens=2, offset=1)

        assert actual.shape == (2, 1, 3)
        assert torch.equal(actual, topk_indices)
        assert torch.equal(buffer[0], torch.full((3,), -1, dtype=torch.int32))
        assert torch.equal(buffer[3], torch.full((3,), -1, dtype=torch.int32))

    def test_read_requires_buffer(self):
        indexer = _make_indexer(None)

        with pytest.raises(RuntimeError, match="topk_indices_buffer is required"):
            indexer._get_cached_topk_indices(num_tokens=1)

    def test_update_rejects_non_singleton_head_dimension(self):
        indexer = _make_indexer(torch.full((2, 3), -1, dtype=torch.int32))
        topk_indices = torch.ones((2, 2, 3), dtype=torch.int32)

        with pytest.raises(ValueError, match="singleton head dimension"):
            indexer._update_cached_topk_indices(topk_indices)


def _make_forward_metadata() -> tuple[AscendIndexerMetadata, torch.Tensor, torch.Tensor]:
    cos = torch.arange(4).view(2, 1, 1, 2)
    sin = -cos
    request_metadata = SimpleNamespace(cos={"layer": cos}, sin={"layer": sin})
    metadata = AscendIndexerMetadata(
        compressor=AscendCompressorMetadata(
            cache=SimpleNamespace(
                req_metadata=request_metadata,
                hadamard=torch.eye(4),
            ),
            state=object(),
        )
    )
    return metadata, cos, sin


class TestIndexerCacheUpdate:
    def test_updates_compressor_and_quantized_key_caches(self):
        indexer = _make_indexer(None)
        metadata, _, _ = _make_forward_metadata()
        hidden_states = torch.ones((2, 4))
        state_cache = torch.empty(0)
        key_cache = torch.empty(0)
        scale_cache = torch.empty(0)
        full_cache = torch.empty(0)
        kv_cache = (torch.empty(0),)
        key = torch.ones((2, 1, 4))
        rotated_key = torch.full_like(key, 2)
        key_scale = torch.ones((2, 1))
        slot_mapping = torch.zeros((2, 2), dtype=torch.int32)
        compressor = MagicMock(return_value=(key, slot_mapping))
        compressor.rotate = True
        indexer.compressor = compressor
        indexer.ops = SimpleNamespace(
            unpack_dsa_indexer_kv_cache=MagicMock(
                return_value=(
                    state_cache,
                    key_cache,
                    scale_cache,
                    full_cache,
                )
            ),
            quantize_key_and_update_cache=MagicMock(
                return_value=(None, key_scale),
            ),
            update_scale_cache=MagicMock(),
        )

        with patch(
            "vllm_ascend.models.deepseek_v4.indexer.rotate_activation",
            return_value=rotated_key,
        ) as rotate:
            indexer.update_cache(hidden_states, kv_cache, metadata)

        indexer.ops.unpack_dsa_indexer_kv_cache.assert_called_once_with(kv_cache)
        compressor.assert_called_once_with(
            hidden_states=hidden_states,
            state_cache=state_cache,
            metadata=metadata.compressor,
        )
        rotate.assert_called_once_with(key, metadata.compressor.cache.hadamard)
        indexer.ops.quantize_key_and_update_cache.assert_called_once_with(
            rotated_key,
            key_cache,
            full_cache,
            slot_mapping,
            scale_cache=scale_cache,
        )
        indexer.ops.update_scale_cache.assert_called_once_with(
            key_scale,
            scale_cache,
            slot_mapping,
        )


class TestIndexerForward:
    @pytest.mark.parametrize("use_multistream", [False, True])
    def test_routes_serial_and_multistream_paths(self, use_multistream: bool):
        indexer = _make_indexer(None)
        indexer.skip_topk = False
        indexer.use_index_cache = False
        execution_order: list[str] = []
        topk_indices = torch.tensor([[[1, 2, 3]], [[4, 5, 6]]])
        indexer_q = torch.ones((2, 2, 4))

        def select_serial(*args: Any, **kwargs: Any) -> torch.Tensor:
            assert kwargs == {"write_cache": True}
            execution_order.append("select")
            return topk_indices

        def compute_multistream(*args: Any) -> torch.Tensor:
            execution_order.append("compute")
            return indexer_q

        serial_select = MagicMock(side_effect=select_serial)
        multistream_compute = MagicMock(side_effect=compute_multistream)

        def select_multistream(*args: Any) -> torch.Tensor:
            execution_order.append("select_start")
            args[-1]()
            execution_order.append("select_end")
            return topk_indices

        multistream_select = MagicMock(side_effect=select_multistream)
        indexer._select_topk_serial = serial_select
        indexer._cv_compute_query_and_update_cache_multistream = multistream_compute
        indexer._select_topk_multistream = multistream_select
        metadata, cos, sin = _make_forward_metadata()
        compressed_kv = torch.ones((1, 1, 4))
        slot_mapping = torch.zeros((1, 2), dtype=torch.int32)

        def compute_attention_compressed_kv() -> tuple[torch.Tensor, torch.Tensor]:
            execution_order.append("compute_attention_compressed_kv")
            return compressed_kv, slot_mapping

        def scatter_attention_compressed_kv(
            actual_compressed_kv: torch.Tensor,
            actual_slot_mapping: torch.Tensor,
        ) -> None:
            assert actual_compressed_kv is compressed_kv
            assert actual_slot_mapping is slot_mapping
            execution_order.append("scatter_attention_compressed_kv")

        actual = indexer(
            layer_name="layer",
            hidden_states=torch.ones((2, 4)),
            qr=torch.ones((2, 4)),
            kv_cache=(torch.empty(0),),
            metadata=metadata,
            overlap_plan=IndexerOverlapPlan(
                compute_attention_compressed_kv=compute_attention_compressed_kv,
                scatter_attention_compressed_kv=scatter_attention_compressed_kv,
                aux_stream=object() if use_multistream else None,
            ),
        )

        assert actual is topk_indices
        indexer_call = multistream_compute.call_args if use_multistream else serial_select.call_args
        assert indexer_call.args[3] is metadata
        assert torch.equal(indexer_call.args[4], cos)
        assert torch.equal(indexer_call.args[5], sin)
        if use_multistream:
            assert execution_order == [
                "compute",
                "compute_attention_compressed_kv",
                "select_start",
                "scatter_attention_compressed_kv",
                "select_end",
            ]
            serial_select.assert_not_called()
        else:
            assert execution_order == [
                "select",
                "compute_attention_compressed_kv",
                "scatter_attention_compressed_kv",
            ]
            multistream_compute.assert_not_called()
            multistream_select.assert_not_called()

    @pytest.mark.parametrize(("capture", "fail"), [(False, False), (True, False), (True, True)])
    def test_multistream_exclusion_only_during_superkernel_capture(self, capture, fail):
        indexer = _make_indexer(None)
        indexer.skip_topk = False
        indexer.use_index_cache = False
        indexer._cv_compute_query_and_update_cache_multistream = MagicMock()
        topk = torch.zeros((2, 1, 3), dtype=torch.int32)
        indexer._select_topk_multistream = MagicMock(
            return_value=topk, side_effect=RuntimeError("indexer failure") if fail else None
        )
        metadata, _, _ = _make_forward_metadata()
        overlap_plan = IndexerOverlapPlan(
            compute_attention_compressed_kv=MagicMock(return_value=(torch.empty(0), torch.empty(0))),
            scatter_attention_compressed_kv=MagicMock(),
            aux_stream=object(),
        )
        with (
            patch.object(torch.npu, "super_kernel_scope_begin") as begin,
            patch.object(torch.npu, "super_kernel_scope_end") as end,
        ):
            with super_kernel_scope("full_model", capture):
                if fail:
                    with pytest.raises(RuntimeError, match="indexer failure"):
                        indexer("layer", torch.ones((2, 4)), torch.ones((2, 4)), (), metadata, overlap_plan)
                else:
                    assert indexer("layer", torch.ones((2, 4)), torch.ones((2, 4)), (), metadata, overlap_plan) is topk

            assert begin.call_args_list == ([call("full_model"), call(None)] if capture else [])
            assert end.call_args_list == ([call(None), call("full_model")] if capture else [])

    def test_skip_topk_reuses_cache_and_updates_attention_cache(self):
        topk_indices_buffer = torch.tensor(
            [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            dtype=torch.int32,
        )
        indexer = _make_indexer(topk_indices_buffer)
        indexer.skip_topk = True
        indexer.use_index_cache = True
        indexer._select_topk_serial = MagicMock()
        indexer._cv_compute_query_and_update_cache_multistream = MagicMock()
        indexer._select_topk_multistream = MagicMock()
        metadata, _, _ = _make_forward_metadata()
        compressed_kv = torch.ones((1, 1, 4))
        slot_mapping = torch.zeros((1, 2), dtype=torch.int32)
        compute = MagicMock(return_value=(compressed_kv, slot_mapping))
        scatter = MagicMock()

        actual = indexer(
            layer_name="layer",
            hidden_states=torch.ones((2, 4)),
            qr=torch.ones((2, 4)),
            kv_cache=(torch.empty(0),),
            metadata=metadata,
            overlap_plan=IndexerOverlapPlan(
                compute_attention_compressed_kv=compute,
                scatter_attention_compressed_kv=scatter,
                aux_stream=object(),
            ),
        )

        assert torch.equal(actual, topk_indices_buffer[:2].unsqueeze(1))
        indexer._select_topk_serial.assert_not_called()
        indexer._cv_compute_query_and_update_cache_multistream.assert_not_called()
        indexer._select_topk_multistream.assert_not_called()
        compute.assert_called_once_with()
        assert scatter.call_count == 1
        assert scatter.call_args.args[0] is compressed_kv
        assert scatter.call_args.args[1] is slot_mapping

    def test_serial_prepared_cache_selects_topk_without_cache_writes(self):
        indexer = _make_indexer(None)
        indexer.skip_topk = False
        indexer.use_index_cache = False
        indexer.n_heads = 1
        indexer.head_dim = 4
        indexer.rope_head_dim = 2
        indexer.softmax_scale = 1.0
        indexer.wq_b = MagicMock(side_effect=lambda value: value)
        indexer.weights_proj = MagicMock(return_value=torch.ones((2, 1)))
        indexer.compressor = MagicMock()
        indexer.ops = MagicMock()
        key_cache = object()
        scale_cache = object()
        indexer.ops.unpack_dsa_indexer_kv_cache.return_value = (
            object(),
            key_cache,
            scale_cache,
            object(),
        )
        quantized_query = torch.ones((2, 1, 4), dtype=torch.int8)
        query_scale = torch.ones((2, 1))
        topk_indices = torch.tensor([[[1, 2, 3]], [[4, 5, 6]]])
        indexer.ops.quantize_query.return_value = (quantized_query, query_scale)
        indexer.ops.select_topk.return_value = topk_indices
        metadata, _, _ = _make_forward_metadata()
        compute = MagicMock()
        scatter = MagicMock()

        with (
            patch(
                "vllm_ascend.models.deepseek_v4.indexer._is_w8a8_dynamic",
                return_value=False,
            ),
            patch.object(
                torch.ops._C_ascend,
                "inplace_partial_rotary_mul",
                create=True,
            ),
        ):
            actual = indexer(
                layer_name="layer",
                hidden_states=torch.ones((2, 4)),
                qr=torch.ones((2, 4)),
                kv_cache=(torch.empty(0),),
                metadata=metadata,
                overlap_plan=IndexerOverlapPlan(
                    compute_attention_compressed_kv=compute,
                    scatter_attention_compressed_kv=scatter,
                    aux_stream=None,
                ),
                write_cache=False,
            )

        assert actual is topk_indices
        indexer.compressor.assert_not_called()
        indexer.ops.quantize_update_cache_and_select_topk.assert_not_called()
        indexer.ops.quantize_query.assert_called_once()
        select_args = indexer.ops.select_topk.call_args.args
        assert select_args[0] is quantized_query
        assert torch.equal(select_args[1], torch.ones((2, 1)))
        assert select_args[2] is query_scale
        assert select_args[3] is key_cache
        assert select_args[4] is scale_cache
        assert select_args[5] is metadata.compressor.cache.req_metadata
        compute.assert_not_called()
        scatter.assert_not_called()


class TestIndexerOps:
    def test_quantize_scatter_then_select_topk(self):
        indexer_ops = AscendIndexerOps(index_topk=3, indexer_kv_format="int8")
        key_cache = torch.empty((1, 1, 1, 4), dtype=torch.int8)
        scale_cache = torch.empty((1, 1, 1, 1), dtype=torch.float16)
        full_cache = torch.empty((1, 1, 1, 4), dtype=torch.uint8)
        query = torch.ones((2, 2, 4))
        quantized_query = torch.ones((2, 2, 4), dtype=torch.int8)
        query_scale = torch.ones((2, 2), dtype=torch.float16)
        key = torch.ones((1, 1, 4))
        weights = torch.ones((2, 2))
        slot_mapping = torch.zeros((1, 2), dtype=torch.int32)
        topk_indices = torch.tensor([[[1, 2, 3]]], dtype=torch.int32)
        metadata = SimpleNamespace(
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            seq_lens=torch.tensor([4], dtype=torch.int32),
            block_table=torch.tensor([[0]], dtype=torch.int32),
            qli_metadata=torch.empty(0, dtype=torch.int32),
            qli_cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32),
            qli_seqused_k=torch.tensor([1], dtype=torch.int32),
            qli_cmp_residual_k=torch.tensor([0], dtype=torch.int32),
        )
        qli = MagicMock(return_value=(topk_indices, None))

        with (
            patch.object(
                DeviceOperator,
                "indexer_quant_scatter",
                return_value=(quantized_query, query_scale, key, None),
            ) as quant_scatter,
            patch.object(
                DeviceOperator,
                "prepare_dsa_indexer_weights",
                side_effect=lambda value, **kwargs: value,
            ),
            patch.object(
                DeviceOperator,
                "prepare_dsa_indexer_key_scale",
                side_effect=lambda value, **kwargs: value,
            ),
            patch.object(
                DeviceOperator,
                "get_dsa_lightning_indexer_op",
                return_value=qli,
            ),
        ):
            actual = indexer_ops.quantize_update_cache_and_select_topk(
                query,
                key,
                weights,
                key_cache,
                scale_cache,
                full_cache,
                slot_mapping,
                metadata,
            )

        assert actual is topk_indices
        quant_scatter.assert_called_once_with(
            query,
            key,
            key_cache,
            scale_cache,
            full_cache,
            slot_mapping,
            indexer_kv_format="int8",
        )
        qli_kwargs = qli.call_args.kwargs
        assert qli_kwargs["query"] is quantized_query
        assert qli_kwargs["key"] is key_cache
        assert qli_kwargs["key_dequant_scale"] is scale_cache
        assert qli_kwargs["cu_seqlens_q"] is metadata.qli_cu_seqlens_q
        assert qli_kwargs["seqused_k"] is metadata.qli_seqused_k
        assert qli_kwargs["cmp_residual_k"] is metadata.qli_cmp_residual_k
        assert qli_kwargs["block_table"] is metadata.block_table
        assert qli_kwargs["metadata"] is metadata.qli_metadata
        assert qli_kwargs["topk"] == 3
        assert qli_kwargs["quant_mode"] == 2
        assert qli_kwargs["layout_q"] == "TND"
        assert qli_kwargs["layout_k"] == "PA_BBND"
        assert qli_kwargs["mask_mode"] == 3
        assert qli_kwargs["cmp_ratio"] == 4

    def test_mxfp4_select_topk_routes_to_packed_operator(self):
        indexer_ops = AscendIndexerOps(index_topk=5, indexer_kv_format="mxfp4")
        query = torch.zeros((2, 2, 64), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        key_cache = torch.zeros((1, 1, 1, 64), dtype=torch.uint8)
        scale_cache = torch.zeros((1, 1, 1, 4), dtype=torch.uint8)
        query_scale = torch.zeros((2, 2, 2, 2), dtype=torch.uint8).view(torch.float8_e8m0fnu)
        weights = torch.ones((2, 2))
        topk_indices = torch.tensor([[[1, 2]]], dtype=torch.int32)
        metadata = SimpleNamespace(
            block_table=torch.tensor([[0]], dtype=torch.int32),
            qli_metadata=torch.empty(0, dtype=torch.int32),
            qli_cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32),
            qli_seqused_k=torch.tensor([1], dtype=torch.int32),
            qli_cmp_residual_k=torch.tensor([0], dtype=torch.int32),
        )
        packaged_op = MagicMock(return_value=(topk_indices, None))

        with (
            patch.object(
                DeviceOperator,
                "get_dsa_lightning_indexer_op",
                return_value=packaged_op,
            ),
            patch.object(DeviceOperator, "prepare_dsa_indexer_weights", side_effect=lambda value, **kwargs: value),
            patch.object(DeviceOperator, "prepare_dsa_indexer_key_scale", side_effect=lambda value, **kwargs: value),
        ):
            actual = indexer_ops.select_topk(query, weights, query_scale, key_cache, scale_cache, metadata)

        assert actual is topk_indices
        packaged_op.assert_called_once()
        kwargs = packaged_op.call_args.kwargs
        assert kwargs["query"] is query
        assert kwargs["key"] is key_cache
        assert kwargs["quant_mode"] == 5
        assert kwargs["query_dequant_scale"] is query_scale
        assert kwargs["key_dequant_scale"] is scale_cache


class TestA5IndexerOperatorGetters:
    def test_a5_routes_to_the_packaged_pair(self):
        fake_op = MagicMock()
        fake_meta_op = MagicMock(return_value=object())
        with (
            patch.object(
                A5DeviceAdaptor,
                "_load_cann_quant_lightning_indexer_ops",
                lambda: (fake_meta_op, fake_op),
            ),
            patch.object(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2", create=True) as in_tree_op,
        ):
            assert A5DeviceAdaptor.get_dsa_lightning_indexer_op() is fake_op
            result = A5DeviceAdaptor.get_dsa_lightning_indexer_metadata(quant_mode=5, device="npu:0")
            assert result is fake_meta_op.return_value
            fake_meta_op.assert_called_once_with(quant_mode=5)
            in_tree_op.assert_not_called()


def _make_vllm_config_for_k_dtype(indexer_kv_dtype: str) -> SimpleNamespace:
    attention_config = SimpleNamespace(indexer_kv_dtype=indexer_kv_dtype)
    attention_config.resolve_indexer_kv_dtype = lambda default: (
        default if attention_config.indexer_kv_dtype == "auto" else attention_config.indexer_kv_dtype
    )
    return SimpleNamespace(
        attention_config=attention_config,
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )


class TestGetIndexerKVFormat:
    @pytest.mark.parametrize(
        ("indexer_kv_dtype", "supports_compressed_cache", "expected_format"),
        [
            ("auto", False, "int8"),
            ("int8", False, "int8"),
            ("auto", True, "fp8"),
            ("fp8", True, "fp8"),
            ("mxfp4", True, "mxfp4"),
        ],
    )
    def test_resolves_auto_to_platform_default_and_keeps_explicit_values(
        self,
        indexer_kv_dtype: str,
        supports_compressed_cache: bool,
        expected_format: str,
    ):
        vllm_config = _make_vllm_config_for_k_dtype(indexer_kv_dtype)

        with patch(
            "vllm_ascend.models.deepseek_v4.indexer.get_current_hardware_profile",
            return_value=SimpleNamespace(
                supports=lambda capability: supports_compressed_cache and capability in _A5_INDEXER_CAPABILITIES
            ),
        ):
            actual = get_indexer_kv_format(vllm_config)

        assert actual == expected_format

    @pytest.mark.parametrize(
        ("indexer_kv_dtype", "supports_compressed_cache"),
        [
            ("bf16", False),
            ("fp8", False),
            ("int8", True),
            ("mxfp4", False),
        ],
    )
    def test_rejects_unsupported_dtype_with_actionable_error(
        self,
        indexer_kv_dtype: str,
        supports_compressed_cache: bool,
    ):
        vllm_config = _make_vllm_config_for_k_dtype(indexer_kv_dtype)

        with (
            patch(
                "vllm_ascend.models.deepseek_v4.indexer.get_current_hardware_profile",
                return_value=SimpleNamespace(
                    supports=lambda capability: supports_compressed_cache and capability in _A5_INDEXER_CAPABILITIES
                ),
            ),
            pytest.raises(ValueError, match="is not supported by the DeepSeek V4"),
        ):
            get_indexer_kv_format(vllm_config)

    def test_mapping_does_not_depend_on_kv_cache_handler_registration_order(self):
        vllm_config = _make_vllm_config_for_k_dtype("fp8")
        with (
            patch(
                "vllm_ascend.models.deepseek_v4.indexer.get_current_hardware_profile",
                return_value=SimpleNamespace(supports=lambda capability: capability in _A5_INDEXER_CAPABILITIES),
            ),
            patch(
                "vllm_ascend.models.deepseek_v4.indexer.kv_cache_dtype_str_to_dtype",
                return_value=torch.uint8,
                create=True,
            ) as legacy_dtype_resolver,
        ):
            assert DeviceOperator.get_dsa_indexer_kv_dtype(get_indexer_kv_format(vllm_config)) == torch.float8_e4m3fn

        legacy_dtype_resolver.assert_not_called()


@pytest.mark.parametrize("block_size", [32, 64, 128])
def test_mxfp4_indexer_cache_spec_uses_packed_rows_and_keeps_c4_page_bucket(block_size):
    from vllm_ascend.attention.dsa_v1 import AscendDSAIndexerBackend
    from vllm_ascend.attention.utils import combine_cache_components
    from vllm_ascend.models.layer.attention import layer as layer_module
    from vllm_ascend.worker.v2.attn_utils import create_cache_component_views

    a5_profile = SimpleNamespace(supports=lambda capability: capability in _A5_INDEXER_CAPABILITIES)
    cache_config = SimpleNamespace(block_size=block_size, cache_dtype="auto")
    vllm_config = _make_vllm_config_for_k_dtype("mxfp4")
    vllm_config.cache_config = cache_config

    with patch.object(layer_module, "get_current_hardware_profile", return_value=a5_profile):
        a5_block_sizes = layer_module.get_dsv4_block_sizes()
        with (
            patch.object(layer_module, "DSV4_BLOCK_SIZES", a5_block_sizes),
            patch(
                "vllm_ascend.models.deepseek_v4.indexer.get_current_hardware_profile",
                return_value=a5_profile,
            ),
        ):
            cache = AscendDeepseekV4IndexerCache.__new__(AscendDeepseekV4IndexerCache)
            cache.compress_ratio = 4
            cache.cache_config = cache_config
            spec = cache.get_kv_cache_spec(vllm_config)

    assert spec.num_states == block_size
    assert spec.block_size == block_size * 4
    assert spec.tokens_per_state == 4
    assert (spec.head_size, spec.scale_dim, spec.scale_dtype) == (64, 4, torch.uint8)
    assert spec.dtype == torch.uint8
    assert spec.real_page_size_bytes == block_size * 68
    assert spec.unpadded_page_size_bytes == block_size * 68
    assert spec.page_size_padded == block_size * 132
    assert spec.page_size_bytes == spec.page_size_padded

    num_blocks = 2
    pitch = spec.page_size_padded
    backing = torch.zeros(num_blocks * pitch, dtype=torch.uint8)
    shapes, dtypes = AscendDSAIndexerBackend.get_runtime_shapes_and_dtypes(spec, num_blocks)
    data, scales = create_cache_component_views(backing, shapes, dtypes, pitch)
    assert shapes == (
        (num_blocks, block_size, 1, 64),
        (num_blocks, block_size, 1, 4),
    )
    assert dtypes == (torch.uint8, torch.uint8)
    assert data.stride(0) == scales.stride(0) == pitch
    assert scales.data_ptr() - data.data_ptr() == block_size * 64
    packed = combine_cache_components(data, scales)
    assert packed.shape == (num_blocks, block_size, 1, 68)
    assert packed.stride(0) == pitch

    data[1, 0, 0, 0] = 3
    scales[1, -1, 0, -1] = 5
    second_page = backing[pitch : 2 * pitch]
    assert second_page[0].item() == 3
    assert second_page[block_size * 68 - 1].item() == 5
    assert torch.count_nonzero(second_page[block_size * 68 :]) == 0


class TestPrefillRowShardPolicy:
    def test_indexer_declares_its_floors_to_the_shared_backend(self):
        policy = get_indexer_prefill_row_shard_policy("deepseek_v4")
        assert policy is not None
        # A fresh full chunk (8186 rows = mnbt 8192 minus the 7-token
        # speculative reserve) clears the row floor at TP8 but sits under the
        # cost floor: a prompt's first chunk keeps the replicated path while
        # continuation chunks shard.
        assert policy.min_rows_per_rank * 8 <= 8186
        assert sum((1 + row) // 4 for row in range(8186)) < policy.min_scored_pairs
        assert (
            balanced_indexer_row_shard(
                torch.tensor([8186]),
                torch.tensor([8186]),
                4,
                8,
                policy.min_rows_per_rank,
                policy.min_scored_pairs,
                max_skew=PREFILL_SHARD_GATHER_MAX_SKEW,
            )
            is None
        )
        assert (
            balanced_indexer_row_shard(
                torch.tensor([16372]),
                torch.tensor([8186]),
                4,
                8,
                policy.min_rows_per_rank,
                policy.min_scored_pairs,
                max_skew=PREFILL_SHARD_GATHER_MAX_SKEW,
            )
            is not None
        )


class TestPrefillShardExchangeWorkspace:
    def setup_method(self):
        _PREFILL_SHARD_EXCHANGE_WORKSPACE.clear()

    def test_workspace_is_shared_per_device(self):
        first = ensure_prefill_shard_exchange_workspace(torch.device("cpu"), 16, 512, 2 * 16)
        second = ensure_prefill_shard_exchange_workspace(torch.device("cpu"), 32, 512, 2 * 32)
        # The first reservation wins: a later call with larger bounds reuses the same pair.
        assert first[0].data_ptr() == second[0].data_ptr()
        assert first[1].data_ptr() == second[1].data_ptr()
        assert first[0].shape[0] == 16 and first[1].shape[0] == 2 * 16

    def test_reservation_predicate_is_pure_tp_non_full_graph(self):
        positive = SimpleNamespace(
            tensor_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        )
        assert prefill_shard_exchange_supported(positive, CUDAGraphMode.FULL_DECODE_ONLY)

        for override in (
            {"tensor_parallel_size": 1},
            {"prefill_context_parallel_size": 2},
            {"decode_context_parallel_size": 2},
        ):
            cfg = SimpleNamespace(**{**positive.__dict__, **override})
            assert not prefill_shard_exchange_supported(cfg, CUDAGraphMode.FULL_DECODE_ONLY)
        assert not prefill_shard_exchange_supported(positive, CUDAGraphMode.FULL)


class TestPrefillShardExchange:
    def setup_method(self):
        _PREFILL_SHARD_EXCHANGE_WORKSPACE.clear()

    @pytest.mark.parametrize("with_decode_rows", [False, True])
    def test_restores_global_order_and_keeps_padding_local(self, with_decode_rows):
        # Beyond the planner skew cap (4 x 5 > 2 x 9), so the lazily created
        # workspace still has to fit the padded gather.
        sizes = (5, 2, 1, 1)
        max_rows = max(sizes)
        local_topk = torch.arange(10, dtype=torch.int32).reshape(5, 1, 2)
        decode_topk = torch.tensor([[[100, 101]]], dtype=torch.int32) if with_decode_rows else None

        def fake_gather(gathered, local, group=None):
            for rank, size in enumerate(sizes):
                for row in range(max_rows):
                    target = gathered[rank * max_rows + row]
                    if row < size:
                        target.fill_(1000 + rank * 10 + row)
                    else:
                        target.fill_(-1)

        with (
            patch("torch.distributed.all_gather_into_tensor", side_effect=fake_gather),
            patch(
                "vllm_ascend.attention.indexer_row_shard.get_tp_group",
                return_value=SimpleNamespace(device_group="tp-group"),
            ),
        ):
            restored = exchange_prefill_shard_topk(local_topk, sizes, leading_topk=decode_topk)

        # The lazily created workspace holds tp x the largest slice (20 rows here,
        # beyond the skew cap) and bounds its gather buffer at 2x that capacity.
        scratch, gather = _PREFILL_SHARD_EXCHANGE_WORKSPACE[torch.device("cpu")]
        assert scratch.shape == (20, 2) and gather.shape == (2 * 20, 2)

        expected = torch.tensor(
            [
                [1000, 1000],
                [1001, 1001],
                [1002, 1002],
                [1003, 1003],
                [1004, 1004],
                [1010, 1010],
                [1011, 1011],
                [1020, 1020],
                [1030, 1030],
            ],
            dtype=torch.int32,
        )
        # Decode rows come first when the batch has any.
        if with_decode_rows:
            expected = torch.cat((decode_topk.reshape(1, 2), expected))
        assert restored.shape == (len(expected), 1, 2)
        assert torch.equal(restored.reshape(-1, 2), expected)
        # Padded rows never leave the exchange.
        assert (restored != -1).all()


def _make_prefill_shard(num_decode_tokens: int, start: int, stop: int) -> SimpleNamespace:
    return SimpleNamespace(
        num_decode_tokens=num_decode_tokens,
        start=start,
        stop=stop,
        sizes=(2, 2, 2),
        block_table=torch.tensor([[7], [8]], dtype=torch.int32),
        qli_metadata=torch.zeros(8, dtype=torch.int32),
        qli_cu_seqlens_q=torch.tensor([0, 1, 3], dtype=torch.int32),
        qli_seqused_k=torch.tensor([8, 9], dtype=torch.int32),
        qli_cmp_residual_k=torch.tensor([1, 2], dtype=torch.int32),
    )


class TestSelectTopkPrefillShard:
    def _ops(self) -> AscendIndexerOps:
        return AscendIndexerOps(index_topk=3, indexer_kv_format="int8")

    @pytest.mark.parametrize(
        ("num_decode_tokens", "start", "stop"),
        [
            pytest.param(0, 2, 4, id="prefill-only"),
            pytest.param(2, 4, 6, id="mixed-batch"),
        ],
    )
    def test_scores_the_decode_rows_plus_the_local_prefill_slice(self, num_decode_tokens, start, stop):
        ops = self._ops()
        query = torch.arange(48, dtype=torch.int8).reshape(6, 1, 8)
        weights = torch.arange(6, dtype=torch.float16).reshape(6, 1)
        query_scale = torch.arange(6, dtype=torch.float16).reshape(6, 1)
        key_cache = torch.empty(1, 1, 1, 8, dtype=torch.int8)
        scale_cache = torch.empty(1, 1, 1, 1, dtype=torch.float16)
        shard = _make_prefill_shard(num_decode_tokens, start, stop)
        num_local_rows = num_decode_tokens + stop - start
        local_topk = torch.arange(num_local_rows * 12, dtype=torch.int32).reshape(num_local_rows, 1, 12)
        gathered = torch.arange(96, dtype=torch.int32).reshape(8, 1, 12)
        qli = MagicMock(return_value=(local_topk, None))

        with (
            patch.object(DeviceOperator, "prepare_dsa_indexer_weights", side_effect=lambda v: v),
            patch.object(DeviceOperator, "prepare_dsa_indexer_key_scale", side_effect=lambda v: v),
            patch("vllm_ascend.models.deepseek_v4.indexer.wait_for_device_metadata") as wait,
            patch.object(DeviceOperator, "get_dsa_lightning_indexer_op", return_value=qli),
            patch(
                "vllm_ascend.models.deepseek_v4.indexer.exchange_prefill_shard_topk",
                return_value=gathered,
            ) as gather,
        ):
            actual = ops.select_topk(
                query,
                weights,
                query_scale,
                key_cache,
                scale_cache,
                SimpleNamespace(prefill_row_shard=shard),
            )

        assert actual is gathered
        wait.assert_called_once_with(DeviceMetadataStage.INDEXER, id(shard.qli_metadata))
        # Decode rows stay replicated in front of this rank's prefill slice,
        # and the QLI metadata is swapped for the rank-local copy.
        expected_rows = torch.tensor(list(range(num_decode_tokens)) + list(range(start, stop)))
        kwargs = qli.call_args.kwargs
        assert torch.equal(kwargs["query"], query.index_select(0, expected_rows))
        assert torch.equal(kwargs["weights"], weights.index_select(0, expected_rows))
        assert torch.equal(kwargs["query_dequant_scale"], query_scale.index_select(0, expected_rows))
        assert kwargs["cu_seqlens_q"] is shard.qli_cu_seqlens_q
        assert kwargs["block_table"] is shard.block_table
        assert kwargs["metadata"] is shard.qli_metadata
        gather.assert_called_once()
        gather_args, gather_kwargs = gather.call_args
        assert torch.equal(gather_args[0], local_topk[num_decode_tokens:])
        assert gather_args[1] is shard.sizes
        if num_decode_tokens:
            assert torch.equal(gather_kwargs["leading_topk"], local_topk[:num_decode_tokens])
        else:
            assert gather_kwargs["leading_topk"] is None
