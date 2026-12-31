# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

from vllm_ascend.device.device_op import A5DeviceAdaptor, DeviceOperator
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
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

# Capabilities the A5 and A6 profiles expose for the DeepSeek V4 indexer cache.
_A5_INDEXER_CAPABILITIES = (HardwareCapability.DSV4_COMPRESSED_CACHE,)
_A6_INDEXER_CAPABILITIES = (
    HardwareCapability.DSV4_COMPRESSED_CACHE,
    HardwareCapability.HIF4_INDEXER_CACHE,
)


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

    def test_hif4_select_topk_passes_mode6_and_float32_scales(self):
        indexer_ops = AscendIndexerOps(index_topk=5, indexer_kv_format="hif4")
        query = torch.zeros((2, 2, 64), dtype=torch.uint8)
        key_cache = torch.zeros((1, 1, 1, 64), dtype=torch.uint8)
        scale_cache = torch.ones((1, 1, 1, 2), dtype=torch.float32)
        query_scale = torch.ones((2, 2, 2), dtype=torch.float32)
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
            patch.object(
                DeviceOperator,
                "prepare_dsa_indexer_key_scale",
                side_effect=A5DeviceAdaptor.prepare_dsa_indexer_key_scale,
            ),
        ):
            actual = indexer_ops.select_topk(query, weights, query_scale, key_cache, scale_cache, metadata)

        assert actual is topk_indices
        packaged_op.assert_called_once()
        kwargs = packaged_op.call_args.kwargs
        assert kwargs["query"] is query
        assert kwargs["key"] is key_cache
        assert kwargs["quant_mode"] == 6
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
        ("indexer_kv_dtype", "profile_capabilities", "expected_format"),
        [
            ("auto", (), "int8"),
            ("int8", (), "int8"),
            ("auto", _A5_INDEXER_CAPABILITIES, "fp8"),
            ("fp8", _A5_INDEXER_CAPABILITIES, "fp8"),
            ("mxfp4", _A5_INDEXER_CAPABILITIES, "mxfp4"),
            ("auto", _A6_INDEXER_CAPABILITIES, "fp8"),
            ("fp8", _A6_INDEXER_CAPABILITIES, "fp8"),
            ("mxfp4", _A6_INDEXER_CAPABILITIES, "mxfp4"),
            ("hif4", _A6_INDEXER_CAPABILITIES, "hif4"),
        ],
    )
    def test_resolves_auto_to_platform_default_and_keeps_explicit_values(
        self,
        indexer_kv_dtype: str,
        profile_capabilities: tuple[HardwareCapability, ...],
        expected_format: str,
    ):
        vllm_config = _make_vllm_config_for_k_dtype(indexer_kv_dtype)

        with patch(
            "vllm_ascend.models.deepseek_v4.indexer.get_current_hardware_profile",
            return_value=SimpleNamespace(supports=lambda capability: capability in profile_capabilities),
        ):
            actual = get_indexer_kv_format(vllm_config)

        assert actual == expected_format

    @pytest.mark.parametrize(
        ("indexer_kv_dtype", "profile_capabilities"),
        [
            ("bf16", ()),
            ("fp8", ()),
            ("int8", _A5_INDEXER_CAPABILITIES),
            ("int8", _A6_INDEXER_CAPABILITIES),
            ("mxfp4", ()),
            ("hif4", ()),
            ("hif4", _A5_INDEXER_CAPABILITIES),
        ],
    )
    def test_rejects_unsupported_dtype_with_actionable_error(
        self,
        indexer_kv_dtype: str,
        profile_capabilities: tuple[HardwareCapability, ...],
    ):
        vllm_config = _make_vllm_config_for_k_dtype(indexer_kv_dtype)

        with (
            patch(
                "vllm_ascend.models.deepseek_v4.indexer.get_current_hardware_profile",
                return_value=SimpleNamespace(supports=lambda capability: capability in profile_capabilities),
            ),
            pytest.raises(ValueError, match="is not supported by the DeepSeek V4"),
        ):
            get_indexer_kv_format(vllm_config)

    @pytest.mark.parametrize(
        ("device_type", "supports_compressed_cache", "supports_hif4"),
        [
            (AscendDeviceType.A6, True, True),
            (AscendDeviceType.A5, True, False),
            (AscendDeviceType.A2, False, False),
            (AscendDeviceType.A3, False, False),
            (AscendDeviceType._310P, False, False),
        ],
    )
    @pytest.mark.parametrize("indexer_kv_format", ["fp8", "mxfp4", "hif4"])
    def test_indexer_formats_are_gated_by_the_registered_profile(
        self,
        device_type,
        supports_compressed_cache,
        supports_hif4,
        indexer_kv_format,
    ):
        profile = get_hardware_profile(device_type)
        assert profile.supports(HardwareCapability.DSV4_COMPRESSED_CACHE) is supports_compressed_cache
        assert profile.supports(HardwareCapability.HIF4_INDEXER_CACHE) is supports_hif4
        vllm_config = _make_vllm_config_for_k_dtype(indexer_kv_format)
        supported = supports_hif4 if indexer_kv_format == "hif4" else supports_compressed_cache

        with patch("vllm_ascend.models.deepseek_v4.indexer.get_current_hardware_profile", return_value=profile):
            if supported:
                assert get_indexer_kv_format(vllm_config) == indexer_kv_format
            else:
                with pytest.raises(ValueError, match="is not supported by the DeepSeek V4"):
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


@pytest.mark.parametrize(
    ("indexer_kv_format", "scale_dim", "scale_dtype", "row_bytes"),
    [
        ("mxfp4", 4, torch.uint8, 68),
        ("hif4", 2, torch.float32, 72),
    ],
)
@pytest.mark.parametrize("block_size", [32, 64, 128])
def test_c4_indexer_cache_spec_uses_packed_rows_and_keeps_c4_page_bucket(
    block_size, indexer_kv_format, scale_dim, scale_dtype, row_bytes
):
    from vllm_ascend.attention.dsa_v1 import AscendDSAIndexerBackend
    from vllm_ascend.attention.utils import combine_cache_components
    from vllm_ascend.models.layer.attention import layer as layer_module
    from vllm_ascend.worker.v2.attn_utils import create_cache_component_views

    indexer_capabilities = _A6_INDEXER_CAPABILITIES if indexer_kv_format == "hif4" else _A5_INDEXER_CAPABILITIES
    profile = SimpleNamespace(supports=lambda capability: capability in indexer_capabilities)
    cache_config = SimpleNamespace(block_size=block_size, cache_dtype="auto")
    vllm_config = _make_vllm_config_for_k_dtype(indexer_kv_format)
    vllm_config.cache_config = cache_config

    with patch.object(layer_module, "get_current_hardware_profile", return_value=profile):
        a5_block_sizes = layer_module.get_dsv4_block_sizes()
        with (
            patch.object(layer_module, "DSV4_BLOCK_SIZES", a5_block_sizes),
            patch(
                "vllm_ascend.models.deepseek_v4.indexer.get_current_hardware_profile",
                return_value=profile,
            ),
        ):
            cache = AscendDeepseekV4IndexerCache.__new__(AscendDeepseekV4IndexerCache)
            cache.compress_ratio = 4
            cache.cache_config = cache_config
            layer_config = cache.get_kv_cache_config(vllm_config)

    assert layer_config.manager_cls is FullAttentionManager
    spec = layer_config.spec

    assert spec.num_states == block_size
    assert spec.block_size == block_size * 4
    assert spec.tokens_per_state == 4
    assert (spec.head_size, spec.scale_dim, spec.scale_dtype) == (64, scale_dim, scale_dtype)
    assert spec.dtype == torch.uint8
    assert spec.real_page_size_bytes == block_size * row_bytes
    assert spec.unpadded_page_size_bytes == block_size * row_bytes
    assert spec.page_size_padded == block_size * 132
    assert spec.page_size_bytes == spec.page_size_padded

    num_blocks = 2
    pitch = spec.page_size_padded
    backing = torch.zeros(num_blocks * pitch, dtype=torch.uint8)
    shapes, dtypes = AscendDSAIndexerBackend.get_runtime_shapes_and_dtypes(spec, num_blocks)
    data, scales = create_cache_component_views(backing, shapes, dtypes, pitch)
    assert shapes == (
        (num_blocks, block_size, 1, 64),
        (num_blocks, block_size, 1, scale_dim),
    )
    assert dtypes == (torch.uint8, scale_dtype)
    assert data.stride(0) == pitch
    assert scales.stride(0) * scales.element_size() == pitch
    assert scales.data_ptr() - data.data_ptr() == block_size * 64
    packed = combine_cache_components(data, scales)
    assert packed.shape == (num_blocks, block_size, 1, row_bytes)
    assert packed.stride(0) == pitch

    data[1, 0, 0, 0] = 3
    second_page = backing[pitch : 2 * pitch]
    assert second_page[0].item() == 3
    if scale_dtype == torch.uint8:
        scales[1, -1, 0, -1] = 5
    else:
        scales[1, -1, 0, -1] = 2.5
    scale_bytes = second_page[block_size * 64 : block_size * row_bytes]
    torch.testing.assert_close(scale_bytes.view(scale_dtype), scales[1].reshape(-1))
    assert torch.count_nonzero(second_page[block_size * row_bytes :]) == 0
