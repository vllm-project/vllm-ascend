# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Consumer-specific V4.1 metadata and shared-buffer regressions."""

from dataclasses import fields
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.ut.attention.test_dsa_v41_cp import LAYER, PREFIXES, _batch, _build_planes
from tests.ut.attention.test_dsa_v41_cp import builders as pcp_builders
from vllm_ascend.attention import dsa_v41
from vllm_ascend.attention.context_parallel import dsa_cp, dsa_v41_cp
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec

builders = pcp_builders


class TestRoleMetadata:
    @pytest.mark.parametrize("pcp", [False, True])
    @pytest.mark.parametrize("role", ["State", "SWA", "Attention", "Indexer", "FoldedIndex"])
    def test_backend_selects_role_builder(self, monkeypatch, pcp, role):
        monkeypatch.setattr(dsa_v41_cp, "is_pcp_enabled", lambda: pcp)
        module = dsa_v41_cp if pcp else dsa_v41
        prefix = "AscendDSAV41PCP" if pcp else "AscendDSAV41"
        backend = getattr(dsa_v41, f"DeepseekV41{role}Backend")
        assert backend.get_builder_cls() is getattr(module, f"{prefix}{role}MetadataBuilder")

    @pytest.mark.parametrize("scenario", ["prefill", "mixed", "decode", "dummy"])
    @pytest.mark.parametrize("ratio", [1, 2])
    @pytest.mark.parametrize("deferred", [False, True])
    def test_non_pcp_matches_consumed_fields(self, builders, monkeypatch, scenario, ratio, deferred):
        templates = builders(world=1, max_seqs=4, ratio=ratio)
        config = templates["swa"].vllm_config.model_config.hf_text_config
        config.index_n_heads = 2
        config.index_head_dim = 2
        monkeypatch.setattr(dsa_v41_cp, "is_pcp_enabled", lambda: False)
        batch = _batch(2, 0, scenario)
        output = torch.ones(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)
        monkeypatch.setattr(
            torch.ops._C_ascend, "npu_sparse_flash_mla_metadata", Mock(return_value=output), raising=False
        )
        monkeypatch.setattr(
            torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", Mock(return_value=output), raising=False
        )
        rope = ({LAYER: batch.positions.float()}, {LAYER: -batch.positions.float()})
        role_by_kind = {"swa": "SWA", "long_kv": "Attention", "index_k": "Indexer", "compressor_state": "State"}
        results = []
        for specialized in (False, True):
            batch_cache: dict[str, Any] = {}
            group_caches: dict[int, dict[str, Any]] = {}
            metadata = {}
            for kind, template in templates.items():
                backend = getattr(dsa_v41, f"DeepseekV41{role_by_kind[kind]}Backend")
                builder_cls = backend.get_builder_cls() if specialized else dsa_v41.AscendDSAV41MetadataBuilder
                owner = builder_cls(
                    template.kv_cache_spec, template.layer_names, template.vllm_config, torch.device("cpu")
                )
                owner._supports_device_ops = kind != "compressor_state"
                owner._uses_a5_packed_cache = False
                owner._device_metadata_enabled = deferred
                group = int(kind in {"long_kv", "index_k"})
                common = dsa_cp.AscendDSAPCPMetadataBuilder._build_global_common_attn_metadata(
                    batch.context, group, batch.local
                )
                if batch.graph:
                    common = dsa_cp.AscendDSAPCPMetadataBuilder._build_graph_common_attn_metadata(
                        common, batch.context.global_batch.num_reqs
                    )
                metadata[kind] = owner.build(
                    0,
                    common,
                    num_actual_reqs=batch.context.global_batch.num_reqs,
                    common_v41_metadata=group_caches.setdefault(group, {}),
                    common_v41_batch_metadata=batch_cache,
                    full_graph_mode=batch.graph,
                    rope_views=rope,
                )
                for task in owner.take_device_metadata_tasks():
                    task.run()
            results.append(metadata)
        reference, actual = results
        for kind, result in actual.items():
            expected = reference[kind]
            fields = ["block_table", "query_start_loc", "seq_lens", "positions", "slot_mapping", "flat_slot_mapping"]
            if kind == "compressor_state":
                fields += ["c2_ring_metadata", "c2_complete_mask", "c2_source_positions"]
            else:
                fields += ["cache_seq_lens", "cmp_residual"]
                assert result.max_cache_seq_len == expected.max_cache_seq_len
            if kind in {"swa", "long_kv"}:
                fields.append("smla_metadata")
            if kind == "swa":
                fields += ["cos", "sin", "ori_mask_mode", "ori_win_left", "ori_win_right", "ori_topk_length"]
            if kind == "index_k":
                fields.append("qli_metadata")
            for name in fields:
                torch.testing.assert_close(getattr(result, name), getattr(expected, name))
        assert actual["swa"].seq_lens.data_ptr() == actual["long_kv"].seq_lens.data_ptr()
        assert actual["long_kv"].cache_seq_lens.data_ptr() == actual["index_k"].cache_seq_lens.data_ptr()
        assert actual["long_kv"].slot_mapping.data_ptr() == actual["index_k"].slot_mapping.data_ptr()


class TestSharedPCPMetadata:
    def test_prefill_override_only_isolates_request_counts(self, builders, monkeypatch):
        owners = [builders(specialized=True)["long_kv"] for _ in range(2)]
        batch_cache: dict[str, Any] = {}
        common = _batch(2, 0, "prefill").local
        counts = Mock(wraps=dsa_v41._request_counts)
        monkeypatch.setattr(dsa_v41, "_request_counts", counts)
        metadata = []
        for owner, prefill in zip(owners, (True, False)):
            metadata.append(
                dsa_v41.AscendDSAV41MetadataBuilder.build(
                    owner,
                    0,
                    common.replace(is_prefilling=torch.full_like(common.is_prefilling, prefill)),
                    build_query=False,
                    update_cache=False,
                    common_v41_metadata={},
                    common_v41_batch_metadata=batch_cache,
                    v41_prefill_override=True,
                )
            )
        assert counts.call_count == 2
        assert metadata[0].num_prefills > 0
        assert metadata[1].num_prefills == 0
        assert metadata[0].seq_lens.data_ptr() == metadata[1].seq_lens.data_ptr()
        assert metadata[0].cache_seq_lens.data_ptr() == metadata[1].cache_seq_lens.data_ptr()

    def test_replay_shares_pcp_and_rope_but_not_smla(self, builders, monkeypatch):
        original = builders(specialized=True)["swa"]
        duplicate = type(original)(
            original.kv_cache_spec, original.layer_names, original.vllm_config, torch.device("cpu")
        )
        duplicate.prepare_source_rope()
        owners = [original, duplicate]
        dsa_v41_cp.AscendDSAV41PCPMetadataBuilder.prepare_shared_buffers(owners)
        context_owner = original._pcp_context_owner
        prepare = Mock(wraps=context_owner._prepare_graph_pcp_context)
        monkeypatch.setattr(context_owner, "_prepare_graph_pcp_context", prepare)
        gather = Mock(wraps=torch.gather)
        monkeypatch.setattr(torch, "gather", gather)
        smla = Mock(return_value=torch.zeros(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32))
        monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_mla_metadata", smla, raising=False)
        batch = _batch(2, 0, "prefill")
        batch_cache: dict[Any, Any] = {}
        metadata = []
        for group, owner in enumerate(owners):
            owner._supports_device_ops = True
            owner._uses_a5_packed_cache = False
            replay_start = torch.zeros_like(batch.local.seq_lens)
            if group:
                query_lens = batch.local.query_start_loc[1:] - batch.local.query_start_loc[:-1]
                replay_start = batch.local.seq_lens - query_lens
            metadata.append(
                owner.build(
                    0,
                    batch.local.replace(
                        replay_start=replay_start,
                        pcp_context=batch.context,
                        pcp_cache_group_idx=group,
                    ),
                    common_v41_metadata={},
                    common_v41_batch_metadata=batch_cache,
                )
            )
        assert prepare.call_count == 1
        assert gather.call_count == 4
        assert smla.call_count == 2
        for group, result in enumerate(metadata):
            global_metadata = result.global_metadata
            assert global_metadata is not None
            torch.testing.assert_close(global_metadata.block_table, batch.context.global_block_tables[group])
            torch.testing.assert_close(global_metadata.flat_slot_mapping, batch.context.global_slot_mappings[group])
        assert metadata[0].seq_lens.data_ptr() == metadata[1].seq_lens.data_ptr()
        assert metadata[0].cos[LAYER].data_ptr() == metadata[1].cos[LAYER].data_ptr()
        assert metadata[0].smla_metadata.data_ptr() != metadata[1].smla_metadata.data_ptr()
        assert not torch.equal(metadata[0].ori_topk_length, metadata[1].ori_topk_length)

    def test_build_rebinds_shared_caches_for_each_invocation(self, builders, monkeypatch):
        builder = builders(specialized=True)["long_kv"]._global_builder
        prepare = Mock(wraps=builder._build_batch_metadata)
        monkeypatch.setattr(builder, "_build_batch_metadata", prepare)
        batches = []
        for _ in range(2):
            common = _batch(2, 0, "prefill").local
            group_cache: dict[str, Any] = {}
            batch_cache: dict[str, Any] = {}
            builder.build(0, common, common_v41_metadata=group_cache, common_v41_batch_metadata=batch_cache)
            assert builder.common_v41_metadata is group_cache
            assert builder.common_v41_batch_metadata is batch_cache
            batches.append(batch_cache["batch"])
        assert prepare.call_count == 2
        assert batches[0] is not batches[1]

    @pytest.mark.parametrize("kind", ["swa", "long_kv", "index_k", "compressor_state"])
    def test_request_metadata_accepts_optional_common_fields(self, builders, kind):
        owner = builders(specialized=True)[kind]
        common = _batch(2, 0, "prefill").local
        common = SimpleNamespace(
            **{
                field.name: getattr(common, field.name)
                for field in fields(common)
                if field.name not in {"attn_state", "is_prefilling", "causal"}
            }
        )
        metadata = owner._global_builder.build(0, common)
        assert metadata.attn_state is None
        assert metadata.is_prefilling is None
        assert metadata.causal is True

    @pytest.mark.parametrize("scenario", ["prefill", "decode", "dummy", "empty"])
    def test_roles_assemble_metadata_without_generic_dispatch(self, builders, monkeypatch, scenario):
        owners = builders(specialized=True)
        forbidden = Mock(side_effect=AssertionError("Unrelated metadata consumer was invoked"))
        monkeypatch.setattr(dsa_v41.AscendDSAV41MetadataBuilder, "build_req_metadata", forbidden)
        for kind, builder in owners.items():
            for consumer in (builder, builder._global_builder):
                if kind == "compressor_state":
                    monkeypatch.setattr(consumer, "_prepare_query_inputs", forbidden)
                    monkeypatch.setattr(consumer, "_build_cache_slots", forbidden)
                elif kind == "index_k":
                    monkeypatch.setattr(consumer, "_build_attention_query", forbidden)
                    monkeypatch.setattr(consumer, "_build_smla_metadata", forbidden)
                if consumer is builder._global_builder:
                    monkeypatch.setattr(consumer, "_prepare_query_inputs", forbidden)
        _build_planes(owners, _batch(2, 0, scenario))
        forbidden.assert_not_called()

    def test_state_cache_does_not_require_query_configuration(self, builders):
        owners = builders(specialized=True)
        state = owners["compressor_state"]
        config = state.vllm_config.model_config.hf_text_config
        del config.num_attention_heads
        del config.index_topk
        batch = _batch(2, 0, "prefill")
        metadata = state.build(0, batch.local)
        assert metadata.c2_ring_metadata is not None
        assert metadata.global_metadata.c2_ring_metadata is not None
        assert metadata.global_metadata.smla_metadata is None
        assert metadata.global_metadata.qli_metadata is None

    @pytest.mark.parametrize("scenario", ["prefill", "decode"])
    def test_folded_index_only_builds_resource_metadata(self, builders, monkeypatch, scenario):
        owner = builders(specialized=True)["index_k"]
        spec = AscendMLAAttentionSpec(
            block_size=8, num_kv_heads=1, head_size=544, dtype=torch.uint8, tokens_per_state=8
        )
        builder = dsa_v41_cp.AscendDSAV41PCPFoldedIndexMetadataBuilder(
            spec, owner.layer_names, owner.vllm_config, torch.device("cpu")
        )
        forbidden = Mock(side_effect=AssertionError("Folded resource must not prepare queries or writes"))
        for consumer in (builder, builder._global_builder):
            monkeypatch.setattr(consumer, "_prepare_query_inputs", forbidden)
            monkeypatch.setattr(consumer, "_build_cache_slots", forbidden)
            monkeypatch.setattr(consumer, "_prepare_cache_lengths", forbidden)
        batch = _batch(2, 0, scenario)
        metadata = builder.build(0, batch.local)
        for plane in (metadata, metadata.global_metadata):
            if plane is not None:
                assert plane.cache_kind == "index_k_folded"
                assert plane.slot_mapping.numel() == 0
                assert plane.smla_metadata is None
                assert plane.qli_metadata is None
        forbidden.assert_not_called()

    @pytest.mark.parametrize("scenario", ["prefill", "mixed", "decode", "dummy", "empty"])
    @pytest.mark.parametrize("decode_sharded", [False, True])
    @pytest.mark.parametrize("rank", [0, 1])
    @pytest.mark.parametrize("ratio", [1, 2])
    def test_shared_matches_consumed_fields(self, builders, scenario, decode_sharded, rank, ratio):
        reference = _build_planes(
            builders(rank=rank, decode_sharded=decode_sharded, ratio=ratio),
            _batch(2, rank, scenario, decode_sharded=decode_sharded),
        )
        owners = builders(rank=rank, decode_sharded=decode_sharded, specialized=True, ratio=ratio)
        actual = _build_planes(owners, _batch(2, rank, scenario, decode_sharded=decode_sharded))
        for kind, prefix in PREFIXES.items():
            expected, result = reference[prefix], actual[prefix]
            for name in ("block_table", "query_start_loc", "seq_lens", "positions"):
                torch.testing.assert_close(getattr(result, name), getattr(expected, name))
            if kind != "compressor_state":
                torch.testing.assert_close(result.cache_seq_lens, expected.cache_seq_lens)
                assert result.max_cache_seq_len == expected.max_cache_seq_len
            expected_cache = expected.global_metadata or expected
            result_cache = result.global_metadata or result
            for name in (
                "block_table",
                "slot_mapping",
                "flat_slot_mapping",
                "c2_ring_metadata",
                "c2_complete_mask",
                "c2_source_positions",
                "c2_source_cos",
                "c2_source_sin",
            ):
                torch.testing.assert_close(getattr(result_cache, name), getattr(expected_cache, name))
            if result.global_metadata is not None:
                torch.testing.assert_close(result.hidden_restore_idx, expected.hidden_restore_idx)
                assert result_cache.smla_metadata is None
                assert result_cache.qli_metadata is None
                if kind != "compressor_state" and result.num_actual_tokens:
                    assert result.slot_mapping.numel() == 0
                    assert result.flat_slot_mapping is None
                if kind == "compressor_state":
                    torch.testing.assert_close(result.c2_ring_metadata, expected.c2_ring_metadata)
                else:
                    assert result.c2_ring_metadata is None
            if kind == "swa" and result.num_actual_tokens:
                torch.testing.assert_close(result.cos[LAYER], expected.cos[LAYER])
                torch.testing.assert_close(result_cache.cos[LAYER], expected_cache.cos[LAYER])

    def test_shared_context_and_rope_have_stable_owners(self, builders, monkeypatch):
        owners = builders(specialized=True)
        original = owners["swa"]
        duplicate = type(original)(
            original.kv_cache_spec, original.layer_names, original.vllm_config, torch.device("cpu")
        )
        duplicate.prepare_source_rope()
        owners["second_swa"] = duplicate
        dsa_v41_cp.AscendDSAV41PCPMetadataBuilder.prepare_shared_buffers(owners.values())
        context_owner = original._pcp_context_owner
        prepare = Mock(wraps=context_owner._prepare_graph_pcp_context)
        monkeypatch.setattr(context_owner, "_prepare_graph_pcp_context", prepare)
        gather = Mock(wraps=torch.gather)
        monkeypatch.setattr(torch, "gather", gather)
        addresses = []
        for ordered in (list(owners.values()), list(reversed(list(owners.values())))):
            batch = _batch(2, 0, "prefill")
            shared: dict[tuple[str, int, int | None], Any] = {}
            results = [
                builder.build(
                    0,
                    batch.local,
                    num_actual_reqs=batch.local.num_reqs,
                    common_v41_metadata={},
                    common_v41_batch_metadata=shared,
                )
                for builder in ordered
            ]
            addresses.append(results[0].hidden_restore_idx.data_ptr())
            assert len({result.hidden_restore_idx.data_ptr() for result in results}) == 1
            swa_results = [result for result in results if result.cache_kind == "swa"]
            assert swa_results[0].cos[LAYER].data_ptr() == swa_results[1].cos[LAYER].data_ptr()
            assert swa_results[0].cos[LAYER].data_ptr() != swa_results[0].global_metadata.cos[LAYER].data_ptr()
        assert addresses[0] == addresses[1]
        assert prepare.call_count == 2  # Once per batch, independent of group count.
        assert gather.call_count == 8  # Two tables (cos/sin), two views, two batches.

    @pytest.mark.parametrize("vision_layers", [0, 24])
    def test_build_always_specializes_without_opt_in(self, builders, vision_layers):
        owners = builders(specialized=True)
        owners["swa"].vllm_config.model_config.hf_text_config.vision_n_layers = vision_layers
        batch = _batch(2, 0, "prefill")
        result = _build_planes(owners, batch)
        assert not hasattr(owners["swa"], "build_shared")
        for kind in ("swa", "long_kv", "index_k"):
            metadata = result[PREFIXES[kind]]
            assert metadata.slot_mapping.numel() == 0
            assert metadata.global_metadata.slot_mapping.numel() > 0
        assert result[PREFIXES["compressor_state"]].c2_ring_metadata is not None
        assert result[PREFIXES["compressor_state"]].global_metadata.c2_ring_metadata is not None

    def test_direct_build_without_batch_cache(self, builders):
        builder = builders(specialized=True)["swa"]
        batch = _batch(2, 0, "prefill")
        metadata = builder.build(0, batch.local)
        assert metadata.slot_mapping.numel() == 0
        slots = metadata.global_metadata.flat_slot_mapping
        torch.testing.assert_close(slots[: len(batch.slots)], batch.slots)
        assert torch.all(slots[len(batch.slots) :] == -1)

    @pytest.mark.parametrize("ratio", [1, 2])
    def test_query_operators_only_run_on_local_consumers(self, builders, monkeypatch, ratio):
        owners = builders(specialized=True, ratio=ratio)
        config = owners["swa"].vllm_config.model_config.hf_text_config
        config.index_n_heads = 2
        config.index_head_dim = 2
        for kind in ("swa", "long_kv", "index_k"):
            for builder in (owners[kind], owners[kind]._global_builder):
                builder._supports_device_ops = True
                builder._uses_a5_packed_cache = False
        output = torch.zeros(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)
        smla = Mock(return_value=output)
        qli = Mock(return_value=output)
        slots = Mock(wraps=dsa_v41.compressed_slot_mapping)
        monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_mla_metadata", smla, raising=False)
        monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", qli, raising=False)
        monkeypatch.setattr(dsa_v41, "compressed_slot_mapping", slots)
        result = _build_planes(owners, _batch(2, 0, "prefill"))
        assert smla.call_count == 2  # SWA and long-context attention.
        assert qli.call_count == 1  # Only the indexer.
        assert slots.call_count == (2 if ratio == 2 else 0)  # Global writes only.
        assert result[PREFIXES["swa"]].smla_metadata is not None
        assert result[PREFIXES["long_kv"]].smla_metadata is not None
        assert result[PREFIXES["index_k"]].qli_metadata is not None
        for prefix in PREFIXES.values():
            assert result[prefix].global_metadata.smla_metadata is None
            assert result[prefix].global_metadata.qli_metadata is None

    def test_buffer_owners_are_isolated_between_model_configs(self, builders):
        target = builders(specialized=True)
        draft = builders(specialized=True)
        dsa_v41_cp.AscendDSAV41PCPMetadataBuilder.prepare_shared_buffers([*target.values(), *draft.values()])
        assert target["swa"]._pcp_context_owner is not draft["swa"]._pcp_context_owner
        target_rope = target["swa"]._pcp_rope_buffers[LAYER]
        draft_rope = draft["swa"]._pcp_rope_buffers[LAYER]
        for target_buffer, draft_buffer in zip(target_rope[2:], draft_rope[2:]):
            assert target_buffer.data_ptr() != draft_buffer.data_ptr()

    def test_deferred_c2_tasks_have_separate_local_and_global_owners(self, builders):
        owners = builders(specialized=True)
        for builder in owners.values():
            builder.enable_device_metadata()
        metadata = _build_planes(owners, _batch(2, 0, "prefill"))
        tasks = [task for builder in owners.values() for task in builder.take_device_metadata_tasks()]
        state = metadata[PREFIXES["compressor_state"]]
        assert len(tasks) == 2
        assert {task.group_id for task in tasks} == {
            state.c2_metadata_group_id,
            state.global_metadata.c2_metadata_group_id,
        }
        assert state.c2_metadata_group_id != state.global_metadata.c2_metadata_group_id
        for task in tasks:
            assert task.stage == dsa_v41.DeviceMetadataStage.COMPRESSOR
            task.run()
        # Local controls describe four rank segments; global controls describe two requests.
        assert state.c2_ring_metadata[1].tolist() == [2, 2, 2, 2]
        assert state.global_metadata.c2_ring_metadata[1].tolist() == [8, 8]
        assert all(not builder.take_device_metadata_tasks() for builder in owners.values())

    def test_shared_batch_signature_is_recorded_and_checked(self, builders):
        builder = builders(specialized=True)["swa"]
        batch = _batch(2, 0, "prefill")
        shared: dict[tuple[str, int, int | None], Any] = {}
        kwargs = dict(
            common_v41_batch_metadata=shared,
            num_actual_reqs=batch.local.num_reqs,
        )
        builder.build(0, batch.local, **kwargs)
        cache = shared[("v41_pcp_specialized", id(builder.vllm_config), None)]
        # Explicit checks also execute when this regression is run with python -O.
        if "signature" not in cache:
            raise AssertionError("Batch signature was not recorded")
        try:
            builder.build(0, batch.local, full_graph_mode=True, **kwargs)
        except ValueError as exc:
            if "matching batch signatures" not in str(exc):
                raise
        else:
            raise AssertionError("Mismatched batch signature was accepted")

    def test_v41_build_does_not_call_v4_instance_helpers(self, builders, monkeypatch):
        forbidden = Mock(side_effect=AssertionError("V4 instance helper called by V4.1"))
        for name in ("_prepare_graph_pcp_context", "_build_local_common_attn_metadata"):
            monkeypatch.setattr(dsa_cp.AscendDSAPCPMetadataBuilder, name, forbidden)
        owners = builders(specialized=True)
        for scenario in ("prefill", "decode", "dummy", "empty"):
            _build_planes(owners, _batch(2, 0, scenario))
        forbidden.assert_not_called()


class TestCachedSentinelsAndConfig:
    def test_sentinel_reuses_tensor_per_value_dtype_and_device(self, builders):
        builder = builders(world=1, max_seqs=4)["swa"]
        zero_i32 = builder._sentinel(0, torch.int32)
        assert builder._sentinel(0, torch.int32, torch.device("cpu")) is zero_i32
        assert zero_i32.shape == ()
        assert zero_i32.dtype == torch.int32
        assert zero_i32.item() == 0

        neg_i32 = builder._sentinel(-1, torch.int32)
        zero_i64 = builder._sentinel(0, torch.int64)
        assert neg_i32 is not zero_i32
        assert zero_i64 is not zero_i32
        assert neg_i32.item() == -1
        assert zero_i64.dtype == torch.int64

    @pytest.mark.parametrize(
        "src_dtype,dst_dtype",
        [(torch.int32, torch.int32), (torch.int64, torch.int64), (torch.int64, torch.int32)],
    )
    def test_where_into_matches_torch_where_on_strided_views(self, builders, src_dtype, dst_dtype):
        builder = builders(world=1, max_seqs=4)["swa"]
        cond = torch.tensor([True, False, True, False])
        values = torch.tensor([10, 20, 30, 40], dtype=src_dtype)
        out_2d = torch.full((4, 2), 99, dtype=dst_dtype)
        builder._where_into(cond, values, -1, out_2d[:, 0])
        builder._where_into(~cond, values, 0, out_2d[:, 1])
        torch.testing.assert_close(out_2d[:, 0], torch.where(cond, values, -1).to(dst_dtype))
        torch.testing.assert_close(out_2d[:, 1], torch.where(~cond, values, 0).to(dst_dtype))

    @pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
    def test_build_cache_slots_eager_fallback_matches_reference(self, builders, slot_dtype):
        builder = builders(world=1, max_seqs=4, ratio=2)["long_kv"]._global_builder
        builder._supports_device_ops = True
        builder._uses_a5_packed_cache = False
        batch = _batch(2, 0, "prefill").local
        raw_slots = batch.slot_mapping[: batch.num_input_tokens].to(slot_dtype).clone()
        raw_slots[0] = -1
        common = batch.replace(slot_mapping=raw_slots)
        req = dsa_v41.AscendDSAV41Metadata(
            block_table=common.block_table_tensor[: common.num_reqs],
            query_start_loc=common.query_start_loc[: common.num_reqs + 1],
            seq_lens=common.seq_lens[: common.num_reqs],
            positions=common.positions[: common.num_input_tokens],
            slot_mapping=builder._empty_slot_mapping,
            cache_seq_lens=common.seq_lens[: common.num_reqs],
            cmp_residual=None,
            max_query_len=int(common.max_query_len),
            max_cache_seq_len=int(common.max_seq_len),
            num_reqs=common.num_reqs,
            num_actual_reqs=common.num_reqs,
            num_input_tokens=common.num_input_tokens,
            num_actual_tokens=common.num_input_tokens,
            num_prefills=common.num_reqs,
            num_decodes=0,
            is_compressor_state=False,
            cache_kind="long_kv",
            compress_ratio=2,
            storage_block_size=builder.kv_cache_spec.block_size,
        )
        builder.common_v41_metadata = {}
        builder._build_cache_slots(common, req)

        active = dsa_v41.compressed_slot_mapping(raw_slots, 2)
        valid_end = common.query_start_loc[common.num_reqs].clamp_max(common.num_input_tokens)
        valid = (active >= 0) & (torch.arange(common.num_input_tokens) < valid_end) & (req.positions.remainder(2) == 1)
        physical = active.clamp_min(0)
        expected_2d = torch.stack(
            [
                torch.where(valid, torch.div(physical, req.storage_block_size, rounding_mode="floor"), -1),
                torch.where(valid, physical.remainder(req.storage_block_size), -1),
            ],
            dim=1,
        ).to(torch.int32)
        expected_flat = torch.where(valid, active, -1).to(torch.int64)
        torch.testing.assert_close(req.slot_mapping, expected_2d)
        torch.testing.assert_close(req.flat_slot_mapping, expected_flat)

    def test_index_const_and_local_heads_memoize_config_reads(self, builders, monkeypatch):
        templates = builders(world=1, max_seqs=4, ratio=2)
        for kind in ("swa", "index_k"):
            config = templates[kind].vllm_config.model_config.hf_text_config
            config.index_n_heads = 2
            config.index_head_dim = 2
        output = torch.zeros(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)
        monkeypatch.setattr(
            torch.ops._C_ascend, "npu_sparse_flash_mla_metadata", Mock(return_value=output), raising=False
        )
        monkeypatch.setattr(
            torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", Mock(return_value=output), raising=False
        )
        spy = Mock(wraps=dsa_v41.get_config_value)
        monkeypatch.setattr(dsa_v41, "get_config_value", spy)
        batch = _batch(2, 0, "prefill").local

        for kind, cls in (
            ("swa", dsa_v41.AscendDSAV41SWAMetadataBuilder),
            ("index_k", dsa_v41.AscendDSAV41IndexerMetadataBuilder),
        ):
            template = templates[kind]
            owner = cls(template.kv_cache_spec, template.layer_names, template.vllm_config, torch.device("cpu"))
            owner._supports_device_ops = True
            owner._uses_a5_packed_cache = False
            spy.reset_mock()
            for _ in range(3):
                owner.build(0, batch, common_v41_metadata={}, common_v41_batch_metadata={})
            names = [call.args[1] for call in spy.call_args_list]
            assert len(names) == len(set(names)), f"{kind} re-read config keys across builds: {names}"
            if kind == "swa":
                assert "num_attention_heads" in names
                assert "head_dim" in names
            else:
                assert "index_n_heads" in names
                assert "index_head_dim" in names
                assert "index_topk" in names

    def test_c2_compressor_metadata_matches_with_cached_sentinels(self, builders):
        owner = builders(world=1, max_seqs=4, ratio=2)["compressor_state"]._global_builder
        owner._supports_device_ops = True
        owner._uses_a5_packed_cache = False
        batch = _batch(2, 0, "prefill").local
        block_table = batch.block_table_tensor[: batch.num_reqs].clone()
        block_table[1, 0] = 0
        common = batch.replace(
            block_table_tensor=block_table,
            slot_mapping=batch.slot_mapping[: batch.num_input_tokens],
        )
        meta = owner.build(0, common, common_v41_metadata={}, common_v41_batch_metadata={})
        starts = common.query_start_loc[: common.num_reqs].int()
        ends = common.query_start_loc[1 : common.num_reqs + 1].int()
        first_blocks = block_table[:, 0]
        live = (torch.arange(common.num_reqs) < common.num_reqs) & (first_blocks > 0)
        used = torch.where(live, (ends.clamp_max(common.num_input_tokens) - starts).clamp_min(0), 0)
        expected_ring4 = torch.where(used > 0, first_blocks, 0)
        expected_src_pos = torch.where(
            meta.c2_complete_mask,
            common.positions[: common.num_input_tokens] - 1,
            torch.zeros_like(common.positions[: common.num_input_tokens]),
        )
        torch.testing.assert_close(meta.c2_ring_metadata[4], expected_ring4.to(meta.c2_ring_metadata.dtype))
        torch.testing.assert_close(meta.c2_source_positions, expected_src_pos)

    def test_init_preallocates_common_sentinels(self, builders):
        builder = builders(world=1, max_seqs=4)["swa"]
        cpu = torch.device("cpu")
        for value in (0, -1):
            for dtype in (torch.int32, torch.int64):
                key = (value, dtype, cpu)
                assert key in builder._sentinel_tensors
                tensor = builder._sentinel_tensors[key]
                assert tensor.shape == ()
                assert tensor.dtype == dtype
                assert tensor.item() == value

    def test_sentinel_skips_caching_during_npu_graph_capture(self, builders, monkeypatch):
        builder = builders(world=1, max_seqs=4)["swa"]
        fake_npu = type("FakeNpu", (), {"is_current_stream_capturing": staticmethod(lambda: True)})()
        monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

        class _FakeDevice:
            type = "npu"

            def __init__(self, spec):
                self.spec = spec

            def __eq__(self, other):
                return isinstance(other, _FakeDevice) and self.spec == other.spec

            def __hash__(self):
                return hash(("npu", self.spec))

        real_full = torch.full
        created = []

        def _fake_full(shape, fill_value, *, dtype=None, device=None):
            t = real_full(shape, fill_value, dtype=dtype)
            created.append(t)
            return t

        monkeypatch.setattr(torch, "device", _FakeDevice)
        monkeypatch.setattr(torch, "full", _fake_full)
        key = (7, torch.int32, _FakeDevice("npu:0"))
        first = builder._sentinel(7, torch.int32, _FakeDevice("npu:0"))
        second = builder._sentinel(7, torch.int32, _FakeDevice("npu:0"))
        assert len(created) == 2
        assert first is not second
        assert key not in builder._sentinel_tensors

    def test_get_text_config_and_compress_ratios_memoize_on_stub(self, builders, monkeypatch):
        template = builders(world=1, max_seqs=4, ratio=2)["swa"]
        config = template.vllm_config.model_config.hf_text_config
        config.compress_ratios = [1, 2]
        spy = Mock(wraps=dsa_v41.get_config_value)
        monkeypatch.setattr(dsa_v41, "get_config_value", spy)

        stub = dsa_v41.AscendDSAV41SWAMetadataBuilder.__new__(dsa_v41.AscendDSAV41SWAMetadataBuilder)
        stub.vllm_config = template.vllm_config
        assert stub._get_text_config() is config
        assert stub._compress_ratios() == (1, 2)
        assert stub._compress_ratios() == (1, 2)
        assert spy.call_count == 1

        none_config = type("Cfg", (), {})()
        none_stub = dsa_v41.AscendDSAV41SWAMetadataBuilder.__new__(dsa_v41.AscendDSAV41SWAMetadataBuilder)
        none_stub._text_config = none_config
        spy.reset_mock()
        assert none_stub._compress_ratios() is None
        assert none_stub._compress_ratios() is None
        assert spy.call_count == 1
