# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Consumer-specific V4.1 metadata and shared-buffer regressions."""

from dataclasses import fields, replace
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
from vllm_ascend.models.deepseek_v41 import decoder_replay_state as replay_mod
from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
from vllm_ascend.worker.device_metadata import DeviceMetadataTask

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
            metadata = builder.build(
                0, common, num_actual_reqs=1, common_v41_metadata=group_cache, common_v41_batch_metadata=batch_cache
            )
            assert metadata.seq_lens.data_ptr() == builder._seq_lens.data_ptr() != common.seq_lens.data_ptr()
            assert metadata.seq_lens[0] == common.seq_lens[0]
            assert not metadata.seq_lens[1:].any()
            assert common.seq_lens[1:].all()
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


def test_pcp_builder_can_skip_unconsumed_c2(builders, monkeypatch):
    owner = builders(2, 0, specialized=True)["swa"]
    batch = _batch(2, 0, "prefill")
    common = batch.local.replace(pcp_context=batch.context, pcp_cache_group_idx=0)
    normal = owner.build(0, common, common_v41_metadata={}, common_v41_batch_metadata={})
    assert normal.c2_metadata is not None
    monkeypatch.setattr(dsa_v41_cp, "build_v41_pcp_c2_metadata", Mock(side_effect=AssertionError))
    compact = owner.build(0, common, build_compressor_metadata=False)
    assert compact.c2_metadata is None
    torch.testing.assert_close(compact.slot_mapping, normal.slot_mapping)
    torch.testing.assert_close(compact.block_table, normal.block_table)


def _cpu_grouped_slot_coordinates(slots, specs, coords, *, warmup=False):
    if not warmup:
        selected = slots[specs[:, 0]]
        sizes = specs[:, 1, None]
        pairs = torch.stack((selected // sizes, selected % sizes), dim=-1)
        coords.copy_(torch.where(selected.unsqueeze(-1) >= 0, pairs, -1))


@pytest.mark.parametrize("packed", [False, True])
def test_compact_pcp_registers_and_builds_swa_slots(builders, monkeypatch, packed):
    template = builders(2, 0, specialized=True)["swa"]

    class DeviceSWABuilder(dsa_v41_cp.AscendDSAV41PCPSWAMetadataBuilder):
        def __init__(self, *args):
            super().__init__(*args)
            self._supports_device_ops = True
            self._uses_a5_packed_cache = packed

    config = template.vllm_config
    config.model_config.max_model_len = 128
    layers = AscendDecoderReplayLayers(4, Mock(), [])
    layers.smla_compress_ratios = (0,)
    layers.pcp_tail_cache_names = {*template.layer_names, LAYER}
    state = replay_mod.DecoderReplayState(config, layers, torch.device("cpu"))
    batch = _batch(2, 0, "prefill")
    common = batch.local
    local_batch = SimpleNamespace(
        num_reqs=common.num_reqs,
        num_scheduled_tokens=common.query_start_loc_cpu.diff().numpy(),
        seq_lens=common.seq_lens,
        seq_lens_np=common.seq_lens.numpy(),
        is_prefilling_np=common.is_prefilling.numpy(),
        max_query_len=common.max_query_len,
        attn_state=common.attn_state,
    )
    monkeypatch.setattr(dsa_v41.DeepseekV41SWABackend, "get_builder_cls", lambda: DeviceSWABuilder)
    groups = [
        [
            SimpleNamespace(
                kv_cache_spec=template.kv_cache_spec, layer_names=names, backend=dsa_v41.DeepseekV41SWABackend
            )
        ]
        for names in (["early.swa_cache"], template.layer_names)
    ]
    # A second tail builder shares the physical group, but keeps its own layer metadata.
    groups[1].append(
        SimpleNamespace(
            kv_cache_spec=template.kv_cache_spec, layer_names=[LAYER], backend=dsa_v41.DeepseekV41SWABackend
        )
    )
    # Compact replay has no global padding, while local PCP lanes can be padded.
    kept = sum(batch.lengths)
    global_batch = batch.context.global_batch
    global_batch.num_tokens_after_padding = kept
    global_batch.positions = global_batch.positions[:kept]
    slots = batch.context.global_slot_mappings[:, :kept].int()
    context = replace(
        batch.context, global_slot_mappings=slots, hidden_restore_idx=batch.context.hidden_restore_idx[:kept]
    )
    inputs = replay_mod.DecoderReplayInputs(
        local_batch, (common.block_table_tensor,) * 2, slots, groups, common.query_start_loc.new_zeros(common.num_reqs)
    )
    monkeypatch.setattr(state, "_gather", Mock())
    fused = Mock(wraps=_cpu_grouped_slot_coordinates)
    monkeypatch.setattr(dsa_v41_cp, "build_grouped_slot_coordinates", fused)
    state._initialize(inputs)
    assert state.pcp_tail is not None
    assert state.pcp_tail.rope_names == (*template.layer_names, LAYER)
    if packed:
        fused.assert_not_called()
        assert state.pcp_tail.swa_coordinate_buffers is None
        return
    warm_slots, specs, warm_coords = fused.call_args.args
    assert fused.call_args.kwargs == {"warmup": True}
    assert warm_slots.shape == (2, 1)
    assert warm_slots.dtype == slots.dtype
    assert specs.tolist() == [[1, template.kv_cache_spec.num_states]]
    _, names, owner = state.builders[0]
    monkeypatch.setattr(
        torch.ops._C_ascend,
        "npu_sparse_flash_mla_metadata",
        Mock(return_value=torch.ones(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)),
        raising=False,
    )
    reference = owner.build(0, common.replace(pcp_context=context, pcp_cache_group_idx=1))
    monkeypatch.setattr(owner._global_builder, "_build_cache_slots", Mock(side_effect=AssertionError))
    state.num_tokens = common.num_input_tokens
    state.num_actual_tokens = common.num_actual_tokens
    state.replay_pcp_context = context
    state.offsets[: common.num_reqs + 1].copy_(common.query_start_loc)
    state.positions[: state.num_tokens].copy_(common.positions)
    metadata = state._build_metadata(
        inputs, common.query_start_loc_cpu.numpy(), gathered_slots=common.slot_mapping.expand(2, -1)
    )
    assert fused.call_count == 2  # One warmup and a single launch for both builders.
    coords = metadata[names[0]].global_metadata.slot_mapping
    torch.testing.assert_close(coords, reference.global_metadata.slot_mapping)
    assert coords.data_ptr() == warm_coords.data_ptr() == metadata[LAYER].global_metadata.slot_mapping.data_ptr()
    assert metadata[names[0]].global_metadata.flat_slot_mapping is None


def _cpu_a5_window_indices(positions, window_size, *, visible_lengths, indices_output, lengths_output):
    # Stand in for the A5 Triton kernel; the compact builder supplies the visible lengths.
    lengths_output.zero_()
    lengths_output[: len(visible_lengths)].copy_(visible_lengths)
    columns = torch.arange(window_size)
    indices = positions[:, None] + 1 - lengths_output + columns
    indices_output[:, 0].copy_(torch.where(columns < lengths_output, indices, -1))
    return indices_output, lengths_output


@pytest.mark.parametrize(
    ("scenario", "rank", "ratios", "index_queries", "defer", "packed"),
    [
        ("mixed", 1, (2,), {2}, False, False),
        ("mixed", 1, (2,), {2}, True, True),
        ("mixed", 1, (0, 2), set(), True, False),
        ("empty", 1, (0, 2), {2}, True, False),
        ("compact_prefix_hit", 0, (2,), {2}, True, True),
        ("compact_prefix_hit", 1, (2,), {2}, True, True),
    ],
)
def test_compact_pcp_tail_shares_only_query_fields(
    builders, monkeypatch, scenario, rank, ratios, index_queries, defer, packed
):
    """Check per-cache slots and shared query metadata against independent builder results."""
    owners = builders(2, rank, specialized=True)
    second_swa = builders(2, rank, specialized=True)["swa"]
    batch = _batch(2, rank, scenario)
    common = batch.local
    g = batch.context.global_batch
    n = g.num_tokens
    g.num_tokens_after_padding = n
    slots = batch.context.global_slot_mappings[:, :n]
    context = replace(
        batch.context, global_slot_mappings=slots, hidden_restore_idx=batch.context.hidden_restore_idx[:n]
    )
    physical = [
        (0, ["swa0"], owners["swa"]),
        (1, ["swa1", "alias"], second_swa),
        (1, ["long"], owners["long_kv"]),
        (1, ["index"], owners["index_k"]),
    ]
    layers = AscendDecoderReplayLayers(4, Mock(), [])
    layers.smla_compress_ratios = ratios
    layers.indexer_compress_ratios = index_queries
    config = owners["swa"].vllm_config
    config.model_config.max_model_len = common.max_seq_len
    config.model_config.hf_text_config.index_n_heads = 2
    config.model_config.hf_text_config.index_head_dim = 2
    state = replay_mod.DecoderReplayState(config, layers, torch.device("cpu"))
    state.builders = physical
    state.replay_pcp_context = context
    state.num_tokens, state.num_actual_tokens = common.num_input_tokens, common.num_actual_tokens
    state.offsets[: common.num_reqs + 1].copy_(common.query_start_loc)
    state.positions[: state.num_tokens].copy_(common.positions)
    floor = state.replay_start[: common.num_reqs]
    if scenario == "compact_prefix_hit":
        # Both PCP segments see the same retained global window.
        floor.fill_(8)
    else:
        floor.copy_((common.seq_lens - common.query_start_loc.diff()).clamp_min(0))
    state.slots = slots
    local_batch = SimpleNamespace(
        num_reqs=common.num_reqs,
        num_scheduled_tokens=common.query_start_loc_cpu.diff().numpy(),
        seq_lens=common.seq_lens,
        seq_lens_np=common.seq_lens_cpu.numpy(),
        is_prefilling_np=common.is_prefilling.numpy(),
        max_query_len=common.max_query_len,
        attn_state=common.attn_state,
    )
    tables = (common.block_table_tensor, common.block_table_tensor + 16)
    inputs = replay_mod.DecoderReplayInputs(local_batch, tables, slots, [], floor)
    op_output = torch.arange(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32)
    mla, qli = Mock(return_value=op_output), Mock(return_value=op_output + 1)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_mla_metadata", mla, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", qli, raising=False)

    expected = {}
    local_builds, global_builds = [], []
    for group, names, owner in physical:
        owner._supports_device_ops = True
        local_common = common.replace(
            block_table_tensor=tables[group], pcp_context=context, pcp_cache_group_idx=group, replay_start=floor
        )
        expected[names[0]] = owner.build(0, local_common)
        local_builds.append(Mock(wraps=owner.build_req_metadata))
        global_builds.append(Mock(wraps=owner._global_builder.build))
        monkeypatch.setattr(owner, "build_req_metadata", local_builds[-1])
        monkeypatch.setattr(owner._global_builder, "build", global_builds[-1])
        owner._device_metadata_enabled = defer
        owner._uses_a5_packed_cache = packed
    fused = Mock(wraps=_cpu_grouped_slot_coordinates)
    monkeypatch.setattr(dsa_v41_cp, "build_grouped_slot_coordinates", fused)
    state.pcp_tail = dsa_v41_cp.AscendDSAV41PCPTailMetadataBuilder.from_builders(physical, slots)
    assert state.pcp_tail is not None
    fused.reset_mock()  # Exclude warmup.
    if packed:
        backend = SimpleNamespace(
            mixed_quant_sparse_flash_mla_metadata=mla,
            quant_lightning_indexer_metadata=qli,
            build_window_indices=_cpu_a5_window_indices,
        )
        for owner in state.pcp_tail.query_owners.values():
            owner._device_backend = backend
        swa = owners["swa"]
        swa._a5_causal_swa_indices = torch.empty(state.num_tokens, 1, layers.window, dtype=torch.int32)
        swa._a5_causal_swa_lengths = torch.empty(state.num_tokens, 1, dtype=torch.int32)
        swa._a5_smla_metadata = torch.empty_like(op_output)
        swa._a5_smla_length_rows = torch.empty(state.num_tokens, 1, dtype=torch.int32)
    mla.reset_mock()
    qli.reset_mock()
    visible = Mock(wraps=dsa_v41.build_replay_swa_visible_lens)
    monkeypatch.setattr(dsa_v41, "build_replay_swa_visible_lens", visible)
    tasks: list[DeviceMetadataTask] = []
    out = state._build_metadata(inputs, common.query_start_loc_cpu.numpy(), tasks=tasks if defer else None)
    # One local build per (kind, ratio) and a single global SWA build for both groups.
    assert [build.call_count for build in local_builds] == [1, 0, 1, 1]
    assert [build.call_count for build in global_builds] == [1, 0, 0, 0]
    assert fused.call_count == int(not packed)
    if defer:
        assert mla.call_count == qli.call_count == 0
        for task in tasks:
            task.run()
    has_queries = bool(common.num_actual_tokens)
    assert visible.call_count == int(has_queries)
    assert mla.call_count == len(ratios) * has_queries
    assert qli.call_count == int(bool(index_queries) and has_queries)
    assert out["alias"] is out["swa1"]
    for group, names, _ in physical:
        m, ref = out[names[0]], expected[names[0]]
        assert m.block_table.data_ptr() == tables[group].data_ptr()
        assert m.hidden_restore_idx is context.hidden_restore_idx
        assert m.seq_lens.data_ptr() == local_batch.seq_lens.data_ptr()
        assert m.num_actual_reqs == (common.num_reqs if has_queries else 0)
        if not has_queries:
            assert m.num_prefills == m.num_decodes == 0
        for field in ("query_start_loc", "seq_lens", "cache_seq_lens"):
            torch.testing.assert_close(getattr(m, field), getattr(ref, field))
        if names[0].startswith("swa"):
            assert m.global_metadata.seq_lens.data_ptr() == g.seq_lens.data_ptr()
            assert m.global_metadata.block_table.data_ptr() == context.global_block_tables[group].data_ptr()
            if packed:
                assert m.global_metadata.slot_mapping.numel() == 0
                assert m.global_metadata.flat_slot_mapping.data_ptr() == slots[group].data_ptr()
                torch.testing.assert_close(m.global_metadata.flat_slot_mapping, ref.global_metadata.flat_slot_mapping)
            else:
                torch.testing.assert_close(m.global_metadata.slot_mapping, ref.global_metadata.slot_mapping)
                assert m.global_metadata.flat_slot_mapping is None
            assert m.global_metadata.num_prefills == ref.global_metadata.num_prefills
            if has_queries:
                assert m.ori_topk_length is out["swa0"].ori_topk_length
                lengths = m.ori_topk_length[: common.num_actual_tokens] if packed else m.ori_topk_length
                torch.testing.assert_close(lengths, ref.ori_topk_length)
                torch.testing.assert_close(m.cos[LAYER], ref.cos[LAYER])
        else:
            assert m.global_metadata is None
    if has_queries:
        assert out["long"].cache_seq_lens is out["index"].cache_seq_lens
        assert out["long"].cmp_residual is out["index"].cmp_residual
        if packed:
            assert out["long"].smla_metadata is None
            assert set(out["swa0"].a5_smla_plans) == set(ratios)
            assert out["swa0"].a5_smla_plans is out["swa1"].a5_smla_plans
            if scenario == "compact_prefix_hit":
                # PCP0 owns 8 and 11, PCP1 owns 9 and 10. The query at 11 sees all four.
                windows = [list(range(8, pos + 1)) for pos in ((8, 11), (9, 10))[rank]] + [[], []]
                for name in ("swa0", "swa1"):
                    assert out[name].ori_topk_length[:, 0].tolist() == [len(w) for w in windows]
                    assert out[name].ori_sparse_indices[:, 0].tolist() == [w + [-1] * (4 - len(w)) for w in windows]
        else:
            torch.testing.assert_close(out["long"].smla_metadata, expected["long"].smla_metadata)
        assert (out["swa0"].smla_metadata is not None) == (0 in ratios)
        assert (out["index"].qli_metadata is not None) == bool(index_queries)
