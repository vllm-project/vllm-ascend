# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise the DCP prefill protocol with CPU tensors at the device boundaries."""

import builtins
import unittest
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from itertools import accumulate, product
from types import SimpleNamespace
from unittest.mock import Mock, patch, sentinel

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import override_forward_context

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.attention import sfa_v1
from vllm_ascend.attention.context_parallel import common_cp, sfa_cp
from vllm_ascend.attention.context_parallel import sfa_dcp_on_demand as demand
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.ops.triton.dcp import sfa_on_demand as kernels
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


def _config(*impls, connector=False):
    dcp_size = impls[0].dcp_size if impls else 8
    hf = SimpleNamespace(model_type="glm_moe_dsa", index_topk=2048, use_index_cache=True, num_hidden_layers=16)
    layers = {impl.layer_name: SimpleNamespace(impl=impl, qk_rope_head_dim=impl.qk_rope_head_dim) for impl in impls}
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto"),
        model_config=SimpleNamespace(
            hf_config=hf, hf_text_config=hf, max_model_len=2 * 128 * dcp_size, get_head_size=lambda: 576
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        compilation_config=SimpleNamespace(static_forward_context=layers),
        scheduler_config=SimpleNamespace(max_num_seqs=3, max_num_batched_tokens=7),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp_size,
            tensor_parallel_size=dcp_size,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            pcp_shard_decode_requests=False,
            cp_kv_cache_interleave_size=128,
        ),
        speculative_config=None,
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, is_kv_producer=True) if connector else None,
    )
    for impl in impls:
        impl.vllm_config = config
    return config


def _options(*, enabled=True, **overrides):
    return AscendConfig(
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
        multistream_engram_overlap=False,
        sfa_dcp_on_demand_kv=enabled,
        **overrides,
    )


def _builder(config, device, cls=sfa_cp.AscendSFADCPMetadataBuilder, *, layer_names=None):
    layers = config.compilation_config.static_forward_context
    group = next(iter(layers.values())).impl.dcp_group
    spec = AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    with (
        patch.object(common_cp, "get_dcp_group", return_value=group),
        patch.object(demand, "get_dcp_group", return_value=group),
        patch.object(sfa_cp, "is_dcp_enabled", return_value=True),
        patch.object(sfa_v1, "AttentionMaskBuilder"),
    ):
        return cls(spec, layer_names or list(layers), config, device)


def _common(config, mixed=False, page=1):
    # The short Full request shares page 3. Its stale tail aliases a live
    # Selected page. CPU estimates route requests, device lengths bound reads.
    local = torch.tensor([[3, page], [3, page], [3, 2]] if mixed else [[3, page]], dtype=torch.int32)
    span = 128 * config.parallel_config.decode_context_parallel_size
    lengths = torch.tensor([2 * span, 24, span + 76] if mixed else [2 * span], dtype=torch.int32)
    estimates = torch.tensor([2 * span - 1, span + 1, span + 76] if mixed else [2 * span - 1], dtype=torch.int32)
    starts = torch.arange(len(local) + 1, dtype=torch.int32) * 2
    slots = torch.full((2 * len(local) + 1,), -1, dtype=torch.int64)
    return SimpleNamespace(
        pcp_partitioned=False,
        num_reqs=len(local),
        max_query_len=2,
        max_seq_len=2 * span,
        _seq_lens_cpu=estimates,
        causal=True,
        attn_state=sfa_cp.AscendAttentionState.ChunkedPrefill,
        num_actual_tokens=slots.numel() - 1,
        num_input_tokens=slots.numel(),
        slot_mapping=slots,
        block_table_tensor=local,
        seq_lens=lengths,
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        dcp_local_seq_lens=None,
        positions=torch.cat(((lengths[:, None] - torch.tensor([2, 1])).flatten(), torch.zeros(1, dtype=torch.int32))),
    )


def _metadata(config, mixed=False, page=1, *, supported=True, options=None, layer_names=None):
    common = _common(config, mixed, page)
    # Keep the second request Full at every world size.
    span = 128 * config.parallel_config.decode_context_parallel_size
    options = options or _options(sfa_dcp_on_demand_min_seq_len=span + 2)
    with (
        patch.object(sfa_cp, "get_ascend_config", return_value=options),
        patch.object(demand, "can_use_on_demand", return_value=supported),
        patch.object(torch.distributed, "all_reduce"),
    ):
        builder = _builder(config, common.seq_lens.device, layer_names=layer_names)
    with patch.object(sfa_v1, "get_cos_and_sin_mla", return_value=(None, None)):
        return builder.build(0, common)


def _impl(topk, layer=1, rank=0, packed=False, *, leader=False, dcp_size=8):
    impl = sfa_cp.AscendSFADCPImpl.__new__(sfa_cp.AscendSFADCPImpl)
    impl._on_demand_candidate = True
    impl.dcp_rank, impl.dcp_size = rank, dcp_size
    impl.dcp_group = SimpleNamespace(world_size=dcp_size, rank_in_group=rank, cpu_group=sentinel.dcp_cpu, rounds=None)
    impl._parallel_o_proj = None
    impl.layer_name = f"model.layers.{layer}.attn"
    impl.enable_sparse_sfa_c8 = packed
    impl.enable_sparse_sfa_turboquant = False
    impl.qk_rope_head_dim = 64
    impl.has_indexer, impl._is_mtp_layer = True, False
    impl.use_index_cache = True
    impl.skip_topk = not leader
    impl.topk_indices_buffer = topk
    return impl


def _layers(topk, indices=(0, 1), *, rank=0, packed=False, dcp_size=8):
    return tuple(_impl(topk, i, rank, packed, leader=i == indices[0], dcp_size=dcp_size) for i in indices)


def _native_layer(config, topk, index, *, leader=False):
    # Exercise both native constructors when testing configuration and model tags.
    size = config.parallel_config.decode_context_parallel_size
    group = SimpleNamespace(
        world_size=size, rank_in_group=0, cpu_group=sentinel.dcp_cpu, device_group=None, rounds=None
    )
    pcp = SimpleNamespace(world_size=1)
    name = f"model.layers.{index}.attn"
    with (
        patch.object(sfa_v1, "get_tensor_model_parallel_world_size", return_value=size),
        patch.object(sfa_v1, "is_rl_weight_update_enabled", return_value=False),
        patch.object(sfa_v1, "enable_sp", return_value=False),
        patch.object(sfa_v1, "get_current_hardware_profile", return_value=SimpleNamespace(supports=lambda _: False)),
        patch.object(common_cp, "get_dcp_group", return_value=group),
        patch.object(common_cp, "get_tp_group", return_value=group),
        patch.object(common_cp, "get_pcp_group", return_value=pcp),
        patch.object(sfa_cp, "get_pcp_group", return_value=pcp),
    ):
        args = (1, 576, 1 / 24, 1, None, None, "auto", None, "decoder", None)
        impl = sfa_v1.AscendSFABackend.get_impl_cls()(
            *args,
            q_lora_rank=None,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            qk_head_dim=192,
            v_head_dim=128,
            q_proj=None,
            kv_b_proj=None,
            o_proj=None,
            indexer=SimpleNamespace(head_dim=128) if leader else None,
            skip_topk=not leader,
            topk_indices_buffer=topk,
            layer_name=name,
        )
    config.compilation_config.static_forward_context[name] = SimpleNamespace(impl=impl, qk_rope_head_dim=64)
    return impl


def _published(topk, *, mixed=False, rank=0, packed=False, connector=False, options=None, dcp_size=8):
    owner, follower = _layers(topk, rank=rank, packed=packed, dcp_size=dcp_size)
    meta = _metadata(_config(owner, follower, connector=connector), mixed, options=options)
    owner._update_indexcache_topk_indices(topk.clone(), meta)
    return follower, meta


def _context(layers, mode=CUDAGraphMode.NONE):
    return override_forward_context(
        SimpleNamespace(attn_metadata=layers, additional_kwargs={}, cudagraph_runtime_mode=mode)
    )


def _collect(impl, meta, cache):
    impl._on_kv_cache_written(cache, meta)
    return impl._finish_dcp_kv_gather(cache, meta)


def _mark(topk, requests, visible, table, block_size, scratch):
    for row, request, length in zip(topk.flatten(1), requests.tolist(), visible.tolist(), strict=True):
        tokens = row[:length]
        if length % 2 and length < len(row) and row[length] < length:
            tokens = row[: length + 1]
        tokens = tokens[tokens >= 0]
        scratch[table[request, tokens // block_size] * block_size + tokens % block_size] = 1


def _slots(mask, tile_ends, ids, rank, local, dest):
    local.fill_(-1)
    for owner, out in enumerate(dest.fill_(-1).view(len(mask), -1)):
        rows = (mask[owner] > 0).nonzero().flatten()
        out[: len(rows)] = owner * mask.shape[1] + rows
        if owner == rank:
            local[: len(rows)] = ids[rows // 128] * 128 + rows % 128


def _copy_rows(fields, slots, wire, *, pack, field_major, owners, live=None):
    widths = [x.shape[-1] for x in fields]
    if pack:
        wire.zero_()
    if field_major:
        # Each sender has its own main and RoPE planes, including padding.
        senders = wire.view(owners, -1)
        planes = senders.split([width * (len(wire) // len(senders)) for width in widths], -1)
    else:
        planes = wire.split(widths, -1)
    valid = slots >= 0
    if live is not None:
        valid[live:] = False
    pages, offsets = slots[valid] // 128, slots[valid] % 128
    for field, plane in zip(fields, planes, strict=True):
        rows = plane.reshape(-1, field.shape[-1])
        if pack:
            rows[valid] = field[pages, offsets, 0]
        else:
            field[pages, offsets, 0] = rows[valid]


def _cache(dtype=torch.int8, widths=(16,), rank=0):
    rng = torch.Generator().manual_seed(727 + rank)
    fields = []
    for width in widths:
        # All pages have a gap. Rank 1 also has a row gap, forcing the
        # strided copy to interoperate with dense field-major senders.
        shape = (4, 129, 1, (width + int(rank == 1)) * dtype.itemsize)
        raw = torch.randint(256, shape, dtype=torch.uint8, generator=rng)
        raw[..., :2] = torch.tensor([0x7F, 0xFF], dtype=torch.uint8)  # Both signs of FP8 NaN.
        fields.append(raw.view(dtype)[:, :128, :, :width])
    return tuple(fields)


class TestAscendSFADCPOnDemandAdmission(unittest.TestCase):
    def test_selectors_leave_other_backends_and_cold_start_unchanged(self):
        backend = sfa_v1.AscendSFABackend
        config = _config(*_layers(torch.empty(3, 1, dtype=torch.int32)))
        parallel, hf = config.parallel_config, config.model_config.hf_text_config
        options = _options()
        startup = Mock(side_effect=AssertionError("backend selection must not initialize the device or vote"))
        with (
            patch.object(sfa_v1, "get_current_vllm_config", return_value=config),
            patch.object(sfa_v1, "get_ascend_config", return_value=options),
            patch.object(sfa_cp, "get_ascend_config", return_value=options),
            patch.object(torch.npu, "get_device_name", startup, create=True),
            patch.object(torch.npu, "current_device", startup),
            patch.object(torch.distributed, "all_reduce", startup),
        ):
            for size in (2, 4, 8):
                with (
                    self.subTest(dcp_size=size),
                    patch.multiple(parallel, decode_context_parallel_size=size, tensor_parallel_size=size),
                ):
                    self.assertIs(backend.get_impl_cls(), sfa_cp.AscendSFADCPImpl)
                    self.assertIs(backend.get_builder_cls(), sfa_cp.AscendSFADCPMetadataBuilder)
                    with patch.object(options, "sfa_dcp_on_demand_kv", False):
                        self.assertIs(backend.get_impl_cls(), sfa_cp.AscendSFADCPImpl)
                        self.assertIs(backend.get_builder_cls(), sfa_cp.AscendSFADCPMetadataBuilder)
            for target, changes in (
                (parallel, {"decode_context_parallel_size": 4, "tensor_parallel_size": 8}),
                (parallel, {"decode_context_parallel_size": 3, "tensor_parallel_size": 3}),
                (parallel, {"decode_context_parallel_size": 16, "tensor_parallel_size": 16}),
                (parallel, {"prefill_context_parallel_size": 2}),
                (hf, {"model_type": "kimi_k31"}),
                (hf, {"index_kpool": 2}),
            ):
                with self.subTest(**changes), patch.multiple(target, create=True, **changes):
                    expected = sfa_cp.AscendSFADCPMetadataBuilder
                    if parallel.prefill_context_parallel_size == 2:
                        expected = sfa_cp.AscendSFAPCPDCPMetadataBuilder
                    self.assertIs(backend.get_impl_cls(), sfa_cp.AscendSFADCPImpl)
                    self.assertIs(backend.get_builder_cls(), expected)
                    builder = _builder(config, torch.device("cpu"), expected)
                    self.assertIsNone(builder._on_demand_config)
        startup.assert_not_called()

    def test_builder_requires_supported_device_layout_and_triton_on_every_rank(self):
        # Only the model buffer reports an NPU device. The admission flag must
        # still be a CPU tensor, including when the format query fails.
        class NPUTopK(torch.Tensor):
            device = torch.device("npu:3")

        probes = ("no_triton", "probe_error", "unsupported", "wrong_suffix")
        formats = {"plain": ACL_FORMAT_FRACTAL_ND, "nchw": 0, "internal": ACL_FORMAT_FRACTAL_NZ}
        scenarios = [(case, 8) for case in (*probes, "turboquant", "format_error", "nchw", "internal")]
        scenarios.extend(product(("plain", "unsupported_peer"), (2, 4, 8)))
        scenarios.extend([("group_mismatch", 4), ("bad_size", 3)])
        for case, dcp_size in scenarios:
            topk = torch.empty(3, 1, dtype=torch.int32).as_subclass(NPUTopK)
            owner, follower = _layers(topk, dcp_size=dcp_size)
            follower.enable_sparse_sfa_turboquant = case == "turboquant"
            config = _config(owner, follower)
            if case == "group_mismatch":
                config.parallel_config.decode_context_parallel_size = config.parallel_config.tensor_parallel_size = 8
            enabled = case in ("plain", "nchw")
            names = {"nchw": "Ascend910_9391", "unsupported": "Ascend910_9381", "wrong_suffix": "Ascend910_9382A"}
            probe = Mock(
                return_value=names.get(case, "Ascend910_9382"),
                side_effect=RuntimeError("query failed") if case == "probe_error" else None,
            )

            def agree(flag, op, group, case=case, enabled=enabled):
                self.assertIs(group, sentinel.dcp_cpu)
                self.assertEqual(op, torch.distributed.ReduceOp.MIN)
                self.assertEqual(flag.device.type, "cpu")
                self.assertEqual(flag.dtype, torch.int32)
                self.assertEqual(flag.item(), int(enabled or case == "unsupported_peer"))
                if case == "unsupported_peer":
                    flag.zero_()  # One peer cannot launch the operators.

            with (
                self.subTest(case=case, dcp_size=dcp_size),
                patch.object(sfa_cp, "torch"),
                patch.object(sfa_cp, "get_ascend_config", return_value=_options()),
                patch(
                    "vllm_ascend.utils.torch_npu.get_npu_format",
                    return_value=formats.get(case, ACL_FORMAT_FRACTAL_ND),
                    side_effect=RuntimeError("format unavailable") if case == "format_error" else None,
                ) as get_format,
                patch.object(demand, "HAS_TRITON", case != "no_triton"),
                patch.object(torch.npu, "get_device_name", probe, create=True),
                patch.object(torch.distributed, "all_reduce", side_effect=agree) as reduce,
            ):
                builder = _builder(config, topk.device)
                self.assertIs(builder.metadata_cls, sfa_cp.AscendSFADCPMetadata)
                self.assertEqual(builder._on_demand_config is not None, enabled)
                if case == "bad_size":
                    reduce.assert_not_called()
                else:
                    reduce.assert_called_once()
                if case in formats or case == "format_error":
                    get_format.assert_called_once_with(topk)
                if case in ("plain", "nchw", "unsupported", "wrong_suffix", "unsupported_peer", "probe_error"):
                    probe.assert_called_once_with(topk.device)
                else:
                    probe.assert_not_called()

    def test_distinct_index_buffers_cannot_alias_the_same_storage(self):
        storage = torch.empty(4, 1, dtype=torch.int32)
        # Both groups have valid publishers, but the second write can silently
        # replace the positions used by the first group's follower.
        for buffer, alias in ((storage, storage.view_as(storage)), (storage[:-1], storage[1:])):
            leaders = _impl(buffer, 0, leader=True), _impl(alias, 1, leader=True)
            config = _config(*leaders, _impl(buffer, 2), _impl(alias, 3))
            with self.subTest(offset=alias.storage_offset()), self.assertRaisesRegex(ValueError, "TopK.*storage"):
                _metadata(config)


class TestAscendSFADCPOnDemandPrefill(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        self.trace: list[str] = []
        self.retained: list[tuple[int, Mock]] = []
        empty = torch.empty

        def cpu_empty(*args, pin_memory=False, **kwargs):
            tensor = empty(*args, **kwargs)

            def copy_counts(source, *, non_blocking):
                self.assertTrue(non_blocking)
                self.assertEqual(tensor.dtype, torch.int32)
                self.trace.append("copy")
                tensor[:] = source

            if pin_memory:
                tensor.copy_ = copy_counts
            return tensor

        self.stream: Mock | None = None
        current_stream = demand._current_stream

        def get_stream(device):
            return self.stream if self.stream is not None else current_stream(device)

        def slots(mask, tile_ends, *args):
            consumer = self.stream
            if self.event.record.call_args.args[0] is not consumer:
                for tensor in (mask, tile_ends):
                    self.assertIn((id(tensor), consumer), self.retained)
            self.trace.append("slots")
            _slots(mask, tile_ends, *args)

        enter(patch.object(torch, "empty", cpu_empty))
        self.event = enter(patch.object(torch.npu, "Event")).return_value
        self.event.record.side_effect = lambda stream: self.trace.append("record")
        self.event.synchronize.side_effect = lambda: self.trace.append("wait")
        self.capture = enter(patch.object(torch.npu, "is_current_stream_capturing", return_value=False))
        enter(patch.object(demand, "_current_stream", get_stream))
        enter(patch.object(torch.Tensor, "record_stream", lambda x, stream: self.retained.append((id(x), stream))))
        enter(
            patch.multiple(
                kernels,
                mark_hits_into_scratch=_mark,
                _check_storage=Mock(),  # Exercise the real count and scan on CPU tensors.
                build_slots=slots,
                copy_kv=_copy_rows,
            )
        )
        self.exec_kv = enter(patch.object(sfa_v1.AscendSFAImpl, "exec_kv", return_value=()))
        self.sfa = enter(patch.object(sfa_cp.DeviceOperator, "execute_sparse_flash_attention_process"))
        for module in (sfa_cp, demand):
            enter(patch.object(module, "all_gather_async", self._gather))
        # Only _metadata's nested builder initialization may vote. No runtime MAX.
        self.addCleanup(enter(patch.object(torch.distributed, "all_reduce")).assert_not_called)

    def _gather(self, send, group, output=None):
        # Single-rank lifecycle tests use identical peers. Receivers see no payload until Work.wait().
        kind = "full" if output is None else "selected"
        self.trace.append(kind)
        if group.rounds is not None:
            sends = next(group.rounds)
            sends.append(send)
        else:
            sends = [send] * group.world_size
        if output is None:
            output = send.new_empty((group.world_size * len(send), *send.shape[1:]))
        else:
            self.assertEqual(len(output), group.world_size * len(send))

        def wait():
            self.trace.append(f"wait {kind}")
            output.copy_(torch.cat(sends))

        return output, SimpleNamespace(wait=Mock(side_effect=wait))

    def test_disabled_native_forward_never_loads_or_initializes_on_demand(self):
        original_import = builtins.__import__

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            modules = ("sfa_dcp_on_demand", "sfa_on_demand", "sfa_dcp_mark", "sfa_dcp_payload")
            if name.endswith(modules) or any(module in (fromlist or ()) for module in modules):
                raise AssertionError("disabled DCP must not import on-demand support")
            return original_import(name, globals, locals, fromlist, level)

        unexpected = Mock(side_effect=AssertionError("unexpected on-demand startup or allocation"))
        for explicit in (False, True):
            self.trace.clear()
            buffer = torch.full((7, 1), -1, dtype=torch.int32)
            config = _config(connector=True)
            options = _options(enabled=False)
            if not explicit:
                options = SimpleNamespace(sparse_kv_offload_config=options.sparse_kv_offload_config)
            with (
                self.subTest(explicit=explicit),
                patch.object(builtins, "__import__", guarded_import),
                patch.object(sfa_v1, "get_current_vllm_config", return_value=config),
                patch.object(sfa_v1, "get_ascend_config", return_value=options),
                patch.object(sfa_cp, "get_ascend_config", return_value=options),
                patch.object(sfa_v1, "get_cos_and_sin_mla", return_value=(None, None)),
                patch.multiple(
                    demand,
                    _bind_index_groups=unexpected,
                    can_use_on_demand=unexpected,
                    WireBufferPool=unexpected,
                    _current_stream=unexpected,
                    _in_graph=unexpected,
                    is_internal_npu_format=unexpected,
                ),
                patch.object(torch.npu, "Event", unexpected),
                patch.object(torch.npu, "get_device_name", unexpected, create=True),
                patch.object(torch.distributed, "all_reduce", unexpected),
            ):
                owner = _native_layer(config, buffer, 0, leader=True)
                follower = _native_layer(config, buffer, 1)
                builder = _builder(config, buffer.device, sfa_v1.AscendSFABackend.get_builder_cls())
                meta = builder.build(0, _common(config, mixed=True))
                self.assertIs(type(meta), sfa_cp.AscendSFADCPMetadata)
                self.assertIsNone(meta.on_demand)
                self.assertIsNone(follower._index_group)
                published = torch.full_like(buffer, 1024)
                owner._update_indexcache_topk_indices(published, meta)
                cache = _cache(torch.float16, (8, 4))
                self.sfa.return_value = torch.ones(7, 8)
                result = self._forward(follower, meta, cache, marker=1)
                self.assertTrue(result.eq(1).all())
                self.assertEqual(self.trace, ["full", "wait full"])
                self.assertIsNone(meta.dcp_context.gather_context)
                self.assertTrue(torch.equal(self.sfa.call_args.args[4].squeeze(1), published))
                for actual, field in zip(self.sfa.call_args.args[3], cache, strict=True):
                    expected = field.view(torch.uint8)[[1, 2, 3]].repeat(8, 1, 1, 1)
                    self.assertTrue(torch.equal(actual.view(torch.uint8), expected))
        unexpected.assert_not_called()

    def test_only_ordinary_prefill_builds_attach_an_on_demand_plan(self):
        topk = torch.full((7, 1), 1024, dtype=torch.int32)
        config = _config()
        options = _options(sfa_dcp_on_demand_min_seq_len=1026)
        common = _common(config, mixed=True)
        with (
            patch.object(sfa_v1, "get_current_vllm_config", return_value=config),
            patch.object(sfa_v1, "get_ascend_config", return_value=options),
            patch.object(sfa_cp, "get_ascend_config", return_value=options),
            patch.object(demand, "can_use_on_demand", return_value=True),
            patch.object(sfa_v1, "get_cos_and_sin_mla", return_value=(None, None)),
            patch.object(torch.distributed, "all_reduce") as vote,
        ):
            owner = _native_layer(config, topk, 0, leader=True)
            follower = _native_layer(config, topk, 1)
            # A replicated draft may register a view of the same model buffer.
            with patch.object(demand, "is_replicated_draft_model_tag", return_value=True):
                draft = _native_layer(config, topk.view_as(topk), 2)
            builder = _builder(config, topk.device, layer_names=[owner.layer_name, follower.layer_name])
            self.assertIsNone(draft._index_group)
            meta = builder.build(0, common)
            self.assertEqual(meta.on_demand.ranges, ((0, 2), (4, 6)))
            owner._update_indexcache_topk_indices(topk.clone(), meta)
            _collect(follower, meta, _cache(torch.float16, (8, 4)))
            self.assertEqual(meta.on_demand.plan.local.tolist(), [128, 256])
            self.assertIsNone(replace(meta).on_demand)
            for other in (
                builder.build_for_drafting(common, draft_index=0),
                builder.build_for_graph_capture(common),
                builder.build_for_cudagraph_capture(common),
            ):
                self.assertIsNone(other.on_demand)
                self.assertEqual(other.dcp_context.kv_gather_block_ids.tolist(), [1, 2, 3])
            # A decode followed by two prefills retains the native compact gather.
            common.query_start_loc = common.query_start_loc_cpu = torch.tensor([0, 1, 3, 5], dtype=torch.int32)
            common.is_prefilling = torch.tensor([False, True, True])
            common.num_actual_tokens = 5
            mixed = builder.build(0, common)
            self.assertEqual((mixed.num_decodes, mixed.num_prefills), (1, 2))
            self.assertIsNone(mixed.on_demand)
            self.assertEqual(mixed.dcp_context.kv_gather_block_ids.tolist(), [1, 2, 3])
            vote.assert_called_once()

    def test_followers_restore_full_and_selected_rows_in_one_attention_call(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cases = (
            (torch.bfloat16, (512, 64), 2),
            (torch.float16, (512, 64), 1),
            (torch.float16, (512, 64), 0),
            (torch.bfloat16, (384, 64), 1),
            (torch.bfloat16, (384, 64), 0),
            (torch.int8, (656,), 1),
            (torch.float8_e4m3fn, (656,), 0),
            (torch.float8_e5m2, (656,), 1),
        )
        for dcp_size, (dtype, widths, full_pages) in product((2, 4, 8), cases):
            with (
                self.subTest(dcp_size=dcp_size, dtype=dtype, widths=widths, full_pages=full_pages),
                patch.object(kernels, "copy_kv", wraps=_copy_rows) as copy_rows,
                patch.object(demand, "_get_scatter_sk", return_value=None) as probe,
            ):
                self._run_world(dcp_size, dtype, widths, full_pages)
                eligible = dcp_size == 8 and dtype == torch.bfloat16 and widths == (512, 64) and full_pages > 0
                self.assertEqual(probe.called, eligible)
                self.assertEqual(copy_rows.call_count, dcp_size * (2 + int(full_pages > 0)))
                for call in copy_rows.call_args_list:
                    pack = call.kwargs["pack"]
                    self.assertEqual(call.kwargs["owners"], 1 if pack else dcp_size)
                    self.assertEqual(call.kwargs["field_major"], widths == (512, 64))
                    expected_live = int((call.args[1] >= 0).sum()) if pack else None
                    self.assertEqual(call.kwargs["live"], expected_live)

    def _run_world(self, dcp_size, dtype, widths, full_pages):
        mixed = full_pages > 0
        span = 128 * dcp_size
        # Raising the floor makes the third request Full too, adding page 2.
        options = _options(sfa_dcp_on_demand_min_seq_len=span + 77) if full_pages == 2 else None
        topk = torch.full((7 if mixed else 3, 1, 2050), -1, dtype=torch.int32)
        topk[0, 0, :dcp_size] = span + torch.arange(dcp_size) * 129  # One private row from each owner.
        topk[0, 0, 2 * span - 1 : 2 * span + 1] = span + torch.tensor([32, 36])  # Odd partner, then masked poison.
        topk[1, 0, :3] = torch.tensor([0, span, span + 31])  # Shared page, duplicate, private.
        if mixed:
            topk[2:4, 0, 0] = 7
            topk[4:6, 0, 0] = span + 33
        topk[-1, 0, 0] = span + 37  # Padded query.
        expected_topk = topk.clone()
        # The compact dictionary is rank-major. Only owner zero needs all slots.
        ids = [1, 2, 3] if mixed else [1, 3]
        local_zero = [128, 159, 160]
        dest_zero = [0, 31, 32]
        if full_pages < 2:
            local_zero.append(289 if mixed else 384)
            dest_zero.append(161 if mixed else 128)
        rows = len(local_zero)
        dest = torch.full((dcp_size, rows), -1, dtype=torch.int32)
        dest[:, 0] = torch.arange(dcp_size) * (128 * len(ids) + 1)
        dest[0] = torch.tensor(dest_zero)
        live = torch.zeros(dcp_size * len(ids), 128, dtype=torch.bool)
        live.flatten()[dest[dest >= 0]] = True
        if mixed:
            live.view(dcp_size, 3, 128)[:, -full_pages:] = True

        rounds: list[list[torch.Tensor]] = [[], []] if mixed else [[]]
        ranks = []
        for rank in range(dcp_size):
            self.trace.clear()
            impl, meta = _published(
                topk,
                mixed=mixed,
                rank=rank,
                packed=len(widths) == 1,
                connector=dtype == torch.int8,
                options=options,
                dcp_size=dcp_size,
            )
            impl.dcp_group.rounds = iter(rounds)
            cache = _cache(dtype, widths, rank)
            dcp = meta.dcp_context
            ranks.append((impl, meta, cache, dcp.kv_gather_block_table.clone()))
            impl.exec_kv(None, None, None, cache, meta.slot_mapping, meta)
            self.assertEqual(len(rounds[-1]), rank + int(not mixed and len(widths) == 2))
            impl._on_kv_cache_written((*cache, torch.empty(0)), meta)
            full_launch = ["full"] if mixed else []
            self.assertEqual(self.trace, ["copy", "record", *full_launch, "wait", "slots", "selected"])
            plan = meta.on_demand.plan
            local = [128 + rank] + [-1] * (rows - 1) if rank else local_zero
            self.assertEqual(plan.local.tolist(), local)
            self.assertEqual(plan.live, 1 if rank else rows)
            self.assertTrue(torch.equal(plan.dest, dest.flatten()))
            if mixed and widths == (512, 64):
                self.assertEqual(rounds[0][-1].shape, (full_pages, 128 * sum(widths)))
        expected = [[full_pages] * dcp_size, [rows] * dcp_size] if mixed else [[rows] * dcp_size]
        self.assertEqual([[len(x) for x in phase] for phase in rounds], expected)

        reference = [
            torch.cat([cache[i].view(torch.uint8)[ids] for _, _, cache, _ in ranks]) for i in range(len(widths))
        ]
        query = self.sfa.return_value = torch.ones(len(topk), 1, 2)
        for impl, meta, cache, original_table in ranks:
            self.sfa.reset_mock()
            output = impl._execute_sparse_flash_attention_process(
                query, query, cache, topk, meta, meta.cum_query_lens, meta.seq_lens
            )
            self.assertIs(output, query)
            self.sfa.assert_called_once()
            args, kwargs = self.sfa.call_args
            self.assertIs(args[4], topk)
            self.assertTrue(torch.equal(topk, expected_topk))
            self.assertIs(kwargs["block_table"], meta.dcp_context.kv_gather_block_table)
            self.assertTrue(torch.equal(kwargs["block_table"], original_table))
            self.assertEqual(kwargs["sparse_mode"], 3)
            for field, full in zip(args[3], reference, strict=True):
                self.assertEqual(field.dtype, dtype)
                raw = field.view(torch.uint8)
                self.assertTrue(torch.equal(raw[live], full[live]))
                if len(widths) == 1:
                    self.assertFalse(raw[~live].any())

    def test_nchw_topk_uses_triton_even_for_a_short_block_table(self):
        topk = torch.full((1, 1, 3, 2), 1024, dtype=torch.int32).view(3, 2)
        leader, follower = _layers(topk, packed=True)
        config = _config(leader, follower)
        with (
            patch.object(torch.Tensor, "device", torch.device("npu:0")),
            patch("vllm_ascend.utils.torch_npu.get_npu_format", return_value=0),
        ):
            demand._bind_index_groups(config)
        meta = _metadata(config)
        leader._update_indexcache_topk_indices(topk.clone(), meta)
        cache = _cache()

        with patch.object(kernels, "mark_hits_into_scratch", wraps=_mark) as mark:
            (gathered,) = _collect(follower, meta, cache)
        mark.assert_called_once()
        self.assertEqual(mark.call_args.args[4], meta.block_size)
        self.assertTrue(torch.equal(gathered[0, 0], cache[0][1, 0]))

    def _forward(self, impl, meta, cache, marker, *, project_query=None):
        impl.preprocess_type = sfa_cp.PreprocessType.NATIVE
        impl.g_proj = impl.layerwise_kv_cache_hook = impl.prepare_query_hook = None
        impl.prepare_native_inputs_hook = lambda x: (x, x)
        impl._q_proj_and_k_up_proj = project_query or impl.prepare_native_inputs_hook
        impl.rope_single = lambda x, cos, sin: x
        impl._v_up_proj = lambda x: x
        impl.o_proj = lambda x: (x,)
        width = impl.sfa_qsfa_packed_kv_head_dim = cache[0].shape[-1]
        hidden = torch.zeros(meta.num_input_tokens, width)

        # The real packed writer commits the next page after exec_kv. Early packing sees stale bytes.
        meta.dcp_context.slot_mapping[0] = meta.dcp_context.block_table[0, 1] * 128
        self.exec_kv.return_value = torch.full_like(hidden, marker, dtype=torch.int8).split((1, width - 2, 1), -1)
        self.sfa.reset_mock()
        result = impl.forward(impl.layer_name, hidden, cache, meta, output=torch.empty_like(hidden))
        self.sfa.assert_called_once()
        return result

    def test_leader_forward_stages_the_follower_dictionary_and_reuses_only_addresses(self):
        for dcp_size, mixed in product((2, 4, 8), (False, True)):
            with self.subTest(dcp_size=dcp_size, mixed=mixed):
                self.trace.clear()
                self.event.record.reset_mock()
                self._run_leader_forward(dcp_size, mixed)

    def _run_leader_forward(self, dcp_size, mixed):
        self.stream = Mock()
        published = torch.full((7 if mixed else 3, 7), -1, dtype=torch.int32)
        # Rank 1 needs four slots, so rank 0 must pad its three live rows.
        published[0] = 128 * dcp_size + torch.tensor([0, 1, 2, 128, 129, 130, 131])
        if mixed:
            published[1, 0] = 0  # The shared Full page must not add a Selected slot.
        owner, first, second = _layers(torch.full_like(published, -1), (0, 2, 5), packed=True, dcp_size=dcp_size)
        second.has_indexer = False  # A static shared layer has no indexer at all.
        config = _config(owner, first, second, connector=True)
        owner_meta = _metadata(config, mixed, layer_names=[owner.layer_name])
        meta = _metadata(config, mixed, page=2, layer_names=[first.layer_name, second.layer_name])
        selection = meta.on_demand
        owner.indexer = Mock(return_value=published.unsqueeze(1), num_cache_tensors=1)
        owner.indexer.k_cache = SimpleNamespace(prefix="indexer", kv_cache=(torch.empty(0),))
        layers = {owner.layer_name: owner_meta, first.layer_name: meta, second.layer_name: meta, "indexer": object()}
        owner_cache = _cache()

        def write_paged_cache(field, updates, slots):
            _copy_rows((field,), slots, updates, pack=False, field_major=False, owners=1)
            self.trace.append("write")

        def attention(impl, query, rope, fields, topk, *args, **kwargs):
            self.assertTrue(torch.equal(topk.squeeze(1), published))
            return fields[0][0, : len(query), 0].float()

        self.sfa.side_effect = attention
        with _context(layers, CUDAGraphMode.PIECEWISE), patch.object(sfa_v1, "_write_paged_cache", write_paged_cache):
            self._forward(owner, owner_meta, owner_cache, marker=17)
            ids = [1, 2, 3] if mixed else [1, 3]
            self.assertTrue(torch.equal(self.sfa.call_args.args[3][0][: len(ids)], owner_cache[0][ids]))
            self.assertEqual(self.trace, ["write", "full", "copy", "record", "wait full"])
            self.event.record.assert_called_once_with(self.stream)
            pending = selection.pending
            self.stream = Mock()
            full = ["full"] if mixed else []
            wait_full = ["wait full"] if mixed else []
            for follower, marker in ((first, 42), (second, 45)):
                self.trace.clear()
                cache = _cache(rank=marker)
                output = self._forward(follower, meta, cache, marker)
                self.assertTrue(output[0].eq(marker).all())
                self.assertTrue(torch.equal(output[:3], cache[0][2, :3, 0].float()))
                build = ["wait", "slots"] if follower is first else []
                self.assertEqual(self.trace, ["write", *full, *build, "selected", *wait_full, "wait selected"])
            self.assertEqual(pending.host_counts.tolist(), [3, 4] + [0] * (dcp_size - 2))
            self.assertEqual(pending.tile_ends.shape, (dcp_size, 1))
            self.assertTrue(torch.equal(pending.tile_ends[:, -1], pending.owner_totals))
            self.assertTrue(torch.equal(pending.owner_totals, pending.host_counts))
            self.assertEqual(selection.plan.local.tolist(), [256, 257, 258, -1])

    def test_each_publication_replaces_the_plan_even_on_the_same_buffer(self):
        for dcp_size in (2, 4, 8):
            with self.subTest(dcp_size=dcp_size):
                self.trace.clear()
                self.event.synchronize.reset_mock()
                self._run_publications(dcp_size)

    def _run_publications(self, dcp_size):
        span = 128 * dcp_size
        buffer = torch.empty(7, 3, dtype=torch.int32)
        first, one = _layers(buffer, packed=True, dcp_size=dcp_size)
        second, two = _layers(buffer, (3, 4), packed=True, dcp_size=dcp_size)
        builder = SimpleNamespace(logical_topk_indices=buffer)
        for impl in (first, one, second, two):
            impl._index_group_builder = builder
        config = _config(first, one, second, two)
        meta = _metadata(config, mixed=True)
        selection = meta.on_demand
        cache = _cache()
        for owner, follower, offset in ((first, one, 1), (second, two, None), (second, two, 5)):
            topk = torch.full_like(buffer, -1)
            if offset is None:
                topk[:, 0] = 7  # All hits are already covered by the shared Full page.
            else:
                topk[0] = span + offset + torch.arange(3)
            owner._update_indexcache_topk_indices(topk, meta)
            (gathered,) = _collect(follower, meta, cache)
            if follower is one:
                send, recv, _ = selection.pool.idle
            else:
                self.assertIs(selection.pool.idle[0], send)
                self.assertIs(selection.pool.idle[1], recv)
            if offset is None:
                self.assertEqual(selection.plan.local.tolist(), [-1])
                self.assertEqual(selection.plan.dest.tolist(), [-1] * dcp_size)
                self.assertEqual(selection.plan.live, 0)
                self.assertEqual(self.trace[-4:], ["slots", "selected", "wait full", "wait selected"])
                self.assertFalse(gathered[:2].any())
                self.assertTrue(torch.equal(gathered[2], cache[0][3]))
            else:
                rows = slice(offset, offset + 3)
                self.assertTrue(torch.equal(gathered[0, rows], cache[0][1, rows]))
        self.assertEqual(self.event.synchronize.call_count, 3)

        # Switch microbatches before the first prefetch has a consumer.
        next_meta = _metadata(config, mixed=True, page=2)
        self.trace.clear()
        with _context([{second.layer_name: batch, two.layer_name: batch} for batch in (meta, next_meta)]):
            second._update_indexcache_topk_indices(torch.full_like(buffer, span), meta)
            second._update_indexcache_topk_indices(torch.full_like(buffer, span + 1), next_meta)
            self.assertEqual(self.trace, ["copy", "record", "wait", "copy", "record"])
            self.assertIsNone(selection.pending)
            self.assertIsNone(selection.plan)
            _collect(two, next_meta, cache)
            self.assertEqual(next_meta.on_demand.plan.local.tolist(), [257])
            self.assertEqual(self.trace.count("wait"), 2)
        with _context({second.layer_name: next_meta, two.layer_name: next_meta}, CUDAGraphMode.FULL):
            second._update_indexcache_topk_indices(torch.full_like(buffer, span + 2), next_meta)
            self.assertIsNone(next_meta.on_demand.plan)
            self.assertIsNone(second._index_group.source.current)

    def _overwrite(self, owner, meta, writer, previous, old=1024, new=1025):
        buffer = owner.topk_indices_buffer
        self.stream = writer
        writer.wait_stream.side_effect = lambda _: self.assertTrue(buffer.eq(old).all())
        owner._update_indexcache_topk_indices(torch.as_tensor(new, dtype=buffer.dtype).expand_as(buffer), meta)
        writer.wait_stream.assert_called_once_with(previous)
        self.assertTrue(buffer.eq(new).all())
        writer.wait_stream.reset_mock(side_effect=True)

    def test_shared_layer_requires_a_local_or_pipeline_producer(self):
        for case in ("missing", "no_write", "different_buffer", "pp_local", "pp_unnamed", "pp_received", "pp_full"):
            with self.subTest(case=case):
                topk = torch.full((3, 1), 1024, dtype=torch.int32)
                follower = _impl(topk, 2, packed=True)
                owner = _impl(topk.clone() if case == "different_buffer" else topk, 1, leader=True)
                owner.use_index_cache = case != "no_write"
                layers = (owner, follower) if case in ("no_write", "different_buffer") else (follower,)
                receives = case in ("pp_received", "pp_full")
                if receives:
                    layers = (follower, _impl(topk, 3, leader=True))
                config = _config(*layers)
                if case.startswith("pp"):
                    config.parallel_config.pipeline_parallel_size = 2
                    config.model_config.get_layers_start_end_indices = lambda _: (2, 5)
                    config.model_config.hf_config.index_topk_freq = 1 if case == "pp_local" else 2
                    if case == "pp_unnamed":
                        follower.layer_name = None
                if not receives:
                    with self.assertRaisesRegex(ValueError, "reuses TopK"):
                        _metadata(config)
                    continue
                reader = self.stream = Mock()
                meta = _metadata(config, supported=case != "pp_full")
                with _context({layer.layer_name: meta for layer in layers}):
                    cache = _cache()
                    (gathered,) = _collect(follower, meta, cache)
                    self.assertTrue(torch.equal(gathered[0, 0], cache[0][1, 0]))
                    if case == "pp_received":
                        self.assertEqual(meta.on_demand.plan.local.tolist(), [128])
                        # The next PP receive overwrites the same buffer without a local publisher.
                        topk.fill_(1025)
                        with _context({layer.layer_name: meta for layer in layers}):
                            _collect(follower, meta, cache)
                            self.assertEqual(meta.on_demand.plan.local.tolist(), [129])
                    else:
                        # The first local access to PP input is a Full read, with no preceding local publication.
                        self.assertIsNone(meta.on_demand)
                        self._overwrite(layers[1], meta, Mock(), reader)

    def test_native_full_fallback_drains_any_prefetch_without_building_slots(self):
        reasons = ("unpublished", "stale", "rebound", "runtime_indexer", "full", "capture", "invalid_topk", "bad_cache")
        for dcp_size, reason in product((2, 4, 8), reasons):
            with self.subTest(dcp_size=dcp_size, reason=reason):
                self.trace.clear()
                writer = self.stream = Mock()
                self.capture.return_value = reason == "capture"
                topk = torch.ones(3, 1, dtype=torch.int64 if reason == "invalid_topk" else torch.int32)
                owner, impl = _layers(topk, dcp_size=dcp_size)
                meta = _metadata(_config(owner, impl, connector=True))
                cache = _cache(torch.float32 if reason == "bad_cache" else torch.float16, (8, 4))
                if reason == "capture":
                    self.assertIsNone(meta.on_demand)
                elif reason == "stale":
                    with _context({owner.layer_name: meta}):
                        owner._update_indexcache_topk_indices(topk.clone(), meta)
                elif reason == "rebound":
                    impl.topk_indices_buffer = topk.clone()
                elif reason == "runtime_indexer":
                    impl.skip_indexer_pre_process = False
                mode = CUDAGraphMode.FULL if reason == "full" else CUDAGraphMode.NONE
                with _context({owner.layer_name: meta, impl.layer_name: meta}, mode):
                    if reason not in ("unpublished", "stale"):
                        owner._update_indexcache_topk_indices(topk.clone(), meta)
                    self.assertEqual(self.trace, ["copy", "record"] if reason == "bad_cache" else [])
                    reader = self.stream = Mock()
                    result = _collect(impl, meta, cache)
                if reason == "bad_cache":
                    reader.wait_stream.assert_called_once_with(writer)
                    self.assertIsNone(meta.on_demand.pending)
                elif reason in ("full", "capture"):
                    reader.wait_stream.assert_not_called()
                    self.assertIsNone(impl._index_group.source.stream)
                prefetch = ["copy", "record", "wait"] if reason == "bad_cache" else []
                self.assertEqual(self.trace, [*prefetch, "full", "wait full"])
                for actual, field in zip(result, cache, strict=True):
                    expected = field.view(torch.uint8)[[1, 3]].repeat(dcp_size, 1, 1, 1)
                    self.assertTrue(torch.equal(actual.view(torch.uint8), expected))

    def test_default_thresholds_classify_each_request_and_merge_adjacent_ranges(self):
        lengths = [102399, 102400, 409600, 409700, 102400, 102400]
        starts = list(accumulate([1023, 1024, 4096, 4097, 1025, 1], initial=0))
        ranges, full = demand._classify(starts, lengths, starts[-1], _options())
        self.assertEqual(ranges, ((starts[1], starts[4]), (starts[5], starts[6])))
        self.assertEqual(full, [0, 4])

    def test_builder_honors_request_thresholds(self):
        config = _config(*_layers(torch.empty(7, 1, dtype=torch.int32)))
        self.assertIsNone(_metadata(config, mixed=True, options=_options()).on_demand)
        # For Q=2 only L=2047 reaches 99.9%.
        options = _options(sfa_dcp_on_demand_min_seq_len=0, sfa_dcp_on_demand_min_prefix_hit_rate=0.999)
        selection = _metadata(config, mixed=True, options=options).on_demand
        self.assertEqual(selection.ranges, ((0, 2),))
        self.assertEqual(selection.full_ids.tolist(), [2, 3])

    def test_ineligible_metadata_skips_on_demand(self):
        meta = _metadata(_config(*_layers(torch.ones(7, 1, dtype=torch.int32))), mixed=True)
        options = _options(sfa_dcp_on_demand_min_seq_len=1026)
        for reason, changes in (
            ("no_history", {"seq_lens_cpu": meta.seq_lens_cpu.new_tensor([2, 2, 2])}),
            ("all_shared", {"seq_lens_cpu": meta.seq_lens_cpu.new_tensor([2, 1026, 2])}),
            ("decode", {"num_decodes": 1}),
            ("pcp", {"pcp_partitioned": True}),
            ("global_pcp", {"pcp_has_global_prefill": True}),
            ("speculative", {"attn_state": sfa_cp.AscendAttentionState.SpecDecoding}),
        ):
            with self.subTest(reason=reason), patch.multiple(meta, **changes):
                self.assertIsNone(
                    demand.AscendSFADCPSelectedContext.create(meta, meta.query_start_loc, options, 128, 8)
                )
        # A supported group still cannot interpret another group's compact dictionary.
        for dcp_size in (1, 2, 3, 4, 16):
            with self.subTest(dcp_size=dcp_size):
                self.assertIsNone(
                    demand.AscendSFADCPSelectedContext.create(meta, meta.query_start_loc, options, 128, dcp_size)
                )

    def test_turboquant_followers_keep_only_the_native_prefill_metadata(self):
        topk = torch.empty(7, 1, dtype=torch.int32)
        leader, follower = _layers(topk)
        leader.enable_sparse_sfa_turboquant = follower.enable_sparse_sfa_turboquant = True
        with patch.object(
            demand.AscendSFADCPSelectedContext, "create", wraps=demand.AscendSFADCPSelectedContext.create
        ) as create:
            meta = _metadata(_config(leader, follower), mixed=True)
        self.assertEqual(meta.dcp_context.kv_gather_block_ids.tolist(), [1, 2, 3])
        self.assertIsNone(meta.on_demand)
        create.assert_not_called()

    def test_failure_drains_both_collectives_and_drops_plan_and_buffers(self):
        for failure in ("forward", "full", "full_sk", "selected", "prepare_sk"):
            with self.subTest(failure=failure):
                impl, meta = _published(torch.full((7, 1), 1024, dtype=torch.int32), mixed=True)
                cache = _cache(torch.bfloat16, (512, 64)) if failure == "full_sk" else _cache(torch.float16, (8, 4))
                selection = meta.on_demand
                error = RuntimeError(failure)
                if failure == "prepare_sk":
                    with (
                        patch.object(demand.KVTransfer, "_prepare_sk", autospec=True, side_effect=error) as prepare,
                        self.assertRaisesRegex(RuntimeError, failure),
                    ):
                        impl._on_kv_cache_written(cache, meta)
                    transfer = prepare.call_args.args[0]
                else:
                    sk = Mock(side_effect=[None, error])
                    with patch.object(demand, "_get_scatter_sk", return_value=sk):
                        impl._on_kv_cache_written(cache, meta)
                    transfer = selection.transfer
                    with self.assertRaisesRegex(RuntimeError, failure):
                        if failure == "forward":
                            with patch.object(impl, "_forward_impl", side_effect=error):
                                impl.forward(impl.layer_name, torch.empty(0), cache, meta, output=torch.empty(0))
                        elif failure == "full_sk":
                            impl._finish_dcp_kv_gather(cache, meta)
                        else:
                            (transfer.full_work if failure == "full" else transfer.work).wait.side_effect = error
                            impl._finish_dcp_kv_gather(cache, meta)
                transfer.full_work.wait.assert_called_once()
                transfer.work.wait.assert_called_once()
                self.assertIsNone(selection.transfer)
                self.assertIsNone(selection.plan)
                self.assertIsNone(selection.pool.idle)

    def test_query_failure_drains_early_gather_or_pending_counts(self):
        def fail_query(_):
            self.trace.append("query")
            raise RuntimeError("query failed")

        for packed in (False, True):
            with self.subTest(packed=packed):
                self.trace.clear()
                impl, meta = _published(torch.full((3, 1), 1024, dtype=torch.int32), packed=packed)
                cache = _cache() if packed else _cache(torch.float16, (8, 4))
                with self.assertRaisesRegex(RuntimeError, "query failed"):
                    self._forward(impl, meta, cache, marker=1, project_query=fail_query)
                tail = ["query", "wait"] if packed else ["wait", "slots", "selected", "query", "wait selected"]
                self.assertEqual(self.trace, ["copy", "record", *tail])
                self.assertIsNone(impl._index_group.source.current)
                self.assertIsNone(meta.on_demand.pending)
                self.assertIsNone(meta.on_demand.transfer)
                self.assertIsNone(meta.on_demand.plan)
                self.assertIsNone(meta.on_demand.pool.idle)

    def test_missing_follower_metadata_defers_mixed_topk_mark_across_streams(self):
        reader = self.stream = Mock()
        first_writer, writer = Mock(), Mock()
        # A K=1 slice may look contiguous despite a non-unit column stride.
        topk = torch.empty(7, dtype=torch.int32).as_strided((7, 1), (1, 2))
        published = torch.arange(1024, 1031, dtype=torch.int32).view(7, 1)
        first = _impl(topk, 0, leader=True)
        owner, follower = _layers(topk, (1, 2), packed=True)
        cache = _cache()

        def mark(tokens, *args):
            reader.wait_stream.assert_called_once_with(writer)
            self.assertEqual(tokens.stride(-1), 1)
            self.assertGreaterEqual(tokens.stride(0), tokens.shape[-1])
            _mark(tokens, *args)

        # Build on the reader so layout ordering alone cannot satisfy the dependency on the writer.
        meta = _metadata(_config(first, owner, follower, connector=True), mixed=True)
        layers = {layer.layer_name: meta for layer in (first, owner)}
        with _context(layers):
            self.stream = first_writer
            first._update_indexcache_topk_indices(torch.full_like(topk, 17), meta)
            self._overwrite(owner, meta, writer, first_writer, old=17, new=published)
            self.assertEqual(self.trace, [])
            layers[follower.layer_name] = meta
            self.stream = reader
            with patch.object(kernels, "mark_hits_into_scratch", mark):
                (gathered,) = _collect(follower, meta, cache)
            self.assertTrue(torch.equal(gathered[0, :2], cache[0][1, :2]))
            self._overwrite(first, meta, writer, reader, old=published)

    def test_cross_stream_plan_reuse_and_gather_completion(self):
        producer = self.stream = Mock()
        launch, consumer = Mock(), Mock()
        impl, meta = _published(torch.full((7, 1), 1024, dtype=torch.int32), mixed=True)
        cache = _cache(torch.float16, (8, 4))
        _collect(impl, meta, cache)
        selection = meta.on_demand
        plan = selection.plan

        self.stream = launch
        impl._on_kv_cache_written(cache, meta)
        self.assertIs(selection.plan, plan)
        launch.wait_stream.assert_called_once_with(producer)
        for tensor in (plan.local, plan.dest, selection.full_plan.indices, selection.full_plan.slots):
            self.assertIn((id(tensor), launch), self.retained)
        self.retained.clear()
        launch.wait_stream.reset_mock()
        self.trace.clear()

        @contextmanager
        def on_launch(stream):
            self.assertIs(stream, launch)
            self.trace.append("launch")
            yield
            self.trace.append("return")
            consumer.wait_stream.assert_not_called()

        def restore(fields, slots, wire, **kwargs):
            self.trace.append("selected" if slots is plan.dest else "full")
            _copy_rows(fields, slots, wire, **kwargs)

        self.stream = consumer
        with patch.object(torch.npu, "stream", on_launch), patch.object(kernels, "copy_kv", restore):
            result = impl._finish_dcp_kv_gather(cache, meta)
        self.assertEqual(self.trace, ["launch", "wait full", "full", "wait selected", "selected", "return"])
        consumer.wait_stream.assert_called_once_with(launch)
        tensors = (*result, meta.dcp_context.kv_gather_block_table)
        self.assertCountEqual(self.retained, [(id(x), consumer) for x in tensors])
        self.assertIsNone(selection.pool.idle)
        self._overwrite(impl._index_group.leader, meta, launch, consumer)

    def test_full_sk_groups_only_bounded_transfers(self):
        fields = _cache(torch.bfloat16, (512, 64))
        for count in (1, 7, 68, 80, 81, 128):
            with self.subTest(count=count), patch.object(demand, "_get_scatter_sk") as probe:
                pages = count * 2 + 1
                plan = demand.FullPlan(torch.arange(1, pages, 2))
                transfer = demand.KVTransfer(fields, pages, demand.WireBufferPool(8), None)
                transfer._prepare_full(plan)
                if count <= 80:
                    self.assertIsNone(plan.slots)
                    dest, padded = plan.grouped
                    self.assertEqual(padded.shape, (8, count * 9))
                    self.assertTrue(torch.equal(padded[:, : count * 8], dest.view(8, -1)))
                    self.assertTrue(padded[:, count * 8 :].eq(-1).all())
                    units = 8
                else:
                    probe.assert_not_called()
                    self.assertIsNone(plan.grouped)
                    dest, units = plan.slots, 128
                expected = torch.arange(8 * pages * units, dtype=torch.int32).view(8, pages, units)
                self.assertTrue(torch.equal(dest, expected[:, plan.indices].flatten()))

    @patch.object(demand, "_MIN_SK_ROWS", 8)
    def test_mixed_sk_reuses_slots_across_layouts_and_streams_and_propagates_write_failure(self):
        def scatter(field, indices, updates):
            self.trace.append(f"sk {updates.shape[1]}")
            slots = indices[:, 0]
            valid = slots >= 0
            field[slots[valid].long()] = updates[valid]

        producer = self.stream = Mock()
        topk = torch.full((7, 8), 7, dtype=torch.int32)
        topk[0] = 1024 + torch.arange(8)
        topk[1, :3] = 1280 + torch.arange(3)
        impl, meta = _published(topk, mixed=True)
        cache = _cache(torch.bfloat16, (512, 64))
        selection = meta.on_demand
        sk = Mock(side_effect=scatter)
        with patch.object(demand, "_get_scatter_sk", return_value=sk):
            result = _collect(impl, meta, cache)
            self.assertEqual(self.trace[-6:], ["wait full", "sk 8192", "sk 1024", "wait selected", "sk 512", "sk 64"])
            for field, local in zip(result, cache, strict=True):
                # The mock peers send identical bytes. Owner 2 has only three hits and page 3 is Full.
                actual, expected = field.view(torch.uint8), local.view(torch.uint8)
                for page, source, count in ((0, 1, 8), (6, 1, 3), (2, 3, 128)):
                    self.assertTrue(torch.equal(actual[page, :count], expected[source, :count]))

            padded, grouped = selection.plan.main_dest, selection.full_plan.grouped
            self.assertIsNone(selection.full_plan.slots)
            # A different follower layout requires row slots even when both SK plans already exist.
            fp16 = tuple(x.view(torch.float16) for x in cache)
            other = _collect(impl, meta, fp16)
            self.assertEqual(sk.call_count, 4)
            for field, local in zip(other, fp16, strict=True):
                self.assertTrue(torch.equal(field[2].view(torch.uint8), local[3].view(torch.uint8)))
            slots = selection.full_plan.slots
            self.stream = Mock()
            impl._on_kv_cache_written(cache, meta)
            self.stream.wait_stream.assert_called_once_with(producer)
            self.assertIs(selection.plan.main_dest, padded)
            self.assertIs(selection.full_plan.grouped, grouped)
            for tensor in (padded, slots, *grouped):
                self.assertIn((id(tensor), self.stream), self.retained)
            sk.side_effect = [None, None, None, RuntimeError("RoPE write failed")]
            with self.assertRaisesRegex(RuntimeError, "RoPE write failed"):
                impl._finish_dcp_kv_gather(cache, meta)
        self.assertIsNone(selection.transfer)
        self.assertIsNone(selection.plan)
        self.assertIsNone(selection.pool.idle)

    @patch.object(demand, "_MIN_SK_ROWS", 16)
    @patch.object(demand, "_MAX_SK_ROWS", 24)
    def test_selected_sk_falls_back_for_unsupported_transfers_and_missing_operator(self):
        cases = (
            (4, 16, torch.bfloat16, 512, True),
            (8, 8, torch.bfloat16, 512, True),
            (8, 17, torch.bfloat16, 512, True),
            (8, 32, torch.bfloat16, 512, True),
            (8, 16, torch.float16, 512, True),
            (8, 16, torch.bfloat16, 384, True),
            (8, 16, torch.bfloat16, 512, False),
        )
        for owners, rows, dtype, width, available in cases:
            sk = Mock(side_effect=AssertionError("unexpected SK write")) if available else None
            with (
                self.subTest(owners=owners, rows=rows, dtype=dtype, width=width, available=available),
                patch.object(demand, "_get_scatter_sk", return_value=sk),
            ):
                topk = (128 * owners + torch.arange(rows, dtype=torch.int32)).repeat(3, 1)
                impl, meta = _published(topk, dcp_size=owners)
                cache = _cache(dtype, (width, 64))
                result = _collect(impl, meta, cache)
                self.assertIsNone(meta.on_demand.plan.main_dest)
                for field, local in zip(result, cache, strict=True):
                    self.assertTrue(torch.equal(field[0, :rows].view(torch.uint8), local[1, :rows].view(torch.uint8)))

    def test_large_gathers_round_up_to_whole_pages(self):
        for hits, rows in ((16383, 16383), (16384, 16384), (16385, 16512)):
            with self.subTest(hits=hits):
                self.assertEqual(demand._gather_rows(hits), rows)

    def test_pool_limits_send_plus_receive_and_never_reuses_another_stream(self):
        device = torch.device("cpu")
        first, second = object(), object()
        for dcp_size in (2, 4, 8):
            with self.subTest(dcp_size=dcp_size):
                pool = demand.WireBufferPool(dcp_size, max_bytes=(dcp_size + 1) * 16)
                buffers = pool.borrow(2, 8, torch.int8, device, first)
                self.assertEqual(buffers[1].shape, (dcp_size * 2, 1, 8))
                pool.release(*buffers, first)
                other = pool.borrow(2, 8, torch.int8, device, second)
                self.assertIsNot(buffers[0], other[0])
                pool.release(*other, second)
                self.assertIs(pool.borrow(1, 8, torch.int8, device, second)[0], other[0])
                large = pool.borrow(3, 8, torch.int8, device, second)
                pool.release(*large, second)
                self.assertIsNone(pool.idle)
