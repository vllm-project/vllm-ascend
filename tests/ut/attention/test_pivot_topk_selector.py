#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""PIVOT topk_selector contract tests.

The indexer returns directly when metadata.topk_selector is set and never falls
back to the native branch, so every selector rejection path must call
_native_topk explicitly and only once.
"""

import ast
import copy
import inspect
import pathlib
import sys
import textwrap
import types
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import torch
from pydantic import ValidationError

from vllm_ascend.ascend_config import PIVOT_MAX_GROUP_SIZE, AscendConfig, PivotConfig, SparseKVOffloadConfig
from vllm_ascend.attention import pivot_indexer

_DEVICE_OP_SOURCE = pathlib.Path(pivot_indexer.__file__).resolve().parents[1] / "device" / "device_op.py"
_INDEXER_SOURCE = pathlib.Path(pivot_indexer.__file__).resolve().with_name("indexer.py")


def _device_operator_signatures():
    """Parse the real indexer_select_post_process signature from production source (no hardware import)."""
    tree = ast.parse(_DEVICE_OP_SOURCE.read_text(encoding="utf-8"))
    signatures = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "indexer_select_post_process":
            continue
        positional = node.args.args
        first_default = len(positional) - len(node.args.defaults)
        params = [
            inspect.Parameter(
                arg.arg,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=inspect.Parameter.empty if index < first_default else None,
            )
            for index, arg in enumerate(positional)
        ]
        for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
            params.append(
                inspect.Parameter(
                    arg.arg,
                    inspect.Parameter.KEYWORD_ONLY,
                    default=inspect.Parameter.empty if default is None else None,
                )
            )
        signatures.append(inspect.Signature(params))
    return signatures


def _indexer_cache_slot_constants():
    """Parse the top-level cache slot constants from indexer.py so tests use production values."""
    tree = ast.parse(_INDEXER_SOURCE.read_text(encoding="utf-8"))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value.value
    return values["INDEXER_K_CACHE_SLOT"], values["INDEXER_SCALE_CACHE_SLOT"]


def _real_indexer_select_post_process(torch_npu_stub):
    """Compile the production ``indexer_select_post_process`` body.

    The CPU gate environment cannot import ``device_op`` for real, so the
    function is lifted out of the production source and executed with only the
    globals its C8 branch needs. The branch that runs (asserts, shape views,
    quantized lightning-indexer call) is therefore production code, not a stub.
    """
    source_text = _DEVICE_OP_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "indexer_select_post_process":
            segment = ast.get_source_segment(source_text, node)
            namespace: dict = {
                "torch": torch,
                "Any": Any,
                "INT64_MAX": 2**63 - 1,
                "torch_npu": torch_npu_stub,
            }
            exec(compile(textwrap.dedent(segment), "<device_op_c8>", "exec"), namespace)
            return namespace["indexer_select_post_process"]
    raise AssertionError("indexer_select_post_process is missing from device_op.py")


def _topk_selector_gate():
    """Parse the builder's topk_selector conditional expression from production source."""
    tree = ast.parse(_INDEXER_SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "topk_selector" and isinstance(node.value, ast.IfExp):
            return node.value
    raise AssertionError("topk_selector install gate is missing from indexer.py")


def _pivot_enabled_gate():
    tree = ast.parse(_INDEXER_SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "pivot_enabled" for target in node.targets
        ):
            return node.value
    raise AssertionError("PIVOT eligibility gate is missing from indexer.py")


class _FakeCache:
    def __init__(self):
        self.kv_cache = (torch.zeros(4, dtype=torch.int32), torch.zeros(4))


class _FakeIndexer:
    def __init__(self):
        self.enable_sparse_li_c8 = False
        self.enable_sparse_li_c4 = False
        self.use_torch_npu_lightning_indexer = False
        self.topk_tokens = 2048
        self.k_cache = _FakeCache()


def _metadata(**overrides):
    values = dict(
        num_actual_tokens=4,
        num_decode_tokens=4,
        num_decodes=2,
        pivot_decode_g=2,
        pivot_prefill=None,
        pivot_config=PivotConfig(enabled=True),
        pivot_draft_confidence=None,
        cum_query_lens=torch.tensor([2, 4], dtype=torch.int32),
        seq_lens=torch.tensor([130, 258], dtype=torch.int32),
        block_table=torch.zeros(2, 2, dtype=torch.int32),
        actual_seq_lengths_query=torch.tensor([2, 4], dtype=torch.int32),
        actual_seq_lengths_key=torch.tensor([130, 258], dtype=torch.int32),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _call(indexer=None, metadata=None, q_li_scale=None):
    indexer = indexer or _FakeIndexer()
    metadata = metadata or _metadata()
    sentinel = object()
    calls = []

    def native(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    with mock.patch.object(pivot_indexer, "_native_topk", native):
        result = pivot_indexer.pivot_topk_selector(
            torch.zeros(4, 1, 8), torch.zeros(4, 1, 8), indexer, metadata, q_li_scale
        )
    return result, sentinel, calls


class TestPivotTopkSelector(unittest.TestCase):
    def test_installation_gate_terms(self):
        """Install gate: the selector is only installed with PIVOT on + replicated DCP + no gather batch."""
        gate = _topk_selector_gate()
        self.assertIsInstance(gate.test, ast.Name)
        self.assertEqual(gate.test.id, "pivot_enabled")
        eligibility = _pivot_enabled_gate()
        attributes = {node.attr for node in ast.walk(eligibility) if isinstance(node, ast.Attribute)}
        names = {node.id for node in ast.walk(eligibility) if isinstance(node, ast.Name)}
        self.assertIn("enabled", attributes)
        self.assertIn("use_sharded_dcp", attributes)
        self.assertIn("kv_gather_block_ids", names)
        self.assertIn("pcp_partitioned", names)
        self.assertIsInstance(gate.body, ast.Name)
        self.assertEqual(gate.body.id, "pivot_topk_selector")
        self.assertIsInstance(gate.orelse, ast.Constant)
        self.assertIsNone(gate.orelse.value)

    def test_disabled_uses_native_once(self):
        result, sentinel, calls = _call(metadata=_metadata(pivot_config=PivotConfig()))
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_c8_layer_uses_native_once(self):
        indexer = _FakeIndexer()
        indexer.enable_sparse_li_c8 = True
        result, sentinel, calls = _call(indexer=indexer)
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_quantized_query_uses_native_once(self):
        result, sentinel, calls = _call(q_li_scale=torch.zeros(4, dtype=torch.float32))
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_no_applicable_stage_uses_native_once(self):
        metadata = _metadata(pivot_decode_g=None, pivot_config=PivotConfig(enabled=True, enable_decode=False))
        result, sentinel, calls = _call(metadata=metadata)
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_dcp_gathered_cache_uses_native_once(self):
        # DCP batches swap the cache for a gather view the selector cannot read -> fall back to native.
        metadata = _metadata(kv_gather_block_ids=torch.zeros(1, dtype=torch.int32))
        result, sentinel, calls = _call(metadata=metadata)
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_invalid_geometry_uses_native_once(self):
        # Group size does not divide the token count -> select_pivot returns None -> native fallback once.
        metadata = _metadata(num_decode_tokens=4, num_decodes=2, pivot_decode_g=3)
        result, sentinel, calls = _call(metadata=metadata)
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_pivot_path_skips_native(self):
        expected = torch.arange(4, dtype=torch.int32).view(4, 1, 1)
        metadata = _metadata()
        indexer = _FakeIndexer()
        calls = []

        def native(*args, **kwargs):
            calls.append(args)
            return None

        with (
            mock.patch.object(pivot_indexer, "_native_topk", native),
            mock.patch.object(pivot_indexer, "select_pivot", return_value=expected),
        ):
            result = pivot_indexer.pivot_topk_selector(
                torch.zeros(4, 1, 8), torch.zeros(4, 1, 8), indexer, metadata, None
            )
        self.assertIs(result, expected)
        self.assertEqual(calls, [])

    def test_rejection_leaves_metadata_untouched(self):
        metadata = _metadata(pivot_config=PivotConfig())
        indexer = _FakeIndexer()
        before = copy.deepcopy(metadata.__dict__)
        _call(indexer=indexer, metadata=metadata)
        after = metadata.__dict__
        self.assertEqual(set(before), set(after))
        for key, value in before.items():
            if torch.is_tensor(value):
                self.assertTrue(torch.equal(value, after[key]))
            else:
                self.assertEqual(value, after[key])

    def test_native_topk_matches_device_operator_signature(self):
        """_native_topk arguments must bind to the real DeviceOperator signature."""
        signatures = _device_operator_signatures()
        self.assertTrue(signatures, "indexer_select_post_process is missing from device_op.py")
        k_slot, scale_slot = _indexer_cache_slot_constants()

        indexer = _FakeIndexer()
        metadata = _metadata()
        recorded = {}

        def fake(*args, **kwargs):
            recorded["args"] = args
            recorded["kwargs"] = kwargs
            return "native"

        # The CPU gate environment has no matching vllm/hardware deps, so these
        # two imports cannot run for real; the signatures themselves are parsed
        # from production source, and the binding below is real argument binding
        # rather than a *args pass-through.
        indexer_stub = types.ModuleType("vllm_ascend.attention.indexer")
        indexer_stub.INDEXER_K_CACHE_SLOT = k_slot
        indexer_stub.INDEXER_SCALE_CACHE_SLOT = scale_slot
        device_op_stub = types.ModuleType("vllm_ascend.device.device_op")
        device_op_stub.DeviceOperator = SimpleNamespace(indexer_select_post_process=fake)
        with mock.patch.dict(
            sys.modules,
            {
                "vllm_ascend.attention.indexer": indexer_stub,
                "vllm_ascend.device.device_op": device_op_stub,
            },
        ):
            out = pivot_indexer._native_topk(torch.zeros(4, 1, 8), None, torch.zeros(4, 1), indexer, metadata)

        self.assertEqual(out, "native")
        for signature in signatures:
            # An extra impl argument, misordered parameters, or an invalid keyword raises TypeError here.
            bound = signature.bind(*recorded["args"], **recorded["kwargs"])
            self.assertIs(bound.arguments["kv_cache"], indexer.k_cache.kv_cache)
            self.assertIs(bound.arguments["attn_metadata"], metadata)
            self.assertEqual(bound.arguments["indexer_k_cache_idx"], k_slot)
            self.assertEqual(bound.arguments["indexer_scale_cache_idx"], scale_slot)
            # The BF16 branch does not read q_li_shape_ori; C8 layers never install the PIVOT selector.
            self.assertIsNone(bound.arguments["q_li_shape_ori"])
            self.assertEqual(bound.arguments["topk"], indexer.topk_tokens)

    def test_c8_fallback_forwards_q_li_shape_ori(self):
        recorded = {}

        def fake(*args, **kwargs):
            recorded["q_li_shape_ori"] = args[2]
            return "native"

        indexer_stub = types.ModuleType("vllm_ascend.attention.indexer")
        indexer_stub.INDEXER_K_CACHE_SLOT = 0
        indexer_stub.INDEXER_SCALE_CACHE_SLOT = 1
        device_op_stub = types.ModuleType("vllm_ascend.device.device_op")
        device_op_stub.DeviceOperator = SimpleNamespace(indexer_select_post_process=fake)
        indexer = _FakeIndexer()
        indexer.enable_sparse_li_c8 = True
        ori_shape = (4, 1, 8)
        with mock.patch.dict(
            sys.modules,
            {"vllm_ascend.attention.indexer": indexer_stub, "vllm_ascend.device.device_op": device_op_stub},
        ):
            out = pivot_indexer.pivot_topk_selector(
                torch.zeros(4, 8), torch.zeros(4, 1, 8), indexer, _metadata(), torch.zeros(4, 1), ori_shape
            )
        self.assertEqual(out, "native")
        self.assertEqual(recorded["q_li_shape_ori"], ori_shape)

    def test_c8_fallback_runs_real_device_operator_branch(self):
        """The C8 rejection path must satisfy the real DeviceOperator contract:
        a non-None q_li_shape_ori, a (k, scale) cache pair, and F16 weights."""
        calls = {}

        def fake_quant_lightning_indexer(**kwargs):
            calls.update(kwargs)
            return torch.zeros(4, 1, 2048, dtype=torch.int32)

        real = _real_indexer_select_post_process(
            SimpleNamespace(npu_quant_lightning_indexer=fake_quant_lightning_indexer)
        )
        indexer_stub = types.ModuleType("vllm_ascend.attention.indexer")
        indexer_stub.INDEXER_K_CACHE_SLOT = 0
        indexer_stub.INDEXER_SCALE_CACHE_SLOT = 1
        device_op_stub = types.ModuleType("vllm_ascend.device.device_op")
        device_op_stub.DeviceOperator = SimpleNamespace(indexer_select_post_process=real)
        indexer = _FakeIndexer()
        indexer.enable_sparse_li_c8 = True
        indexer.k_cache.kv_cache = (
            torch.zeros(2, 4, 1, 8),
            torch.zeros(2, 4, 1, 8),
        )
        ori_shape = (2, 4, 8)
        with mock.patch.dict(
            sys.modules,
            {"vllm_ascend.attention.indexer": indexer_stub, "vllm_ascend.device.device_op": device_op_stub},
        ):
            out = pivot_indexer.pivot_topk_selector(
                torch.zeros(8, 8),
                torch.zeros(8, 8),
                indexer,
                _metadata(),
                torch.zeros(2, 4),
                ori_shape,
            )
        self.assertEqual(out.shape, (4, 1, 2048))
        self.assertEqual(calls["query"].shape, ori_shape)
        self.assertEqual(calls["query_dequant_scale"].shape, (2, 4))
        self.assertEqual(calls["key_dequant_scale"].shape, (2, 4, 8))
        self.assertEqual(calls["block_table"].shape, (2, 2))
        self.assertEqual(calls["weights"].dtype, torch.float16)
        self.assertEqual(calls["sparse_count"], 2048)
        self.assertEqual(calls["layout_query"], "TND")

    def test_non_2048_topk_uses_native_once(self):
        indexer = _FakeIndexer()
        indexer.topk_tokens = 1024
        result, sentinel, calls = _call(indexer=indexer)
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_batch_invariant_uses_native_once(self):
        import vllm.envs as envs_vllm

        with mock.patch.object(envs_vllm, "VLLM_BATCH_INVARIANT", True, create=True):
            result, sentinel, calls = _call()
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)

    def test_prefill_only_batch_still_uses_pivot(self):
        """With decode disabled the prefill tail must still take the PIVOT path."""
        expected = torch.arange(8, dtype=torch.int32).view(8, 1, 1)
        metadata = _metadata(
            num_actual_tokens=8,
            num_decode_tokens=0,
            num_decodes=0,
            pivot_decode_g=None,
            pivot_config=PivotConfig(enabled=True, enable_decode=False, prefill_group_size=4),
        )
        native_calls = []

        def native(*args, **kwargs):
            native_calls.append(args)
            return None

        with (
            mock.patch.object(pivot_indexer, "_native_topk", native),
            mock.patch.object(pivot_indexer.PivotIndexer, "select_topk_prefill", return_value=expected),
        ):
            result = pivot_indexer.pivot_topk_selector(
                torch.zeros(8, 1, 8), torch.zeros(8, 1, 8), _FakeIndexer(), metadata, None
            )
        self.assertIs(result, expected)
        self.assertEqual(native_calls, [])

    def test_decode_only_batch_still_uses_pivot(self):
        """With prefill grouping off the decode segment must still use PIVOT."""
        expected = torch.arange(4, dtype=torch.int32).view(4, 1, 1)
        metadata = _metadata(pivot_config=PivotConfig(enabled=True, prefill_group_size=0))
        native_calls = []

        def native(*args, **kwargs):
            native_calls.append(args)
            return None

        with (
            mock.patch.object(pivot_indexer, "_native_topk", native),
            mock.patch.object(pivot_indexer.PivotIndexer, "select_topk", return_value=expected),
        ):
            result = pivot_indexer.pivot_topk_selector(
                torch.zeros(4, 1, 8), torch.zeros(4, 1, 8), _FakeIndexer(), metadata, None
            )
        self.assertIs(result, expected)
        self.assertEqual(native_calls, [])

    def test_mixed_batch_non_2048_topk_uses_native_once(self):
        """A mixed decode+prefill batch with a non-2048 budget rejects as a whole."""
        indexer = _FakeIndexer()
        indexer.topk_tokens = 1024
        metadata = _metadata(
            num_actual_tokens=8,
            num_decode_tokens=4,
            pivot_config=PivotConfig(enabled=True, prefill_group_size=4),
        )
        result, sentinel, calls = _call(indexer=indexer, metadata=metadata)
        self.assertIs(result, sentinel)
        self.assertEqual(len(calls), 1)


def _eval_gate(is_pcp_sharded, enabled=True, use_sharded_dcp=False, gather=None):
    """Evaluate the builder's inline gate expression with the given batch flags."""
    expr = compile(ast.Expression(body=_topk_selector_gate()), "<gate>", "eval")
    sentinel = object()
    namespace = {
        "self": SimpleNamespace(use_sharded_dcp=use_sharded_dcp, pivot_config=PivotConfig(enabled=enabled)),
        "envs_vllm": SimpleNamespace(VLLM_BATCH_INVARIANT=False),
        "kv_gather_block_ids": gather,
        "pcp_partitioned": is_pcp_sharded,
        "pivot_topk_selector": sentinel,
    }
    eligibility = compile(ast.Expression(body=_pivot_enabled_gate()), "<eligibility>", "eval")
    namespace["pivot_enabled"] = eval(eligibility, namespace)
    return eval(expr, namespace), sentinel


class TestPivotTopkSelectorGate(unittest.TestCase):
    """Builder eligibility: PCP-sharded prefill must not install the PIVOT selector."""

    def test_pcp_sharded_true_rejects_selector(self):
        result, _ = _eval_gate(is_pcp_sharded=True)
        self.assertIsNone(result)

    def test_pcp_sharded_false_keeps_selector(self):
        result, sentinel = _eval_gate(is_pcp_sharded=False)
        self.assertIs(result, sentinel)

    def test_sharded_dcp_still_rejected(self):
        result, _ = _eval_gate(is_pcp_sharded=False, use_sharded_dcp=True)
        self.assertIsNone(result)

    def test_gather_batch_still_rejected(self):
        result, _ = _eval_gate(is_pcp_sharded=False, gather=torch.zeros(1, dtype=torch.int32))
        self.assertIsNone(result)

    def test_disabled_pivot_still_rejected(self):
        result, _ = _eval_gate(is_pcp_sharded=False, enabled=False)
        self.assertIsNone(result)


class TestPivotConfigAndPrefill(unittest.TestCase):
    def test_config_defaults_and_validation(self):
        config = PivotConfig()
        self.assertFalse(config.enabled)
        self.assertEqual(config.mode, "refine")
        self.assertTrue(config.enable_decode)
        self.assertEqual(config.prefill_group_size, 0)
        ascend_config = AscendConfig(
            pivot_config={"enabled": True, "mode": "reuse", "prefill_group_size": 4},  # type: ignore[arg-type]
            multistream_engram_overlap=False,
            sparse_kv_offload_config=SparseKVOffloadConfig(),
        )
        typed = ascend_config.pivot_config
        self.assertIsInstance(typed, PivotConfig)
        self.assertTrue(typed.enabled)
        self.assertEqual(typed.mode, "reuse")
        self.assertEqual(typed.prefill_group_size, 4)
        for invalid in (
            {"mode": "unknown"},
            {"prefill_group_size": -1},
            {"prefill_group_size": PIVOT_MAX_GROUP_SIZE + 1},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                PivotConfig(**invalid)

    def test_geometry_matches_request_and_group_boundaries(self):
        cum = torch.tensor([2, 7, 10])
        lengths = torch.tensor([128, 51, 90])
        block_table = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32)
        geo = pivot_indexer.build_prefill_geometry(cum, lengths, block_table, 2, group_size=4)
        self.assertEqual(geo.N_tail, 8)
        self.assertEqual(geo.aslq_refine.tolist(), [4, 5, 8])
        self.assertEqual(geo.sequence_lengths.tolist(), [50, 51, 90])
        self.assertEqual(geo.request_query_ends.tolist(), [5, 8])
        self.assertEqual(geo.request_seq_lens.tolist(), [51, 90])
        self.assertTrue(torch.equal(geo.group_bt, block_table[[1, 1, 2]]))
        self.assertTrue(torch.equal(geo.request_block_table, block_table[1:]))
        for name, value in vars(geo).items():
            if torch.is_tensor(value):
                with self.subTest(tensor=name):
                    self.assertEqual(value.device, block_table.device)
                    self.assertEqual(value.dtype, torch.int32)

    def test_reuse_prefill_geometry_skips_group_bt(self):
        cum = torch.tensor([5, 9], dtype=torch.int32)
        seq_lens = torch.tensor([10, 12], dtype=torch.int32)
        bt = torch.arange(8, dtype=torch.int32).view(2, 4)
        geo = pivot_indexer.build_prefill_geometry(cum, seq_lens, bt, 0, group_size=4, reuse=True)
        self.assertIsNotNone(geo)
        self.assertIsNone(geo.group_bt)
        self.assertIsNone(geo.aslq_refine)
        self.assertIsNone(geo.sequence_lengths)
        self.assertEqual(geo.N_tail, 9)


class TestWeightedReuse(unittest.TestCase):
    def setUp(self):
        self.state = pivot_indexer.PivotDraftConfidence(4, 4, torch.device("cpu"))
        self.group = torch.arange(24, dtype=torch.bfloat16).view(4, 2, 3)
        self.batch = self.make_batch(["request"], [0])
        self.query_ends = torch.tensor([4], dtype=torch.int32)

    @staticmethod
    def make_batch(requests, slots):
        count = len(requests)
        return SimpleNamespace(
            req_ids=requests,
            num_reqs=count,
            idx_mapping=torch.tensor(slots, dtype=torch.int64),
            idx_mapping_np=np.array(slots),
            is_prefilling_np=np.zeros(count, dtype=bool),
            num_scheduled_tokens=np.full(count, 4),
        )

    def publish(self, confidence):
        self.state.publish(confidence)
        self.state.store_proposal(self.batch)

    def prepare(self, batch):
        self.state.prepare_verification(batch, {request: [1, 2, 3] for request in batch.req_ids})

    def test_weighted_decode_calls_the_reuse_operator(self):
        weights = torch.rand(4, 2, dtype=torch.bfloat16)
        self.publish(torch.tensor([[0.5, 0.25, 0.0]]))
        self.prepare(self.batch)
        metadata = _metadata(
            num_decodes=1,
            pivot_decode_g=4,
            cum_query_lens=torch.tensor([4], dtype=torch.int32),
            seq_lens=torch.tensor([8192], dtype=torch.int32),
            pivot_config=PivotConfig(enabled=True, mode="mtp_weighted_reuse"),
            pivot_draft_confidence=self.state,
        )
        candidates = torch.zeros(4, 2048, dtype=torch.int32)
        with mock.patch.object(
            torch.ops._C_ascend, "npu_indexer_coarse_screen", return_value=(candidates, None), create=True
        ) as coarse:
            result = pivot_indexer.select_pivot(
                _FakeIndexer(),
                self.group,
                weights,
                (torch.empty(0), None),
                metadata,
                metadata.cum_query_lens,
                metadata.seq_lens,
            )
        q, unchanged_weights, _ = coarse.call_args.args
        expected = (self.group[0].float() + self.group[1].float() * 0.5 + self.group[2].float() * 0.25) / 1.75
        torch.testing.assert_close(q, expected.bfloat16().expand_as(self.group))
        torch.testing.assert_close(unchanged_weights, weights)
        torch.testing.assert_close(result, candidates.unsqueeze(1))
        self.assertEqual(coarse.call_args.kwargs["coarse_count"], 2048)
        self.assertTrue(coarse.call_args.kwargs["is_modify_localwindow"])

    def test_no_proposal_short_context_and_consumed_confidence_keep_original_queries(self):
        long_keys = torch.tensor([8192])
        torch.testing.assert_close(self.state.pool_query(self.group, self.query_ends, long_keys), self.group)
        self.publish(torch.zeros(1, 3))
        self.prepare(self.batch)
        torch.testing.assert_close(self.state.pool_query(self.group, self.query_ends, torch.tensor([4098])), self.group)
        torch.testing.assert_close(
            self.state.pool_query(self.group, self.query_ends, torch.tensor([4099])),
            self.group[:1].expand_as(self.group),
        )
        self.prepare(self.batch)
        torch.testing.assert_close(self.state.pool_query(self.group, self.query_ends, long_keys), self.group)

    def test_different_request_does_not_inherit_confidence(self):
        self.publish(torch.zeros(1, 3))
        self.prepare(self.make_batch(["new_request"], [0]))
        torch.testing.assert_close(self.state.pool_query(self.group, self.query_ends, torch.tensor([8192])), self.group)

    def test_each_request_keeps_its_confidence_after_reordering(self):
        proposal_batch = self.make_batch(["a", "b"], [1, 3])
        self.state.publish(torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
        self.state.store_proposal(proposal_batch)
        self.prepare(self.make_batch(["b", "a"], [3, 1]))
        other = self.group + 48
        queries = torch.cat((self.group, other), dim=0)
        pooled = self.state.pool_query(queries, torch.tensor([4, 8]), torch.tensor([8192, 8192]))
        expected = torch.cat((self.group.float().mean(0).bfloat16().expand_as(self.group), other[:1].expand_as(other)))
        torch.testing.assert_close(pooled, expected)
        torch.testing.assert_close(
            self.state.pool_query(queries, torch.tensor([3, 8]), torch.tensor([8192, 8192])), queries
        )

    def test_partial_and_prefill_requests_keep_their_queries(self):
        batch = self.make_batch(["partial", "prefill"], [0, 2])
        self.state.publish(torch.zeros(2, 3))
        self.state.store_proposal(batch)
        batch.is_prefilling_np[1] = True
        self.state.prepare_verification(batch, {"partial": [1, 2], "prefill": [1, 2, 3]})
        queries = torch.cat((self.group, self.group), dim=0)
        torch.testing.assert_close(
            self.state.pool_query(queries, torch.tensor([4, 8]), torch.tensor([8192, 8192])), queries
        )


if __name__ == "__main__":
    unittest.main()
