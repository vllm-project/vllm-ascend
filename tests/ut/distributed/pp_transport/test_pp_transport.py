# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import __future__

import ast
import unittest
from pathlib import Path
from types import NoneType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.sequence import IntermediateTensors

from vllm_ascend.distributed.pp_transport import HcclTransport, create_pp_transport
from vllm_ascend.distributed.pp_transport import pp_util as pp_transport
from vllm_ascend.distributed.pp_transport.pp_util import resolve_spec_pp_support


@pytest.mark.parametrize(
    "indexer_type,use_index_cache,pattern,expected",
    [
        ("full", True, "FFSF", True),
        ("full", True, "FFFF", False),
        ("full", False, "FFSF", False),
        ("shared", False, "FFFF", True),
        ("shared", True, "FFFF", True),
        ("shared", True, "FFSF", True),
    ],
)
def test_topk_boundary_combines_indexshare_and_indexcache(indexer_type, use_index_cache, pattern, expected):
    config = SimpleNamespace(
        num_hidden_layers=4,
        indexer_types=["full", "shared", indexer_type, "shared"],
        use_index_cache=use_index_cache,
        index_topk_pattern=pattern,
    )
    assert pp_transport.pp_stage_requires_topk_indices(config, 2) is expected
    assert not pp_transport.pp_stage_requires_topk_indices(config, 0)
    assert not pp_transport.pp_stage_requires_topk_indices(config, config.num_hidden_layers)


@pytest.mark.parametrize(
    "method,architecture,needs_aux",
    [
        ("mtp", "Qwen3_5ForConditionalGeneration", False),
        ("eagle3", "MiniMaxM3SparseForCausalLM", True),
        ("eagle3", "MiniMaxM3SparseForConditionalGeneration", True),
        ("dspark", "DeepseekV4ForCausalLM", True),
        ("dspark", "GlmMoeDsaForCausalLM", True),
    ],
)
@pytest.mark.parametrize("pp_size", [1, 2])
def test_resolve_spec_pp_support(method, architecture, needs_aux, pp_size):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        model_config=SimpleNamespace(architecture=architecture),
        speculative_config=SimpleNamespace(method=method),
    )
    support = resolve_spec_pp_support(config)
    if pp_size == 1:
        assert support is None
    else:
        assert support.needs_aux_hidden_states is needs_aux


@pytest.mark.parametrize("method", [None, "ngram", "eagle3"])
def test_unregistered_spec_pp_support(method):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
        model_config=SimpleNamespace(architecture="OtherModel"),
        speculative_config=SimpleNamespace(method=method) if method else None,
    )
    assert resolve_spec_pp_support(config) is None


def test_aux_buffer_includes_stage_boundary():
    model = SimpleNamespace(config=SimpleNamespace(hidden_size=4), start_layer=2, aux_hidden_state_layers=(0, 2, 4))
    factory = pp_transport.make_empty_intermediate_tensors(
        model, lambda batch, dtype, device: IntermediateTensors({"hidden_states": torch.zeros(batch, 4)})
    )
    tensors = factory(3, torch.float32, torch.device("cpu"))
    aux = pp_transport.get_pp_transport_tensors(tensors, pp_transport.PPTransportDataType.AUX_HIDDEN_STATES)
    assert len(aux) == 2
    assert all(t.shape == (3, 4) for t in aux)


def _make_config(
    architecture: str,
    *,
    method: str = "dspark",
    pipeline_parallel_size: int = 2,
):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(method=method),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pipeline_parallel_size,
        ),
        model_config=SimpleNamespace(architecture=architecture),
    )


@pytest.mark.parametrize(
    "architecture",
    [
        "KimiLinearForCausalLM",
        "KimiK3ForCausalLM",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
    ],
)
def test_kimi_k3_dspark_pp_supports_all_target_aliases(architecture):
    support = resolve_spec_pp_support(_make_config(architecture))

    assert support is not None
    assert support.needs_aux_hidden_states


@pytest.mark.parametrize(
    "config",
    [
        _make_config("KimiLinearForCausalLM", pipeline_parallel_size=1),
        _make_config("KimiK31ForConditionalGeneration", pipeline_parallel_size=1),
        _make_config("UnsupportedForPP"),
        _make_config("KimiLinearForCausalLM", method="eagle"),
        _make_config("KimiK31ForConditionalGeneration", method="eagle"),
    ],
)
def test_kimi_k3_dspark_pp_support_stays_scoped(config):
    assert resolve_spec_pp_support(config) is None


class TestHcclTransport(unittest.TestCase):
    def test_factory(self):
        for size in (1, 2):
            with self.subTest(pp_size=size):
                config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=size))
                transport = create_pp_transport(config)
                if size == 1:
                    self.assertIsNone(transport)
                else:
                    self.assertIsInstance(transport, HcclTransport)
                    self.assertEqual(transport.send_work, [])

    def test_worker_execution_order(self):
        source = Path(__file__).resolve().parents[4] / "vllm_ascend/worker/worker.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NPUWorker")
        method = next(
            node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == "execute_model"
        )
        method.decorator_list = []
        transport, runner, pp_group = Mock(), Mock(), Mock()
        runner.is_pooling_model = False
        output_type = type("ModelRunnerOutput", (), {})
        namespace = {
            "get_ascend_config": lambda: SimpleNamespace(msmonitor_use_daemon=False),
            "get_pp_group": lambda: pp_group,
            "ModelRunnerOutput": output_type,
            "AsyncModelRunnerOutput": output_type,
            "NoneType": NoneType,
            "IntermediateTensors": IntermediateTensors,
        }
        exec(
            compile(
                ast.Module(body=[method], type_ignores=[]),
                str(source),
                "exec",
                flags=__future__.annotations.compiler_flag,
            ),
            namespace,
        )
        instance = SimpleNamespace(
            log_memory_stats=Mock(),
            _pp_transport=transport,
            model_runner=runner,
            profiler=None,
            vllm_config=Mock(),
            parallel_config=SimpleNamespace(distributed_executor_backend="mp"),
        )
        calls = Mock()
        calls.attach_mock(transport, "transport")
        calls.attach_mock(runner.execute_model, "forward")
        for first, tokens, sends in ((True, 3, True), (False, 3, True), (False, 0, False), (False, 3, False)):
            with self.subTest(first=first, tokens=tokens, sends=sends):
                calls.reset_mock()
                pp_group.is_first_rank = first
                pp_group.is_last_rank = False
                runner.execute_model.return_value = IntermediateTensors({}) if sends else None
                result = namespace["execute_model"](instance, SimpleNamespace(total_num_scheduled_tokens=tokens))
                self.assertIsNone(result)
                expected = ["transport.wait_sends"]
                if tokens and not first:
                    expected.append("transport.recv")
                expected.append("forward")
                if sends:
                    expected.append("transport.send")
                self.assertEqual([call[0] for call in calls.mock_calls], expected)

    def test_round_trip_policy_and_lazy_receive(self):
        config = Mock()
        transport = HcclTransport(config)
        tp_group = Mock()
        for sp in (False, True):
            with (
                self.subTest(sp=sp),
                patch("vllm_ascend.distributed.pp_transport.enable_sp", return_value=sp) as enable_sp,
                patch("vllm_ascend.distributed.pp_transport.get_tp_group", return_value=tp_group) as get_tp,
            ):
                events = []
                group = Mock()
                payload = {"hidden_states": torch.zeros(3, 4), "pp_transport_topk_indices_0": torch.zeros(3, 2)}
                metadata, device = Mock(), Mock()
                metadata.wait.side_effect = lambda events=events: events.append("metadata")
                device.wait.side_effect = lambda events=events: events.append("device")
                group.isend_tensor_dict.return_value = [metadata, device]
                transport.send(payload, group)
                metadata.wait.assert_not_called()
                transport.wait_sends()
                transport.wait_sends()
                self.assertEqual(events, ["metadata", "device"])
                group.isend_tensor_dict.assert_called_once_with(payload, all_gather_group=None if sp else tp_group)

                recv_handle = Mock()
                recv_handle.wait.side_effect = lambda events=events: events.append("recv")

                def postprocess(events=events, payload=payload):
                    events.append("postprocess")
                    payload["hidden_states"].fill_(7)

                group.irecv_tensor_dict.return_value = (payload, [recv_handle], [postprocess])
                received = transport.recv(group)
                recv_handle.wait.assert_not_called()
                self.assertIs(received.tensors, payload)
                self.assertTrue(torch.all(received["hidden_states"] == 7))
                self.assertEqual(events, ["metadata", "device", "recv", "postprocess"])
                recv_handle.wait.assert_called_once()
                group.irecv_tensor_dict.assert_called_once_with(all_gather_group=None if sp else tp_group)
                self.assertEqual(enable_sp.call_args_list, [unittest.mock.call(config)] * 2)
                self.assertEqual(get_tp.call_count, 0 if sp else 2)

    def test_send_failure_propagates(self):
        transport = HcclTransport(Mock())
        group = Mock()
        error = RuntimeError("send failed")
        group.isend_tensor_dict.side_effect = error
        with (
            patch("vllm_ascend.distributed.pp_transport.enable_sp", return_value=True),
            self.assertRaises(RuntimeError) as caught,
        ):
            transport.send({}, group)
        self.assertIs(caught.exception, error)
        transport.wait_sends()
