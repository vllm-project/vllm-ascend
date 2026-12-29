# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.sequence import IntermediateTensors

from vllm_ascend.distributed.pp_transport import create_pp_transport, post_sampled_receives_at_once
from vllm_ascend.distributed.pp_transport import pp_util as pp_transport
from vllm_ascend.distributed.pp_transport.pp_util import resolve_spec_pp_support
from vllm_ascend.utils import vllm_version_is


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


class TestPPTransport(unittest.TestCase):
    def test_factory(self):
        for size in (1, 2):
            with self.subTest(pp_size=size):
                config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=size))
                with (
                    patch(
                        "vllm.distributed.parallel_state.get_pp_group",
                        return_value=Mock(world_size=size, rank_in_group=0, is_last_rank=False),
                    ),
                    patch("torch.distributed.all_gather_object"),
                    patch("vllm.envs.VLLM_PP_TRANSPORT", "auto"),
                ):
                    transport = create_pp_transport(config, None)
                if size == 1:
                    self.assertIsNone(transport)
                else:
                    assert transport is not None
                    if vllm_version_is("0.35.0"):
                        from vllm_ascend.distributed.pp_transport import HcclTransport

                        self.assertIsInstance(transport, HcclTransport)
                    else:
                        from vllm.distributed.pp_transport import NcclTransport

                        self.assertIsInstance(transport, NcclTransport)
                    self.assertEqual(transport.send_work, [])

    @pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Requires upstream tensor specs")
    def test_explicit_copy_engine_unavailable(self):
        from vllm.distributed.pp_transport.copy_engine import CopyEngineUnavailable

        with (
            patch("vllm.distributed.parallel_state.get_pp_group", return_value=Mock(world_size=2)),
            patch("vllm.envs.VLLM_PP_TRANSPORT", "copy_engine"),
            self.assertRaises(CopyEngineUnavailable),
        ):
            create_pp_transport(Mock(), None)

    @pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Requires upstream tensor specs")
    def test_per_tensor_sp(self):
        config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=3))
        payload = {"hidden_states": torch.zeros(2, 4), "topk": torch.zeros(4, 2, dtype=torch.int32)}
        pp_handler = SimpleNamespace(sequence_parallel=frozenset({"hidden_states"}))
        group = Mock(world_size=3, rank_in_group=1, is_last_rank=False)
        metadata, device = Mock(), Mock()
        group.isend_tensor_dict.return_value = [metadata, device]
        group.irecv_tensor_dict.return_value = (payload, [], [])

        def exchange(specs, local, group):
            specs[1] = local
            specs[2] = local

        with (
            patch("vllm.distributed.parallel_state.get_pp_group", return_value=group),
            patch("vllm.envs.VLLM_PP_TRANSPORT", "auto"),
            patch("torch.distributed.all_gather_object", side_effect=exchange),
            patch("vllm.distributed.parallel_state.get_tp_group") as get_tp,
        ):
            transport = create_pp_transport(config, IntermediateTensors(payload), pp_handler)
            assert transport is not None
            transport.send(payload, group)
            transport.recv(group)
            transport.wait_sends()
        policy = {"all_gather_group": get_tp.return_value, "all_gather_tensors": {"hidden_states": False}}
        group.isend_tensor_dict.assert_called_once_with(payload, **policy)
        group.irecv_tensor_dict.assert_called_once_with(**policy)
        # GroupCoordinator tracks the metadata send. The transport waits only on device sends.
        metadata.wait.assert_not_called()
        device.wait.assert_called_once_with()

    @unittest.skipUnless(vllm_version_is("0.35.0"), "v0.35.0 transport policy")
    def test_round_trip_policy_and_lazy_receive(self):
        config = Mock()
        from vllm_ascend.distributed.pp_transport import HcclTransport

        transport = HcclTransport(config)
        tp_group = Mock()
        for sp in (False, True):
            with (
                self.subTest(sp=sp),
                patch("vllm_ascend.distributed.pp_transport.enable_sp", return_value=sp) as enable_sp,
                patch("vllm_ascend.distributed.pp_transport.get_tp_group", return_value=tp_group) as get_tp,
            ):
                events: list[str] = []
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

    @unittest.skipUnless(vllm_version_is("0.35.0"), "v0.35.0 transport policy")
    def test_send_failure_propagates(self):
        from vllm_ascend.distributed.pp_transport import HcclTransport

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


@pytest.mark.parametrize("depth", [1, 2, 3, 4, 8])
def test_deep_pipeline_posts_sampled_receives_as_soon_as_reserved(depth):
    """On every stage but the last, vLLM posts a receive of the sampled tokens pp_size steps after reserving
    it. A warm-up of a few steps then ends with the last stage's broadcasts left without receivers, and
    its closing synchronization never returns: two stages leave none unposted, deeper ones do."""
    from vllm.distributed.pp_transport import NcclBroadcast

    device, group, source = torch.device("cpu"), Mock(), 1
    if vllm_version_is("0.36.0"):  # v0.36.0 binds each broadcast to its group and source rank when it is made
        sampled = NcclBroadcast(group, source, {"tokens": (torch.int64, 4)}, device)
        drafts = NcclBroadcast(group, source, {"drafts": (torch.int64, 4)}, device)
    else:
        sampled = NcclBroadcast({"tokens": (torch.int64, 4)}, device)
        drafts = NcclBroadcast({"drafts": (torch.int64, 4)}, device)
    handler = SimpleNamespace(broadcasts={"sampled": sampled, "drafts": drafts})

    post_sampled_receives_at_once(handler, depth)

    posted = handler.broadcasts["sampled"]
    if depth <= 2 or not callable(getattr(sampled, "can_defer_recv", None)):
        assert posted is sampled
    else:
        assert posted is not sampled and posted.can_defer_recv() is False
        # The broadcast still does its own work: its sends and receives keep the handler's specifications.
        assert posted.dtypes == sampled.dtypes
    assert handler.broadcasts["drafts"] is drafts  # drafts are not deferred
