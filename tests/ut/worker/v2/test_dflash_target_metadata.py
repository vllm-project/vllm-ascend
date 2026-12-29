# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from vllm_ascend.worker.v2.spec_decode.dflash import target_metadata as tm


@pytest.fixture
def runner():
    draft = SimpleNamespace(backend=tm.AscendFlashAttentionBackend, layer_names=["draft"], metadata_builders=[object()])
    qfa = SimpleNamespace(
        backend=tm.AscendC8MXFPAttentionBackend,
        layer_names=["qfa"],
        metadata_builders=[object.__new__(tm.AscendC8MXFPMetadataBuilder)],
    )
    gdn = SimpleNamespace(
        backend=tm.AscendGDNAttentionBackend,
        layer_names=["gdn"],
        metadata_builders=[object.__new__(tm.AscendGDNAttentionMetadataBuilder)],
    )
    config = SimpleNamespace(enable_prefix_caching=False, use_replayssm=False)
    return SimpleNamespace(
        attn_groups=[[qfa], [draft], [gdn]],
        speculator=SimpleNamespace(attn_groups=[[draft]]),
        cache_config=config,
        model_state=Mock(spec=tm.MambaHybridModelState, supports_mm_inputs=False),
        speculative_config=SimpleNamespace(enable_adaptive_verification=False),
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(is_kv_producer=False, is_kv_consumer=True), cache_config=config
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
        ascend_config=SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False)),
        sync_spec_pp_cpu_counts=False,
    )


def test_preserve_group_indices_and_reset_device_lengths(runner):
    groups, enabled = tm.configure_target_groups(runner, {"draft"})
    builder = groups[0][0].metadata_builders[0]
    assert enabled and builder.device_only_qfa_lengths
    assert groups == [runner.attn_groups[0], [], runner.attn_groups[2]]
    runner.attn_groups[2][0].metadata_builders.append(object())
    assert not tm.configure_target_groups(runner, {"draft"})[1]
    assert not builder.device_only_qfa_lengths


def test_unknown_qfa_builder_keeps_host_counts(runner):
    runner.attn_groups[0][0].metadata_builders.append(object())
    assert not tm.configure_target_groups(runner, {"draft"})[1]


def test_length_snapshot_is_local_to_one_build():
    from vllm_ascend.attention.utils import BatchLengthSnapshot

    device, cpu = MagicMock(), MagicMock()
    device.__len__.return_value = cpu.__len__.return_value = 2
    device.tolist.side_effect = [[8, 9], [10, 11]]
    cpu.tolist.return_value = [8, 9]
    snapshot = BatchLengthSnapshot(device)
    snapshot.read(device, cpu).append(1)
    assert snapshot.read(device, cpu) == [8, 9]
    device.tolist.assert_called_once()
    assert BatchLengthSnapshot(device, cpu).read(device, cpu) == [8, 9]
    device.tolist.assert_called_once()
    assert BatchLengthSnapshot(device).read(device, None) == [10, 11]


def test_mixed_and_partially_owned_groups(runner):
    runner.attn_groups[1][0].layer_names.append("target")
    groups, enabled = tm.configure_target_groups(runner, {"draft", "other"})
    assert groups == runner.attn_groups
    assert not enabled


def test_native_recover_device_lengths(runner):
    from vllm_ascend.attention.gdn_recoverssm_metadata import (
        AscendGDNRecoverSSMAttentionBackend,
        AscendGDNRecoverSSMMetadataBuilder,
    )

    config = runner.cache_config
    group = runner.attn_groups[2][0]
    group.backend = AscendGDNRecoverSSMAttentionBackend
    builder = object.__new__(AscendGDNRecoverSSMMetadataBuilder)
    group.metadata_builders = [builder]
    qfa = runner.attn_groups[0][0].metadata_builders[0]

    assert not tm._supports_recurrent_group(group, config)
    config.use_replayssm = True
    assert tm.configure_target_groups(runner, {"draft"})[1]
    assert qfa.device_only_qfa_lengths

    group.metadata_builders.append(object())
    assert not tm.configure_target_groups(runner, {"draft"})[1]
    assert not qfa.device_only_qfa_lengths

    group.metadata_builders.pop()
    config.enable_prefix_caching = True
    assert not tm._supports_recurrent_group(group, config)
    assert not tm.configure_target_groups(runner, {"draft"})[1]


def test_recover_rejects_unknown_backend(runner):
    runner.cache_config.use_replayssm = True
    assert not tm.configure_target_groups(runner, {"draft"})[1]


@pytest.mark.parametrize(
    "path",
    [
        "cache_config.enable_prefix_caching",
        "speculative_config.enable_adaptive_verification",
        "vllm_config.kv_transfer_config.is_kv_producer",
        "ascend_config.sparse_kv_offload_config.enabled",
        "sync_spec_pp_cpu_counts",
    ],
)
def test_keep_host_counts(runner, path):
    obj = runner
    *attrs, field = path.split(".")
    for attr in attrs:
        obj = getattr(obj, attr)
    setattr(obj, field, True)
    assert not tm.configure_target_groups(runner, {"draft"})[1]
