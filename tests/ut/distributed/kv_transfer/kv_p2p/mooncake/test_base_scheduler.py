# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.v1.kv_cache_interface import KVCacheSpec

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, UniformTypeKVCacheSpecs
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_scheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    MooncakeBaseConnectorScheduler,
)

from .helpers import (
    make_circular_spec,
    make_full_spec,
    make_kpool_tail_spec,
    make_mamba_spec,
    make_request,
    make_sfa_indexer_spec,
    make_sliding_spec,
)


def make_scheduler_config(
    *,
    is_consumer: bool = True,
    is_producer: bool = False,
    pcp_size: int = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            is_kv_consumer=is_consumer,
            is_kv_producer=is_producer,
            kv_role="kv_consumer" if is_consumer else "kv_producer",
            kv_port=6000,
        ),
        cache_config=SimpleNamespace(block_size=16),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2,
            tensor_parallel_size=4,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=2,
            data_parallel_size=3,
            data_parallel_rank=1,
            data_parallel_index=1,
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(compress_ratios=None)),
    )


@pytest.mark.parametrize("sliding_window", [False, True])
def test_base_scheduler_initializes_parallel_layout_and_control_port(
    monkeypatch: pytest.MonkeyPatch,
    sliding_window: bool,
) -> None:
    config = make_scheduler_config()
    spec = make_sliding_spec() if sliding_window else make_full_spec()
    group = KVCacheGroupSpec(layer_names=["layer.0"], kv_cache_spec=spec)
    kv_cache_config = SimpleNamespace(kv_cache_groups=[group])
    ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    init_ascend_config = MagicMock()
    monkeypatch.setattr(
        base_scheduler,
        "init_ascend_config",
        init_ascend_config,
    )
    monkeypatch.setattr(
        base_scheduler,
        "get_ascend_config",
        MagicMock(return_value=ascend_config),
    )
    monkeypatch.setattr(
        base_scheduler,
        "get_ip",
        MagicMock(return_value="10.0.0.1"),
    )

    scheduler = MooncakeBaseConnectorScheduler(config, "engine-d", kv_cache_config)  # type: ignore[arg-type]

    assert scheduler.engine_id == "engine-d"
    assert scheduler.block_size == 16
    assert scheduler.num_speculative_tokens == 3
    assert scheduler.ascend_config is ascend_config
    assert scheduler.side_channel_host == "10.0.0.1"
    assert scheduler.max_device_id == 24
    assert scheduler.side_channel_port == 6025
    assert scheduler.group_block_size == [16]
    assert scheduler.group_unique_specs == [[group.kv_cache_spec]]
    assert scheduler.need_truncate is sliding_window
    init_ascend_config.assert_called_once_with(config)


@pytest.mark.parametrize("independent_dp", [True, False], ids=["dense", "moe"])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_dp_schedulers_use_distinct_control_ports(monkeypatch, independent_dp, tp_size):
    """Independent dense engines retain their replica index after DP rank resets."""
    monkeypatch.setattr(base_scheduler, "init_ascend_config", MagicMock())
    monkeypatch.setattr(
        base_scheduler, "get_ascend_config", lambda: SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    )
    monkeypatch.setattr(base_scheduler, "get_ip", lambda: "127.0.0.1")
    schedulers = []
    for dp_index in range(2):
        config = make_scheduler_config(is_consumer=False, is_producer=True)
        config.parallel_config.tensor_parallel_size = tp_size
        config.parallel_config.pipeline_parallel_size = 1
        config.parallel_config.data_parallel_size = 1 if independent_dp else 2
        config.parallel_config.data_parallel_rank = 0 if independent_dp else dp_index
        config.parallel_config.data_parallel_index = dp_index
        schedulers.append(
            MooncakeBaseConnectorScheduler(config, f"engine-{dp_index}", SimpleNamespace(kv_cache_groups=[]))
        )

    assert schedulers[0].side_channel_port != schedulers[1].side_channel_port


@pytest.mark.parametrize(("is_consumer", "is_producer"), [(False, False), (True, True)])
def test_base_scheduler_rejects_invalid_transfer_roles(
    is_consumer: bool,
    is_producer: bool,
) -> None:
    config = make_scheduler_config(is_consumer=is_consumer, is_producer=is_producer)

    with pytest.raises(ValueError, match="exactly one KV transfer role"):
        MooncakeBaseConnectorScheduler(config, "engine", SimpleNamespace())  # type: ignore[arg-type]


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("kvpp", [1, 2])
def test_scheduler_keeps_ordinary_dcp_and_rejects_kvpp_with_indexer_cp(monkeypatch, tp, on, kvpp):
    config = make_scheduler_config()
    config.parallel_config.decode_context_parallel_size = 1
    config.parallel_config.tensor_parallel_size = tp
    spec = replace(make_sfa_indexer_spec(replication_size=1), indexer_cp_size=tp if on else 1)
    cache = SimpleNamespace(kv_cache_groups=[KVCacheGroupSpec(layer_names=["index"], kv_cache_spec=spec)])
    monkeypatch.setattr(base_scheduler, "init_ascend_config", lambda _: None)
    monkeypatch.setattr(
        base_scheduler, "get_ascend_config", lambda: SimpleNamespace(kvpp_config=SimpleNamespace(size=kvpp))
    )
    monkeypatch.setattr(base_scheduler, "get_ip", lambda: "127.0.0.1")
    if kvpp > 1 and on:
        with pytest.raises(ValueError, match="KVPP.*per-layer"):
            MooncakeBaseConnectorScheduler(config, "d", cache)
    else:
        assert MooncakeBaseConnectorScheduler(config, "d", cache).dcp_size == 1


def test_base_scheduler_accepts_consumer_pcp(monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_scheduler_config(pcp_size=2)
    monkeypatch.setattr(
        base_scheduler,
        "init_ascend_config",
        MagicMock(),
    )
    monkeypatch.setattr(
        base_scheduler,
        "get_ascend_config",
        lambda: SimpleNamespace(kvpp_config=SimpleNamespace(size=1)),
    )
    monkeypatch.setattr(
        base_scheduler,
        "get_ip",
        MagicMock(return_value="10.0.0.1"),
    )

    scheduler = MooncakeBaseConnectorScheduler(
        config,
        "engine",
        SimpleNamespace(kv_cache_groups=[]),
    )  # type: ignore[arg-type]

    assert scheduler.pcp_size == 2


def test_base_scheduler_accepts_producer_pcp(monkeypatch: pytest.MonkeyPatch) -> None:
    config = make_scheduler_config(is_consumer=False, is_producer=True, pcp_size=2)
    monkeypatch.setattr(base_scheduler, "init_ascend_config", MagicMock())
    monkeypatch.setattr(
        base_scheduler, "get_ascend_config", lambda: SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    )
    monkeypatch.setattr(base_scheduler, "get_ip", MagicMock(return_value="10.0.0.1"))

    scheduler = MooncakeBaseConnectorScheduler(
        config,
        "engine",
        SimpleNamespace(kv_cache_groups=[]),
    )  # type: ignore[arg-type]

    assert scheduler.pcp_size == 2
    assert scheduler.max_device_id == 48
    assert scheduler.side_channel_port == 6049


def test_base_scheduler_expands_unique_uniform_specs_in_layer_order() -> None:
    full = make_full_spec()
    sliding = make_sliding_spec()
    uniform = UniformTypeKVCacheSpecs(
        block_size=16,
        kv_cache_specs={"layer.0": full, "layer.1": full, "layer.2": sliding},
    )
    group = KVCacheGroupSpec(
        layer_names=["layer.1", "layer.0", "layer.2"],
        kv_cache_spec=uniform,
    )

    assert MooncakeBaseConnectorScheduler._get_group_unique_specs(group) == [full, sliding]
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace()))
    scheduler.group_unique_specs = [scheduler._get_group_unique_specs(group)]
    scheduler.kv_cache_groups = [KVCacheGroupSpec(["layer.0"], full), KVCacheGroupSpec(["layer.2"], sliding)]
    assert scheduler._needs_prefill_token_truncation() is True


def test_base_scheduler_transfer_blocks_handles_empty_and_state_without_speculation() -> None:
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.pcp_size = 1
    scheduler.dcp_size = 1
    scheduler.num_speculative_tokens = 0
    scheduler.group_block_size = [16]
    scheduler.group_unique_specs = [[make_mamba_spec()]]

    assert scheduler._get_transfer_block_ids((), prompt_len=32) == ()
    assert scheduler._get_transfer_block_ids(([10, 11],), prompt_len=32) == ([10, 11],)


def test_base_scheduler_keeps_recoverssm_checkpoint_and_trims_native_scratch_blocks() -> None:
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.pcp_size = 1
    scheduler.dcp_size = 1
    scheduler.num_speculative_tokens = 5
    scheduler.group_block_size = [16, 16]
    scheduler.group_unique_specs = [[make_mamba_spec()], [replace(make_mamba_spec(), num_speculative_blocks=5)]]

    assert scheduler._get_transfer_block_ids(([7], [20, 21, 22, 23, 24, 25]), prompt_len=32) == ([7], [20])


def test_base_scheduler_pcp_does_not_shard_attention_blocks() -> None:
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.pcp_size = 2
    scheduler.dcp_size = 1
    scheduler.num_speculative_tokens = 0
    scheduler.group_block_size = [16]
    scheduler.group_unique_specs = [[make_full_spec()]]

    assert scheduler._get_transfer_block_ids(([10, 11, 12, 13],), prompt_len=64) == ([10, 11, 12, 13],)


def test_base_scheduler_dcp_shards_full_attention_but_keeps_swa_block_size() -> None:
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.pcp_size = 2
    scheduler.dcp_size = 2
    scheduler.num_speculative_tokens = 0
    scheduler.group_block_size = [16, 16]
    scheduler.group_unique_specs = [[make_full_spec()], [make_sliding_spec()]]

    assert scheduler._get_transfer_block_ids(
        ([10, 11, 12, 13], [20, 21, 22, 23]),
        prompt_len=64,
    ) == ([10, 11], [20, 21, 22, 23])


@pytest.mark.parametrize("spec", [make_circular_spec(), make_kpool_tail_spec()])
def test_base_scheduler_keeps_single_circular_block_independent_of_prompt(spec: KVCacheSpec) -> None:
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.pcp_size = 2
    scheduler.dcp_size = 4
    scheduler.num_speculative_tokens = 3
    scheduler.group_block_size = [16]
    scheduler.group_unique_specs = [[spec]]

    assert scheduler._get_transfer_block_ids(([10],), prompt_len=4096) == ([10],)


def test_base_scheduler_abstract_contract_and_legacy_metadata_delegation() -> None:
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)

    with pytest.raises(NotImplementedError):
        scheduler.update_connector_output(MagicMock())
    with pytest.raises(NotImplementedError):
        scheduler.update_state_after_alloc(MagicMock(), MagicMock(), 0)
    with pytest.raises(NotImplementedError):
        scheduler.build_connector_meta(MagicMock())
    with pytest.raises(NotImplementedError):
        scheduler.request_finished(MagicMock(), ())

    scheduler.set_xfer_handshake_metadata_from_workers = MagicMock()  # type: ignore[method-assign]
    metadata = {0: MagicMock()}
    scheduler.set_xfer_handshake_metadata(metadata)
    scheduler.set_xfer_handshake_metadata_from_workers.assert_called_once_with(metadata)


@pytest.mark.parametrize("need_truncate", [False, True])
@pytest.mark.parametrize("params", [None, {}, {"do_remote_prefill": True}, {"do_remote_decode": True}])
def test_base_scheduler_on_new_request_truncates_only_stateful_producer(need_truncate, params):
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.need_truncate = need_truncate
    scheduler.kv_cache_config = SimpleNamespace(hash_block_size=2)
    scheduler.vllm_config = SimpleNamespace(num_hash_lookahead_tokens=1)
    request = make_request(
        prompt_token_ids=[1, 2, 3],
        num_prompt_tokens=3,
        _all_token_ids=[1, 2, 3],
        kv_transfer_params=None if params is None else dict(params),
        max_tokens=8,
    )

    scheduler.on_new_request(request)
    scheduler.on_new_request(request)

    truncated = need_truncate and params is not None and params.get("do_remote_decode", False)
    assert request.prompt_token_ids == ([1, 2] if truncated else [1, 2, 3])
    assert request._all_token_ids == request.prompt_token_ids
    assert request.num_prompt_tokens == (2 if truncated else 3)
    assert request.max_tokens == (1 if truncated else 8)
    if truncated:
        request.truncate_block_hashes.assert_called_once_with(2, 1)
    else:
        request.truncate_block_hashes.assert_not_called()


@pytest.mark.parametrize(
    ("need_truncate", "computed", "expected"),
    [
        (False, 0, (32, True)),
        (False, 16, (16, True)),
        (False, 32, (0, False)),
        (True, 0, (31, True)),
        (True, 31, (0, False)),
        (True, 32, (0, False)),
    ],
)
def test_shared_remote_prefill_tokens(need_truncate, computed, expected):
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.need_truncate = need_truncate
    request = make_request(kv_transfer_params={"do_remote_prefill": True})

    assert scheduler.get_num_new_matched_tokens(request, computed) == expected
    assert request.kv_transfer_params["num_computed_tokens"] == computed


@pytest.mark.parametrize("params", [None, {}, {"do_remote_decode": True}])
def test_shared_local_request_has_no_remote_tokens(params):
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    assert scheduler.get_num_new_matched_tokens(make_request(kv_transfer_params=params), 0) == (0, False)


@pytest.mark.parametrize("length", [1, 2, 3, 4, 127, 128, 129, 2048, 2050, 2051, 16384])
def test_dspine2_replays_three_rows_before_prefix_lookup(length):
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.need_truncate = True
    scheduler.replay_tokens = 3
    scheduler.kv_cache_config = SimpleNamespace(hash_block_size=2048)
    scheduler.vllm_config = SimpleNamespace(num_hash_lookahead_tokens=0)
    producer = make_request(
        prompt_token_ids=list(range(length)),
        num_prompt_tokens=length,
        _all_token_ids=list(range(length)),
        kv_transfer_params={"do_remote_decode": True},
    )
    scheduler.on_new_request(producer)
    scheduler.on_new_request(producer)
    prefix = length - 3 if length > 3 else length
    assert producer.prompt_token_ids == producer._all_token_ids == list(range(prefix))
    assert producer.num_prompt_tokens == prefix
    assert producer.truncate_block_hashes.call_count == int(length > 3)
    consumer = make_request(
        prompt_token_ids=list(range(length)),
        num_prompt_tokens=length,
        kv_transfer_params={"do_remote_prefill": True, "remote_num_prompt_tokens": prefix},
    )
    assert scheduler.get_num_new_matched_tokens(consumer, 0) == (max(length - 3, 0), length > 3)
    # An old producer left one row. Its recurrent state is already too new.
    consumer.kv_transfer_params["remote_num_prompt_tokens"] = length - 1
    assert scheduler.get_num_new_matched_tokens(consumer, 0) == (0, False)


@pytest.mark.parametrize("producer", [True, False])
@pytest.mark.parametrize("tp", [1, 2])
def test_dspine2_mooncake_replay_topology(monkeypatch, producer, tp):
    cfg = make_scheduler_config(is_consumer=not producer, is_producer=producer)
    cfg.parallel_config.tensor_parallel_size = tp
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.pipeline_parallel_size = 2 if producer and tp == 1 else 1
    cfg.parallel_config.data_parallel_size = 2 if not producer and tp == 1 else 1
    extra = {"dspine2_replay_tokens": 3}
    if tp == 2:
        extra.update(prefill={"tp_size": 2}, decode={"tp_size": 2})
    cfg.kv_transfer_config.kv_connector_extra_config = extra
    cfg.speculative_config = SimpleNamespace(num_speculative_tokens=7, method="ngram" if producer else "dflash")
    group = KVCacheGroupSpec(layer_names=["layer.34"], kv_cache_spec=make_mamba_spec())
    cache = SimpleNamespace(kv_cache_groups=[group])
    monkeypatch.setattr(base_scheduler, "init_ascend_config", MagicMock())
    monkeypatch.setattr(
        base_scheduler, "get_ascend_config", lambda: SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    )
    monkeypatch.setattr(base_scheduler, "get_ip", lambda: "127.0.0.1")
    scheduler = MooncakeBaseConnectorScheduler(cfg, "test", cache)
    assert scheduler.replay_tokens == 3
    if tp == 2:
        peer = "decode" if producer else "prefill"
        extra[peer]["tp_size"] = 1
        with pytest.raises(ValueError, match=peer):
            MooncakeBaseConnectorScheduler(cfg, "test", cache)
        extra[peer]["tp_size"] = 2
        cfg.parallel_config.data_parallel_size = 2
        with pytest.raises(ValueError, match="DP1"):
            MooncakeBaseConnectorScheduler(cfg, "test", cache)
        cfg.parallel_config.data_parallel_size = 1
    cfg.speculative_config.num_speculative_tokens = 3
    with pytest.raises(ValueError, match="K=7"):
        MooncakeBaseConnectorScheduler(cfg, "test", cache)
