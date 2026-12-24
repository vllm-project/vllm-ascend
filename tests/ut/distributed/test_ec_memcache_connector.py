from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, call, patch

import pytest
import torch

from vllm_ascend.distributed.ec_transfer import ec_memcache_connector as connector_module
from vllm_ascend.distributed.ec_transfer.cache_matcher import (
    _CACHE_MATCHER_FACTORIES,
    CacheMatcher,
    build_cache_matcher,
    register_cache_matcher,
)
from vllm_ascend.distributed.ec_transfer.ec_memcache_connector import (
    DEFAULT_RECV_BUFFER_TOKENS,
    MIN_RECV_BUFFER_TOKENS,
    ECMemcacheConnector,
    ECMemcacheConnectorMetadata,
    _get_recv_buffer_tokens,
)
from vllm_ascend.distributed.ec_transfer.similarity.cache_statistics import CacheStatistics
from vllm_ascend.distributed.ec_transfer.similarity.similarity_cache_config import (
    DEFAULT_RESIZED_IMAGE_RECV_BUFFER_SIZE,
    MAX_RESIZED_IMAGE_RECV_BUFFER_SIZE,
    MIN_RESIZED_IMAGE_RECV_BUFFER_SIZE,
    SimilarityCacheConfig,
)
from vllm_ascend.distributed.ec_transfer.similarity.similarity_index import LocalSimilarityIndex


def _make_connector(capacity_tokens: int = 8, hidden_dim: int = 4) -> ECMemcacheConnector:
    connector = ECMemcacheConnector.__new__(ECMemcacheConnector)
    connector._backend = MagicMock()
    connector._hidden_dim = hidden_dim
    connector._dtype = torch.float32
    connector._elem_size = torch.empty(0, dtype=connector._dtype).element_size()
    connector._recv_buffer_tokens = capacity_tokens
    connector._recv_buffer = torch.arange(
        capacity_tokens * hidden_dim,
        dtype=connector._dtype,
    ).reshape(capacity_tokens, hidden_dim)
    connector._recv_buffer_reuse_event = None
    connector._recv_buffer_registered = True
    connector._put_executor = None
    return connector


def _key_info(nbytes: int) -> MagicMock:
    info = MagicMock()
    info.size.return_value = nbytes
    return info


@contextmanager
def _mock_npu_allocations(npu: MagicMock) -> Iterator[None]:
    real_empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs["device"] = "cpu"
        return real_empty(*args, **kwargs)

    with (
        patch.object(connector_module.torch, "empty", side_effect=cpu_empty),
        patch.object(connector_module.torch, "npu", npu, create=True),
    ):
        yield


@pytest.mark.parametrize(
    ("extra_config", "max_num_batched_tokens", "expected"),
    [
        ({}, DEFAULT_RECV_BUFFER_TOKENS, DEFAULT_RECV_BUFFER_TOKENS),
        (
            {"recv_buffer_tokens": MIN_RECV_BUFFER_TOKENS},
            DEFAULT_RECV_BUFFER_TOKENS,
            MIN_RECV_BUFFER_TOKENS,
        ),
        ({"recv_buffer_tokens": 4096}, 4096, 4096),
    ],
)
def test_get_recv_buffer_tokens(extra_config: dict, max_num_batched_tokens: int, expected: int) -> None:
    vllm_config = MagicMock()
    vllm_config.ec_transfer_config.get_from_extra_config.side_effect = lambda key, default: extra_config.get(
        key, default
    )
    vllm_config.scheduler_config.max_num_batched_tokens = max_num_batched_tokens

    assert _get_recv_buffer_tokens(vllm_config) == expected


@pytest.mark.parametrize("value", [True, 8192.0, "8192", None])
def test_get_recv_buffer_tokens_rejects_non_integer_values(value: object) -> None:
    vllm_config = MagicMock()
    vllm_config.ec_transfer_config.get_from_extra_config.return_value = value

    with pytest.raises(ValueError, match="recv_buffer_tokens must be an integer"):
        _get_recv_buffer_tokens(vllm_config)


@pytest.mark.parametrize(
    ("value", "max_num_batched_tokens"),
    [
        (MIN_RECV_BUFFER_TOKENS - 1, DEFAULT_RECV_BUFFER_TOKENS),
        (DEFAULT_RECV_BUFFER_TOKENS + 1, DEFAULT_RECV_BUFFER_TOKENS),
    ],
)
def test_get_recv_buffer_tokens_rejects_out_of_range_values(value: int, max_num_batched_tokens: int) -> None:
    vllm_config = MagicMock()
    vllm_config.ec_transfer_config.get_from_extra_config.return_value = value
    vllm_config.scheduler_config.max_num_batched_tokens = max_num_batched_tokens

    with pytest.raises(ValueError, match="recv_buffer_tokens must be between"):
        _get_recv_buffer_tokens(vllm_config)


def test_get_recv_buffer_tokens_requires_ec_transfer_config() -> None:
    vllm_config = MagicMock()
    vllm_config.ec_transfer_config = None

    with pytest.raises(ValueError, match="requires ec_transfer_config"):
        _get_recv_buffer_tokens(vllm_config)


def test_similarity_cache_config_accepts_nested_settings() -> None:
    vllm_config = MagicMock()
    vllm_config.ec_transfer_config.get_from_extra_config.return_value = {
        "enabled": True,
        "matcher": "phash_ssim",
        "max_hamming": 3,
        "ssim_threshold": 0.99,
        "resized_image_recv_buffer_size": 16384,
    }

    config = SimilarityCacheConfig.from_vllm_config(vllm_config)

    assert config.enabled is True
    assert config.matcher == "phash_ssim"
    assert config.max_hamming == 3
    assert config.ssim_threshold == 0.99
    assert config.resized_image_recv_buffer_size == 16384


def test_similarity_cache_config_uses_default_resized_recv_buffer_size() -> None:
    vllm_config = MagicMock()
    vllm_config.ec_transfer_config.get_from_extra_config.return_value = {}

    config = SimilarityCacheConfig.from_vllm_config(vllm_config)

    assert config.resized_image_recv_buffer_size == DEFAULT_RESIZED_IMAGE_RECV_BUFFER_SIZE


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"enabled": "true"}, "enabled must be a boolean"),
        ({"max_hamming": -1}, "max_hamming must be between"),
        ({"max_hamming": 4}, "max_hamming must be between"),
        ({"max_hamming": 5}, "max_hamming must be between"),
        ({"max_hamming": 6}, "max_hamming must be between"),
        ({"max_hamming": 7}, "max_hamming must be between"),
        ({"max_hamming": 8}, "max_hamming must be between"),
        ({"ssim_threshold": 1.01}, "ssim_threshold must be between"),
        (
            {"resized_image_recv_buffer_size": True},
            "resized_image_recv_buffer_size must be an integer",
        ),
        (
            {"resized_image_recv_buffer_size": (MIN_RESIZED_IMAGE_RECV_BUFFER_SIZE - 1)},
            "resized_image_recv_buffer_size must be between",
        ),
        (
            {"resized_image_recv_buffer_size": (MAX_RESIZED_IMAGE_RECV_BUFFER_SIZE + 1)},
            "resized_image_recv_buffer_size must be between",
        ),
        ({"max_capacity": 0}, "max_capacity must be a positive integer"),
        ({"max_capacity": True}, "max_capacity must be an integer"),
        ({"eviction_threshold": 0.0}, "eviction_threshold must be greater than 0 and at most 1"),
        ({"lower_watermark": 0.95}, "lower_watermark must be greater than 0 and less than eviction_threshold"),
        (
            {"lower_watermark": 1.0, "eviction_threshold": 1.0},
            "lower_watermark must be greater than 0 and less than eviction_threshold",
        ),
    ],
)
def test_similarity_cache_config_rejects_invalid_settings(settings: dict, message: str) -> None:
    vllm_config = MagicMock()
    vllm_config.ec_transfer_config.get_from_extra_config.return_value = settings

    with pytest.raises(ValueError, match=message):
        SimilarityCacheConfig.from_vllm_config(vllm_config)


def test_similarity_cache_config_accepts_custom_matcher_name() -> None:
    vllm_config = MagicMock()
    vllm_config.ec_transfer_config.get_from_extra_config.return_value = {
        "enabled": True,
        "matcher": "my_matcher",
    }

    config = SimilarityCacheConfig.from_vllm_config(vllm_config)

    assert config.matcher == "my_matcher"


def test_build_cache_matcher_rejects_unregistered_name() -> None:
    config = SimilarityCacheConfig(enabled=True, matcher="does_not_exist")

    with pytest.raises(ValueError, match="unknown cache matcher.*does_not_exist"):
        build_cache_matcher(MagicMock(), config, merge_size=2, model_id="model")


def test_register_cache_matcher_builds_custom_matcher() -> None:
    custom = MagicMock(spec=CacheMatcher)
    register_cache_matcher("custom_test_matcher", lambda *args, **kwargs: custom)
    try:
        config = SimilarityCacheConfig(enabled=True, matcher="custom_test_matcher")

        assert build_cache_matcher(MagicMock(), config, merge_size=2, model_id="model") is custom
    finally:
        _CACHE_MATCHER_FACTORIES.pop("custom_test_matcher", None)


@pytest.mark.parametrize("shared_result", [0, 7], ids=["hit", "evicted"])
def test_start_load_caches_reads_each_shared_embedding_once(shared_result: int) -> None:
    connector = _make_connector(capacity_tokens=4)
    connector._similarity_config = SimilarityCacheConfig(enabled=True)
    connector._get_connector_metadata = MagicMock(
        return_value=ECMemcacheConnectorMetadata(
            mm_hashes_need_loads=["similar", "other", "exact", "cached", "similar-again"],
            mm_hash_to_store_key={"similar": "exact", "cached": "unused", "similar-again": "exact"},
        )
    )
    size = 2 * connector._hidden_dim * connector._elem_size
    connector._backend.batch_get_key_info.side_effect = lambda keys: [_key_info(size) for _ in keys]
    connector._backend.batch_get_into_buffers.return_value = [shared_result, 0]
    cached = torch.full((2, connector._hidden_dim), -1.0)
    encoder_cache = {"cached": cached}

    with _mock_npu_allocations(MagicMock()):
        connector.start_load_caches(encoder_cache)

    connector._backend.batch_get_key_info.assert_called_once_with(["exact", "other"])
    connector._backend.batch_get_into_buffers.assert_called_once_with(
        ["exact", "other"], ANY, [size, size], connector_module.MmcDirect.COPY_G2L.value
    )
    assert encoder_cache["cached"] is cached
    torch.testing.assert_close(encoder_cache["other"], connector._recv_buffer[2:])
    if shared_result:
        assert set(encoder_cache) == {"cached", "other"}
        return
    expected = connector._recv_buffer[:2].clone()
    connector._recv_buffer.zero_()  # The next transfer can reuse the staging buffer.
    assert encoder_cache["exact"] is encoder_cache["similar"] is encoder_cache["similar-again"]
    assert len({value.data_ptr() for value in encoder_cache.values()}) == 3
    del encoder_cache["exact"]
    torch.testing.assert_close(encoder_cache["similar"], expected)
    torch.testing.assert_close(encoder_cache["similar-again"], expected)


def test_start_load_caches_reads_store_keys_and_injects_request_keys() -> None:
    connector = ECMemcacheConnector.__new__(ECMemcacheConnector)
    connector._similarity_config = SimilarityCacheConfig(enabled=True)
    connector._get_connector_metadata = MagicMock(
        return_value=ECMemcacheConnectorMetadata(
            mm_hashes_need_loads=["request-exact", "request-similar"],
            mm_hash_to_store_key={"request-similar": "candidate"},
        )
    )
    exact_embedding = torch.ones(2, 3)
    similar_embedding = torch.full((2, 3), 2.0)
    connector._ec_get_batch = MagicMock(return_value=[exact_embedding, similar_embedding])
    connector._ec_put = MagicMock()
    encoder_cache: dict[str, torch.Tensor] = {}

    connector.start_load_caches(encoder_cache)

    connector._ec_get_batch.assert_called_once_with(["request-exact", "candidate"])
    connector._ec_put.assert_not_called()
    assert encoder_cache["request-exact"] is exact_embedding
    assert encoder_cache["request-similar"] is similar_embedding


def _make_scheduler_connector() -> ECMemcacheConnector:
    connector = ECMemcacheConnector.__new__(ECMemcacheConnector)
    connector._backend = MagicMock()
    connector._similarity_config = SimilarityCacheConfig(enabled=True)
    connector._cache_matcher = MagicMock()
    connector._mm_hash_hits = set()
    connector._mm_hash_hit_count = 0
    connector._similarity_hit_count = 0
    connector._miss_count = 0
    connector._statistics_index = None
    connector._statistics_id = "test-scheduler"
    connector._mm_hashes_need_loads = set()
    connector._mm_hash_to_store_key = {}
    connector._mm_hashes_need_saves = set()
    return connector


def test_update_state_after_alloc_uses_cached_ssim_match() -> None:
    connector = _make_scheduler_connector()
    connector._cache_matcher.get_cached_match.return_value = "candidate"
    request = MagicMock(mm_features=[MagicMock(identifier="query", data="query-data")])

    connector.update_state_after_alloc(request, 0)

    assert connector._mm_hashes_need_loads == {"query"}
    assert connector._mm_hash_to_store_key == {"query": "candidate"}
    assert connector._similarity_hit_count == 1
    connector._cache_matcher.find_match.assert_not_called()
    connector._cache_matcher.persist_miss.assert_not_called()


def test_shared_index_outage_falls_back_to_embedding_save() -> None:
    connector = _make_scheduler_connector()
    connector._cache_matcher.get_cached_match.side_effect = connector_module.SimilarityIndexUnavailable()
    request = MagicMock(mm_features=[MagicMock(identifier="query", data="query-data")])
    connector.update_state_after_alloc(request, 0)
    assert connector._mm_hashes_need_saves == {"query"}
    assert connector._mm_hashes_need_loads == set()
    assert connector._miss_count == 1


def test_shared_index_configuration_error_is_not_hidden() -> None:
    connector = _make_scheduler_connector()
    connector._cache_matcher.get_cached_match.side_effect = connector_module.SimilarityIndexConfigurationError(
        "mismatch"
    )
    request = MagicMock(mm_features=[MagicMock(identifier="query", data="query-data")])
    with pytest.raises(connector_module.SimilarityIndexConfigurationError, match="mismatch"):
        connector.update_state_after_alloc(request, 0)
    assert not connector._mm_hashes_need_saves


@pytest.mark.parametrize(
    ("match_result", "expected_reason"),
    [
        (None, "no_match"),
        (RuntimeError("backend failed"), "similarity_match_exception"),
    ],
)
def test_update_state_after_alloc_records_similarity_miss(
    match_result: str | None | Exception,
    expected_reason: str,
) -> None:
    connector = _make_scheduler_connector()
    matcher = connector._cache_matcher
    matcher.get_cached_match.return_value = None
    if isinstance(match_result, Exception):
        matcher.find_match.side_effect = match_result
    else:
        matcher.find_match.return_value = match_result
    request = MagicMock(mm_features=[MagicMock(identifier="query", data="query-data")])

    operation_order: list[str] = []
    matcher.persist_miss.side_effect = lambda *_: operation_order.append("persist")
    original_record_miss = connector._record_similarity_miss

    def record_miss(mm_hash: str, **kwargs):
        original_record_miss(mm_hash, **kwargs)
        operation_order.append("record")

    with patch.object(connector, "_record_similarity_miss", side_effect=record_miss) as record:
        connector.update_state_after_alloc(request, 0)

    record.assert_called_once_with("query", reason=expected_reason, feature="query-data")
    matcher.persist_miss.assert_called_once_with("query", "query-data")
    assert operation_order == ["persist", "record"]
    assert connector._mm_hashes_need_saves == {"query"}
    assert connector._mm_hashes_need_loads == set()


@pytest.mark.parametrize(
    ("exists_result", "expected_loads", "expected_saves"),
    [([1], {"query"}, set()), ([0], set(), {"query"}), ([], set(), {"query"})],
)
def test_update_state_after_alloc_verifies_best_ssim_embedding_exists(
    exists_result: list[int],
    expected_loads: set[str],
    expected_saves: set[str],
) -> None:
    connector = _make_scheduler_connector()
    matcher = connector._cache_matcher
    matcher.get_cached_match.return_value = None
    matcher.find_match.return_value = "candidate"
    connector._backend.exists.return_value = exists_result
    request = MagicMock(mm_features=[MagicMock(identifier="query", data="query-data")])

    connector.update_state_after_alloc(request, 0)

    connector._backend.exists.assert_called_once_with(["candidate"])
    assert connector._mm_hashes_need_loads == expected_loads
    assert connector._mm_hash_to_store_key == ({"query": "candidate"} if expected_loads else {})
    assert connector._mm_hashes_need_saves == expected_saves


def test_ensure_cache_available_skips_similarity_prewarm_when_disabled() -> None:
    connector = ECMemcacheConnector.__new__(ECMemcacheConnector)
    connector._backend = MagicMock()
    connector._backend.exists.return_value = [1, 0]
    connector._similarity_config = SimilarityCacheConfig(enabled=False)
    connector._cache_matcher = MagicMock()
    connector._mm_hash_hits = set()
    connector._mm_hash_hit_count = 0
    exact_feature = MagicMock(
        identifier="request-exact",
        data="exact-data",
        mm_position=SimpleNamespace(offset=0, length=10),
    )
    missing_feature = MagicMock(
        identifier="request-missing",
        data="missing-data",
        mm_position=SimpleNamespace(offset=0, length=10),
    )
    request = MagicMock(mm_features=[exact_feature, missing_feature], num_prompt_tokens=10)

    assert connector.ensure_cache_available(request, 0)

    assert connector._mm_hash_hits == {"request-exact"}
    connector._cache_matcher.ensure_available.assert_not_called()


def test_exact_hit_count_is_recorded_when_cache_is_loaded() -> None:
    connector = _make_scheduler_connector()
    connector._backend.exists.return_value = [1]
    request = MagicMock(
        mm_features=[
            MagicMock(
                identifier="request-exact",
                data="exact-data",
                mm_position=SimpleNamespace(offset=0, length=10),
            )
        ],
        num_prompt_tokens=10,
    )

    connector.ensure_cache_available(request, 0)
    assert connector._mm_hash_hits == {"request-exact"}
    assert connector._mm_hash_hit_count == 0

    connector.update_state_after_alloc(request, 0)
    assert connector._mm_hashes_need_loads == {"request-exact"}
    assert connector._mm_hash_hit_count == 1

    # A later decode step probes the still-running request again, but does
    # not schedule its multimodal feature again, so it is not a new hit.
    connector.build_connector_meta(MagicMock())
    connector.ensure_cache_available(request, 0)
    assert connector._mm_hash_hits == {"request-exact"}
    assert connector._mm_hash_hit_count == 1


def test_ensure_cache_available_skips_probe_in_decode() -> None:
    connector = _make_scheduler_connector()
    connector._backend.exists.return_value = [1]
    request = MagicMock(
        request_id="request-decode",
        num_prompt_tokens=100,
        mm_features=[MagicMock(identifier="request-exact")],
    )

    assert connector.ensure_cache_available(request, 120)

    connector._backend.exists.assert_not_called()
    assert connector._mm_hash_hits == set()
    assert connector._mm_hash_hit_count == 0


def test_ensure_cache_available_skips_images_fully_computed_in_earlier_chunks() -> None:
    connector = _make_scheduler_connector()
    connector._backend.exists.return_value = [0]
    computed_feature = MagicMock(
        identifier="request-computed",
        data="computed-data",
        mm_position=SimpleNamespace(offset=0, length=10),
    )
    pending_feature = MagicMock(
        identifier="request-pending",
        data="pending-data",
        mm_position=SimpleNamespace(offset=10, length=10),
    )
    request = MagicMock(mm_features=[computed_feature, pending_feature], num_prompt_tokens=20)

    assert connector.ensure_cache_available(request, 10)

    connector._backend.exists.assert_called_once_with(["request-pending"])
    connector._cache_matcher.ensure_available.assert_called_once_with(
        ["request-pending"],
        [pending_feature],
    )
    assert connector._mm_hash_hits == set()


def test_scheduler_selects_data_client_before_constructing_similarity_matcher() -> None:
    vllm_config = MagicMock()
    vllm_config.model_config.model = "model"
    vllm_config.model_config.hf_config.vision_config.spatial_merge_size = 2
    vllm_config.ec_transfer_config.get_from_extra_config.side_effect = lambda key, default: (
        {
            "enabled": True,
            "matcher": "phash_ssim",
            "max_hamming": 3,
            "ssim_threshold": 0.99,
        }
        if key == "similarity_cache"
        else default
    )
    backend = MagicMock()

    with (
        patch.object(connector_module.MemcacheBackend, "create_scheduler_data_client", return_value=backend) as data,
        patch.object(connector_module.MemcacheBackend, "create_scheduler_client") as metadata,
        patch.object(connector_module, "build_cache_matcher") as matcher,
    ):
        connector = ECMemcacheConnector(vllm_config, connector_module.ECConnectorRole.SCHEDULER)

    data.assert_called_once_with(vllm_config.parallel_config)
    metadata.assert_not_called()
    matcher.assert_called_once_with(
        backend,
        connector._similarity_config,
        merge_size=2,
        model_id="model",
        index=ANY,
    )


def test_scheduler_keeps_metadata_client_when_similarity_cache_is_disabled() -> None:
    vllm_config = MagicMock()
    vllm_config.model_config.model = "model"
    vllm_config.ec_transfer_config.get_from_extra_config.side_effect = lambda _key, default: default
    backend = MagicMock()

    with (
        patch.object(connector_module.MemcacheBackend, "create_scheduler_data_client") as data,
        patch.object(connector_module.MemcacheBackend, "create_scheduler_client", return_value=backend) as metadata,
        patch.object(connector_module, "build_cache_matcher") as matcher,
    ):
        connector = ECMemcacheConnector(vllm_config, connector_module.ECConnectorRole.SCHEDULER)

    metadata.assert_called_once_with(vllm_config.parallel_config)
    data.assert_not_called()
    matcher.assert_not_called()
    assert connector._backend is backend
    assert connector._cache_matcher is None


def test_ec_get_batch_uses_offsets_and_copies_out() -> None:
    connector = _make_connector()
    bytes_per_token = connector._hidden_dim * connector._elem_size
    # Batch_get_key_info returns two values, tokens lengths are 2 and 3.
    connector._backend.batch_get_key_info.return_value = [
        _key_info(2 * bytes_per_token),
        _key_info(3 * bytes_per_token),
    ]
    # Two embeddings successfully returned from memcache.
    connector._backend.batch_get_into_buffers.return_value = [0, 0]
    previous_copy = MagicMock()
    connector._recv_buffer_reuse_event = previous_copy
    copy_done = MagicMock()
    npu = MagicMock()
    npu.Event.return_value = copy_done

    expected_first = connector._recv_buffer[:2].clone()
    expected_second = connector._recv_buffer[2:5].clone()
    base_addr = connector._recv_buffer.data_ptr()

    with _mock_npu_allocations(npu):
        embeddings = connector._ec_get_batch(["key0", "key1"])

    # After two embeddings successfully returned from memcache, assert whether they are equal.
    assert embeddings is not None
    assert torch.equal(embeddings[0], expected_first)
    assert torch.equal(embeddings[1], expected_second)
    connector._recv_buffer.zero_()
    # Clear the buffer of connector, assert whether the copy operation has been executed.
    assert torch.equal(embeddings[0], expected_first)
    assert torch.equal(embeddings[1], expected_second)

    connector._backend.batch_get_key_info.assert_called_once_with(["key0", "key1"])
    connector._backend.batch_get_into_buffers.assert_called_once_with(
        ["key0", "key1"],
        [base_addr, base_addr + 2 * bytes_per_token],
        [2 * bytes_per_token, 3 * bytes_per_token],
        connector_module.MmcDirect.COPY_G2L.value,
    )
    # In method _wait_recv_buffer_reusable, this synchronization operation has certainly been called
    # In this test, capacity_tokens = 8, is larger than 2 + 3 = 5
    previous_copy.synchronize.assert_called_once_with()
    copy_done.record.assert_called_once_with(npu.current_stream.return_value)
    assert connector._recv_buffer_reuse_event is copy_done
    connector._backend.register_buffer.assert_not_called()


def test_ec_get_batch_splits_requests_by_buffer_capacity() -> None:
    connector = _make_connector(capacity_tokens=4)
    bytes_per_token = connector._hidden_dim * connector._elem_size
    connector._backend.batch_get_key_info.return_value = [
        _key_info(2 * bytes_per_token),
        _key_info(3 * bytes_per_token),
        _key_info(bytes_per_token),
    ]
    connector._backend.batch_get_into_buffers.side_effect = [[0], [0, 0]]
    first_copy_done = MagicMock()
    second_copy_done = MagicMock()
    npu = MagicMock()
    npu.Event.side_effect = [first_copy_done, second_copy_done]

    base_addr = connector._recv_buffer.data_ptr()
    with _mock_npu_allocations(npu):
        embeddings = connector._ec_get_batch(["key0", "key1", "key2"])

    assert embeddings is not None
    assert all(embedding is not None for embedding in embeddings)
    assert connector._backend.batch_get_into_buffers.call_args_list == [
        call(
            ["key0"],
            [base_addr],
            [2 * bytes_per_token],
            connector_module.MmcDirect.COPY_G2L.value,
        ),
        call(
            ["key1", "key2"],
            [base_addr, base_addr + 3 * bytes_per_token],
            [3 * bytes_per_token, bytes_per_token],
            connector_module.MmcDirect.COPY_G2L.value,
        ),
    ]
    first_copy_done.synchronize.assert_called_once_with()
    assert connector._recv_buffer_reuse_event is second_copy_done


def test_ec_get_batch_reuses_one_temporary_buffer_for_oversized_values() -> None:
    connector = _make_connector(capacity_tokens=4)
    bytes_per_token = connector._hidden_dim * connector._elem_size
    connector._backend.batch_get_key_info.return_value = [
        _key_info(5 * bytes_per_token),
        _key_info(5 * bytes_per_token),
        _key_info(10 * bytes_per_token),
    ]
    connector._backend.batch_get_into_buffers.side_effect = [[0, 0], [0]]
    first_copy_done = MagicMock()
    second_copy_done = MagicMock()
    lifecycle: list[str] = []
    first_copy_done.synchronize.side_effect = lambda: lifecycle.append("sync0")
    second_copy_done.synchronize.side_effect = lambda: lifecycle.append("sync1")
    connector._backend.unregister_buffer.side_effect = lambda _ptrs, _sizes: lifecycle.append("unregister")
    npu = MagicMock()
    npu.Event.side_effect = [first_copy_done, second_copy_done]

    with _mock_npu_allocations(npu):
        embeddings = connector._ec_get_batch(["key0", "key1", "key2"])

    assert embeddings is not None
    assert [embedding.shape[0] for embedding in embeddings if embedding is not None] == [
        5,
        5,
        10,
    ]
    # Register_buffer can only be called once.
    connector._backend.register_buffer.assert_called_once()
    register_args = connector._backend.register_buffer.call_args.args
    temporary_buffer_ptr = register_args[0][0].address
    # Assert that the size of the registered buffer is the size of the largest embedding.
    assert register_args[0][0].size_bytes == 10 * bytes_per_token
    assert connector._backend.batch_get_into_buffers.call_args_list == [
        call(
            ["key0", "key1"],
            [temporary_buffer_ptr, temporary_buffer_ptr + 5 * bytes_per_token],
            [5 * bytes_per_token, 5 * bytes_per_token],
            connector_module.MmcDirect.COPY_G2L.value,
        ),
        call(
            ["key2"],
            [temporary_buffer_ptr],
            [10 * bytes_per_token],
            connector_module.MmcDirect.COPY_G2L.value,
        ),
    ]
    first_copy_done.synchronize.assert_called_once_with()
    second_copy_done.synchronize.assert_called_once_with()
    connector._backend.unregister_buffer.assert_called_once_with([temporary_buffer_ptr], [10 * bytes_per_token])
    assert lifecycle == ["sync0", "sync1", "unregister"]


def test_ec_get_batch_preserves_all_mixed_request_outputs() -> None:
    connector = _make_connector(capacity_tokens=4)
    bytes_per_token = connector._hidden_dim * connector._elem_size
    connector._backend.batch_get_key_info.return_value = [
        _key_info(2 * bytes_per_token),
        _key_info(5 * bytes_per_token),
        _key_info(2 * bytes_per_token),
    ]
    connector._backend.batch_get_into_buffers.side_effect = [[0, 0], [0]]
    regular_copy_done = MagicMock()
    oversized_copy_done = MagicMock()
    npu = MagicMock()
    npu.Event.side_effect = [regular_copy_done, oversized_copy_done]

    with _mock_npu_allocations(npu):
        embeddings = connector._ec_get_batch(["regular0", "oversized", "regular1"])

    assert embeddings is not None
    assert all(embedding is not None for embedding in embeddings)
    assert [embedding.shape[0] for embedding in embeddings if embedding is not None] == [
        2,
        5,
        2,
    ]
    assert connector._backend.batch_get_into_buffers.call_args_list[0].args[0] == [
        "regular0",
        "regular1",
    ]
    assert connector._backend.batch_get_into_buffers.call_args_list[1].args[0] == ["oversized"]
    regular_copy_done.synchronize.assert_called_once_with()
    oversized_copy_done.synchronize.assert_called_once_with()


def test_ec_get_batch_preserves_indices_when_key_metadata_is_skipped() -> None:
    connector = _make_connector()
    bytes_per_token = connector._hidden_dim * connector._elem_size
    connector._backend.batch_get_key_info.return_value = [
        _key_info(0),
        _key_info(bytes_per_token + 1),
        _key_info(2 * bytes_per_token),
    ]
    connector._backend.batch_get_into_buffers.return_value = [0]
    copy_done = MagicMock()
    npu = MagicMock()
    npu.Event.return_value = copy_done
    base_addr = connector._recv_buffer.data_ptr()

    with _mock_npu_allocations(npu):
        embeddings = connector._ec_get_batch(["empty", "unaligned", "valid"])

    assert embeddings is not None
    assert embeddings[0] is None
    assert embeddings[1] is None
    assert embeddings[2] is not None
    assert embeddings[2].shape == (2, connector._hidden_dim)
    connector._backend.batch_get_into_buffers.assert_called_once_with(
        ["valid"],
        [base_addr],
        [2 * bytes_per_token],
        connector_module.MmcDirect.COPY_G2L.value,
    )


def test_ec_get_batch_keeps_failed_or_missing_results_as_none() -> None:
    connector = _make_connector()
    bytes_per_token = connector._hidden_dim * connector._elem_size
    connector._backend.batch_get_key_info.return_value = [
        _key_info(bytes_per_token),
        _key_info(bytes_per_token),
        _key_info(bytes_per_token),
    ]
    connector._backend.batch_get_into_buffers.return_value = [0, 7]
    copy_done = MagicMock()
    npu = MagicMock()
    npu.Event.return_value = copy_done

    with _mock_npu_allocations(npu):
        embeddings = connector._ec_get_batch(["success", "failed", "missing"])

    assert embeddings is not None
    assert embeddings[0] is not None
    assert embeddings[1] is None
    assert embeddings[2] is None
    copy_done.record.assert_called_once_with(npu.current_stream.return_value)
    assert connector._recv_buffer_reuse_event is copy_done


def test_ec_get_batch_rejects_mismatched_key_info_count() -> None:
    connector = _make_connector()
    connector._backend.batch_get_key_info.return_value = [_key_info(16)]

    assert connector._ec_get_batch(["key0", "key1"]) is None
    connector._backend.batch_get_into_buffers.assert_not_called()


def test_shutdown_waits_unregisters_and_releases_receive_buffer() -> None:
    connector = _make_connector()
    copy_done = MagicMock()
    connector._recv_buffer_reuse_event = copy_done
    recv_buffer_ptr = connector._recv_buffer.data_ptr()
    recv_buffer_nbytes = connector._recv_buffer.nbytes

    connector.shutdown()

    copy_done.synchronize.assert_called_once_with()
    connector._backend.unregister_buffer.assert_called_once_with([recv_buffer_ptr], [recv_buffer_nbytes])
    assert connector._recv_buffer_registered is False
    assert connector._recv_buffer is None

    connector.shutdown()
    connector._backend.unregister_buffer.assert_called_once_with([recv_buffer_ptr], [recv_buffer_nbytes])


def test_similarity_cache_defaults_to_three_bit_hamming_distance():
    vllm_config = MagicMock()
    vllm_config.ec_transfer_config.get_from_extra_config.return_value = {}
    assert SimilarityCacheConfig().max_hamming == 3
    assert SimilarityCacheConfig.from_vllm_config(vllm_config).max_hamming == 3


@pytest.mark.parametrize("max_hamming", [-1, 4, 5, 6, 7, 8, True, 1.5])
def test_similarity_cache_constructor_rejects_invalid_hamming_distance(max_hamming):
    with pytest.raises(ValueError, match="max_hamming"):
        SimilarityCacheConfig(max_hamming=max_hamming)


def test_batch_reports_global_counts_without_changing_local_counts():
    connector = _make_scheduler_connector()
    index = LocalSimilarityIndex(SimilarityCacheConfig())
    index.report_cache_statistics("other", CacheStatistics(8, 1, 1))
    connector._statistics_index = index
    connector._mm_hash_hit_count = 0
    connector._similarity_hit_count = 2
    connector._miss_count = 18
    connector._mm_hashes_need_loads = {"similar"}
    connector._mm_hash_to_store_key = {"similar": "candidate"}
    meta = connector.build_connector_meta(MagicMock())
    snapshot = index.report_cache_statistics("other", CacheStatistics(8, 1, 1))
    assert snapshot.counts == CacheStatistics(8, 3, 19)
    assert connector.hit_rate == pytest.approx(2 / 20)
    assert meta.mm_hashes_need_loads == ["similar"]
    assert meta.mm_hash_to_store_key == {"similar": "candidate"}
    assert not connector._mm_hashes_need_loads


def test_statistics_outage_preserves_actions_and_next_batch_recovers():
    connector = _make_scheduler_connector()
    index = LocalSimilarityIndex(SimilarityCacheConfig())
    connector._statistics_index = index
    connector._miss_count = 1
    connector._mm_hashes_need_saves = {"first"}
    with patch.object(index, "report_cache_statistics", side_effect=connector_module.SimilarityIndexUnavailable()):
        meta = connector.build_connector_meta(MagicMock())
    assert meta.mm_hashes_need_saves == {"first"}
    assert connector._miss_count == 1
    connector._miss_count += 1
    connector._mm_hashes_need_saves = {"second"}
    connector.build_connector_meta(MagicMock())
    snapshot = index.report_cache_statistics("test-scheduler", CacheStatistics())
    assert snapshot.counts == CacheStatistics(0, 0, 2)


def test_shutdown_reports_before_closing_matcher():
    connector = _make_scheduler_connector()
    connector._statistics_index = MagicMock()
    connector._statistics_index.report_cache_statistics.return_value = LocalSimilarityIndex(
        SimilarityCacheConfig()
    ).report_cache_statistics("other", CacheStatistics())
    connector._wait_recv_buffer_reusable = MagicMock()
    order = MagicMock()
    order.attach_mock(connector._statistics_index.report_cache_statistics, "report")
    order.attach_mock(connector._cache_matcher.shutdown, "close")
    connector.shutdown()
    assert order.mock_calls[0] == call.report("test-scheduler", CacheStatistics())
    assert order.mock_calls[1] == call.close()
