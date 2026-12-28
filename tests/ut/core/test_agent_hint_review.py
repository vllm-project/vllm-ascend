from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_ascend.core.agent_hint.params import CacheControlParams, convert_agent_hint_dict
from vllm_ascend.core.agent_hint.session_aware_manager import SessionAwareManager


@pytest.mark.parametrize("ttl", [None, "300", True])
def test_agent_hint_ttl_rejects_invalid_types(ttl):
    with pytest.raises(TypeError, match="ttl must be a number"):
        convert_agent_hint_dict({"cache_control": {"ttl": ttl}})


@pytest.mark.parametrize("ttl", [-1, float("nan"), float("inf"), float("-inf")])
def test_agent_hint_ttl_rejects_invalid_values(ttl):
    with pytest.raises(ValueError, match="ttl"):
        CacheControlParams(ttl=ttl)


@pytest.mark.parametrize("ttl", [0, 300, 3600, 3600.1, 7200, 86400])
def test_agent_hint_ttl_accepts_non_negative_finite_values(ttl):
    params = convert_agent_hint_dict({"cache_control": {"ttl": ttl}})
    assert params is not None
    assert params.cache_control is not None
    assert params.cache_control.ttl == float(ttl)


def _manager_with_hashes(old_hashes):
    manager = SessionAwareManager.__new__(SessionAwareManager)
    manager._session_hashes = {
        "session": [SimpleNamespace(block_hash=block_hash) for block_hash in old_hashes],
    }
    manager._session_state_manager = MagicMock()
    return manager


def test_register_hashes_noops_for_unchanged_prefix_hashes():
    manager = _manager_with_hashes([b"a", b"b", b"c"])

    manager.register_session_block_hash("session", [b"a", b"b", b"c"])

    manager._session_state_manager._lru.touch.assert_called_once_with("session")
    manager._session_state_manager.set_session_block_hashes.assert_not_called()
    manager._session_state_manager.append_session_block_hashes.assert_not_called()


def test_register_hashes_updates_when_last_prefix_hash_changes():
    manager = _manager_with_hashes([b"a", b"b"])
    new_hashes = [b"a", b"changed"]

    manager.register_session_block_hash("session", new_hashes)

    manager._session_state_manager.set_session_block_hashes.assert_called_once_with("session", new_hashes)
    manager._session_state_manager.append_session_block_hashes.assert_not_called()


def test_register_hashes_append_only_registers_tail():
    manager = _manager_with_hashes([b"a", b"b"])

    manager.register_session_block_hash("session", [b"a", b"b", b"c"])

    manager._session_state_manager.append_session_block_hashes.assert_called_once_with("session", [b"c"])
    manager._session_state_manager.set_session_block_hashes.assert_not_called()
