# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest

try:
    from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.draft_early_exit import (
        AscendDraftEarlyExit,
    )
except ImportError:
    AscendDraftEarlyExit = None


pytestmark = pytest.mark.skipif(AscendDraftEarlyExit is None, reason="requires upstream draft early exit")


def _validate_config(**overrides):
    kwargs = {
        "supports_decode_metadata_update": False,
        "attention_architecture": "GQA",
        "full_decode_graphs": True,
        "has_acceptance_estimator": True,
        "advances_draft_positions": True,
        "single_device": True,
    }
    kwargs.update(overrides)
    return AscendDraftEarlyExit.validate(**kwargs)


@pytest.mark.parametrize("architecture", ["GQA", "MLA"])
def test_validate_accepts_merged_gqa_mla(architecture):
    _validate_config(attention_architecture=architecture)


@pytest.mark.parametrize("architecture", ["DSA", "SFA", "QSA", "FA3", "CANN_FLASH_ATTN", None])
def test_validate_rejects_unverified_architectures(architecture):
    with pytest.raises(ValueError, match="merged GQA/MLA"):
        _validate_config(attention_architecture=architecture)


def test_validate_rejects_fused_decode_path():
    with pytest.raises(ValueError, match="fused draft decode"):
        _validate_config(supports_decode_metadata_update=True)


def test_validate_rejects_non_full_decode_graph():
    with pytest.raises(ValueError, match="FULL ACL graphs"):
        _validate_config(full_decode_graphs=False)
