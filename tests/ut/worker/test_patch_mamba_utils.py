# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_ascend.patch.worker import patch_mamba_utils


@pytest.mark.parametrize("use_aligned_tables", [False, True])
def test_initialize_preserves_aligned_table_references(monkeypatch, use_aligned_tables):
    upstream = MagicMock()
    monkeypatch.setattr(patch_mamba_utils, "_upstream_initialize_from_forward_context", upstream)
    ctx = SimpleNamespace(is_initialized=False)
    block_tables = [object()]
    aligned_tables = [object()] if use_aligned_tables else None
    args = (object(), object(), object())

    patch_mamba_utils._initialize_from_forward_context(ctx, *args, block_tables, aligned_tables)

    expected = aligned_tables if use_aligned_tables else block_tables
    assert ctx.aligned_index_block_tables is expected
    upstream.assert_called_once_with(ctx, *args, block_tables, aligned_tables)


def test_initialize_does_not_replace_references_after_initialization(monkeypatch):
    upstream = MagicMock()
    monkeypatch.setattr(patch_mamba_utils, "_upstream_initialize_from_forward_context", upstream)
    persistent_tables = [object()]
    ctx = SimpleNamespace(is_initialized=True, aligned_index_block_tables=persistent_tables)

    patch_mamba_utils._initialize_from_forward_context(
        ctx, object(), object(), object(), [object()], [object()]
    )

    assert ctx.aligned_index_block_tables is persistent_tables
    upstream.assert_called_once()
