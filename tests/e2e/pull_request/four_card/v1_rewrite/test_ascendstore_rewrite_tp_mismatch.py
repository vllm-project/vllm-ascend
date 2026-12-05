# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path

import pytest

from tests.e2e.pull_request.ascendstore_v1_benchmark import MODEL
from tests.e2e.pull_request.four_card.test_ascendstore_v1_tp_mismatch import run_tp_comparison


@pytest.mark.e2e_model(MODEL)
def test_production_and_rewrite_tp1_to_tp2_serve_performance(tmp_path: Path) -> None:
    run_tp_comparison(tmp_path, (("production", "AscendStoreConnector"), ("rewrite", "AscendStoreRewriteConnector")))
