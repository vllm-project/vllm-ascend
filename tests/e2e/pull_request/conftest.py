# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from pathlib import Path

import pytest

from tests.e2e.conftest import use_spec_decode_env
from tests.e2e.pull_request.utils import init_spec_decode_env

PR_TEST_DIR = Path(__file__).resolve().parent


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    if not item.path.resolve().is_relative_to(PR_TEST_DIR):
        return (yield)
    with use_spec_decode_env(init_spec_decode_env):
        return (yield)
