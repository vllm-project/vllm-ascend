"""Shared pytest bootstrap + fixtures for the veriflow test suite.

Puts the repo root on ``sys.path`` (tests/ has no ``__init__.py``) so
``import veriflow`` works no matter where pytest is launched from, and
provides the :func:`load_yaml` fixture every config-loading test uses —
``load_config`` exports the shared ``env:`` vars into ``os.environ`` and
rebinds ``config.ASCEND_ENV_SCRIPTS``, so each test snapshots and restores
that process-global state.

Run from the repo root:
    python3 -m pytest tests/ -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest                                                  # noqa: E402

from veriflow import config as config_mod                     # noqa: E402
import veriflow.env_utils as env_utils                        # noqa: E402
from veriflow.config import load_config                       # noqa: E402


@pytest.fixture
def load_yaml():
    """Load a veriflow config from an in-memory YAML string (temp file),
    restoring the process-global state ``load_config`` touches.

    Usage::

        def test_something(load_yaml):
            cfg = load_yaml(\"\"\"
                name: mini
                test_cases: []
            \"\"\")
    """
    saved_environ = os.environ.copy()
    saved_scripts = list(config_mod.ASCEND_ENV_SCRIPTS)
    env_utils._ascend_env_cache.clear()

    def _load(text: str):
        with tempfile.NamedTemporaryFile(
                "w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            f.write(textwrap.dedent(text))
            path = f.name
        try:
            return load_config(path)
        finally:
            os.unlink(path)

    yield _load

    os.environ.clear()
    os.environ.update(saved_environ)
    config_mod.ASCEND_ENV_SCRIPTS = saved_scripts
    env_utils._ascend_env_cache.clear()
