#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""P0 UT: RuntimeConfig load / soft-fail / hot-reload / dump flags."""


from __future__ import annotations

import json

import time

from pathlib import Path

import pytest

from vllm_ascend.observability.runtime_config.config import RuntimeConfig


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_defaults_dump_and_detectors_off(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=False,
    )
    assert cfg.hot_reload_enabled is False
    assert cfg.dump_enabled() is False
    assert cfg.auto_dump_max_times() == 0
    assert cfg.detectors_enabled_in(cfg._data) is False


def test_dump_auto_and_manual_exclusive_or_derived(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
    )
    assert cfg.dump_enabled() is False
    _write(cfg_path, {"dump": {"auto_max_times": 3, "manual_dump": False}})
    time.sleep(0.01)
    cfg.reload(force=True)
    assert cfg.auto_dump_max_times() == 3
    assert cfg.dump_enabled() is True


def test_actions_default_on_trigger_includes_report(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
    )
    actions = cfg.actions_default_on_trigger()
    assert "report" in actions


def test_dump_manual_trigger_unknown_key_rejected():
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["dump"]["manual_trigger"] = 2
    with pytest.raises(ValueError, match="unknown key"):
        validate_runtime_config(data)


def test_report_save_sensitive_wrong_type_rejected():
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["report"]["save_sensitive_info"] = "yes"
    with pytest.raises(ValueError, match="save_sensitive_info"):
        validate_runtime_config(data)


def test_ascend_log_enabled_unknown_key_rejected():
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["ascend_log"]["enabled"] = True
    with pytest.raises(ValueError, match="unknown key"):
        validate_runtime_config(data)


def test_validate_rejects_top_level_reload_interval() -> None:
    """Unknown top-level keys (incl. retired reload_interval_seconds) hard-fail."""
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["reload_interval_seconds"] = 999
    with pytest.raises(ValueError, match="unknown top-level key"):
        validate_runtime_config(data)


def test_startup_overlay_dump_dir_overridden_by_ctor(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    overlay_dir = tmp_path / "from_overlay"
    ctor_dir = tmp_path / "from_ctor"
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        dump_dir=str(ctor_dir),
        startup_overlay={"dump": {"dump_dir": str(overlay_dir)}},
    )
    assert cfg.dump_root() == ctor_dir.resolve()


def test_startup_overlay_non_dict_raises(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    with pytest.raises(ValueError, match="must be a dict"):
        RuntimeConfig(
            config_path=cfg_path,
            report_dir=tmp_path / "report",
            startup_overlay=["not", "a", "dict"],
        )


def test_report_dir_explicit(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    reports = tmp_path / "reports"
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=reports,
        ensure_file=True,
    )
    assert cfg.report_dir == reports.resolve()
    assert cfg.dump_root() == reports.resolve() / "kv_cache"


def test_manual_dump_watermark_never_rewrites_json(tmp_path: Path):
    """``manual_dump: N`` is a watermark; consume bumps done, leaves JSON alone."""
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
    )
    _write(cfg_path, {"dump": {"manual_dump": 3, "auto_max_times": 0}})
    assert cfg.reload(force=True) is True
    assert cfg.manual_dump_target() == 3
    assert cfg.manual_dumps_done() == 0
    assert cfg.manual_dump_remaining() == 3

    assert cfg.consume_manual_dump() is True
    assert cfg.manual_dumps_done() == 1
    assert cfg.manual_dump_remaining() == 2
    assert json.loads(cfg_path.read_text(encoding="utf-8"))["dump"]["manual_dump"] == 3

    assert cfg.consume_manual_dump() is True
    assert cfg.manual_dumps_done() == 2
    assert cfg.manual_dump_remaining() == 1
    assert json.loads(cfg_path.read_text(encoding="utf-8"))["dump"]["manual_dump"] == 3

    assert cfg.consume_manual_dump() is True
    assert cfg.manual_dumps_done() == 3
    assert cfg.manual_dump_remaining() == 0
    assert json.loads(cfg_path.read_text(encoding="utf-8"))["dump"]["manual_dump"] == 3
    assert cfg.consume_manual_dump() is False


def test_manual_dump_skip_when_target_leq_done(tmp_path: Path):
    """Disk value ≤ already-completed dumps → no dump; raise N to dump again."""
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
    )
    _write(cfg_path, {"dump": {"manual_dump": 1, "auto_max_times": 0}})
    assert cfg.reload(force=True) is True
    assert cfg.consume_manual_dump() is True
    assert cfg.manual_dumps_done() == 1
    assert cfg.manual_dump_remaining() == 0

    # Same or lower target: skip.
    _write(cfg_path, {"dump": {"manual_dump": 1, "auto_max_times": 0}})
    assert cfg.reload(force=True) is True
    assert cfg.manual_dump_remaining() == 0
    assert cfg.consume_manual_dump() is False

    _write(cfg_path, {"dump": {"manual_dump": 0, "auto_max_times": 0}})
    assert cfg.reload(force=True) is True
    assert cfg.manual_dump_remaining() == 0

    # Bump above done → one more dump.
    _write(cfg_path, {"dump": {"manual_dump": 2, "auto_max_times": 0}})
    assert cfg.reload(force=True) is True
    assert cfg.manual_dump_remaining() == 1
    assert cfg.consume_manual_dump() is True
    assert cfg.manual_dumps_done() == 2
    assert json.loads(cfg_path.read_text(encoding="utf-8"))["dump"]["manual_dump"] == 2


def test_manual_dump_hand_edit_raises_target_while_catching_up(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
    )
    _write(cfg_path, {"dump": {"manual_dump": 3, "auto_max_times": 0}})
    assert cfg.reload(force=True) is True
    assert cfg.consume_manual_dump() is True
    assert cfg.manual_dumps_done() == 1
    assert cfg.manual_dump_remaining() == 2

    # Hand-edit raises target; done stays — remaining grows.
    _write(cfg_path, {"dump": {"manual_dump": 5, "auto_max_times": 0}})
    assert cfg.reload(force=True) is True
    assert cfg.manual_dumps_done() == 1
    assert cfg.manual_dump_target() == 5
    assert cfg.manual_dump_remaining() == 4


def test_bootstrap_overwrite_wipes_prestart_manual_dump_then_hot_reload_rearms(
    tmp_path: Path,
):
    """Pre-start hand-edit of manual_dump is overwritten; post-start hot-reload arms it."""
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {"dump": {"manual_dump": 1, "auto_max_times": 0}})

    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=False,  # production: persist deferred to persist_bootstrap_config
        hot_reload=True,
    )
    # Bootstrap ignores the pre-start file → default false.
    assert cfg.manual_dump_target() == 0
    assert cfg.manual_dump_remaining() == 0
    assert cfg.persist_bootstrap_config() is True
    on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert on_disk["dump"]["manual_dump"] is False

    # Ops path: start first, then raise N in the live file.
    _write(cfg_path, {"dump": {"manual_dump": 1, "auto_max_times": 0}})
    assert cfg.reload(force=True) is True
    assert cfg.manual_dump_target() == 1
    assert cfg.manual_dump_remaining() == 1
    assert cfg.consume_manual_dump() is True
    assert cfg.manual_dumps_done() == 1
    assert json.loads(cfg_path.read_text(encoding="utf-8"))["dump"]["manual_dump"] == 1


def test_loads_jsonc_comments_and_trailing_commas():
    from vllm_ascend.observability.runtime_config.config import loads_jsonc

    raw = """
    {
      // line comment
      "a": 1,
      "b": [2, 3,],
      /* block
         comment */
      "c": "keep // inside",
    }
    """
    assert loads_jsonc(raw) == {"a": 1, "b": [2, 3], "c": "keep // inside"}


def test_loads_jsonc_escaped_quote_in_string():
    from vllm_ascend.observability.runtime_config.config import loads_jsonc

    raw = r'{ "msg": "say \"hi\"", }'
    assert loads_jsonc(raw) == {"msg": 'say "hi"'}
