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
import os
import time
from pathlib import Path
from unittest.mock import patch as mock_patch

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


def test_startup_overlay_enables_detector(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=False,
        startup_overlay={
            "detector": {
                "token_repeat": {"enabled": True, "window": 8, "repeat_sum_threshold": 4},
            }
        },
    )
    assert cfg.detector_get("token_repeat", "enabled") is True
    assert cfg.detector_get("token_repeat", "window") == 8


def test_malformed_json_keeps_previous(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
        startup_overlay={
            "detector": {"token_repeat": {"enabled": True, "window": 16}},
        },
    )
    cfg._reload_interval = 0.01  # UT: avoid waiting fixed 3s
    assert cfg.detector_get("token_repeat", "enabled") is True
    # Corrupt file; reload must soft-fail and keep in-memory config.
    cfg_path.write_text("{not-json", encoding="utf-8")
    time.sleep(0.02)
    changed = cfg.reload(force=True)
    assert changed is False or cfg.detector_get("token_repeat", "enabled") is True
    assert cfg.detector_get("token_repeat", "window") == 16


def test_hot_reload_picks_up_detector_enable(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
    )
    cfg._reload_interval = 0.01  # UT: avoid waiting fixed 3s
    assert cfg.detector_get("token_repeat", "enabled") is False
    _write(
        cfg_path,
        {
            "detector": {
                "token_repeat": {
                    "enabled": True,
                    "window": 8,
                    "repeat_sum_threshold": 4,
                    "min_tokens": 4,
                }
            }
        },
    )
    time.sleep(0.02)
    assert cfg.reload(force=True) is True
    assert cfg.detector_get("token_repeat", "enabled") is True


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


def test_detector_on_trigger_override_accepted(tmp_path: Path):
    """Per-detector on_trigger / dump_kv must validate (ActionExecutor reads them)."""
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
        startup_overlay={
            "detector": {
                "token_repeat": {
                    "enabled": True,
                    "on_trigger": ["report", "dump_kv"],
                    "dump_kv": {"scope": "request"},
                },
                "manual_trigger": {"on_trigger": ["report"]},
            }
        },
    )
    sec = cfg.detector_section("token_repeat")
    assert sec.get("on_trigger") == ["report", "dump_kv"]
    assert cfg.detector_section("manual_trigger").get("on_trigger") == ["report"]


def test_dump_manual_trigger_unknown_key_rejected():
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["dump"]["manual_trigger"] = 2
    with pytest.raises(ValueError, match="unknown key"):
        validate_runtime_config(data)


def test_token_repeat_window_wrong_type_rejected():
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["detector"]["token_repeat"]["window"] = "x"
    with pytest.raises(ValueError, match="detector.token_repeat.window"):
        validate_runtime_config(data)


def test_token_repeat_window_non_integer_float_rejected():
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["detector"]["token_repeat"]["window"] = 2.7
    with pytest.raises(ValueError, match="must be an integer"):
        validate_runtime_config(data)


def test_report_save_sensitive_wrong_type_rejected():
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["report"]["save_sensitive_info"] = "yes"
    with pytest.raises(ValueError, match="save_sensitive_info"):
        validate_runtime_config(data)


def test_metrics_level_normalizes_and_rejects_unknown():
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["metrics"]["level"] = 1
    validate_runtime_config(data)
    assert data["metrics"]["level"] == "detail"

    data = deepcopy(_DEFAULTS)
    data["metrics"]["level"] = "nope"
    with pytest.raises(ValueError, match="invalid metric level"):
        validate_runtime_config(data)

    data = deepcopy(_DEFAULTS)
    data["metrics"]["enabled"] = True
    with pytest.raises(ValueError, match="unknown key"):
        validate_runtime_config(data)


def test_hot_reload_apply_metric_level(tmp_path: Path):
    from vllm_ascend.observability.ms_metrics.level import (
        METRIC_LEVEL_BASIC,
        METRIC_LEVEL_DETAIL,
        get_metric_level,
        set_metric_level,
    )

    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
    )
    try:
        cfg.apply_metric_level()
        assert get_metric_level() == METRIC_LEVEL_BASIC

        _write(cfg_path, {"metrics": {"level": "detail"}})
        time.sleep(0.01)
        assert cfg.reload(force=True) is True
        cfg.apply_metric_level()
        assert cfg.metrics_level() == "detail"
        assert get_metric_level() == METRIC_LEVEL_DETAIL

        _write(cfg_path, {"metrics": {"level": "basic"}})
        time.sleep(0.01)
        assert cfg.reload(force=True) is True
        cfg.apply_metric_level()
        assert get_metric_level() == METRIC_LEVEL_BASIC
    finally:
        set_metric_level("basic")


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


def test_startup_overlay_unknown_top_level_reload_interval_falls_back(tmp_path: Path):
    """Bad overlay is rejected at bootstrap; service keeps defaults."""
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
        startup_overlay={
            "reload_interval_seconds": 999,
            "detector": {"token_repeat": {"enabled": True}},
        },
    )
    assert "reload_interval_seconds" not in cfg._data
    # Entire overlay dropped when validate fails — detector overlay not applied.
    assert cfg.detector_get("token_repeat", "enabled") is False


def test_unknown_nested_keys_hard_fail() -> None:
    """Unknown nested keys (formerly soft-popped) must fail validation."""
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    cases = [
        ("actions", {"queue_max_size": 128}, "queue_max_size"),
        ("dump", {"free_headroom_bytes": 1}, "free_headroom_bytes"),
        ("report", {"decode_token_ids": False}, "decode_token_ids"),
        ("report", {"include_block_ids": False}, "include_block_ids"),
        ("detector.spec_acceptance", {"short_log_interval_seconds": 9.0}, "short_log_interval_seconds"),
        ("detector.logits_finite", {"deferred_queue_max": 1}, "deferred_queue_max"),
        ("detector", {"output_substring": {"enabled": True}}, "output_substring"),
    ]
    for path, patch, needle in cases:
        data = deepcopy(_DEFAULTS)
        if path == "detector":
            data["detector"].update(patch)
        elif path.startswith("detector."):
            section = path.split(".", 1)[1]
            data["detector"][section].update(patch)
        else:
            data[path].update(patch)
        with pytest.raises(ValueError, match=needle):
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


def test_startup_overlay_unknown_key_soft_fails_to_defaults(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        startup_overlay={"detector": {"fatal_error": {"enabled": True}}},
    )
    # Bad overlay must not kill the service; fall back to defaults.
    assert cfg.detectors_enabled_in(cfg._data) is False
    assert cfg.detector_get("token_repeat", "enabled") is False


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


def test_same_mtime_content_change_reloads_via_digest(tmp_path: Path):
    """Bug #11: same-second equal-size edits must reload via content digest."""
    from vllm_ascend.observability.runtime_guard.detector.token_repeat import (
        TokenRepeatDetector,
    )

    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
    )
    # Equal-length values so st_size can stay stable; pin mtime after rewrite.
    _write(cfg_path, {"detector": {"token_repeat": {"enabled": False, "window": 10}}})
    assert cfg.reload(force=True) is True
    assert cfg.detector_get("token_repeat", "window") == 10
    pinned = cfg_path.stat().st_mtime_ns
    version_before = float(cfg.config_version)
    det = TokenRepeatDetector(runtime_config=cfg, runner=None)
    assert det.enabled is False
    assert det._window == 10
    applied = det._applied_config_version

    _write(cfg_path, {"detector": {"token_repeat": {"enabled": False, "window": 33}}})
    os.utime(cfg_path, ns=(pinned, pinned))
    assert cfg_path.stat().st_mtime_ns == pinned
    assert cfg.reload(force=False) is True
    assert cfg.detector_get("token_repeat", "window") == 33
    # Revision must advance even when file mtime is unchanged.
    assert float(cfg.config_version) > version_before
    det.refresh_from_config()
    assert det._window == 33
    assert det._applied_config_version != applied


def test_hot_reload_applies_restored_config_with_older_mtime(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
    )

    restored = tmp_path / "restored_runtime_config.json"
    _write(restored, {"dump": {"manual_dump": False}})
    _write(cfg_path, {"dump": {"manual_dump": True}})
    assert cfg.reload() is True
    assert cfg.manual_dump_armed() is True
    active_version = cfg.config_version

    older = int(cfg_path.stat().st_mtime) - 60
    os.utime(restored, (older, older))
    assert restored.stat().st_mtime < cfg_path.stat().st_mtime
    restored.replace(cfg_path)

    assert cfg.reload() is True
    assert cfg.manual_dump_armed() is False
    assert cfg.config_version > active_version
    assert cfg.reload() is False


def test_invalid_restored_config_keeps_last_good_and_logs_once(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
    )
    _write(cfg_path, {"dump": {"manual_dump": True}})
    assert cfg.reload()
    active_version = cfg.config_version

    restored = tmp_path / "restored_runtime_config.json"
    restored.write_text("{invalid json", encoding="utf-8")
    older = int(cfg_path.stat().st_mtime) - 60
    os.utime(restored, (older, older))
    restored.replace(cfg_path)

    with mock_patch("vllm_ascend.observability.runtime_config.config.logger") as logger:
        assert not cfg.reload()
        assert not cfg.reload()
    logger.error.assert_called_once()
    assert "[runtime_config] reload failed" in logger.error.call_args.args[0]
    assert cfg.manual_dump_armed()
    assert cfg.config_version == active_version

    _write(cfg_path, {"dump": {"manual_dump": False}})
    assert cfg.reload()
    assert not cfg.manual_dump_armed()


def test_reload_retries_apply_oserror(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    cfg = RuntimeConfig(config_path=cfg_path, report_dir=tmp_path / "report", ensure_file=True)
    _write(cfg_path, {"dump": {"manual_dump": True}})
    with (
        mock_patch.object(cfg, "_apply_loaded", side_effect=OSError("temporary apply failure")),
        mock_patch("vllm_ascend.observability.runtime_config.config.logger") as logger,
    ):
        assert not cfg.reload()
    logger.warning.assert_not_called()
    logger.error.assert_called_once()
    assert "[runtime_config] reload failed" in logger.error.call_args.args[0]
    assert cfg.reload()
    assert cfg.manual_dump_armed()


@pytest.mark.parametrize("mtime_offset", [-60, 60])
def test_mtime_change_without_content_change_skips_reload(tmp_path: Path, mtime_offset: int):
    """A timestamp change in either direction must not re-apply identical bytes."""
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
    )
    _write(cfg_path, {"detector": {"token_repeat": {"enabled": True, "window": 8}}})
    assert cfg.reload(force=True) is True
    assert cfg.detector_get("token_repeat", "window") == 8
    digest_before = cfg._content_digest
    changed_mtime = cfg_path.stat().st_mtime + mtime_offset
    os.utime(cfg_path, (changed_mtime, changed_mtime))
    assert cfg.reload(force=False) is False
    assert cfg._content_digest == digest_before
    assert cfg.detector_get("token_repeat", "window") == 8


# ---- JSONC (loads_jsonc lives in config.py) ---------------------------------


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


# ---- Regression: issue #26877 (dump.manual_dump null must mean disabled) ----


def test_manual_dump_null_normalized_to_disabled():
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import manual_dump_active, validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["dump"]["manual_dump"] = None
    data["dump"]["auto_max_times"] = 2
    # null must validate (no mutual-exclusion error) and normalize to off.
    validate_runtime_config(data)
    assert data["dump"]["manual_dump"] is False
    assert manual_dump_active(data["dump"]["manual_dump"]) is False
    # The hot-path helper itself must also treat raw None as disabled.
    assert manual_dump_active(None) is False


def test_manual_dump_null_startup_overlay_reports_off(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        startup_overlay={"dump": {"manual_dump": None}},
    )
    assert cfg.dump_enabled() is False
    assert cfg.manual_dump_armed() is False
    assert cfg.is_fully_off() is True


def test_manual_dump_bool_and_watermark_behavior_unchanged():
    from vllm_ascend.observability.runtime_config.config import manual_dump_active

    assert manual_dump_active(True) is True
    assert manual_dump_active(3) is True
    assert manual_dump_active(False) is False
    assert manual_dump_active(0) is False


# ---- Regression: issue #26883 (report token-id limits reject truncated floats) ----


@pytest.mark.parametrize("max_key", ["max_prompt_token_ids", "max_output_token_ids"])
@pytest.mark.parametrize("bad_val", [2.7, True, False, "100", float("nan"), float("inf"), -1, -2.5])
def test_report_token_id_limits_invalid_rejected(max_key: str, bad_val):
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["report"][max_key] = bad_val
    with pytest.raises(ValueError, match=f"report.{max_key}"):
        validate_runtime_config(data)


@pytest.mark.parametrize("max_key", ["max_prompt_token_ids", "max_output_token_ids"])
@pytest.mark.parametrize("good_val, expected", [(0, 0), (4096, 4096), (4096.0, 4096)])
def test_report_token_id_limits_valid_normalized_to_int(max_key: str, good_val, expected: int):
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["report"][max_key] = good_val
    validate_runtime_config(data)
    assert data["report"][max_key] == expected
    assert isinstance(data["report"][max_key], int)


# ---- Regression: issue #26887 (actions.defaults must be an object) ----


@pytest.mark.parametrize("bad_defaults", ["report", ["report"], 3, 2.5, True])
def test_actions_defaults_non_object_rejected(bad_defaults):
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    data = deepcopy(_DEFAULTS)
    data["actions"]["defaults"] = bad_defaults
    with pytest.raises(ValueError, match="actions.defaults"):
        validate_runtime_config(data)


def test_actions_defaults_bad_startup_overlay_falls_back(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        startup_overlay={"actions": {"defaults": "report"}},
    )
    # Bad overlay must fall back to defaults, not raise AttributeError later.
    assert cfg.actions_default_on_trigger() == ["report"]


def test_actions_defaults_bad_hot_reload_keeps_previous(tmp_path: Path):
    cfg_path = tmp_path / "runtime_config.json"
    _write(cfg_path, {})
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=True,
        startup_overlay={"actions": {"defaults": {"on_trigger": ["report", "dump_kv"]}}},
    )
    cfg._reload_interval = 0.01  # UT: avoid waiting fixed 3s
    assert cfg.actions_default_on_trigger() == ["report", "dump_kv"]
    _write(cfg_path, {"actions": {"defaults": "report"}})
    time.sleep(0.02)
    assert cfg.reload(force=True) is False
    assert cfg.actions_default_on_trigger() == ["report", "dump_kv"]
    # A valid string on_trigger still works after a good reload.
    _write(cfg_path, {"actions": {"defaults": {"on_trigger": "report"}}})
    time.sleep(0.02)
    assert cfg.reload(force=True) is True
    assert cfg.actions_default_on_trigger() == ["report"]
