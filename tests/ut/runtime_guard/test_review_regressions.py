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

# mypy: ignore-errors
"""Regression UTs from the 2026-09-01 white-box review (task_spec/review_findings_20260901.md).

IDs map to review findings:
  V2  P0-5  dumps_report_json tolerates non-JSON scalars (report never lost)
  V3  P0-1  soft-fail: hook exceptions must never propagate into the engine
  V4  P0-2  defaults bootstrap loads + validates
  V5  P0-3  bootstrap invalid content falls back to defaults (no crash)
  V8  P1-B2 wave stamps discarded when requests are reaped (no leak)
  V9  P1-B3 ActionQueue: heavy job dropped (never inline on hot path); stop works with full queue
  V10 P1-C5 unknown detector sub-key rejected on reload (typo protection)
  V12 P1-A1 logits_finite: unattributable row warns only (never misattributes / no null-req incident)
  V13 P0-2  JSONC comments + trailing commas parse
"""


from __future__ import annotations

import time

from pathlib import Path

from vllm_ascend.observability.runtime_config.config import RuntimeConfig


def test_v4_defaults_bootstrap_loads_and_validates(tmp_path: Path):
    """Shipped defaults (no example jsonc) bootstrap and validate cleanly."""
    from copy import deepcopy

    from vllm_ascend.observability.runtime_config._defaults import _DEFAULTS
    from vllm_ascend.observability.runtime_config.config import validate_runtime_config

    merged = deepcopy(_DEFAULTS)
    validate_runtime_config(merged)

    cfg_path = tmp_path / "runtime_config.json"
    cfg = RuntimeConfig(
        config_path=cfg_path,
        report_dir=tmp_path / "report",
        ensure_file=True,
        hot_reload=False,
    )
    assert cfg.detectors_enabled_in(cfg._data) is False
    assert cfg.dump_enabled() is False
    assert cfg.report_max_prompt_token_ids() == 100000
    assert cfg.report_max_output_token_ids() == 100000


def test_v18h_apply_config_payload_bumps_follower_reload_ts(tmp_path: Path):
    """Followers must advance _last_reload_ts even when data is None."""
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

    path = tmp_path / "runtime_config.json"
    path.write_text("{}", encoding="utf-8")
    cfg = RuntimeConfig(
        config_path=path,
        hot_reload=True,
        ensure_file=False,
    )
    cfg._initial_broadcast_done = True
    cfg._last_reload_ts = time.time() - 100.0
    before = cfg._last_reload_ts
    changed = cfg.apply_config_sync_payload(
        {"version": float(cfg._version), "data": None},
        is_leader=False,
        leader_changed=False,
    )
    assert changed is False
    assert cfg._last_reload_ts >= before
    assert cfg.config_due_local() is False


def test_v23_dump_root_default_json_and_startup_seed(tmp_path: Path, monkeypatch):
    import json

    import vllm_ascend.observability.runtime_config.config as cfg

    monkeypatch.chdir(tmp_path)
    cfg_file = tmp_path / "runtime" / "config" / "runtime_config.json"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text("{}", encoding="utf-8")

    # Default: derived <report_dir>/kv_cache.
    rc = cfg.RuntimeConfig(config_path=str(cfg_file))
    assert rc.dump_root() == rc.report_dir / "kv_cache"

    # JSON key wins and is hot-reload visible.
    data = json.loads(cfg_file.read_text(encoding="utf-8"))
    data["dump"] = {"dump_dir": str(tmp_path / "custom_dumps")}
    cfg_file.write_text(json.dumps(data), encoding="utf-8")
    assert rc.reload()
    assert rc.dump_root() == (tmp_path / "custom_dumps").resolve()

    # Startup dump_dir always seeds (preexisting file ignored at bootstrap).
    cfg_file.write_text("{}", encoding="utf-8")
    seeded = cfg.RuntimeConfig(
        config_path=str(cfg_file),
        dump_dir=str(tmp_path / "from_startup"),
        ensure_file=True,
        hot_reload=True,
    )
    assert seeded.dump_root() == (tmp_path / "from_startup").resolve()
    on_disk = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert on_disk["dump"]["dump_dir"] == str(tmp_path / "from_startup")
    # Clear via hot-reload after start.
    data = json.loads(cfg_file.read_text(encoding="utf-8"))
    data["dump"]["dump_dir"] = None
    cfg_file.write_text(json.dumps(data), encoding="utf-8")
    assert seeded.reload(force=True)
    assert seeded.dump_root() == seeded.report_dir / "kv_cache"
