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
# This file is a part of the vllm-ascend project.
#

"""Load packaged pattern.json once and compile alert thresholds for the native detector."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_CONFIG_PATH = Path(__file__).resolve().parent / "resources" / "pattern.json"
_OP_GE = 0
_OP_LE = 1
_MAX_ATOMS = 4
_MAX_FEATURE_RULES = 64
_NUM_FEATURES = 9
# The native and reference rings reserve one block beyond their supported history.
_MAX_EXACT_SPAN = 6000
_FEATURE_WINDOW_LIMITS = (
    ("a3_n4", 1024),
    ("a5_n4", 1024),
    ("novel_n4", 1024),
    ("p_n8", 1024),
    ("wrep_long", 2048),
    ("wrep_short", 2048),
    ("marker", 1024),
    ("sdup", 16),
    ("sep", 256),
)


def _as_int(value: Any, field: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise ValueError(f"pattern.json {field} must be an int")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"pattern.json {field} must be an int")
    iv = int(value)
    if iv > np.iinfo(np.int32).max:
        raise ValueError(f"pattern.json {field} exceeds int32")
    if min_value is not None and iv < min_value:
        raise ValueError(f"pattern.json {field} must be >= {min_value}")
    return iv


def _as_float(value: Any, field: str) -> float:
    error = f"pattern.json {field} must be a finite float"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(error)
    try:
        threshold = float(value)
    except OverflowError as exc:
        raise ValueError(error) from exc
    if not math.isfinite(threshold):
        raise ValueError(error)
    return threshold


def _as_reason_rule(row: dict[str, Any], field: str) -> tuple[str, str]:
    """Map JSON title and rule_id to Incident detail.reason and detail.rule."""
    title = row.get("title")
    rule_id = row.get("rule_id", row.get("reason"))  # Older rule files used reason for the ID.
    if not isinstance(title, str) or not title:
        raise ValueError(f"pattern.json {field}.title must be a non-empty string")
    if not isinstance(rule_id, str) or not rule_id:
        raise ValueError(f"pattern.json {field}.rule_id must be a non-empty string")
    if "reason" in row and row["reason"] != rule_id:
        raise ValueError(f"pattern.json {field} has conflicting rule_id and reason")
    return title, rule_id


def load_pattern_rules(path: str | None = None) -> dict[str, Any]:
    """Parse and validate packaged thresholds. Cached per resolved path."""
    cfg_path = Path(path).resolve() if path else _CONFIG_PATH
    return _load_pattern_rules_cached(str(cfg_path))


@lru_cache(maxsize=8)
def _load_pattern_rules_cached(cfg_path: str) -> dict[str, Any]:
    cfg_path_obj = Path(cfg_path)
    with cfg_path_obj.open(encoding="utf-8") as source:
        data = json.load(source)
    if not isinstance(data, dict):
        raise ValueError("pattern.json must be an object")

    windows = data.get("feature_windows")
    if not isinstance(windows, dict):
        raise ValueError("pattern.json feature_windows must be an object")
    feature_windows: np.ndarray = np.zeros(_NUM_FEATURES, dtype=np.int32)
    for i, (key, limit) in enumerate(_FEATURE_WINDOW_LIMITS):
        if key not in windows:
            raise ValueError(f"pattern.json feature_windows missing {key}")
        window = _as_int(windows[key], f"feature_windows.{key}", min_value=1)
        if window > limit:
            raise ValueError(f"pattern.json feature_windows.{key} exceeds retained history ({limit})")
        feature_windows[i] = window

    exact = data.get("exact")
    if not isinstance(exact, list) or len(exact) != 2:
        raise ValueError("pattern.json exact must be a list of length 2")
    exact_params: np.ndarray = np.zeros((2, 3), dtype=np.int32)
    reasons: list[str] = []  # Incident detail.reason (JSON title)
    rules: list[str] = []  # Incident detail.rule (JSON rule_id)
    persist_vals: list[int] = []
    for i, row in enumerate(exact):
        if not isinstance(row, dict):
            raise ValueError(f"pattern.json exact[{i}] must be an object")
        pmin = _as_int(row.get("pmin"), f"exact[{i}].pmin", min_value=1)
        pmax = _as_int(row.get("pmax"), f"exact[{i}].pmax", min_value=1)
        copies = _as_int(row.get("copies"), f"exact[{i}].copies", min_value=2)
        if pmin > pmax:
            raise ValueError(f"pattern.json exact[{i}].pmin exceeds pmax")
        if pmax * copies > _MAX_EXACT_SPAN:
            raise ValueError(f"pattern.json exact[{i}].pmax * copies exceeds retained history ({_MAX_EXACT_SPAN})")
        exact_params[i] = (pmin, pmax, copies)
        persist_vals.append(_as_int(row.get("persist"), f"exact[{i}].persist", min_value=1))
        reason, rule = _as_reason_rule(row, f"exact[{i}]")
        reasons.append(reason)
        rules.append(rule)

    run_max = data.get("run_max")
    if not isinstance(run_max, dict):
        raise ValueError("pattern.json run_max must be an object")
    run_thr = _as_int(run_max.get("threshold"), "run_max.threshold", min_value=1)
    persist_vals.append(_as_int(run_max.get("persist"), "run_max.persist", min_value=1))
    reason, rule = _as_reason_rule(run_max, "run_max")
    reasons.append(reason)
    rules.append(rule)

    feature_rules = data.get("feature_rules")
    if not isinstance(feature_rules, list) or not (1 <= len(feature_rules) <= _MAX_FEATURE_RULES):
        raise ValueError(f"pattern.json feature_rules must have 1..{_MAX_FEATURE_RULES} entries")
    n_feat = len(feature_rules)
    atom_meta: np.ndarray = np.zeros((n_feat, 1 + _MAX_ATOMS * 2), dtype=np.int32)
    atom_thr: np.ndarray = np.zeros((n_feat, _MAX_ATOMS), dtype=np.float64)
    for i, rule in enumerate(feature_rules):
        if not isinstance(rule, dict):
            raise ValueError(f"pattern.json feature_rules[{i}] must be an object")
        clauses = rule.get("all")
        if not isinstance(clauses, list) or not (1 <= len(clauses) <= _MAX_ATOMS):
            raise ValueError(f"pattern.json feature_rules[{i}].all must have 1..{_MAX_ATOMS} atoms")
        atom_meta[i, 0] = len(clauses)
        for j, atom in enumerate(clauses):
            if not isinstance(atom, dict) or "f" not in atom:
                raise ValueError(f"pattern.json feature_rules[{i}].all[{j}] invalid")
            feat = _as_int(atom["f"], f"feature_rules[{i}].all[{j}].f")
            if not 0 <= feat < _NUM_FEATURES:
                raise ValueError(f"pattern.json feature index out of range: {feat}")
            if "ge" in atom and "le" not in atom:
                op, thr = _OP_GE, _as_float(atom["ge"], f"feature_rules[{i}].all[{j}].ge")
            elif "le" in atom and "ge" not in atom:
                op, thr = _OP_LE, _as_float(atom["le"], f"feature_rules[{i}].all[{j}].le")
            else:
                raise ValueError(f"pattern.json feature_rules[{i}].all[{j}] needs exactly one of ge/le")
            atom_meta[i, 1 + j * 2] = feat
            atom_meta[i, 1 + j * 2 + 1] = op
            atom_thr[i, j] = thr
        persist_vals.append(_as_int(rule.get("persist"), f"feature_rules[{i}].persist", min_value=1))
        reason, rule_id = _as_reason_rule(rule, f"feature_rules[{i}]")
        reasons.append(reason)
        rules.append(rule_id)

    num_rules = 2 + 1 + n_feat
    if len(reasons) != num_rules or len(rules) != num_rules or len(persist_vals) != num_rules:
        raise ValueError("pattern.json rule metadata length mismatch")
    if len(set(reasons)) != len(reasons):
        raise ValueError("pattern.json titles (Incident reasons) must be unique")

    return {
        "reasons": tuple(reasons),
        "rules": tuple(rules),
        "persist": np.ascontiguousarray(persist_vals, dtype=np.int32),
        "exact_params": np.ascontiguousarray(exact_params),
        "run_max_threshold": run_thr,
        "feature_windows": np.ascontiguousarray(feature_windows),
        "atom_meta": np.ascontiguousarray(atom_meta),
        "atom_thr": np.ascontiguousarray(atom_thr),
        "num_feature_rules": n_feat,
        "num_rules": num_rules,
        "path": cfg_path,
    }
