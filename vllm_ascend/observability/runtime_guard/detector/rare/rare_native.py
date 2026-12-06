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

"""Load the GIL-releasing rare_chars feed and adapt ``RareDetector`` tables to it.

Feature ids and GB input kinds are loaded from ``rare_feed_native.c`` via
``rare_enums`` (single source; CI asserts no drift).
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import numpy as np

from vllm_ascend.logger import init_logger_ascend

from .rare import GB_GATE, LN10, WIN, describe
from .rare_enums import FEAT as _FEAT
from .rare_enums import INPUT as _INPUT
from .rare_vocab import CI
from .result import Result

logger = init_logger_ascend(__name__)

_NATIVE_EXT = None
_NATIVE_EXT_TRIED = False
# Back-compat aliases for unit tests that reset the loader cache.
_MOD = None  # noqa: F841 — kept in sync by _load_native_ext
_MOD_TRIED = False


def _load_native_ext():
    """Load the setuptools Extension (``pip install`` / ``build_ext``).

    Also accepts an editable sidecar ``rare_feed_native*.so`` next to this file
    for local ``build_ext --inplace`` without reinstall.
    """
    global _NATIVE_EXT, _NATIVE_EXT_TRIED, _MOD, _MOD_TRIED
    if _NATIVE_EXT_TRIED:
        return _NATIVE_EXT
    _NATIVE_EXT_TRIED = True
    _MOD_TRIED = True

    pkg_name = "vllm_ascend.observability.runtime_guard.detector.rare.rare_feed_native"
    try:
        _NATIVE_EXT = importlib.import_module(pkg_name)
        _MOD = _NATIVE_EXT
        return _NATIVE_EXT
    except Exception:
        pass

    here = Path(__file__).resolve().parent
    candidates = [here / "rare_feed_native.so", *sorted(here.glob("rare_feed_native*.so"))]
    for path in candidates:
        if not path.is_file():
            continue
        spec = importlib.util.spec_from_file_location("rare_feed_native", path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception:
            continue
        _NATIVE_EXT = module
        _MOD = module
        return module
    _MOD = None
    return None


def _module():
    """Deprecated alias for ``_load_native_ext`` (tests may still call this)."""
    return _load_native_ext()


def _literal_fffd(byte_offsets: np.ndarray, byte_flat: np.ndarray, vocab_size: int) -> np.ndarray:
    """Count literal U+FFFD codepoints in each token's UTF-8 bytes."""
    out = np.zeros(vocab_size, np.uint8)
    for i in range(vocab_size):
        raw = byte_flat[int(byte_offsets[i]) : int(byte_offsets[i + 1])].tobytes()
        out[i] = raw.decode("utf-8", "ignore").count("\ufffd")
    return out


class NativeFeed:
    """Immutable tables plus the compiled extension."""

    def __init__(self, detector) -> None:
        """Copy vocab, rule, and GB tables into buffers the extension can hold."""
        module = _load_native_ext()
        if module is None:
            raise RuntimeError("rare_feed_native.so is not built")
        gb_model = detector.gbm
        if gb_model is None:
            raise RuntimeError("native feed requires the rare gb model")
        gate = getattr(detector, "gate", "fs")
        if gate != "fs":
            raise RuntimeError(
                f"NativeFeed only implements gate='fs' (got {gate!r}); "
                "use gate='fs' or the numpy reference path"
            )
        table = detector.T
        ref = detector.ref
        if ref is None or "lcat_s" not in ref:
            raise RuntimeError("native feed requires category tables")
        rcls = np.ascontiguousarray(table["rcls"], np.int8)
        vocab_size = int(rcls.shape[0])
        self._V = vocab_size
        # Cumulative token ids outside [0, V) skipped by native apply_token.
        self.oob_tokens = 0
        byte_offsets = np.ascontiguousarray(table["boff"], np.int64)
        byte_flat = np.ascontiguousarray(table["bflat"], np.uint8)
        if byte_offsets.shape[0] != vocab_size + 1:
            raise RuntimeError("boff must have length vocab + 1")
        lcat = np.ascontiguousarray(ref["lcat_s"], np.int64)
        fcat = np.ascontiguousarray(ref["fcat_s"], np.int64)
        if lcat.shape[0] != vocab_size + 1 or fcat.shape[0] != vocab_size + 1:
            raise RuntimeError("category sentinel must have length vocab + 1")
        is_letter = np.zeros(len(CI), np.uint8)
        from .rare import _LET

        is_letter[np.asarray(_LET, bool)] = 1
        unsupported = [name for name in gb_model.inputs if name not in _INPUT]
        if unsupported:
            raise RuntimeError(
                f"NativeFeed does not implement GB inputs {unsupported}; "
                f"supported={sorted(_INPUT)}"
            )
        in_kind = np.array([_INPUT[name] for name in gb_model.inputs], np.int8)
        atoms_f: list[int] = []
        atoms_k: list[int] = []
        atoms_t: list[float] = []
        begins: list[int] = []
        ends: list[int] = []
        strict: list[int] = []
        for rule, is_strict in zip(detector.compiled, detector.strict):
            begins.append(len(atoms_f))
            for _key, feat, kind, arg in rule:
                if feat not in _FEAT:
                    raise RuntimeError(f"native feed has no feature {feat}")
                if kind == "lt":
                    k, thr = 0, float(arg)
                elif kind == "gt":
                    k, thr = 1, float(arg)
                elif kind == "bool":
                    k, thr = 2, 0.0
                else:
                    raise RuntimeError(f"native feed has no atom kind {kind}")
                atoms_f.append(_FEAT[feat])
                atoms_k.append(k)
                atoms_t.append(thr)
            ends.append(len(atoms_f))
            strict.append(1 if is_strict else 0)
        if not atoms_f:
            raise RuntimeError("native feed requires at least one rule atom")
        qcat = np.zeros(len(gb_model._qfeat), np.uint8)
        qcmask = np.zeros(len(gb_model._qfeat), np.int64)
        qcat[np.asarray(gb_model._qcat, np.int64)] = 1
        qcmask[np.asarray(gb_model._qcat, np.int64)] = np.asarray(gb_model._qcmask, np.int64)
        qstart = np.concatenate(
            [np.asarray(gb_model._qstart, np.int64), np.array([len(gb_model._qfeat)], np.int64)]
        )
        self._keep = {
            "rcls": rcls,
            "first": np.ascontiguousarray(table["first"], np.int8),
            "last": np.ascontiguousarray(table["last"], np.int8),
            "lead": np.ascontiguousarray(table["lead"], np.uint8),
            "u8": np.ascontiguousarray(table["u8"], np.uint8),
            "boff": byte_offsets,
            "bflat": byte_flat,
            "lit": _literal_fffd(byte_offsets, byte_flat, vocab_size),
            "lcat": lcat,
            "fcat": fcat,
            "is_letter": is_letter,
            "in_kind": in_kind,
            "qfeat": np.ascontiguousarray(gb_model._qfeat, np.int32),
            "qthr": np.ascontiguousarray(gb_model._qthr, np.float64),
            "qcat": qcat,
            "qcmask": qcmask,
            "qrule": np.ascontiguousarray(gb_model._qrule, np.int64),
            "qstart": np.ascontiguousarray(qstart, np.int32),
            "qleaf": np.ascontiguousarray(gb_model._qleaf, np.float64),
            "qleaf0": np.ascontiguousarray(gb_model._qleaf0, np.int32),
            "atom_feat": np.asarray(atoms_f, np.int16),
            "atom_kind": np.asarray(atoms_k, np.int8),
            "atom_thr": np.asarray(atoms_t, np.float64),
            "rule_begin": np.asarray(begins, np.int32),
            "rule_end": np.asarray(ends, np.int32),
            "rule_strict": np.asarray(strict, np.uint8),
        }
        think = detector.think_end
        self._ctx = module.make_ctx(
            vocab_size,
            len(CI),
            int(in_kind.shape[0]),
            int(self._keep["qfeat"].shape[0]),
            int(gb_model._qleaf0.shape[0]),
            int(self._keep["atom_feat"].shape[0]),
            int(self._keep["rule_begin"].shape[0]),
            1 if think is None else 0,
            0 if think is None else int(think),
            float(LN10),
            float(gb_model.quant),
            float(gb_model.base),
            float(GB_GATE["fs"]),
            self._keep["rcls"],
            self._keep["first"],
            self._keep["last"],
            self._keep["lead"],
            self._keep["u8"],
            self._keep["boff"],
            self._keep["bflat"],
            self._keep["lit"],
            self._keep["lcat"],
            self._keep["fcat"],
            self._keep["is_letter"],
            self._keep["in_kind"],
            self._keep["qfeat"],
            self._keep["qthr"],
            self._keep["qcat"],
            self._keep["qcmask"],
            self._keep["qrule"],
            self._keep["qstart"],
            self._keep["qleaf"],
            self._keep["qleaf0"],
            self._keep["atom_feat"],
            self._keep["atom_kind"],
            self._keep["atom_thr"],
            self._keep["rule_begin"],
            self._keep["rule_end"],
            self._keep["rule_strict"],
        )
        self._mod = module
        self._rules = detector.rules
        self._bound = None
        self._bound_key: tuple[int, int] | None = None
        self._hit_cap = 0
        self._hit_row = np.empty(0, np.int32)
        self._hit_mon = np.empty(0, np.int16)
        self._hit_strict = np.empty(0, np.int16)
        self._hit_fired = np.empty(0, np.int64)
        # P9: reusable zero columns for finish batches. feed_impl ignores the
        # token/logprob values when finish=1 (it only checks row validity and
        # hold state), so the same buffers serve every finish batch.
        self._fin_n = 0
        self._fin_tok = np.empty(0, np.int64)
        self._fin_top1 = np.empty(0, np.float64)
        self._fin_chosen = np.empty(0, np.float64)
        if WIN != 64:
            raise RuntimeError("native feed window is 64")

    def _ensure_hits(self, n: int) -> None:
        if self._hit_cap >= n:
            return
        cap = max(n, self._hit_cap * 2, 8)
        self._hit_row = np.empty(cap, np.int32)
        self._hit_mon = np.empty(cap, np.int16)
        self._hit_strict = np.empty(cap, np.int16)
        self._hit_fired = np.empty(cap, np.int64)
        self._hit_cap = cap

    def _ensure_bound(self, batch):
        """Pin row-state buffers until the batch storage grows."""
        key = (int(batch._letters.shape[0]), id(batch._counts))
        if self._bound is not None and self._bound_key == key:
            return self._bound
        bind = getattr(self._mod, "bind_state", None)
        if bind is None:
            return None
        self._bound = bind(
            self._ctx,
            key[0],
            batch._counts,
            batch._letters,
            batch._prev_last,
            batch._answer,
            batch._ring,
            batch._ring_len,
            batch._dec_n,
            batch._dec_b,
            batch._prev,
            batch._has_hold,
            batch._hold_id,
            batch._hold_lp1,
            batch._hold_lpc,
            batch._t,
            batch._done,
            batch._monitor_set,
            batch._tokens_seen,
            batch._recent_len,
            batch._recent_tok,
            batch._recent_lp1,
            batch._recent_lpc,
        )
        self._bound_key = key
        return self._bound

    def feed(self, batch, rows: np.ndarray, token_ids: np.ndarray, top1: np.ndarray, chosen: np.ndarray) -> list[int]:
        return self._call(batch, rows, token_ids, top1, chosen, finish=0)

    def finish(self, batch, row: int) -> None:
        self._call(
            batch,
            np.asarray([row], np.int64),
            np.asarray([0], np.int64),
            np.asarray([0.0], np.float64),
            np.asarray([0.0], np.float64),
            finish=1,
        )

    def _ensure_finish_dummies(self, n: int) -> None:
        """Grow the reusable zero columns to cover an n-row finish batch."""
        if self._fin_n >= n:
            return
        cap = max(n, self._fin_n * 2, 8)
        self._fin_tok = np.zeros(cap, np.int64)
        self._fin_top1 = np.zeros(cap, np.float64)
        self._fin_chosen = np.zeros(cap, np.float64)
        self._fin_n = cap

    def finish_batch(self, batch, rows: np.ndarray) -> list[int]:
        """Finish every row in one native call (one GIL release for the batch).

        P9: the late-feed reap used to call :meth:`finish` once per request —
        four fresh numpy arguments, argument parsing, and a GIL crossing each
        time, all under the detector lock. ``feed_impl`` with ``finish=1``
        already loops the whole row list inside a single
        ``Py_BEGIN_ALLOW_THREADS`` section and never reads the token/logprob
        values, so one call with shared zero columns is semantically
        identical to N per-row calls.
        """
        n = int(np.asarray(rows).shape[0]) if rows is not None else 0
        if n == 0:
            return []
        self._ensure_finish_dummies(n)
        return self._call(batch, rows, self._fin_tok, self._fin_top1, self._fin_chosen, finish=1)

    def _call(self, batch, rows, token_ids, top1, chosen, finish: int) -> list[int]:
        rows = np.ascontiguousarray(rows, np.int64)
        token_ids = np.ascontiguousarray(token_ids, np.int64)
        top1 = np.ascontiguousarray(top1, np.float64)
        chosen = np.ascontiguousarray(chosen, np.float64)
        n = int(rows.shape[0])
        if n == 0:
            return []
        if not finish:
            # Match C apply_token: tok < 0 || tok >= V is skipped (no hold/decide).
            n_oob = int(np.count_nonzero((token_ids < 0) | (token_ids >= self._V)))
            if n_oob:
                self.oob_tokens += n_oob
                logger.debug(
                    "[rare_feed] skipped %s OOB token id(s); cumulative=%s vocab=%s",
                    n_oob,
                    self.oob_tokens,
                    self._V,
                )
        self._ensure_hits(n)
        bound = self._ensure_bound(batch)
        if bound is not None:
            n_hits = int(
                self._mod.feed_bound(
                    bound,
                    rows,
                    token_ids,
                    top1,
                    chosen,
                    self._hit_row,
                    self._hit_mon,
                    self._hit_strict,
                    self._hit_fired,
                    int(finish),
                )
            )
        else:
            n_hits = int(
                self._mod.feed(
                    self._ctx,
                    int(batch._letters.shape[0]),
                    batch._counts,
                    batch._letters,
                    batch._prev_last,
                    batch._answer,
                    batch._ring,
                    batch._ring_len,
                    batch._dec_n,
                    batch._dec_b,
                    batch._prev,
                    batch._has_hold,
                    batch._hold_id,
                    batch._hold_lp1,
                    batch._hold_lpc,
                    batch._t,
                    batch._done,
                    batch._monitor_set,
                    batch._tokens_seen,
                    batch._recent_len,
                    batch._recent_tok,
                    batch._recent_lp1,
                    batch._recent_lpc,
                    rows,
                    token_ids,
                    top1,
                    chosen,
                    int(finish),
                    self._hit_row,
                    self._hit_mon,
                    self._hit_strict,
                    self._hit_fired,
                )
            )
        hit_row = self._hit_row
        hit_mon = self._hit_mon
        hit_strict = self._hit_strict
        hit_fired = self._hit_fired
        for i in range(n_hits):
            row = int(hit_row[i])
            fired = int(hit_fired[i])
            mon = int(hit_mon[i])
            strict = int(hit_strict[i])
            if mon >= 0:
                batch._monitor[row] = Result(True, fired, describe(self._rules[mon]))
            if strict >= 0:
                batch._result[row] = Result(True, fired, describe(self._rules[strict]))
        return [int(hit_row[i]) for i in range(n_hits)]

    def new_id_map(self):
        return self._mod.map_new()

    def map_put(self, id_map, req_id: str, row: int) -> None:
        self._mod.map_put(id_map, req_id, int(row))

    def map_del(self, id_map, req_id: str) -> None:
        self._mod.map_del(id_map, req_id)

    def lookup(self, id_map, req_ids) -> np.ndarray:
        raw = self._mod.map_lookup(id_map, req_ids)
        if not raw:
            return np.zeros(0, np.int32)
        return np.frombuffer(raw, dtype=np.int32).copy()


def bind(detector) -> NativeFeed:
    """Return a native feed for ``detector``.

    Raises if ``rare_feed_native`` is not built or tables cannot be bound.
    """
    return NativeFeed(detector)
