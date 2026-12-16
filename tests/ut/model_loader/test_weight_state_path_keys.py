# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot access chains must survive dict keys that are not JSON primitives.

DeepSeek V4.1 keeps post-process tensors in dicts keyed by ``torch.dtype`` /
enums / tuples. ``json.dumps`` of the raw chain used to abort the whole
snapshot save; the keys are now encoded for the manifest and decoded back to
the live key objects on restore.
"""

import enum
import json
import unittest

import torch

from vllm_ascend.model_loader.weight_state import (
    KEY_UNENCODABLE,
    decode_path_key,
    encode_path_key,
    iter_module_weight_states,
)


class _Mode(enum.Enum):
    FAST = "fast"


class _IntMode(enum.IntEnum):
    ONE = 1


class _StrMode(str, enum.Enum):
    NAME = "name"


class _Carrier:
    def __init__(self, tables):
        self.tables = tables


class _Model(torch.nn.Module):
    def __init__(self, tables):
        super().__init__()
        self.layer = _Carrier(tables)


class TestPathKeyEncoding(unittest.TestCase):
    def test_roundtrip_restores_a_key_that_addresses_the_live_slot(self):
        keys = [
            "text",
            "a.b",
            7,
            2.5,
            None,
            True,
            False,
            torch.float8_e8m0fnu,
            torch.float8_e4m3fn,
            torch.bfloat16,
            _Mode.FAST,
            _IntMode.ONE,
            _StrMode.NAME,
            (1, "x"),
            (torch.float16, _Mode.FAST),
        ]
        for key in keys:
            with self.subTest(key=repr(key)):
                decoded = decode_path_key(json.loads(json.dumps(encode_path_key(key))))
                # Equal primitives would miss an Enum-keyed slot: Enum hashes by name.
                self.assertIs(type(decoded), type(key))
                self.assertEqual({key: "slot"}[decoded], "slot")

    def test_keys_without_a_stable_reconstruction_are_rejected(self):
        class Flag(enum.Flag):
            A = 1
            B = 2

        for key in [object(), Flag.A | Flag.B, (1, object())]:
            with self.subTest(key=repr(key)):
                self.assertIs(encode_path_key(key), KEY_UNENCODABLE)

    def test_unknown_tags_fail_loud_on_restore(self):
        for encoded in [{"dtype": "torch.float8_e4m3fnu"}, {"enum": ["no.such.module", "X"]}, {"unknown": 1}]:
            with self.subTest(encoded=encoded), self.assertRaises(ValueError):
                decode_path_key(encoded)

    def test_walker_keeps_chains_json_in_snapshot_mode_only(self):
        opaque = object()
        tables = {
            torch.float16: torch.randn(2),
            _IntMode.ONE: torch.randn(2),
            (1, "x"): torch.randn(2),
            None: torch.randn(2),  # legal JSON key, must not read as "unencodable"
            opaque: torch.randn(2),
        }

        # Snapshot mode: exotic keys are encoded, the unencodable slot is skipped and reported.
        defs: dict = {}
        skipped: list = []
        records = list(
            iter_module_weight_states(
                _Model(tables),
                deep_scan_all_objects=True,
                container_defs=defs,
                on_unserializable_key=lambda prefix, key: skipped.append((prefix, key)),
            )
        )
        json.dumps(defs)
        for rec in records:
            json.dumps(rec.path)
        slots = {decode_path_key(rec.path[-1]["k"]): rec.tensor for rec in records}
        self.assertEqual(set(slots), {torch.float16, _IntMode.ONE, (1, "x"), None})
        for key, tensor in slots.items():
            self.assertIs(tensor, tables[key])
        self.assertEqual(skipped, [("layer.tables", opaque)])

        # netloader mode (no container_defs): live keys travel as-is, nothing is dropped.
        live = [rec.path[-1]["k"] for rec in iter_module_weight_states(_Model(tables), deep_scan_all_objects=True)]
        self.assertEqual(set(live), set(tables))


if __name__ == "__main__":
    unittest.main()
