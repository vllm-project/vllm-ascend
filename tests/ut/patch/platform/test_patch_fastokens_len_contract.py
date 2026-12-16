# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[4]
_PATCH = _ROOT / "vllm_ascend/patch/platform/patch_fastokens_len_contract.py"


@pytest.fixture
def patch_module():
    """Load the patch module (which installs the patched __len__) and restore
    the original TokenizersBackend.__len__ afterwards, so the global patch
    never leaks into other tests."""
    from transformers import TokenizersBackend

    original = TokenizersBackend.__len__
    spec = importlib.util.spec_from_file_location(
        "patch_fastokens_len_contract_under_test", _PATCH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    TokenizersBackend.__len__ = original
    module._reachable_cache.clear()


class _ToyBackend:
    """base vocab 0..9; added ids 10, 11 reachable and 12 unreachable
    (id_to_token() == None), mirroring the fastokens shim exposure."""

    def get_vocab_size(self, with_added_tokens=True):
        return 13 if with_added_tokens else 10

    def id_to_token(self, token_id):
        if token_id >= 10:
            return None if token_id == 12 else f"added{token_id}"
        return f"base{token_id}"

    def decode(self, ids, skip_special_tokens=False):
        return ""


def _make_shim(backend, base, reported):
    """A stand-in for the fastokens Rust shim: capacity semantics with
    unreachable trailing ids. type(...).__module__ must start with
    'fastokens' for the patched __len__ to recognize it."""

    class ShimTokenizer:
        def __init__(self, inner):
            self._inner = inner
            self.probes = 0

        def get_vocab_size(self, with_added_tokens=True):
            return reported if with_added_tokens else base

        def id_to_token(self, token_id):
            self.probes += 1
            if token_id >= self._inner.get_vocab_size(with_added_tokens=True):
                return None
            return self._inner.id_to_token(token_id)

    cls = type("ShimTokenizer", (ShimTokenizer,), {"__module__": "fastokens._native"})
    return cls(backend)


def _patched_len(patch_module, shim):
    return patch_module._fastokens_len(SimpleNamespace(_tokenizer=shim))


def test_len_contract_counts_only_reachable_ids(patch_module):
    """base=10, added ids 10 and 11 reachable, 12 unreachable: the shim
    reports 13, the restored contract reports base + reachable = 12."""
    shim = _make_shim(_ToyBackend(), base=10, reported=13)
    assert _patched_len(patch_module, shim) == 12


def test_reported_not_above_base_returns_reported(patch_module):
    shim = _make_shim(_ToyBackend(), base=10, reported=10)
    assert _patched_len(patch_module, shim) == 10


def test_native_backend_passthrough(patch_module, monkeypatch):
    class NativeBackend:
        __module__ = "tokenizers.tokenizer"

    calls = []
    monkeypatch.setattr(patch_module, "_orig_len", lambda self: calls.append(self) or "orig")
    native_self = SimpleNamespace(_tokenizer=NativeBackend())
    assert patch_module._fastokens_len(native_self) == "orig"
    assert calls == [native_self]


def test_missing_tokenizer_attribute_passthrough(patch_module, monkeypatch):
    monkeypatch.setattr(patch_module, "_orig_len", lambda self: "orig")
    assert patch_module._fastokens_len(SimpleNamespace()) == "orig"


def test_probe_cached_per_shape(patch_module):
    shim = _make_shim(_ToyBackend(), base=10, reported=13)
    patch_module._reachable_cache.clear()
    _patched_len(patch_module, shim)
    probes_after_first = shim.probes
    assert probes_after_first > 0
    _patched_len(patch_module, shim)
    assert shim.probes == probes_after_first


def test_apply_is_idempotent(patch_module):
    from transformers import TokenizersBackend

    first = TokenizersBackend.__len__
    patch_module.apply_fastokens_len_contract_patch()
    assert TokenizersBackend.__len__ is first
    assert getattr(TokenizersBackend.__len__, "_fastokens_len_contract", False)
