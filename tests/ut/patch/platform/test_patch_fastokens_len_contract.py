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
    spec = importlib.util.spec_from_file_location("patch_fastokens_len_contract_under_test", _PATCH)
    assert spec is not None and spec.loader is not None, f"cannot load {_PATCH}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    TokenizersBackend.__len__ = original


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


def _patched_len(shim):
    """Call the currently installed patched __len__ against a fake self."""
    from transformers import TokenizersBackend

    return TokenizersBackend.__len__(SimpleNamespace(_tokenizer=shim))


def test_len_contract_counts_only_reachable_ids(patch_module):
    """base=10, added ids 10 and 11 reachable, 12 unreachable: the shim
    reports 13, the restored contract reports base + reachable = 12."""
    shim = _make_shim(_ToyBackend(), base=10, reported=13)
    assert _patched_len(shim) == 12


def test_reported_not_above_base_returns_reported(patch_module):
    shim = _make_shim(_ToyBackend(), base=10, reported=10)
    assert _patched_len(shim) == 10


def test_native_backend_passthrough(patch_module):
    """A non-fastokens backend must reach the original transformers
    implementation, i.e. len() is its get_vocab_size(with_added_tokens=True)."""

    class NativeBackend:
        __module__ = "tokenizers.tokenizer"

        def get_vocab_size(self, with_added_tokens=True):
            return 777

    assert _patched_len(NativeBackend()) == 777


def test_shim_without_id_to_token_passthrough(patch_module):
    """A fastokens-module backend lacking id_to_token is not probed; the
    original implementation runs instead."""

    class BrokenShim:
        __module__ = "fastokens._native"

        def get_vocab_size(self, with_added_tokens=True):
            return 999

    assert _patched_len(BrokenShim()) == 999


def test_missing_tokenizer_attribute_hits_original(patch_module):
    """No ``_tokenizer`` attribute: the original implementation runs and
    raises, exactly as the unpatched transformers would."""
    from transformers import TokenizersBackend

    with pytest.raises(AttributeError):
        TokenizersBackend.__len__(SimpleNamespace())


def test_probe_cached_per_shape(patch_module):
    shim = _make_shim(_ToyBackend(), base=10, reported=13)
    _patched_len(shim)
    probes_after_first = shim.probes
    assert probes_after_first > 0
    _patched_len(shim)
    assert shim.probes == probes_after_first


def test_apply_is_idempotent(patch_module):
    from transformers import TokenizersBackend

    first = TokenizersBackend.__len__
    patch_module.apply_fastokens_len_contract_patch()
    assert TokenizersBackend.__len__ is first
    assert getattr(TokenizersBackend.__len__, "_fastokens_len_contract", False)
