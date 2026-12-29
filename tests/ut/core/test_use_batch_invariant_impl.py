# SPDX-License-Identifier: Apache-2.0
"""Worker binding and disabled-path regression checks."""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from vllm_ascend import batch_invariant as bi


def test_disabled_preserves_model_objects_and_skips_install(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", False)
    for name in ("install_batch_invariant_bindings", "enable_batch_invariant_mode"):
        monkeypatch.setattr(bi, name, Mock(side_effect=AssertionError(name)))
    bi.init_batch_invariance()


def test_standalone_then_worker_discovers_late_providers_once(monkeypatch):
    from vllm import config

    from vllm_ascend.ops import batch_invariant as providers

    owner, first, late = (ModuleType(name) for name in ("consumer", "early_provider", "late_provider"))
    for module in (owner, first, late):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    owner.route = owner.core = abs
    wrap = Mock(return_value=lambda x, /: -x)
    first.route = bi.BatchInvariantReplacement("consumer", "route", wrap, factory=True)
    late.core = bi.BatchInvariantReplacement("consumer", "core", lambda x, /: x + 1)
    available = [first.__name__]
    registry = bi.BatchInvariantBindings()
    monkeypatch.setattr(bi, "_worker_bindings", lambda: registry)
    monkeypatch.setattr(providers, "worker_providers", lambda: (available, {}))
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(bi, "HAS_TRITON", True)
    monkeypatch.setattr(bi, "override_envs_for_invariance", Mock())
    monkeypatch.setattr(bi, "enable_batch_invariant_mode", Mock())
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: None)
    bi.init_batch_invariance()
    bi.enable_batch_invariant_mode.assert_called_once_with()
    assert owner.route is owner.core is abs

    monkeypatch.setattr(config, "get_current_vllm_config_or_none", object)
    bi.init_batch_invariance()
    assert owner.route is wrap.return_value and owner.core is abs
    available.append(late.__name__)
    bi.init_batch_invariance()
    assert owner.core(1) == 2
    wrap.assert_called_once_with(abs)


@pytest.mark.parametrize("preloaded", [True, False])
def test_decoder_conflict_rolls_back_only_its_group_and_allows_retry(monkeypatch, preloaded):
    package, decoder = ModuleType("exports"), ModuleType("exports.decoder")
    shared, late = ModuleType("shared_provider"), ModuleType("decoder_provider")
    for module in (package, shared, late):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def load(name):
        monkeypatch.setitem(sys.modules, decoder.__name__, decoder)
        return vars(decoder)[name]

    package.__getattr__ = load
    package.route = abs
    decoder.layer = object
    decoder.run = len
    shared.route = bi.BatchInvariantReplacement("exports", "route", lambda x, /: x)
    late.run = bi.BatchInvariantReplacement("exports.decoder", "run", lambda x, /: -x, expected="builtins:abs")
    bindings = bi.BatchInvariantBindings()

    def start():
        bindings.install_providers([shared.__name__], {decoder.__name__: (late.__name__,)})

    if preloaded:
        load("layer")
        with pytest.raises(RuntimeError, match="Conflicting"):
            start()
        assert package.route is abs and package.__getattr__ is load
    else:
        start()
        assert decoder.__name__ not in sys.modules
        with pytest.raises(RuntimeError, match="Conflicting"):
            package.__getattr__("layer")
        assert package.route is shared.route.impl
    assert decoder.run is len
    decoder.run = abs
    if preloaded:
        start()
    assert package.layer is object and decoder.run is late.run.impl
    start()
    assert package.route is shared.route.impl


def test_method_keeps_original_and_rejects_second_install(monkeypatch):
    class Residual:
        def combine(self, x, *, scale=1):
            return scale * x

    original = Residual.combine
    monkeypatch.setitem(sys.modules[__name__].__dict__, "Residual", Residual)

    @bi.use_batch_invariant_impl(f"{__name__}:Residual", "combine", factory=True)
    def build(native):
        def combine(self, x, *, scale=1):
            return native(self, x, scale=scale) + 1

        return combine

    group = bi.BatchInvariantBindings()
    declaration = build.__batch_invariant_binding__
    assert Residual.combine is original
    with pytest.raises(ValueError, match="Duplicate"):
        group.install(declaration, declaration)
    group.install(declaration)
    group.verify()
    assert Residual().combine(3, scale=2) == 7
    with pytest.raises(ValueError, match="Duplicate"):
        group.install(declaration)
    Residual.combine = original
    with pytest.raises(RuntimeError, match="replaced"):
        group.verify()


def test_validate_every_member_before_publish(monkeypatch):
    owner = ModuleType("example")
    monkeypatch.setitem(sys.modules, owner.__name__, owner)
    original = owner.first = owner.second = lambda x: x
    first = bi.BatchInvariantReplacement("example", "first", lambda x, *, width=32: x + width)
    group = bi.BatchInvariantBindings()
    with pytest.raises(TypeError, match="signature"):
        group.install(first, bi.BatchInvariantReplacement("example", "second", lambda self, x: x))
    assert owner.first is owner.second is original

    def change_target(native):
        owner.second = lambda x: 5
        return native

    with pytest.raises(RuntimeError, match="Conflicting"):
        group.install(first, bi.BatchInvariantReplacement("example", "second", change_target, factory=True))
    assert owner.first is original
    assert owner.second(0) == 5


@pytest.mark.parametrize("failure", ["publish failed", "replaced"])
def test_rollback_restores_identity_on_failed_assignment(monkeypatch, failure):
    class Module(ModuleType):
        def __setattr__(self, name, value):
            if name == "second" and hasattr(self, name) and self.reject:
                if failure == "replaced":
                    return
                raise RuntimeError("publish failed")
            super().__setattr__(name, value)

    owner = Module("example")
    original = owner.first = owner.second = abs
    monkeypatch.setitem(sys.modules, owner.__name__, owner)
    declarations = [bi.BatchInvariantReplacement("example", key, lambda x, /: -x) for key in ("first", "second")]
    group = bi.BatchInvariantBindings()
    owner.reject = True
    with pytest.raises(RuntimeError, match=failure):
        group.install(*declarations)
    assert owner.first is owner.second is original
    owner.reject = False
    group.install(*declarations)
    assert owner.first(1) == owner.second(1) == -1


def test_dispatch_table_rejects_incompatible_entry_before_publication(monkeypatch):
    owner = ModuleType("consumer")
    original = owner.policies = {"first": abs, "second": pow}
    monkeypatch.setitem(sys.modules, owner.__name__, owner)
    decl = bi.BatchInvariantReplacement("consumer", "policies", lambda selector: abs, factory=True)
    with pytest.raises(TypeError, match="signature.*second"):
        bi.BatchInvariantBindings().install(decl)
    assert owner.policies is original
    assert original == {"first": abs, "second": pow}


def test_only_explicit_residual_contract_allows_parent(monkeypatch):
    class Upstream:
        pass

    class TextGR(Upstream):
        pass

    owner = ModuleType("example")
    owner.layer = TextGR
    monkeypatch.setitem(sys.modules, owner.__name__, owner)
    group = bi.BatchInvariantBindings()
    with pytest.raises(TypeError, match="subclass"):
        group.install(bi.BatchInvariantReplacement("example", "layer", Upstream))
    group.install(bi.BatchInvariantReplacement("example", "layer", Upstream, contract=Upstream))
    assert owner.layer is Upstream


def test_declaration_preserves_identity_and_collection_does_not_execute_direct_targets(monkeypatch):
    owner = ModuleType("consumer")
    monkeypatch.setitem(sys.modules, "consumer", owner)

    class Native:
        pass

    owner.layer = Native
    owner.run = lambda x: x

    @bi.use_batch_invariant_impl("consumer", "layer")
    class Layer(Native):
        def __init__(self):
            raise AssertionError("constructed while collecting")

    def run(x):
        return x + 2

    declared = bi.use_batch_invariant_impl("consumer", "run")(run)
    assert declared is run
    assert owner.layer is Native and owner.run(3) == 3
    bi.BatchInvariantBindings().install(declared.__batch_invariant_binding__, Layer.__batch_invariant_binding__)
    assert owner.layer is Layer and owner.run is run
    assert owner.run(3) == 5


def test_collect_only_declarations_owned_by_provider(monkeypatch):
    provider = ModuleType("example_provider")
    monkeypatch.setitem(sys.modules, provider.__name__, provider)

    @bi.use_batch_invariant_impl("missing_consumer", "layer")
    class Layer:
        pass

    class Child(Layer):
        pass

    Layer.__module__ = Child.__module__ = provider.__name__
    provider.Layer, provider.Child = Layer, Child
    provider.imported = bi.install_batch_invariant_bindings
    declarations = list(bi._declarations([provider.__name__]))
    assert declarations == [Layer.__batch_invariant_binding__]
    with pytest.raises(ValueError, match="Duplicate"):
        bi.use_batch_invariant_impl("other", "attribute")(Layer)
    with pytest.raises(ModuleNotFoundError):
        bi.BatchInvariantBindings().install(*declarations)


def test_unknown_required_method_fails_and_optional_method_is_not_created(monkeypatch):
    owner = ModuleType("consumer")
    monkeypatch.setitem(sys.modules, "consumer", owner)
    with pytest.raises(AttributeError, match="Missing"):
        bi.BatchInvariantBindings().install(bi.BatchInvariantReplacement("consumer", "run", abs))
    bi.BatchInvariantBindings().install(bi.BatchInvariantReplacement("consumer", "run", abs, optional=True))
    assert "run" not in vars(owner)


def test_aliases_share_one_factory_result_and_call_the_saved_original(monkeypatch):
    owners = (ModuleType("context"), ModuleType("runner"), ModuleType("sentinel"))
    original = abs
    for owner in owners:
        owner.route = original
    for owner in owners:
        monkeypatch.setitem(sys.modules, owner.__name__, owner)
    calls = []

    @bi.use_batch_invariant_impl(("context", "runner", "sentinel"), "route", factory=True)
    def make_route(native):
        calls.append(native)
        return lambda x, /: native(x) + 1

    assert all(owner.route is original for owner in owners)
    bi.BatchInvariantBindings().install(make_route.__batch_invariant_binding__)
    assert all(owner.route is owners[0].route for owner in owners)
    assert owners[-1].route(-3) == 4
    assert calls == [original]


@pytest.mark.parametrize("conflict", ["changed", "different", "duplicate", "missing"])
def test_reject_bad_aliases_before_factory_execution(monkeypatch, conflict):
    context, runner = ModuleType("context"), ModuleType("runner")
    for owner in (context, runner):
        monkeypatch.setitem(sys.modules, owner.__name__, owner)
    context.route = runner.route = abs
    if conflict == "different":
        runner.route = len
    elif conflict == "missing":
        del runner.route
    paths = ("context", "runner") if conflict != "duplicate" else ("context", "context")
    expected = "builtins:len" if conflict == "changed" else None
    first = bi.BatchInvariantReplacement("context", "first", Mock(side_effect=AssertionError), factory=True)
    context.first = abs
    second = bi.BatchInvariantReplacement(paths, "route", abs, expected=expected, optional=True)
    with pytest.raises((ValueError, RuntimeError, AttributeError), match="Duplicate|Conflicting|Missing"):
        bi.BatchInvariantBindings().install(first, second)
    assert context.route is abs
