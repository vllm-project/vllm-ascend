# SPDX-License-Identifier: Apache-2.0
"""Worker binding and disabled-path regression checks."""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from vllm_ascend import batch_invariant as bi


def test_disabled_preserves_model_objects_and_skips_install(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", False)
    for name in ("_install_interface_bindings", "enable_batch_invariant_mode"):
        monkeypatch.setattr(bi, name, Mock(side_effect=AssertionError(name)))
    bi.init_batch_invariance()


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

    group = bi.BatchInvariantBindings.collect(build.__batch_invariant_binding__)
    assert Residual.combine is original
    with pytest.raises(ValueError, match="Duplicate"):
        bi.BatchInvariantBindings.collect(*[build.__batch_invariant_binding__] * 2)
    group.install()
    group.verify()
    assert Residual().combine(3, scale=2) == 7
    with pytest.raises(RuntimeError, match="Conflicting"):
        group.install()
    Residual.combine = original
    with pytest.raises(RuntimeError, match="replaced"):
        group.verify()


def test_validate_every_member_before_publish():
    owner = ModuleType("example")
    owner.first = owner.second = lambda x: x
    expected = {(owner, "first"): owner.first, (owner, "second"): owner.second}
    group = bi.BatchInvariantBindings(expected)
    group.bind(owner, "first", lambda x, *, width=32: x + width)
    with pytest.raises(TypeError, match="signature"):
        group.bind(owner, "second", lambda self, x: x)
    with pytest.raises(ValueError, match="Missing"):
        group.install()
    assert owner.first is owner.second
    group.bind(owner, "second", lambda x: x)
    owner.second = lambda x: 5
    with pytest.raises(RuntimeError, match="Conflicting"):
        group.install()
    assert owner.first is expected[owner, "first"]


def test_rollback_restores_identity_on_failed_assignment():
    class Module(ModuleType):
        def __setattr__(self, name, value):
            if name == "second" and hasattr(self, name):
                raise RuntimeError("publish failed")
            super().__setattr__(name, value)

    owner = Module("example")
    original = owner.first = owner.second = abs
    group = bi.BatchInvariantBindings({(owner, key): original for key in ("first", "second")})
    for key in ("first", "second"):
        group.bind(owner, key, lambda x, /: -x)
    with pytest.raises(RuntimeError, match="publish failed"):
        group.install()
    assert owner.first is owner.second is original


def test_dispatch_table_rejects_incompatible_entry_before_publication():
    owner = ModuleType("consumer")
    original = owner.policies = {"first": abs, "second": pow}
    group = bi.BatchInvariantBindings({(owner, "policies"): original})
    with pytest.raises(TypeError, match="signature.*second"):
        group.bind(owner, "policies", lambda selector: abs, factory=True)
    assert owner.policies is original
    assert original == {"first": abs, "second": pow}


def test_only_explicit_residual_contract_allows_parent():
    class Upstream:
        pass

    class TextGR(Upstream):
        pass

    owner = ModuleType("example")
    owner.layer = TextGR
    expected = {(owner, "layer"): TextGR}
    with pytest.raises(TypeError, match="subclass"):
        bi.BatchInvariantBindings(expected).bind(owner, "layer", Upstream)
    group = bi.BatchInvariantBindings(expected, class_contracts={(owner, "layer"): Upstream})
    group.bind(owner, "layer", Upstream)
    group.install()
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
    group = bi.BatchInvariantBindings.collect(declared.__batch_invariant_binding__, Layer.__batch_invariant_binding__)
    assert owner.layer is Native and owner.run(3) == 3
    group.install()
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
    provider.imported = bi.install_worker_bindings
    declarations = list(bi._declarations([provider.__name__]))
    assert declarations == [Layer.__batch_invariant_binding__]
    with pytest.raises(ValueError, match="Duplicate"):
        bi.use_batch_invariant_impl("other", "attribute")(Layer)
    with pytest.raises(ModuleNotFoundError):
        bi.BatchInvariantBindings.collect(*declarations)


def test_unknown_required_method_fails_and_optional_method_is_not_created(monkeypatch):
    owner = ModuleType("consumer")
    monkeypatch.setitem(sys.modules, "consumer", owner)
    with pytest.raises(AttributeError, match="Missing"):
        bi.BatchInvariantBindings.collect(bi.BatchInvariantReplacement("consumer", "run", abs))
    group = bi.BatchInvariantBindings.collect(bi.BatchInvariantReplacement("consumer", "run", abs, optional=True))
    group.install()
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

    group = bi.BatchInvariantBindings.collect(make_route.__batch_invariant_binding__)
    assert calls == [original]
    assert all(owner.route is original for owner in owners)
    group.install()
    assert all(owner.route is owners[0].route for owner in owners)
    assert owners[-1].route(-3) == 4
    assert calls == [original]


@pytest.mark.parametrize("conflict", ["changed", "different", "duplicate"])
def test_reject_bad_aliases_before_factory_execution(conflict):
    context, runner = ModuleType("context"), ModuleType("runner")
    context.route = runner.route = abs
    if conflict == "different":
        runner.route = len
    expected = {(m, "route"): m.route for m in (context, runner)}
    if conflict == "changed":
        runner.route = len
    owners = (context, runner) if conflict != "duplicate" else (context, context)

    def make_route(original):
        raise AssertionError("factory ran on invalid aliases")

    group = bi.BatchInvariantBindings(expected)
    with pytest.raises((ValueError, RuntimeError), match="duplicate|Conflicting"):
        group.bind(owners, "route", make_route, factory=True)
    assert context.route is abs
