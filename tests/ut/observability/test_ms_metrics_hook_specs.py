# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static contract tests for MS Service Metric hook points.

The yaml configs under ``vllm_ascend/observability/ms_metrics/config`` bind a
``symbol`` (the wrapped function) to a ``handler`` (the hook). The framework logs
a successful install even when a refactor renamed the symbol or changed its
parameters, and then drops every sample. These tests re-check that contract from
source with AST parsing (no runtime imports):

- every entry is well-formed and its ``symbol`` resolves in the ``vllm_ascend`` tree;
- Ascend-owned handlers keep the runtime signature ``(original_func, obj, *args,
  **kwargs)``, and their positional and ``kwargs`` reads match the symbol;
- no symbol sits on a ``@support_torch_compile`` capture path: Dynamo compiles
  the wrapped forward's call graph, so a hook wrapper there is dropped by the
  compiled artifact and its logging breaks graph capture -- the failure that
  forced the ``parallel:sp_padding_ratio`` removal in PR #25038.

Failures are aggregated per test so one run reports every broken point. The
yaml-shape rules (owned namespace, handler prefixes, no ``metrics`` block on a
custom handler) belong to ``test_ms_metrics_provider.py``.
"""

import ast
import functools
import importlib.util
import logging
import sys
from pathlib import Path

import yaml

_LOGGER = logging.getLogger(__name__)

_REPOSITORY_ROOT = Path(__file__).parents[3]
_CONFIG_DIR = _REPOSITORY_ROOT / "vllm_ascend" / "observability" / "ms_metrics" / "config"
_HANDLERS_PACKAGE = "vllm_ascend.observability.ms_metrics.handlers"
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _load_hook_entries():
    """Parse every config yaml into validated hook-entry dicts."""
    entries = []
    for config_path in sorted(_CONFIG_DIR.glob("*.yaml")):
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert isinstance(data, list), f"{config_path.name}: expected a list of entries"
        for raw in data:
            assert isinstance(raw, dict) and {"symbol", "handler"} <= set(raw), (
                f"{config_path.name}: entry must declare 'symbol' and 'handler', got {raw!r}"
            )
            symbol_module, _, symbol_attr = raw["symbol"].partition(":")
            handler_module, _, handler_attr = raw["handler"].partition(":")
            assert symbol_module and symbol_attr, (
                f"{config_path.name}: symbol must be '<module>:<attr.path>', got {raw['symbol']!r}"
            )
            assert handler_module and handler_attr, (
                f"{config_path.name}: handler must be '<module>:<attr.path>', got {raw['handler']!r}"
            )
            entries.append(
                {
                    "file": config_path.name,
                    "symbol": raw["symbol"],
                    "symbol_module": symbol_module,
                    "symbol_attr": symbol_attr,
                    "handler": raw["handler"],
                    "handler_module": handler_module,
                    "handler_attr": handler_attr,
                }
            )
    return entries


def _module_file(module_name):
    """Map ``vllm_ascend...`` module name to its source file in this repo."""
    parts = module_name.split(".")
    assert parts[0] == "vllm_ascend", f"only vllm_ascend modules can be checked statically, got {module_name}"
    candidate = _REPOSITORY_ROOT.joinpath(*parts)
    py_file = candidate.parent / f"{candidate.name}.py"
    return py_file if py_file.is_file() else candidate / "__init__.py"


def _module_name_of(py_file):
    """Reverse of ``_module_file``: dotted module name for a repo source file."""
    parts = list(py_file.relative_to(_REPOSITORY_ROOT).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@functools.cache
def _tree(py_file):
    return ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))


def _child(node, name):
    """The top-level function or class ``name`` of ``node``, or ``None``."""
    return next((c for c in node.body if isinstance(c, (*_FUNCTIONS, ast.ClassDef)) and c.name == name), None)


def _handler_node(name):
    """``name`` in any handlers feature module, mirroring the package's PEP 562 lazy lookup."""
    feature_dir = _module_file(_HANDLERS_PACKAGE).parent
    for py_file in sorted(feature_dir.glob("*.py")):
        if py_file.name != "__init__.py" and py_file.stem != "common":  # common holds helpers, not handlers
            node = _child(_tree(py_file), name)
            if node is not None:
                return node
    return None


def _ast_resolve(module_name, attr_path):
    """Return the ast node for ``module:attr.path``, parsed from source."""
    py_file = _module_file(module_name)
    assert py_file.is_file(), f"source file not found for module {module_name}: {py_file}"
    node = _tree(py_file)
    for part in attr_path.split("."):
        node = _child(node, part)
        if node is None and (module_name != _HANDLERS_PACKAGE or (node := _handler_node(part)) is None):
            raise AssertionError(f"'{part}' not found in {module_name}:{attr_path}")
    return node


def _params(function_node):
    assert isinstance(function_node, _FUNCTIONS), f"{getattr(function_node, 'name', function_node)} is not a function"
    args = function_node.args
    return {
        "positional": [a.arg for a in (*args.posonlyargs, *args.args)],
        "var_positional": args.vararg.arg if args.vararg else None,
        "kwonly": [a.arg for a in args.kwonlyargs],
        "var_keyword": args.kwarg.arg if args.kwarg else None,
    }


def _named_kwargs_reads(function_node, kwargs_name):
    """Collect ``kwargs.get("x")`` / ``kwargs["x"]`` literal reads in a handler."""
    names = set()
    for node in ast.walk(function_node):
        match node:
            case (
                ast.Call(func=ast.Attribute(value=ast.Name(id=kw), attr="get"), args=[ast.Constant(value=key), *_])
                | ast.Subscript(value=ast.Name(id=kw), slice=ast.Constant(value=key))
            ) if kw == kwargs_name and isinstance(key, str):
                names.add(key)
    return names


def _resolve_and_fail_collected(items, resolver, description):
    """Run ``resolver`` on all items and report every failure in one assert."""
    failures = []
    for item in items:
        try:
            resolver(item)
        except AssertionError as exc:
            failures.append(f"  {item['file']}: {exc}")
    assert not failures, f"{description} broken ({len(failures)}):\n" + "\n".join(failures)


def _ascend_hook_entries():
    return [e for e in _load_hook_entries() if e["handler_module"].startswith("vllm_ascend.")]


def test_hook_entries_are_wellformed():
    entries = _load_hook_entries()
    assert entries, f"no hook entries found under {_CONFIG_DIR}"
    seen = set()
    for entry in entries:
        key = (entry["symbol"], entry["handler"])
        assert key not in seen, f"{entry['file']}: duplicate symbol/handler binding {key}"
        seen.add(key)


def test_symbols_resolve():
    def _check(entry):
        _ast_resolve(entry["symbol_module"], entry["symbol_attr"])

    _resolve_and_fail_collected(_load_hook_entries(), _check, "hook symbols")


def test_ascend_handlers_resolve():
    def _check(entry):
        _ast_resolve(entry["handler_module"], entry["handler_attr"])

    _resolve_and_fail_collected(_ascend_hook_entries(), _check, "Ascend-owned hook handlers")


def test_ascend_handlers_follow_runtime_convention():
    """Ascend-owned handlers take ``(original_func, obj, *args, **kwargs)``.

    The star parameters are what keep a hook mounted when the wrapped function
    gains arguments upstream.
    """
    problems = []
    for entry in _ascend_hook_entries():
        params = _params(_ast_resolve(entry["handler_module"], entry["handler_attr"]))
        first = params["positional"][0] if params["positional"] else "None"
        if first != "original_func":
            problems.append(
                f"  {entry['file']}: handler {entry['handler']} first positional parameter must be "
                f"'original_func', got '{first}'"
            )
        if not params["var_positional"] or not params["var_keyword"]:
            problems.append(
                f"  {entry['file']}: handler {entry['handler']} must accept *args and **kwargs, got "
                f"*{params['var_positional']} and **{params['var_keyword']}"
            )
    assert not problems, "Ascend hook handlers violate the runtime convention:\n" + "\n".join(problems)


def test_handler_signature_matches_symbol():
    """What a handler binds must exist in the wrapped signature: the positionals
    beyond ``original_func`` (``self`` is the first business argument) and every
    ``kwargs`` key it reads. Otherwise the hook TypeErrors on each call, or
    silently reads the fallback forever once the symbol renames that parameter."""
    problems = []
    for entry in _ascend_hook_entries():
        where = f"  {entry['file']}: handler {entry['handler']}"
        handler_node = _ast_resolve(entry["handler_module"], entry["handler_attr"])
        handler = _params(handler_node)
        symbol = _params(_ast_resolve(entry["symbol_module"], entry["symbol_attr"]))
        if symbol["var_positional"] is None and len(handler["positional"]) - 1 > len(symbol["positional"]):
            problems.append(
                f"{where} binds more positional arguments than {entry['symbol']} has: {symbol['positional']}"
            )
        if handler["var_keyword"] and not symbol["var_keyword"]:
            provided = set(symbol["positional"]) | set(symbol["kwonly"])
            problems += [
                f"{where} reads kwargs['{name}'] but {entry['symbol']} has no '{name}' parameter"
                for name in sorted(_named_kwargs_reads(handler_node, handler["var_keyword"]) - provided)
            ]
    assert not problems, "handler/symbol signature mismatch:\n" + "\n".join(problems)


_COMPILE_DECORATOR = "support_torch_compile"
_MODELS_DIR = _REPOSITORY_ROOT / "vllm_ascend" / "models"


def _is_compile_decorator(node):
    """Match ``@support_torch_compile`` and ``@support_torch_compile(...)``."""
    func = node.func if isinstance(node, ast.Call) else node
    return getattr(func, "attr", getattr(func, "id", None)) == _COMPILE_DECORATOR


@functools.cache
def _imports(py_file):
    """Map a module's import-introduced local names to ``(module, attr | None)``.

    ``from m import name [as alias]`` maps to ``(m, name)``; ``import x [as y]``
    binds the first segment only, i.e. ``(x, None)``, so only single-level
    ``x.attr`` calls are followed. Relative imports resolve against the containing
    package.
    """
    package = ".".join(py_file.parent.relative_to(_REPOSITORY_ROOT).parts)
    imports: dict[str, tuple[str, str | None]] = {}
    for stmt in _tree(py_file).body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                imports[alias.asname or alias.name.split(".")[0]] = (alias.name.split(".")[0], None)
        elif isinstance(stmt, ast.ImportFrom):
            module = importlib.util.resolve_name("." * stmt.level + (stmt.module or ""), package)
            for alias in stmt.names:
                imports[alias.asname or alias.name] = (module, alias.name)
    return imports


def _resolve_callee(call, py_file):
    """Best-effort ``(module, attr)`` of a call, or ``None``.

    Follows ``name(...)``, ``alias.name(...)`` and ``self.name(...)``. Builtins,
    chained attributes and dynamic dispatch are left unexplored.
    """
    tree, imports = _tree(py_file), _imports(py_file)
    func = call.func
    if isinstance(func, ast.Name):
        if _child(tree, func.id) is not None:
            return _module_name_of(py_file), func.id
        target = imports.get(func.id)
        return target if target and target[1] is not None else None
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        target = imports.get(func.value.id)
        if target and target[1] is None:
            return target[0], func.attr
        if func.value.id == "self":
            # Qualified so _ast_resolve descends into the class; the first class defining the method wins.
            owner = next((c for c in tree.body if isinstance(c, ast.ClassDef) and _child(c, func.attr)), None)
            if owner is not None:
                return _module_name_of(py_file), f"{owner.name}.{func.attr}"
    return None


def _node_key(py_file, node):
    """Stable identity for an ast node across independent parses."""
    return (str(py_file), node.lineno, node.name)


def _compiled_forward_starts():
    """``(method, py_file)`` for every method of a ``@support_torch_compile`` model class.

    The decorator compiles ``forward`` and Dynamo inlines what it calls. Starting
    from every method of the class over-approximates that set, which can only flag
    more hook points.
    """
    starts = []
    for py_file in sorted(_MODELS_DIR.rglob("*.py")):
        if py_file.name != "__init__.py":
            starts += [
                (method, py_file)
                for cls in _tree(py_file).body
                if isinstance(cls, ast.ClassDef) and any(_is_compile_decorator(d) for d in cls.decorator_list)
                for method in cls.body
                if isinstance(method, _FUNCTIONS)
            ]
    return starts


@functools.cache
def _compile_capture_closure():
    """``_node_key`` of every vllm_ascend function reachable from a compiled model method.

    The walk only follows calls between ``vllm_ascend`` modules, so a forward
    inherited from an upstream vllm base class is invisible: such new hook points
    need review by hand.
    """
    closure = set()
    queue = _compiled_forward_starts()
    while queue:
        func, py_file = queue.pop()
        if _node_key(py_file, func) not in closure:
            closure.add(_node_key(py_file, func))
            for call in (n for n in ast.walk(func) if isinstance(n, ast.Call)):
                target = _resolve_callee(call, py_file)
                if target is None or not (target[0] == "vllm_ascend" or target[0].startswith("vllm_ascend.")):
                    continue
                try:
                    callee = _ast_resolve(*target)
                except AssertionError:
                    # Best-effort walk; logged so a resolution bug cannot silently shrink the closure.
                    _LOGGER.debug("capture walk skipped %s:%s", *target)
                    continue
                if isinstance(callee, _FUNCTIONS):
                    queue.append((callee, _module_file(target[0])))
    return closure


def test_symbols_not_under_torch_compile_capture():
    """No configured hook point may be reachable from a compiled model method."""
    capture = _compile_capture_closure()
    assert capture, "compiled-forward call closure came out empty; the scan is broken"
    offending = [
        f"  {e['file']}: {e['symbol']}"
        for e in _load_hook_entries()
        if _node_key(_module_file(e["symbol_module"]), _ast_resolve(e["symbol_module"], e["symbol_attr"])) in capture
    ]
    assert not offending, (
        "hook symbols inside torch.compile capture paths. Dynamo drops the hook wrapper from the compiled "
        "artifact and its logging breaks graph capture (PR #25038); mount the metric outside the compile "
        "range:\n" + "\n".join(offending) + "\nNote: the walk only follows calls between vllm_ascend modules, "
        "so a symbol reached through a forward inherited from an upstream vllm base class is not visited; "
        "review such new points by hand."
    )


def test_compile_capture_catches_removed_sp_padding_point():
    """Regression anchor: compiled forwards call ``sp_padding_mask``, which is why
    PR #25038 unhooked it. If it drops out of the closure, the walk regressed and
    real violations would pass silently again."""
    module_name = "vllm_ascend.models.common.ops.sequence_parallel"
    symbol = _ast_resolve(module_name, "sp_padding_mask")
    assert _node_key(_module_file(module_name), symbol) in _compile_capture_closure(), (
        "sp_padding_mask is no longer detected as a torch.compile capture-path function; "
        "the call-graph walk in this module regressed"
    )


def test_compile_capture_follows_self_calls_into_base_classes(tmp_path, monkeypatch):
    """A method reached only through ``self.`` from a compiled forward must be walked.

    ``_ast_resolve`` looks a name up at module level, so resolving ``self.x()`` to
    the bare method name drops the edge and a hook mounted behind it goes unchecked.
    """
    models_dir = tmp_path / "vllm_ascend" / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "fake_model.py").write_text(
        "class FakeBase:\n"
        "    def base_method(self, x):\n"
        "        return hooked_symbol(x)\n"
        "\n"
        "\n"
        "@support_torch_compile\n"
        "class FakeModel(FakeBase):\n"
        "    def forward(self, x):\n"
        "        return self.base_method(x)\n"
        "\n"
        "\n"
        "def hooked_symbol(x):\n"
        "    return x\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(sys.modules[__name__], "_REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(sys.modules[__name__], "_MODELS_DIR", models_dir)
    _compile_capture_closure.cache_clear()
    try:
        closure = _compile_capture_closure()
    finally:
        _compile_capture_closure.cache_clear()

    assert any(key[2] == "hooked_symbol" for key in closure), (
        "hooked_symbol is reachable from the compiled forward through self.base_method(), "
        "so it belongs to the capture closure; the self.name() edge is being dropped again"
    )
