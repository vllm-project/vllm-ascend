# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static contract tests for MS Service Metric hook points.

The yaml configs under ``vllm_ascend/observability/ms_metrics/config`` bind a
``symbol`` (the wrapped function) to a ``handler`` (the hook). These bindings
fail silently at runtime: when a refactor renames a function or changes its
parameters, the framework still logs a successful hook install but drops every
sample afterwards. These tests re-check the contract statically with AST
parsing (no runtime imports), so a breaking rename or signature change fails
UT instead of silently losing metrics.

``test_ms_metrics_provider.py`` already checks that symbols exist and that
custom entries carry no ``metrics`` block; this module adds the handler side
of the contract, which nothing else covers. Failures are aggregated per test
so one run reports every broken point instead of stopping at the first.

Checked per yaml entry:

1. ``symbol`` resolves: module file exists, class exists, method exists
   (aggregated mirror of the provider-suite symbol check).
2. Ascend-owned ``handler`` resolves through the same lazy feature-module
   lookup ``handlers/__init__.py`` performs at runtime. ``ms_service_metric``
   built-ins live in the external package and are skipped here.
3. Ascend-owned handlers keep the runtime convention
   ``(original_func, obj, *args, **kwargs)``. The star parameters are what
   keep a hook mounted when the wrapped function gains arguments.
4. Handler explicit positional parameters fit the wrapped function's
   positional parameters (the bound ``self`` is passed as the first business
   argument), so a parameter-count change fails here.
5. Every ``kwargs.get("name")`` / ``kwargs["name"]`` literal in a handler
   matches a parameter of the wrapped function (or the function takes
   ``**kwargs``), so a renamed keyword fails here instead of silently reading
   the default forever.
"""

import ast
from pathlib import Path

import yaml

_REPOSITORY_ROOT = Path(__file__).parents[3]
_CONFIG_DIR = _REPOSITORY_ROOT / "vllm_ascend" / "observability" / "ms_metrics" / "config"
_HANDLERS_PACKAGE = "vllm_ascend.observability.ms_metrics.handlers"
_ASCEND_HANDLER_PREFIX = "vllm_ascend."
_PROVIDER_HANDLER_PREFIX = "ms_service_metric."


def _load_hook_entries():
    """Parse every config yaml into validated hook-entry dicts."""
    entries = []
    for config_path in sorted(_CONFIG_DIR.glob("*.yaml")):
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert isinstance(data, list), f"{config_path.name}: expected a list of entries"
        for raw in data:
            assert isinstance(raw, dict), f"{config_path.name}: entry is not a mapping: {raw!r}"
            assert set(raw) >= {"symbol", "handler"}, (
                f"{config_path.name}: entry must declare 'symbol' and 'handler', got {sorted(raw)}"
            )
            symbol_module, symbol_sep, symbol_attr = raw["symbol"].partition(":")
            handler_module, handler_sep, handler_attr = raw["handler"].partition(":")
            assert symbol_sep and symbol_module and symbol_attr, (
                f"{config_path.name}: symbol must be '<module>:<attr.path>', got {raw['symbol']!r}"
            )
            assert handler_sep and handler_module and handler_attr, (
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
                    "has_metrics": "metrics" in raw,
                }
            )
    return entries


def _module_file(module_name):
    """Map ``vllm_ascend...`` module name to its source file in this repo."""
    parts = module_name.split(".")
    assert parts[0] == "vllm_ascend", f"only vllm_ascend modules can be checked statically, got {module_name}"
    candidate = _REPOSITORY_ROOT.joinpath(*parts)
    py_file = candidate.parent / f"{candidate.name}.py"
    if not py_file.is_file():
        py_file = candidate / "__init__.py"
    return py_file


def _find_child(node, name, where):
    for child in node.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == name:
            return child
    raise AssertionError(f"'{name}' not found in {where}")


def _lazy_handlers_reference(attr_name):
    """Statically mirror the handlers package's PEP 562 lazy resolution.

    ``handlers:<name>`` is resolved at runtime by ``__getattr__`` importing
    every feature submodule (see ``handlers/__init__.py``). Scan those same
    modules with AST, so a handler renamed inside its feature module fails
    here instead of dying silently at hook install time.
    """
    feature_dir = _module_file(_HANDLERS_PACKAGE).parent
    for py_file in sorted(feature_dir.glob("*.py")):
        if py_file.name == "__init__.py" or py_file.stem == "common":
            continue  # common holds shared helpers, not handlers
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for child in tree.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == attr_name:
                return child
    return None


def _ast_resolve(module_name, attr_path):
    """Return the ast node for ``module:attr.path`` parsed from source."""
    py_file = _module_file(module_name)
    assert py_file.is_file(), f"source file not found for module {module_name}: {py_file}"
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    node = tree
    where = module_name
    parts = attr_path.split(".")
    for index, part in enumerate(parts):
        try:
            node = _find_child(node, part, where)
        except AssertionError:
            if module_name == _HANDLERS_PACKAGE and index == len(parts) - 1:
                lazy = _lazy_handlers_reference(part)
                if lazy is not None:
                    return lazy
            raise
        where = f"{where}.{part}"
    return node


def _params(function_node):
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
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == kwargs_name
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            names.add(node.args[0].value)
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == kwargs_name
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            names.add(node.slice.value)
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
    entries = [e for e in _load_hook_entries() if e["handler_module"].startswith(_ASCEND_HANDLER_PREFIX)]

    def _check(entry):
        _ast_resolve(entry["handler_module"], entry["handler_attr"])

    _resolve_and_fail_collected(entries, _check, "Ascend-owned hook handlers")


def test_ascend_handlers_follow_runtime_convention():
    """Handlers must stay non-factory hooks: no yaml metrics block and an
    ``(original_func, obj, *args, **kwargs)`` signature."""
    entries = [e for e in _load_hook_entries() if e["handler_module"].startswith(_ASCEND_HANDLER_PREFIX)]
    problems = []
    for entry in entries:
        handler = _ast_resolve(entry["handler_module"], entry["handler_attr"])
        assert isinstance(handler, (ast.FunctionDef, ast.AsyncFunctionDef)), (
            f"{entry['file']}: handler {entry['handler']} is not a plain function"
        )
        if entry["has_metrics"]:
            problems.append(
                f"  {entry['file']}: Ascend handler {entry['handler']} must not declare a yaml "
                "metrics block (framework treats it as a factory call, TypeErrors, and silently "
                "falls back to a pass-through hook)"
            )
        params = _params(handler)
        if not params["positional"] or params["positional"][0] != "original_func":
            got_first = params["positional"][0] if params["positional"] else "None"
            problems.append(
                f"  {entry['file']}: handler {entry['handler']} first positional parameter must be "
                f"'original_func', got '{got_first}'"
            )
        if not params["var_positional"] or not params["var_keyword"]:
            problems.append(
                f"  {entry['file']}: handler {entry['handler']} must accept *args and **kwargs to "
                f"stay forward-compatible, got positional-star={params['var_positional']} "
                f"keyword-star={params['var_keyword']}"
            )
    assert not problems, "Ascend hook handlers violate the runtime convention:\n" + "\n".join(problems)


def test_handler_arity_matches_symbol():
    """Handler explicit positionals beyond ``original_func`` are bound from the
    wrapped call's positional slots (``self`` first). A parameter-count change
    on the symbol must fail here instead of TypeError-ing every call."""
    problems = []
    for entry in _load_hook_entries():
        if not entry["handler_module"].startswith(_ASCEND_HANDLER_PREFIX):
            continue
        handler = _ast_resolve(entry["handler_module"], entry["handler_attr"])
        symbol = _ast_resolve(entry["symbol_module"], entry["symbol_attr"])
        assert isinstance(symbol, (ast.FunctionDef, ast.AsyncFunctionDef)), (
            f"{entry['file']}: symbol {entry['symbol']} is not a plain function"
        )
        handler_params = _params(handler)
        symbol_params = _params(symbol)
        required = len(handler_params["positional"]) - 1
        available = len(symbol_params["positional"])
        if symbol_params["var_positional"] is None and required > available:
            problems.append(
                f"  {entry['file']}: handler {entry['handler']} binds {required} business argument(s) "
                f"but symbol {entry['symbol']} only accepts {available} positional parameter(s) "
                f"{symbol_params['positional']}"
            )
    assert not problems, "handler/symbol positional arity mismatch:\n" + "\n".join(problems)


def test_handler_named_kwargs_match_symbol():
    """A ``kwargs.get("name")`` literal must exist in the wrapped signature.
    When the symbol renames or drops that keyword the handler would silently
    read the fallback forever."""
    problems = []
    for entry in _load_hook_entries():
        if not entry["handler_module"].startswith(_ASCEND_HANDLER_PREFIX):
            continue
        handler = _ast_resolve(entry["handler_module"], entry["handler_attr"])
        symbol = _ast_resolve(entry["symbol_module"], entry["symbol_attr"])
        handler_params = _params(handler)
        if not handler_params["var_keyword"]:
            continue
        symbol_params = _params(symbol)
        symbol_names = set(symbol_params["positional"]) | set(symbol_params["kwonly"])
        for name in sorted(_named_kwargs_reads(handler, handler_params["var_keyword"])):
            if name in symbol_names or symbol_params["var_keyword"]:
                continue
            problems.append(
                f"  {entry['file']}: handler {entry['handler']} reads kwargs['{name}'] but symbol "
                f"{entry['symbol']} has no '{name}' parameter (has {sorted(symbol_names)})"
            )
    assert not problems, "handler reads kwargs the symbol no longer provides:\n" + "\n".join(problems)
