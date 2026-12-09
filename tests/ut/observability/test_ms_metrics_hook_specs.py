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
6. Symbols stay outside every ``@support_torch_compile`` capture path: the
   module walks the call graph starting from each decorated model class and
   rejects a symbol that Dynamo would inline into a compiled forward. A hook
   wrapper inside that walk is bypassed by the compiled artifact, and the
   hook chain's unconditional logging crashes graph capture -- the exact
   failure that forced the ``parallel:sp_padding_ratio`` removal in
   PR #25038. A regression anchor pins that removed point so the call-graph
   walk cannot silently degenerate into a no-op.
"""

import ast
import functools
import logging
import sys
from pathlib import Path

import yaml

_LOGGER = logging.getLogger(__name__)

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


_COMPILE_DECORATOR = "support_torch_compile"
_MODELS_DIR = _REPOSITORY_ROOT / "vllm_ascend" / "models"


def _module_name_of(py_file):
    """Reverse of ``_module_file``: dotted module name for a repo source file."""
    relative = py_file.relative_to(_REPOSITORY_ROOT)
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _is_compile_decorator(node):
    """Match ``@support_torch_compile`` / ``@support_torch_compile(...)``."""
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id == _COMPILE_DECORATOR
    if isinstance(node, ast.Attribute):
        return node.attr == _COMPILE_DECORATOR
    return False


def _import_map(tree, module_name, is_package=False):
    """Map import-introduced local names to their origin for call resolution.

    ``from m import name [as alias]`` maps to ``(m, name)``; ``import x [as y]``
    binds the first segment only, so it resolves to ``(x, None)`` and only
    single-level ``x.attr`` calls are followed. Relative imports are resolved
    against the containing package of ``module_name``, which for a package's
    ``__init__.py`` is the module itself rather than its parent.
    """
    imports: dict[str, tuple[str, str | None]] = {}
    package_parts = module_name.split(".") if is_package else module_name.split(".")[:-1]
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                imports[alias.asname or alias.name.split(".")[0]] = (alias.name.split(".")[0], None)
        elif isinstance(stmt, ast.ImportFrom):
            target_module: str
            if stmt.level:
                base = package_parts[: len(package_parts) - stmt.level + 1]
                target_base = ".".join(base)
                target_module = f"{target_base}.{stmt.module}" if stmt.module else target_base
            else:
                target_module = stmt.module or ""
            for alias in stmt.names:
                imports[alias.asname or alias.name] = (target_module, alias.name)
    return imports


def _top_level_named(tree, name):
    for child in tree.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == name:
            return child
    return None


def _resolve_callee(call_node, module_name, tree, imports):
    """Best-effort static resolution of a call to a project (module, name).

    Followed shapes: bare ``name(...)`` (module-level definition or a
    from-import), ``mod_alias.name(...)`` (an imported module), and
    ``self.name(...)`` (a method on any class of the same module). Anything
    else -- builtins, upstream calls, chained attributes, dynamic dispatch --
    is left unexplored, keeping the closure conservative.
    """
    func = call_node.func
    if isinstance(func, ast.Name):
        if _top_level_named(tree, func.id) is not None:
            return module_name, func.id
        target = imports.get(func.id)
        if target and target[1] is not None:
            return target
        return None
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        target = imports.get(func.value.id)
        if target and target[1] is None:
            return target[0], func.attr
        if func.value.id == "self":
            for child in tree.body:
                if isinstance(child, ast.ClassDef) and _top_level_named(child, func.attr) is not None:
                    # Qualified, so _ast_resolve can descend into the class; a bare
                    # method name is only looked up at module level and never found.
                    return module_name, f"{child.name}.{func.attr}"
        return None
    return None


def _node_key(module_name, node):
    """Stable identity for an ast node across independent parses."""
    return (str(_module_file(module_name)), node.lineno, node.name)


def _compiled_forward_starts():
    """Methods of every vllm_ascend model class carrying ``@support_torch_compile``.

    The decorator wraps the class ``forward`` with ``torch.compile`` and
    Dynamo inlines the Python call graph it reaches, so the decorated class's
    methods are the conservative starting set (a method outside the forward
    path does not false-positive anything unless a hook is actually mounted
    on it, which would be risky anyway).
    """
    starts = []
    for py_file in sorted(_MODELS_DIR.rglob("*.py")):
        if py_file.name == "__init__.py":
            continue
        module_name = _module_name_of(py_file)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for child in tree.body:
            if not isinstance(child, ast.ClassDef):
                continue
            if not any(_is_compile_decorator(d) for d in child.decorator_list):
                continue
            for member in child.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    starts.append((member, module_name))
    return starts


@functools.cache
def _compile_capture_closure():
    """Keys of all vllm_ascend functions reachable from compiled model code.

    A hook mounted on any function in this set is compiled over by Dynamo:
    the wrapper is dropped from the compiled artifact on cache hits, and its
    unconditional logging breaks ACL graph capture (PR #25038). Calls are
    followed between vllm_ascend modules only; the walk cannot see into
    upstream ``vllm`` code, so forwards inherited from compiled upstream
    classes are not starting points (a documented blind spot, covered by
    review for new points).
    """
    module_cache = {}

    def _load(module_name):
        if module_name not in module_cache:
            py_file = _module_file(module_name)
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            is_package = py_file.name == "__init__.py"
            module_cache[module_name] = (tree, _import_map(tree, module_name, is_package))
        return module_cache[module_name]

    closure = set()
    visited = set()
    queue = _compiled_forward_starts()
    for node, module_name in queue:
        key = _node_key(module_name, node)
        visited.add(key)
        closure.add(key)
    while queue:
        func_node, module_name = queue.pop()
        tree, imports = _load(module_name)
        for call in (n for n in ast.walk(func_node) if isinstance(n, ast.Call)):
            target = _resolve_callee(call, module_name, tree, imports)
            if target is None:
                continue
            callee_module, callee_attr = target
            if not (callee_module == "vllm_ascend" or callee_module.startswith("vllm_ascend.")):
                continue
            if not _module_file(callee_module).is_file():
                continue
            try:
                callee = _ast_resolve(callee_module, callee_attr)
            except AssertionError:
                # Not an error: the walk is best-effort. Logged so a resolution bug
                # cannot silently shrink the closure again.
                _LOGGER.debug("capture walk skipped %s:%s", callee_module, callee_attr)
                continue
            if not isinstance(callee, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            key = _node_key(callee_module, callee)
            if key in visited:
                continue
            visited.add(key)
            closure.add(key)
            queue.append((callee, callee_module))

    return closure


def test_symbols_not_under_torch_compile_capture():
    """A hook symbol must not sit on a ``@support_torch_compile`` capture path.

    Dynamo compiles the wrapped forward's Python call graph, so a hook
    wrapper mounted inside it is bypassed by the compiled artifact and the
    hook chain's logging crashes graph capture -- the failure that forced the
    ``parallel:sp_padding_ratio`` removal (PR #25038).
    """
    capture = _compile_capture_closure()
    assert capture, "compiled-forward call closure came out empty; the scan is broken"
    problems = []
    for entry in _load_hook_entries():
        symbol = _ast_resolve(entry["symbol_module"], entry["symbol_attr"])
        if not isinstance(symbol, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if _node_key(entry["symbol_module"], symbol) not in capture:
            continue
        problems.append(
            f"  {entry['file']}: symbol {entry['symbol']} is reachable from a @support_torch_compile "
            "model. Dynamo compiles this call path, so the hook wrapper is dropped from the "
            "compiled artifact and its logging crashes graph capture (see PR #25038). Mount the "
            "metric outside the compile range, on a driver/framework-level symbol."
        )
    assert not problems, (
        "hook symbols inside torch.compile capture paths:\n"
        + "\n".join(problems)
        + "\nNote: this walk only follows calls between vllm_ascend modules. A symbol "
        "reached through a forward inherited from an upstream vllm base class is not "
        "visited, so review such new points by hand."
    )


def test_compile_capture_catches_removed_sp_padding_point():
    """Regression anchor: the removed sp-padding point must stay in the closure.

    PR #25038 removed ``parallel:sp_padding_ratio`` because
    ``sp_padding_mask`` is called inside compiled model forwards
    (deepseek_v4/v41, minimax_m3, kimi_k3). If this anchor ever fails, the
    call-graph walk regressed and compile-range violations would pass
    silently again; replace the anchor only with an equivalent known-in-range
    function.
    """
    module_name = "vllm_ascend.models.common.ops.sequence_parallel"
    symbol = _ast_resolve(module_name, "sp_padding_mask")
    assert isinstance(symbol, (ast.FunctionDef, ast.AsyncFunctionDef))
    assert _node_key(module_name, symbol) in _compile_capture_closure(), (
        "sp_padding_mask is no longer detected as a torch.compile capture-path function; "
        "the call-graph walk in this module regressed"
    )


def test_compile_capture_follows_self_calls_into_base_classes(tmp_path, monkeypatch):
    """A method reached only through ``self.`` from a compiled forward must be walked.

    ``_resolve_callee`` used to return the bare method name for a ``self.x()`` call.
    ``_ast_resolve`` looks a name up at module level only, so the edge was dropped and
    a hook mounted behind it went unchecked.
    """
    models_dir = tmp_path / "vllm_ascend" / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "__init__.py").write_text("", encoding="utf-8")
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
