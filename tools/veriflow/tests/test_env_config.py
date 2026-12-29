"""Unit tests for the ``env:`` block of veriflow YAML configs.

Covers the two spellings of shared environment variables — flat keys
directly under ``env:`` and the nested ``env.vars`` map — their merge,
precedence and value-normalization rules, and the export-equivalence
guarantee (``相当于在 shell 中 export``): every node's serve process, the
locally-run test tools on every deploy shape (remote node, multinode/PD,
external server), AND veriflow's own process. The block is also recorded
on ``VeriflowConfig.env`` (scripts + effective vars + per-node overrides)
for the report's 测试环境配置 chapter. Also covers the
``env.ascend_scripts`` configuration (string/list forms, per-load
full-determination with absent-key clearing, nothing-configured noop,
missing/failing script warnings, result caching), no_proxy
merging, and env log redaction.

Run from the repo root with pytest (the whole suite, this file included):
    python3 -m pytest tests/ -v
This file stays stdlib-unittest-compatible, so it also runs alone:
    python3 tests/test_env_config.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

# Make `veriflow` importable no matter where the test is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from veriflow import config as config_mod                     # noqa: E402
import veriflow.env_utils as env_utils                        # noqa: E402
from veriflow.config import NodeConfig, load_config           # noqa: E402
from veriflow.env_utils import (                              # noqa: E402
    _merge_no_proxy,
    build_remote_env_exports,
    resolve_node_env,
    source_ascend_env,
)


def _load_yaml(text: str):
    """Load a config from an in-memory YAML string (temp file)."""
    with tempfile.NamedTemporaryFile(
            "w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        f.write(textwrap.dedent(text))
        path = f.name
    try:
        return load_config(path)
    finally:
        os.unlink(path)


class _EnvIsolatedTestCase(unittest.TestCase):
    """Isolate the process-global state load_config touches.

    Loading a config now (a) rebinds ``config.ASCEND_ENV_SCRIPTS``
    (override or reset-to-default) and (b) exports the shared ``env:``
    vars into ``os.environ`` — snapshot both, plus the source_ascend_env
    cache, around every test.
    """

    def setUp(self):
        self._saved_environ = os.environ.copy()
        self._saved_scripts = list(config_mod.ASCEND_ENV_SCRIPTS)
        env_utils._ascend_env_cache.clear()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._saved_environ)
        config_mod.ASCEND_ENV_SCRIPTS = self._saved_scripts
        env_utils._ascend_env_cache.clear()


class EnvVarConfigTests(_EnvIsolatedTestCase):
    """Parsing: the ``env:`` block becomes shared env vars on every node."""

    def test_flat_env_vars_on_implicit_local_node(self):
        """Flat keys directly under env: land on the (implicit) local node."""
        cfg = _load_yaml("""
            name: envtest
            env:
              HCCL_OP_EXPANSION_MODE: "AIV"
              PYTORCH_NPU_ALLOC_CONF: "expandable_segments:True"
        """)
        node = cfg.projects[0].nodes["local"]
        self.assertEqual(node.env["HCCL_OP_EXPANSION_MODE"], "AIV")
        self.assertEqual(node.env["PYTORCH_NPU_ALLOC_CONF"],
                         "expandable_segments:True")

    def test_flat_env_vars_on_every_node(self):
        """Shared env vars reach every defined node, local or remote."""
        cfg = _load_yaml("""
            name: envtest
            env:
              HCCL_OP_EXPANSION_MODE: "AIV"
            nodes:
              local:
                host: localhost
              box2:
                host: 192.168.1.2
        """)
        for name in ("local", "box2"):
            self.assertEqual(cfg.projects[0].nodes[name].env
                             ["HCCL_OP_EXPANSION_MODE"], "AIV")

    def test_nested_vars_form_still_works(self):
        """The pre-existing env.vars nesting keeps working unchanged."""
        cfg = _load_yaml("""
            name: envtest
            env:
              vars:
                OMP_NUM_THREADS: "10"
                VLLM_RPC_TIMEOUT: "360000"
        """)
        node = cfg.projects[0].nodes["local"]
        self.assertEqual(node.env["OMP_NUM_THREADS"], "10")
        self.assertEqual(node.env["VLLM_RPC_TIMEOUT"], "360000")

    def test_flat_and_nested_merge_vars_wins(self):
        """Both spellings mix; on a collision env.vars wins (with a warning)."""
        cfg = _load_yaml("""
            name: envtest
            env:
              HCCL_OP_EXPANSION_MODE: "AIV"
              ONLY_FLAT: "1"
              vars:
                PYTORCH_NPU_ALLOC_CONF: "expandable_segments:True"
                HCCL_OP_EXPANSION_MODE: "NOVALUE"
        """)
        node = cfg.projects[0].nodes["local"]
        self.assertEqual(node.env["ONLY_FLAT"], "1")
        self.assertEqual(node.env["PYTORCH_NPU_ALLOC_CONF"],
                         "expandable_segments:True")
        # env.vars entry wins over the flat key
        self.assertEqual(node.env["HCCL_OP_EXPANSION_MODE"], "NOVALUE")

    def test_reserved_keys_not_env_vars(self):
        """ascend_scripts / vars are structural keys, never env vars."""
        cfg = _load_yaml("""
            name: envtest
            env:
              ascend_scripts:
                - /nonexistent/set_env.sh
              vars:
                REAL_VAR: "yes"
        """)
        env = cfg.projects[0].nodes["local"].env
        self.assertNotIn("ascend_scripts", env)
        self.assertNotIn("vars", env)
        self.assertEqual(env["REAL_VAR"], "yes")

    def test_env_value_normalization(self):
        """YAML types normalize to export-equivalent strings.

        Ints stringify, bools become "true"/"false" (not "True"/"False"),
        null becomes the empty string (not "None"); both null values and
        non-identifier names warn.
        """
        with self.assertLogs("veriflow.config", level="WARNING") as logs:
            cfg = _load_yaml("""
                name: envtest
                env:
                  VLLM_RPC_TIMEOUT: 360000
                  ENABLE_FOO: true
                  DISABLE_FOO: false
                  EMPTY_VAR:
                  MY-VAR: "x"
            """)
        env = cfg.projects[0].nodes["local"].env
        self.assertEqual(env["VLLM_RPC_TIMEOUT"], "360000")
        self.assertEqual(env["ENABLE_FOO"], "true")
        self.assertEqual(env["DISABLE_FOO"], "false")
        self.assertEqual(env["EMPTY_VAR"], "")
        self.assertEqual(env["MY-VAR"], "x")  # kept, but warned about
        joined = "\n".join(logs.output)
        self.assertIn("EMPTY_VAR", joined)
        self.assertIn("MY-VAR", joined)

    def test_null_and_non_dict_env_block_tolerated(self):
        """`env:` null (mid-edit) or non-mapping loads with at most a warning."""
        cfg = _load_yaml("""
            name: envtest
            env:
        """)
        self.assertEqual(cfg.projects[0].nodes["local"].env, {})
        self.assertEqual(config_mod.ASCEND_ENV_SCRIPTS, [])
        with self.assertLogs("veriflow.config", level="WARNING"):
            cfg = _load_yaml("""
                name: envtest
                env: 5
            """)
        self.assertEqual(cfg.projects[0].nodes["local"].env, {})

    def test_node_level_env_overrides_shared(self):
        """nodes.<name>.env beats both flat and env.vars shared values."""
        cfg = _load_yaml("""
            name: envtest
            env:
              FOO: "shared"
              vars:
                BAR: "shared"
            nodes:
              local:
                host: localhost
                env:
                  FOO: "node"
                  BAR: "node"
        """)
        env = cfg.projects[0].nodes["local"].env
        self.assertEqual(env["FOO"], "node")
        self.assertEqual(env["BAR"], "node")

    def test_env_block_recorded_on_config(self):
        """load_config keeps the env: block on VeriflowConfig.env for the
        report: the scripts (normalized to a list), the effective shared
        vars (flat + env.vars merged), and each node's overrides over them
        (its own keys plus values that differ from shared)."""
        cfg = _load_yaml("""
            name: envtest
            env:
              ascend_scripts: /opt/cann/setenv.bash
              FOO: "shared"
              vars:
                BAR: "shared"
            nodes:
              local:
                host: localhost
                env:
                  FOO: "node"          # overrides shared
                  BAZ: "only-here"     # node-only key
              box2:
                host: 192.168.1.2      # no env of its own
        """)
        self.assertEqual(cfg.env["ascend_scripts"],
                         ["/opt/cann/setenv.bash"])
        self.assertEqual(cfg.env["vars"], {"FOO": "shared", "BAR": "shared"})
        # only the effective overrides — shared-equal values are dropped,
        # and a node with nothing of its own has no entry at all
        self.assertEqual(cfg.env["node_env"],
                         {"local": {"FOO": "node", "BAZ": "only-here"}})

    def test_no_env_block_leaves_config_env_empty(self):
        cfg = _load_yaml("""
            name: envtest
        """)
        self.assertEqual(cfg.env, {"ascend_scripts": [], "vars": {},
                                   "node_env": {}})

    def test_shared_env_applied_to_process_environ(self):
        """Export equivalence: load_config exports the vars into os.environ
        (veriflow's own HTTP calls / downloads read them there); a config
        value overrides a pre-existing one, like `export` would."""
        os.environ["VF_TEST_EXISTING"] = "old"
        _load_yaml("""
            name: envtest
            env:
              VF_TEST_NEW: "from-config"
              VF_TEST_EXISTING: "from-config"
        """)
        self.assertEqual(os.environ["VF_TEST_NEW"], "from-config")
        self.assertEqual(os.environ["VF_TEST_EXISTING"], "from-config")

    def test_config_no_proxy_takes_effect(self):
        """A config NO_PROXY is merged (not discarded) for the process's
        own requests calls — both no_proxy spellings survive."""
        _load_yaml("""
            name: envtest
            env:
              NO_PROXY: "10.0.0.10"
        """)
        for key in ("no_proxy", "NO_PROXY"):
            self.assertIn("10.0.0.10", os.environ[key])
            self.assertIn("127.0.0.1", os.environ[key])


class AscendScriptsTests(_EnvIsolatedTestCase):
    """The env.ascend_scripts override: forms, reset, warnings, caching."""

    def test_override_is_honored(self):
        """A listed script is actually sourced into the env."""
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "fake_setenv.sh"
            script.write_text("export VF_TEST_ASCEND_MARKER=hello42\n")
            _load_yaml(f"""
                name: envtest
                env:
                  ascend_scripts:
                    - {script}
            """)
            self.assertEqual(list(config_mod.ASCEND_ENV_SCRIPTS), [str(script)])
            env = source_ascend_env()
            self.assertEqual(env.get("VF_TEST_ASCEND_MARKER"), "hello42")

    def test_scalar_string_coerced_to_list(self):
        """The natural one-script spelling works (no char-splitting)."""
        _load_yaml("""
            name: envtest
            env:
              ascend_scripts: /usr/local/Ascend/cann-8.5.0/set_env.sh
        """)
        self.assertEqual(config_mod.ASCEND_ENV_SCRIPTS,
                         ["/usr/local/Ascend/cann-8.5.0/set_env.sh"])

    def test_bad_type_raises(self):
        """A non-string/non-list ascend_scripts fails loudly."""
        with self.assertRaises(ValueError):
            _load_yaml("""
                name: envtest
                env:
                  ascend_scripts: {path: x.sh}
            """)

    def test_absent_key_clears_scripts(self):
        """Each load fully determines the value: a config without the key
        never inherits a previously-loaded config's override (and with no
        built-in default, nothing configured = nothing sourced)."""
        _load_yaml("""
            name: envtest
            env:
              ascend_scripts: [/some/other/set_env.sh]
        """)
        self.assertEqual(config_mod.ASCEND_ENV_SCRIPTS,
                         ["/some/other/set_env.sh"])
        _load_yaml("""
            name: envtest2
        """)
        self.assertEqual(config_mod.ASCEND_ENV_SCRIPTS, [])

    def test_no_scripts_configured_is_noop(self):
        """Nothing configured → no bash spawn, no log output: the plain
        inherited environment (plus vllm on PATH) comes back as-is."""
        _load_yaml("""
            name: envtest
        """)
        self.assertEqual(config_mod.ASCEND_ENV_SCRIPTS, [])
        with mock.patch.object(env_utils.subprocess, "run") as fake_run:
            with self.assertRaises(AssertionError):
                # assertLogs fails when NOTHING is logged — exactly what we
                # want to prove here.
                with self.assertLogs("veriflow.env_utils", level="INFO"):
                    env = source_ascend_env()
        fake_run.assert_not_called()
        self.assertIn("PATH", env)

    def test_missing_script_warns(self):
        """A configured-but-missing path warns (instead of silently
        sourcing nothing)."""
        _load_yaml("""
            name: envtest
            env:
              ascend_scripts: [/nonexistent/vf-test-unique/setenv.bash]
        """)
        with self.assertLogs("veriflow.env_utils", level="WARNING") as logs:
            env = source_ascend_env()
        self.assertIn("not found", "\n".join(logs.output))
        self.assertNotIn("VF_TEST_ASCEND_MARKER", env)

    def test_failing_source_warns(self):
        """A script that exits nonzero warns (returncode is checked)."""
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "bad_setenv.sh"
            script.write_text("exit 1\n")
            _load_yaml(f"""
                name: envtest
                env:
                  ascend_scripts:
                    - {script}
            """)
            with self.assertLogs("veriflow.env_utils", level="WARNING") as logs:
                source_ascend_env()
            self.assertIn("failed", "\n".join(logs.output))

    def test_result_cached_across_calls(self):
        """The bash spawn runs once per script list; results are copies
        (callers may mutate their dict without poisoning the cache)."""
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "fake_setenv.sh"
            script.write_text("export VF_TEST_ASCEND_MARKER=hello42\n")
            config_mod.ASCEND_ENV_SCRIPTS = [str(script)]
            calls = []
            real_run = env_utils.subprocess.run

            def counting_run(*args, **kwargs):
                calls.append(1)
                return real_run(*args, **kwargs)

            with mock.patch.object(env_utils.subprocess, "run", counting_run):
                e1 = source_ascend_env()
                e2 = source_ascend_env()
            self.assertEqual(len(calls), 1)
            self.assertEqual(e1.get("VF_TEST_ASCEND_MARKER"), "hello42")
            self.assertEqual(e2.get("VF_TEST_ASCEND_MARKER"), "hello42")
            e1["VF_MUTATED"] = "1"
            self.assertNotIn("VF_MUTATED", e2)


class EnvApplyTests(_EnvIsolatedTestCase):
    """Application: vars actually reach the processes veriflow launches."""

    def test_resolve_node_env_layering(self):
        """resolve_node_env keeps the OS env and layers the config vars on."""
        cfg = _load_yaml("""
            name: envtest
            env:
              HCCL_OP_EXPANSION_MODE: "AIV"
              VLLM_RPC_TIMEOUT: 360000
        """)
        env = resolve_node_env(cfg.projects[0].nodes["local"])
        self.assertEqual(env["HCCL_OP_EXPANSION_MODE"], "AIV")
        self.assertEqual(env["VLLM_RPC_TIMEOUT"], "360000")  # str() applied
        # OS env survives underneath
        self.assertIn("PATH", env)

    def test_tool_env_on_remote_node_case(self):
        """The locally-run test tool gets the shared env vars even when the
        serve node is remote (the runner's env is the local machine's —
        os.environ, into which load_config exported the shared vars)."""
        from veriflow.runners.vllm_bench import VLLMBenchRunner
        cfg = _load_yaml("""
            name: envtest
            env:
              HCCL_OP_EXPANSION_MODE: "AIV"
              PYTORCH_NPU_ALLOC_CONF: "expandable_segments:True"
            nodes:
              box2:
                host: 192.168.1.2
        """)
        runner = VLLMBenchRunner(cfg.projects[0].nodes["box2"],
                                 "http://192.168.1.2:8000", 8000)
        self.assertEqual(runner.env["HCCL_OP_EXPANSION_MODE"], "AIV")
        self.assertEqual(runner.env["PYTORCH_NPU_ALLOC_CONF"],
                         "expandable_segments:True")

    def test_remote_env_exports_string(self):
        """Remote nodes get `export K='V'; ...` over SSH (shlex-quoted)."""
        cfg = _load_yaml("""
            name: envtest
            env:
              HCCL_OP_EXPANSION_MODE: "AIV"
              PYTORCH_NPU_ALLOC_CONF: "expandable_segments:True"
            nodes:
              box2:
                host: 192.168.1.2
        """)
        exports = build_remote_env_exports(cfg.projects[0].nodes["box2"])
        self.assertIn("export HCCL_OP_EXPANSION_MODE=AIV", exports)
        self.assertIn("export PYTORCH_NPU_ALLOC_CONF="
                      "expandable_segments:True", exports)
        self.assertTrue(exports.rstrip().endswith(";"))
        # A value with spaces is shell-quoted
        node = cfg.projects[0].nodes["box2"]
        node.env["SPACY"] = "a b c"
        self.assertIn("export SPACY='a b c'",
                      build_remote_env_exports(node))

    def test_no_proxy_union_and_cidr(self):
        """_merge_no_proxy unions BOTH no_proxy spellings; the fixed private
        ranges are CIDRs that requests actually honors."""
        merged = _merge_no_proxy({"no_proxy": "a.com", "NO_PROXY": "b.com"})
        self.assertIn("a.com", merged["no_proxy"])
        self.assertIn("b.com", merged["no_proxy"])
        self.assertIn("127.0.0.1", merged["no_proxy"])
        import requests.utils
        self.assertTrue(requests.utils.should_bypass_proxies(
            "http://192.168.5.5:8000/health", no_proxy=merged["no_proxy"]))


class NodesEnvTests(_EnvIsolatedTestCase):
    """nodes.py consumers of the env config: log redaction, cache root."""

    def test_fmt_env_redacts_secrets(self):
        """Env log lines never echo token/secret-looking values."""
        from veriflow.nodes import _fmt_env
        s = _fmt_env({"HCCL_OP_EXPANSION_MODE": "AIV",
                      "HF_TOKEN": "hf_secret_value",
                      "MY_API_KEY": "k1",
                      "DB_PASSWORD": "p1",
                      "AUTH_HEADER": "authval"})
        self.assertIn("HCCL_OP_EXPANSION_MODE=AIV", s)
        self.assertIn("HF_TOKEN=<redacted>", s)
        self.assertIn("MY_API_KEY=<redacted>", s)
        self.assertIn("DB_PASSWORD=<redacted>", s)
        self.assertIn("AUTH_HEADER=<redacted>", s)
        for secret in ("hf_secret_value", "k1", "p1", "authval"):
            self.assertNotIn(secret, s)

    def test_local_cache_root_stringifies_yaml_types(self):
        """A raw YAML-typed VLLM_CACHE_ROOT (int/bool) doesn't TypeError
        its way into skipping the AOT-cache cleanup."""
        from veriflow.nodes import _local_cache_root
        p = _local_cache_root(NodeConfig(name="x",
                                         env={"VLLM_CACHE_ROOT": 8}))
        self.assertIsInstance(p, str)
        self.assertIn("torch_compile_cache", p)
        # no value → os.environ/home fallback, still a str
        self.assertIsInstance(_local_cache_root(NodeConfig(name="x")), str)


if __name__ == "__main__":
    unittest.main(verbosity=2)
