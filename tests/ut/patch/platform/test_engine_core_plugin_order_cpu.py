# SPDX-License-Identifier: Apache-2.0
"""Fresh CPU process, real installed Ascend entry point and native registry.

These tests do not replace model registrations or load model/device weights.
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path


class TestEngineCorePluginOrder(unittest.TestCase):
    def test_native_entrypoint_registry_precedes_capability_configuration(self):
        root = next(path for path in Path(__file__).resolve().parents if (path / "vllm_ascend").is_dir())
        script = r"""
import ast
import importlib.metadata
import json
from pathlib import Path
from vllm import ModelRegistry
from vllm.plugins import load_general_plugins

root = Path(__import__("sys").argv[1])
entries = [ep for ep in importlib.metadata.entry_points(group="vllm.general_plugins") if ep.name == "ascend_model"]
assert len(entries) == 1, "real installed Ascend model entry point required"
assert entries[0].value == "vllm_ascend:register_model"
arch = "Qwen4MoeForConditionalGeneration"
before = ModelRegistry.models[arch]
assert before.module_name.startswith("vllm.models.qwen4_exp"), repr(before)

# Run the actual wrapper body without importing the rest of EngineCore's
# worker/distributed modules. Native plugin discovery and real model registry
# mutation remain untouched; only the terminal service startup is a callback.
source = root / "vllm_ascend/patch/platform/patch_engine_core.py"
tree = ast.parse(source.read_text())
function = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef) and node.name == "_run_engine_core_patch_func"
)
seen = []
def initialize(config):
    registered = ModelRegistry.models[arch]
    assert registered.module_name == "vllm_ascend.models.qwen4_exp", repr(registered)
    assert registered.class_name == "AscendQwen4ExpForConditionalGeneration"
    seen.append("validated-after-registration")
def original(*args, **kwargs):
    registered = ModelRegistry.models[arch]
    load_general_plugins()  # Native EngineCore.__init__ calls this again.
    assert ModelRegistry.models[arch] is registered, "native loader must be process-idempotent"
    assert kwargs["dp_rank"] == 1 and kwargs["local_dp_rank"] == 2
    seen.append("native-startup")
    return "delegated"
namespace = {"load_general_plugins": load_general_plugins, "init_ascend_config": initialize,
             "_patch_dp_engine_core_proc": lambda *args: None, "_OriginalRunEngineCore": original}
exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
assert namespace[function.name](vllm_config=object(), dp_rank=1, local_dp_rank=2) == "delegated"
assert seen == ["validated-after-registration", "native-startup"]
after = ModelRegistry.models[arch]
print(json.dumps({"entrypoint": entries[0].value, "before": [before.module_name, before.class_name],
                  "after": [after.module_name, after.class_name], "order": seen, "idempotent": True}))
"""
        env = dict(os.environ)
        # Existing native knobs select the actual model plugin while keeping
        # transport/model-loader plugins and device autoload out of a CPU UT.
        env.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", VLLM_TARGET_DEVICE="cpu", VLLM_PLUGINS="ascend_model")
        env["PYTHONPATH"] = os.pathsep.join([str(root), *sys.path])
        result = subprocess.run(
            [sys.executable, "-c", script, str(root)], capture_output=True, text=True, env=env, timeout=90
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('"idempotent": true', result.stdout)
        print(result.stdout)


if __name__ == "__main__":
    unittest.main()
