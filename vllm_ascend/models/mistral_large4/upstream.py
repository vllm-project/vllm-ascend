# SPDX-License-Identifier: Apache-2.0
"""Allow the Ascend adapter to reuse the upstream Mistral Large 4 Python classes."""

import sys
from importlib import import_module
from importlib.util import find_spec, module_from_spec

from vllm.models import mistral
from vllm.platforms import current_platform

_PACKAGE = "vllm.models.mistral.mistral_large4"
_GPU_ONLY = "Mistral Large 4 is only supported on NVIDIA and AMD GPUs."


def ensure_mistral_package() -> None:
    """Use upstream dispatch whenever it supports the current platform."""
    try:
        import_module(_PACKAGE)
        return
    except NotImplementedError as exc:
        if current_platform.device_type != "npu" or str(exc) != _GPU_ONLY:
            raise

    # The upstream initializer rejects NPU before importing its model classes.
    # Preserve the package path so DSpARK's absolute imports share the same model.
    spec = find_spec(_PACKAGE)
    if spec is None or spec.submodule_search_locations is None:
        raise ImportError(f"Cannot locate package {_PACKAGE}")

    package = module_from_spec(spec)
    previous_modules = set(sys.modules)
    # Another importer may have populated the cache since the failed import.
    if sys.modules.setdefault(_PACKAGE, package) is not package:
        raise ImportError(f"Cannot install the Ascend adapter: {_PACKAGE} is already cached")

    try:
        amd = import_module(f"{_PACKAGE}.amd")
        model = import_module(f"{_PACKAGE}.amd.model")
        draft = import_module(f"{_PACKAGE}.amd.dspark")
        vars(package).update(
            amd=amd,
            MistralLarge4ForCausalLM=model.MistralLarge4ForCausalLM,
            MistralLarge4DSparkForCausalLM=draft.MistralLarge4DSparkForCausalLM,
            __all__=["MistralLarge4ForCausalLM", "MistralLarge4DSparkForCausalLM"],
        )
    except BaseException:
        # A failing draft must not leave the target attached to a stale package.
        for name in sys.modules.keys() - previous_modules:
            if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
                sys.modules.pop(name, None)
        raise

    vars(mistral)["mistral_large4"] = package
