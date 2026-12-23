#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Do not report the missing optional ``torchcodec`` package as an error.

``torchcodec`` is optional for vLLM: without it the audio loader falls back to
soundfile/PyAV and the video loader to OpenCV. Several vLLM code paths still
probe ``torchcodec.decoders`` through
``vllm.utils.import_utils._has_module`` while importing media/model modules.
That helper uses ``importlib.util.find_spec`` as a pre-check, which raises
``ModuleNotFoundError`` when the parent package is absent, and then logs the
exception with ``exc_info=True``::

    Module torchcodec.decoders was found but failed to import
    Traceback (most recent call last):
      File ".../vllm/utils/import_utils.py", line 413, in _has_module
        if importlib.util.find_spec(module_name) is None:
    ModuleNotFoundError: No module named 'torchcodec'

Ascend images deliberately do not ship ``torchcodec``: its decoders are
FFmpeg-backed CPU/CUDA helpers that NPU deployments do not use. The traceback
is therefore expected, not a failure, and it makes healthy startup logs look
broken.

The patch keeps vLLM's behaviour and return values unchanged and only removes
the noise:

* a filter is attached to the ``vllm.utils.import_utils`` logger and drops that
  single warning template for ``torchcodec`` / ``torchcodec.*``;
* the probe results are computed through ``_has_module`` right after installing
  the filter, so the answer is already cached when vLLM probes the same module
  again and the logging path is not entered at all.

The filter is installed only while ``torchcodec`` is not installed at all. A
broken installation (for example a wheel whose FFmpeg libraries are missing)
still reports the warning because there the exception carries actionable
information.
"""

import importlib.util
import logging

_PROBE_LOGGER_NAME = "vllm.utils.import_utils"
_FAILED_IMPORT_TEMPLATE = "Module %s was found but failed to import"
_TORCHCODEC = "torchcodec"
_PROBED_MODULES = ("torchcodec", "torchcodec.decoders")

_PATCHED = False


def _torchcodec_is_missing() -> bool:
    try:
        return importlib.util.find_spec(_TORCHCODEC) is None
    except (ImportError, ValueError):
        # Same answer ``_has_module`` reaches: the package cannot be imported.
        return True


class _TorchcodecProbeFilter(logging.Filter):
    """Drop vLLM's "found but failed to import" warning for ``torchcodec``."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.msg != _FAILED_IMPORT_TEMPLATE:
            return True

        args = record.args
        if not isinstance(args, tuple) or not args:
            return True

        module_name = args[0]
        if not isinstance(module_name, str):
            return True

        probed_torchcodec = module_name == _TORCHCODEC or module_name.startswith(_TORCHCODEC + ".")
        return not probed_torchcodec


def _preseed_probe_cache() -> None:
    """Run vLLM's own probe so the ``False`` answer is cached without logging."""
    try:
        from vllm.utils import import_utils
    except ImportError:
        return

    has_module = getattr(import_utils, "_has_module", None)
    if has_module is None or not hasattr(has_module, "cache_clear"):
        return

    for module_name in _PROBED_MODULES:
        try:
            has_module(module_name)
        except Exception:  # pragma: no cover - the probe already swallows these
            continue


def apply_torchcodec_probe_patch() -> None:
    """Silence the ``torchcodec`` probe traceback on Ascend. Idempotent."""
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    if not _torchcodec_is_missing():
        return

    logger = logging.getLogger(_PROBE_LOGGER_NAME)
    already_installed = any(isinstance(logger_filter, _TorchcodecProbeFilter) for logger_filter in logger.filters)
    if not already_installed:
        logger.addFilter(_TorchcodecProbeFilter())

    _preseed_probe_cache()


apply_torchcodec_probe_patch()
