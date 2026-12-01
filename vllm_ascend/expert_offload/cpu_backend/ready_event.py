# SPDX-License-Identifier: Apache-2.0
"""Value flags shared by the NPU stream and the C++ dispatcher."""

import torch
import torch_npu

_NATIVE_WAIT_OPS = None


def _load_native_wait():
    global _NATIVE_WAIT_OPS
    if _NATIVE_WAIT_OPS is None:
        import importlib
        import importlib.util
        import sys
        import sysconfig
        from pathlib import Path

        try:
            _NATIVE_WAIT_OPS = importlib.import_module("_vllm_ascend_prefetch_wait")
        except ModuleNotFoundError as error:
            if error.name != "_vllm_ascend_prefetch_wait":
                raise
            import _vllm_ascend_lrc

            path = Path(_vllm_ascend_lrc.__file__).with_name(
                "_vllm_ascend_prefetch_wait" + sysconfig.get_config_var("EXT_SUFFIX")
            )
            if not path.is_file():
                raise ImportError(
                    "Build native prefetch wait with: cd csrc/lrc_policy && "
                    "python setup_npu_wait.py build_ext --inplace"
                ) from error
            spec = importlib.util.spec_from_file_location("_vllm_ascend_prefetch_wait", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[spec.name] = module
            _NATIVE_WAIT_OPS = module
    return _NATIVE_WAIT_OPS


class NativeReadyEvent:
    """Owned device flag using one native protocol for reset, signal and wait."""

    def __init__(self):
        self._ops = _load_native_wait()
        self._flag = torch.zeros(32, dtype=torch.uint8, device="npu")

    @property
    def npu_event(self):
        return self._flag.data_ptr()

    def _write(self, value, stream):
        if stream is None:
            stream = torch_npu.npu.current_stream()
        self._ops.write_value(self.npu_event, value, stream.stream_id, stream.device_index, stream.device_type)

    def reset(self, stream=None):
        self._write(0, stream)

    def record(self, stream=None):
        self._write(1, stream)

    def wait(self, stream=None):
        if stream is None:
            stream = torch_npu.npu.current_stream()
        self._ops.wait_value(int(self.npu_event), stream.stream_id, stream.device_index, stream.device_type)
