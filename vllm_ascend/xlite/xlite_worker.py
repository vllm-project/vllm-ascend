#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
#
"""xlite worker subclass for `vllm-ascend`"""

from vllm.logger import logger

from vllm_ascend.worker.worker import NPUWorker
from vllm_ascend.xlite.xlite_model_runner import XliteModelRunnerV2


class XliteWorker(NPUWorker):
    """Xlite worker bases on NPUWorker. Only xlite specified code should be added in this class."""

    def _make_model_runner(self) -> XliteModelRunnerV2:
        logger.warning_once("xlite: npu model runner v2 is in developing, some features doesn't work for now.")
        logger.info_once("XliteModelRunner: using xlite model runner class `%s`", XliteModelRunnerV2.__name__)
        self.xlite_runner = runner = XliteModelRunnerV2(self.vllm_config, self.device)
        return runner

    def _deferred_non_torch_memory_bytes(self) -> int:
        # Profiling bypasses the wrapper. Reserve the pool without creating streams before graph capture.
        wrapper = self.xlite_runner.runner_model
        if wrapper._runtime_initialized:
            return 0
        return wrapper.tensor_pool_size_mib * (1 << 20)

    def compile_or_warm_up_model(self):
        # Currently, the xlite runner does not need explicit compilation or warmup
        if not hasattr(self, "xlite_runner"):
            return super().compile_or_warm_up_model()
        with self.xlite_runner._bypass_xlite_wrapper():
            return super().compile_or_warm_up_model()
