# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Drain scheduler-side KVConnector completions on 0-token steps."""

import functools
from copy import copy

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput

_original_update_from_output = Scheduler.update_from_output


@functools.wraps(_original_update_from_output)
def _patched_update_from_output(
    self: Scheduler,
    scheduler_output,
    model_runner_output,
):
    if (
        self.connector is not None
        and model_runner_output.kv_connector_output is None
        and self.connector.has_pending_block_frees()
    ):
        model_runner_output = copy(model_runner_output)
        model_runner_output.kv_connector_output = KVConnectorOutput()
    return _original_update_from_output(self, scheduler_output, model_runner_output)


Scheduler.update_from_output = _patched_update_from_output
