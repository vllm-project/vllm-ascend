#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#

from unittest.mock import MagicMock, patch

import torch

from tests.ut.base import TestBase
from vllm_ascend.compilation.updatable_graph import GraphUpdateTask, UpdatableGraph


class TestUpdatableGraph(TestBase):
    def test_get_capture_resource_use_max_workspace_calls_factory_once_on_miss(self):
        graph = UpdatableGraph.__new__(UpdatableGraph)
        graph.capture_resources = {}
        call_count = 0

        def make_ws(size: int):
            def _factory():
                nonlocal call_count
                call_count += 1
                return torch.empty(size, dtype=torch.uint8)

            return _factory

        first = graph.get_capture_resource("pa_ws", make_ws(16), use_max_workspace=True)
        self.assertEqual(call_count, 1)
        self.assertEqual(first.numel(), 16)

        larger = graph.get_capture_resource("pa_ws", make_ws(64), use_max_workspace=True)
        self.assertEqual(call_count, 2)
        self.assertEqual(larger.numel(), 64)

        smaller = graph.get_capture_resource("pa_ws", make_ws(32), use_max_workspace=True)
        self.assertEqual(call_count, 3)
        self.assertIs(smaller, larger)

    def test_graph_update_task_apply_ends_update_on_exception(self):
        event = MagicMock()
        stream = MagicMock()
        handle = object()

        def failing_op(**kwargs):
            raise RuntimeError("boom")

        task = GraphUpdateTask(
            operation=failing_op,
            kwargs={},
            provider=MagicMock(),
            provider_index=0,
            handle=handle,
            event=event,
        )

        with (
            patch.object(torch.npu, "graph_task_update_begin") as mock_begin,
            patch.object(torch.npu, "graph_task_update_end") as mock_end,
        ):
            with self.assertRaises(RuntimeError):
                task.apply(stream)
            mock_begin.assert_called_once_with(stream, handle)
            mock_end.assert_called_once_with(stream)
            event.record.assert_not_called()
