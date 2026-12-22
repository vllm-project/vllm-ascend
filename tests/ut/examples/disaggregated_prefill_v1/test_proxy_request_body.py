# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import asyncio
import unittest

from starlette.requests import Request
from starlette.types import Message

from examples.disaggregated_prefill_v1 import (
    load_balance_proxy_layerwise_server_example as layerwise,
)
from examples.disaggregated_prefill_v1 import (
    load_balance_proxy_server_example as standard,
)


def _request(*messages):
    queue: asyncio.Queue[Message] = asyncio.Queue()
    for message in messages:
        queue.put_nowait(message)

    async def receive():
        # Let both consumers run between ASGI body fragments.
        await asyncio.sleep(0)
        return await queue.get()

    return Request({"type": "http"}, receive)


class TestProxyRequestBody(unittest.IsolatedAsyncioTestCase):
    async def test_preserves_middle_fragment(self):
        async def handler(request):
            return await request.json()

        for proxy in (standard, layerwise):
            with self.subTest(proxy=proxy.__name__):
                request = _request(
                    {"type": "http.request", "body": b'{"prompt":"', "more_body": True},
                    {"type": "http.request", "body": b"keep me", "more_body": True},
                    {"type": "http.request", "body": b'"}'},
                )
                data = await asyncio.wait_for(proxy.with_cancellation(handler)(request=request), 1)
                self.assertEqual(data, {"prompt": "keep me"})

    async def test_disconnect_during_upload_skips_handler(self):
        async def handler(request):
            self.fail("Incomplete request reached the handler")

        for proxy in (standard, layerwise):
            with self.subTest(proxy=proxy.__name__):
                request = _request(
                    {"type": "http.request", "body": b'{"prompt":', "more_body": True},
                    {"type": "http.disconnect"},
                )
                self.assertIsNone(await asyncio.wait_for(proxy.with_cancellation(handler)(request=request), 1))
