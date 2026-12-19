# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "dynamic_bucket_load_balancer"
# The proxy also imports its sibling dynamic_bucket_load_balancer by name.
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from examples.dynamic_bucket_load_balancer import hybrid_proxy_server as proxy


class DynamicBucketProxyTests(IsolatedAsyncioTestCase):
    async def test_dynamic_bucket_counts_token_id_prompts(self):
        args = SimpleNamespace(enable_dynamic_bucket=True, server_group_threshold=8, max_request_tokens=256)
        # Use the real bucket and server accounting with one server in each group.
        with patch.object(proxy, "global_args", args, create=True):
            state = proxy.ProxyState([("localhost", 8001), ("localhost", 8002)])
            try:
                with patch.object(proxy, "proxy_state", state):
                    for path, data, body_bytes, tokens, server in [
                        ("/completions", {"prompt": [12345] * 5}, 32, 5, 0),
                        ("/completions", {"prompt": [12345] * 5}, 40, 5, 0),
                        ("/completions", {"prompt": [1] * 8}, 28, 8, 1),
                        ("/completions", {"prompt": "hello"}, 32, 8, 1),
                        ("/completions", {"prompt": [[1], [2]]}, 32, 8, 1),
                        ("/chat/completions", {"messages": []}, 28, 7, 0),
                    ]:
                        chosen = await proxy._select_instance(path, data, body_bytes)
                        assert (chosen.priority_score, chosen.server_idx) == (tokens, server)
                        state.release_server(server, chosen.priority_score, chosen.request_id)
                        assert state.infer_servers[server].active_tokens == 0
            finally:
                for backend in state.infer_servers:
                    await backend.client.aclose()
