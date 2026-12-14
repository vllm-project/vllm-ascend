# SPDX-License-Identifier: Apache-2.0
"""Follow a completion prompt list across the proxy and both V1 schedulers."""

import asyncio
import json
from concurrent.futures import Future
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import msgspec
import pytest
from fastapi import HTTPException
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock

from examples.disaggregated_prefill_v1 import load_balance_proxy_layerwise_server_example as proxy
from tests.ut.distributed.kv_transfer.kv_p2p.test_mooncake_layerwise_metaserver_failures import (
    deliver_metadata,
    make_scheduler_worker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as worker_module
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.scheduler import (
    MooncakeLayerwiseConnectorScheduler,
)


@pytest.fixture
def proxy_state(monkeypatch):
    with patch.object(httpx, "AsyncClient"):
        state = proxy.ProxyState([("prefill", 1111)], [("decoder", 2222)])
    monkeypatch.setattr(proxy, "proxy_state", state)
    monkeypatch.setattr(
        proxy, "global_args", SimpleNamespace(host="proxy", port=3333, max_retries=2, retry_delay=0), raising=False
    )
    return state


def _http_request(body):
    return SimpleNamespace(json=AsyncMock(return_value=body), body=AsyncMock(return_value=json.dumps(body).encode()))


def _request(request_id, params, cached=0):
    return SimpleNamespace(
        request_id=request_id,
        kv_transfer_params=params,
        prompt_token_ids=list(range(129)),
        num_prompt_tokens=129,
        _all_token_ids=list(range(129)),
        num_computed_tokens=cached,
    )


def _producer_plan(prefill, parent, active):
    scheduler = MooncakeLayerwiseConnectorScheduler.__new__(MooncakeLayerwiseConnectorScheduler)
    scheduler.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_consumer=False))
    scheduler._reqs_need_send_layerwise = {}
    scheduler.need_truncate = True
    scheduler.block_size = [128]
    output = SimpleNamespace(
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
        scheduled_new_reqs=[],
        scheduled_spec_decode_tokens={},
        num_scheduled_tokens={},
    )
    for index, original in enumerate(active):
        # P indexes the prompts in this POST, independently of their D indices.
        pid = f"cmpl-{parent}-{index}-bbbbbbbb"
        request = _request(pid, json.loads(json.dumps(prefill["kv_transfer_params"])))
        scheduler.get_num_new_matched_tokens(request, 0)
        assert len(request.prompt_token_ids) == 128
        assert request.kv_transfer_params["remote_port"] == 30000 + original
        request.all_token_ids = request._all_token_ids
        scheduler.update_state_after_alloc(request, KVCacheBlocks(([KVCacheBlock(20 + index)],)), 0)
        output.scheduled_new_reqs.append(SimpleNamespace(req_id=pid, num_computed_tokens=0))
        output.num_scheduled_tokens[pid] = 128
    return scheduler.build_connector_meta(output).requests


def _check_completions(plans, parent, active, worker, receiver):
    producer = worker_module.MooncakeLayerwiseConnectorWorker.__new__(worker_module.MooncakeLayerwiseConnectorWorker)
    producer.side_channel_host = "prefill"
    producer.handshake_port = 32000
    producer.timeout = 1
    with patch.object(worker_module, "zmq_ctx") as ctx, patch.object(worker_module, "ensure_zmq_send") as send:
        sock = ctx.return_value.__enter__.return_value
        sock.recv.return_value = b"ACK"
        for original, (pid, plan) in reversed(list(zip(active, plans.items()))):
            external_id = f"cmpl-{parent}-{original}"
            generation = external_id + "-aaaaaaaa"
            assert plan.remote_external_request_id == external_id
            assert plan.remote_request_id == generation
            assert plan.remote_block_ids == [[7 + original]]
            plan.trans_count = [1]
            producer.send_done_send_signal(pid, plan, 0)
            message = msgspec.msgpack.decode(send.call_args.args[1], type=tuple)
            assert (message[1], message[4]) == (external_id, generation)
            receiver.update_done_task(receiver._notification_request_id(message), message[2], message[3])
            results = worker.get_transfer_results()
            assert results.finished_recving == {generation}
            assert not results.failed_recving
    assert not worker._recving_metadata and not worker.get_transfer_results().finished_recving


@pytest.mark.parametrize(
    "hits", [(False, False), (True, False), (False, True), (True, True), (True, False, True, False), (False,) * 33]
)
@pytest.mark.parametrize("tokenized", [False, True])
def test_legacy_batch_preserves_each_decoder_destination(monkeypatch, proxy_state, hits, tokenized):
    prompts = [[i, i + 1] if tokenized else f"prompt {i}" for i in range(len(hits))]
    active = [i for i, hit in enumerate(hits) if not hit]

    scheduler, worker, receiver, _, client = make_scheduler_worker(None, allocate=False)
    scheduler.need_truncate = True
    registrations = []
    send = AsyncMock()
    monkeypatch.setattr(proxy, "send_request_to_service", send)

    def submit(function, *, url, message):
        registrations.append(message)
        return Future()

    scheduler.executor.submit = submit

    async def decode(client, api, body, *, request_id, **kwargs):
        # An older proxy only negotiates the original grouped registration.
        body["kv_transfer_params"].pop("use_prefill_claim")
        for i, hit in enumerate(hits):
            rid = f"cmpl-{request_id}-{i}-aaaaaaaa"
            request = _request(rid, body["kv_transfer_params"], 128 if hit else 0)
            count, load = scheduler.get_num_new_matched_tokens(request, request.num_computed_tokens)
            assert (count, load) == ((0, False) if hit else (128, True))
            scheduler.side_channel_port = 30000 + i
            scheduler.update_state_after_alloc(request, KVCacheBlocks(([KVCacheBlock(7 + i)],)), count)
            if hit:
                assert rid not in scheduler._metaserver_futures
                scheduler.request_finished_all_groups(request, ([7 + i],))
        metadata = deliver_metadata(scheduler, worker)
        assert set(metadata.requests) == {f"cmpl-{request_id}-{i}-aaaaaaaa" for i in active}
        assert not worker.get_transfer_results().finished_recving
        assert len(registrations) == len(hits)
        assert ["remote_block_ids" in msg for msg in registrations] == [not hit for hit in hits]

        # D has 32 registration threads. Waiting for all siblings here deadlocks larger batches.
        slots = asyncio.Semaphore(32)

        async def register(message):
            async with slots:
                return await proxy.metaserver(_http_request(message))

        pending = [register(m) for m in reversed(registrations)]
        await asyncio.wait_for(asyncio.gather(*pending, register(registrations[0])), timeout=3)
        if active:
            send.assert_awaited_once()
            prefill = send.await_args_list[0].args[3]
            assert prefill["prompt"] == [prompts[i] for i in active]
            plans = _producer_plan(prefill, request_id, active)
            assert len(plans) == len(active)
            _check_completions(plans, request_id, active, worker, receiver)
        else:
            send.assert_not_awaited()
        yield b'data: {"choices":[{"text":"done"}]}\n\n'

    async def exercise():
        monkeypatch.setattr(proxy, "stream_service_response_with_retry", decode)
        response = await proxy._handle_completions("/completions", _http_request({"prompt": prompts, "stream": True}))
        assert b"done" in b"".join([chunk async for chunk in response.body_iterator])
        assert not proxy_state.req_data_dict and not proxy_state.metaserver_dispatch_tasks

    with closing(client):
        asyncio.run(exercise())


@pytest.mark.parametrize(
    "retries", [("recomputed",), ("http",), ("read",), ("partial",), ("interrupted",), ("interrupted", "recomputed")]
)
def test_decoder_retry_replaces_prefill_destinations(monkeypatch, proxy_state, retries):
    send = AsyncMock()
    monkeypatch.setattr(proxy, "send_request_to_service", send)
    parents = []

    class InterruptedResponse(httpx.AsyncByteStream):
        async def __aiter__(self):
            if retries[0] == "interrupted":
                # A complete frame from the failed attempt must not seed the final document.
                yield b'data: {"id":"old","choices":[{"text":"stale"}]}\n\n'
            else:
                yield b'{"choices":['
            raise httpx.ReadError("partial response")

    async def decode(post):
        parent = post.headers["X-Request-Id"]
        parents.append(parent)
        if len(parents) > 1:
            with pytest.raises(HTTPException) as error:
                await proxy.metaserver(_http_request({"request_id": f"cmpl-{parents[-2]}-0"}))
            assert error.value.status_code == 404
        msg = {"request_id": f"cmpl-{parent}-0", "remote_request_id": f"generation-{len(parents)}"}
        await asyncio.gather(*(proxy.metaserver(_http_request(msg)) for _ in range(2)))
        if len(parents) <= len(retries):
            retry = retries[len(parents) - 1]
            if retry == "http":
                return httpx.Response(503)
            if retry in ("partial", "interrupted"):
                return httpx.Response(200, stream=InterruptedResponse())
            if retry == "read":
                raise httpx.ReadError("response lost")
            return httpx.Response(200, json={"id": "first", "choices": [{"text": "!", "stop_reason": "recomputed"}]})
        return httpx.Response(200, json={"id": "final", "choices": [{"text": "done"}]})

    async def exercise():
        async with httpx.AsyncClient(base_url="http://decoder/v1", transport=httpx.MockTransport(decode)) as client:
            proxy_state.decoders[0].client = client
            response = await proxy._handle_completions("/completions", _http_request({"prompt": "hello"}))
            resumed = "recomputed" in retries
            assert json.loads(response.body) == {
                "id": "first" if resumed else "final",
                "choices": [{"text": "!done" if resumed else "done"}],
            }
        assert len(set(parents)) == len(parents) == len(retries) + 1
        prefills = [call.args[3] for call in send.await_args_list]
        assert [p["prompt"] for p in prefills] == ["hello"] * len(retries) + ["hello!" if resumed else "hello"]
        assert [p["kv_transfer_params"]["remote_request_id"] for p in prefills] == [
            f"generation-{i + 1}" for i in range(len(parents))
        ]
        assert not proxy_state.req_data_dict and not proxy_state.metaserver_dispatch_tasks

    asyncio.run(exercise())


@pytest.mark.parametrize("prompts", [["a"], ["a", "b"]], ids=["queued", "waiting-for-sibling"])
def test_retiring_legacy_batch_during_registration(monkeypatch, proxy_state, prompts):
    send = AsyncMock()
    monkeypatch.setattr(proxy, "send_request_to_service", send)

    async def exercise():
        body = {"prompt": prompts}
        ids = proxy.get_api_request_ids("/completions", "parent", body)
        proxy_state.register_request_batch("parent", ids, body, 2, "/completions")
        task = asyncio.create_task(proxy.metaserver(_http_request({"request_id": ids[0]})))
        await asyncio.sleep(0)
        assert ids[0] in proxy_state.metaserver_params["parent"] and not task.done()
        await proxy_state.cleanup_request_batch("parent")
        if len(prompts) == 1:
            assert await asyncio.wait_for(task, timeout=1) == {"status": "ok"}
            send.assert_awaited_once()
        else:
            with pytest.raises(HTTPException) as error:
                await asyncio.wait_for(task, timeout=1)
            assert error.value.status_code == 404
            send.assert_not_awaited()
        assert not proxy_state.req_to_prefiller

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", [httpx.ConnectError, httpx.ReadTimeout])
def test_prefill_only_retries_before_dispatch(monkeypatch, proxy_state, failure):
    async def exercise():
        rid = "cmpl-parent-0"
        proxy_state.register_request_batch("parent", [rid], {"prompt": "test"}, 4, "/completions")
        post = AsyncMock(
            side_effect=[
                failure("first"),
                failure("second"),
                httpx.Response(200, request=httpx.Request("POST", "http://p")),
            ]
        )
        monkeypatch.setattr(proxy_state.prefillers[0].client, "post", post)
        msg = _http_request({"request_id": rid, "remote_request_id": rid + "-aaaaaaaa"})
        with pytest.raises(HTTPException) as error:
            await proxy.metaserver(msg)
        assert error.value.status_code == 502
        if failure is httpx.ConnectError:
            assert post.await_count == 2
            assert await proxy.metaserver(msg) == {"status": "ok"}
            assert post.await_count == 3
        else:
            with pytest.raises(HTTPException, match="502"):
                await proxy.metaserver(msg)
            post.assert_awaited_once()

    asyncio.run(exercise())


@pytest.mark.parametrize("batch", [None, {}, {"cmpl-parent-0": {"do_remote_decode": True}}, {"cmpl-parent-1": {}}])
def test_missing_child_never_uses_top_level_destination(batch):
    scheduler = MooncakeLayerwiseConnectorScheduler.__new__(MooncakeLayerwiseConnectorScheduler)
    request = _request(
        "cmpl-parent-1-aaaaaaaa",
        {"do_remote_decode": True, "remote_block_ids": [[7]], proxy.BATCH_KV_TRANSFER_PARAMS: batch},
    )
    with pytest.raises(ValueError, match="cmpl-parent-1"):
        scheduler.update_state_after_alloc(request, KVCacheBlocks(([KVCacheBlock(8)],)), 0)


@pytest.mark.parametrize("pages,drafts", [(1, 1), (2, 0), (2, 1), (3, 2)])
def test_boundary_hit_keeps_aligned_mamba_state_before_speculative_slots(pages, drafts):
    scheduler, _, _, request, client = make_scheduler_worker(None, allocate=False)
    scheduler.need_truncate = True
    scheduler.block_size = [128, 128]
    scheduler._state_groups = frozenset({1})
    request.prompt_token_ids = list(range(128 * pages + 1))
    count, load = scheduler.get_num_new_matched_tokens(request, 0)
    assert load and count == 128 * pages
    # D allocates N - 1 tokens. The extra state slots are reserved for draft
    # tokens. A zero on an earlier page denotes a null block.
    attention = list(range(1, pages + 1))
    state = [0] * (pages - 1) + [10] + list(range(11, 11 + drafts))
    blocks = KVCacheBlocks(tuple([KVCacheBlock(i) for i in group] for group in (attention, state)))
    with closing(client):
        scheduler.update_state_after_alloc(request, blocks, count)
        message = scheduler.executor.kwargs["message"]
    assert message["remote_block_ids"] == (attention, state)

    producer = worker_module.MooncakeLayerwiseConnectorWorker.__new__(worker_module.MooncakeLayerwiseConnectorWorker)
    producer.tp_size, producer.tp_rank = 1, 0
    producer.block_size = [128, 128]
    producer.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(mamba_cache_mode="align", enable_prefix_caching=True),
        speculative_config=SimpleNamespace(num_speculative_tokens=1),
    )
    metadata = worker_module.MooncakeLayerwiseConnectorMetadata()
    local = [0] * (pages - 1) + [20, 21]
    metadata.add_new_req("req", [attention, local], message, chunk_finish=True, prompt_len=count)
    plan = metadata.requests["req"]
    producer._get_kv_split_metadata_for_mamba(plan, 0, "req", 1)
    assert plan.planning_error is None
    assert plan.mamba_state_blocks == {1: (20, 10)}


@pytest.mark.parametrize(
    "failure",
    ["retired", "unavailable", "transient", "after_claim", "queued", "stuck", "abandon", "late_abort", "lost_post"],
)
def test_prefill_destination_has_one_owner(monkeypatch, proxy_state, failure):
    """Run the D client and the async proxy on opposite sides of an HTTP transport."""
    parent = "batch"
    ids = ["cmpl-batch-0", "cmpl-batch-1"]
    proxy_state.register_request_batch(parent, ids, {"prompt": ["first", "second"]}, 4, "/completions")
    attempts: list[str] = []
    claim = {"claim_id": "first"}
    polled = asyncio.Event()
    acknowledgements: list[dict] = []
    monkeypatch.setattr(proxy, "PREFILL_CLAIM_TIMEOUT", 0 if failure == "stuck" else 5)
    monkeypatch.setattr(proxy, "REGISTRATION_POLL_INTERVAL", 0.1)

    async def prefill(post):
        data = json.loads(post.content)
        # D has not admitted the first prompt. Only the second can proceed.
        assert data["prompt"] == ["second"] and "remote_block_ids" not in data["kv_transfer_params"]
        token = data["kv_transfer_params"]["prefill_claim"]
        assert token not in attempts and post.headers["X-Request-Id"] == token
        attempts.append(token)
        if failure == "queued":
            # P is still processing the API request when D first polls.
            await polled.wait()
        if failure == "stuck":
            await asyncio.Event().wait()
        if failure == "unavailable" or (failure == "transient" and len(attempts) == 1):
            return httpx.Response(503)
        if len(attempts) == 2:
            with pytest.raises(HTTPException, match="410"):
                await proxy.metaserver(_http_request(dict(claim, prefill_claim=attempts[0])))
        claim["prefill_claim"] = token
        destination = await proxy.metaserver(_http_request(claim))
        assert destination["remote_block_ids"] == [[8]]
        assert await proxy.metaserver(_http_request(claim)) == destination
        with pytest.raises(HTTPException, match="410"):
            await proxy.metaserver(_http_request(dict(claim, claim_id="other")))
        if failure == "lost_post":
            await asyncio.Event().wait()
        if failure == "abandon":
            await proxy.metaserver(_http_request(dict(claim, abandon=True)))
        reason = "abort" if failure == "late_abort" else "length"
        return httpx.Response(503 if failure == "after_claim" else 200, json={"choices": [{"finish_reason": reason}]})

    async def register(msg):
        if msg.get("received"):
            acknowledgements.append(msg)
            if len(acknowledgements) == 1:
                return httpx.Response(503)
        reply = await proxy.metaserver(_http_request(msg))
        if isinstance(reply, dict):
            return httpx.Response(200, json=reply)
        if reply.status_code == 202 and failure == "queued":
            polled.set()
        elif reply.status_code == 202:
            # D's HTTP response can end in abort or error before the P
            # scheduler relinquishes a destination. Only the worker knows
            # whether the transfer completed.
            await proxy_state.cleanup_request_batch(parent)
            if failure == "late_abort":
                await proxy.metaserver(_http_request(dict(claim, abandon=True)))
            else:
                receiver.update_done_task((ids[1], req.request_id), 1, "prefill:32000")
                result = worker.get_transfer_results()
                assert result.finished_recving == {req.request_id}
                scheduler.update_connector_output(result)
        return httpx.Response(reply.status_code, content=reply.body)

    def service(post):
        return asyncio.run_coroutine_threadsafe(register(json.loads(post.content)), loop).result(timeout=3)

    scheduler, worker, receiver, req, client = make_scheduler_worker(service, allocate=False)

    async def run():
        if failure == "retired":
            await proxy_state.cleanup_request_batch(parent)
        async with httpx.AsyncClient(base_url="http://p/v1", transport=httpx.MockTransport(prefill)) as http:
            proxy_state.prefillers[0].client = http
            await asyncio.to_thread(scheduler.executor.run)
            await proxy_state.cleanup_request_batch(parent)
            await asyncio.gather(*proxy_state.prefill_tasks, return_exceptions=True)
            assert not proxy_state.registrations and not proxy_state.prefill_tickets
            load = next(iter(proxy_state.scheduler.prefillers.values()))
            assert load.active_tokens == load.active_kv_cache == 0

    with closing(asyncio.new_event_loop()) as loop, closing(client):
        req.request_id = ids[1] + "-aaaaaaaa"
        req.kv_transfer_params["use_prefill_claim"] = True
        scheduler.update_state_after_alloc(req, KVCacheBlocks(([KVCacheBlock(8)],)), 128)
        deliver_metadata(scheduler, worker)
        loop.run_until_complete(asyncio.wait_for(run(), timeout=5))
        metadata = deliver_metadata(scheduler, worker)
        assert len(attempts) == {"retired": 0, "unavailable": 2, "transient": 2}.get(failure, 1)
        if failure == "lost_post":
            assert len(acknowledgements) == 2 and acknowledgements[0] == acknowledgements[1]
        if failure in ("retired", "unavailable", "stuck", "abandon", "late_abort"):
            assert metadata.metaserver_errors == {req.request_id: True}
            result = worker.get_transfer_results()
            assert result.failed_recving == result.finished_recving == {req.request_id}
        else:
            assert not metadata.metaserver_errors
            if failure in ("transient", "queued"):
                assert not worker.get_transfer_results().finished_recving
                receiver.update_done_task((ids[1], req.request_id), 1, "prefill:32000")
                assert worker.get_transfer_results().finished_recving == {req.request_id}
        assert not worker._recving_metadata


@pytest.mark.parametrize("case", ["lost", "expired", "exhausted", "cancel", "rejected", "abort_immediately"])
def test_prefill_claim_does_not_block_scheduler(case):
    calls = []

    def claim(post):
        message = json.loads(post.content)
        calls.append(message)
        if message.get("abandon"):
            return httpx.Response(200, json={})
        if case == "exhausted" or (case == "lost" and len(calls) == 1):
            raise httpx.ReadError("lost reply")
        body = {"do_remote_decode": True, "remote_cached_tokens": 0, "remote_block_ids": [[7]]}
        return httpx.Response(410 if case == "expired" else 200, json=body)

    scheduler, _, _, _, client = make_scheduler_worker(claim, allocate=False)
    params = {"prefill_claim": "ticket", "metaserver": "http://proxy/v1/metaserver"}
    req = _request("cmpl-parent-0-aaaaaaaa", params)
    req.abort_immediately = case == "abort_immediately"
    with closing(client):
        if case == "rejected":
            with patch.object(scheduler.executor, "submit", side_effect=RuntimeError("rejected")):
                scheduler.on_new_request(req)
            assert scheduler.get_num_new_matched_tokens(req, 0) == (0, False)
            assert not calls and not scheduler._prefill_claims
            return
        scheduler.on_new_request(req)
        if req.abort_immediately:
            scheduler.request_finished(req, [])
            assert not calls and not hasattr(scheduler.executor, "future")
            return
        # A full P queue can defer the first cache lookup past D's read
        # timeout. Acquisition must already run while waiting for a slot.
        assert req.request_id in scheduler._prefill_claims
        if case != "cancel":
            assert scheduler.get_num_new_matched_tokens(req, 0) == (None, False)
        scheduler.executor.run()
        assert scheduler.get_num_new_matched_tokens(req, 0) == (0, False)
        if case == "cancel":
            scheduler.request_finished(req, [])
            scheduler.executor.run()
        else:
            scheduler.update_state_after_alloc(req, KVCacheBlocks(([KVCacheBlock(20)],)), 0)
            assert (req.request_id in scheduler._reqs_need_send_layerwise) == (case == "lost")
            if case == "lost":
                assert len(calls) == 2
                scheduler.vllm_config.kv_transfer_config.is_kv_consumer = False
                req.all_token_ids = req._all_token_ids
                output = SimpleNamespace(
                    scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
                    scheduled_new_reqs=[SimpleNamespace(req_id=req.request_id, num_computed_tokens=0)],
                    scheduled_spec_decode_tokens={},
                    num_scheduled_tokens={req.request_id: 129},
                )
                meta = scheduler.build_connector_meta(output)
                assert meta.requests[req.request_id].remote_block_ids == [[7]]
        assert len({msg["claim_id"] for msg in calls}) == 1
        assert bool(calls[-1].get("abandon")) == (case in ("exhausted", "cancel"))
        assert not scheduler._prefill_claims


def test_legacy_prefiller_fallback_fences_unclaimed_ticket(proxy_state):
    msg = {
        "request_id": "cmpl-parent-0",
        "remote_request_id": "generation",
        "use_prefill_claim": True,
        "do_remote_decode": True,
        "remote_block_ids": [[7]],
    }
    proxy_state.register_request_batch("parent", [msg["request_id"]], {"prompt": "text"}, 4, "/completions")
    attempts = []

    async def prefill(post):
        attempts.append(json.loads(post.content)["kv_transfer_params"])
        if len(attempts) == 2:
            assert post.headers["X-Request-Id"] == "parent"
            with pytest.raises(HTTPException, match="410"):
                await proxy.metaserver(_http_request(dict(attempts[0], claim_id="late")))
        return httpx.Response(200, json={"choices": [{"finish_reason": "length"}]})

    async def run():
        async with httpx.AsyncClient(base_url="http://p/v1", transport=httpx.MockTransport(prefill)) as client:
            proxy_state.prefillers[0].client = client
            assert await proxy.metaserver(_http_request(msg)) == {"status": "ok"}

    asyncio.run(run())
    assert len(attempts) == 2 and attempts[1] == msg
    assert "remote_block_ids" not in attempts[0]


@pytest.mark.parametrize(
    "body",
    [
        {"n": 2, "prompt": "text"},
        {"prompt_embeds": ["one", "two"]},
        {"prompt": "text", "prompt_embeds": "one"},
    ],
)
def test_unmapped_children_do_not_reach_decode_only_backend(proxy_state, body):
    response = asyncio.run(proxy._handle_completions("/completions", _http_request(body)))
    assert response.status_code == 400 and not proxy_state.req_data_dict
