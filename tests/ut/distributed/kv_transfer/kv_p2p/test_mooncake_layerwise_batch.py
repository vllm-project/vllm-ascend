# SPDX-License-Identifier: Apache-2.0
"""Follow a completion prompt list across the proxy and both V1 schedulers."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import msgspec
import pytest
from fastapi import HTTPException
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.v1.core.sched.output import SchedulerOutput

from examples.disaggregated_prefill_v1 import load_balance_proxy_layerwise_server_example as proxy
from tests.ut.distributed.kv_transfer.kv_p2p.mooncake_layerwise_helpers import (
    assert_receive_result,
    capture_notifications,
    deliver_metadata,
    make_blocks,
    make_decoder_scheduler,
    make_receive_request,
    make_worker,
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


def _producer_plan(params, parent, active):
    scheduler = MooncakeLayerwiseConnectorScheduler.__new__(MooncakeLayerwiseConnectorScheduler)
    scheduler.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_consumer=False))
    scheduler._reqs_need_send_layerwise = {}
    scheduler.need_truncate = True
    scheduler.block_size = [128]
    output = SchedulerOutput.make_empty()
    for index, original in enumerate(active):
        # P indexes the prompts in this POST, independently of their D indices.
        pid = f"cmpl-{parent}-{index}-bbbbbbbb"
        request = _request(pid, params)
        scheduler.get_num_new_matched_tokens(request, 0)
        assert len(request.prompt_token_ids) == 128
        assert request.kv_transfer_params["remote_port"] == 30000 + original
        request.all_token_ids = request._all_token_ids
        scheduler.update_state_after_alloc(request, make_blocks([20 + index]), 0)
        output.scheduled_new_reqs.append(SimpleNamespace(req_id=pid, num_computed_tokens=0))
        output.num_scheduled_tokens[pid] = 128
    return scheduler.build_connector_meta(output).requests


def _check_completions(plans, parent, active, worker, receiver):
    with capture_notifications() as (producer, send):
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
            assert_receive_result(worker, generation)
    assert not worker._recving_metadata and not worker.get_transfer_results().finished_recving


@pytest.mark.parametrize(
    "hits,retry",
    [
        ((False, False), False),
        ((True, False), False),
        ((False, True), False),
        ((True, True), False),
        ((True, False, True, False), False),
        ((False,) * 33, False),
        ((False, True, False), True),
    ],
)
@pytest.mark.parametrize("tokenized", [False, True])
def test_layerwise_batch_preserves_each_decoder_destination(monkeypatch, proxy_state, hits, retry, tokenized):
    prompts = [[i, i + 1] if tokenized else f"prompt {i}" for i in range(len(hits))]
    active = [i for i, hit in enumerate(hits) if not hit]

    scheduler = make_decoder_scheduler()
    worker, receiver = make_worker()
    scheduler.need_truncate = True
    send = AsyncMock(return_value=httpx.Response(200, request=httpx.Request("POST", "http://prefill")))
    monkeypatch.setattr(proxy_state.prefillers[0].client, "post", send)
    attempts = []

    async def decode(post):
        request_id = post.headers["X-Request-Id"]
        attempts.append(request_id)
        # vLLM rejects one shared P/D transfer for a list of prompts.
        params = CompletionRequest.model_validate_json(post.content).kv_transfer_params
        assert set(params) == {proxy.BATCH_KV_TRANSFER_PARAMS}
        children = params[proxy.BATCH_KV_TRANSFER_PARAMS]
        assert set(children) == {f"cmpl-{request_id}-{i}" for i in range(len(hits))}
        if retry and len(attempts) == 1:
            return httpx.Response(503)
        for i, hit in enumerate(hits):
            rid = f"cmpl-{request_id}-{i}-aaaaaaaa"
            request = _request(rid, params, 128 if hit else 0)
            count, load = scheduler.get_num_new_matched_tokens(request, request.num_computed_tokens)
            assert (count, load) == ((0, False) if hit else (128, True))
            scheduler.side_channel_port = 30000 + i
            scheduler.update_state_after_alloc(request, make_blocks([7 + i]), count)
            if hit:
                assert rid not in scheduler._metaserver_futures
                scheduler.request_finished_all_groups(request, ([7 + i],))
        metadata = deliver_metadata(scheduler, worker)
        assert set(metadata.requests) == {f"cmpl-{request_id}-{i}-aaaaaaaa" for i in active}
        assert not worker.get_transfer_results().finished_recving
        registrations = scheduler.executor.messages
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
            outgoing = send.await_args_list[0].kwargs
            assert outgoing["headers"]["X-Request-Id"] == request_id
            prefill = CompletionRequest.model_validate_json(json.dumps(outgoing["json"]))
            assert prefill.prompt == [prompts[i] for i in active]
            if len(active) > 1:
                assert set(prefill.kv_transfer_params) == {proxy.BATCH_KV_TRANSFER_PARAMS}
            else:
                assert prefill.kv_transfer_params["do_remote_decode"]
            plans = _producer_plan(prefill.kv_transfer_params, request_id, active)
            assert len(plans) == len(active)
            _check_completions(plans, request_id, active, worker, receiver)
        else:
            send.assert_not_awaited()
        return httpx.Response(200, content=b'data: {"choices":[{"text":"done"}]}\n\n')

    async def exercise():
        async with httpx.AsyncClient(base_url="http://decoder/v1", transport=httpx.MockTransport(decode)) as client:
            proxy_state.decoders[0].client = client
            request = _http_request({"prompt": prompts, "stream": True})
            response = await proxy._handle_completions("/completions", request)
            assert b"done" in b"".join([chunk async for chunk in response.body_iterator])
        assert len(set(attempts)) == len(attempts) == 1 + retry
        assert not proxy_state.req_data_dict and not proxy_state.metaserver_dispatch_tasks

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
def test_retiring_batch_during_registration(monkeypatch, proxy_state, prompts):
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


@pytest.mark.parametrize(
    "batch",
    [
        None,
        {},
        {"cmpl-parent-0": {"do_remote_decode": True}},
        {"cmpl-parent-1": {}},
        {"cmpl-parent-1": {"do_remote_decode": True, "do_remote_prefill": True}},
        {"cmpl-parent-1": {"do_remote_decode": "false"}},
    ],
)
def test_missing_child_never_uses_top_level_destination(batch):
    scheduler = MooncakeLayerwiseConnectorScheduler.__new__(MooncakeLayerwiseConnectorScheduler)
    request = _request(
        "cmpl-parent-1-aaaaaaaa",
        {"do_remote_decode": True, "remote_block_ids": [[7]], proxy.BATCH_KV_TRANSFER_PARAMS: batch},
    )
    with pytest.raises(ValueError, match="cmpl-parent-1"):
        scheduler.update_state_after_alloc(request, make_blocks([8]), 0)


@pytest.mark.parametrize("pages,drafts", [(1, 1), (2, 0), (2, 1), (3, 2)])
def test_boundary_hit_keeps_aligned_mamba_state_before_speculative_slots(pages, drafts):
    scheduler = make_decoder_scheduler()
    scheduler.need_truncate = True
    scheduler.block_size = [128, 128]
    scheduler._state_groups = frozenset({1})
    request = make_receive_request(tokens=128 * pages + 1)
    count, load = scheduler.get_num_new_matched_tokens(request, 0)
    assert load and count == 128 * pages
    # D allocates N - 1 tokens. The extra state slots are reserved for draft
    # tokens. A zero on an earlier page denotes a null block.
    attention = list(range(1, pages + 1))
    state = [0] * (pages - 1) + [10] + list(range(11, 11 + drafts))
    scheduler.update_state_after_alloc(request, make_blocks(attention, state), count)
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
    producer._get_kv_split_metadata_for_mamba(plan, "req", 1)
    assert plan.planning_error is None
    assert plan.mamba_state_blocks == {1: (20, 10)}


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
