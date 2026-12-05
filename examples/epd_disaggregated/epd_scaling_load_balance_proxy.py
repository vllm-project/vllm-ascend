# Adapted from https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py

# SPDX-License-Identifier: Apache-2.0
#
# Tutorial: Using the EPD Load Balance Proxy Server Example
#
# This proxy server is designed to distribute requests between multiple
# "encoder", "pd", "prefiller" and "decoder" backend servers for large language model inference.
# It is useful for scaling out inference workloads and balancing load across
# multiple backend instances.
#
# Features:
# - Load balances multimodal requests to multiple encoder, pd, prefiller and decoder servers.
# - Supports OpenAI-compatible /v1/completions and /v1/chat/completions endpoints.
# - Streams responses from backend servers to clients.
#
# Prerequisites:
# - Python 3.8+
# - Install dependencies:
#     pip install fastapi<0.124.0 httpx uvicorn vllm
#
# python epd_scaling_load_balance_proxy.py \
#     --host 127.0.0.1 --port 8001 \
#     --model-path /model_weights \
#     --visible-devices 0 1 2 3 4 5 6 \
#     --encode-threshold 1000 \
#     --pd-threshold 1000 \
#     --scale-interval 0.5 \
#     --deployment-mode e-pd
#
# For more details, see the code and comments in this file.


import argparse
import asyncio
import base64
import functools
import heapq
import io
import ipaddress
import json
import math
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from cluster_manager import ClusterManager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
from vllm.logger import init_logger

logger = init_logger(__name__)

# Add uvloop for faster event loop if available
try:
    import uvloop

    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass


class ServerState:
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.url = f"http://{host}:{port}/v1"
        try:
            ip = ipaddress.ip_address(self.host)
            if isinstance(ip, ipaddress.IPv6Address):
                self.url = f"http://[{host}]:{port}/v1"
        except Exception:
            pass
        self.client = httpx.AsyncClient(
            timeout=None,
            base_url=self.url,
            limits=httpx.Limits(max_connections=100000, max_keepalive_connections=100000),
        )
        self.active_tokens = 0
        self.active_kv_cache = 0
        # Explicit in-flight request counter. active_tokens is only an estimate of
        # workload and can be 0 for a live request (e.g. plain-text chat content is
        # skipped by calculate_messages_size), so scale-in must never rely on it
        # alone to decide whether an instance is idle.
        self.active_requests = 0
        # True when the instance was explicitly retired via /instances/remove.
        # Autoscaling must never resurrect such an instance: it is being drained
        # on purpose, not paused because of a temporary load dip.
        self.retiring = False
        self.aborted_requests = set()
        self.status = "working"  # could be "working" or "unhealthy"
        # Monotonic birth stamp. Model initialization is expensive, so
        # cluster_manager uses this to enforce --scale-cooldown before allowing a
        # freshly scaled-out instance to be scaled in again.
        self.started_at = time.monotonic()

    def __eq__(self, other):
        self_host = self.host.replace("localhost", "0.0.0.0").replace("127.0.0.1", "0.0.0.0")
        other_host = other.host.replace("localhost", "0.0.0.0").replace("127.0.0.1", "0.0.0.0")
        return self_host == other_host and str(self.port) == str(other.port)

    def __hash__(self):
        self_host = self.host.replace("localhost", "0.0.0.0").replace("127.0.0.1", "0.0.0.0")
        return hash((self_host, str(self.port)))

    def __repr__(self):
        return f"{self.host}:{self.port}"


@dataclass
class InstanceType:
    ENCODE: str = "encode"
    PREFILL: str = "prefill"
    DECODE: str = "decode"
    PD: str = "pd"


class DeploymentMode:
    EPD = "e-p-d"
    E_DISAGG = "e-pd"
    PD_DISAGG = "p-d"
    # Active instance types for each deployment mode
    ACTIVE_TYPES = {
        EPD: [InstanceType.ENCODE, InstanceType.PREFILL, InstanceType.DECODE],
        E_DISAGG: [InstanceType.ENCODE, InstanceType.PD],
        PD_DISAGG: [InstanceType.PREFILL, InstanceType.DECODE],
    }

    @staticmethod
    def detect(args):
        has_e = bool(args.encoder_hosts)
        has_p = bool(args.prefiller_hosts)
        has_d = bool(args.decoder_hosts)
        has_pd = bool(args.pd_hosts)
        if has_e and has_p and has_d:
            return DeploymentMode.EPD
        if has_e and has_pd:
            return DeploymentMode.E_DISAGG
        if has_p and has_d:
            return DeploymentMode.PD_DISAGG
        raise ValueError(
            f"Cannot determine deployment mode from: encoder={has_e}, prefiller={has_p}, decoder={has_d}, pd={has_pd}"
        )


class ProxyState:
    def __init__(self, prefiller_instances, decoder_instances, encoder_instances=None, pd_instances=None):
        self.prefillers: list[ServerState] = [ServerState(h, p) for h, p in prefiller_instances]
        self.decoders: list[ServerState] = [ServerState(h, p) for h, p in decoder_instances]
        self.encoders: list[ServerState] = [ServerState(h, p) for h, p in (encoder_instances or [])]
        self.pds: list[ServerState] = [ServerState(h, p) for h, p in pd_instances]

        self.req_to_prefiller = {}
        self.req_id_lock = asyncio.Lock()
        self.instances_lock = asyncio.Lock()

        self.prefiller_heap = [(s.active_tokens, id(s), s) for s in self.prefillers]
        self.decoder_heap = [(s.active_tokens, id(s), s) for s in self.decoders]
        self.encoder_heap = [(s.active_tokens, id(s), s) for s in self.encoders]
        self.pd_heap = [(s.active_tokens + s.active_kv_cache * 0.3, id(s), s) for s in self.pds]

        heapq.heapify(self.prefiller_heap)
        heapq.heapify(self.decoder_heap)
        heapq.heapify(self.encoder_heap)
        heapq.heapify(self.pd_heap)

        self.req_id_future = {}
        self.req_data_dict = {}

    def _rebuild_encoder_heap(self):
        """Rebuild encoder min-heap (call after adding/removing instances).

        Priorities are recomputed from the *current* workload instead of being reset
        to zero, and instances that are draining are left out of the dispatch queue.
        """
        self.encoder_heap = [(s.active_tokens, id(s), s) for s in self.encoders if s.status == "working"]
        heapq.heapify(self.encoder_heap)

    def _rebuild_prefiller_heap(self):
        """Rebuild prefiller min-heap (call after adding/removing instances)."""
        self.prefiller_heap = [
            (s.active_tokens + s.active_kv_cache * 0.3, id(s), s)
            for s in self.prefillers
            if s.status == "working"
        ]
        heapq.heapify(self.prefiller_heap)

    def _rebuild_decoder_heap(self):
        """Rebuild decoder min-heap (call after adding/removing instances)."""
        self.decoder_heap = [(s.active_tokens, id(s), s) for s in self.decoders if s.status == "working"]
        heapq.heapify(self.decoder_heap)

    def _rebuild_pd_heap(self):
        """Rebuild pd min-heap (call after adding/removing instances)."""
        self.pd_heap = [
            (s.active_tokens + s.active_kv_cache * 0.3, id(s), s) for s in self.pds if s.status == "working"
        ]
        heapq.heapify(self.pd_heap)

    async def add_instances(self, instance_type: str, instances: list["ServerState"]):
        """Dynamically add backend instances, auto-deduplicate and rebuild the corresponding heap."""
        async with self.instances_lock:
            if instance_type == InstanceType.ENCODE:
                target = self.encoders
            elif instance_type == InstanceType.PREFILL:
                target = self.prefillers
            elif instance_type == InstanceType.DECODE:
                target = self.decoders
            elif instance_type == InstanceType.PD:
                target = self.pds
            else:
                return []

            added = []
            for inst in instances:
                if inst not in target:
                    target.append(inst)
                    added.append(inst)

            if instance_type == InstanceType.ENCODE:
                self._rebuild_encoder_heap()
            elif instance_type == InstanceType.PREFILL:
                self._rebuild_prefiller_heap()
            elif instance_type == InstanceType.DECODE:
                self._rebuild_decoder_heap()
            elif instance_type == InstanceType.PD:
                self._rebuild_pd_heap()
            return added

    def get_instances(self, instance_type: str) -> list["ServerState"]:
        """Return the live instance list for an instance type."""
        if instance_type == InstanceType.ENCODE:
            return self.encoders
        if instance_type == InstanceType.PREFILL:
            return self.prefillers
        if instance_type == InstanceType.DECODE:
            return self.decoders
        if instance_type == InstanceType.PD:
            return self.pds
        return []

    def remove_from_dispatch(self, instance_type: str, server: "ServerState") -> None:
        """Drop an instance from its dispatch heap without touching the instance list."""
        if instance_type == InstanceType.ENCODE:
            self.encoder_heap = [(p, i, s) for p, i, s in self.encoder_heap if s is not server]
            heapq.heapify(self.encoder_heap)
        elif instance_type == InstanceType.PREFILL:
            self.prefiller_heap = [(p, i, s) for p, i, s in self.prefiller_heap if s is not server]
            heapq.heapify(self.prefiller_heap)
        elif instance_type == InstanceType.DECODE:
            self.decoder_heap = [(p, i, s) for p, i, s in self.decoder_heap if s is not server]
            heapq.heapify(self.decoder_heap)
        elif instance_type == InstanceType.PD:
            self.pd_heap = [(p, i, s) for p, i, s in self.pd_heap if s is not server]
            heapq.heapify(self.pd_heap)

    async def remove_instances(self, instance_type: str, instances: list["ServerState"]):
        """Dynamically remove backend instances and rebuild the corresponding heap."""
        async with self.instances_lock:
            if instance_type == InstanceType.ENCODE:
                target = self.encoders
            elif instance_type == InstanceType.PREFILL:
                target = self.prefillers
            elif instance_type == InstanceType.DECODE:
                target = self.decoders
            elif instance_type == InstanceType.PD:
                target = self.pds
            else:
                return []

            removed = []
            to_remove = set(instances)
            for inst in list(target):
                if inst in to_remove:
                    target.remove(inst)
                    removed.append(inst)

            if instance_type == InstanceType.ENCODE:
                self._rebuild_encoder_heap()
            elif instance_type == InstanceType.PREFILL:
                self._rebuild_prefiller_heap()
            elif instance_type == InstanceType.DECODE:
                self._rebuild_decoder_heap()
            elif instance_type == InstanceType.PD:
                self._rebuild_pd_heap()
            return removed

    def _update_pd_priority(self, server: "ServerState"):
        priority = server.active_tokens + server.active_kv_cache * 0.3
        self.pd_heap = [(p, i, s) for p, i, s in self.pd_heap if s is not server]
        if server.status == "working" and server in self.pds:
            heapq.heappush(self.pd_heap, (priority, id(server), server))  # type: ignore[misc]

    def _update_prefiller_priority(self, server: "ServerState"):
        priority = server.active_tokens + server.active_kv_cache * 0.3
        self.prefiller_heap = [(p, i, s) for p, i, s in self.prefiller_heap if s is not server]
        if server.status == "working" and server in self.prefillers:
            heapq.heappush(self.prefiller_heap, (priority, id(server), server))  # type: ignore[misc]

    def _update_decoder_priority(self, server: "ServerState"):
        priority = server.active_tokens
        self.decoder_heap = [(p, i, s) for p, i, s in self.decoder_heap if s is not server]
        if server.status == "working" and server in self.decoders:
            heapq.heappush(self.decoder_heap, (priority, id(server), server))

    def _update_encoder_priority(self, server: "ServerState"):
        priority = server.active_tokens
        self.encoder_heap = [(p, i, s) for p, i, s in self.encoder_heap if s is not server]
        if server.status == "working" and server in self.encoders:
            heapq.heappush(self.encoder_heap, (priority, id(server), server))

    def abort_pd_request(self, server: "ServerState", request_id):
        server.aborted_requests.add(request_id)

    def acquire_aborted_pd_requests(self, server: "ServerState"):
        aborted_requests = server.aborted_requests.copy()
        server.aborted_requests.clear()
        return aborted_requests

    def abort_prefiller_request(self, server: "ServerState", request_id):
        server.aborted_requests.add(request_id)

    def acquire_aborted_prefiller_requests(self, server: "ServerState"):
        aborted_requests = server.aborted_requests.copy()
        server.aborted_requests.clear()
        return aborted_requests

    async def next_req_id(self):
        async with self.req_id_lock:
            return str(uuid.uuid4())

    def select_pd(self, token_count):
        if not self.pd_heap:
            raise RuntimeError("No pd servers available")
        _, _, server = heapq.heappop(self.pd_heap)
        server.active_tokens += token_count
        server.active_kv_cache += token_count
        server.active_requests += 1
        self._update_pd_priority(server)
        return server

    def release_pd(self, server: "ServerState", token_count):
        server.active_tokens -= token_count
        # select_pd() credits both counters, so both must be released here.
        # Otherwise the scheduling priority (which weights active_kv_cache)
        # drifts upwards forever and no longer reflects live load.
        if server.active_kv_cache > 0:
            server.active_kv_cache -= token_count
        server.active_requests = max(0, server.active_requests - 1)
        self._update_pd_priority(server)

    def select_prefiller(self, token_count):
        if not self.prefiller_heap:
            raise RuntimeError("No prefiller servers available")
        _, _, server = heapq.heappop(self.prefiller_heap)
        server.active_tokens += token_count
        server.active_kv_cache += token_count
        server.active_requests += 1
        self._update_prefiller_priority(server)
        return server

    def release_prefiller(self, server: "ServerState", token_count):
        server.active_tokens -= token_count
        server.active_requests = max(0, server.active_requests - 1)
        self._update_prefiller_priority(server)

    def release_prefiller_kv(self, server: "ServerState", token_count):
        if server.active_kv_cache > 0:
            server.active_kv_cache -= token_count
        self._update_prefiller_priority(server)

    def select_decoder(self, token_count):
        if not self.decoder_heap:
            raise RuntimeError("No decoder servers available")
        _, _, server = heapq.heappop(self.decoder_heap)
        server.active_tokens += token_count
        server.active_requests += 1
        self._update_decoder_priority(server)
        return server

    def release_decoder(self, server: "ServerState", token_count):
        server.active_tokens -= token_count
        server.active_requests = max(0, server.active_requests - 1)
        self._update_decoder_priority(server)

    def select_encoder(self, token_count):
        if not self.encoder_heap:
            raise RuntimeError("No encoder servers available")
        _, _, server = heapq.heappop(self.encoder_heap)
        server.active_tokens += token_count
        server.active_requests += 1
        self._update_encoder_priority(server)
        return server

    def release_encoder(self, server: "ServerState", token_count):
        server.active_tokens -= token_count
        server.active_requests = max(0, server.active_requests - 1)
        self._update_encoder_priority(server)

    def calculate_prefill_scores(self, text_length: int) -> float:
        length_score = text_length / 4.0
        input_score = length_score * 0.0345 + 120.0745
        return input_score

    def calculate_decode_scores(self, request_length: int) -> float:
        return request_length


proxy_state = None
cluster_manager = None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--model-path", type=str, required=True, help="Path to the model weights")
    parser.add_argument(
        "--visible-devices",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3],
        help="List of NPU device IDs available for the pool",
    )
    parser.add_argument(
        "--deployment-mode",
        type=str,
        choices=["e-p-d", "e-pd", "p-d"],
        default=None,
        help="Deployment mode (auto-detected if not specified)",
    )
    parser.add_argument("--encode-threshold", type=int, default=3000, help="Active tokens threshold to scale encoders")
    parser.add_argument(
        "--prefill-threshold", type=int, default=3000, help="Active tokens threshold to scale prefillers"
    )
    parser.add_argument("--decode-threshold", type=int, default=5000, help="Active tokens threshold to scale decoders")
    parser.add_argument("--pd-threshold", type=int, default=3000, help="Active tokens threshold to scale encoders")
    parser.add_argument("--scale-interval", type=float, default=0.5, help="Autoscaling check interval (seconds)")
    parser.add_argument("--scale-in-ratio", type=float, default=5, help="Scale-in threshold ratio of scale-out")
    parser.add_argument(
        "--scale-cooldown",
        type=float,
        default=0.0,
        help=(
            "Minimum seconds an instance must have been alive before it may be scaled in. "
            "Default 0 disables the guard, preserving pre-existing scale-in behaviour; "
            "set to e.g. 30 to suppress scale-out/scale-in oscillation."
        ),
    )
    parser.add_argument(
        "--scale-in-consecutive",
        type=int,
        default=1,
        help=(
            "Consecutive monitoring intervals the scale-in condition must hold before acting. "
            "Default 1 preserves pre-existing behaviour; 3 debounces brief load dips."
        ),
    )
    parser.add_argument("--encoder-port-start", type=int, default=23001)
    parser.add_argument("--prefill-port-start", type=int, default=24001)
    parser.add_argument("--decoder-port-start", type=int, default=25001)
    parser.add_argument("--pd-port-start", type=int, default=26001)
    parser.add_argument("--kv-port-start", type=int, default=50001)
    parser.add_argument("--engine-id-start", type=int, default=0)
    parser.add_argument("--ec-shared-storage-path", type=str, default="/data/ec_cache")
    parser.add_argument("--served-model-name", type=str, default="qwenvl")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-num-batched-tokens", type=int, default=114688)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--allowed-local-media-path", type=str, default="/")
    parser.add_argument("--encoder-gpu-memory-utilization", type=float, default=0.01)
    parser.add_argument("--prefill-gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--decode-gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--pd-gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--prefiller-hosts", type=str, nargs="+", default=[])
    parser.add_argument("--prefiller-ports", type=int, nargs="+", default=[])
    parser.add_argument("--decoder-hosts", type=str, nargs="+", default=[])
    parser.add_argument("--decoder-ports", type=int, nargs="+", default=[])
    parser.add_argument("--encoder-hosts", type=str, nargs="+", default=[])
    parser.add_argument("--encoder-ports", type=int, nargs="+", default=[])
    parser.add_argument("--pd-hosts", type=str, nargs="+", default=[])
    parser.add_argument("--pd-ports", type=int, nargs="+", default=[])
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum number of retries for HTTP requests")
    parser.add_argument(
        "--retry-delay", type=float, default=0.001, help="Base delay (seconds) for exponential backoff retries"
    )
    parser.add_argument(
        "--max-waiting-retries",
        type=int,
        default=200,
        help="Maximum number of retries for waiting nodes to be started",
    )
    parser.add_argument(
        "--waiting-retry-interval",
        type=float,
        default=2,
        help="Check interval (seconds) for waiting nodes to be started",
    )
    args = parser.parse_args()
    if len(args.pd_hosts) != len(args.pd_ports):
        raise ValueError("Number of pd hosts must match number of pd ports")
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError("Number of prefiller hosts must match number of prefiller ports")
    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")
    if len(args.encoder_hosts) != len(args.encoder_ports):
        raise ValueError("Number of encoder hosts must match number of encoder ports")
    if args.deployment_mode is None:
        args.deployment_mode = DeploymentMode.detect(args)
        logger.info("Auto-detected deployment mode: %s", args.deployment_mode)
    else:
        logger.info("Using specified deployment mode: %s", args.deployment_mode)
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))
    args.encoder_instances = list(zip(args.encoder_hosts, args.encoder_ports))
    args.pd_instances = list(zip(args.pd_hosts, args.pd_ports))
    return args


@asynccontextmanager
async def lifespan(app: FastAPI):
    global proxy_state
    global cluster_manager

    cluster_manager = ClusterManager(global_args, InstanceType)
    mode = global_args.deployment_mode
    # Start the initial cluster, returns dict: {"encode": [...], "prefill": [...], ...}
    initial_instances = await cluster_manager.start_initial_cluster(mode)

    proxy_state = ProxyState([], [], [], [])
    for type_name in DeploymentMode.ACTIVE_TYPES[mode]:
        await proxy_state.add_instances(type_name, initial_instances.get(type_name, []))

    monitor_task = asyncio.create_task(cluster_manager.monitor_and_scale(proxy_state, mode))

    print(
        f"Initialized {len(proxy_state.encoders)} encode clients, {len(proxy_state.prefillers)} prefill clients \
            and \{len(proxy_state.decoders)} decode clients, {len(proxy_state.pds)} pd clients."
    )
    yield

    monitor_task.cancel()

    for e in proxy_state.encoders:
        await e.client.aclose()
    for p in proxy_state.prefillers:
        await p.client.aclose()
    for d in proxy_state.decoders:
        await d.client.aclose()
    for pd in proxy_state.pds:
        await pd.client.aclose()

    if cluster_manager:
        for instance in cluster_manager.instances:
            await instance.stop()


async def listen_for_disconnect(request: Request) -> None:
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            break


def with_cancellation(handler_func):
    @functools.wraps(handler_func)
    async def wrapper(*args, **kwargs):
        request = kwargs["request"]
        handler_task = asyncio.create_task(handler_func(*args, **kwargs))
        cancellation_task = asyncio.create_task(listen_for_disconnect(request))
        done, pending = await asyncio.wait([handler_task, cancellation_task], return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if handler_task in done:
            return handler_task.result()
        return None

    return wrapper


app = FastAPI(lifespan=lifespan)


async def send_request_to_service(
    client: httpx.AsyncClient,
    prefiller: "ServerState",
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    proxy_state.acquire_aborted_prefiller_requests(prefiller)
    req_data = req_data.copy()
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    req_data["min_tokens"] = 1
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}", "X-Request-Id": request_id}
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            response = await client.post(endpoint, json=req_data, headers=headers)
            response.raise_for_status()
            if request_id in proxy_state.req_id_future:
                result_future = proxy_state.req_id_future[request_id]
                result_future.set_result(response.json()["kv_transfer_params"])
            return
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            logger.warning("Attempt %s failed for %s: %s", attempt, endpoint, str(e))
            last_exc = e
            if attempt < max_retries:
                await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
            else:
                logger.error("All %s attempts failed for %s.", max_retries, endpoint)
                raise last_exc


async def send_request_to_encode_service(
    client: httpx.AsyncClient,
    encoder: "ServerState",
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    encoder_req = req_data.copy()
    encoder_req["stream"] = False
    encoder_req["max_tokens"] = 1
    encoder_req["min_tokens"] = 1
    if "stream_options" in encoder_req:
        del encoder_req["stream_options"]
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}", "X-Request-Id": request_id}
    for attempt in range(1, max_retries + 1):
        try:
            response = await client.post(endpoint, json=encoder_req, headers=headers)
            response.raise_for_status()
            return response
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            logger.warning("Attempt %s failed for %s: %s", attempt, endpoint, str(e))
            last_exc = e
            if attempt < max_retries:
                await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
            else:
                logger.error("All %s attempts failed for %s.", max_retries, endpoint)
                raise last_exc


async def stream_service_response_with_retry(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}", "X-Request-Id": request_id}
    for attempt in range(1, max_retries + 1):
        try:
            async with client.stream("POST", endpoint, json=req_data, headers=headers) as response:
                response.raise_for_status()
                first_chunk_sent = False
                async for chunk in response.aiter_bytes():
                    first_chunk_sent = True
                    yield chunk
                return
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            if attempt < max_retries:
                logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, str(e))
                await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
            else:
                logger.error("All %s attempts failed for streaming %s.", max_retries, endpoint)
                raise e
        except Exception as e:
            if "first_chunk_sent" in locals() and first_chunk_sent:
                logger.error("Streaming to client interrupted after response started: %s", str(e))
                return
            else:
                if attempt < max_retries:
                    logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, str(e))
                    await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
                else:
                    logger.error("All %s attempts failed for streaming %s.", max_retries, endpoint)
                    raise e


def fast_get_hw(b64_str):
    img_bytes = base64.b64decode(b64_str.split(",")[1])
    img = Image.open(io.BytesIO(img_bytes))
    return img.width, img.height


SOF_MARKERS = {
    0xC0,
    0xC1,
    0xC2,
    0xC3,
    0xC5,
    0xC6,
    0xC7,
    0xC9,
    0xCA,
    0xCB,
    0xCD,
    0xCE,
    0xCF,
}


def parse_jpeg_size(data: bytes):
    idx = 0
    length = len(data)

    if length < 2 or data[0:2] != b"\xff\xd8":
        raise ValueError("Not a JPEG")

    idx = 2
    while idx + 9 < length:
        if data[idx] != 0xFF:
            idx += 1
            continue

        marker = data[idx + 1]

        if marker == 0xFF:
            idx += 1
            continue

        if marker in SOF_MARKERS:
            h = (data[idx + 5] << 8) | data[idx + 6]
            w = (data[idx + 7] << 8) | data[idx + 8]
            return w, h

        if marker in (0xD9, 0xDA):
            break

        if idx + 3 >= length:
            break

        seg_len = (data[idx + 2] << 8) | data[idx + 3]
        if seg_len < 2:
            break

        idx += 2 + seg_len

    raise ValueError("JPEG SOF marker not found")


def parse_png_size(data: bytes):
    w = int.from_bytes(data[16:20], "big")
    h = int.from_bytes(data[20:24], "big")
    return w, h


def get_hw_from_local(path: str):
    if path.startswith("file://"):
        path = path[7:]

    with open(path, "rb") as f:
        data = f.read(65536)

    if data.startswith(b"\x89PNG"):
        return parse_png_size(data)
    return parse_jpeg_size(data)


def calculate_messages_size(ori_req_data, ori_req_body):
    messages = ori_req_data.get("messages")
    stats = {
        "text_char_count": 0,
        "mul_token": 0,
    }
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        # Plain-text chat requests use a bare string here. Skipping them yields a
        # zero token score, which makes a live request look idle to the autoscaler.
        if isinstance(content, str):
            stats["text_char_count"] += len(content)
            continue
        if not isinstance(content, list):
            continue

        for content_item in content:
            content_type = content_item.get("type")
            if not content_type:
                continue

            if content_type == "text":
                text = content_item.get("text", "")
                stats["text_char_count"] += len(text)

            elif content_type == "image_url":
                img_url = content_item.get("image_url", {}).get("url", "")
                if img_url.startswith("data:image"):
                    h, w = fast_get_hw(img_url)
                else:
                    h, w = get_hw_from_local(img_url)
                stats["mul_token"] += math.ceil(h / 32) * math.ceil(w / 32)
            elif content_type == "video_url":
                stats["mul_token"] += len(ori_req_body) * 32
    return stats


def get_api_request_id(api, req_id):
    if api == "/completions":
        return "cmpl-" + req_id + "-0"
    elif api == "/chat/completions":
        return "chatcmpl-" + req_id


def get_origin_request_id(api, req_id):
    if api == "/completions":
        return req_id.replace("cmpl-", "")[:-2]
    elif api == "/chat/completions":
        return req_id.replace("chatcmpl-", "")


async def non_stream_retry_wrap(forward_func, max_retries: int = 3, delay: float = 0.001):
    last_exc = None
    for attempt in range(max_retries):
        try:
            result = await forward_func()
            return result
        except Exception as e:
            if isinstance(e, HTTPException) and e.status_code < 500:
                raise
            last_exc = e
            logger.warning(
                "attempt %s / %s failed retrying... ",
                attempt + 1,
                max_retries,
            )
            await asyncio.sleep(delay * (attempt + 1))
    raise RuntimeError(f"all {max_retries} retries failed.") from last_exc


async def _handle_completions(api: str, request: Request):
    try:
        req_data = await request.json()
        req_body = await request.body()
        request_id = await proxy_state.next_req_id()
        request_id_api = get_api_request_id(api, request_id)
        mul_flag = False

        stats_info = calculate_messages_size(req_data, req_body)
        text_length = stats_info["text_char_count"]
        encoder_score = stats_info["mul_token"]
        if stats_info["mul_token"] != 0:
            mul_flag = True

        if mul_flag and proxy_state.encoders:
            encoder = proxy_state.select_encoder(encoder_score)
            logger.debug("Sending to encoder: %s", encoder.url)
            try:
                _ = await send_request_to_encode_service(
                    encoder.client,
                    encoder,
                    api,
                    req_data,
                    request_id,
                    max_retries=global_args.max_retries,
                    base_delay=global_args.retry_delay,
                )
            finally:
                # Must run even when the encode request fails or the client
                # disconnects; otherwise active_tokens stays inflated forever and
                # the autoscaler can never scale this instance back in.
                proxy_state.release_encoder(encoder, encoder_score)

        token_score = encoder_score + text_length

        if proxy_state.pds:
            pd = proxy_state.select_pd(token_score)

            async def generate_stream():
                try:
                    async for chunk in stream_service_response_with_retry(
                        pd.client,
                        api,
                        req_data,
                        request_id=request_id,
                        max_retries=global_args.max_retries,
                        base_delay=global_args.retry_delay,
                    ):
                        yield chunk
                except Exception as e:
                    logger.error("Error during streaming from pd %s: %s", pd.url, str(e))
                    proxy_state.abort_pd_request(pd, request_id)
                finally:
                    proxy_state.release_pd(pd, token_score)

            return StreamingResponse(generate_stream(), media_type="application/json")
        else:
            proxy_state.req_data_dict[request_id_api] = (req_data, token_score, api)
            req_data["kv_transfer_params"] = {
                "do_remote_decode": False,
                "do_remote_prefill": True,
                "metaserver": f"http://{global_args.host}:{global_args.port}/v1/metaserver",
            }

            # Select decoder
            decoder_score = proxy_state.calculate_decode_scores(token_score)
            logger.debug("Decoder score: %f", decoder_score)
            # Use the prefiller's kv_transfer_params to select decoder
            decoder = proxy_state.select_decoder(decoder_score)
            # logger.debug("Using %s %s", prefiller.url, decoder.url)
            # Stream response from decoder
            released_kv = False

            # Record request info for recompute
            stream_flag = bool(req_data.get("stream", False))
            chat_flag = "messages" in req_data
            if "prompt" in req_data:
                origin_prompt = req_data["prompt"]
            elif chat_flag:
                messages = req_data["messages"]
                origin_prompt = messages[0].get("content", "")
                if isinstance(origin_prompt, list):
                    origin_prompt = origin_prompt[0].get("text", "")
            else:
                origin_prompt = ""
            # refer to vLLM sampling_params: max_token default value
            origin_max_tokens = req_data.get("max_tokens", 16)

            async def generate_stream():
                nonlocal released_kv
                generated_token = ""
                released_kv = False
                retry_count = 0
                retry = True
                completion_tokens = 0
                # Only one await per chunk, minimal logic in loop
                try:
                    while retry:
                        retry = False
                        async for chunk in stream_service_response_with_retry(
                            decoder.client,
                            api,
                            req_data,
                            request_id=request_id,
                            max_retries=global_args.max_retries,
                            base_delay=global_args.retry_delay,
                        ):
                            try:
                                chunk_str = chunk.decode("utf-8").strip()
                            except UnicodeDecodeError:
                                logger.debug("Skipping chunk: %s", chunk)
                                yield chunk
                                continue
                            if not chunk_str:
                                continue
                            if chunk_str.startswith("data: "):
                                chunk_str = chunk_str[len("data: ") :]
                            try:
                                chunk_json = json.loads(chunk_str)
                            except json.JSONDecodeError:
                                # if chunk is [done], skip it.
                                logger.debug("Skipping chunk: %s", chunk_str)
                                yield chunk
                                continue
                            choices = chunk_json.get("choices", [])
                            if not choices:
                                yield chunk
                                continue

                            choice = choices[0]
                            delta = choice.get("delta") or {}
                            message = choice.get("message") or {}
                            content = delta.get("content") or message.get("content") or choice.get("text") or ""
                            generated_token += content

                            stop_reason = choice.get("stop_reason")
                            usage = chunk_json.get("usage", {})
                            completion_tokens = (
                                (completion_tokens + 1)
                                if stream_flag
                                else (completion_tokens + usage.get("completion_tokens"))
                            )
                            if stop_reason == "recomputed":
                                retry = True
                                retry_count += 1
                                if chat_flag:
                                    messages[0]["content"] = origin_prompt + generated_token
                                else:
                                    req_data["prompt"] = origin_prompt + generated_token
                                req_data["max_tokens"] = origin_max_tokens - completion_tokens + retry_count
                                break
                            if retry_count > 0 and not stream_flag:
                                if chat_flag:
                                    choice["message"]["content"] = generated_token
                                else:
                                    choice["text"] = generated_token
                                chunk = json.dumps(chunk_json).encode("utf-8")
                            yield chunk
                except Exception as e:
                    logger.error(
                        "Error during streaming from decoder %s: %s "
                        "the aborted request %s will be routing to the target "
                        "prefiller when new request is ready to dispatch to it",
                        decoder.url,
                        str(e),
                        request_id,
                    )

                # After streaming done, release tokens
                proxy_state.release_decoder(decoder, decoder_score)

            if stream_flag:
                return StreamingResponse(generate_stream(), media_type="text/event-stream")
            else:
                return StreamingResponse(generate_stream(), media_type="application/json")
    except Exception as e:
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
        print(e)
        print("".join(traceback.format_exception(*exc_info)))
        raise


@app.post("/v1/completions")
@with_cancellation
async def handle_completions(request: Request):
    return await _handle_completions("/completions", request)


@app.post("/v1/chat/completions")
@with_cancellation
async def handle_chat_completions(request: Request):
    return await _handle_completions("/chat/completions", request)


@app.get("/healthcheck")
async def healthcheck():
    return {
        "status": "ok",
        "encode_instances": len(proxy_state.encoders),
        "prefill_instances": len(proxy_state.prefillers),
        "decode_instances": len(proxy_state.decoders),
        "pd_instances": len(proxy_state.pds),
    }


def trans_instances(instances: list[str]) -> list[ServerState]:
    server_list = []
    for instance in instances:
        h, p = instance.split(":")
        server_list.append(ServerState(h, int(p)))
    return server_list


async def _handle_adjust_instances(adjust_mode: str, request: Request):
    try:
        req_data = await request.json()
        instance_type = req_data.get("type", "")
        instances = req_data.get("instances", [])
        if isinstance(instances, str):
            instances = [instances]
        instances = trans_instances(instances)
        all_msg = f"{adjust_mode} {instance_type} instances: {[str(server) for server in instances]}."

        active_types = DeploymentMode.ACTIVE_TYPES[global_args.deployment_mode]
        if instance_type not in active_types:
            return {"error": f"Instance type {instance_type} is not active in mode {global_args.deployment_mode}"}

        if adjust_mode == "add":
            added_nodes = await proxy_state.add_instances(instance_type, instances)
            all_msg = f"{adjust_mode} {instance_type} instances: {added_nodes}."
        elif adjust_mode == "remove":
            # Route manual removal through the same draining path as automatic
            # scale-in: mark the instance as stopping so in-flight requests finish,
            # then let _cleanup_stopping kill the process and hand the device back
            # to the pool. Deleting straight out of the list would drop live
            # requests, leak the child process and skip device release.
            target = proxy_state.get_instances(instance_type)
            working = [s for s in target if s.status == "working"]
            marked = []
            for server in instances:
                target_server = next((s for s in target if s == server), None)
                if target_server is None or target_server.status != "working":
                    continue
                if len(working) <= 1:
                    return {"error": f"Refusing to remove the last working {instance_type} instance"}
                target_server.status = "stopping"
                target_server.retiring = True
                proxy_state.remove_from_dispatch(instance_type, target_server)
                working.remove(target_server)
                marked.append(target_server)
            all_msg = f"{adjust_mode} {instance_type} instances marked for draining: {marked}."

        return {
            "message": all_msg,
            "current_encode_instances": [str(encoder) for encoder in proxy_state.encoders],
            "current_prefill_instances": [str(prefiller) for prefiller in proxy_state.prefillers],
            "current_decode_instances": [str(decoder) for decoder in proxy_state.decoders],
            "current_pd_instances": [str(pd) for pd in proxy_state.pds],
        }
    except Exception as e:
        logger.error("Failed to %s instances: %s", adjust_mode, e)
        raise e


@app.post("/instances/add")
async def handle_add_instances(request: Request):
    """API endpoint for dynamically adding backend instances."""
    return await _handle_adjust_instances("add", request)


@app.post("/instances/remove")
async def handle_remove_instances(request: Request):
    """API endpoint for dynamically removing backend instances."""
    return await _handle_adjust_instances("remove", request)


@app.post("/v1/metaserver")
async def metaserver(request: Request):
    try:
        kv_transfer_params = await request.json()

        request_id = kv_transfer_params["request_id"]
        assert request_id in proxy_state.req_data_dict
        req_data, token_score, api = proxy_state.req_data_dict[request_id]
        request_id = get_origin_request_id(api, request_id)
        req_data["kv_transfer_params"] = kv_transfer_params
        logger.debug("Prefiller score: %s", token_score)

        # Select prefiller
        prefiller = proxy_state.select_prefiller(token_score)
        logger.debug("Using prefill prefiller.url=%r req_data=%r", prefiller.url, req_data)
        # Send request to prefiller
        _ = await send_request_to_service(
            prefiller.client,
            prefiller,
            api,
            req_data,
            request_id,
            max_retries=global_args.max_retries,
            base_delay=global_args.retry_delay,
        )
        proxy_state.release_prefiller(prefiller, token_score)
        proxy_state.release_prefiller_kv(prefiller, token_score)

    except Exception as e:
        logger.error("Post metaserver failed with: %s", str(e))
        proxy_state.release_prefiller(prefiller, token_score)
        proxy_state.release_prefiller_kv(prefiller, token_score)


######################################     profile     ######################################


async def _forward_profile(
    service_name: str, idx: int, client, host: str, port: int, endpoint: str, req_data: dict, headers: dict
):
    """Forward profiling request to one service and return raw response or error."""
    url = f"http://{host}:{port}{endpoint}"
    try:
        resp = await client.post(url, json=req_data, headers=headers, timeout=10.0)
        resp.raise_for_status()
        return service_name, idx, {"status_code": resp.status_code, "body": resp.text}
    except Exception as e:
        return service_name, idx, {"error": str(e)}


@app.post("/start_profile")
async def start_profile(request: Request):
    """
    Forward the /start_profile request to all encoder, prefiller, and decoder services (concurrently).
    """
    try:
        try:
            req_data = await request.json()
        except Exception as e:
            print(f"Error in stop_profile while waiting request data: {e}")
            req_data = {}

        headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}
        tasks = []

        # encoder
        for idx, encoder in enumerate(proxy_state.encoders):
            tasks.append(
                _forward_profile(
                    "encoder", idx, encoder.client, encoder.host, encoder.port, "/start_profile", req_data, headers
                )
            )

        # prefiller
        for idx, prefill in enumerate(proxy_state.prefillers):
            tasks.append(
                _forward_profile(
                    "prefill", idx, prefill.client, prefill.host, prefill.port, "/start_profile", req_data, headers
                )
            )

        # decoder
        for idx, decoder in enumerate(proxy_state.decoders):
            tasks.append(
                _forward_profile(
                    "decoder", idx, decoder.client, decoder.host, decoder.port, "/start_profile", req_data, headers
                )
            )

        # pds
        for idx, pd in enumerate(proxy_state.pds):
            tasks.append(_forward_profile("pds", idx, pd.client, pd.host, pd.port, "/start_profile", req_data, headers))

        results_list = await asyncio.gather(*tasks)
        results = {f"{name}_{idx}": res for name, idx, res in results_list}

        return JSONResponse(content={"status": "done", "results": results}, status_code=200)

    except Exception as e:
        print(f"Error in start_profile: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.post("/stop_profile")
async def stop_profile(request: Request):
    """
    Forward the /stop_profile request to all encoder, prefiller, and decoder services (concurrently).
    """
    try:
        try:
            req_data = await request.json()
        except Exception as e:
            print(f"Error in stop_profile while waiting request data: {e}")
            req_data = {}

        headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}
        tasks = []

        # encoder
        for idx, encoder in enumerate(proxy_state.encoders):
            tasks.append(
                _forward_profile(
                    "encoder", idx, encoder.client, encoder.host, encoder.port, "/stop_profile", req_data, headers
                )
            )

        # prefiller
        for idx, prefill in enumerate(proxy_state.prefillers):
            tasks.append(
                _forward_profile(
                    "prefill", idx, prefill.client, prefill.host, prefill.port, "/stop_profile", req_data, headers
                )
            )

        # decoder
        for idx, decoder in enumerate(proxy_state.decoders):
            tasks.append(
                _forward_profile(
                    "decoder", idx, decoder.client, decoder.host, decoder.port, "/stop_profile", req_data, headers
                )
            )

        # pds
        for idx, pd in enumerate(proxy_state.pds):
            tasks.append(_forward_profile("pds", idx, pd.client, pd.host, pd.port, "/stop_profile", req_data, headers))

        results_list = await asyncio.gather(*tasks)
        results = {f"{name}_{idx}": res for name, idx, res in results_list}

        return JSONResponse(content={"status": "done", "results": results}, status_code=200)

    except Exception as e:
        print(f"Error in stop_profile: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)


if __name__ == "__main__":
    global global_args
    global_args = parse_args()
    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
