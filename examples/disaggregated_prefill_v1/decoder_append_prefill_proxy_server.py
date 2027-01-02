# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""P/D proxy with session-affine Decoder-local Append-Prefill.

Copy this file to any directory; no other repository files are required.
Install httpx, fastapi, anyio and uvicorn, then run::

    python decoder_append_prefill_proxy_server.py \
        --host 127.0.0.1 --port 9000 --workers 1 \
        --prefiller-hosts 127.0.0.1 --prefiller-ports 8100 \
        --decoder-hosts 127.0.0.1 --decoder-ports 8200 \
        --enable-decoder-append-prefill --decoder-data-parallel-size 2

Send a stable X-Session-ID on each turn. The feature is disabled by default.
When enabled, cold sessions use P/D and warm single-prompt, single-choice
requests use their pinned Decoder. Batched prompts and multiple choices use P/D.
Enable scheduler_config.decoder_append_prefill_enable in each Decoder's
--additional-config and enable prefix caching. The platform selects the matching
append-prefill admission Scheduler; see the Decoder Append-Prefill feature guide.

Decoder-local routing requires Decoder prefix caching and backend support for
vllm_xargs.require_decoder_cache_hit: reject a zero-hit request before prefill
with integer stop_reason=-1 and no generated output. Streaming backends
must preserve this zero-token terminal event. The proxy then retries through
P/D with the original history and generation budget. Cache loss after output
is reported with integer stop_reason=-2 and the proxy terminates without replay.
Session affinity alone does not prove that a prefix remains resident.
Decoder-local append-prefill is currently unsupported with DyntraLB, which
requires Decoder instances to execute decode-only work.

Restart this proxy after restarting Decoders to clear session affinity.
--decoder-engine-epoch labels logs and responses. Each Decoder endpoint's DP
size must match the CLI setting.
Single-worker operation is the validated configuration; the shared
scheduler supports multiple workers but needs separate integration validation.
SSE framing and cancellation cleanup are built in; no experiment modules or
runtime function replacement are needed. Based on the Ascend P/D proxy example
and vLLM's nixl_integration/toy_proxy_server.py.
"""

import argparse
import asyncio
import base64
import functools
import hashlib
import heapq
import ipaddress
import json
import logging
import os
import stat
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from multiprocessing.managers import BaseManager
from pathlib import Path
from typing import Any, cast

import anyio
import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect

logger = logging.getLogger(__name__)
SSE_DONE = b"data: [DONE]\n\n"
TAINT_PRIORITY = 1e15
# Adding and releasing several loads can leave a balance a few rounding steps
# below the released load; only a larger excess is reported as an over-release.
LOAD_ROUNDING_TOLERANCE = 1e-6
# Match the admission Scheduler's wire values in this standalone proxy.
# User stop strings retain their JSON type and valid token IDs are nonnegative.
DECODER_CACHE_MISS = -1
DECODER_CACHE_LOST_AFTER_OUTPUT = -2

try:
    import uvloop  # type: ignore[import-not-found]

    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass


# P/D scheduling and HTTP helpers are kept local so this file can be copied
# and run without the other proxy examples or their SSE parser.
# Compare role values with ==: Manager RPC can unpickle the enum from the
# importable module while the parent owns the class defined under __main__.
class ServerRole(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"


def extract_cached_tokens(response_json: dict) -> int | None:
    usage = response_json.get("usage") or {}
    prompt_tokens_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = prompt_tokens_details.get("cached_tokens")
    return cached_tokens if isinstance(cached_tokens, int) else 0


def update_cached_tokens_in_chunk(chunk_json: dict, cached_tokens: int | None) -> bool:
    if cached_tokens is None:
        return False
    usage = chunk_json.get("usage")
    if not isinstance(usage, dict):
        return False
    prompt_tokens_details = usage.get("prompt_tokens_details")
    if not isinstance(prompt_tokens_details, dict):
        prompt_tokens_details = {}
    usage["prompt_tokens_details"] = prompt_tokens_details
    prompt_tokens_details["cached_tokens"] = cached_tokens
    return True


def encode_response_chunk(chunk_json: dict, is_sse: bool) -> bytes:
    chunk = json.dumps(chunk_json, ensure_ascii=False).encode("utf-8")
    return b"data: " + chunk + b"\n\n" if is_sse else chunk


@dataclass
class BackendServer:
    host: str
    port: int
    ordinal: int
    active_tokens: float = 0.0
    active_kv_cache: float = 0.0
    heap_seq: int = 0


@dataclass
class RolePools:
    """Per-role scheduling state: live servers, priority heap, and drain-isolated keys."""

    servers: dict[str, BackendServer] = field(default_factory=dict)
    heap: list[tuple[float, int, int, str]] = field(default_factory=list)
    tainted: set[str] = field(default_factory=set)


def setup_logging(log_level: str) -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        force=True,
    )
    logger.setLevel(getattr(logging, log_level.upper()))


def conversation_affinity_key(req_data: dict) -> str | None:
    """Identify a conversation without hashing its growing message history."""
    user = req_data.get("user")
    if isinstance(user, str) and user:
        identity = [req_data.get("model"), "session", user]
    else:
        messages = req_data.get("messages") or []
        first_user_index = next((i for i, message in enumerate(messages) if message.get("role") == "user"), None)
        if first_user_index is None:
            return None
        instructions = [m for m in messages[:first_user_index] if m.get("role") in ("system", "developer")]
        identity = [req_data.get("model"), instructions, messages[first_user_index]]
    encoded = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def next_req_id() -> str:
    return str(uuid.uuid4())


def calculate_prefill_score(request_length: int) -> float:
    length_score = request_length / 4.0
    return length_score * 0.0345 + 120.0745


def calculate_decode_score(request_length: int) -> float:
    return request_length


def normalize_host(host: str) -> str:
    return host.replace("localhost", "0.0.0.0").replace("127.0.0.1", "0.0.0.0")


def server_key(host: str, port: int) -> str:
    return f"{normalize_host(host)}:{int(port)}"


def build_server_url(host: str, port: int) -> str:
    url = f"http://{host}:{port}"
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address):
            url = f"http://[{host}]:{port}"
    except Exception:
        pass
    return url


def build_base_url(host: str, port: int) -> str:
    return f"{build_server_url(host, port)}/v1"


class LoadBalanceScheduler:
    """Centralized mutable scheduling state shared by all uvicorn workers.

    Uses lazy-deletion min-heap: on priority change, push a new entry and
    bump the server's ``heap_seq`` counter; stale entries (whose seq does
    not match) are skipped on pop.
    """

    def __init__(self, prefiller_instances, decoder_instances):
        self._lock = threading.RLock()
        self.request_num = 0
        self.waiting_nodes: dict[str, tuple[str, tuple[str, int], int]] = {}
        self._pools: dict[ServerRole, RolePools] = {
            ServerRole.PREFILL: RolePools(),
            ServerRole.DECODE: RolePools(),
        }
        self._ordinal = 0

        for host, port in prefiller_instances:
            self._add_server_no_lock(ServerRole.PREFILL, host, port)
        for host, port in decoder_instances:
            self._add_server_no_lock(ServerRole.DECODE, host, port)

    def _pool(self, role: ServerRole) -> RolePools:
        return self._pools[role]

    @property
    def prefillers(self) -> dict[str, BackendServer]:
        return self._pool(ServerRole.PREFILL).servers

    @property
    def decoders(self) -> dict[str, BackendServer]:
        return self._pool(ServerRole.DECODE).servers

    def _next_ordinal(self) -> int:
        ordinal = self._ordinal
        self._ordinal += 1
        return ordinal

    def _priority(self, role: ServerRole, entry: BackendServer, key: str) -> float:
        if key in self._pool(role).tainted:
            return TAINT_PRIORITY
        if role == ServerRole.PREFILL:
            return entry.active_tokens + entry.active_kv_cache * 0.3
        return entry.active_tokens

    def _push_heap(self, role: ServerRole, key: str) -> None:
        pool = self._pool(role)
        entry = pool.servers[key]
        entry.heap_seq += 1
        heapq.heappush(pool.heap, (self._priority(role, entry, key), entry.ordinal, entry.heap_seq, key))
        if len(pool.heap) > 2 * len(pool.servers):
            self._reset_heap(role)

    def _pop_valid(self, role: ServerRole) -> str:
        pool = self._pool(role)
        while pool.heap:
            _, _, seq, key = heapq.heappop(pool.heap)
            if key not in pool.servers:
                continue
            entry = pool.servers[key]
            if entry.heap_seq == seq:
                return key
        raise RuntimeError(f"No available {role.value} servers")

    def _reset_heap(self, role: ServerRole, *, bump_seq: bool = False) -> None:
        pool = self._pool(role)
        heap = []
        for key, entry in pool.servers.items():
            if bump_seq:
                entry.heap_seq += 1
            heap.append((self._priority(role, entry, key), entry.ordinal, entry.heap_seq, key))
        heapq.heapify(heap)
        pool.heap = heap

    def _add_server_no_lock(self, role: ServerRole, host: str, port: int) -> bool:
        key = server_key(host, port)
        pool = self._pool(role)
        if key in pool.servers:
            return False
        pool.servers[key] = BackendServer(host, int(port), self._next_ordinal())
        self._push_heap(role, key)
        return True

    def get_snapshot(self) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            return {
                "prefill_instances": [
                    {"host": e.host, "port": e.port}
                    for _, e in sorted(self.prefillers.items(), key=lambda item: item[1].ordinal)
                ],
                "decode_instances": [
                    {"host": e.host, "port": e.port}
                    for _, e in sorted(self.decoders.items(), key=lambda item: item[1].ordinal)
                ],
            }

    def log_status(self, msg: str) -> None:
        snapshot = self.get_snapshot()
        logger.info(
            "%s prefill=%s decode=%s",
            msg,
            [f"{s['host']}:{s['port']}" for s in snapshot["prefill_instances"]],
            [f"{s['host']}:{s['port']}" for s in snapshot["decode_instances"]],
        )

    def healthcheck(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "prefill_instances": len(self.prefillers),
                "decode_instances": len(self.decoders),
                "request_num": self.request_num,
            }

    def _pick_server(
        self,
        role: ServerRole,
        load: float,
        *,
        active_tokens: bool = False,
        kv_cache: bool = False,
        affinity_key: str | None = None,
    ) -> dict[str, Any]:
        if affinity_key and role == ServerRole.PREFILL:
            pool = self._pool(role)
            candidates = pool.servers.keys() - pool.tainted
            if not candidates:
                raise RuntimeError("No available prefill servers for session affinity")
            # Rendezvous hashing is stable across workers/restarts and only
            # remaps conversations whose chosen endpoint is removed.
            key = max(
                candidates,
                key=lambda k: (hashlib.sha256((affinity_key + "\0" + k).encode("utf-8")).digest(), k),
            )
            logger.debug("Prefill affinity key=%s backend=%s", affinity_key[:16], key)
        else:
            key = self._pop_valid(role)
        entry = self._pool(role).servers[key]
        if active_tokens:
            entry.active_tokens += load
        if kv_cache:
            entry.active_kv_cache += load
        self._push_heap(role, key)
        return {"key": key, "host": entry.host, "port": entry.port}

    def _release_load(
        self,
        role: ServerRole,
        key: str | None,
        load: float,
        *,
        active_tokens: bool = False,
        kv_cache: bool = False,
    ) -> None:
        if not key or key not in self._pool(role).servers:
            return
        entry = self._pool(role).servers[key]
        if active_tokens:
            if load > entry.active_tokens + LOAD_ROUNDING_TOLERANCE:
                # The clamp hides the over-release from the balance, so report it.
                logger.warning(
                    "%s %s released %.1f more load than it holds; a release is probably duplicated",
                    role.value,
                    key,
                    load - entry.active_tokens,
                )
            entry.active_tokens = max(0.0, entry.active_tokens - load)
        if kv_cache:
            entry.active_kv_cache = max(0.0, entry.active_kv_cache - load)
        self._push_heap(role, key)

    def begin_request(self, load: float, affinity_key: str | None = None) -> dict[str, Any]:
        """Pick a prefiller, reserve KV pressure, and count this as an active request."""
        with self._lock:
            picked = self._pick_server(ServerRole.PREFILL, load, kv_cache=True, affinity_key=affinity_key)
            self.request_num += 1
            return picked

    def reserve_prefill_kv(self, load: float, affinity_key: str | None = None) -> dict[str, Any]:
        """Pick a prefiller for recompute without bumping the active request count."""
        with self._lock:
            return self._pick_server(ServerRole.PREFILL, load, kv_cache=True, affinity_key=affinity_key)

    def pick_decoder(self, load: float) -> dict[str, Any]:
        with self._lock:
            return self._pick_server(ServerRole.DECODE, load, active_tokens=True)

    def release_prefill_kv(self, key: str, load: float) -> None:
        with self._lock:
            self._release_load(ServerRole.PREFILL, key, load, kv_cache=True)

    def release_decoder(self, key: str, load: float) -> None:
        with self._lock:
            self._release_load(ServerRole.DECODE, key, load, active_tokens=True)

    def finish_request(
        self,
        prefiller_key: str | None,
        prefiller_load: float,
        decoder_key: str | None,
        decoder_load: float,
        release_prefill_kv: bool,
    ) -> None:
        with self._lock:
            if release_prefill_kv:
                self._release_load(ServerRole.PREFILL, prefiller_key, prefiller_load, kv_cache=True)
            self._release_load(ServerRole.DECODE, decoder_key, decoder_load, active_tokens=True)
            self.request_num = max(0, self.request_num - 1)

    def get_waiting_nodes(self) -> dict[str, tuple[str, tuple[str, int], int]]:
        with self._lock:
            return dict(self.waiting_nodes)

    def add_instances(self, role: ServerRole, instances: list[tuple[str, int]]) -> list[str]:
        waiting_nodes: list[str] = []
        with self._lock:
            servers = self._pool(role).servers
            for host, port in instances:
                key = server_key(host, port)
                if key in servers or key in self.waiting_nodes:
                    continue
                self.waiting_nodes[key] = (role.value, (host, int(port)), 0)
                waiting_nodes.append(f"{host}:{port}")
        return waiting_nodes

    def mark_waiting_retry(self, key: str, retry_count: int) -> None:
        with self._lock:
            if key not in self.waiting_nodes:
                return
            instance_type, server, _ = self.waiting_nodes[key]
            self.waiting_nodes[key] = (instance_type, server, retry_count)

    def activate_waiting_instance(self, role: ServerRole, host: str, port: int) -> None:
        with self._lock:
            key = server_key(host, port)
            self.waiting_nodes.pop(key, None)
            pool = self._pool(role)
            if key in pool.tainted:
                pool.tainted.discard(key)
                self._push_heap(role, key)
                return
            if self._add_server_no_lock(role, host, port):
                self.log_status(f"Add {role.value} instance: {host}:{port}.")

    def drop_waiting_instance(self, key: str) -> None:
        with self._lock:
            self.waiting_nodes.pop(key, None)

    def remove_instances(self, role: ServerRole, instances: list[tuple[str, int]]) -> bool:
        if not instances:
            return False
        keys = {server_key(host, port) for host, port in instances}
        with self._lock:
            pool = self._pool(role)
            if self.request_num > 0:
                pool.tainted.update(keys)
                self._reset_heap(role, bump_seq=True)
                logger.warning("Start to taint %s instances %s.", role.value, sorted(keys))
                return True

            removed = False
            for key in keys:
                removed = pool.servers.pop(key, None) is not None or removed
                self.waiting_nodes.pop(key, None)
            pool.tainted.difference_update(keys)
            if removed:
                self._reset_heap(role, bump_seq=True)
                self.log_status(f"Remove {role.value} instances: {sorted(keys)}.")
            return False

    def finalize_tainted_instances(self) -> None:
        with self._lock:
            if self.request_num != 0:
                return
            for role in ServerRole:
                pool = self._pool(role)
                if not pool.tainted:
                    continue
                keys = list(pool.tainted)
                for key in keys:
                    pool.servers.pop(key, None)
                pool.tainted.clear()
                self._reset_heap(role, bump_seq=True)
                self.log_status(f"Remove {role.value} instances after drain: {keys}.")


class WorkerRuntime:
    def __init__(self, scheduler: Any):
        self.scheduler = scheduler
        self._clients: dict[ServerRole, dict[str, httpx.AsyncClient]] = {
            ServerRole.PREFILL: {},
            ServerRole.DECODE: {},
        }
        self._async_lock = asyncio.Lock()

    async def schedule(self, method: str, /, *args, **kwargs) -> Any:
        async with self._async_lock:
            return getattr(self.scheduler, method)(*args, **kwargs)

    async def get_client(self, role: ServerRole, key: str) -> httpx.AsyncClient:
        clients = self._clients[role]
        if key not in clients:
            await self.sync_clients()
        return clients[key]

    async def sync_clients(self) -> None:
        snapshot = self.scheduler.get_snapshot()
        role_targets = {
            ServerRole.PREFILL: {
                server_key(s["host"], s["port"]): (s["host"], s["port"]) for s in snapshot["prefill_instances"]
            },
            ServerRole.DECODE: {
                server_key(s["host"], s["port"]): (s["host"], s["port"]) for s in snapshot["decode_instances"]
            },
        }
        for role, targets in role_targets.items():
            await self._sync_clients(role, targets)

    async def _sync_clients(self, role: ServerRole, targets: dict[str, tuple[str, int]]) -> None:
        clients = self._clients[role]
        for key in [key for key in clients if key not in targets]:
            await clients.pop(key).aclose()
        for key, (host, port) in targets.items():
            if key in clients:
                continue
            clients[key] = httpx.AsyncClient(
                timeout=None,
                base_url=build_base_url(host, port),
                limits=httpx.Limits(max_connections=100000, max_keepalive_connections=100000),
            )

    async def close(self) -> None:
        for role in ServerRole:
            for client in list(self._clients[role].values()):
                await client.aclose()
            self._clients[role].clear()


def _manager_config_dir() -> Path:
    getuid = getattr(os, "getuid", None)
    owner = str(getuid()) if getuid is not None else "user"
    return Path(tempfile.gettempdir()) / f"vllm_lb_proxy_manager_{owner}"


def _ensure_private_manager_config_dir() -> Path:
    directory = _manager_config_dir()
    directory.mkdir(mode=0o700, exist_ok=True)
    if os.name != "nt" and hasattr(os, "geteuid"):
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
            raise RuntimeError(f"Refusing unsafe manager config directory: {directory}")
        os.chmod(directory, 0o700)
    return directory


def manager_config_path(proxy_port: int) -> Path:
    return _manager_config_dir() / f"vllm_lb_proxy_manager_{proxy_port}.json"


def write_manager_config(proxy_port: int, host: str, manager_port: int, authkey: bytes) -> None:
    _ensure_private_manager_config_dir()
    path = manager_config_path(proxy_port)
    # The config carries the multiprocessing manager authkey. Keep it in an
    # owner-only directory and create a fresh 0o600 file without following
    # symlinks or reusing a pre-existing path.
    path.unlink(missing_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1
            json.dump(
                {
                    "host": host,
                    "port": manager_port,
                    "authkey": base64.b64encode(authkey).decode("ascii"),
                },
                f,
            )
    finally:
        if fd >= 0:
            os.close(fd)


def read_manager_config(proxy_port: int) -> dict[str, Any]:
    _ensure_private_manager_config_dir()
    path = manager_config_path(proxy_port)
    try:
        info = path.lstat()
    except FileNotFoundError:
        info = None
    if info is None or not stat.S_ISREG(info.st_mode):
        raise RuntimeError(
            f"Manager config not found at {path}. "
            "Start the proxy from __main__ with --workers > 1 before worker processes connect."
        )
    if os.name != "nt" and hasattr(os, "geteuid") and info.st_uid != os.geteuid():
        raise RuntimeError(f"Refusing manager config not owned by the current user: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def cleanup_manager_config(proxy_port: int) -> None:
    manager_config_path(proxy_port).unlink(missing_ok=True)


async def listen_for_disconnect(request: Request) -> None:
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            break


def auth_headers(request_id: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }


def build_prefill_request(req_data: dict) -> dict:
    payload = req_data.copy()
    payload["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    payload["stream"] = False
    payload["max_tokens"] = 1
    payload["min_tokens"] = 1
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    payload.pop("stream_options", None)
    return payload


async def send_request_to_service(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    req_data = build_prefill_request(req_data)
    headers = auth_headers(request_id)
    max_attempts = max(1, max_retries)
    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.post(endpoint, json=req_data, headers=headers)
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400 or attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for %s: %s", attempt, endpoint, exc)
        except httpx.RequestError as exc:
            if attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for %s: %s", attempt, endpoint, exc)
        await asyncio.sleep(base_delay * (2 ** (attempt - 1)))


async def _abort_prefill_selection(
    runtime: WorkerRuntime,
    prefiller_key: str,
    prefiller_score: float,
    *,
    is_initial_request: bool,
) -> None:
    if is_initial_request:
        await runtime.schedule("finish_request", prefiller_key, prefiller_score, None, 0.0, release_prefill_kv=True)
    else:
        await runtime.schedule("release_prefill_kv", prefiller_key, prefiller_score)


def parse_server_addresses(instances: list[str]) -> list[tuple[str, int]]:
    return [(host, int(port)) for host, port in (instance.split(":") for instance in instances)]


# delta for decoder_append_prefill: frame complete SSE events for admission and stream-completion handling.
class SSEFramer:
    """Parse complete OpenAI SSE events independently of HTTP chunk boundaries."""

    def __init__(self, limit: int = 8 * 1024 * 1024) -> None:
        if limit <= 0:
            raise ValueError("SSE frame size limit must be positive")
        self.buffer = b""
        self.data: list[bytes] = []
        self.done = False
        self.limit = limit
        self._event_size = 0

    def feed(self, chunk: bytes) -> list[dict[str, Any] | bytes]:
        self.buffer += chunk
        frames: list[dict[str, Any] | bytes] = []
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            self._event_size += len(line) + 1
            if self._event_size > self.limit:
                raise ValueError("SSE event exceeds frame size limit")
            line = line.removesuffix(b"\r")
            if not line:
                self._event_size = 0
                if not self.data:
                    continue
                payload = b"\n".join(self.data)
                self.data.clear()
                if self.done:
                    raise ValueError("SSE data received after DONE")
                if payload == b"[DONE]":
                    self.done = True
                    frames.append(SSE_DONE)
                else:
                    obj = json.loads(payload.decode("utf-8"))
                    if not isinstance(obj, dict):
                        raise ValueError("SSE JSON event must be an object")
                    frames.append(obj)
            elif line.startswith(b"data:"):
                self.data.append(line[5:].removeprefix(b" "))
        if self._event_size + len(self.buffer) > self.limit:
            raise ValueError("SSE event exceeds frame size limit")
        return frames

    def finish(self) -> None:
        if self.buffer.strip() or self.data or not self.done:
            raise ValueError("Truncated SSE stream or missing DONE")


# delta for decoder_append_prefill: add route/session types and owner Decoder/DP-rank metadata.
class RouteMode(str, Enum):
    PD = "pd"
    DECODER_LOCAL = "decoder_local"


class SessionState(str, Enum):
    READY = "ready"
    IN_FLIGHT = "in_flight"


@dataclass
class InstanceInfo:
    route_mode: RouteMode
    route_reason: str
    request_id: str
    session_id: str | None
    decoder_key: str
    decoder_score: float
    decoder_host: str
    decoder_port: int
    decoder_dp_rank: int | None = None
    decoder_engine_epoch: str = ""
    prefiller_key: str | None = None
    prefiller_score: float = 0.0
    prefiller_cached_tokens: int | None = None
    prefill_affinity_key: str | None = None


@dataclass
class RoutePlan:
    mode: RouteMode
    reason: str
    session_id: str | None = None
    pinned_decoder_key: str | None = None
    pinned_decoder_dp_rank: int | None = None
    prefill_affinity_key: str | None = None
    reservation_only_session_id: str | None = None


class SessionBusyError(RuntimeError):
    pass


class BackendContractError(RuntimeError):
    """The backend violated the routing contract; do not count this response as success."""

    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


SESSION_ID_HEADER = "X-Session-ID"
DP_RANK_HEADER = "X-data-parallel-rank"


global_args: argparse.Namespace | None = None
shared_scheduler: "SharedProxyScheduler | None" = None
runtime: "WorkerRuntime | None" = None


@dataclass
class SessionAffinity:
    decoder_key: str | None
    turn_count: int
    last_access_time: float
    state: SessionState
    decoder_dp_rank: int | None = None
    invalidated: bool = False


# delta for decoder_append_prefill: manage owner/rank, session TTL, and in-flight turns on the base P/D scheduler.
class SharedProxyScheduler(LoadBalanceScheduler):
    """Add session ownership to the shared P/D proxy's load scheduler."""

    def __init__(
        self,
        prefiller_instances,
        decoder_instances,
        decoder_data_parallel_size: int = 1,
        decoder_engine_epoch: str | None = None,
    ):
        if decoder_data_parallel_size < 1:
            raise ValueError("Decoder data parallel size must be greater than zero")
        super().__init__(prefiller_instances, decoder_instances)
        self.decoder_data_parallel_size = decoder_data_parallel_size
        # An operator-supplied deployment label, NOT a backend-validated lease.
        # Affinities live only in this scheduler and are empty on proxy restart.
        self.decoder_engine_epoch = decoder_engine_epoch or str(uuid.uuid4())
        self._next_decoder_dp_rank: dict[str, int] = {}
        self.session_affinities: dict[str, SessionAffinity] = {}
        self._last_session_cleanup_time = 0.0

    def healthcheck(self) -> dict[str, Any]:
        with self._lock:
            return {
                **super().healthcheck(),
                "active_sessions": len(self.session_affinities),
                "decoder_data_parallel_size": self.decoder_data_parallel_size,
                "decoder_engine_epoch": self.decoder_engine_epoch,
                "affinity_kind": "proxy_hint_no_backend_lease",
                "in_flight_sessions": sum(
                    affinity.state is SessionState.IN_FLIGHT for affinity in self.session_affinities.values()
                ),
            }

    def pick_decoder(self, load: float, assign_dp_rank: bool = True) -> dict[str, Any]:
        with self._lock:
            decoder = super().pick_decoder(load)
            if not assign_dp_rank:
                return {**decoder, "dp_rank": None, "engine_epoch": self.decoder_engine_epoch}
            return self._with_decoder_owner(decoder, None)

    def _with_decoder_owner(self, decoder: dict[str, Any], dp_rank: int | None) -> dict[str, Any]:
        key = decoder["key"]
        if dp_rank is None:
            dp_rank = self._next_decoder_dp_rank.get(key, 0)
            self._next_decoder_dp_rank[key] = (dp_rank + 1) % self.decoder_data_parallel_size
        decoder["dp_rank"] = dp_rank
        decoder["engine_epoch"] = self.decoder_engine_epoch
        return decoder

    def _validate_decoder_dp_rank(self, dp_rank: int) -> None:
        if not 0 <= dp_rank < self.decoder_data_parallel_size:
            raise ValueError(
                f"Decoder DP rank {dp_rank} is outside configured DP size {self.decoder_data_parallel_size}"
            )

    def reserve_decoder(self, key: str, load: float, dp_rank: int | None = None) -> dict[str, Any]:
        """Reserve load on a specific, non-tainted Decoder."""
        with self._lock:
            if dp_rank is not None:
                self._validate_decoder_dp_rank(dp_rank)
            pool = self._pool(ServerRole.DECODE)
            if key not in pool.servers or key in pool.tainted:
                raise RuntimeError(f"Decoder {key} is unavailable")
            entry = pool.servers[key]
            entry.active_tokens += load
            self._push_heap(ServerRole.DECODE, key)
            return self._with_decoder_owner({"key": key, "host": entry.host, "port": entry.port}, dp_rank)

    def begin_decoder_request(self, key: str, load: float, dp_rank: int | None = None) -> dict[str, Any]:
        """Start a D-local request and reserve its pinned Decoder."""
        with self._lock:
            decoder = self.reserve_decoder(key, load, dp_rank)
            self.request_num += 1
            return decoder

    def reserve_session(self, session_id: str, ttl_seconds: float) -> dict[str, Any]:
        """Atomically reserve a session for one mutating request.

        The returned affinity only predicts where prefix KV may exist. It is
        not proof of a prefix-cache hit; the Decoder Scheduler remains the
        authority for actual matched tokens.
        """
        with self._lock:
            now = time.monotonic()
            # Reclaim expired idle sessions, including those that never return.
            # Sweep at most once per TTL; active requests keep their busy guard.
            if now - self._last_session_cleanup_time >= ttl_seconds:
                expired = [
                    key
                    for key, session in self.session_affinities.items()
                    if session.state is SessionState.READY and now - session.last_access_time >= ttl_seconds
                ]
                for key in expired:
                    del self.session_affinities[key]
                self._last_session_cleanup_time = now
            affinity = self.session_affinities.get(session_id)
            if affinity is not None and affinity.state is SessionState.IN_FLIGHT:
                return {"status": "busy"}
            if affinity is not None and now - affinity.last_access_time >= ttl_seconds:
                self.session_affinities.pop(session_id, None)
                affinity = None

            decoder_pool = self._pool(ServerRole.DECODE)
            if affinity is not None and (
                affinity.decoder_key not in decoder_pool.servers or affinity.decoder_key in decoder_pool.tainted
            ):
                self.session_affinities.pop(session_id, None)
                affinity = None

            if affinity is None:
                self.session_affinities[session_id] = SessionAffinity(
                    decoder_key=None,
                    turn_count=0,
                    last_access_time=now,
                    state=SessionState.IN_FLIGHT,
                )
                return {"status": "cold", "decoder_key": None, "turn_count": 0}

            affinity.state = SessionState.IN_FLIGHT
            affinity.last_access_time = now
            return {
                "status": "warm",
                "decoder_key": affinity.decoder_key,
                "turn_count": affinity.turn_count,
                "decoder_dp_rank": affinity.decoder_dp_rank,
            }

    def bind_session_decoder(self, session_id: str, decoder_key: str, dp_rank: int = 0) -> None:
        """Bind an accepted request to its Decoder and rank; retain proxy serialization."""
        with self._lock:
            self._validate_decoder_dp_rank(dp_rank)
            affinity = self.session_affinities.get(session_id)
            if affinity is None or affinity.state is not SessionState.IN_FLIGHT:
                raise RuntimeError(f"Session {session_id} is not reserved")
            pool = self._pool(ServerRole.DECODE)
            if decoder_key not in pool.servers or decoder_key in pool.tainted:
                raise RuntimeError(f"Decoder {decoder_key} is unavailable")
            affinity.decoder_key = decoder_key
            affinity.decoder_dp_rank = dp_rank
            affinity.last_access_time = time.monotonic()

    def reset_session_binding(self, session_id: str) -> None:
        """Clear a stale Decoder binding while preserving proxy serialization."""
        with self._lock:
            affinity = self.session_affinities.get(session_id)
            if affinity is not None and affinity.state is SessionState.IN_FLIGHT:
                affinity.decoder_key = None
                affinity.decoder_dp_rank = None

    def finish_session(self, session_id: str, success: bool) -> None:
        """Commit or roll back a reserved session after response completion."""
        with self._lock:
            affinity = self.session_affinities.get(session_id)
            if affinity is None:
                return
            decoder_pool = self._pool(ServerRole.DECODE)
            decoder_available = (
                affinity.decoder_key in decoder_pool.servers and affinity.decoder_key not in decoder_pool.tainted
            )
            if affinity.invalidated or not decoder_available:
                self.session_affinities.pop(session_id, None)
                return
            if success:
                affinity.turn_count += 1
            elif affinity.turn_count == 0:
                self.session_affinities.pop(session_id, None)
                return
            affinity.state = SessionState.READY
            affinity.last_access_time = time.monotonic()

    def invalidate_all_sessions(self) -> None:
        with self._lock:
            self._invalidate_sessions_no_lock()

    def _invalidate_sessions_no_lock(self, decoder_keys: set[str] | None = None) -> None:
        for session_id, affinity in list(self.session_affinities.items()):
            if decoder_keys is not None and affinity.decoder_key not in decoder_keys:
                continue
            if affinity.state is SessionState.IN_FLIGHT:
                # Release the busy guard only when its owning request finishes.
                affinity.invalidated = True
            else:
                del self.session_affinities[session_id]

    def remove_instances(self, role: ServerRole, instances: list[tuple[str, int]]) -> bool:
        if not instances:
            return False
        keys = {server_key(host, port) for host, port in instances}
        with self._lock:
            if role == ServerRole.DECODE:
                self._invalidate_sessions_no_lock(keys)
            return super().remove_instances(role, instances)


class SchedulerManager(BaseManager):
    """Multiprocessing RPC bridge; body is empty but required by BaseManager."""


def _shared_scheduler_proxy() -> "SharedProxyScheduler":
    if shared_scheduler is None:
        raise RuntimeError("shared scheduler is not initialized")
    return shared_scheduler


SchedulerManager.register("get_scheduler", callable=_shared_scheduler_proxy)


def get_runtime() -> WorkerRuntime:
    if runtime is None:
        raise RuntimeError("worker runtime is not initialized")
    return runtime


class NodeListener:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            args = get_global_args()
            for key, (instance_type, server, retries) in list(self.scheduler.get_waiting_nodes().items()):
                host, port = server
                is_valid = asyncio.run(self.check_instance_status(host, port))
                print(f"Checking instance {key}...")
                retries += 1
                if is_valid:
                    self.scheduler.activate_waiting_instance(ServerRole(instance_type), host, port)
                elif retries >= args.max_waiting_retries:
                    print(f"Instance {key} was not added to the proxy.")
                    self.scheduler.drop_waiting_instance(key)
                else:
                    self.scheduler.mark_waiting_retry(key, retries)

            self.scheduler.finalize_tainted_instances()
            time.sleep(args.waiting_retry_interval)

    @staticmethod
    async def check_instance_status(host: str, port: int) -> bool:
        endpoint = "/models"
        headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}
        try:
            async with httpx.AsyncClient(timeout=5.0, base_url=build_base_url(host, port)) as client:
                response = await client.get(endpoint, headers=headers)
                response.raise_for_status()
                return True
        except (httpx.RequestError, httpx.HTTPStatusError):
            return False


# delta for decoder_append_prefill: add routing, session lifetime, and Decoder owner/rank configuration.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--prefiller-hosts", type=str, nargs="+", default=["localhost"])
    parser.add_argument("--prefiller-ports", type=int, nargs="+", default=[8001])
    parser.add_argument("--decoder-hosts", type=str, nargs="+", default=["localhost"])
    parser.add_argument("--decoder-ports", type=int, nargs="+", default=[8002])
    parser.add_argument(
        "--enable-prefill-affinity",
        action="store_true",
        help="Route P/D requests to stable Prefiller endpoints to reuse prefix cache.",
    )
    parser.add_argument(
        "--decoder-data-parallel-size",
        type=int,
        default=1,
        help="Internal attention DP size of each Decoder endpoint.",
    )
    parser.add_argument(
        "--decoder-engine-epoch",
        type=str,
        default=None,
        help=(
            "Operator-provided Decoder deployment label for logs and responses; random when omitted. "
            "Restart the proxy after a backend restart to clear session affinity. "
            "This label does not validate backend cache residency or lease."
        ),
    )
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum number of retries for HTTP requests")
    parser.add_argument(
        "--retry-delay", type=float, default=0.001, help="Base delay (seconds) for exponential backoff retries"
    )
    parser.add_argument(
        "--max-waiting-retries", type=int, default=3, help="Maximum number of retries for waiting nodes to be started"
    )
    parser.add_argument(
        "--waiting-retry-interval",
        type=float,
        default=10,
        help="Check interval (seconds) for waiting nodes to be started",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of uvicorn worker processes. Scheduling state is shared across workers.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Log level for the proxy server.",
    )
    parser.add_argument(
        "--enable-decoder-append-prefill",
        action="store_true",
        help="Route warm sessions to their pinned Decoder; cold sessions and cache misses use P/D.",
    )
    parser.add_argument(
        "--session-affinity-ttl",
        type=float,
        default=3600.0,
        help="Seconds before an idle session-to-Decoder affinity expires.",
    )
    args = parser.parse_args()
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError("Number of prefiller hosts must match number of prefiller ports")
    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")
    if args.session_affinity_ttl <= 0:
        raise ValueError("Session affinity TTL must be greater than zero")
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))
    return args


def get_global_args() -> argparse.Namespace:
    global global_args
    if global_args is None:
        global_args = parse_args()
    return global_args


def connect_shared_scheduler(proxy_port: int):
    manager_cfg = read_manager_config(proxy_port)
    manager = SchedulerManager(
        address=(manager_cfg["host"], manager_cfg["port"]),
        authkey=base64.b64decode(manager_cfg["authkey"]),
    )
    manager.connect()
    return manager.get_scheduler()  # type: ignore[attr-defined]


# delta for decoder_append_prefill: pass Decoder DP size and deployment epoch to the shared parent scheduler.
def bootstrap_parent_process(args: argparse.Namespace) -> None:
    """Initialize cross-worker shared state in the parent process before uvicorn spawns workers."""
    global shared_scheduler
    if args.workers <= 1:
        return

    shared_scheduler = SharedProxyScheduler(
        args.prefiller_instances,
        args.decoder_instances,
        args.decoder_data_parallel_size,
        args.decoder_engine_epoch,
    )
    NodeListener(shared_scheduler)

    authkey = os.urandom(16)
    manager = SchedulerManager(address=("127.0.0.1", 0), authkey=authkey)
    server = manager.get_server()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = cast(tuple[str, int], server.address)
    write_manager_config(args.port, host, port, authkey)


# delta for decoder_append_prefill: pass Decoder DP size and deployment epoch to the single-worker scheduler.
def _ensure_scheduler(args) -> SharedProxyScheduler:
    global shared_scheduler
    if shared_scheduler is not None:
        return shared_scheduler
    shared_scheduler = SharedProxyScheduler(
        args.prefiller_instances,
        args.decoder_instances,
        args.decoder_data_parallel_size,
        args.decoder_engine_epoch,
    )
    NodeListener(shared_scheduler)
    return shared_scheduler


# delta for decoder_append_prefill: close worker clients even when startup or lifespan execution fails.
@asynccontextmanager
async def lifespan(_app: FastAPI):
    global runtime
    args = get_global_args()
    if args.workers > 1:
        scheduler = connect_shared_scheduler(args.port)
    else:
        scheduler = _ensure_scheduler(args)
    runtime = WorkerRuntime(scheduler)
    try:
        await runtime.sync_clients()
        snapshot = scheduler.get_snapshot()
        logger.info(
            "Initialized %s prefill clients and %s decode clients in worker %s.",
            len(snapshot["prefill_instances"]),
            len(snapshot["decode_instances"]),
            os.getpid(),
        )
        yield
    finally:
        await runtime.close()
        runtime = None


app = FastAPI(lifespan=lifespan)


def create_app():
    setup_logging(get_global_args().log_level)
    return app


# delta for decoder_append_prefill: cache request body before disconnect monitoring and finalize undelivered responses.
def with_cancellation(handler_func):
    @functools.wraps(handler_func)
    async def wrapper(*args, **kwargs):
        request = kwargs["request"] if "request" in kwargs else args[0]
        try:
            await request.body()
        except ClientDisconnect:
            return None
        handler_task = asyncio.create_task(handler_func(*args, **kwargs))
        cancellation_task = asyncio.create_task(listen_for_disconnect(request))
        tasks = (handler_task, cancellation_task)
        delivered = False
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(*pending, return_exceptions=True)
            if handler_task in done:
                result = handler_task.result()
                delivered = True
                return result
            cancellation_task.result()
            return None
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(*tasks, return_exceptions=True)
                if not delivered and handler_task.done() and not handler_task.cancelled():
                    if handler_task.exception() is None:
                        result = handler_task.result()
                        if isinstance(result, CleanupStreamingResponse):
                            try:
                                await result.body_iterator.aclose()
                            finally:
                                await result.finalize()

    return wrapper


# delta for decoder_append_prefill: pin backend DP rank and expose route/owner metadata in response headers.
def decoder_headers(request_id: str, decoder_dp_rank: int | None) -> dict[str, str]:
    """Create trusted backend headers; no incoming client rank/header is forwarded."""
    headers = auth_headers(request_id)
    if decoder_dp_rank is not None:
        headers[DP_RANK_HEADER] = str(decoder_dp_rank)
    return headers


def routing_response_headers(info: InstanceInfo) -> dict[str, str]:
    headers = {
        "X-Request-Id": info.request_id,
        "X-Proxy-Route": info.route_mode.value,
        "X-Proxy-Route-Reason": info.route_reason,
        "X-Decoder-Owner": info.decoder_key,
        "X-Decoder-Engine-Epoch": info.decoder_engine_epoch,
    }
    if info.decoder_dp_rank is not None:
        headers["X-Decoder-DP-Rank"] = str(info.decoder_dp_rank)
    return headers


# delta for decoder_append_prefill: sanitize metadata, reserve the session, and select P/D or owner Decoder.
async def plan_request_route(request: Request, req_data: dict) -> RoutePlan:
    """Reserve session affinity and choose PD or Decoder-local routing."""
    args = get_global_args()
    session_id = request.headers.get(SESSION_ID_HEADER)
    prefill_affinity_key = None
    if args.enable_prefill_affinity:
        # Match the base proxy's header precedence and forwarded user field.
        if session_id:
            req_data["user"] = session_id
        prefill_affinity_key = conversation_affinity_key(req_data)
    # Client-supplied transfer metadata can refer to expired P allocations. Only
    # assign_pd may attach the metadata returned by the current P request.
    req_data.pop("kv_transfer_params", None)
    # Admission is controlled by this proxy's chosen route, not by the client.
    if req_data.get("vllm_xargs") is not None:
        req_data["vllm_xargs"] = dict(req_data["vllm_xargs"])
        req_data["vllm_xargs"].pop("require_decoder_cache_hit", None)
    if not args.enable_decoder_append_prefill:
        return RoutePlan(RouteMode.PD, "feature_disabled", prefill_affinity_key=prefill_affinity_key)

    # One choice can miss after another has already streamed output.
    # A flat list of token IDs is one prompt.
    prompt = req_data.get("prompt")
    pd_reason = None
    if isinstance(prompt, list) and len(prompt) > 1 and isinstance(prompt[0], (str, list)):
        pd_reason = "batched_prompt"
    elif req_data.get("n") not in (None, 1, "1"):
        pd_reason = "multiple_choices"

    if not session_id:
        return RoutePlan(RouteMode.PD, pd_reason or "no_session_id", prefill_affinity_key=prefill_affinity_key)

    reservation = await get_runtime().schedule("reserve_session", session_id, args.session_affinity_ttl)
    if reservation["status"] == "busy":
        raise SessionBusyError(f"Session {session_id} already has an in-flight request")

    if pd_reason is not None:
        return RoutePlan(
            RouteMode.PD, pd_reason, prefill_affinity_key=prefill_affinity_key, reservation_only_session_id=session_id
        )

    if reservation["status"] == "cold":
        return RoutePlan(
            RouteMode.PD,
            "cold_session",
            session_id=session_id,
            prefill_affinity_key=prefill_affinity_key,
        )

    return RoutePlan(
        RouteMode.DECODER_LOCAL,
        "affinity_hit",
        session_id=session_id,
        pinned_decoder_key=reservation["decoder_key"],
        pinned_decoder_dp_rank=reservation["decoder_dp_rank"],
        prefill_affinity_key=prefill_affinity_key,
    )


# delta for decoder_append_prefill: pin DP rank, inspect complete responses, and propagate partial-stream failures.
async def stream_service_response(
    client: httpx.AsyncClient,
    endpoint: str,
    req_data: dict,
    request_id: str,
    decoder_dp_rank: int | None,
    max_retries: int = 3,
    base_delay: float = 0.2,
):
    """Yield parsed SSE events and SSE_DONE, or one non-streaming body."""
    headers = decoder_headers(request_id, decoder_dp_rank)
    max_attempts = max(1, max_retries)
    for attempt in range(1, max_attempts + 1):
        first_chunk_sent = False
        try:
            async with client.stream("POST", endpoint, json=req_data, headers=headers) as response:
                if response.status_code >= 400:
                    # Buffer the upstream error body so callers can forward the real
                    # cause (e.g. vLLM's "maximum context length" message) instead of
                    # dropping it into an empty 200. The body is unreadable once this
                    # streaming context exits, so read it before raising.
                    await response.aread()
                    response.raise_for_status()
                if not req_data.get("stream", False):
                    # A non-streaming JSON document may cross HTTP chunk
                    # boundaries. Buffer it before committing proxy headers so
                    # route metrics and fail-closed checks see a whole document.
                    body = await response.aread()
                    first_chunk_sent = True
                    yield body
                    return
                framer = SSEFramer()
                async for chunk in response.aiter_bytes():
                    # Never retry after receiving bytes, even an incomplete event.
                    # The backend may already have generated output at that point.
                    first_chunk_sent = first_chunk_sent or bool(chunk)
                    for frame in framer.feed(chunk):
                        yield frame
                framer.finish()
                return
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400 or attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
        except httpx.RequestError as exc:
            if first_chunk_sent:
                logger.error("Streaming to client interrupted after response started: %s", exc)
                raise
            if attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
        except Exception as exc:
            if first_chunk_sent:
                logger.error("Streaming to client interrupted after response started: %s", exc)
                raise
            if attempt == max_attempts:
                raise
            logger.warning("Attempt %s failed for streaming %s: %s", attempt, endpoint, exc)
        await asyncio.sleep(base_delay * (2 ** (attempt - 1)))


# delta for decoder_append_prefill: release the current route's reservations; reassignment zeros released Decoder load.
async def _finish_instance(runtime: WorkerRuntime, info: InstanceInfo, *, release_prefill_kv: bool) -> None:
    await runtime.schedule(
        "finish_request",
        info.prefiller_key,
        info.prefiller_score,
        info.decoder_key,
        info.decoder_score,
        release_prefill_kv,
    )


# delta for decoder_append_prefill: reuse the pinned Decoder on P/D fallback or rebind an unavailable owner.
async def _reserve_pd_decoder(
    runtime: WorkerRuntime,
    decoder_score: float,
    pinned_decoder_key: str | None,
    pinned_decoder_dp_rank: int | None,
    session_id: str | None,
) -> tuple[dict[str, Any], str]:
    if not get_global_args().enable_decoder_append_prefill:
        # Match ordinary P/D selection, including retries; the backend chooses its DP rank.
        return await runtime.schedule("pick_decoder", decoder_score, False), "load_balanced_decoder"
    if pinned_decoder_key is None:
        return await runtime.schedule("pick_decoder", decoder_score), "load_balanced_decoder"
    try:
        return await runtime.schedule(
            "reserve_decoder", pinned_decoder_key, decoder_score, pinned_decoder_dp_rank
        ), "pinned_decoder"
    except RuntimeError:
        logger.warning("Pinned Decoder %s is unavailable; rebinding session %s", pinned_decoder_key, session_id)
        if session_id is not None:
            await runtime.schedule("reset_session_binding", session_id)
        return await runtime.schedule("pick_decoder", decoder_score), "decoder_unavailable_rebind"


# delta for decoder_append_prefill: adapt P/D assignment for owner affinity, fresh transfer metadata, and cancellation.
async def assign_pd(
    api: str,
    req_data: Any,
    request_length: int,
    *,
    is_initial_request: bool,
    session_id: str | None,
    pinned_decoder_key: str | None,
    pinned_decoder_dp_rank: int | None,
    route_reason: str,
    prefill_affinity_key: str | None,
) -> InstanceInfo:
    runtime = get_runtime()
    args = get_global_args()
    prefiller_score = calculate_prefill_score(request_length)
    decoder_score = calculate_decode_score(request_length)
    request_id = req_data.get("request_id") or next_req_id()
    pick_prefill = "begin_request" if is_initial_request else "reserve_prefill_kv"
    prefiller = await runtime.schedule(pick_prefill, prefiller_score, prefill_affinity_key)
    prefiller_key = prefiller["key"]

    decoder = None
    try:
        response = await send_request_to_service(
            await runtime.get_client(ServerRole.PREFILL, prefiller_key),
            api,
            req_data,
            request_id,
            max_retries=args.max_retries,
            base_delay=args.retry_delay,
        )
        response_json = response.json()
        kv_transfer_params = response_json.get("kv_transfer_params", {})
        if route_reason == "decoder_cache_miss_fallback" and not (
            isinstance(kv_transfer_params, dict) and kv_transfer_params
        ):
            raise BackendContractError(
                "Prefiller returned no KV-transfer metadata; refusing an unverified PD decode leg",
                "missing_prefiller_kv_transfer",
            )
        req_data.pop("kv_transfer_params", None)
        if kv_transfer_params:
            req_data["kv_transfer_params"] = kv_transfer_params
        prefiller_cached_tokens = extract_cached_tokens(response_json)
        decoder, decoder_reason = await _reserve_pd_decoder(
            runtime,
            decoder_score,
            pinned_decoder_key,
            pinned_decoder_dp_rank,
            session_id,
        )
        # No cancellable operation between D reservation and ownership handoff.
        return InstanceInfo(
            route_mode=RouteMode.PD,
            route_reason=route_reason if decoder_reason != "decoder_unavailable_rebind" else decoder_reason,
            request_id=request_id,
            session_id=session_id,
            prefiller_key=prefiller_key,
            prefiller_score=prefiller_score,
            decoder_key=decoder["key"],
            decoder_score=decoder_score,
            decoder_host=decoder["host"],
            decoder_port=decoder["port"],
            decoder_dp_rank=decoder["dp_rank"],
            decoder_engine_epoch=decoder["engine_epoch"],
            prefiller_cached_tokens=prefiller_cached_tokens,
            prefill_affinity_key=prefill_affinity_key,
        )
    except (Exception, asyncio.CancelledError):
        with anyio.CancelScope(shield=True):
            if decoder is not None:
                await runtime.schedule("release_decoder", decoder["key"], decoder_score)
            await _abort_prefill_selection(
                runtime, prefiller_key, prefiller_score, is_initial_request=is_initial_request
            )
        raise


# delta for decoder_append_prefill: bypass P and require a cache hit on the owner Decoder/rank.
async def assign_decoder_local(
    req_data: dict,
    request_length: int,
    route: RoutePlan,
) -> InstanceInfo:
    if route.pinned_decoder_key is None or route.pinned_decoder_dp_rank is None:
        raise RuntimeError("Decoder-local route requires a pinned Decoder and DP rank")
    runtime = get_runtime()
    decoder_score = calculate_decode_score(request_length)
    decoder = await runtime.schedule(
        "begin_decoder_request", route.pinned_decoder_key, decoder_score, route.pinned_decoder_dp_rank
    )
    req_data["vllm_xargs"] = req_data.get("vllm_xargs") or {}
    req_data["vllm_xargs"]["require_decoder_cache_hit"] = 1
    return InstanceInfo(
        route_mode=RouteMode.DECODER_LOCAL,
        route_reason=route.reason,
        request_id=req_data.get("request_id") or next_req_id(),
        session_id=route.session_id,
        prefill_affinity_key=route.prefill_affinity_key,
        decoder_key=decoder["key"],
        decoder_score=decoder_score,
        decoder_host=decoder["host"],
        decoder_port=decoder["port"],
        decoder_dp_rank=decoder["dp_rank"],
        decoder_engine_epoch=decoder["engine_epoch"],
    )


# delta for decoder_append_prefill: dispatch P/D or D-local, rebinding unavailable owners through P/D.
async def assign_request(api: str, req_data: dict, request_length: int, route: RoutePlan) -> InstanceInfo:
    if route.mode is RouteMode.DECODER_LOCAL:
        try:
            return await assign_decoder_local(req_data, request_length, route)
        except RuntimeError:
            logger.warning(
                "Decoder-local route for session %s lost its pinned Decoder; falling back to PD",
                route.session_id,
            )
            if route.session_id is not None:
                await get_runtime().schedule("reset_session_binding", route.session_id)
            route.pinned_decoder_key = None
            route.pinned_decoder_dp_rank = None
            route.reason = "decoder_unavailable_fallback"
    return await assign_pd(
        api,
        req_data,
        request_length,
        is_initial_request=True,
        session_id=route.session_id,
        pinned_decoder_key=route.pinned_decoder_key,
        pinned_decoder_dp_rank=route.pinned_decoder_dp_rank,
        route_reason=route.reason,
        prefill_affinity_key=route.prefill_affinity_key,
    )


# delta for decoder_append_prefill: reassign either route without double release while retaining session owner/rank.
async def reassign_instances(
    api: str,
    req_data: Any,
    request_length: int,
    previous_instance: InstanceInfo,
    *,
    previous_prefiller_kv_released: bool,
    route_reason: str = "recomputed_fallback",
) -> InstanceInfo:
    runtime = get_runtime()
    if not previous_prefiller_kv_released and previous_instance.prefiller_key is not None:
        await runtime.schedule("release_prefill_kv", previous_instance.prefiller_key, previous_instance.prefiller_score)
    previous_instance.prefiller_key = None
    await runtime.schedule("release_decoder", previous_instance.decoder_key, previous_instance.decoder_score)
    # If P admission fails, the caller still owns the old InstanceInfo and
    # finishes its request count. Its D reservation has already been released.
    previous_instance.decoder_score = 0.0
    return await assign_pd(
        api,
        req_data,
        request_length,
        is_initial_request=False,
        session_id=previous_instance.session_id,
        pinned_decoder_key=previous_instance.decoder_key,
        pinned_decoder_dp_rank=previous_instance.decoder_dp_rank,
        route_reason=route_reason,
        prefill_affinity_key=previous_instance.prefill_affinity_key,
    )


# delta for decoder_append_prefill: replay parsed events or response bytes and always close the underlying generator.
async def _replay_first_chunk(first_chunk: dict[str, Any] | bytes, gen: Any):
    """Replay a pre-read first chunk, then stream the rest of ``gen``.

    ``handle_completions_impl`` pre-reads the first chunk of the decode stream
    before committing the ASGI response head so an initial decode error can be
    returned with the real HTTP status; this replays that chunk so the client
    still receives the full stream.
    """
    try:
        if first_chunk != b"":
            yield first_chunk
        async for chunk in gen:
            yield chunk
    finally:
        await gen.aclose()


# delta for decoder_append_prefill: finalize resources and sessions even if the response body never starts.
class CleanupStreamingResponse(StreamingResponse):
    """Retain cleanup ownership even when the body iterator never starts."""

    def __init__(self, content, *, finalize, **kwargs):
        super().__init__(content, **kwargs)
        self.finalize = finalize

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Starlette may cancel its body task before its first iteration.
            # Closing an unstarted async generator does not execute its finally.
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    await self.finalize()


# delta for decoder_append_prefill: validate session requests, bind owners, and finalize each turn.
async def handle_completions_impl(api: str, request: Request):
    runtime = get_runtime()
    args = get_global_args()
    request_released = False
    session_finalized = False
    released_kv = False
    try:
        req_body = await request.body()
        # Recompute mutates nested fields; keep Starlette's cached JSON untouched.
        req_data = json.loads(req_body)
        options = req_data.get("stream_options")
        if options is None:
            options = {}
        elif not isinstance(options, dict):
            error = {
                "message": "stream_options must be an object or null.",
                "type": "invalid_request_error",
                "param": "stream_options",
            }
            return JSONResponse(status_code=400, content={"error": error})
        if request_id := request.headers.get("X-Request-Id"):
            req_data["request_id"] = request_id
        request_length = len(req_body)
        try:
            route = await plan_request_route(request, req_data)
        except SessionBusyError as exc:
            # Keep the exception text out of the client response; it may carry
            # internal routing detail that external users must not see.
            logger.info("Session conflict on %s: %s", api, exc)
            return JSONResponse(
                status_code=409,
                content={
                    "error": {
                        "message": "Session is busy with an in-flight request",
                        "type": "session_conflict",
                        "code": "session_busy",
                    }
                },
            )

        async def finish_session_once(success: bool) -> None:
            nonlocal session_finalized
            reserved_id = route.session_id or route.reservation_only_session_id
            if reserved_id is not None and not session_finalized:
                # A P/D-only batch releases the reservation without advancing the bound session.
                advance_turn = success and route.session_id is not None
                await runtime.schedule("finish_session", reserved_id, advance_turn)
                session_finalized = True

        instance_info = await assign_request(api, req_data, request_length, route)
        logger.info(
            "Request %s session=%s route=%s reason=%s decoder=%s dp_rank=%s engine_epoch=%s affinity=proxy_hint",
            instance_info.request_id,
            instance_info.session_id,
            instance_info.route_mode.value,
            instance_info.route_reason,
            instance_info.decoder_key,
            instance_info.decoder_dp_rank,
            instance_info.decoder_engine_epoch,
        )
        stream_flag = bool(req_data.get("stream", False))
        streaming_echo = stream_flag and bool(req_data.get("echo", False))
        initial_route = instance_info.route_mode.value
        chat_flag = "messages" in req_data
        budget_key = (
            "max_completion_tokens" if chat_flag and req_data.get("max_completion_tokens") is not None else "max_tokens"
        )
        # We stop reading at recompute, before the decoder's final usage event.
        include_usage = options.get("include_usage", False)
        continuous_usage = include_usage and options.get("continuous_usage_stats", False)
        pd_options = dict(options, include_usage=True, continuous_usage_stats=True) if stream_flag else None
        if pd_options and instance_info.route_mode is RouteMode.PD:
            req_data["stream_options"] = pd_options

        if "prompt" in req_data:
            origin_prompt = req_data["prompt"]
        elif chat_flag:
            messages = req_data["messages"]
            origin_prompt = messages[0].get("content", "")
        else:
            origin_prompt = ""

        # Pre-open the decode response BEFORE committing the ASGI 200 head so an
        # initial decode 4xx/5xx/connection failure can be returned with the real
        # HTTP status code instead of an empty 200. On success the opened stream
        # (first chunk already read) is handed to generate_stream via these vars.
        preopened_gen = None
        decoder_client = await runtime.get_client(ServerRole.DECODE, instance_info.decoder_key)
        preopened_gen = stream_service_response(
            decoder_client,
            api,
            req_data,
            request_id=instance_info.request_id,
            decoder_dp_rank=instance_info.decoder_dp_rank,
            max_retries=args.max_retries,
            base_delay=args.retry_delay,
        )
        try:
            preopened_first = await anext(preopened_gen, b"")
        except httpx.HTTPStatusError as exc:
            await _finish_instance(runtime, instance_info, release_prefill_kv=True)
            request_released = True
            await finish_session_once(False)
            return Response(
                content=exc.response.content, status_code=exc.response.status_code, media_type="application/json"
            )
        except httpx.RequestError as exc:
            await _finish_instance(runtime, instance_info, release_prefill_kv=True)
            request_released = True
            await finish_session_once(False)
            # Log the upstream error server-side; the client gets a static
            # message so no internal exception detail leaks out.
            logger.warning("Decode backend request to %s failed: %s", api, exc)
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": f"Decode backend request to {api} failed",
                        "type": "upstream_error",
                        "code": "decode_backend_unavailable",
                    }
                },
            )

        if route.session_id is not None:
            try:
                await runtime.schedule(
                    "bind_session_decoder", route.session_id, instance_info.decoder_key, instance_info.decoder_dp_rank
                )
            except RuntimeError as exc:
                await _finish_instance(runtime, instance_info, release_prefill_kv=True)
                request_released = True
                await finish_session_once(False)
                # Log the affinity failure server-side; the client gets a
                # static message so no internal exception detail leaks out.
                logger.warning("Failed to bind session decoder on %s: %s", api, exc)
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": {
                            "message": "Decoder affinity is unavailable",
                            "type": "session_affinity_error",
                            "code": "decoder_affinity_unavailable",
                        }
                    },
                )

        response_status_code = 200

        async def generate_stream():
            nonlocal instance_info
            nonlocal request_released, released_kv
            nonlocal preopened_gen, preopened_first
            nonlocal response_status_code
            generated_token = ""
            gen = None
            retry_count = 0
            retry = True
            reported_prefiller_cached_tokens = instance_info.prefiller_cached_tokens
            stream_succeeded = False
            stream_had_error = False
            local_admission_pending = stream_flag and instance_info.route_mode is RouteMode.DECODER_LOCAL
            pending_admission_chunks: list[bytes] = []

            released_kv = instance_info.prefiller_key is None

            try:
                while retry:
                    retry = False
                    token_count = 0 if stream_flag else None
                    if preopened_gen is not None:
                        # First iteration: consume the decode stream pre-opened by the
                        # caller so initial 4xx/5xx could be returned with the real status.
                        gen = _replay_first_chunk(preopened_first, preopened_gen)
                        preopened_gen = None
                    else:
                        decoder_client = await runtime.get_client(ServerRole.DECODE, instance_info.decoder_key)
                        gen = stream_service_response(
                            decoder_client,
                            api,
                            req_data,
                            request_id=instance_info.request_id,
                            decoder_dp_rank=instance_info.decoder_dp_rank,
                            max_retries=args.max_retries,
                            base_delay=args.retry_delay,
                        )
                    async for event in gen:
                        if not released_kv and event != b"" and instance_info.prefiller_key is not None:
                            await runtime.schedule(
                                "release_prefill_kv", instance_info.prefiller_key, instance_info.prefiller_score
                            )
                            released_kv = True
                        if not isinstance(event, bytes):
                            chunk_json = event
                        elif event == SSE_DONE:
                            for pending_chunk in pending_admission_chunks:
                                yield pending_chunk
                            pending_admission_chunks.clear()
                            yield event
                            continue
                        else:
                            try:
                                body = event.decode("utf-8").strip()
                                if not body:
                                    continue
                                chunk_json = json.loads(body)
                            except (UnicodeDecodeError, json.JSONDecodeError):
                                logger.debug("Passing through an invalid JSON response: %s", event)
                                yield event
                                continue
                        # HTTP headers describe the initial route and cannot be
                        # changed after streaming starts. The final JSON (or
                        # parsed SSE chunks) records any recompute recovery so
                        # clients can distinguish P fallback from D-local reuse.
                        # delta for decoder_append_prefill: report route, owner/rank, and fallback outcomes.
                        chunk_json["proxy_metrics"] = {
                            "initial_route": initial_route,
                            "final_route": instance_info.route_mode.value,
                            "recovered": retry_count > 0,
                            "recovery_count": retry_count,
                            "admission_fallback": instance_info.route_reason == "decoder_cache_miss_fallback",
                            "fallback_reason": (
                                "decoder_cache_miss"
                                if instance_info.route_reason == "decoder_cache_miss_fallback"
                                else None
                            ),
                            "decoder_owner": instance_info.decoder_key,
                            "decoder_dp_rank": instance_info.decoder_dp_rank,
                            "decoder_engine_epoch": instance_info.decoder_engine_epoch,
                            "cached_tokens_source": (
                                "prefiller" if instance_info.prefiller_key is not None else "decoder"
                            ),
                        }
                        if stream_flag and chunk_json.get("error") is not None:
                            # vLLM can finish an error event with a normal [DONE].
                            stream_had_error = True
                        choices = chunk_json.get("choices", [])
                        usage = chunk_json.get("usage") or {}
                        if stream_flag and usage and not continuous_usage and instance_info.route_mode is RouteMode.PD:
                            if choices:
                                del chunk_json["usage"]
                            elif not include_usage and chunk_json.get("choices") == [] and "error" not in chunk_json:
                                continue
                        if not choices or not stream_flag:
                            update_cached_tokens_in_chunk(chunk_json, reported_prefiller_cached_tokens)
                        if not choices:
                            chunk = encode_response_chunk(chunk_json, stream_flag)
                            if local_admission_pending:
                                pending_admission_chunks.append(chunk)
                            else:
                                yield chunk
                            continue

                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        message = choice.get("message") or {}
                        content = delta.get("content") or message.get("content") or choice.get("text") or ""
                        generated_token += content

                        stop_reason = choice.get("stop_reason")
                        # delta for decoder_append_prefill: retry local misses via P/D; fail on KV loss after output.
                        if stop_reason == "recomputed" and instance_info.route_mode is RouteMode.DECODER_LOCAL:
                            # Local append supports CPU KV offload/restore only.
                            # Older backends may still signal return-to-P on
                            # offload failure; never replay that local request.
                            raise BackendContractError(
                                "Decoder-local KV offload failed; Prefiller recomputation is unsupported",
                                "decoder_offload_failed",
                            )
                        if stop_reason == DECODER_CACHE_LOST_AFTER_OUTPUT:
                            raise BackendContractError(
                                "Decoder lost KV after output; replay would duplicate tokens",
                                "decoder_cache_lost_after_output",
                            )
                        if stop_reason == DECODER_CACHE_MISS:
                            if instance_info.route_mode is not RouteMode.DECODER_LOCAL:
                                raise BackendContractError(
                                    "Invalid Decoder cache-miss admission response",
                                    "invalid_decoder_cache_miss",
                                )
                            if streaming_echo and not local_admission_pending:
                                raise BackendContractError(
                                    "Decoder reported a cache miss after forwarding output",
                                    "decoder_cache_lost_after_output",
                                )
                            # This is an admission fallback, not recovery after
                            # Decoder prefill. Preserve the entire original
                            # prompt/history and generation budget.
                            pending_admission_chunks.clear()
                            local_admission_pending = False
                            await gen.aclose()
                            req_data.get("vllm_xargs", {}).pop("require_decoder_cache_hit", None)
                            if pd_options:
                                req_data["stream_options"] = pd_options
                            generated_token = ""
                            retry_count += 1
                            retry = True
                            try:
                                instance_info = await reassign_instances(
                                    api,
                                    req_data,
                                    request_length,
                                    instance_info,
                                    previous_prefiller_kv_released=released_kv,
                                    route_reason="decoder_cache_miss_fallback",
                                )
                            except BackendContractError:
                                raise
                            except Exception as exc:
                                raise BackendContractError(
                                    "P-to-D fallback failed after Decoder cache miss",
                                    "decoder_cache_miss_fallback_failed",
                                ) from exc
                            instance_info.route_reason = "decoder_cache_miss_fallback"
                            released_kv = False
                            reported_prefiller_cached_tokens = instance_info.prefiller_cached_tokens
                            if route.session_id is not None:
                                await runtime.schedule(
                                    "bind_session_decoder",
                                    route.session_id,
                                    instance_info.decoder_key,
                                    instance_info.decoder_dp_rank,
                                )
                            break
                        # Older decoders may return only token IDs. Never estimate from SSE frames.
                        if token_count is not None:
                            ids = choice.get("token_ids")
                            token_count = token_count + len(ids) if isinstance(ids, list) else None
                        if stop_reason == "recomputed":
                            # Usage is cumulative within this attempt, including the recompute frame.
                            completion_tokens = (
                                usage.get("completion_tokens", token_count) if isinstance(usage, dict) else None
                            )
                            previous_max_tokens = req_data.get(budget_key)
                            if previous_max_tokens is None:
                                previous_max_tokens = 16
                            if type(completion_tokens) is not int or not 0 <= completion_tokens < previous_max_tokens:
                                raise BackendContractError(
                                    "Missing, invalid or exhausted recompute token budget", "invalid_recompute_budget"
                                )
                            req_data[budget_key] = previous_max_tokens - completion_tokens
                            retry = True
                            retry_count += 1
                            if chat_flag:
                                messages[0]["content"] = (
                                    origin_prompt
                                    + ([{"type": "text", "text": generated_token}] if generated_token else [])
                                    if isinstance(origin_prompt, list)
                                    else (origin_prompt or "") + generated_token
                                )
                            else:
                                req_data["prompt"] = origin_prompt + generated_token
                            tmp_request_length = len(json.dumps(req_data).encode("utf-8"))
                            instance_info = await reassign_instances(
                                api,
                                req_data,
                                tmp_request_length,
                                instance_info,
                                previous_prefiller_kv_released=released_kv,
                            )
                            reported_prefiller_cached_tokens = instance_info.prefiller_cached_tokens
                            if route.session_id is not None:
                                await runtime.schedule(
                                    "bind_session_decoder",
                                    route.session_id,
                                    instance_info.decoder_key,
                                    instance_info.decoder_dp_rank,
                                )
                            logger.info(
                                "Request %s session=%s route=%s reason=%s decoder=%s dp_rank=%s engine_epoch=%s",
                                instance_info.request_id,
                                instance_info.session_id,
                                instance_info.route_mode.value,
                                instance_info.route_reason,
                                instance_info.decoder_key,
                                instance_info.decoder_dp_rank,
                                instance_info.decoder_engine_epoch,
                            )
                            released_kv = False
                            break
                        if retry_count > 0 and not stream_flag:
                            if chat_flag:
                                choice["message"]["content"] = generated_token
                            else:
                                choice["text"] = generated_token
                        chunk = encode_response_chunk(chunk_json, stream_flag)
                        # delta for decoder_append_prefill: release buffered metadata after local admission succeeds.
                        if local_admission_pending:
                            # Chat's separate echo choice omits token_ids. Engine
                            # output choices set it explicitly, even to null.
                            # Completion attaches prompt_token_ids to the first
                            # echoed choice, which can also carry a generated token.
                            output_choices = choices
                            if streaming_echo:
                                if chat_flag:
                                    output_choices = [choice for choice in choices if "token_ids" in choice]
                                else:
                                    output_choices = [
                                        choice for choice in choices if choice.get("prompt_token_ids") is None
                                    ]
                            has_output = any(
                                candidate.get("token_ids")
                                or candidate.get("text")
                                or candidate.get("logprobs")
                                or any(
                                    value for name, value in (candidate.get("delta") or {}).items() if name != "role"
                                )
                                for candidate in output_choices
                            )
                            # Keep echo-only finishes buffered until DONE, since
                            # another choice can still report a zero-token miss.
                            finished = not streaming_echo and any(
                                candidate.get("finish_reason") is not None for candidate in choices
                            )
                            if not has_output and not finished:
                                pending_admission_chunks.append(chunk)
                                continue
                            local_admission_pending = False
                            for pending_chunk in pending_admission_chunks:
                                yield pending_chunk
                            pending_admission_chunks.clear()
                        yield chunk
                stream_succeeded = not stream_had_error
            except asyncio.CancelledError:
                logger.warning(
                    "Streaming from decoder %s:%s was cancelled; releasing request %s resources",
                    instance_info.decoder_host,
                    instance_info.decoder_port,
                    instance_info.request_id,
                )
                raise
            # delta for decoder_append_prefill: surface failures and finalize resources and session state.
            except BackendContractError as exc:
                response_status_code = 502
                logger.error("Request %s failed routing gate: %s", instance_info.request_id, exc)
                yield encode_response_chunk(
                    {
                        # The exception text stays server-side (logged above);
                        # the client gets a static message.
                        "error": {
                            "message": "Backend routing contract violation",
                            "type": "proxy_routing_gate",
                            "code": exc.code,
                        },
                        "proxy_metrics": {
                            "initial_route": initial_route,
                            "final_route": instance_info.route_mode.value,
                            "recovered": retry_count > 0,
                            "recovery_count": retry_count,
                            "gate_failed": True,
                        },
                    },
                    stream_flag,
                )
            except Exception as exc:
                response_status_code = 502
                logger.error(
                    "Error during streaming from decoder %s:%s: %s while handling request %s; releasing prefiller KV",
                    instance_info.decoder_host,
                    instance_info.decoder_port,
                    exc,
                    instance_info.request_id,
                )
                yield encode_response_chunk(
                    {
                        "error": {"message": "Decoder response stream failed", "type": "proxy_stream_error"},
                    },
                    stream_flag,
                )
            finally:
                with anyio.CancelScope(shield=True):
                    try:
                        try:
                            if gen is not None:
                                await gen.aclose()
                        finally:
                            await _finish_instance(runtime, instance_info, release_prefill_kv=not released_kv)
                            released_kv = True
                            request_released = True
                    finally:
                        await finish_session_once(stream_succeeded)
                        logger.info(
                            "Request %s session=%s completed=%s decoder=%s dp_rank=%s engine_epoch=%s",
                            instance_info.request_id,
                            instance_info.session_id,
                            stream_succeeded,
                            instance_info.decoder_key,
                            instance_info.decoder_dp_rank,
                            instance_info.decoder_engine_epoch,
                        )

        media_type = "text/event-stream; charset=utf-8" if stream_flag else "application/json"
        response_headers = routing_response_headers(instance_info)
        response_gen = generate_stream()
        response_content = response_gen
        if not stream_flag:
            # Resolve admission fallback before committing a non-streaming HTTP
            # status. Leave the generator paused at its response so ownership
            # and the session busy guard remain live until delivery or cleanup.
            first_response_chunk = await anext(response_gen, b"")
            response_content = _replay_first_chunk(first_response_chunk, response_gen)

        # delta for decoder_append_prefill: retain cleanup ownership until response delivery or finalization.
        async def finalize_response_once():
            nonlocal request_released, released_kv
            try:
                try:
                    await response_gen.aclose()
                finally:
                    if preopened_gen is not None:
                        await preopened_gen.aclose()
            finally:
                try:
                    if not request_released:
                        await _finish_instance(runtime, instance_info, release_prefill_kv=not released_kv)
                        request_released = True
                        released_kv = True
                finally:
                    await finish_session_once(False)

        return CleanupStreamingResponse(
            response_content,
            finalize=finalize_response_once,
            status_code=response_status_code,
            media_type=media_type,
            headers=response_headers,
        )
    # delta for decoder_append_prefill: close pre-opened streams and release sessions on cancellation before delivery.
    except asyncio.CancelledError:
        with anyio.CancelScope(shield=True):
            try:
                if "preopened_gen" in locals() and preopened_gen is not None:
                    await preopened_gen.aclose()
            finally:
                try:
                    if not request_released and "instance_info" in locals():
                        await _finish_instance(runtime, instance_info, release_prefill_kv=not released_kv)
                        request_released = True
                finally:
                    if "finish_session_once" in locals():
                        await finish_session_once(False)
        raise
    except Exception as e:
        import traceback

        exc_info = sys.exc_info()
        print(f"Error occurred in disagg prefill proxy server - {api} endpoint")
        print("".join(traceback.format_exception(*exc_info)))
        if not request_released and "instance_info" in locals():
            await _finish_instance(runtime, instance_info, release_prefill_kv=True)
            request_released = True
        if "finish_session_once" in locals():
            await finish_session_once(False)
        if isinstance(e, BackendContractError):
            # e.code is a proxy-defined constant string; the exception message
            # itself stays server-side so no internal detail leaks out.
            logger.warning("Backend contract violation on %s (code=%s): %s", api, e.code, e)
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": "Backend routing contract violation",
                        "type": "proxy_routing_gate",
                        "code": e.code,
                    },
                    "proxy_metrics": {"gate_failed": True},
                },
            )
        if isinstance(e, httpx.HTTPStatusError) and e.response is not None:
            try:
                err_body = e.response.json()
            except Exception:
                err_body = {"error": {"message": e.response.text or "upstream error"}}
            return JSONResponse(err_body, status_code=e.response.status_code)
        raise


async def adjust_instances_impl(adjust_mode: str, request: Request):
    req_data = await request.json()
    instance_type = req_data.get("type", "")
    instances = req_data.get("instances", [])
    if isinstance(instances, str):
        instances = [instances]
    parsed_instances = parse_server_addresses(instances)
    all_msg = f"{adjust_mode} {instance_type} instances: {[f'{host}:{port}' for host, port in parsed_instances]}."

    try:
        role = ServerRole(instance_type)
    except ValueError:
        return {
            "error": (
                f"Instance type {instance_type!r} is not supported. "
                f"Only '{ServerRole.PREFILL.value}' and '{ServerRole.DECODE.value}' are allowed."
            )
        }

    scheduler = get_runtime().scheduler

    if adjust_mode == "add":
        waiting_nodes = scheduler.add_instances(role, parsed_instances)
        if waiting_nodes:
            all_msg = f"Instances {waiting_nodes} are waiting to be added."
    elif adjust_mode == "remove":
        need_waiting = scheduler.remove_instances(role, parsed_instances)
        if need_waiting:
            all_msg = (
                f"Instances {[f'{host}:{port}' for host, port in parsed_instances]} "
                "are isolated and waiting to be removed."
            )

    snapshot = scheduler.get_snapshot()
    return {
        "message": all_msg,
        "current_prefill_instances": [f"{server['host']}:{server['port']}" for server in snapshot["prefill_instances"]],
        "current_decode_instances": [f"{server['host']}:{server['port']}" for server in snapshot["decode_instances"]],
    }


@app.post("/v1/completions")
@with_cancellation
async def handle_completions(request: Request):
    return await handle_completions_impl("/completions", request)


@app.post("/v1/chat/completions")
@with_cancellation
async def handle_chat_completions(request: Request):
    return await handle_completions_impl("/chat/completions", request)


async def handle_models_impl():
    runtime = get_runtime()
    request_id = next_req_id()
    await runtime.sync_clients()
    snapshot = runtime.scheduler.get_snapshot()
    candidates = [(ServerRole.PREFILL, s) for s in snapshot["prefill_instances"]] + [
        (ServerRole.DECODE, s) for s in snapshot["decode_instances"]
    ]
    if not candidates:
        return JSONResponse(status_code=503, content={"error": "No available backend instances"})
    failures: list[str] = []
    for role, server in candidates:
        host, port = server["host"], server["port"]
        key = server_key(host, port)
        try:
            client = await runtime.get_client(role, key)
            response = await client.get("/models", headers=auth_headers(request_id), timeout=3.0)
            response.raise_for_status()
            return Response(content=response.content, media_type="application/json")
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            logger.warning("GET /models from %s:%s failed: %s", host, port, exc)
            failures.append(f"{host}:{port}")
    return JSONResponse(
        status_code=503,
        content={
            "error": "All backend instances failed to serve /v1/models",
            "failed": failures,
        },
    )


@app.get("/v1/models")
async def handle_models():
    return await handle_models_impl()


@app.post("/reset_prefix_cache")
async def reset_prefix_cache(request: Request):
    params = dict(request.query_params)
    runtime = get_runtime()
    await runtime.sync_clients()
    snapshot = runtime.scheduler.get_snapshot()
    backend_instances = [(ServerRole.PREFILL, server) for server in snapshot["prefill_instances"]] + [
        (ServerRole.DECODE, server) for server in snapshot["decode_instances"]
    ]
    failures: list[str] = []
    for role, server in backend_instances:
        base_url = build_server_url(server["host"], server["port"])
        try:
            client = await runtime.get_client(role, server_key(server["host"], server["port"]))
            resp = await client.post(f"{base_url}/reset_prefix_cache", params=params)
            resp.raise_for_status()
        except Exception as e:
            logger.error("reset_prefix_cache failed for %s: %s", base_url, e)
            failures.append(base_url)
    # delta for decoder_append_prefill: invalidate session owners after backend prefix-cache reset.
    runtime.scheduler.invalidate_all_sessions()
    if failures:
        return JSONResponse(status_code=500, content={"failed": failures})
    return Response(status_code=200)


@app.get("/healthcheck")
async def healthcheck():
    return get_runtime().scheduler.healthcheck()


@app.post("/instances/add")
async def handle_add_instances(request: Request):
    return await adjust_instances_impl("add", request)


@app.post("/instances/remove")
async def handle_remove_instances(request: Request):
    return await adjust_instances_impl("remove", request)


if __name__ == "__main__":
    global_args = parse_args()
    setup_logging(global_args.log_level)
    bootstrap_parent_process(global_args)

    module_name = f"{__package__}.{Path(__file__).stem}" if __package__ else Path(__file__).stem
    try:
        uvicorn.run(
            f"{module_name}:create_app",
            host=global_args.host,
            port=global_args.port,
            workers=global_args.workers,
            factory=True,
            app_dir=str(Path(__file__).resolve().parent),
        )
    finally:
        cleanup_manager_config(global_args.port)
