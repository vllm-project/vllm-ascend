# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Patch the stock vLLM Agent Hint extension points for the current main.

The companion vLLM changes are not available in stock vLLM yet.  This patch
installs the same lifecycle hooks as the old development branch, but adapts
them to the current vLLM scheduler/cache interfaces.  Stock installations stay
on the no-op manager; the Ascend backend is used only when the typed Agent
Hint configuration enables it.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from inspect import signature
from typing import TYPE_CHECKING, Any, Protocol

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock
    from vllm.v1.request import Request

logger = init_logger(__name__)

_AGENT_HINT_MODULE_NAME = "vllm.v1.core.agent_hint_manager"

_PATCHED = False


@dataclass(frozen=True)
class AgentHintManagerContext:
    """Dependencies exposed to an out-of-tree Agent Hint implementation."""

    vllm_config: VllmConfig
    kv_cache_manager: KVCacheManager
    connector: Any | None
    add_request: Callable[[Request], None]
    block_size: int
    hash_block_size: int


class AgentHintManager:
    """No-op base class when no Agent Hint backend supports the platform."""

    def is_kvc_management_request(self, request: Request) -> bool:
        return False

    def register_kvc_management_request(self, request: Request) -> dict | None:
        return None

    def on_request_added(self, request: Request) -> None:
        return None

    def on_request_scheduled(self, request: Request) -> None:
        return None

    def on_step(self, num_unfinished_requests: int) -> None:
        return None

    def on_request_finished(self, request: Request) -> None:
        return None

    def has_pending_work(self) -> bool:
        return False

    def shutdown(self) -> None:
        return None


class AgentHintBackend(Protocol):
    """Plugin backend providing the runtime components used by this patch."""

    def is_supported(self) -> bool: ...

    def create_agent_hint_manager(self, context: AgentHintManagerContext) -> AgentHintManager: ...

    def create_kv_cache_block(self, block_id: int) -> KVCacheBlock: ...

    def create_free_kv_cache_block_queue(self, blocks: list[KVCacheBlock]) -> FreeKVCacheBlockQueue: ...


_BACKENDS: dict[str, AgentHintBackend] = {}


def register_agent_hint_backend(name: str, backend: AgentHintBackend) -> None:
    existing = _BACKENDS.get(name)
    if existing is not None and existing is not backend:
        raise ValueError(f"Agent Hint backend {name!r} is already registered")
    _BACKENDS[name] = backend


def get_agent_hint_backend() -> AgentHintBackend | None:
    backends = [backend for backend in _BACKENDS.values() if backend.is_supported()]
    if not backends:
        return None
    if len(backends) > 1:
        raise RuntimeError("Multiple Agent Hint backends support the active platform")
    return backends[0]


def create_agent_hint_manager(context: AgentHintManagerContext) -> AgentHintManager:
    backend = get_agent_hint_backend()
    if backend is None:
        return AgentHintManager()
    return backend.create_agent_hint_manager(context)


def _install_agent_hint_module() -> None:
    """Expose the hook definitions at the companion vLLM module path."""
    module = types.ModuleType(_AGENT_HINT_MODULE_NAME)
    module.__dict__.update(
        {
            "AgentHintManagerContext": AgentHintManagerContext,
            "AgentHintManager": AgentHintManager,
            "AgentHintBackend": AgentHintBackend,
            "register_agent_hint_backend": register_agent_hint_backend,
            "get_agent_hint_backend": get_agent_hint_backend,
            "create_agent_hint_manager": create_agent_hint_manager,
        }
    )
    sys.modules[_AGENT_HINT_MODULE_NAME] = module
    import vllm.v1.core as core

    core.agent_hint_manager = module


def _normalize_agent_hint(raw_agent_hint: Any) -> dict | None:
    """Normalize dict-like or Pydantic Agent Hint payloads to a plain dict."""
    if raw_agent_hint is None:
        return None

    model_dump = getattr(raw_agent_hint, "model_dump", None)
    if callable(model_dump):
        agent_hint = model_dump()
    elif isinstance(raw_agent_hint, Mapping):
        agent_hint = dict(raw_agent_hint)
    else:
        logger.warning(
            "Ignoring invalid agent_hint: expected a mapping or pydantic model, got %s.",
            type(raw_agent_hint).__name__,
        )
        return None

    if not isinstance(agent_hint, Mapping):
        logger.warning(
            "Ignoring invalid agent_hint: model_dump returned %s, expected a mapping.",
            type(agent_hint).__name__,
        )
        return None
    if not agent_hint.get("session_id"):
        logger.warning("Ignoring agent_hint without session_id.")
        return None

    context_management = agent_hint.get("context_management")
    if (
        isinstance(context_management, Mapping)
        and not context_management.get("manage_request")
        and not context_management.get("edits")
    ):
        context_management["edits"] = []

    return dict(agent_hint)


def _patch_engine_types() -> None:
    """Extend msgspec engine types with Agent Hint fields.

    These are structs, so dynamic attributes on instances would not survive
    msgpack transport.  Replace both the defining module and already-imported
    module bindings so the frontend and engine decode the same subclasses.
    """
    import vllm.v1.engine as engine_module
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, EngineCoreRequest

    if getattr(EngineCoreRequest, "_ascend_agent_hint_subclass", False):
        return

    if not hasattr(EngineCoreOutputs, "have_agent_hint_outputs"):

        def have_agent_hint_outputs(self) -> bool:
            return any(getattr(output, "agent_hint_response", None) for output in self.outputs)

        EngineCoreOutputs.have_agent_hint_outputs = have_agent_hint_outputs  # type: ignore[attr-defined]

    class AgentHintEngineCoreRequest(EngineCoreRequest):
        """Stock engine request plus the opaque Agent Hint payload."""

        _ascend_agent_hint_subclass = True
        agent_hint: dict | None = None

    class AgentHintEngineCoreOutput(EngineCoreOutput):
        """Stock engine output plus the Agent Hint management response."""

        _ascend_agent_hint_subclass = True
        agent_hint_response: dict | None = None

    # With postponed annotations, msgspec resolves the output item type in
    # this module's globals rather than in this function's local scope.
    globals()["AgentHintEngineCoreOutput"] = AgentHintEngineCoreOutput

    class AgentHintEngineCoreOutputs(EngineCoreOutputs):
        """Stock engine output batch with Agent Hint response detection."""

        _ascend_agent_hint_subclass = True
        outputs: list[AgentHintEngineCoreOutput] = []

        def have_agent_hint_outputs(self) -> bool:
            return any(output.agent_hint_response for output in self.outputs)

    replacements = {
        "EngineCoreRequest": AgentHintEngineCoreRequest,
        "EngineCoreOutput": AgentHintEngineCoreOutput,
        "EngineCoreOutputs": AgentHintEngineCoreOutputs,
    }
    originals = {
        "EngineCoreRequest": EngineCoreRequest,
        "EngineCoreOutput": EngineCoreOutput,
        "EngineCoreOutputs": EngineCoreOutputs,
    }
    for name, replacement in replacements.items():
        setattr(engine_module, name, replacement)

    candidate_modules = (
        "vllm.v1.engine.async_llm",
        "vllm.v1.engine.core",
        "vllm.v1.engine.core_client",
        "vllm.v1.engine.coordinator",
        "vllm.v1.engine.input_processor",
        "vllm.v1.engine.output_processor",
    )
    for module_name in candidate_modules:
        module = sys.modules.get(module_name)
        if module is None:
            continue
        for name, replacement in replacements.items():
            if getattr(module, name, None) is originals[name]:
                setattr(module, name, replacement)


def _patch_request() -> None:
    from vllm.v1.request import Request

    original_init = Request.__init__
    original_from_engine_core_request = Request.from_engine_core_request.__func__

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        agent_hint = kwargs.pop("agent_hint", None)
        is_prefetch_req = bool(kwargs.pop("is_prefetch_req", False))
        original_init(self, *args, **kwargs)
        self.agent_hint = agent_hint
        self.is_prefetch_req = is_prefetch_req
        if is_prefetch_req and self.prompt_token_ids is not None:
            self.num_prompt_tokens = len(self.prompt_token_ids)

    def from_engine_core_request(cls, request: Any, *args: Any, **kwargs: Any) -> Request:
        new_request = original_from_engine_core_request(cls, request, *args, **kwargs)
        new_request.agent_hint = getattr(request, "agent_hint", None)
        return new_request

    Request.__init__ = __init__  # type: ignore[method-assign]
    Request.from_engine_core_request = classmethod(from_engine_core_request)  # type: ignore[method-assign]


def _patch_block_pool() -> None:
    from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue

    if not hasattr(FreeKVCacheBlockQueue, "on_block_meta_changed"):

        def on_block_meta_changed(self, block: Any) -> None:
            """No-op hook for plugin queues that re-evaluate block metadata."""
            return None

        FreeKVCacheBlockQueue.on_block_meta_changed = on_block_meta_changed  # type: ignore[method-assign]

    original_init = BlockPool.__init__

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        backend = get_agent_hint_backend()
        if backend is None or not self.blocks:
            return
        self.blocks = [backend.create_kv_cache_block(block.block_id) for block in self.blocks]
        pool_ref = getattr(self, "_weak_self", None)
        if pool_ref is None:
            pool_ref = self
        for block in self.blocks:
            if getattr(block, "pool", None) is None:
                block.pool = pool_ref
        self.free_block_queue = backend.create_free_kv_cache_block_queue(self.blocks)
        try:
            self.cached_block_hash_to_block = BlockHashToBlockMap(self.blocks)
        except TypeError:
            logger.error("error happend when agent_hint_backend create cached_block_hash_to_block with kv cache block")
            self.cached_block_hash_to_block = BlockHashToBlockMap()
        self.cached_block_hashes_by_block = {}
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True

    BlockPool.__init__ = __init__  # type: ignore[method-assign]


def _patch_kv_cache_manager() -> None:
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    original_init = KVCacheManager.__init__
    original_allocate_slots = KVCacheManager.allocate_slots
    allocate_signature = signature(original_allocate_slots)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        self._on_blocks_allocated: Callable | None = None
        self._on_block_cache_hit: Callable | None = None
        self._agent_hint_cache_blocks_result = None
        self._agent_hint_in_allocate_slots = False

        # Coordinator managers still return None on current vLLM main.  Derive
        # newly cached blocks from their per-request counters so Agent Hint can
        # observe cache admission without changing every manager subclass.
        original_coordinator_cache_blocks = self.coordinator.cache_blocks

        def coordinator_cache_blocks(request: Any, num_tokens: int, *args: Any, **kwargs: Any) -> Any:
            starts = tuple(
                getattr(manager, "num_cached_block", {}).get(request.request_id, 0)
                for manager in self.coordinator.single_type_managers
            )
            original_coordinator_cache_blocks(request, num_tokens, *args, **kwargs)
            newly_cached_blocks = []
            for manager, start in zip(self.coordinator.single_type_managers, starts, strict=True):
                end = getattr(manager, "num_cached_block", {}).get(request.request_id, start)
                blocks = manager.req_to_blocks.get(request.request_id, [])
                newly_cached_blocks.append(blocks[start:end] if end > start else [])
            result = (tuple(newly_cached_blocks), starts)
            if self._agent_hint_in_allocate_slots:
                self._agent_hint_cache_blocks_result = result
            return result

        self.coordinator.cache_blocks = coordinator_cache_blocks

    def allocate_slots(self, *args: Any, **kwargs: Any) -> Any:
        bound = allocate_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        self._agent_hint_cache_blocks_result = None
        self._agent_hint_in_allocate_slots = True
        try:
            result = original_allocate_slots(self, *args, **kwargs)
        finally:
            self._agent_hint_in_allocate_slots = False
            cache_blocks_result = self._agent_hint_cache_blocks_result
            self._agent_hint_cache_blocks_result = None

        if result is None:
            return result

        request = bound.arguments["request"]
        on_block_cache_hit = self._on_block_cache_hit
        if (
            on_block_cache_hit is not None
            and bound.arguments.get("num_new_computed_tokens", 0) > 0
            and bound.arguments.get("new_computed_blocks") is not None
        ):
            on_block_cache_hit(request, bound.arguments["new_computed_blocks"])

        on_blocks_allocated = self._on_blocks_allocated
        if on_blocks_allocated is not None and cache_blocks_result is not None:
            newly_cached_blocks, cached_blocks_len_before = cache_blocks_result
            if any(newly_cached_blocks):
                on_blocks_allocated(
                    request,
                    self.create_kv_cache_blocks(newly_cached_blocks),
                    cached_blocks_len_before,
                )
        return result

    def register_session_event_callbacks(
        self,
        on_blocks_allocated: Callable | None = None,
        on_block_cache_hit: Callable | None = None,
    ) -> None:
        self._on_blocks_allocated = on_blocks_allocated
        self._on_block_cache_hit = on_block_cache_hit

    original_record_prefix_cache_stats = KVCacheManager.record_prefix_cache_stats

    def record_prefix_cache_stats(self, request: Any, num_hits: int) -> None:
        if getattr(request, "is_prefetch_req", False):
            return
        return original_record_prefix_cache_stats(self, request, num_hits)

    KVCacheManager.record_prefix_cache_stats = record_prefix_cache_stats  # type: ignore[method-assign]
    KVCacheManager.__init__ = __init__  # type: ignore[method-assign]
    KVCacheManager.allocate_slots = allocate_slots  # type: ignore[method-assign]
    KVCacheManager.register_session_event_callbacks = register_session_event_callbacks  # type: ignore[method-assign]


def _patch_scheduler() -> None:
    from vllm.config import set_current_vllm_config
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_ascend.patch.platform.patch_agent_hint_scheduler import ascend_agent_hint_schedule

    original_init = Scheduler.__init__
    original_add_request = Scheduler.add_request
    original_free_blocks = Scheduler._free_blocks
    original_has_requests = Scheduler.has_requests
    original_shutdown = Scheduler.shutdown

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # v0.35.0 constructs the scheduler without an ambient current-config
        # context.  Agent Hint backend discovery and BlockPool customization
        # both need this explicit configuration to distinguish ON from OFF.
        vllm_config = args[0] if args else kwargs.get("vllm_config")
        if vllm_config is None:
            raise TypeError("Scheduler initialization requires vllm_config")
        with set_current_vllm_config(vllm_config):
            original_init(self, *args, **kwargs)
            self.agent_hint_manager = create_agent_hint_manager(
                AgentHintManagerContext(
                    vllm_config=self.vllm_config,
                    kv_cache_manager=self.kv_cache_manager,
                    connector=self.connector,
                    add_request=self.add_request,
                    block_size=self.block_size,
                    hash_block_size=self.hash_block_size,
                )
            )

    def add_request(self, request: Request, *args: Any, **kwargs: Any) -> Any:
        result = original_add_request(self, request, *args, **kwargs)
        self.agent_hint_manager.on_request_added(request)
        return result

    def _free_blocks(self, request: Request) -> None:
        original_free_blocks(self, request)
        self.agent_hint_manager.on_request_finished(request)

    def has_requests(self) -> bool:
        return original_has_requests(self) or self.agent_hint_manager.has_pending_work()

    def shutdown(self) -> None:
        self.agent_hint_manager.shutdown()
        original_shutdown(self)

    def is_agent_hint_management_request(self, request: Request) -> bool:
        return self.agent_hint_manager.is_kvc_management_request(request)

    def register_agent_hint_management_request(self, request: Request) -> dict | None:
        return self.agent_hint_manager.register_kvc_management_request(request)

    # patch_balance_schedule replaces the module-level Scheduler with its
    # subclass before this patch is imported.  Install the stock-v0.35.0
    # implementation on the native base class, not on BalanceScheduler itself:
    # BalanceScheduler.schedule already contains the same Agent Hint hooks and
    # delegates to the base implementation when balancing is disabled.
    schedule_target = Scheduler
    if Scheduler.__name__ == "BalanceScheduler":
        schedule_target = Scheduler.__mro__[1]
    schedule_target.schedule = ascend_agent_hint_schedule  # type: ignore[method-assign]

    Scheduler.__init__ = __init__  # type: ignore[method-assign]
    Scheduler.add_request = add_request  # type: ignore[method-assign]
    Scheduler._free_blocks = _free_blocks  # type: ignore[method-assign]
    Scheduler.has_requests = has_requests  # type: ignore[method-assign]
    Scheduler.shutdown = shutdown  # type: ignore[method-assign]
    Scheduler.is_agent_hint_management_request = is_agent_hint_management_request  # type: ignore[method-assign]
    Scheduler.register_agent_hint_management_request = register_agent_hint_management_request  # type: ignore[method-assign]


def _patch_output_processor() -> None:
    from vllm.outputs import RequestOutput
    from vllm.v1.engine.output_processor import OutputProcessor, RequestState

    original_request_output_init = RequestOutput.__init__
    original_make_request_output = RequestState.make_request_output
    original_new_request_output = RequestState._new_request_output
    original_process_outputs = OutputProcessor.process_outputs

    def request_output_init(self, *args: Any, **kwargs: Any) -> None:
        agent_hint_response = kwargs.pop("agent_hint_response", None)
        original_request_output_init(self, *args, **kwargs)
        self.agent_hint_response = agent_hint_response

    def make_request_output(
        self,
        *args: Any,
        engineCoreOutput: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        if engineCoreOutput is None:
            engineCoreOutput = getattr(self, "_agent_hint_engine_core_output", None)
        self._agent_hint_engine_core_output = engineCoreOutput
        try:
            return original_make_request_output(self, *args, **kwargs)
        finally:
            self._agent_hint_engine_core_output = None

    def new_request_output(
        self,
        *args: Any,
        engineCoreOutput: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        if engineCoreOutput is None:
            engineCoreOutput = getattr(self, "_agent_hint_engine_core_output", None)
        output = original_new_request_output(self, *args, **kwargs)
        if output is not None and engineCoreOutput is not None:
            output.agent_hint_response = getattr(engineCoreOutput, "agent_hint_response", None)
        return output

    def process_outputs(self, engine_core_outputs: Any, *args: Any, **kwargs: Any) -> Any:
        for engine_core_output in engine_core_outputs:
            request_state = self.request_states.get(engine_core_output.request_id)
            if request_state is not None:
                request_state._agent_hint_engine_core_output = engine_core_output
        return original_process_outputs(self, engine_core_outputs, *args, **kwargs)

    RequestOutput.__init__ = request_output_init  # type: ignore[method-assign]
    RequestState.make_request_output = make_request_output  # type: ignore[method-assign]
    RequestState._new_request_output = new_request_output  # type: ignore[method-assign]
    OutputProcessor.process_outputs = process_outputs  # type: ignore[method-assign]


def _patch_async_llm() -> None:
    from vllm.v1.engine.async_llm import AsyncLLM

    from vllm_ascend.patch.platform.patch_agent_hint_async_llm import (
        ascend_agent_hint_run_output_handler,
    )

    AsyncLLM._run_output_handler = ascend_agent_hint_run_output_handler  # type: ignore[method-assign]


def _patch_engine_core() -> None:
    from vllm.v1.engine.core import EngineCoreProc

    original_handle_client_request = EngineCoreProc._handle_client_request

    def _handle_client_request(self, request_type: Any, request: Any) -> None:
        from vllm.v1.engine import (
            EngineCoreOutput,
            EngineCoreOutputs,
            EngineCoreRequestType,
            FinishReason,
        )

        if request_type != EngineCoreRequestType.ADD:
            original_handle_client_request(self, request_type, request)
            return
        req, _request_wave = request
        if not self.scheduler.is_agent_hint_management_request(req):
            original_handle_client_request(self, request_type, request)
            return

        response = self.scheduler.register_agent_hint_management_request(req)
        output = EngineCoreOutput(
            req.request_id,
            [1],
            finish_reason=FinishReason.LENGTH,
            agent_hint_response=response,
        )
        self.output_queue.put_nowait((req.client_index, EngineCoreOutputs(outputs=[output])))

    EngineCoreProc._handle_client_request = _handle_client_request  # type: ignore[method-assign]


def _patch_input_processor() -> None:
    from collections.abc import Mapping as MappingType

    from vllm.v1.engine.input_processor import InputProcessor

    original_process_inputs = InputProcessor.process_inputs

    def process_inputs(self, *args: Any, **kwargs: Any) -> Any:
        prompt = args[1] if len(args) > 1 else kwargs.get("prompt")
        agent_hint = None
        if isinstance(prompt, MappingType) and "agent_hint" in prompt:
            prompt = dict(prompt)
            agent_hint = _normalize_agent_hint(prompt.pop("agent_hint", None))

        if len(args) > 1:
            args = (args[0], prompt, *args[2:])
        else:
            kwargs["prompt"] = prompt

        request = original_process_inputs(self, *args, **kwargs)
        request.agent_hint = dict(agent_hint) if agent_hint is not None else None
        return request

    InputProcessor.process_inputs = process_inputs  # type: ignore[method-assign]


def _patch_openai_protocol() -> None:
    """Restore v0.26-style explicit OpenAI Agent Hint fields.

    Subclassing is required because the patch cannot edit stock vLLM source.
    Replacing module bindings makes FastAPI, serving, and batch paths use the
    extended request/response models when they are imported after this patch.
    """
    from pydantic import Field, model_validator
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
        ChatCompletionResponse,
    )

    if getattr(ChatCompletionRequest, "_ascend_agent_hint_subclass", False):
        return

    class AgentHintChatCompletionRequest(ChatCompletionRequest):
        """v0.26-compatible chat request with an explicit Agent Hint field."""

        _ascend_agent_hint_subclass = True
        agent_hint: dict | None = Field(
            default=None,
            description="Opaque Agent Hint payload interpreted by the active backend.",
        )

        @model_validator(mode="after")
        def _validate_agent_hint(self):
            self.agent_hint = _normalize_agent_hint(self.agent_hint)
            if self.agent_hint is None:
                return self

            context_management = self.agent_hint.get("context_management")
            if (
                isinstance(context_management, Mapping)
                and not context_management.get("manage_request")
                and not context_management.get("edits")
            ):
                context_management["edits"] = []

            return self

    class AgentHintChatCompletionResponse(ChatCompletionResponse):
        """v0.26-compatible chat response with an explicit Agent Hint response."""

        _ascend_agent_hint_subclass = True
        agent_hint_response: dict | None = Field(
            default=None,
            description="Response returned by an Agent Hint management request.",
        )

    replacements = {
        "ChatCompletionRequest": AgentHintChatCompletionRequest,
        "ChatCompletionResponse": AgentHintChatCompletionResponse,
    }
    originals = {
        "ChatCompletionRequest": ChatCompletionRequest,
        "ChatCompletionResponse": ChatCompletionResponse,
    }
    for name, replacement in replacements.items():
        setattr(sys.modules["vllm.entrypoints.openai.chat_completion.protocol"], name, replacement)

    # Some API-server modules may already have been imported by a caller.  Keep
    # their bindings consistent; modules imported later naturally import the
    # subclass from the protocol module above.
    for module in tuple(sys.modules.values()):
        if module is None or not hasattr(module, "__dict__"):
            continue
        for name, replacement in replacements.items():
            if getattr(module, name, None) is originals[name]:
                setattr(module, name, replacement)


def _patch_online_renderer() -> None:
    """Mirror the v0.26 change to OnlineRenderer.preprocess_chat."""
    from vllm.renderers.online_renderer import OnlineRenderer

    original_preprocess_chat = OnlineRenderer.preprocess_chat

    async def preprocess_chat(self, *args: Any, **kwargs: Any) -> Any:
        result = await original_preprocess_chat(self, *args, **kwargs)
        request = args[0] if args else kwargs.get("request")
        agent_hint = _normalize_agent_hint(getattr(request, "agent_hint", None))
        if agent_hint is not None:
            conversation, engine_inputs = result
            engine_input = engine_inputs[0]
            engine_input["agent_hint"] = agent_hint
        return result

    OnlineRenderer.preprocess_chat = preprocess_chat  # type: ignore[method-assign]


def _patch_openai_chat_serving() -> None:
    """Propagate the Agent Hint management response to the chat response."""
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

    original_full_generator = OpenAIServingChat.chat_completion_full_generator

    async def chat_completion_full_generator(self, *args: Any, **kwargs: Any) -> Any:
        args = list(args)
        kwargs = dict(kwargs)
        source = args[1] if len(args) > 1 else kwargs.get("result_generator")
        seen: dict[str, dict | None] = {"response": None}

        if source is not None:

            async def agent_hint_source():
                async for request_output in source:
                    response = getattr(request_output, "agent_hint_response", None)
                    if response is not None:
                        seen["response"] = response
                    yield request_output

            if len(args) > 1:
                args[1] = agent_hint_source()
            else:
                kwargs["result_generator"] = agent_hint_source()

        result = await original_full_generator(self, *args, **kwargs)
        response = seen.get("response")
        if result is not None and response is not None:
            result.agent_hint_response = response
        return result

    OpenAIServingChat.chat_completion_full_generator = chat_completion_full_generator  # type: ignore[method-assign]


def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    _install_agent_hint_module()
    _patch_engine_types()
    _patch_request()
    _patch_block_pool()
    _patch_kv_cache_manager()
    _patch_scheduler()
    _patch_output_processor()
    _patch_async_llm()
    _patch_engine_core()
    _patch_input_processor()
    _patch_online_renderer()
    _patch_openai_protocol()
    _patch_openai_chat_serving()


_apply_patch()
