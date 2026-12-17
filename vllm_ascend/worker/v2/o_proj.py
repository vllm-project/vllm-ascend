# SPDX-License-Identifier: Apache-2.0
"""Runner-local HCCL lifetime and decode routing for W8A8 o_proj."""

from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.compilation import CompilationMode
from vllm.distributed.parallel_state import get_tp_group, in_the_same_node_as
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.o_proj_allreduce import O_PROJ_MAX_BATCH_SIZE, OProjContext, W8A8OProjAllReduceOp
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD, COMPRESSED_TENSORS_METHOD, enable_sp, oproj_tp_enable
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager


class OProjFusion:
    """Coordinate a dedicated HCCL workspace on the TP CPU group."""

    @staticmethod
    def eligible(config: VllmConfig) -> bool:
        quant = getattr(config, "quant_config", None)
        if quant is None or quant.get_name() not in (ASCEND_QUANTIZATION_METHOD, COMPRESSED_TENSORS_METHOD):
            return False
        parallel = config.parallel_config
        compilation = config.compilation_config
        graph_mode = compilation.cudagraph_mode or CUDAGraphMode.NONE
        if (
            config.model_config.dtype != torch.bfloat16
            or parallel.tensor_parallel_size not in (2, 4, 8, 16)
            or config.model_config.enable_sleep_mode
            or compilation.mode not in (CompilationMode.NONE, CompilationMode.VLLM_COMPILE)
            or (graph_mode == CUDAGraphMode.NONE and compilation.mode != CompilationMode.NONE)
            # The full batch must match the replay shape. Fault recovery also
            # requires every graph to accept dummy verification batches.
            or (
                graph_mode != CUDAGraphMode.NONE
                and (
                    not graph_mode.has_full_cudagraphs()
                    or parallel.data_parallel_size != 1
                    or getattr(parallel, "use_ubatching", False)
                    or getattr(parallel, "enable_fault_tolerance", False)
                )
            )
            or config.speculative_config is not None
            or config.lora_config is not None
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
        ):
            return False
        # Skip initialization when ModelSlim already rules out every o_proj.
        description = getattr(quant, "quant_description", None)
        if isinstance(description, dict):
            modes = [value for key, value in description.items() if key.endswith(".o_proj.weight")]
            if modes and not any(mode in ("W8A8", "W8A8_DYNAMIC", "W8A8_MIX") for mode in modes):
                return False
        return True

    @classmethod
    def create(cls, config: VllmConfig) -> "OProjFusion | None":
        if not cls.eligible(config):
            return None
        fusion = cls()
        # Wider FULL buckets can only serve prefill when max_num_seqs is small.
        fusion.context.max_batch_size = min(O_PROJ_MAX_BATCH_SIZE, config.scheduler_config.max_num_seqs)
        return fusion

    def __init__(self):
        self.ctx = None
        self.ops: list[W8A8OProjAllReduceOp] = []
        self.context = OProjContext()
        self.load_error: str | None = None
        library = Path(__file__).resolve().parents[2] / "libvllm_ascend_o_proj_allreduce.so"
        if not library.is_file():
            self.load_error = f"Missing o_proj extension: {library}"
            return
        try:
            torch.ops.load_library(str(library))
            self.ctx = torch.classes._C_ascend.OProjHcclContext()
        except (OSError, RuntimeError) as exc:
            self.load_error = str(exc.__cause__ or exc)
            logger.warning_once("Cannot load optional o_proj library: %s", self.load_error)

    def _gather(self, value) -> list[Any]:
        peers: list[Any] = [None] * self.tp.world_size
        torch.distributed.all_gather_object(peers, value, group=self.tp.cpu_group)
        return peers

    def _prepare_workspace(self) -> torch.Tensor | None:
        """Only enter channel setup once every TP rank has its own HCCL window."""
        assert self.ctx is not None
        rank = self.tp.rank_in_group
        root = None
        if rank == 0:
            try:
                root = self.ctx.root_info()
            except RuntimeError as exc:
                logger.warning("Cannot create o_proj HCCL root info: %s", exc)
        root = self._gather(root)[0]
        if root is None:
            return None

        ready = False
        try:
            self.ctx.init_comm(rank, self.tp.world_size, root)
            ready = True
        except RuntimeError as exc:
            logger.warning("Cannot initialize o_proj HCCL on TP rank %d: %s", rank, exc)
        if not all(self._gather(ready)):
            self.ctx.close()
            return None

        workspace = None
        try:
            workspace = self.ctx.connect()
        except RuntimeError as exc:
            logger.warning("Cannot connect o_proj HCCL channels on TP rank %d: %s", rank, exc)
        # Finish initialization on all ranks before a kernel can write a peer's inbox.
        torch.npu.synchronize()
        if not all(self._gather(workspace is not None)):
            self.ctx.close()
            return None
        self.context.workspace = workspace
        return workspace

    def _eligible_layers(self, model, device, config: VllmConfig):
        if (
            self.ctx is None
            or not self.ctx.available()
            or enable_sp(config)
            or oproj_tp_enable()
            or get_ascend_config().quantized_all_reduce_config.enable
        ):
            return []
        layers = []
        registered = config.compilation_config.static_forward_context
        for name, layer in model.named_modules():
            if (
                not name.endswith(".o_proj")
                or getattr(layer, "custom_op", None) is not None
                or getattr(getattr(layer, "weight", None), "device", None) != device
                or (name in registered and registered[name] is not layer)
            ):
                continue
            mode = W8A8OProjAllReduceOp.mode_for(layer, self.tp.rank_in_group, self.tp.world_size)
            if mode is not None:
                layers.append((name, layer, mode))
        return layers

    def bind(self, model, device, config: VllmConfig) -> bool:
        self.tp = get_tp_group()
        try:
            layers = self._eligible_layers(model, device, config)
            plan = [(name, tuple(layer.weight.shape), mode) for name, layer, mode in layers]
        except (AttributeError, RuntimeError) as exc:
            logger.warning("Cannot inspect o_proj layers on TP rank %d: %s", self.tp.rank_in_group, exc)
            plan = []
        # An unavailable rank contributes an empty plan so all ranks make the same decision.
        plans = self._gather(plan)
        if not plan or any(peer != plan for peer in plans):
            return False
        if not all(in_the_same_node_as(self.tp.cpu_group, 0)):
            return False
        if self._prepare_workspace() is None:
            return False
        # Publish bindings only after every TP rank has prepacked its tensors.
        try:
            self.ops = [W8A8OProjAllReduceOp(layer, mode, self.context, name) for name, layer, mode in layers]
        except RuntimeError as exc:
            logger.warning("Cannot prepare o_proj fusion on TP rank %d: %s", self.tp.rank_in_group, exc)
            self.ops = []
        if not all(self._gather(bool(self.ops))):
            self.close()
            return False
        for op in self.ops:
            op.layer.custom_op = op
            if config.compilation_config.mode == CompilationMode.VLLM_COMPILE:
                # Compiled callers still need the layer for native fallback after close().
                config.compilation_config.static_forward_context[op.layer_name] = op.layer
        logger.info("Bound AscendC o_proj + AllReduce to %d W8A8 layers for decode.", len(self.ops))
        return True

    @contextmanager
    def step(self, num_tokens: int, dummy_run: bool, is_profile: bool):
        # None excludes this step. Dispatch runs before prepare_inputs.
        candidate = not dummy_run and not is_profile and 1 <= num_tokens <= self.context.max_batch_size
        token = self.context.decode.set(False if candidate else None)
        try:
            yield
        finally:
            self.context.decode.reset(token)

    def prepare_dispatch(self, runner, state, uniform_token_count: int | None) -> None:
        # vLLM also considers a one-token prompt tail eligible for a decode graph.
        if self.context.decode.get() is not None:
            self.context.decode.set(
                state is not None
                and uniform_token_count == 1
                and not state.has_prefill
                and state.num_draft_tokens_np is None
                and runner.speculative_config is None
                and runner.pcp_manager is None
                and not runner._is_diffusion_gemma
            )

    def prepare_decode(self, runner, batch, desc: BatchExecutionDescriptor) -> None:
        if not self.context.decode.get():
            return
        config = runner.compilation_config
        eager = (
            config.mode == CompilationMode.NONE
            and config.cudagraph_mode == CUDAGraphMode.NONE
            and desc.cg_mode == CUDAGraphMode.NONE
        )
        # A graph-mode miss must use the native path on the serving stream.
        self.context.decode.set(
            (eager or desc.cg_mode == CUDAGraphMode.FULL)
            and batch.num_reqs == batch.num_tokens == batch.num_tokens_after_padding
            and batch.num_draft_tokens == 0
        )

    def prepare_graph_capture(self) -> bool:
        """Unbind the eager or previous capture stream without moving the HCCL window."""
        if self.context.workspace is None:
            return False
        assert self.ctx is not None
        torch.npu.synchronize()
        self.ctx.reset_stream()
        return True

    def refresh(self) -> None:
        if not self.ops:
            return
        try:
            compatible = all(op.compatible() for op in self.ops)
        except (AttributeError, RuntimeError) as exc:
            logger.warning("Cannot validate reloaded o_proj weights on TP rank %d: %s", self.tp.rank_in_group, exc)
            compatible = False
        if not all(self._gather(compatible)):
            logger.warning("Cannot confirm o_proj compatibility after reload. Returning to native TP on all ranks.")
            self.close()
            return
        refreshed = False
        try:
            for op in self.ops:
                op.refresh()
            refreshed = True
        except RuntimeError as exc:
            logger.warning("Cannot refresh packed o_proj weights on TP rank %d: %s", self.tp.rank_in_group, exc)
        # All ranks must stop replaying fused graphs if any packed buffer is stale.
        if not all(self._gather(refreshed)):
            self.close()

    def close(self) -> None:
        if self.context.workspace is None:
            return
        assert self.ctx is not None
        torch.npu.synchronize()
        for op in self.ops:
            if op.layer.custom_op is op:
                op.layer.custom_op = None
        self.ops.clear()
        self.context.workspace = None
        # No rank may destroy its window while a peer still has device work in flight.
        torch.distributed.monitored_barrier(group=self.tp.cpu_group, timeout=timedelta(seconds=20), wait_all_ranks=True)
        self.ctx.close()
        self.ctx = None


class OProjDecodeDispatch(ModelAclGraphManager):
    """Use the standard ACL graphs, restricting replay of fused FULL buckets."""

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, *args, **kwargs) -> BatchExecutionDescriptor:
        desc = super().dispatch(num_reqs, num_tokens, uniform_token_count, *args, **kwargs)
        context = self.model_runner.o_proj_fusion.context
        # Replay bypasses the Python operator. A prompt tail can look like decode,
        # and an invalidated graph still holds the address of the old HCCL window.
        if (
            desc.cg_mode != CUDAGraphMode.FULL
            or not 1 <= desc.num_tokens <= context.max_batch_size
            or (context.is_decode() and num_reqs == num_tokens == desc.num_tokens)
        ):
            return desc
        if self.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE:
            return super().dispatch(num_reqs, num_tokens, None, num_active_loras=desc.num_active_loras)
        return BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=num_tokens, num_reqs=num_reqs)
