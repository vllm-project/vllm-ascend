# SPDX-License-Identifier: Apache-2.0
"""Runner-local IPC lifetime, decode routing and FULL graph variants for W8A8 o_proj."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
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
from vllm_ascend.worker.utils import disable_compilation
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager


class OProjFusion:
    """Coordinate the optional o_proj IPC workspace on the TP CPU group."""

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
            # An extra model capture must not enter an unmatched cross-DP collective.
            or (
                graph_mode != CUDAGraphMode.NONE
                and (not graph_mode.has_full_cudagraphs() or parallel.data_parallel_size != 1)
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
        return cls() if cls.eligible(config) else None

    def __init__(self):
        self.ctx = None
        self.ops: list[W8A8OProjAllReduceOp] = []
        self.context = OProjContext()
        self._ipc_started = False
        self.load_error: str | None = None
        library = Path(__file__).resolve().parents[2] / "libvllm_ascend_o_proj_allreduce.so"
        if not library.is_file():
            self.load_error = f"Missing o_proj extension: {library}"
            return
        try:
            torch.ops.load_library(str(library))
            self.ctx = torch.classes._C_ascend.OProjIpcContext()
        except (OSError, RuntimeError) as exc:
            self.load_error = str(exc.__cause__ or exc)
            logger.warning_once("Cannot load optional o_proj library: %s", self.load_error)

    def _gather(self, value) -> list[Any]:
        peers: list[Any] = [None] * self.tp.world_size
        torch.distributed.all_gather_object(peers, value, group=self.tp.cpu_group)
        return peers

    def _prepare_workspace(self) -> torch.Tensor | None:
        """Exchange IPC descriptors once, then map peers only after every ACL allowlist is ready."""
        rank = self.tp.rank_in_group
        self._ipc_started = True
        descriptor = None
        try:
            descriptor = self.ctx.export_workspace(rank, self.tp.world_size)
        except RuntimeError as exc:
            logger.warning("Cannot export o_proj workspace on TP rank %d: %s", rank, exc)
        peers = self._gather(descriptor)
        if any(peer is None for peer in peers):
            self.close()
            return None

        allowed = False
        try:
            self.ctx.allow_peers(peers)
            allowed = True
        except RuntimeError as exc:
            logger.warning("Cannot authorize o_proj IPC peers on TP rank %d: %s", rank, exc)
        if not all(self._gather(allowed)):
            self.close()
            return None

        workspace = None
        try:
            workspace = self.ctx.map_peers()
        except RuntimeError as exc:
            logger.warning("Cannot map o_proj IPC peers on TP rank %d: %s", rank, exc)
        if not all(self._gather(workspace is not None)):
            self.close()
            return None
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
        for name, layer in model.named_modules():
            if (
                not name.endswith(".o_proj")
                or getattr(layer, "custom_op", None) is not None
                or getattr(getattr(layer, "weight", None), "device", None) != device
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
        self.context.workspace = self._prepare_workspace()
        if self.context.workspace is None:
            return False
        # Publish bindings only after every TP rank has prepacked its tensors.
        try:
            self.ops = [W8A8OProjAllReduceOp(layer, mode, self.context) for _, layer, mode in layers]
        except RuntimeError as exc:
            logger.warning("Cannot prepare o_proj fusion on TP rank %d: %s", self.tp.rank_in_group, exc)
            self.ops = []
        if not all(self._gather(bool(self.ops))):
            self.close()
            return False
        for op in self.ops:
            op.layer.custom_op = op
        logger.info("Bound AscendC o_proj + AllReduce to %d W8A8 layers for decode.", len(self.ops))
        return True

    @contextmanager
    def step(self, num_tokens: int, dummy_run: bool, is_profile: bool):
        # None excludes this step. Only prepare_inputs can promote a real batch to decode.
        candidate = not dummy_run and not is_profile and 1 <= num_tokens <= O_PROJ_MAX_BATCH_SIZE
        token = self.context.decode.set(False if candidate else None)
        try:
            yield
        finally:
            self.context.decode.reset(token)

    def prepare_decode(self, runner, batch, desc: BatchExecutionDescriptor) -> None:
        if self.context.decode.get() is None:
            return
        config = runner.compilation_config
        eager = (
            config.mode == CompilationMode.NONE
            and config.cudagraph_mode == CUDAGraphMode.NONE
            and desc.cg_mode == CUDAGraphMode.NONE
        )
        # Prompt tails and mixed batches can share an exact FULL graph shape with decode.
        self.context.decode.set(
            (eager or desc.cg_mode == CUDAGraphMode.FULL)
            and runner.speculative_config is None
            and runner.pcp_manager is None
            and batch.num_reqs == batch.num_tokens == batch.num_tokens_after_padding
            and batch.num_draft_tokens == 0
            and not batch.has_prefill
        )

    def prepare_graph_capture(self) -> bool:
        """Eager warmup can bind IPC to another stream even before the first capture."""
        if not self.ops:
            return False
        torch.npu.synchronize()
        self._release_workspace()
        self.context.workspace = self._prepare_workspace()
        return self.context.workspace is not None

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
        if self.ctx is None or not self._ipc_started:
            return
        torch.npu.synchronize()
        for op in self.ops:
            if op.layer.custom_op is op:
                op.layer.custom_op = None
        self.ops.clear()
        self._release_workspace()
        self.ctx = None

    def _release_workspace(self) -> None:
        self.context.workspace = None
        # No rank may free its export while another rank is still using it.
        timeout = timedelta(seconds=20)
        torch.distributed.monitored_barrier(group=self.tp.cpu_group, timeout=timeout, wait_all_ranks=True)
        self.ctx.close_imports()
        torch.distributed.monitored_barrier(group=self.tp.cpu_group, timeout=timeout, wait_all_ranks=True)
        self.ctx.close()
        self._ipc_started = False


@dataclass(frozen=True)
class _OProjDecodeGraph(BatchExecutionDescriptor):
    """Separate key for the same shape. The normal graph can also receive prompt tails."""


class OProjGraphManager(ModelAclGraphManager):
    """Keep the normal FULL graphs available for non-decode batches and invalidated bindings."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._o_proj_graphs: dict[BatchExecutionDescriptor, _OProjDecodeGraph] = {}

    def run_fullgraph(self, desc: BatchExecutionDescriptor):
        fusion = self.model_runner.o_proj_fusion
        if fusion is not None and fusion.ops and fusion.context.is_decode():
            variant = self._o_proj_graphs.get(desc)
            if variant is not None and variant in self.graphs:
                desc = variant
                logger.info_once("Replaying the M=%d W8A8 o_proj + AllReduce ACL graph.", desc.num_tokens)
        return super().run_fullgraph(desc)

    def _capture_stream(self, desc: BatchExecutionDescriptor) -> torch.cuda.Stream:
        if isinstance(desc, _OProjDecodeGraph):
            # IPC binds during the dedicated warmup. The cached CUDA stream can differ from the active NPU stream.
            return torch.npu.current_stream()
        return super()._capture_stream(desc)

    def capture(self, model: torch.nn.Module, *args, **kwargs) -> None:
        self._o_proj_graphs.clear()
        super().capture(model, *args, **kwargs)
        fusion = self.model_runner.o_proj_fusion
        if fusion is None or getattr(self, "_max_full_descs_to_capture", None) is not None:
            return
        plan = self._capture_descs
        variants = {
            desc: _OProjDecodeGraph(**asdict(desc))
            for desc in plan.get(CUDAGraphMode.FULL, ())
            if 1 <= desc.num_tokens <= O_PROJ_MAX_BATCH_SIZE
            and desc.num_reqs == desc.num_tokens
            and desc.num_ubatches == 1
            and not desc.num_active_loras
        }
        if not variants or not fusion.prepare_graph_capture():
            return

        # The normal compiled callable has already selected the unfused path.
        # Record the native op directly, keeping IPC and packed buffers at fixed addresses.
        mode = self.cudagraph_mode
        token = fusion.context.decode.set(True)
        try:
            # This pass has no PIECEWISE descriptors or compiled submodules.
            self.cudagraph_mode = CUDAGraphMode.FULL
            self._capture_descs = {CUDAGraphMode.FULL: list(variants.values())}
            with disable_compilation(model):
                super().capture(model, *args, **kwargs)
            self._o_proj_graphs = variants
        finally:
            self.cudagraph_mode = mode
            self._capture_descs = plan
            fusion.context.decode.reset(token)
