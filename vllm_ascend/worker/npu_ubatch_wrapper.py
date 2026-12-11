# 🕒 v3 · 2026-12-08 22:07 · dsh-agent ｜ 变更：r36：创建点注册每 UB per-layer dict 身份（ub_dict），供 C003 同层级比对 ｜ 上一版：v2 · 2026-12-08 20:12

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import threading
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size, tensor_model_parallel_all_gather
from vllm.distributed.device_communicators.pynccl_allocator import set_graph_pool_id
from vllm.forward_context import DPMetadata, get_forward_context, override_forward_context
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu_ubatch_wrapper import UbatchMetadata, UBatchWrapper

from vllm_ascend.ascend_forward_context import create_ascend_forward_context
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm_ascend.dbo.hccl import hccl_begin, hccl_end
from vllm_ascend.dbo.utils import select_dbo_templates
from vllm_ascend.utils import dbo_current_stream, enable_sp
from vllm_ascend.worker.ubatching import dbo_yield, make_ubatch_contexts


def _sid(stream):
    """r45 取证：返回 NPU stream 句柄（不可得时退回 id）。"""
    try:
        return int(getattr(stream, "npu_stream", -1))
    except Exception:  # noqa: BLE001
        return id(stream)


def _dbo_graph_probe(mode, num_tokens):
    """r43：本步是否图捕获/哪个 mode，判 prefill eager / decode 静态 shape。"""
    try:
        from vllm_ascend.dbo import recorder as fr

        if not fr.enabled():
            return
        import time

        import torch

        fr.event("GRAPH_MODE", mode=str(mode), num_tokens=num_tokens,
                 capturing=bool(torch.npu.is_current_stream_capturing()), ts=time.time())
    except Exception:  # noqa: BLE001 - 诊断绝不能抛
        pass


@dataclass
class AscendUbatchMetadata(UbatchMetadata):
    pass


def _cat_ubatch_outputs(sorted_results: list):
    """Concatenate per-ubatch model outputs along the batch dim (D9/D11).

    V4+DSpark returns (hidden_states, [aux, ...]) -- a tuple whose second element
    is a *list* of aux tensors (patch_deepseek_v2 returns aux_hidden_states as
    list). Fan out recursively over tuple AND list so every tensor leaf is cat'ed
    on the batch dim, and hand back the same nested structure the model produced.
    """
    head = sorted_results[0]
    if isinstance(head, tuple):
        return tuple(_cat_ubatch_outputs(list(parts)) for parts in zip(*sorted_results))
    if isinstance(head, list):
        return [_cat_ubatch_outputs(list(parts)) for parts in zip(*sorted_results)]
    return torch.cat(sorted_results, dim=0)


def _tp_all_gather_and_unpad(output, pad_size: int):
    """FC1 per-microbatch merge: TP all-gather then strip FC1 tail padding (D9/D11).

    Under flash_comm_v1 each rank owns a TP-sharded, pad_size-padded slice of the
    hidden states. The model output may be a tensor / tuple(hidden, aux) / nested
    list of aux tensors -- gather and trim every tensor leaf recursively (tuple
    AND list), never call all_gather on the container itself.
    """
    if isinstance(output, tuple):
        return tuple(_tp_all_gather_and_unpad(o, pad_size) for o in output)
    if isinstance(output, list):
        return [_tp_all_gather_and_unpad(o, pad_size) for o in output]
    _ctx_g = hccl_begin("ub_merge_all_gather", output, group="TP")
    gathered = tensor_model_parallel_all_gather(output, 0)
    hccl_end(_ctx_g, x=gathered)
    return gathered[:-pad_size, :] if pad_size > 0 else gathered


# TODO: adapt to npu graph mode
@dataclass
class AscendNPUGraphMetaData:
    aclgraph: torch.npu.NPUGraph
    ubatch_metadata: AscendUbatchMetadata
    outputs: Any | None = None


class NPUCoreControlContextManager:
    def __init__(self, comm_aiv_core: int, comm_aic_core: int, current_stream: Any):
        """
        Context manager for controlling aiv/aic core num.
        Upon entering the context, it sets the number of cores
        allocated for communication and computation to comm_core and
        total_cores - comm_core respectively. Upon exiting, it restores the
        allocation to use all available npu cores.

        Args:
            comm_aiv_core (int): The number of aiv cores to allocate for communication.
                (The remainder will be used for computation.)
            comm_aic_core (int): The number of aic cores to allocate for communication.
                (The remainder will be used for computation.)
            set_comm_core_limit (Callable[[int], None]):
                A function that sets the number of aiv/aic for communication.
            set_compute_core_limit (Callable[[int], None]):
                A function that sets the number of aiv/aic for computation.
        """

        props = torch.npu.get_device_limit(torch.npu.current_device())
        cube_core_num = props["cube_core_num"]
        vector_core_num = props["vector_core_num"]

        assert comm_aic_core < cube_core_num
        assert comm_aiv_core < vector_core_num
        self.total_cube_core = cube_core_num
        self.total_vector_core = vector_core_num
        self.comm_aic_core = comm_aic_core
        self.comm_aiv_core = comm_aiv_core
        self.comp_aic_core = self.total_cube_core - comm_aic_core
        self.comp_aiv_core = self.total_vector_core - comm_aiv_core
        self.current_stream = current_stream

    def __enter__(self):
        torch.npu.set_stream_limit(self.current_stream, cube_num=self.comm_aic_core, vector_num=self.comm_aiv_core)

    def __exit__(self, exc_type, exc_value, traceback):
        torch.npu.reset_stream_limit(self.current_stream)


class AscendUBatchWrapper(UBatchWrapper):
    def __init__(
        self, runnable: Callable, vllm_config: VllmConfig, runtime_mode: CUDAGraphMode, device: torch.npu.device
    ):
        self.runnable = runnable
        self.vllm_config = vllm_config
        self.compilation_config = vllm_config.compilation_config
        self.comm_stream = torch.npu.Stream(device=device)
        # Ubatch threads plus the main thread
        # TODO(zxdu): update it at v0.14.0
        if hasattr(self.vllm_config.parallel_config, "num_ubatches"):
            num_ubatches = self.vllm_config.parallel_config.num_ubatches
        else:
            num_ubatches = 2
        self.ready_barrier = threading.Barrier(num_ubatches + 1)

        self.cudagraphs: dict[int, AscendNPUGraphMetaData] = {}

        self.cudagraph_wrapper = None
        if runtime_mode is not CUDAGraphMode.NONE:
            self.cudagraph_wrapper = ACLGraphWrapper(runnable, vllm_config, runtime_mode=runtime_mode)

        self.device = device
        self.overlap_template = None
        # Set when a capture thread fails or join times out.  A wrapper in this
        # state must not be reused: the worker should restart instead.
        self._capture_unrecoverable = False

    def __getattr__(self, key: str):
        # allow accessing the attributes of the runnable.
        if hasattr(self.runnable, key):
            return getattr(self.runnable, key)
        raise AttributeError(f"Attribute {key} not exists in the runnable of cudagraph wrapper: {self.runnable}")

    def unwrap(self) -> Callable:
        # in case we need to access the original runnable.
        return self.runnable

    def _capture_ubatches(self, ubatch_metadata, model) -> torch.Tensor:
        """
        Capture a cudagraph for a microbatched run.

        The logic here is somewhat complicated because we need to make sure that
        each of the ubatch threads initialize the cuda context before we start
        the graph capture.

        The flow is as follows:
        1. The main thread starts up each ubatch thread. Each thread will
        initialize its cuda context (torch.cuda.current_blas_handle())
        before going to sleep upon entering the ubatch_context.

        2. The main thread starts the graph capture and wakes up the first
        ubatch thread.

        3. Each ubatch thread runs the model to completion and returns the
        completed output tensors back to the main thread.

        4. The main thread stores the captured cudagraph along with its metadata
        and returns
        """

        results: list[tuple[int, torch.Tensor]] = []
        ubatch_metadata_by_id = {metadata.context.id: metadata for metadata in ubatch_metadata}
        thread_errors: list[tuple[int, BaseException, str]] = []
        thread_errors_lock = threading.Lock()
        abort_event = threading.Event()
        for metadata in ubatch_metadata:
            metadata.context.abort_event = abort_event

        def _record_thread_error(ubatch_id: int, exc: BaseException) -> None:
            tb = traceback.format_exc()
            with thread_errors_lock:
                thread_errors.append((ubatch_id, exc, tb))
            logger.error("UBatch capture thread %s failed:\n%s", ubatch_id, tb)
            self._capture_unrecoverable = True
            abort_event.set()
            # Wake the peer thread if it is blocked on a CPU event, then break
            # the barrier so the main thread cannot hang in ready_barrier.wait().
            try:
                ubatch_metadata_by_id[ubatch_id].context.cpu_signal_event.set()
            except Exception:
                pass
            try:
                self.ready_barrier.abort()
            except Exception:
                pass

        def _first_thread_error() -> tuple[BaseException | None, str | None]:
            with thread_errors_lock:
                errors = list(thread_errors)
            for _, exc, tb in errors:
                if not isinstance(exc, threading.BrokenBarrierError):
                    return exc, tb
            if errors:
                return errors[0][1], errors[0][2]
            return None, None

        @torch.inference_mode()
        def _capture_ubatch_thread(results, ubatch_metadata):
            ubatch_id = ubatch_metadata.context.id
            try:
                torch.npu.set_device(self.device)
                if abort_event.is_set():
                    return
                ubatch_context = ubatch_metadata.context
                logger.info("[DBO-CAP] thread %s: started; before ubatch_context", ubatch_id)
                # CUDA-only API carried over by the upstream port.  Fail loudly
                # in the thread if this torch_npu build does not expose it.
                current_blas_handle = getattr(torch.npu, "current_blas_handle", None)
                if current_blas_handle is None:
                    raise RuntimeError(
                        "torch.npu.current_blas_handle is not available in this torch_npu build"
                    )
                with torch.npu.stream(ubatch_context.compute_stream):
                    _ = current_blas_handle()
                with torch.npu.stream(ubatch_context.comm_stream):
                    _ = current_blas_handle()
                logger.info("[DBO-CAP] thread %s: before ubatch_context (barrier/event wait)", ubatch_id)
                with ubatch_context:
                    if abort_event.is_set():
                        return
                    logger.info("[DBO-CAP] thread %s: entered ubatch_context; model start", ubatch_id)
                    model_output = model(
                        input_ids=ubatch_metadata.input_ids,
                        positions=ubatch_metadata.positions,
                        intermediate_tensors=ubatch_metadata.intermediate_tensors,
                        inputs_embeds=ubatch_metadata.inputs_embeds,
                    )

                logger.info("[DBO-CAP] thread %s: model done", ubatch_id)
                results.append((ubatch_id, model_output))
            except BaseException as exc:  # noqa: BLE001 - diagnostic capture
                _record_thread_error(ubatch_id, exc)

        compute_stream = ubatch_metadata[0].context.compute_stream
        num_tokens = ubatch_metadata[0].num_tokens + ubatch_metadata[1].num_tokens

        # Ubatches will manually manage the forward context, so we override
        # it to None here so we can have it restored correctly later
        with override_forward_context(None):
            ubatch_threads = []
            for metadata in ubatch_metadata:
                thread = threading.Thread(
                    target=_capture_ubatch_thread,
                    args=(
                        results,
                        metadata,
                    ),
                    name=f"dbo-capture-{metadata.context.id}",
                    daemon=True,
                )
                ubatch_threads.append(thread)
                thread.start()

            logger.info(
                "[DBO-CAP] main: %d threads started; waiting at ready_barrier (timeout=60s)",
                len(ubatch_threads),
            )
            try:
                self.ready_barrier.wait(timeout=60)  # Wait for both threads to be ready
            except threading.BrokenBarrierError:
                logger.error("[DBO-CAP] main: ready_barrier timeout/abort; failure is not recoverable")
                self._capture_unrecoverable = True
                abort_event.set()
                try:
                    self.ready_barrier.abort()
                except Exception:
                    pass
                for metadata in ubatch_metadata:
                    try:
                        metadata.context.cpu_signal_event.set()
                    except Exception:
                        pass
                for thread in ubatch_threads:
                    thread.join(timeout=10)
                alive = [thread.name for thread in ubatch_threads if thread.is_alive()]
                logger.error("[DBO-CAP] main: alive after barrier abort: %s", alive)
                root_exc, _ = _first_thread_error()
                raise RuntimeError(
                    "UBatch capture aborted before graph capture; see thread traceback"
                ) from root_exc

            logger.info("[DBO-CAP] main: barrier passed")

            if abort_event.is_set():
                self._capture_unrecoverable = True
                logger.error("[DBO-CAP] main: abort_event set after barrier; failure is not recoverable")
                root_exc, _ = _first_thread_error()
                raise RuntimeError(
                    "UBatch capture aborted before graph capture; see thread traceback"
                ) from root_exc

            # Capture the cudagraph
            cudagraph_metadata = AscendNPUGraphMetaData(
                aclgraph=torch.npu.NPUGraph(),
                ubatch_metadata=ubatch_metadata,
            )
            if self.graph_pool is not None:
                set_graph_pool_id(self.graph_pool)
            else:
                set_graph_pool_id(current_platform.graph_pool_handle())

            logger.info("[DBO-CAP] main: entering torch.npu.graph")
            _cap_join = os.getenv("DBO_CAP_JOIN", "0") != "0"
            logger.info(
                "[DBO-CAP] streams: capture=%s comm=%s ub=%s join=%s",
                _sid(compute_stream),
                _sid(self.comm_stream),
                [(_sid(m.context.compute_stream), _sid(m.context.comm_stream)) for m in ubatch_metadata],
                _cap_join,
            )
            capture_error: BaseException | None = None
            try:
                with torch.npu.graph(cudagraph_metadata.aclgraph, stream=compute_stream, pool=self.graph_pool):
                    if _cap_join:
                        # 取证：UB1 在 self.comm_stream 上跑，先 fork 到 capture 流
                        self.comm_stream.wait_stream(compute_stream)
                    ubatch_metadata[0].context.cpu_wait_event.set()
                    logger.info("[DBO-CAP] main: graph active; joining threads (timeout=30s)")
                    for thread in ubatch_threads:
                        thread.join(timeout=30)
                    alive = [thread.name for thread in ubatch_threads if thread.is_alive()]
                    logger.info("[DBO-CAP] main: join done; alive=%s", alive)
                    root_exc, _ = _first_thread_error()
                    if root_exc is not None:
                        capture_error = root_exc
                    elif alive:
                        abort_event.set()
                        try:
                            self.ready_barrier.abort()
                        except Exception:
                            pass
                        for metadata in ubatch_metadata:
                            try:
                                metadata.context.cpu_signal_event.set()
                            except Exception:
                                pass
                        logger.error(
                            "[DBO-CAP] main: join timeout with alive threads=%s; failure is not recoverable",
                            alive,
                        )
                        capture_error = RuntimeError(
                            "UBatch capture thread(s) still alive after join timeout"
                        )
                    else:
                        sorted_results = [value for position, value in sorted(results)]
                        result = _cat_ubatch_outputs(sorted_results)
                        if _cap_join:
                            # 取证：EndCapture 前把 UB1 的流 join 回 capture 流
                            compute_stream.wait_stream(self.comm_stream)
                        cudagraph_metadata.outputs = result
            except BaseException as exc:  # noqa: BLE001 - preserve thread root cause
                logger.error(
                    "[DBO-CAP] capture failed; capture=%s comm=%s join=%s",
                    _sid(compute_stream),
                    _sid(self.comm_stream),
                    _cap_join,
                )
                self._capture_unrecoverable = True
                root_exc, _ = _first_thread_error()
                if root_exc is not None:
                    raise RuntimeError("UBatch capture failed; see thread traceback") from root_exc
                raise

            if capture_error is not None:
                self._capture_unrecoverable = True
                raise RuntimeError("UBatch capture failed; see thread traceback") from capture_error

            self.cudagraphs[num_tokens] = cudagraph_metadata
        return cudagraph_metadata.outputs

    def _run_ubatches(self, ubatch_metadata, model) -> torch.Tensor:
        # r32 Flight Recorder + abort 协议：
        #   ① 每个 UB 的 ENTER/BEGIN/END/EXIT 都记事件（身份 = ubid + 线程号）；
        #   ② 任一 micro-batch 抛异常 ⇒ 先取证（DBO-FAILURE-REPORT），再置 abort_event
        #      并唤醒对端，避免对端永久停在 AscendUBatchContext._cpu_yield 的
        #      Event.wait()（无 timeout）上——这正是 E3 的「UB-0 抛异常 → UB-1 卡住」；
        #   ③ join 之后把**根因**重新抛出（旧代码会拿到半截 results ⇒ IndexError，
        #      把真正的算错栈盖掉）；join 超时则由 DBO-C009 记录并存证。
        _fr = None
        try:
            from vllm_ascend.dbo import recorder as _fr
        except Exception:  # noqa: BLE001 - 诊断绝不能抛
            _fr = None

        abort_event = threading.Event()
        for metadata in ubatch_metadata:
            # AscendUBatchContext 已有 abort_event 字段（capture 路径在用），eager 路径复用
            metadata.context.abort_event = abort_event
        errors: list = []
        errors_lock = threading.Lock()

        def _abort_peers(failed_id):
            try:
                abort_event.set()
            except Exception:  # noqa: BLE001
                pass
            try:
                self.ready_barrier.abort()
            except Exception:  # noqa: BLE001
                pass
            for metadata in ubatch_metadata:
                if metadata.context.id == failed_id:
                    continue
                try:
                    metadata.context.cpu_signal_event.set()
                except Exception:  # noqa: BLE001
                    pass

        @torch.inference_mode()
        def _ubatch_thread(results, model, ubatch_metadata):
            ub_id = int(ubatch_metadata.context.id)
            if _fr is not None:
                _fr.ub_event("UB_ENTER", ub_id)
            try:
                with ubatch_metadata.context:
                    if _fr is not None:
                        _fr.ub_event("UB_FORWARD_BEGIN", ub_id)
                        try:
                            # r38：C013 —— 数据隔离。本 UB 真正喂进模型的输入行数必须
                            # 等于它自己的 span；与模型结构/精度/KV 布局无关。
                            _pos = ubatch_metadata.positions
                            _pos_len = None
                            if _pos is not None:
                                _pos_len = (
                                    int(_pos.shape[-1])
                                    if getattr(_pos, "ndim", 1) == 2
                                    else int(_pos.shape[0])
                                )
                            _ids = ubatch_metadata.input_ids
                            _fr.check(
                                "DBO-C013",
                                ub=ub_id,
                                span=int(ubatch_metadata.context.forward_context.num_tokens),
                                ids_len=None if _ids is None else int(_ids.shape[0]),
                                pos_len=_pos_len,
                            )
                        except Exception:  # noqa: BLE001 - 诊断绝不能抛
                            pass
                    model_output = model(
                        input_ids=ubatch_metadata.input_ids,
                        positions=ubatch_metadata.positions,
                        intermediate_tensors=ubatch_metadata.intermediate_tensors,
                        inputs_embeds=ubatch_metadata.inputs_embeds,
                    )
                    # 1. queue the comp kernel from other thread
                    # 2. record the comp kernel of cur thread
                    # 3. switch to comm stream
                    # 4. wait for the npu to finish the cur thread's comp kernel

                    # for thread 2, when it reach this point, it will also record and yield back to thread 1
                    dbo_current_stream().synchronize()
                    if _fr is not None:
                        _fr.ub_event("UB_FORWARD_END", ub_id)
                    dbo_yield()

                results.append((ubatch_metadata.context.id, model_output))
                if _fr is not None:
                    _fr.ub_event("UB_EXIT", ub_id)
            except BaseException as exc:  # noqa: BLE001 - 先取证再放行，绝不吞
                with errors_lock:
                    errors.append((ub_id, exc))
                if _fr is not None:
                    _fr.capture_exception(exc, phase="ubatch_thread", ub=ub_id)
                    _fr.ub_event("UB_EXIT_FAILED", ub_id, exc_type=type(exc).__name__)
                _abort_peers(ub_id)

        results: list[tuple[int, torch.Tensor]] = []

        # Ubatch threads will manually manage the forward context, so we
        # override it to None here so we can have it restored correctly
        # after both threads have finished
        with override_forward_context(None):
            ubatch_threads = []
            for metadata in ubatch_metadata:
                thread = threading.Thread(
                    target=_ubatch_thread,
                    args=(
                        results,
                        model,
                        metadata,
                    ),
                )
                ubatch_threads.append(thread)
                thread.start()
            try:
                self.ready_barrier.wait()  # Wait for both threads to be ready
            except Exception:  # noqa: BLE001 - 线程在 barrier 前就死了（契约违反）
                pass
            ubatch_metadata[0].context.cpu_wait_event.set()
            join_timeout = float(os.getenv("DBO_DIAG_JOIN_TIMEOUT_S", "300") or 300)
            for thread in ubatch_threads:
                thread.join(timeout=join_timeout)
            alive = [t.name for t in ubatch_threads if t.is_alive()]
            if alive:
                _abort_peers(-1)

        if errors:
            failed_id, root_exc = errors[0]
            if _fr is not None:
                _fr.check(
                    "DBO-C009",
                    pending=[i for i, _ in errors],
                    alive=alive,
                )
            raise RuntimeError(
                f"UBatch forward failed in ub={failed_id} (see DBO-FAILURE-REPORT)"
            ) from root_exc
        if alive:
            if _fr is not None:
                _fr.check("DBO-C009", pending=[], alive=alive)
            raise RuntimeError(f"UBatch thread(s) still alive after {join_timeout}s: {alive}")
        if len(results) != len(ubatch_metadata):
            # 理论不可达（没有异常且都 join 了）；留一条硬错误，绝不半批静默丢失
            raise RuntimeError(
                f"UBatch results incomplete: got {len(results)}/{len(ubatch_metadata)}"
            )

        sorted_results = [value for position, value in sorted(results)]
        # If FC1 pads/TP-shards the hidden states, each microbatch output must be
        # gathered and unpadded per tensor (tuple-aware: V4 + DSpark returns
        # hidden_states and aux hidden states together).
        if get_forward_context().flash_comm_v1_enabled and get_pp_group().is_last_rank:
            # r38：UBatch 数由配置决定（2/3/4…），不再写死 2
            for i in range(len(ubatch_metadata)):
                sorted_results[i] = _tp_all_gather_and_unpad(
                    sorted_results[i],
                    ubatch_metadata[i].context.forward_context.pad_size,
                )
        if not get_pp_group().is_last_rank:
            # Merge the IntermediateTensors in pp scenarios
            result = self._merge_intermediate_tensors(sorted_results)
        else:
            result = _cat_ubatch_outputs(sorted_results)
        if _fr is not None:
            _fr.merge(
                result,
                spans=[int(m.num_tokens) for m in ubatch_metadata],
                order=[int(m.context.id) for m in ubatch_metadata],
                source="run_ubatches",
                pp_last_rank=bool(get_pp_group().is_last_rank),
            )
            _fr.check("DBO-C007", num_ubatches=len(ubatch_metadata))
            # r35：NaN 探针点 ②（ubatch 合并之后）
            try:
                _nan_x = result[0] if isinstance(result, (list, tuple)) and result else result
                _fr.nan_check("merge", _nan_x)
            except Exception:  # noqa: BLE001 - 诊断绝不能抛
                pass
        # update outside forward context
        get_forward_context().dbo_enabled = True
        return result

    def _make_ubatch_metadata(
        self,
        ubatch_slices,
        attn_metadata,
        input_ids,
        positions,
        inputs_embeds,
        intermediate_tensors,
        compute_stream,
        dp_metadata,
        batch_descriptor,
        cudagraph_runtime_mode,
    ) -> list[AscendUbatchMetadata]:
        # Create one forward context per ubatch

        forward_contexts = []
        cur_forward_context = get_forward_context()
        dbo_template = select_dbo_templates(self.vllm_config)
        # r32 Flight Recorder：step 身份从 runner 线程（同一 step）拷进父 context，再下发到 child
        try:
            from vllm_ascend.dbo import recorder as _fr

            cur_forward_context.dbo_step_id = _fr.current_step()
        except Exception:  # noqa: BLE001 - 诊断绝不能抛
            pass
        # Construct forward context list based on the current forward context
        for i, ubatch_slice in enumerate(ubatch_slices):
            # r36：在创建点注册「本 UB 的 per-layer metadata dict」身份，
            # 供 forward_ctx 在同一层级比对（C003 不再跨类型比较）。
            try:
                from vllm_ascend.dbo import recorder as _fr_reg

                _ub_md = attn_metadata[i] if attn_metadata is not None else None
                if _ub_md is not None:
                    _fr_reg.ub_dict(
                        i,
                        id(_ub_md),
                        type(_ub_md).__name__,
                        len(_ub_md) if hasattr(_ub_md, "__len__") else None,
                        "make_ubatch_metadata",
                    )
            except Exception:  # noqa: BLE001 - 诊断绝不能抛
                pass
            forward_contexts.append(
                create_ascend_forward_context(
                    cur_forward_context,
                    attn_metadata=attn_metadata[i] if attn_metadata is not None else None,
                    vllm_config=self.vllm_config,
                    dp_metadata=dp_metadata[i],
                    ubatch_slices=ubatch_slices,
                    batch_descriptor=batch_descriptor,
                    cudagraph_runtime_mode=cudagraph_runtime_mode,
                    ubatch_num=i,
                    positions=positions,
                    dbo_template=dbo_template,
                )
            )

        ubatch_ctxs = make_ubatch_contexts(
            num_micro_batches=len(ubatch_slices),
            comm_stream=self.comm_stream,
            compute_stream=compute_stream,
            forward_contexts=forward_contexts,
            ready_barrier=self.ready_barrier,
        )
        # r38：C016 —— 每个 UB 必须独占 compute/comm stream 与 cpu wait/signal event。
        # 这是「多流同步 + 异步生命周期」的结构前提，与模型/精度无关。
        try:
            from vllm_ascend.dbo import recorder as _fr

            _fr.ub_contexts(
                [
                    (
                        int(c.id),
                        id(c.compute_stream),
                        id(c.comm_stream),
                        id(c.cpu_wait_event),
                        id(c.cpu_signal_event),
                    )
                    for c in ubatch_ctxs
                ]
            )
        except Exception:  # noqa: BLE001 - 诊断绝不能抛
            pass

        ubatch_metadata: list[AscendUbatchMetadata] = []
        for i, ubatch_slice in enumerate(ubatch_slices):
            sliced_input_ids, sliced_positions, sliced_inputs_embeds, sliced_intermediate_tensors = (
                self._slice_model_inputs(
                    ubatch_slice.token_slice, input_ids, positions, inputs_embeds, intermediate_tensors
                )
            )
            ubatch_metadata.append(
                AscendUbatchMetadata(
                    context=ubatch_ctxs[i],
                    input_ids=sliced_input_ids,
                    positions=sliced_positions,
                    inputs_embeds=sliced_inputs_embeds,
                    intermediate_tensors=sliced_intermediate_tensors,
                    num_tokens=ubatch_slice.token_slice.stop - ubatch_slice.token_slice.start,
                )
            )
            try:
                from vllm_ascend.dbo import recorder as _fr

                _fr.ub_slice(
                    i,
                    ubatch_slice.token_slice.start,
                    ubatch_slice.token_slice.stop,
                    ubatch_slice.token_slice.stop - ubatch_slice.token_slice.start,
                    len(ubatch_slices),
                    [[int(s.token_slice.start), int(s.token_slice.stop)] for s in ubatch_slices],
                    "ubatch_slices",
                )
            except Exception:  # noqa: BLE001 - 诊断绝不能抛
                pass

        return ubatch_metadata

    def _slice_model_inputs(self, tokens_slice: slice, input_ids, positions, inputs_embeds, intermediate_tensors):
        sliced_input_ids = input_ids[tokens_slice]
        # if we are using mrope. Mrope adds an additional dimension to the
        # positions tensor
        if positions.ndim == 2:
            sliced_positions = positions[:, tokens_slice]
        else:
            sliced_positions = positions[tokens_slice]
        sliced_inputs_embeds = inputs_embeds[tokens_slice] if inputs_embeds else None
        # consider pp scenario
        if intermediate_tensors is not None:
            # if enable sp, dbo should not split intermediate tensors using token_slice
            # instead, it should calculate the tensor lens after reduce scatter
            if enable_sp():
                tp_size = get_tensor_model_parallel_world_size()
                start = (tokens_slice.start + tp_size - 1) // tp_size
                if start != 0:
                    stop = start + (tokens_slice.stop - tokens_slice.start + tp_size - 1) // tp_size
                else:
                    stop = (tokens_slice.stop + tp_size - 1) // tp_size
                tokens_slice = slice(start, stop)

            sliced_intermediate_tensors = intermediate_tensors[tokens_slice] if intermediate_tensors else None
        else:
            sliced_intermediate_tensors = None

        return (sliced_input_ids, sliced_positions, sliced_inputs_embeds, sliced_intermediate_tensors)

    def __call__(self, *args, **kwargs):
        if self._capture_unrecoverable:
            raise RuntimeError("DBO capture is in an unrecoverable state; restart the worker")
        forward_context = get_forward_context()
        batch_descriptor = forward_context.batch_descriptor
        ubatch_slices = forward_context.ubatch_slices
        cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode
        _dbo_graph_probe(cudagraph_runtime_mode, getattr(forward_context, "num_tokens", None))

        # If there's no ubatching, just run the runnable object
        if ubatch_slices is None:
            # This is to account for the case where ubatching was aborted.
            # When we capture full graphs we only capture one graph per shape,
            # meaning that if we have a ubatched  cudagraph for the current
            # num_tokens, we don't have a non-ubatched one. Without this
            # check, the cudagraph wrapper will try to capture a cudagraph
            # for this shape during a normal run.
            if cudagraph_runtime_mode is CUDAGraphMode.FULL:
                assert batch_descriptor is not None
                if batch_descriptor.num_tokens in self.cudagraphs:
                    cudagraph_runtime_mode = CUDAGraphMode.NONE

            if cudagraph_runtime_mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE):
                return self.runnable(*args, **kwargs)
            else:
                assert self.cudagraph_wrapper is not None
                return self.cudagraph_wrapper(*args, **kwargs)

        attn_metadata = forward_context.attn_metadata
        num_tokens = (ubatch_slices[0].token_slice.stop - ubatch_slices[0].token_slice.start) * 2
        input_ids = kwargs["input_ids"]
        positions = kwargs["positions"]
        intermediate_tensors = kwargs["intermediate_tensors"]
        inputs_embeds = kwargs["inputs_embeds"]
        compute_stream = torch.npu.current_stream()

        ubatch_dp_metadata = []
        dp_size = self.vllm_config.parallel_config.data_parallel_size

        for ubatch_slice in ubatch_slices:
            if dp_size > 1:
                ubatch_num_tokens_across_dp = torch.tensor(
                    [ubatch_slice.num_tokens] * dp_size, device="cpu", dtype=torch.int32
                )
                ubatch_dp_metadata.append(
                    DPMetadata.make(
                        self.vllm_config.parallel_config,
                        ubatch_slice.num_tokens,
                        ubatch_num_tokens_across_dp,
                    )
                )
            else:
                ubatch_dp_metadata.append(None)

        if num_tokens not in self.cudagraphs and cudagraph_runtime_mode is CUDAGraphMode.FULL:
            ubatch_metadata = self._make_ubatch_metadata(
                ubatch_slices=ubatch_slices,
                attn_metadata=attn_metadata,
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                # npu graph should be captured in non-default stream
                # compute_stream=compute_stream,
                compute_stream=torch.npu.Stream(device=torch.npu.current_device()),
                # after padding for cudagraph
                dp_metadata=ubatch_dp_metadata,
                batch_descriptor=batch_descriptor,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            )
            return self._capture_ubatches(ubatch_metadata, self.runnable)
        elif num_tokens in self.cudagraphs and cudagraph_runtime_mode is CUDAGraphMode.FULL:
            cudagraph_metadata = self.cudagraphs[num_tokens]
            cudagraph_metadata.aclgraph.replay()
            return cudagraph_metadata.outputs
        else:
            ubatch_metadata = self._make_ubatch_metadata(
                ubatch_slices=ubatch_slices,
                attn_metadata=attn_metadata,
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                compute_stream=compute_stream,
                dp_metadata=ubatch_dp_metadata,
                batch_descriptor=batch_descriptor,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            )
            return self._run_ubatches(ubatch_metadata, self.runnable)

    def _merge_intermediate_tensors(self, intermediate_tensor_list):
        # r38：UBatch 数由配置决定（此前 assert ==2，nub>2 直接崩）
        assert len(intermediate_tensor_list) >= 2, "need at least 2 ubatches to merge"
        result = {}
        for key in intermediate_tensor_list[0].tensors:
            result[key] = torch.cat(
                [item.tensors[key] for item in intermediate_tensor_list], dim=0
            )

        res = IntermediateTensors(result)
        return res
