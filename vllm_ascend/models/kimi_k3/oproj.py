# SPDX-License-Identifier: Apache-2.0
"""A5 O projection with rank-aligned ReduceScatter for Kimi decode."""

from __future__ import annotations

import logging
from functools import cache
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter

from vllm_ascend.ops.linear_op import CustomRowParallelOp, KimiOProjMMReduceScatterOp, OProjRowParallelOp

logger = logging.getLogger(__name__)
_TP_SIZE = 8
_LOCAL_K = 1536
_HIDDEN = 7168
_MAX_ROWS = 768
_ND_FORMAT = 2
_SLOT_BYTES = 6 * 1024 * 1024


@cache
def _native_ops():
    ops = torch.ops._C_ascend_kimi_mm_reducescatter
    if hasattr(ops, "kimi_mm_reducescatter"):
        return ops
    library = Path(__file__).resolve().parents[2] / "libvllm_ascend_kimi_mm_reducescatter.so"
    if not library.is_file():
        return None
    try:
        torch.ops.load_library(str(library))
    except (RuntimeError, OSError) as error:
        logger.warning("Could not load the O projection ReduceScatter library: %s", error)
        return None
    return ops


def _gather(value, group):
    values = [None] * _TP_SIZE
    dist.all_gather_object(values, value, group=group)
    return values


def _init_ub(device, cpu_group, eligible):
    """Return an IPC context only when every rank can use the same device path."""
    try:
        node = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        node = None
    ops = _native_ops() if eligible else None
    peers = _gather((node, ops is not None), cpu_group)
    if not node or any(peer != (node, True) for peer in peers):
        return None

    rank = dist.get_rank(cpu_group)
    ctx_id = 0
    share = None
    verify_pids = False
    with torch.npu.device(device):
        try:
            ctx_id = ops.ub_rs_create_ctx(rank, _TP_SIZE, _SLOT_BYTES)
            if ctx_id > 0:
                key, pid, verify_pids, multi_port_status = ops.ub_rs_get_export_info(ctx_id)
                if multi_port_status == 0:
                    share = (pid, bytes(key.tolist()))
        except RuntimeError as error:
            logger.warning("Could not allocate Direct-UB buffers on rank %s: %s", rank, error)

        shares = _gather(share, cpu_group)
        if any(info is None for info in shares):
            if ctx_id > 0:
                ops.ub_rs_destroy_ctx(ctx_id)
            return None

        ready = True
        try:
            if verify_pids:
                pids = [pid for peer, (pid, _) in enumerate(shares) if peer != rank]
                ready = ops.ub_rs_set_import_pids(ctx_id, pids) == 0
        except RuntimeError as error:
            logger.warning("Could not authorize Direct-UB peers on rank %s: %s", rank, error)
            ready = False

        # Finish authorizing peer PIDs before any rank imports the buffers.
        if all(_gather(ready, cpu_group)):
            try:
                for peer, (_, key) in enumerate(shares):
                    if peer != rank:
                        key_tensor = torch.tensor(list(key), dtype=torch.uint8, device="cpu")
                        if ops.ub_rs_import_peer(ctx_id, peer, key_tensor) != 0:
                            ready = False
                            break
            except RuntimeError as error:
                logger.warning("Could not import Direct-UB buffers on rank %s: %s", rank, error)
                ready = False
        else:
            ready = False
        if not all(_gather(ready, cpu_group)):
            ops.ub_rs_destroy_ctx(ctx_id)
            return None
    return ops, ctx_id


def _is_sp_decode():
    if not is_forward_context_available():
        return False
    metadata = get_forward_context().attn_metadata
    entries = metadata.values() if isinstance(metadata, dict) else (metadata,)
    counts = [entry for entry in entries if hasattr(entry, "num_prefills") and hasattr(entry, "num_decodes")]
    return (
        bool(counts)
        and all(entry.num_prefills == 0 for entry in counts)
        and any(entry.num_decodes > 0 for entry in counts)
    )


def _is_localtp_decode():
    if not is_forward_context_available():
        return False
    # OTP groups span DP ranks. The graph mode is synchronized across DP
    # ranks. Local request metadata alone cannot decide which collective to use.
    mode = get_current_vllm_config().compilation_config.cudagraph_mode
    return mode in (CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_AND_PIECEWISE) and (
        get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
    )


class KimiDecodeOProj:
    """Own the rank-local full O weight and the native ACLGraph resources."""

    def __init__(self, layer, group):
        self.layer = layer
        self.group = group
        self.native = None
        self.prepared = False

    @staticmethod
    def supports(layer, group):
        return (
            group.world_size == _TP_SIZE
            and isinstance(layer.quant_method, UnquantizedLinearMethod)
            and layer.bias is None
            and tuple(layer.weight.shape) == (_HIDDEN, _LOCAL_K)
            and layer.weight.dtype == torch.bfloat16
        )

    def prepare(self):
        if self.prepared or torch.npu.is_current_stream_capturing():
            return
        weight = self.layer.weight
        self.native = _init_ub(weight.device, self.group.cpu_group, weight.device.type == "npu")
        if self.native is not None:
            ops, ctx_id = self.native
            ready = True
            try:
                ops.prepare_weight(weight, ctx_id)
            except RuntimeError as error:
                logger.warning("Could not prepare the Kimi decode projection weight: %s", error)
                ready = False
            if all(_gather(ready, self.group.cpu_group)):
                # Captured graphs retain raw peer addresses. Keep the contexts
                # owned by the extension until worker teardown.
                self.weight = weight
                self.weight_version = None if weight.is_inference() else weight._version
            else:
                ops.ub_rs_destroy_ctx(ctx_id)
                self.native = None
        self.prepared = True

    def try_project(self, x: torch.Tensor, out: torch.Tensor) -> bool:
        if x.ndim != 2:
            return False
        m = x.shape[0]
        if (
            x.shape[1] != _LOCAL_K
            or x.dtype != torch.bfloat16
            or x.device.type != "npu"
            or not x.is_contiguous()
            or torch_npu.get_npu_format(x) != _ND_FORMAT
            or x.data_ptr() % 32
            or not 0 < m <= _MAX_ROWS
            or m % _TP_SIZE
            or out.ndim != 2
            or out.shape[0] > m // _TP_SIZE
            or out.shape[1] != _HIDDEN
            or out.dtype != x.dtype
            or out.device != x.device
            or not out.is_contiguous()
            or torch_npu.get_npu_format(out) != _ND_FORMAT
            or out.data_ptr() % 32
            or torch._C._overlaps(x, out)
        ):
            return False
        if self.native is None or self.weight is not self.layer.weight:
            return False
        if self.weight_version is not None and self.weight_version != self.layer.weight._version:
            return False
        ops, ctx_id = self.native
        ops.kimi_mm_reducescatter(x, self.layer.weight, out, ctx_id)
        return True


class KimiDecodeSPProjection(CustomRowParallelOp):
    """Keep the existing SP projection contract and accelerate its decode call."""

    def __init__(self, layer, prefill_op: KimiOProjMMReduceScatterOp | None):
        super().__init__(layer)
        self.update_attrs()
        self.decode_op = KimiDecodeOProj(layer, self.comm_group)
        self.prefill_op = prefill_op

    def try_kimi_decode_into(self, input_: torch.Tensor, output: torch.Tensor) -> bool:
        self.decode_op.prepare()
        return _is_sp_decode() and self.decode_op.try_project(self.get_input_parallel(input_), output)

    def apply_into(self, input_: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        if self.try_kimi_decode_into(input_, output):
            return output
        if self.prefill_op is not None:
            return self.prefill_op.apply_into(input_, output)
        assert self.quant_method is not None
        partial = self.quant_method.apply(self.layer, self.get_input_parallel(input_), None)
        if partial.shape[0] % self.tp_size:
            output.copy_(sp_reduce_scatter(partial))
        else:
            dist.reduce_scatter_tensor(output, partial, group=self.comm_group.device_group)
        return output

    def apply_impl(self, input_: torch.Tensor) -> tuple[torch.Tensor, None]:
        self.decode_op.prepare()
        if _is_sp_decode():
            x = self.get_input_parallel(input_)
            if x.shape[0] % _TP_SIZE == 0:
                output = x.new_empty((x.shape[0] // _TP_SIZE, _HIDDEN))
                if self.decode_op.try_project(x, output):
                    return output, None
        if self.prefill_op is not None:
            return self.prefill_op.apply_impl(input_)
        assert self.quant_method is not None
        partial = self.quant_method.apply(self.layer, self.get_input_parallel(input_), None)
        return sp_reduce_scatter(partial), None


class KimiDecodeLocalTPProjection(OProjRowParallelOp):
    """Reuse LocalTP's input exchange and replace the projection and token reduction."""

    def __init__(self, layer):
        super().__init__(layer)
        self.update_attrs()
        self.decode_op = KimiDecodeOProj(layer, self.comm_group)

    def try_kimi_decode_into(self, input_: torch.Tensor, out: torch.Tensor) -> bool:
        self.decode_op.prepare()
        if not _is_localtp_decode():
            return False
        input_parallel = self._exchange_input(input_)
        if not self.decode_op.try_project(input_parallel, out):
            result = super()._project_and_reduce(input_parallel, None)
            out.copy_(result[: out.shape[0]])
        return True

    def _project_and_reduce(self, input_parallel, bias):
        self.decode_op.prepare()
        if _is_localtp_decode():
            out = input_parallel.new_empty((input_parallel.shape[0] // _TP_SIZE, _HIDDEN))
            if self.decode_op.try_project(input_parallel, out):
                return out
        return super()._project_and_reduce(input_parallel, bias)
