# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepEP MegaMoE for homogeneous 28-core EP groups."""

import inspect
from functools import partial
from typing import Any

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed.parallel_state import get_node_count, in_the_same_node_as
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config, is_optimized_deepgemm_mega_moe_requested
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import _BaseMegaMoEExperts
from vllm_ascend.third_party.deepgemm import load_deepgemm_mega_gate

_PREWEIGHT_MAX_TOKENS = 1024


def _deepep_runtime_capabilities() -> tuple[str, int]:
    """Check the public DeepEP MegaMoE entry points before any buffer collective."""
    if not get_current_hardware_profile().supports(HardwareCapability.DEEPGEMM_MEGA_MOE):
        raise RuntimeError("The hardware profile does not support MegaMoE")
    from deep_ep_experimental import megamoe as mm  # type: ignore[import-not-found]

    load_deepgemm_mega_gate()
    config = get_current_vllm_config()
    use_a4 = is_optimized_deepgemm_mega_moe_requested(config)
    capacity = config.scheduler_config.max_num_batched_tokens

    kernel = "fp4_fp4_mega_moe" if use_a4 else "fp8_fp4_mega_moe"
    for obj, name in (
        (mm, kernel),
        (mm, "SymmBuffer"),
        (mm, "transform_weights_for_mega_moe"),
        (mm.SymmBuffer, "mhc_outputs"),
    ):
        if not callable(getattr(obj, name, None)):
            raise RuntimeError(f"DeepEP MegaMoE is missing {name}")
    return kernel, capacity


def require_deepep_mega_moe(group) -> None:
    # A local import error must not strand peers in all_gather_object or SymmBuffer.
    local: tuple[str, int] | str
    try:
        local = _deepep_runtime_capabilities()
    except Exception as exc:
        local = f"{type(exc).__name__}: {exc}"
    reports = [None] * group.world_size
    torch.distributed.all_gather_object(reports, local, group=group.cpu_group)
    if any(isinstance(report, str) or report != reports[0] for report in reports):
        details = ", ".join(f"rank {rank}: {report}" for rank, report in enumerate(reports))
        raise RuntimeError(f"28-core DeepEP MegaMoE is unavailable or inconsistent across EP ranks ({details})")


def _ensure_nd(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.contiguous()
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    if callable(get_fmt) and get_fmt(tensor) != 2:
        tensor = torch_npu.npu_format_cast(tensor, 2).contiguous()
    return tensor


def _nd_pair(pair, shared: bool, a4: bool):
    weight, scale = pair
    data = _ensure_nd(weight.detach().unsqueeze(0) if shared else weight.detach().contiguous().view(torch.uint8))
    n, rows, k = data.shape
    groups = k * (1 if shared else 2) // 32
    shape = (n, rows, groups) if a4 else (n, rows, groups // 2, 2)
    scales = _ensure_nd(scale.detach().contiguous().view(torch.uint8).reshape(shape))
    return data, scales.view(torch.float8_e8m0fnu)


def _is_unsupported_layout_error(exc: ValueError) -> bool:
    return "layout" in str(exc).lower()


def _supports_symm_buffer_base(symm_buffer_cls) -> bool:
    try:
        params = inspect.signature(symm_buffer_cls).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        (param.name == "base" and param.kind is not inspect.Parameter.POSITIONAL_ONLY)
        or param.kind is inspect.Parameter.VAR_KEYWORD
        for param in params
    )


def _dspark_config(config):
    spec = getattr(config, "speculative_config", None)
    if spec is not None and getattr(spec, "method", None) == "dspark":
        draft = spec.draft_model_config.hf_text_config
        if getattr(draft, "dspark_n_routed_experts", None) is not None:
            return draft
    return None


def _dspark_shape(config, target_shape, num_shared_experts: int):
    draft = _dspark_config(config)
    if draft is None:
        return None
    _, capacity, _, hidden, intermediate = target_shape
    # Context tokens only update WKV; draft MoE runs one query block per sequence.
    if capacity > _PREWEIGHT_MAX_TOKENS:
        queries = config.scheduler_config.max_num_seqs * config.speculative_config.num_speculative_tokens
        capture = config.compilation_config.cudagraph_capture_sizes or ()
        capacity = min(capacity, max(2 * _PREWEIGHT_MAX_TOKENS, queries, *capture))
    draft_shared = getattr(draft, "n_shared_experts", num_shared_experts) or 0
    return (
        draft.n_routed_experts,
        capacity,
        draft.num_experts_per_tok,
        getattr(draft, "hidden_size", hidden),
        getattr(draft, "moe_intermediate_size", intermediate),
        draft_shared,
    )


def _session_spec(name: str, shape, *, num_shared_experts: int, mma_type: str) -> dict[str, Any]:
    num_experts, capacity, topk, hidden, intermediate = shape
    return {
        "name": name,
        "num_experts": num_experts,
        "num_max_tokens_per_rank": capacity,
        "num_topk": topk,
        "hidden": hidden,
        "intermediate_hidden": intermediate,
        "num_shared_experts": num_shared_experts,
        "mma_type": mma_type,
        "route_weight_before_quant": capacity <= _PREWEIGHT_MAX_TOKENS,
        "variable_token_counts": True,
    }


def _resolve_ranks_per_node(group) -> int:
    # Each DP worker can see just its own NPU. LL needs the number of EP peers
    # on the same node, irrespective of the worker's device visibility.
    if get_node_count() == 1:
        return group.world_size
    ranks_per_node = sum(in_the_same_node_as(group.cpu_group))
    if ranks_per_node <= 0 or group.world_size % ranks_per_node != 0:
        return 0
    return ranks_per_node


def _validate_ll_eplb(config, *, uses_ll: bool, preconverted_ll: bool) -> None:
    if not uses_ll or preconverted_ll or not getattr(config.parallel_config, "enable_eplb", False):
        return
    eplb_cfg = getattr(get_ascend_config(), "eplb_config", None)
    if getattr(eplb_cfg, "mode", None) != "static":
        raise ValueError(
            "DeepEP MegaMoE low-latency path without pre-converted LL weights does not support "
            "dynamic EPLB because it caches private transposed weight panels (_ll_panels) that "
            "are not refreshed after online expert migration. Upgrade DeepEP to a wheel with "
            "pre-converted LL weight support, disable --enable-eplb, or use static EPLB placement."
        )


class DeepEpMegaMoEExperts(_BaseMegaMoEExperts):
    def __init__(self, layer):
        super().__init__(layer)
        from deep_ep_experimental import megamoe as mm

        config = get_current_vllm_config()
        a4 = self.use_activation_4bit
        self.mega_gate = load_deepgemm_mega_gate()
        self.kernel = mm.fp4_fp4_mega_moe if a4 else mm.fp8_fp4_mega_moe

        # The target loads before DSpark. All layers with the same shape share
        # one buffer; distinct model shapes share one DeepEP runtime through
        # SymmBuffer.sessions(...) (or SymmBuffer(..., base=...) when available).
        shape = self.num_experts, self.max_tokens, self.topk, self.hidden, self.intermediate
        key = (*shape, self.num_shared_experts, a4)
        buffers = vars(self._group).setdefault("_deepep_mega_moe_buffers", {})
        new_buffer = key not in buffers
        base_entry = next(iter(buffers.values()), None) if new_buffer else None
        base = None if base_entry is None else base_entry[0]
        if new_buffer:
            buffers[key] = self._create_buffer(mm, shape, base=base)
        self.buffer, self._gate_ids_i64 = buffers[key]
        self.max_tokens = self.buffer.num_max_tokens_per_rank
        self.input_fp8 = self.buffer.x
        self.input_scale = self.buffer.x_sf.view(torch.uint8).view(torch.int16)
        self.topk_ids, self.topk_weights = self.buffer.topk_idx, self.buffer.topk_weights

        uses_ll = bool(getattr(self.buffer, "uses_ll", False))
        self._w13, self._w2, shared, l1, l2, preconverted_ll = self._pack_weights(mm, layer, uses_ll=uses_ll)
        _validate_ll_eplb(config, uses_ll=uses_ll, preconverted_ll=preconverted_ll)
        self.shared_l1_weights, self.shared_l2_weights = l1, l2
        layer.w13_weight.data, layer.w13_weight_scale.data = self._w13[:2]
        layer.w2_weight.data, layer.w2_weight_scale.data = self._w2[:2]
        self._bind_shared_experts(shared, l1, l2)
        if new_buffer:
            logger.info(
                "DeepEP MegaMoE: experts=%d topk=%d shared=%d H=%d I=%d capacity=%d mma=%s uses_ll=%s "
                "preconverted_ll=%s shared_runtime=%s",
                self.num_experts,
                self.topk,
                self.num_shared_experts,
                self.hidden,
                self.intermediate,
                self.max_tokens,
                self.buffer.mma_type,
                uses_ll,
                preconverted_ll,
                base is not None or getattr(self._group, "_deepep_mega_moe_sessions", None) is not None,
            )

    def _pack_weights(self, mm, layer, *, uses_ll: bool):
        a4 = self.use_activation_4bit
        urma_capable = bool(getattr(self.buffer, "_urma_capable", False))
        routed_inputs = ((layer.w13_weight, layer.w13_weight_scale), (layer.w2_weight, layer.w2_weight_scale))

        def pack_wave(first, second, shared: bool = False):
            # URMA-capable W4A8 buffers route large batches to URMA and small
            # batches to MTE; layout="auto" keeps both paths valid without planar.
            if a4:
                layout = "a4w4_nd"
            elif shared or urma_capable:
                layout = "auto"
            else:
                layout = "tiled"
            options = {} if a4 else {"keep_planar": False}
            return mm.transform_weights_for_mega_moe(
                _nd_pair(first, shared, a4), _nd_pair(second, shared, a4), shared=shared, layout=layout, **options
            )

        if uses_ll:
            ll_layout = "a4w4_ll" if a4 else "a8w4_ll"

            def pack_ll(first, second, shared: bool = False):
                l1_pair, l2_pair = _nd_pair(first, shared, a4), _nd_pair(second, shared, a4)
                try:
                    return mm.transform_weights_for_mega_moe(l1_pair, l2_pair, shared=shared, layout=ll_layout)
                except ValueError as exc:
                    if not _is_unsupported_layout_error(exc):
                        raise
                    return mm.transform_weights_for_mega_moe(l1_pair, l2_pair, shared=shared, layout="ll")

            try:
                w13, w2 = pack_ll(*routed_inputs)
                shared, l1, l2 = self._prepare_shared_weights(layer, partial(pack_ll, shared=True))
                return w13, w2, shared, l1, l2, True
            except ValueError as exc:
                if not _is_unsupported_layout_error(exc):
                    raise

        w13, w2 = pack_wave(*routed_inputs)
        shared, l1, l2 = self._prepare_shared_weights(layer, partial(pack_wave, shared=True))
        return w13, w2, shared, l1, l2, False

    def _match_session_view(self, owner, mma_type: str):
        matches = [
            view
            for view in owner.sessions.values()
            if view.num_experts == self.num_experts
            and view.num_topk == self.topk
            and view.hidden == self.hidden
            and view.intermediate_hidden == self.intermediate
            and view.num_shared_experts == self.num_shared_experts
            and view.mma_type == mma_type
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Unexpected DeepEP session shape: experts={self.num_experts}, topk={self.topk}, "
                f"shared={self.num_shared_experts}, H={self.hidden}, I={self.intermediate}, mma={mma_type}"
            )
        return matches[0]

    @torch.no_grad()
    def _create_buffer(self, mm, shape, *, base=None):
        group = self._group
        config = get_current_vllm_config()
        mma_type = "fp4xfp4" if self.use_activation_4bit else "fp8xfp4"
        sessions_owner = getattr(group, "_deepep_mega_moe_sessions", None)
        if sessions_owner is not None:
            buffer = self._match_session_view(sessions_owner, mma_type)
            return buffer, torch.empty_like(buffer.topk_idx, dtype=torch.int64)

        sessions_factory = getattr(mm.SymmBuffer, "sessions", None)
        if base is None and callable(sessions_factory):
            draft = _dspark_shape(config, shape, self.num_shared_experts)
            if draft is not None and (draft[0], draft[2], draft[3], draft[4], draft[5]) != (
                shape[0],
                shape[2],
                shape[3],
                shape[4],
                self.num_shared_experts,
            ):
                specs = [
                    _session_spec("target", shape, num_shared_experts=self.num_shared_experts, mma_type=mma_type),
                    _session_spec("draft", draft[:5], num_shared_experts=draft[5], mma_type=mma_type),
                ]
                sessions_owner = sessions_factory(
                    group.device_group, specs, ranks_per_node=_resolve_ranks_per_node(group)
                )
                group._deepep_mega_moe_sessions = sessions_owner
                buffer = sessions_owner["target"]
                return buffer, torch.empty_like(buffer.topk_idx, dtype=torch.int64)

        options: dict[str, Any] = {}
        if base is not None:
            if not _supports_symm_buffer_base(mm.SymmBuffer):
                raise RuntimeError(
                    "DeepEP MegaMoE requires SymmBuffer.sessions(...) or SymmBuffer(..., base=...) support to share "
                    "one runtime across distinct model shapes (such as DSpark draft layers)."
                )
            options["base"] = base
        # Leave collective prepare() uncalled so DeepEP uses the shared capacity
        # dynamically across variable per-rank token counts and ACLGraph sizes.
        buffer = mm.SymmBuffer(
            group.device_group,
            *shape,
            num_shared_experts=self.num_shared_experts,
            mma_type=mma_type,
            ranks_per_node=_resolve_ranks_per_node(group),
            route_weight_before_quant=self.max_tokens <= _PREWEIGHT_MAX_TOKENS,
            variable_token_counts=True,
            **options,
        )
        return buffer, torch.empty_like(buffer.topk_idx, dtype=torch.int64)

    def _stage_masked_row(self) -> None:
        self.buffer.x[:1].zero_()
        self.buffer.x_sf[:1].view(torch.uint8).fill_(127)
        if self.use_activation_4bit:
            self.buffer.x_fp4[:1].zero_()
            self.buffer.x_fp4_sf[:1].view(torch.uint8).fill_(127)
        self.buffer.topk_idx[:1].fill_(-1)
        self.buffer.topk_weights[:1].zero_()

    def _launch(self, kernel_out):
        self.kernel(
            kernel_out,
            self._w13,
            self._w2,
            self.buffer,
            shared_l1_weights=self.shared_l1_weights,
            shared_l2_weights=self.shared_l2_weights,
            cumulative_local_expert_recv_stats=self.expert_tokens,
            activation_clamp=self.activation_clamp,
        )

    def apply(self, layer, x, topk_weights, topk_ids, *, gate=None, prequantized_mx=None, image_token_mask=None):
        from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult

        count = x.shape[0]
        launch_bs = count or 1
        out = torch.empty((launch_bs, self.hidden), dtype=torch.bfloat16, device=x.device)
        if count:
            self._stage_activations(x, count, prequantized_mx, gate)
            self._stage_routing(layer, x, count, topk_weights, topk_ids, gate, image_token_mask)
        else:
            self._stage_masked_row()
        if self.expert_tokens is not None:
            self.expert_tokens.zero_()
        self._launch(out)
        return FusedExpertsResult(routed_out=out[:count], expert_tokens=self.expert_tokens)
