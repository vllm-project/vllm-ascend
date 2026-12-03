# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Complete GS32 FFN execution over resident mixed W2/W4 expert weights."""

import torch

from vllm_ascend.quantization.methods.w2a8.vq2a8_gs32_contract import gs32_graph_enabled

MAX_GROUPED_EXPERTS = 256  # Framework routing validation limit.
DEFAULT_GRAPH_ROW_CAPACITY = 8  # One decode query with top-k up to eight.


def initialize_quantization_validity(runner, *, breakable=False):
    """Bind every GS32 layer to status storage shared by either model runner."""
    runner._quantization_validity = None
    runner._quantization_validity_buffers = ()
    config = runner.vllm_config
    if runner.model_config.quantization != "vq2a8" or not getattr(config.quant_config, "is_gs32", False):
        return
    if breakable and gs32_graph_enabled(config):
        raise ValueError("GS32 full decode graphs require VLLM_USE_BREAKABLE_CUDAGRAPH=0.")
    if not (config.additional_config or {}).get("vq2a8", {}).get("enable_quantization_checks", False):
        return
    states = {}
    for module in runner.model.modules():
        weights = getattr(module, "vq2a8_weights", None)
        if weights is None:
            continue
        index = module.vq2a8_layer_index
        if index in states and states[index] is not weights:
            raise RuntimeError(f"Duplicate quantization validity owner for layer {index}.")
        states[index] = weights
    if set(states) != set(config.quant_config.layers):
        raise RuntimeError("Quantization validity must cover every configured expert layer.")
    owners = tuple(states[index] for index in sorted(states))
    if len({id(weights) for weights in owners}) != len(owners):
        raise RuntimeError("Quantization validity owners must be distinct for each expert layer.")
    for weights in owners:
        flag = weights.validity_buffer
        if (
            not isinstance(flag, torch.Tensor)
            or flag.dtype != torch.bool
            or flag.shape != ()
            or flag.device != runner.device
        ):
            raise RuntimeError("Quantization validity requires a device-resident boolean scalar per layer.")
    # Validate all owners before mutating any. Stable views live outside graph
    # pools; zeroing at each forward detects missed writes on graph replay.
    runner._quantization_validity = torch.zeros(len(owners), dtype=torch.bool, device=runner.device)
    runner._quantization_validity_buffers = runner._quantization_validity.unbind()
    for weights, flag in zip(owners, runner._quantization_validity_buffers):
        weights.validity_buffer = flag
        weights.defer_validity = True


def check_quantization_validity(runner):
    """Consume one aggregate device status before sampling, never in capture."""
    validity = getattr(runner, "_quantization_validity", None)
    if validity is not None and not bool(validity.all()):
        raise RuntimeError("Quantized expert forward failed validity checks.")


class _GroupedFullFFNOps:
    """Thin adapter to the packaged ACLNN operator; no raw launch ABI or plans."""

    def __init__(self, device):
        from vllm_ascend.quantization.vq2a8_gs32_runtime import OPERATOR_NAME, load_grouped_operator

        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index is None:
            raise ValueError("Grouped FFN requires an explicit NPU index.")
        with torch.npu.device(self.device):
            load_grouped_operator(torch)
        self.operator = getattr(torch.ops._C_ascend, OPERATOR_NAME.split("::", 1)[1])

    def full_ffn(self, data, scales, counts, bank):
        fields = bank["fields"]
        rows, columns = data.shape
        # These are byte-preserving views, not numerical dtype conversions.
        return self.operator(
            data.view(torch.float8_e4m3fn),
            fields["gate_weight"],
            fields["gate_table"],
            fields["gate_row_scale"].view(torch.uint64),
            fields["down_weight"],
            fields["down_table"],
            fields["down_row_scale"].view(torch.uint64),
            scales.view(torch.float8_e8m0fnu).reshape(rows, columns // 64, 2),
            counts,
            bank["gate_w4"],
            bank["down_w4"],
            bank["swiglu_variant"],
        )

    @staticmethod
    def check_eager():
        capturing = getattr(torch.npu, "is_current_stream_capturing", None)
        if capturing is not None and capturing():
            raise RuntimeError("GS32 eager execution cannot run during graph capture.")


class GS32ExpertWeights:
    """Resident mixed expert weights with one complete-FFN compute path."""

    @property
    def ignores_dispatch_padding(self) -> bool:
        """Input quantization masks inactive rows; finish defines output padding."""
        return True

    def __init__(
        self,
        layer,
        layer_spec,
        *,
        graph_enabled=False,
        enable_quantization_checks,
        graph_row_capacity=DEFAULT_GRAPH_ROW_CAPACITY,
        startup_state=None,
        _test_ops=None,
        _test_activation=None,
    ):
        if type(graph_row_capacity) is not int or graph_row_capacity < 1:
            raise ValueError("GS32 graph routed row capacity must be a positive integer.")
        # The serving configuration derives this from the largest decode graph
        # bucket times top-k. It does not limit ordinary eager prefill rows.
        self.graph_row_capacity = graph_row_capacity
        if type(graph_enabled) is not bool:
            raise ValueError("GS32 graph_enabled must be boolean.")
        self.graph_enabled = graph_enabled
        if type(enable_quantization_checks) is not bool:
            raise ValueError("enable_quantization_checks must be a boolean.")
        self.enable_quantization_checks = enable_quantization_checks
        self.activation = _test_activation
        if self.activation is None:
            from vllm_ascend.ops.fused_moe import vq2a8_gs32_activation

            self.activation = vq2a8_gs32_activation
        self.specs = layer_spec.specs
        self.expert_slots = {expert: slot for slot, expert in enumerate(layer_spec.expert_ids)}
        self.num_experts = layer.vq2a8_num_experts
        self.allow_padding = getattr(layer, "vq2a8_ep_size", 1) > 1
        self._initialize_full_ffn(layer, _test_ops, startup_state)

    def _initialize_full_ffn(self, layer, test_ops, startup_state):
        from vllm_ascend.ops.fused_moe import vq2a8_gs32_routes

        self.full_ffn_bank = layer.vq2a8_full_ffn_bank
        bank = self.full_ffn_bank
        if bank["expert_ids"] != tuple(self.expert_slots):
            raise ValueError("Full FFN resident expert order does not match the loaded layer.")
        if not 1 <= self.num_experts <= MAX_GROUPED_EXPERTS or len(self.expert_slots) > MAX_GROUPED_EXPERTS:
            raise ValueError("GS32 full_ffn requires 1..256 logical and at most 256 resident experts.")
        resident_ids = bank["expert_ids"]
        if any(type(expert) is not int for expert in resident_ids) or tuple(resident_ids) != tuple(
            range(self.num_experts)
        ):
            raise ValueError("Full FFN requires every local expert in contiguous logical order.")
        self.device = layer.vq2a8_anchor.device
        self.device_router = vq2a8_gs32_routes
        if startup_state is not None:
            startup_state.require_unchanged(startup_state.config)
        self.ops = test_ops if test_ops is not None else _GroupedFullFFNOps(self.device)
        self.defer_validity = False
        self.validity_buffer = torch.zeros((), dtype=torch.bool, device=self.device)
        self.capture_owners = []
        self.full_ffn_submissions = 0  # Python submissions, including capture; not a graph replay counter.
        self.full_ffn_graph_captures = 0
        self.full_ffn_limit = bank["swiglu_limit"]

    def _apply_full_ffn(self, hidden, group_list, group_type, limit, capturing, dynamic_scale=None):
        if limit != self.full_ffn_limit:
            raise ValueError("Full FFN SwiGLU limit must match the loaded bank.")
        if group_list.device != self.device:
            group_list = group_list.to(self.device)
        retained = [hidden, group_list, dynamic_scale] if capturing else None
        if not hidden.shape[0]:
            result = torch.zeros((hidden.shape[0], self.specs["down"].rows), dtype=torch.bfloat16, device=hidden.device)
            status = (group_list == 0).all() if self.enable_quantization_checks else None
            if self.enable_quantization_checks:
                self._accept_validity(status)
            if capturing:
                self.capture_owners.append((*retained, result, status))
            return result
        # Initialization guarantees that every local expert occupies its own
        # count position, so dynamic metadata needs no mapping or gather.
        logical_counts, launch_counts, route_flags, route_metadata = self.device_router.prepare_identity_metadata(
            hidden,
            group_list,
            group_type,
            allow_padding=self.allow_padding,
            allow_quantized=dynamic_scale is not None,
            enable_quantization_checks=self.enable_quantization_checks,
        )
        if dynamic_scale is None:
            data, scales, flags = self.activation.prepare_unchecked(
                hidden, route_flags=route_flags, route_metadata=route_metadata
            )
        else:
            data, scales, flags = self.activation.prepare_quantized(
                hidden,
                dynamic_scale,
                route_flags=route_flags,
                route_metadata=route_metadata,
                enable_quantization_checks=self.enable_quantization_checks,
            )
        # Upstream requires every physical row to belong to an expert. The
        # independent launch counts assign sanitized padding to the last one;
        # logical metadata still controls which outputs belong to this route.
        output = self.ops.full_ffn(data, scales, launch_counts, self.full_ffn_bank)
        self.full_ffn_submissions += 1
        # Check observable inputs, routes and final outputs. The upstream
        # single-output ABI does not expose intermediate quantization validity.
        # Numerical diagnostics are opt-in; output padding is always defined.
        block_flags = self.activation.finish_full_ffn(
            output,
            flags,
            route_flags,
            route_metadata,
            self.validity_buffer,
            enable_quantization_checks=self.enable_quantization_checks,
        )
        self._check_validity()
        if capturing:
            self.full_ffn_graph_captures += 1
            self.capture_owners.append(
                (
                    *retained,
                    logical_counts,
                    launch_counts,
                    route_flags,
                    route_metadata,
                    data,
                    scales,
                    flags,
                    output,
                    block_flags,
                    self.validity_buffer,
                )
            )
        # Eager workspaces die here; the current stream/queued launch owns them
        # until completion. Only actual captures retain per-graph storage.
        return output

    def _accept_validity(self, status):
        self.validity_buffer.copy_(status.reshape(()).bool())
        self._check_validity()

    def _check_validity(self):
        if self.enable_quantization_checks and not self.defer_validity and not bool(self.validity_buffer.cpu()):
            raise ValueError("GS32 device preparation or projection failed validity checks.")

    @torch.inference_mode()
    def apply(self, hidden_states, group_list, group_list_type, swiglu_limit, *, dynamic_scale=None):
        limit = 0.0 if swiglu_limit is None else swiglu_limit
        capturing = False
        graph_rows = self.graph_row_capacity
        if self.graph_enabled:
            capture_query = getattr(torch.npu, "is_current_stream_capturing", None)
            capturing = capture_query is not None and capture_query()
            if capturing and self.enable_quantization_checks and not self.defer_validity:
                raise RuntimeError("GS32 whole-graph capture requires a forward owner for deferred validity.")
            if capturing and hidden_states.shape[0] > graph_rows:
                raise RuntimeError(f"GS32 whole-graph execution supports at most {graph_rows} routed rows.")
        else:
            self.ops.check_eager()
        if (
            hidden_states.ndim != 2
            or hidden_states.dtype != (torch.bfloat16 if dynamic_scale is None else torch.float8_e4m3fn)
            or hidden_states.device != self.device
            or hidden_states.shape[1] != self.specs["gate_up"].columns
        ):
            raise ValueError("GS32 expects dispatched BF16 or E4M3 [tokens,hidden] with matching scales.")
        if (
            group_list_type not in (0, 1)
            or group_list.ndim != 1
            or group_list.dtype not in (torch.int32, torch.int64)
            or group_list.numel() != self.num_experts
        ):
            raise ValueError("GS32 group_list must have an integer count/prefix for every logical expert.")
        if self.graph_enabled and group_list.device != self.device:
            raise ValueError("GS32 graph group_list must be on the same device as hidden states.")
        return self._apply_full_ffn(hidden_states, group_list, group_list_type, limit, capturing, dynamic_scale), None
