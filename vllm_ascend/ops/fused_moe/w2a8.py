# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Complete W2A8 FFN execution over resident mixed W2/W4 expert weights."""

import torch

from vllm_ascend.quantization.methods.w2a8.w2a8_layout import SWIGLU_VARIANT_TO_ACTIVATION_TYPE
from vllm_ascend.quantization.methods.w2a8.w2a8_runtime import GroupedFFNRuntime

MAX_GROUPED_EXPERTS = 256  # Framework routing validation limit.
DEFAULT_GRAPH_ROW_CAPACITY = 8  # One decode query with top-k up to eight.


class _GroupedFullFFNOps:
    """Thin adapter to the flashinfer Ascend950 mixed W2/W4 grouped FFN custom op."""

    def __init__(self, device, *, graph_enabled=False):
        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index is None:
            raise ValueError("Grouped FFN requires an explicit NPU index.")
        self.runtime = GroupedFFNRuntime(torch, self.device, graph_enabled=bool(graph_enabled))

    def full_ffn(self, data, scales, counts, bank):
        fields = bank["fields"]
        rows, columns = data.shape
        if counts.dtype != torch.int64:
            counts = counts.to(torch.int64)
        activation_type = bank.get("activation_type")
        if activation_type is None:
            activation_type = SWIGLU_VARIANT_TO_ACTIVATION_TYPE[bank["swiglu_variant"]]
        gate_table = fields.get("gate_table")
        if gate_table is not None and gate_table.numel() == 0:
            gate_table = None
        down_table = fields.get("down_table")
        if down_table is not None and down_table.numel() == 0:
            down_table = None
        gate_w4 = bank["gate_w4"]
        if gate_w4.dtype != torch.uint32:
            gate_w4 = gate_w4.view(torch.uint32)
        down_w4 = bank["down_w4"]
        if down_w4.dtype != torch.uint32:
            down_w4 = down_w4.view(torch.uint32)
        x_fp8 = data.view(torch.float8_e4m3fn)
        x_scales = scales.view(torch.float8_e8m0fnu).reshape(rows, columns // 64, 2)
        return self.runtime(
            x_fp8,
            fields["gate_weight"],
            fields["gate_row_scale"],
            fields["down_weight"],
            fields["down_row_scale"],
            x_scales,
            counts,
            gate_w4,
            down_w4,
            gate_up_weight_table=gate_table,
            down_weight_table=down_table,
            activation_type=activation_type,
            group_list_type=1,
        )

    @staticmethod
    def check_eager():
        capturing = getattr(torch.npu, "is_current_stream_capturing", None)
        if capturing is not None and capturing():
            raise RuntimeError("W2A8 eager execution cannot run during graph capture.")


def _to_int64_counts(group_list: torch.Tensor, group_type: int) -> torch.Tensor:
    counts = group_list if group_list.dtype == torch.int64 else group_list.to(torch.int64)
    if group_type == 1:
        return counts
    zero = torch.zeros(1, dtype=torch.int64, device=counts.device)
    return torch.diff(counts, prepend=zero)


class W2A8ExpertWeights:
    """Resident mixed expert weights with one complete-FFN compute path."""

    @property
    def num_experts(self):
        return self.moe_config.num_local_experts

    @property
    def allow_padding(self):
        return self.moe_config.ep_size > 1

    def __init__(
        self,
        layer,
        layer_spec,
        *,
        graph_enabled=False,
        graph_row_capacity=DEFAULT_GRAPH_ROW_CAPACITY,
        strict_validity=False,
        _test_ops=None,
        _test_activation=None,
    ):
        if type(graph_row_capacity) is not int or graph_row_capacity < 1:
            raise ValueError("W2A8 graph routed row capacity must be a positive integer.")
        # The serving configuration derives this from the largest decode graph
        # bucket times top-k. It does not limit ordinary eager prefill rows.
        self.graph_row_capacity = graph_row_capacity
        if type(graph_enabled) is not bool:
            raise ValueError("W2A8 graph_enabled must be boolean.")
        self.graph_enabled = graph_enabled
        if type(strict_validity) is not bool:
            raise ValueError("W2A8 strict_validity must be boolean.")
        self.strict_validity = strict_validity
        self.activation = _test_activation
        if self.activation is None:
            from vllm_ascend.ops.fused_moe import w2a8_activation

            self.activation = w2a8_activation
        self.specs = layer_spec.specs
        self.moe_config = layer.moe_config
        self._initialize_full_ffn(layer, layer_spec, _test_ops)

    def _initialize_full_ffn(self, layer, layer_spec, test_ops):
        from vllm_ascend.ops.fused_moe import w2a8_routes

        self.full_ffn_bank = layer.w2a8_full_ffn_bank
        bank = self.full_ffn_bank
        if bank["expert_ids"] != tuple(layer_spec.expert_ids):
            raise ValueError("Full FFN resident expert order does not match the loaded layer.")
        if not 1 <= self.num_experts <= MAX_GROUPED_EXPERTS or len(bank["expert_ids"]) > MAX_GROUPED_EXPERTS:
            raise ValueError("W2A8 full_ffn requires 1..256 logical and at most 256 resident experts.")
        resident_ids = bank["expert_ids"]
        if any(type(expert) is not int for expert in resident_ids) or tuple(resident_ids) != tuple(
            range(self.num_experts)
        ):
            raise ValueError("Full FFN requires every local expert in contiguous logical order.")
        self.device = layer.w2a8_anchor.device
        self.device_router = w2a8_routes
        self.ops = (
            test_ops if test_ops is not None else _GroupedFullFFNOps(self.device, graph_enabled=self.graph_enabled)
        )
        self.capture_owners = []
        self.full_ffn_submissions = 0  # Python submissions, including capture; not a graph replay counter.
        self.full_ffn_graph_captures = 0

    def _apply_full_ffn_fast(self, hidden, group_list, group_type, capturing, dynamic_scale):
        if not hidden.shape[0]:
            result = torch.zeros((0, self.specs["down"].rows), dtype=torch.bfloat16, device=hidden.device)
            if capturing:
                self.capture_owners.append((hidden, group_list, dynamic_scale, result))
            return result
        logical_counts = _to_int64_counts(group_list, group_type)
        output = self.ops.full_ffn(hidden, dynamic_scale, logical_counts, self.full_ffn_bank)
        self.full_ffn_submissions += 1
        if capturing:
            self.full_ffn_graph_captures += 1
            self.capture_owners.append((hidden, group_list, dynamic_scale, logical_counts, output))
        return output

    def _apply_full_ffn_strict(self, hidden, group_list, group_type, capturing, dynamic_scale):
        if not hidden.shape[0]:
            result = torch.zeros((hidden.shape[0], self.specs["down"].rows), dtype=torch.bfloat16, device=hidden.device)
            if capturing:
                self.capture_owners.append((hidden, group_list, dynamic_scale, result))
            return result
        # Initialization guarantees that every local expert occupies its own
        # count position, so dynamic metadata needs no mapping or gather.
        fused_quantized = self.activation.use_fused_quantized_prepare(hidden, output_width=self.specs["down"].rows)
        if fused_quantized:
            data, scales, _, logical_counts, route_flags, route_metadata = self.activation.prepare_quantized_identity(
                hidden, dynamic_scale, group_list, group_type, allow_padding=self.allow_padding, in_place=True
            )
        else:
            logical_counts, route_flags, route_metadata = self.device_router.prepare_identity_metadata(
                hidden,
                group_list,
                group_type,
                allow_padding=self.allow_padding,
                allow_quantized=True,
            )
            data, scales, _ = self.activation.prepare_quantized(
                hidden,
                dynamic_scale,
                route_flags=route_flags,
                route_metadata=route_metadata,
                initialize_padding=False,
                in_place=True,
            )
        # The native capacity entry consumes only validated live rows.
        output = self.ops.full_ffn(data, scales, logical_counts, self.full_ffn_bank)
        self.full_ffn_submissions += 1
        self.activation.clear_output_padding(output, route_metadata)
        if capturing:
            self.full_ffn_graph_captures += 1
            self.capture_owners.append(
                (hidden, group_list, dynamic_scale, logical_counts, route_flags, route_metadata, data, scales, output)
            )
        # Eager workspaces die here; the current stream/queued launch owns them
        # until completion. Only actual captures retain per-graph storage.
        return output

    def _apply_full_ffn(self, hidden, group_list, group_type, limit, capturing, dynamic_scale=None):
        if limit != self.full_ffn_bank["swiglu_limit"]:
            raise ValueError("Full FFN SwiGLU limit must match the loaded bank.")
        if group_list.device != self.device:
            group_list = group_list.to(self.device)
        if not self.strict_validity:
            return self._apply_full_ffn_fast(hidden, group_list, group_type, capturing, dynamic_scale)
        return self._apply_full_ffn_strict(hidden, group_list, group_type, capturing, dynamic_scale)

    @torch.inference_mode()
    def apply(self, hidden_states, group_list, group_list_type, swiglu_limit, *, dynamic_scale=None):
        limit = 0.0 if swiglu_limit is None else swiglu_limit
        capturing = False
        graph_rows = self.graph_row_capacity
        if self.graph_enabled:
            capture_query = getattr(torch.npu, "is_current_stream_capturing", None)
            capturing = capture_query is not None and capture_query()
            if capturing and hidden_states.shape[0] > graph_rows:
                raise RuntimeError(f"W2A8 whole-graph execution supports at most {graph_rows} routed rows.")
        else:
            self.ops.check_eager()
        if (
            hidden_states.ndim != 2
            or hidden_states.dtype != torch.float8_e4m3fn
            or dynamic_scale is None
            or hidden_states.device != self.device
            or hidden_states.shape[1] != self.specs["gate_up"].columns
        ):
            raise ValueError("W2A8 expects dispatched E4M3 [tokens,hidden] with K32 E8M0 scales.")
        if (
            not isinstance(dynamic_scale, torch.Tensor)
            or dynamic_scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
            or dynamic_scale.numel() != hidden_states.numel() // 32
            or dynamic_scale.device != hidden_states.device
            or not dynamic_scale.is_contiguous()
        ):
            raise ValueError("W2A8 expects one contiguous E8M0 scale per 32 dispatched values on the same device.")
        if (
            group_list_type not in (0, 1)
            or group_list.ndim != 1
            or group_list.dtype not in (torch.int32, torch.int64)
            or group_list.numel() != self.num_experts
        ):
            raise ValueError("W2A8 group_list must have an integer count/prefix for every logical expert.")
        if self.graph_enabled and group_list.device != self.device:
            raise ValueError("W2A8 graph group_list must be on the same device as hidden states.")
        return self._apply_full_ffn(hidden_states, group_list, group_list_type, limit, capturing, dynamic_scale), None
