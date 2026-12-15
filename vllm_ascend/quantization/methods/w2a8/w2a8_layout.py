# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-time byte layouts for the mixed W2/W4 complete-FFN kernel.

The checkpoint keeps natural Gate-then-Up rows. Only the resident Gate weight
and table tiles are interleaved; W2 row scales retain their natural row order.
This module deliberately has no torch_npu, vLLM or native-library dependency.
"""

import math

import torch

N_TILE = 32
K_TILE = 16
SCALE_GROUP = 32
FP32_ONE_BITS = 0x3F800000
BITMAP_WORD_BITS = 32
SWIGLU_CLIP_LIMIT = 10.0
SWIGLU_VARIANT_TO_ACTIVATION_TYPE = {
    0: "swiglu",
    1: "swiglu_clamped",
    2: "situ_glu",
}


def swiglu_variant_for_limit(limit):
    """Map the model's clipping semantics to the supported operator variants."""
    limit = 0.0 if limit is None else limit
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit):
        raise ValueError("Complete FFN SwiGLU limit must be a finite non-negative number.")
    if limit == 0:
        return 0
    if limit == SWIGLU_CLIP_LIMIT:
        return 1
    raise ValueError("Grouped FFN supports SwiGLU limit 0 or 10; other limits require an operator extension.")


def activation_type_for_limit(limit):
    """Map the model's clipping semantics to flashinfer activation_type."""
    return SWIGLU_VARIANT_TO_ACTIVATION_TYPE[swiglu_variant_for_limit(limit)]


def pack_precision_bitmap(flags, device):
    words = [0] * ((len(flags) + BITMAP_WORD_BITS - 1) // BITMAP_WORD_BITS)
    for index, flag in enumerate(flags):
        if flag:
            words[index // BITMAP_WORD_BITS] |= 1 << (index % BITMAP_WORD_BITS)
    return torch.tensor(words, dtype=torch.uint32, device=device)


def interleave_gate_up_blocks(value):
    """Interleave the two halves of the first (N32 tile) axis byte-for-byte."""
    blocks = value.shape[0]
    if blocks == 0 or blocks % 2:
        raise ValueError("Complete FFN Gate rows require an even positive number of N32 tiles.")
    return value.reshape(2, blocks // 2, *value.shape[1:]).transpose(0, 1).contiguous().reshape_as(value)


def pack_mxfp4_zn(weight):
    """Convert row-K-packed E2M1 bytes to raw [N/32,K/16,16,16] zN.

    Source bytes pack adjacent K values; destination bytes pack adjacent N rows.
    Integer nibble operations preserve every code, including negative zero. The
    int16 intermediates avoid depending on unsigned-byte arithmetic on the NPU.
    """
    if weight.dtype != torch.uint8 or weight.ndim != 2:
        raise ValueError("Complete FFN MXFP4 weights must be uint8 [N,K/2].")
    rows, half_columns = weight.shape
    columns = half_columns * 2
    if rows < N_TILE or rows % N_TILE or columns < K_TILE or columns % K_TILE:
        raise ValueError("Complete FFN MXFP4 packing requires positive N32/K16 alignment.")
    tiles = weight.reshape(rows // N_TILE, N_TILE, columns // K_TILE, K_TILE // 2).to(torch.int16)
    even_rows, odd_rows = tiles[:, 0::2], tiles[:, 1::2]
    even_k = (even_rows & 15) | ((odd_rows & 15) << 4)
    odd_k = (even_rows >> 4) | (odd_rows & 240)
    return (
        torch.stack((even_k, odd_k), dim=-1)
        .permute(0, 2, 3, 4, 1)
        .contiguous()
        .reshape(rows // N_TILE, columns // K_TILE, K_TILE, N_TILE // 2)
        .to(torch.uint8)
    )


def validate_full_ffn_geometry(gate_spec, down_spec):
    """Reject unsupported shapes before allocating native weight storage."""
    if (
        gate_spec.columns % 64
        or gate_spec.rows % 128
        or down_spec.rows % N_TILE
        or gate_spec.columns <= 0
        or gate_spec.rows <= 0
        or down_spec.rows <= 0
        or down_spec.columns != gate_spec.rows // 2
    ):
        raise ValueError("Complete FFN requires K64, Gate N128, Down N32 and Down K == Gate N/2.")


def validate_full_ffn_spec(layer_spec):
    validate_full_ffn_geometry(layer_spec.specs["gate_up"], layer_spec.specs["down"])
    experts = tuple(layer_spec.expert_ids)
    if experts != tuple(sorted(set(experts))):
        raise ValueError("Complete FFN resident expert ids must be unique and sorted.")
    for expert in experts:
        pair = tuple(layer_spec.quant_types[kind][expert] for kind in ("gate_up", "down"))
        if pair not in (("w2", "w2"), ("w2", "mxfp4"), ("mxfp4", "mxfp4")):
            raise ValueError(f"Complete FFN does not support expert {expert} precision pair {pair}.")


def build_full_ffn_bank(layer, layer_spec, *, swiglu_limit):
    """Pack both projections in one resident-expert order, without requantizing.

    Call only after checkpoint field validation. The returned bank owns newly
    allocated storage, allowing the caller to release every source parameter.
    Precision bitmaps are built once from CPU checkpoint metadata and remain
    on device for the standard grouped operator, including graph replay.
    """
    variant = swiglu_variant_for_limit(swiglu_limit)
    validate_full_ffn_spec(layer_spec)
    experts = tuple(layer_spec.expert_ids)

    device = layer.w2a8_anchor.device
    bank = {"expert_ids": experts, "fields": {}}
    for kind, prefix, native_name in (("gate_up", "w13", "gate"), ("down", "w2", "down")):
        spec = layer_spec.specs[kind]
        rows = spec.rows
        quant_types = layer_spec.quant_types[kind]
        typed_slots = {
            quant_type: {expert: slot for slot, expert in enumerate(e for e in experts if quant_types[e] == quant_type)}
            for quant_type in ("w2", "mxfp4")
        }
        weights = []
        tables = []
        scales = []
        flags = tuple(quant_types[expert] == "mxfp4" for expert in experts)
        for expert in experts:
            quant_type = quant_types[expert]
            source_slot = typed_slots[quant_type][expert]
            if quant_type == "w2":
                packed = getattr(layer, f"{prefix}_packed_indices")[source_slot]
                source_table = getattr(layer, f"{prefix}_codebooks")[source_slot]
                if kind == "gate_up":
                    packed = interleave_gate_up_blocks(packed)
                    source_table = interleave_gate_up_blocks(source_table)
                weights.append(packed.reshape(-1))
                tables.append(source_table.reshape(-1))
                row_scale_bits = getattr(layer, f"{prefix}_out_dim_scale")[source_slot]
                scales.append(row_scale_bits.to(dtype=torch.int64, device=device).contiguous().view(torch.uint8))
            else:
                packed = pack_mxfp4_zn(getattr(layer, f"{prefix}_weight")[source_slot])
                source_scale = getattr(layer, f"{prefix}_weight_scale")[source_slot]
                if kind == "gate_up":
                    packed = interleave_gate_up_blocks(packed)
                    source_scale = interleave_gate_up_blocks(source_scale.reshape(rows // N_TILE, N_TILE, -1))
                weights.append(packed.reshape(-1))
                scales.append(source_scale.reshape(-1))
        weight = (
            torch.cat(weights).to(device=device, dtype=torch.uint8).contiguous()
            if weights
            else torch.empty(0, dtype=torch.uint8, device=device)
        )
        scale = (
            torch.cat(scales).to(device=device, dtype=torch.uint8).reshape(-1, rows).contiguous()
            if scales
            else torch.empty((0, rows), dtype=torch.uint8, device=device)
        )
        table = torch.cat(tables).to(device=device, dtype=torch.uint8).contiguous() if tables else None
        bank["fields"].update(
            {f"{native_name}_weight": weight, f"{native_name}_table": table, f"{native_name}_row_scale": scale}
        )
        bank[f"{native_name}_w4"] = pack_precision_bitmap(flags, device)
    bank["swiglu_limit"] = 0.0 if swiglu_limit is None else float(swiglu_limit)
    bank["swiglu_variant"] = variant
    bank["activation_type"] = SWIGLU_VARIANT_TO_ACTIVATION_TYPE[variant]
    return bank
