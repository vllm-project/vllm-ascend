# SPDX-License-Identifier: Apache-2.0
"""Opt-in single-rank N16/G128 expert banks for the 310P dispatcher."""

from dataclasses import dataclass

import torch

FIELDS = ("weight", "weight_scale", "weight_offset", "weight_sum")


@dataclass(frozen=True)
class Geometry:
    experts: int
    hidden: int
    intermediate: int

    @property
    def shapes(self):
        return (("gate_up_proj", 2 * self.intermediate, self.hidden), ("down_proj", self.hidden, self.intermediate))


# These sizes are fixed by the current 310P device operator ABI, not by N16 packing.
SUPPORTED = Geometry(256, 2048, 512)


def validate(data, shapes, experts):
    if set(data) != {f"{p}.{f}" for p, _, _ in shapes for f in FIELDS}:
        raise ValueError("expected both complete projections")
    result = []
    for p, n, k in shapes:
        bank = tuple(data[f"{p}.{f}"] for f in FIELDS)
        for i, t in enumerate(bank):
            if (
                t.device.type != "cpu"
                or not t.is_contiguous()
                or t.is_neg()
                or t.dtype != (torch.float16 if i else torch.int8)
                or t.shape != (experts, n, k // (128 if i else 2))
            ):
                raise ValueError("wrong bank geometry")
        weight, scale, offset, sums = bank
        if not (scale.isfinite() & (scale > 0)).all() or offset.count_nonzero():
            raise ValueError("unsupported metadata")
        # Metadata has shape [E, N, G] but is already packed in [E, N/16, G, 16] order (G = K/128).
        # Compare groups at a fixed channel lane, not adjacent lanes of the same group.
        tiled = scale.view(experts, n // 16, k // 128, 16)
        if not torch.equal(tiled, tiled[:, :, :1].expand_as(tiled)):
            raise ValueError("this kernel requires constant channel scales")
        # Keep unpack scratch bounded by one expert; signs are arithmetic on int8.
        for packed, expected in zip(weight, sums, strict=True):
            raw = packed.view(n // 16, k // 64, 16, 32).transpose(1, 2).reshape(n, k // 128, 64)
            signed_sum = ((raw << 4) >> 4).sum(-1) + (raw >> 4).sum(-1)
            actual = signed_sum.view(n // 16, 16, k // 128).transpose(1, 2).reshape_as(expected)
            if not torch.equal(actual.half(), expected):
                raise ValueError("signed G128 sums differ")
        result.append(bank)
    return tuple(result)


class Shards:
    """Assemble packed per-expert shards before copying any parameters to the device."""

    def __init__(self, geometry):
        self.geometry = geometry
        self.data = {}
        self.seen = set()
        for p, n, k in geometry.shapes:
            if n % 16 or k % 128 or geometry.experts <= 0 or min(n, k) <= 0:
                raise ValueError("invalid N16/G128 geometry")
            for f in FIELDS:
                self.data[f"{p}.{f}"] = torch.empty(
                    geometry.experts,
                    n,
                    k // (2 if f == "weight" else 128),
                    dtype=torch.int8 if f == "weight" else torch.float16,
                    device="cpu",
                )

    def put(self, name, shard, expert, loaded):
        prefix, sep, field = name.partition("_")
        if (
            not sep
            or field not in FIELDS
            or type(expert) is not int
            or expert not in range(self.geometry.experts)
            or (prefix, shard) not in (("w13", "w1"), ("w13", "w3"), ("w2", "w2"))
        ):
            raise ValueError("unknown expert or shard")
        key = (name, shard, expert)
        if key in self.seen:
            raise ValueError("duplicate N16 shard")
        proj = "down_proj" if prefix == "w2" else "gate_up_proj"
        dest = self.data[f"{proj}.{field}"][expert]
        if prefix == "w13":
            dest = dest.chunk(2)[int(shard == "w3")]
        if (
            loaded.shape != dest.shape
            or loaded.dtype != dest.dtype
            or loaded.device.type != "cpu"
            or not loaded.is_contiguous()
        ):
            raise ValueError("invalid N16 shard geometry")
        dest.copy_(loaded)
        self.seen.add(key)

    def finish(self):
        if len(self.seen) != 3 * len(FIELDS) * self.geometry.experts:
            raise ValueError("incomplete N16 layer")
        return validate(self.data, self.geometry.shapes, self.geometry.experts)


# Check once at scheme creation, before allocating or loading the banks.
def require_ops(ops):
    signatures = {
        "pack": "(Tensor x) -> (Tensor, Tensor, Tensor, Tensor)",
        "swiglu_pack": "(Tensor gate_up) -> (Tensor, Tensor, Tensor, Tensor)",
        "matmul": "(Tensor low, Tensor high, Tensor activation_scale, Tensor activation_sum, "
        "Tensor codes, Tensor scale, Tensor offset, Tensor weight_sum, Tensor group_ends) -> Tensor",
    }
    for name, signature in signatures.items():
        op = getattr(getattr(ops, name, None), "default", None)
        if op is None:
            raise RuntimeError(f"direct INT4 unavailable: load the 310P adapter providing {name} before model creation")
        # The operands are all tensors. Checking only their count misses swapped fields.
        schema = op._schema
        if schema != torch._C.parse_schema(f"{schema.name}{signature}"):
            raise RuntimeError(f"incompatible direct INT4 schema: {schema}")
        if not op.has_kernel_for_dispatch_key("PrivateUse1"):
            raise RuntimeError(f"direct INT4 has no NPU implementation: {schema.name}")


def pack(op, x):
    return tuple(torch.cat(parts) for parts in zip(*(op(t.contiguous()) for t in x.split(128)), strict=True))


class Direct:
    """Hook boundary. Dispatcher owns validity of sorted routes and cumulative ends."""

    def __init__(self, banks, ops):
        self.banks, self.ops = banks, ops

    @staticmethod
    def supports_fused_activation(a):
        if getattr(a, "value", a) != "silu":
            raise NotImplementedError("SwiGLU only")
        return True

    def apply_gmm1_act_quant(self, m):
        x, g = m.hidden_states, m.group_list
        if (
            getattr(m, "lora_context", None) is not None
            or m.dynamic_scale is not None
            or x.dtype != torch.float16
            or x.ndim != 2
            or x.size(1) != SUPPORTED.hidden
            or g.shape != (SUPPORTED.experts,)
            or g.device != x.device
            or g.dtype not in (torch.int32, torch.int64)
            or m.group_list_type not in (0, 1)
        ):
            raise ValueError("unsupported dispatch")
        ends = g.cumsum(0) if m.group_list_type == 1 else g.long()
        if x.device.type == "cpu" and (ends[0] < 0 or (ends.diff() < 0).any() or ends[-1] != len(x)):
            raise ValueError("bad group endpoints")
        chunks = []
        for start in range(0, len(x), 5120):
            rows = x[start : start + 5120]
            bounds = (ends.int() - start).clamp(0, len(rows)).long()
            up = self.ops.matmul(*pack(self.ops.pack, rows), *self.banks[0], bounds)
            chunks.append((pack(self.ops.swiglu_pack, up), bounds))
        return chunks, None

    def apply_gmm2(self, m, chunks, scale):
        if not chunks:
            return m.hidden_states.new_empty((0, SUPPORTED.hidden))
        return torch.cat([self.ops.matmul(*a, *self.banks[1], bounds) for a, bounds in chunks])
