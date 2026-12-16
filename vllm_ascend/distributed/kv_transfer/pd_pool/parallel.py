# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Producer parallel layout carried by each pool PD handoff."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PoolPDParallelConfig:
    """Process topology, not a cache group's effective sequence sharding.

    A worker must still resolve each concrete spec before planning transfers.
    In particular, PCP replicas and DCP sequence shards are not independent
    axes whose sizes can be multiplied to determine the number of objects.
    """

    tp_size: int = 1
    pcp_size: int = 1
    dcp_size: int = 1
    interleave_size: int = 1
    version: int = 1

    def __post_init__(self):
        if self.version != 1 or type(self.version) is not int:
            raise ValueError("Unsupported pool PD parallel layout version")
        for name in ("tp_size", "pcp_size", "dcp_size", "interleave_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Pool PD parallel layout {name} must be a positive integer")
        if self.pcp_size == 1:
            valid = self.tp_size % self.dcp_size == 0
        else:
            valid = self.dcp_size in (1, self.pcp_size, self.tp_size * self.pcp_size)
        if not valid:
            raise ValueError("Invalid pool PD parallel layout: DCP must follow the TP/PCP group topology")

    @classmethod
    def from_parallel_config(cls, config):
        return cls(
            tp_size=config.tensor_parallel_size,
            pcp_size=config.prefill_context_parallel_size,
            dcp_size=config.decode_context_parallel_size,
            interleave_size=config.cp_kv_cache_interleave_size,
        )

    @classmethod
    def from_wire(cls, value):
        if not isinstance(value, dict) or set(value) != {
            "version",
            "tp_size",
            "pcp_size",
            "dcp_size",
            "interleave_size",
        }:
            raise ValueError("Pool PD parallel layout requires version, TP, PCP, DCP and interleave")
        return cls(**value)

    def to_wire(self):
        return asdict(self)

    def validate_receive(self, params, *, allow_producer_pcp=False):
        """Return an immutable source snapshot without changing local topology."""
        if "pool_pd_parallel" not in params:
            if self.pcp_size != 1 or self.dcp_size != 1 or "pool_pd_pcp_schema" in params:
                raise ValueError("Pool PD CP receive requires producer parallel layout metadata")
            return None
        source = self.from_wire(params["pool_pd_parallel"])
        store_tp = params.get("pool_pd_store_tp")
        if (
            type(store_tp) is not int
            or store_tp < max(source.tp_size, self.tp_size)
            or store_tp % source.tp_size
            or store_tp % self.tp_size
        ):
            raise ValueError("Pool PD Store TP must be a positive multiple of producer and consumer TP")
        if source.dcp_size != 1 or self.dcp_size != 1:
            raise ValueError("Pool PD PCP/DCP object mapping is not implemented yet")
        if self.pcp_size > 1 and not allow_producer_pcp:
            raise ValueError("Pool PD consumer PCP requires a registered compatible cache format")
        if source.pcp_size > 1:
            if not allow_producer_pcp:
                raise ValueError("Pool PD PCP/DCP object mapping is not implemented for this cache format")
            if store_tp != source.tp_size:
                raise ValueError("Pool PD PCP Store TP must equal producer TP")
        return source
