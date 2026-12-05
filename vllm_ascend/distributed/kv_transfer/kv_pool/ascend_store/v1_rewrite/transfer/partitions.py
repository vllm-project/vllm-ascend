# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import json
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict
from functools import cache
from typing import Any, NamedTuple

import torch.distributed as dist
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_pcp_group, get_pp_group, get_tp_group
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheSpec, MambaSpec

from vllm_ascend.ascend_config import KVPPConfig

from ..backend import object_key_template
from ..backend.memcache import memcache_layer_key_template
from ..backend.mooncake import mooncake_layer_key_template


class Partition(NamedTuple):
    head_rank: int
    pp_rank: int
    pcp_rank: int
    dcp_rank: int
    pcp_size: int = 1
    dcp_size: int = 1


KeyParts = tuple[str, str]
LocalSlice = tuple[KeyParts, int, bool]


def iter_group_partitions(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    config: dict[str, Any],
    layer_index: Callable[[str], int] = extract_layer_index,
) -> Iterator[tuple[int, dict[str, KVCacheSpec], tuple[KeyParts, ...], list[LocalSlice]]]:
    parallel = vllm_config.parallel_config
    tp = get_tp_group().rank_in_group
    pcp = get_pcp_group().rank_in_group
    groups = kv_cache_config.kv_cache_groups
    tp_size = parallel.tensor_parallel_size
    peer_tp = config["peer_tp"]
    model = vllm_config.model_config
    heads = 1 if model.use_mla else model.get_total_num_kv_heads()
    effective_tp = max(peer_tp, tp_size)
    shards = min(heads, effective_tp)
    kvpp_size = KVPPConfig.from_vllm_config(vllm_config).size
    stages, resident, pp_rank = _pipeline_stages(
        vllm_config, kv_cache_config, max(1, shards // tp_size), kvpp_size, pcp * tp_size + tp
    )
    prefill_ends = config.get("prefill_pp_ends", ())
    if prefill_ends:
        stage, owners = stages[0]
        stages = [({}, owners) for _ in prefill_ends]
        for gid, names in stage.items():
            for name, signature in names.items():
                stage_id = min(bisect_right(prefill_ends, layer_index(name)), len(prefill_ends) - 1)
                stages[stage_id][0].setdefault(gid, {})[name] = signature
    key_template = _worker_keys(vllm_config, kv_cache_config, config, [s for s, _ in stages], shards, kvpp_size)
    rank = pcp, tp
    pcp_size = parallel.prefill_context_parallel_size
    dcp_size = parallel.decode_context_parallel_size
    coordinates = _context_ranks(tp_size, pcp_size, dcp_size)
    replicas = tp_size // min(tp_size, heads)
    split_heads = peer_tp != tp_size and heads >= effective_tp
    slices = effective_tp // tp_size if split_heads else 1
    used_keys: set[KeyParts] = set()
    for gid in kv_cache_config.prefix_cacheable_group_ids:
        group = groups[gid]
        mamba = tuple(spec for spec in group.distinct_specs if isinstance(spec, MambaSpec))
        pcp_shards = pcp_size if any(not spec.tp_replicated for spec in mamba) else 1
        dcp_shards = dcp_size if group.dcp_sharded else 1
        writers: dict[Partition, tuple[int, int]] = {}
        local_indices: dict[Partition, int] = {}
        for stage_id, (stage_groups, stage_owners) in enumerate(stages):
            if gid not in stage_groups:
                continue
            for (pcp_rank, tp_rank), dcp_rank in coordinates.items():
                if kvpp_size > 1:
                    head = pcp_rank * tp_size + tp_rank
                    if head not in stage_owners.get(gid, ()):
                        continue
                else:
                    head = tp_rank if mamba or split_heads else tp_rank // replicas
                for index in range(slices):
                    part = Partition(
                        head * slices + index,
                        stage_id,
                        pcp_rank % pcp_shards,
                        dcp_rank % dcp_shards,
                        pcp_shards,
                        dcp_shards,
                    )
                    writers.setdefault(part, (pcp_rank, tp_rank))
                    if (stage_id == pp_rank or prefill_ends) and (pcp_rank, tp_rank) == rank:
                        local_indices[part] = index
        keys = []
        stage_slices: dict[int, list[LocalSlice]] = {}
        for part, writer in sorted(writers.items()):
            key = key_template(gid, part)
            if key in used_keys:
                raise ValueError(f"Cache group {gid} shares a backend key with another partition")
            used_keys.add(key)
            keys.append(key)
            if part in local_indices:
                stage_slices.setdefault(part.pp_rank, []).append((key, local_indices[part], writer == rank))
        specs = group.kv_cache_specs
        if resident is not None:
            specs = {name: spec for name, spec in specs.items() if name in resident}
        lookup_keys = tuple(keys)
        if prefill_ends:
            for stage_id, local in stage_slices.items():
                yield gid, {name: specs[name] for name in stages[stage_id][0][gid]}, lookup_keys, local
        else:
            yield gid, specs, lookup_keys, stage_slices.get(pp_rank, [])


def _pipeline_stages(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, slices: int, kvpp_size: int, rank: int):
    pp = get_pp_group()
    groups = kv_cache_config.kv_cache_groups
    signature = cache(_spec_signature)
    stage = {
        gid: {name: signature(spec, slices) for name, spec in groups[gid].kv_cache_specs.items()}
        for gid in kv_cache_config.prefix_cacheable_group_ids
        if groups[gid].kv_cache_specs
    }
    resident = None
    owners: dict[int, tuple[int, ...]] = {}
    if kvpp_size > 1:
        names = (name for group in groups for name in group.kv_cache_specs)
        resident, owners = _kvpp_layers(vllm_config, kv_cache_config, names, rank)
    stages = [(stage, owners)] * pp.world_size
    if pp.world_size > 1:
        dist.all_gather_object(stages, (stage, owners), group=pp.cpu_group)
    return stages, resident, pp.rank_in_group


def _worker_keys(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    config: dict[str, Any],
    stages: list[dict[int, dict[str, str]]],
    shards: int,
    kvpp_size: int,
) -> Callable[[int, Partition], KeyParts]:
    model = vllm_config.model_config
    parallel = vllm_config.parallel_config
    groups = kv_cache_config.kv_cache_groups
    spec = vllm_config.speculative_config
    draft = spec.draft_model_config if spec else None
    identity = (
        model.model,
        model.revision,
        model.hf_config.to_json_string(use_diff=False),
        model.dtype,
        model.quantization,
        vllm_config.cache_config.cache_dtype,
        (draft.model, draft.revision, draft.hf_config.to_json_string(use_diff=False)) if draft else None,
        kv_cache_config.kv_cache_layout,
        kvpp_size,
        shards,
        parallel.prefill_context_parallel_size,
        parallel.decode_context_parallel_size,
        parallel.cp_kv_cache_interleave_size,
        stages,
    )
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
    namespace = f"ascendstore_rw1_{digest}"

    def template(gid: int, part: Partition) -> tuple[str, str]:
        group = groups[gid]
        if not config["use_layerwise"]:
            return object_key_template(
                gid,
                part.head_rank * part.pcp_size + part.pcp_rank,
                model=namespace,
                dcp_rank=part.dcp_rank,
                pp_rank=part.pp_rank,
                cache_role=group.role,
                cache_family="kv",
            )
        stage = part.pp_rank if len(stages) > 1 else None
        pcp = (part.pcp_size, part.pcp_rank) if part.pcp_size > 1 else None
        dcp = (part.dcp_size, part.dcp_rank) if part.dcp_size > 1 else None
        if config["backend"] == "memcache":
            return memcache_layer_key_template(
                gid,
                part.head_rank,
                model=namespace,
                num_groups=len(groups),
                pp_rank=stage,
                pcp_shard=pcp,
                dcp_shard=dcp,
            )
        hybrid = ("v1", group.block_size) if len(groups) > 1 else None
        return mooncake_layer_key_template(
            gid,
            part.head_rank,
            model=namespace,
            namespace="layerwise",
            hybrid_layout=hybrid,
            pp_rank=stage,
            pcp_shard=pcp,
            dcp_shard=dcp,
        )

    return template


def _spec_signature(spec: KVCacheSpec, slices: int) -> str:
    fields = asdict(spec)
    fields.pop("block_stride_alignment", None)
    fields.pop("page_size_padded", None)
    if isinstance(spec, AttentionSpec):
        fields["num_kv_heads"] //= slices
        if spec.num_head_slots is not None:
            fields["num_head_slots"] //= slices
    data = json.dumps((type(spec).__qualname__, fields), default=str, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def _kvpp_layers(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, layer_names: Iterable[str], rank: int):
    """Return this rank's resident layers and the KVPP owners of each local group."""
    from vllm_ascend.core.kv_cache_placement import map_kvpp_layers_to_owners

    parallel = vllm_config.parallel_config
    all_ranks = range(parallel.tensor_parallel_size * parallel.prefill_context_parallel_size)
    names = frozenset(layer_names)
    layer_owners = map_kvpp_layers_to_owners(vllm_config, names)
    resident = {name for name in names if layer_owners.get(name, rank) == rank}
    group_owners = {}
    for group_id in kv_cache_config.prefix_cacheable_group_ids:
        group = kv_cache_config.kv_cache_groups[group_id]
        owners = set()
        for name in names.intersection(group.layer_names):
            if name in layer_owners:
                owners.add(layer_owners[name])
            else:
                # Draft cache layers remain resident on every KVPP worker.
                owners.update(all_ranks)
        if owners:
            group_owners[group_id] = tuple(sorted(owners))
    return frozenset(resident), group_owners


def _context_ranks(tp_size: int, pcp_size: int, dcp_size: int) -> dict[tuple[int, int], int]:
    # vLLM forms DCP groups in TP-major order and sorts each group by process rank.
    ranks = [(pcp, tp) for tp in range(tp_size) for pcp in range(pcp_size)]
    return {
        rank: index
        for start in range(0, len(ranks), dcp_size)
        for index, rank in enumerate(sorted(ranks[start : start + dcp_size]))
    }
