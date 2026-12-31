# SPDX-License-Identifier: Apache-2.0
"""Resolve the path-only SSD interface before engine/worker construction."""

from pathlib import Path

from vllm.logger import logger

from vllm_ascend.model_loader.engram_ssd_artifact import prepare_artifact
from vllm_ascend.model_loader.engram_ssd_budget import DEFAULT_SHARED_HOST_BYTES, shared_bank_rows, shared_cache_layout
from vllm_ascend.model_loader.engram_ssd_calibration import IO_FIELDS, reader_io, resolve_io


def validate_deployment(vc, engram):
    parallel, model = vc.parallel_config, vc.model_config
    if parallel.pipeline_parallel_size != 1 or parallel.use_ubatching or model.enable_sleep_mode:
        raise ValueError("Engram SSD requires PP=1 without microbatching or sleep mode")
    if getattr(parallel, "enable_eplb", False) or getattr(parallel, "enable_elastic_ep", False):
        raise ValueError("Engram SSD does not support EPLB or elastic EP")
    if (
        getattr(parallel, "nnodes", 1) != 1
        or getattr(parallel, "data_parallel_size_local", parallel.data_parallel_size) != parallel.data_parallel_size
    ):
        raise ValueError("Engram SSD requires all DP and PCP workers on the same node")
    if not engram or not engram.cpu_offload or engram.embedding_across_dp or engram.use_thp or engram.disk_offload:
        raise ValueError("Engram SSD requires CPU offload without embedding_across_dp, use_thp or disk_offload")
    hf = model.hf_text_config
    layers, rows = list(hf.engram_layer_ids), list(hf.engram_num_embeddings)
    if len(layers) != 2 or len(set(layers)) != 2 or len(rows) != 2 or hf.engram_head_dim != 256:
        raise ValueError("Unsupported Engram model table layout")
    columns = (hf.engram_max_ngram_size - 1) * hf.engram_n_heads
    if columns <= 0 or columns % parallel.tensor_parallel_size:
        raise ValueError("Engram SSD hash columns must divide evenly across TP ranks")
    return layers, rows, columns


def prepare_ssd_config(vllm_config) -> None:
    """Resolve a path request once, then publish its worker configuration atomically."""
    additional = vllm_config.additional_config or {}
    raw = additional.get("engram_ssd")
    if not isinstance(raw, dict) or "path" not in raw:
        return
    if additional.get("shared_engram") is not None:
        raise ValueError("engram_ssd is incompatible with shared_engram")
    options = dict(raw)
    path = options.pop("path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("engram_ssd.path must be a nonempty SSD directory")
    if options.get("enabled", True) is not True:
        raise ValueError("engram_ssd.path enables SSD offload; remove path to disable it")
    if options.keys() & {
        "manifest",
        "artifact_version",
        "table_paths",
        "total_host_budget_bytes",
        "cache_payload_bytes",
    }:
        raise ValueError("Use engram_ssd.path with host_memory_bytes, or the explicit artifact/per-TP fields, not both")
    model = vllm_config.model_config
    parallel = vllm_config.parallel_config
    if model.architecture != "DeepseekV41ForCausalLM":
        raise ValueError("Automatic Engram SSD preparation currently supports DeepseekV41ForCausalLM")
    if parallel.tensor_parallel_size not in (1, 2, 4, 8) or parallel.decode_context_parallel_size != 1:
        raise ValueError("Automatic Engram SSD preparation requires TP=1/2/4/8 and DCP=1")
    load = vllm_config.load_config
    if load.load_format not in ("auto", "safetensors", "ascend_engram_ssd"):
        raise ValueError("engram_ssd.path conflicts with the explicitly selected model loader")
    # Lazy imports: config imports platform code during normal initialization.
    from vllm.config import EngramConfig

    from vllm_ascend.ascend_config import EngramSSDSettings

    engram = vllm_config.engram_config
    if engram is None:
        engram = EngramConfig(cpu_offload=True)
    layer_ids, rows, hash_columns = validate_deployment(vllm_config, engram)
    budget = options.pop("host_memory_bytes", DEFAULT_SHARED_HOST_BYTES)
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("host_memory_bytes must be a positive integer (whole-service DDR bytes)")
    groups = parallel.tensor_parallel_size
    peers = parallel.data_parallel_size * parallel.prefill_context_parallel_size
    options.update(enabled=True, total_host_budget_bytes=budget // groups)
    cfg = EngramSSDSettings(**(options | reader_io(options)))
    cfg.io_cpus_for_rank(0, groups)
    query, prefetch = shared_bank_rows(vllm_config, hash_columns, cfg.prefill_lookahead)
    try:
        meminfo = Path("/proc/meminfo").read_text()
    except OSError:
        meminfo = ""
    available = next(
        (int(line.split()[1]) * 1024 for line in meminfo.splitlines() if line.startswith("MemAvailable:")), None
    )

    def layout_for(row_bytes, io=None):
        layout = shared_cache_layout(
            cfg, row_bytes, participants=peers, rank_query_rows=query, prefetch_query_rows=prefetch, io=io
        )
        if available is not None and groups * layout.peak_bytes > available:
            raise ValueError("Insufficient host DDR for the shared Engram SSD layout")
        return layout

    layout_for(264)  # Reject impossible budgets before packing a large checkpoint.
    artifact = prepare_artifact(model.model, path, dict(zip(layer_ids, rows)))
    manual = {key: getattr(cfg, key) for key in options.keys() & IO_FIELDS}
    settings, layout = resolve_io(vllm_config, path, artifact, manual, hash_columns, layout_for)
    covered_rows = sum(min(size, layout.regular_slots // len(rows)) for size in rows)
    logger.info(
        "Engram SSD shared_wait_all: node budget=%d, estimated=%d bytes; TP groups=%d, per-group layout=%s; "
        "resident rows cover up to %.2f%% of tables; threads/disk=%d QD=%d AIO events=%d force_full_read=%s table=%s",
        budget,
        groups * layout.peak_bytes,
        groups,
        layout,
        100 * covered_rows / sum(rows),
        settings["threads_per_disk"],
        settings["queue_depth"],
        settings["io_setup_events"],
        cfg.force_full_read,
        artifact["table_paths"][0],
    )
    options.pop("cache_mode", None)
    # Publish config only after successful preparation, leaving failures retryable.
    vllm_config.additional_config = dict(additional, engram_ssd=options | settings | artifact)
    load.load_format = "ascend_engram_ssd"
    engram.dp_shared_memory = False
    vllm_config.engram_config = engram
