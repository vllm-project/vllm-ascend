# SPDX-License-Identifier: Apache-2.0
"""Source-level regression check for heterogeneous KV conversion ordering."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
KV_TRANSFER = ROOT / "vllm_ascend" / "distributed" / "kv_transfer"
KV_P2P = KV_TRANSFER / "kv_p2p"
PD_HETEROGENEOUS = KV_TRANSFER / "pd_heterogeneous"
CONVERTER = PD_HETEROGENEOUS / "strategies" / "deepseek_v4_executor.py"
V2_CONNECTOR = KV_P2P / "mooncake" / "connector.py"
PULL_WORKER = KV_P2P / "mooncake" / "pull_worker.py"
BASE_WORKER = KV_P2P / "mooncake" / "base_worker.py"
HYBRID_CONNECTOR = KV_P2P / "mooncake_hybrid_connector.py"


def test_heterogeneous_conversion_waits_before_acknowledging_receive() -> None:
    source = CONVERTER.read_text(encoding="utf-8")
    function = source[source.index("def _transfer_deepseek_v4_groups_locked") :]

    # Both fused conversion paths must finish before their shared staging
    # buffers can be overwritten by the next Mooncake DMA.
    assert function.count("torch.npu.current_stream().synchronize()") == 2
    indexer_op = function.index("torch.ops._C_ascend.indexer_compress_epilog_v2(")
    indexer_sync = function.index("torch.npu.current_stream().synchronize()", indexer_op)
    indexer_continue = function.index("continue", indexer_op)
    assert indexer_op < indexer_sync < indexer_continue
    kv_op = function.index("torch.ops.cann_ops_transformer.kv_compress_epilog(")
    kv_sync = function.index("torch.npu.current_stream().synchronize()", kv_op)
    assert kv_op < kv_sync


def test_heterogeneous_conversion_preserves_remote_physical_page_ids() -> None:
    source = CONVERTER.read_text(encoding="utf-8")
    function = source[source.index("def _transfer_deepseek_v4_groups_locked") :]
    mapper = source[source.index("def iter_block_token_spans") : source.index("@dataclass")]

    # Group sizes align token spans; block IDs are already physical pages.
    # Page 71 must not be renumbered to floor(71 * 32 / 128) == 17.
    assert "remote_block_ids[remote_index]" in mapper
    assert "local_block_ids[local_index]" in mapper
    assert "remote_base + span[0] * remote_strides[region_index]" in function


def test_temporary_pd_diagnostics_are_removed() -> None:
    sources = (
        CONVERTER,
        V2_CONNECTOR,
        PULL_WORKER,
        BASE_WORKER,
        HYBRID_CONNECTOR,
        ROOT / "vllm_ascend" / "worker" / "v2" / "model_runner.py",
    )
    for path in sources:
        source = path.read_text(encoding="utf-8")
        for marker in ("[lt_core]", "[kv_trace]", "[ghost_", "[a2_kv]", "/tmp/ghost_dbg", "/tmp/a2_kv_scan_en"):
            assert marker not in source, (path, marker)
        assert "Remote KV metadata engine=" not in source


def test_heterogeneous_diagnostics_and_file_gated_clamp_are_removed() -> None:
    source = CONVERTER.read_text(encoding="utf-8")
    assert "/tmp/kv_clamp_en" not in source
    assert "canonical.clamp_" not in source

    policy = (KV_P2P / "mooncake" / "heterogeneous_adapter.py").read_text(encoding="utf-8")
    assert "Registered heterogeneous KV staging buffer" not in policy


def test_v2_owns_worker_registration_and_pull_execution() -> None:
    connector = V2_CONNECTOR.read_text(encoding="utf-8")
    worker = BASE_WORKER.read_text(encoding="utf-8")
    pull = PULL_WORKER.read_text(encoding="utf-8")
    assert "class MooncakeConnectorV2" in connector
    assert "self.transfer_policy.register(" in worker
    assert "TransferPlanExecutor.execute(" in pull
    assert not (KV_P2P / "mooncake_pd_heterogeneous_connector.py").exists()


def test_shared_layout_contract_has_no_model_specific_inference() -> None:
    layout = (PD_HETEROGENEOUS / "layout_compatibility.py").read_text(encoding="utf-8")
    for marker in ("deepseek", "glm5_next", "n_routed_experts", "compress_ratios"):
        assert marker not in layout, marker
    assert "class CacheLayoutRegistry" in layout


def test_hybrid_connector_contains_no_pd_heterogeneous_logic() -> None:
    source = HYBRID_CONNECTOR.read_text(encoding="utf-8")
    for marker in (
        "heterogeneous",
        "layout_kind",
        "KVCacheTensorLayout",
        "resolve_metadata_route",
        "build_layout_kind",
        "GET_META_REPLY_MSG",
        "Heterogeneous",
    ):
        assert marker not in source, marker
