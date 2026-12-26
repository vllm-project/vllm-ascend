#!/usr/bin/env python3
"""Remote Offload msprof CSV 解析器的纯 Python 测试。"""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

from analyze_remote_offload_msprof import analyze


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "task_time_fixture.csv"
        rows = []
        for iteration in range(4):
            base = iteration * 100.0
            rows.extend([
                {
                    "Op Name": "A5FusedLiManageMtpC8",
                    "Task Start Time(us)": base,
                    "Task Duration(us)": 10,
                },
                {
                    "Op Name": "N/A MEMCPY_ASYNC",
                    "Task Start Time(us)": base + 10.5,
                    "Task Duration(us)": 1,
                },
                {
                    "Op Name": "HcommKvcacheScatterCopy",
                    "Task Start Time(us)": base + 12,
                    "Task Duration(us)": 20,
                },
                {
                    "Op Name": "ScatterIoFromStagingC8",
                    "Task Start Time(us)": base + 34,
                    "Task Duration(us)": 8,
                },
                {
                    "Op Name": "A5SparseTailAttentionMtpC8",
                    "Task Start Time(us)": base + 44,
                    "Task Duration(us)": 36,
                },
            ])
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        host_profile = {
            "li_d2h_sync_host_p50_us": 25.0,
            "cpu_du_host_p50_us": 125.0,
            "metadata_h2d_submit_host_p50_us": 15.0,
        }
        (Path(directory) / "msprof.log").write_text(
            "REMOTE_OFFLOAD_HOST_PROFILE_JSON "
            + json.dumps(host_profile)
            + "\n",
            encoding="utf-8",
        )
        result = analyze(
            Path(directory), "lidu_aicpu_poll_aiv",
            warmup=1, iterations=3, batch=32, misses=100,
        )
        assert result["chain_p50_us"] == 80.0
        assert result["io_p50_us"] == 20.0
        assert result["aiv_scatter_p50_us"] == 8.0
        assert result["sfa_p50_us"] == 36.0
        assert result["request_iops"] == 400000
        assert result["unique_iops"] == 40000000
        assert result["start_p50_us"] == 10.0
        assert result["index_to_io_gap_p50_us"] == 2.0
        assert result["io_to_scatter_gap_p50_us"] == 2.0
        assert result["scatter_to_sfa_gap_p50_us"] == 2.0
        assert result["total_gap_p50_us"] == 6.0
        assert result["bridge_device_task_p50_us"] == 1.0
        assert result["bridge_non_device_gap_p50_us"] == 1.0
        assert result["li_d2h_sync_host_p50_us"] == 25.0
        assert result["cpu_du_host_p50_us"] == 125.0
        assert result["metadata_h2d_submit_host_p50_us"] == 15.0

    # 隐式 DBA 保持一次完整 LI launch，但每轮固定提交两个 16-request
    # Hcomm/AIV scatter。解析器必须按轮两两配对，且不能把第二个 ubatch
    # 错配到下一轮。
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "task_time_implicit_dba.csv"
        rows = []
        for iteration in range(4):
            base = iteration * 100.0
            rows.extend([
                {
                    "Op Name": "LightningIndexer",
                    "Task Start Time(us)": base,
                    "Task Duration(us)": 30,
                },
                {
                    "Op Name": "HcommKvcacheScatterCopy",
                    "Task Start Time(us)": base + 5,
                    "Task Duration(us)": 10,
                },
                {
                    "Op Name": "ScatterIoFromStagingC8",
                    "Task Start Time(us)": base + 16,
                    "Task Duration(us)": 4,
                },
                {
                    "Op Name": "HcommKvcacheScatterCopy",
                    "Task Start Time(us)": base + 21,
                    "Task Duration(us)": 10,
                },
                {
                    "Op Name": "ScatterIoFromStagingC8",
                    "Task Start Time(us)": base + 32,
                    "Task Duration(us)": 4,
                },
                {
                    "Op Name": "A5SparseTailAttentionMtpC8",
                    "Task Start Time(us)": base + 38,
                    "Task Duration(us)": 20,
                },
            ])
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (Path(directory) / "msprof.log").write_text(
            "REMOTE_OFFLOAD_HOST_PROFILE_JSON "
            + json.dumps({
                "cpu_topk_poll_wait_p50_us": 29.0,
                "cpu_du_classify_union_p50_us": 4.0,
                "cpu_du_victim_select_p50_us": 1.0,
                "cpu_du_legacy_metadata_p50_us": 1.0,
                "cpu_du_mapped_output_flush_p50_us": 0.75,
                "cpu_du_union_hcomm_metadata_p50_us": 0.5,
                "cpu_du_state_commit_p50_us": 0.5,
                "cpu_du_state_commit_thread_cpu_p50_us": 0.4,
                "cpu_du_state_commit_descheduled_p50_us": 0.1,
                "cpu_du_state_commit_cpu_ratio_p50_pct": 80.0,
                "cpu_du_ready_publish_p50_us": 6.0,
                "cpu_du_request_p50_us": 7.0,
                "cpu_du_generation_max_p50_us": 9.0,
                "cpu_du_ready_generation_max_p50_us": 8.0,
                "io_group1_minus_group0_ready_p50_us": 3.0,
            })
            + "\nREMOTE_OFFLOAD_AICPU_PROFILE_JSON "
            + json.dumps({
                "aicpu_ready_wait_p50_us": 12.0,
                "aicpu_submit_p50_us": 7.0,
                "aicpu_completion_wait_p50_us": 19.0,
            })
            + "\n",
            encoding="utf-8",
        )
        result = analyze(
            Path(directory), "li_cpu_du_implicit_dba",
            warmup=1, iterations=3, batch=32, misses=100,
        )
        assert result["chain_p50_us"] == 58.0
        assert result["io_p50_us"] == 20.0
        assert result["io_ubatch0_p50_us"] == 10.0
        assert result["io_ubatch1_p50_us"] == 10.0
        assert result["aiv_scatter_p50_us"] == 8.0
        assert result["aiv_scatter_ubatch0_p50_us"] == 4.0
        assert result["aiv_scatter_ubatch1_p50_us"] == 4.0
        assert result["li_io_overlap_p50_us"] == 19.0
        assert result["li_scatter_overlap_p50_us"] == 4.0
        assert result["ubatch_handoff_gap_p50_us"] == 1.0
        assert result["ubatch1_io_to_scatter_gap_p50_us"] == 1.0
        assert result["scatter_to_sfa_gap_p50_us"] == 2.0
        assert result["total_gap_p50_us"] == 5.0
        assert result["cpu_topk_poll_wait_p50_us"] == 29.0
        assert result["cpu_du_classify_union_p50_us"] == 4.0
        assert result["cpu_du_victim_select_p50_us"] == 1.0
        assert result["cpu_du_mapped_output_flush_p50_us"] == 0.75
        assert result["cpu_du_state_commit_p50_us"] == 0.5
        assert result["cpu_du_state_commit_thread_cpu_p50_us"] == 0.4
        assert result["cpu_du_state_commit_descheduled_p50_us"] == 0.1
        assert result["cpu_du_state_commit_cpu_ratio_p50_pct"] == 80.0
        assert result["cpu_du_ready_publish_p50_us"] == 6.0
        assert result["cpu_du_request_p50_us"] == 7.0
        assert result["cpu_du_generation_max_p50_us"] == 9.0
        assert result["cpu_du_ready_generation_max_p50_us"] == 8.0
        assert result["io_group1_minus_group0_ready_p50_us"] == 3.0
        assert result["aicpu_ready_wait_p50_us"] == 12.0
        assert result["aicpu_submit_p50_us"] == 7.0
        assert result["aicpu_completion_wait_p50_us"] == 19.0

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "task_time_graphex.csv"
        rows = []
        for step in range(3):
            base = step * 2000.0
            for layer_base in (base, base + 844.0):
                rows.extend([
                    {"Op Name": "LightningIndexer", "Task Start Time(us)": layer_base, "Task Duration(us)": 20},
                    {"Op Name": "A5SparseTailAttentionMtpC8", "Task Start Time(us)": layer_base + 22, "Task Duration(us)": 20},
                    {"Op Name": "A5AivDelay", "Task Start Time(us)": layer_base + 43, "Task Duration(us)": 800},
                ])
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        result = analyze(
            path, "no_offload", warmup=1, iterations=2,
            batch=32, misses=100, layers=2, li_calls_per_layer=1,
        )
        assert result["chain_p50_us"] == 1687.0
        assert result["start_p50_us"] == 40.0
        assert result["sfa_p50_us"] == 40.0
        assert result["moe_p50_us"] == 1600.0

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "task_time_graphex_remote.csv"
        rows = []
        for step in range(3):
            base = step * 2000.0
            for layer_base in (base, base + 864.0):
                rows.extend([
                    {"Op Name": "A5QuantLightningIndexerSorted", "Task Start Time(us)": layer_base, "Task Duration(us)": 15, "Stream ID": "7"},
                    {"Op Name": "HcommKvcacheScatterCopy", "Task Start Time(us)": layer_base + 10, "Task Duration(us)": 10, "Stream ID": "11"},
                    {"Op Name": "A5QuantLightningIndexerSorted", "Task Start Time(us)": layer_base + 15, "Task Duration(us)": 15, "Stream ID": "7"},
                    {"Op Name": "HcommKvcacheScatterCopy", "Task Start Time(us)": layer_base + 26, "Task Duration(us)": 10, "Stream ID": "11"},
                    {"Op Name": "ScatterIoFromStagingC8", "Task Start Time(us)": layer_base + 31, "Task Duration(us)": 4, "Stream ID": "7"},
                    {"Op Name": "ScatterIoFromStagingC8", "Task Start Time(us)": layer_base + 37, "Task Duration(us)": 4, "Stream ID": "7"},
                    {"Op Name": "A5SparseTailAttentionMtpC8", "Task Start Time(us)": layer_base + 42, "Task Duration(us)": 20, "Stream ID": "7"},
                    {"Op Name": "A5AivDelay", "Task Start Time(us)": layer_base + 63, "Task Duration(us)": 800, "Stream ID": "7"},
                ])
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        result = analyze(
            path, "li_cpu_du_implicit_dba", warmup=1, iterations=2,
            batch=32, misses=100, layers=2, li_calls_per_layer=2,
        )
        assert result["chain_p50_us"] == 1727.0
        assert result["io_p50_us"] == 40.0
        assert result["io_ubatch0_p50_us"] == 20.0
        assert result["io_ubatch1_p50_us"] == 20.0
        assert result["aiv_scatter_p50_us"] == 16.0
        assert result["sfa_p50_us"] == 40.0
        assert result["moe_p50_us"] == 1600.0
        assert result["io_compute_distinct_stream_rate"] == 1.0
        assert result["hcomm0_li1_overlap_p50_us"] == 5.0
        assert result["hcomm1_scatter0_overlap_p50_us"] == 4.0
        assert result["li1_before_scatter0_rate"] == 1.0
        assert result["schedule_gate"] == "pass"
        assert len(result["first_measured_timeline"]) == 14

    # 样例来自实际 msprof task-time 导出：下划线列名且直接以 CSV 路径作为输入。
    sample = ROOT / "task_time_20260831162142.csv"
    result = analyze(
        sample, "lidu_aicpu_poll_aiv",
        warmup=10, iterations=20, batch=32, misses=100,
    )
    assert result["samples"] == 20
    assert result["observed_start_calls"] == 30
    assert result["observed_sfa_calls"] == 30
    assert result["io_p50_us"] > 0.0
    assert result["aiv_scatter_p50_us"] > 0.0
    assert result["sfa_p50_us"] > 0.0
    print("REMOTE_OFFLOAD_MSPROF_PARSER_TEST passed=1", flush=True)


if __name__ == "__main__":
    main()
