# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.distributed.eplb.placement import (
    PlacementExporter,
    _build_stitched_snapshot,
    apply_static_rows_to_model,
    read_static_placement_snapshot,
    slice_static_role_rows,
    validate_placement_snapshot,
    verify_static_draft_bound,
    write_placement_snapshot,
)


def _snapshot(with_draft: bool = False) -> dict:
    data: dict = {
        "version": 1,
        "ep_size": 2,
        "target": {
            "num_logical_experts": 4,
            "num_redundant_experts": 2,
            "physical_to_logical_map": [[0, 1, 2, 0, 1, 3]],
        },
    }
    if with_draft:
        data["draft"] = {
            "num_logical_experts": 2,
            "num_redundant_experts": 0,
            "physical_to_logical_map": [[1, 0]],
        }
    return data


def test_snapshot_write_target_and_optional_draft(tmp_path: Path):
    for with_draft in (False, True):
        path = tmp_path / f"placement_{int(with_draft)}.json"
        expected = _snapshot(with_draft=with_draft)
        write_placement_snapshot(path, expected)
        assert json.loads(path.read_text(encoding="utf-8")) == expected


@pytest.mark.parametrize(
    ("mutator", "pattern"),
    [
        (lambda s: s.update(version=2), "version"),
        (lambda s: s.update(version=True), "version"),
        (lambda s: s.update(extra=1), "must contain"),
        (lambda s: s["target"].update(model="unexpected"), "must contain exactly"),
        (lambda s: s["target"].update(physical_to_logical_map=[[0, 1, 2, 0, 1, 2]]), "cover every"),
        (lambda s: s["target"].update(physical_to_logical_map=[[0, 0, 1, 2, 3, 1]]), "duplicate logical experts"),
        (lambda s: s["target"].update(physical_to_logical_map=[[False, 1, 2, 0, 1, 3]]), "invalid logical expert"),
        (lambda s: s["target"].update(physical_to_logical_map=[[0, 1, 2, 3]]), "slot count"),
    ],
)
def test_validate_placement_snapshot_rejects_invalid_data(mutator, pattern: str):
    data = _snapshot()
    mutator(data)
    with pytest.raises(ValueError, match=pattern):
        validate_placement_snapshot(data)


def test_atomic_write_preserves_previous_snapshot_on_failure(tmp_path: Path):
    path = tmp_path / "placement.json"
    previous = _snapshot(with_draft=False)
    write_placement_snapshot(path, previous)
    with (
        patch("vllm_ascend.distributed.eplb.placement.os.replace", side_effect=OSError("replace failed")),
        pytest.raises(OSError, match="replace failed"),
    ):
        write_placement_snapshot(path, _snapshot(with_draft=True))
    assert json.loads(path.read_text(encoding="utf-8")) == previous
    assert list(tmp_path.iterdir()) == [path]


def test_pp_listener_survives_probes_write_errors_and_ipv6(tmp_path: Path):
    hosts = ["127.0.0.1"]
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.bind(("::1", 0))
        hosts.append("::1")
    except OSError:
        pass

    for idx, host in enumerate(hosts):
        out = tmp_path / f"pp_{idx}.json"
        writer = PlacementExporter(ep_size=1, pp_rank=0, pp_size=2, is_stage_leader=True, path=str(out))
        sender = PlacementExporter(ep_size=1, pp_rank=1, pp_size=2, is_stage_leader=True, path=str(out))
        entry = {"num_logical_experts": 2, "num_redundant_experts": 0, "physical_to_logical_map": [[0, 1]]}
        updated = {"num_logical_experts": 2, "num_redundant_experts": 0, "physical_to_logical_map": [[1, 0]]}
        try:
            endpoint = writer.start_pp_listener(host)
            gathered: list[dict] = [
                {"pp_rank": 0, "target": None, "draft": None, "endpoint": endpoint},
                {"pp_rank": 1, "target": entry, "draft": None, "endpoint": None},
            ]
            writer.configure_pp_stages(gathered, same_node_as_writer=True)
            sender.configure_pp_stages(gathered, same_node_as_writer=True)

            # Empty probe + invalid auth payload must not kill the accept loop.
            with socket.create_connection((host, endpoint[1]), timeout=2.0):
                pass
            with socket.create_connection((host, endpoint[1]), timeout=2.0) as bad:
                bad.sendall(b"\x00\x00\x00\x02" + b"x" * 32 + b"{}")
                assert bad.recv(1) == b"\x00"

            assert sender.publish_evaluation(
                target_stats=(1.6, 1), target_entry=entry, draft_stats=None, draft_entry=None
            )
            assert not out.exists()

            sender.mark_committed("target")
            with patch("vllm_ascend.distributed.eplb.placement.write_placement_snapshot", side_effect=OSError("disk")):
                assert not sender.publish_evaluation(
                    target_stats=(1.1, 1), target_entry=updated, draft_stats=None, draft_entry=None
                )
            assert sender.has_unexported_commit
            assert writer.min_peak_to_mean_ratio == pytest.approx(1.6)

            assert sender.publish_evaluation(
                target_stats=(1.2, 1), target_entry=updated, draft_stats=None, draft_entry=None
            )
            assert not sender.has_unexported_commit
            assert json.loads(out.read_text(encoding="utf-8"))["target"]["physical_to_logical_map"] == [[1, 0]]
        finally:
            sender.close()
            writer.close()


def test_asymmetric_role_stats_preserve_pending_commits(tmp_path: Path):
    target_init = {"num_logical_experts": 2, "num_redundant_experts": 0, "physical_to_logical_map": [[0, 1]]}
    target_next = {"num_logical_experts": 2, "num_redundant_experts": 0, "physical_to_logical_map": [[1, 0]]}
    draft_init = {"num_logical_experts": 2, "num_redundant_experts": 0, "physical_to_logical_map": [[0, 1]]}
    draft_next = {"num_logical_experts": 2, "num_redundant_experts": 0, "physical_to_logical_map": [[1, 0]]}

    # 1. Draft commit reported during a prefill-only window (draft_stats=None) is retained for the next decode window.
    out_draft = tmp_path / "draft_retained.json"
    exporter = PlacementExporter(ep_size=1, pp_rank=0, pp_size=1, is_stage_leader=True, path=str(out_draft))
    assert exporter.publish_evaluation(
        target_stats=(1.8, 1), target_entry=target_init, draft_stats=(1.6, 1), draft_entry=draft_init
    )
    exporter.mark_committed("target")
    exporter.mark_committed("draft")
    assert exporter.publish_evaluation(
        target_stats=(1.2, 1), target_entry=target_next, draft_stats=None, draft_entry=draft_next
    )
    saved = json.loads(out_draft.read_text(encoding="utf-8"))
    assert saved["target"]["physical_to_logical_map"] == [[1, 0]]
    assert saved["draft"]["physical_to_logical_map"] == [[0, 1]]

    assert exporter.publish_evaluation(
        target_stats=(1.3, 1), target_entry=target_next, draft_stats=(1.1, 1), draft_entry=draft_next
    )
    saved = json.loads(out_draft.read_text(encoding="utf-8"))
    assert saved["draft"]["physical_to_logical_map"] == [[1, 0]]

    # 2. Target commit reported when target_stats=None is retained until target_stats is observed.
    out_target = tmp_path / "target_retained.json"
    exporter2 = PlacementExporter(ep_size=1, pp_rank=0, pp_size=1, is_stage_leader=True, path=str(out_target))
    assert exporter2.publish_evaluation(
        target_stats=(1.8, 1), target_entry=target_init, draft_stats=(1.6, 1), draft_entry=draft_init
    )
    exporter2.mark_committed("target")
    exporter2.mark_committed("draft")
    assert exporter2.publish_evaluation(
        target_stats=None, target_entry=target_next, draft_stats=(1.1, 1), draft_entry=draft_next
    )
    assert not out_target.exists()

    assert exporter2.publish_evaluation(
        target_stats=(1.2, 1), target_entry=target_next, draft_stats=(1.2, 1), draft_entry=draft_next
    )
    saved2 = json.loads(out_target.read_text(encoding="utf-8"))
    assert saved2["target"]["physical_to_logical_map"] == [[1, 0]]
    assert saved2["draft"]["physical_to_logical_map"] == [[1, 0]]


def _fake_group(rank: int = 0, size: int = 1) -> SimpleNamespace:
    return SimpleNamespace(rank=lambda: rank, size=lambda: size)


def test_verify_static_draft_bound_gates_unregistered_draft():
    snapshot = _snapshot(with_draft=True)
    plain = _snapshot(with_draft=False)
    ep = _fake_group(0, 1)

    # A snapshot without 'draft' never consults the registration state.
    verify_static_draft_bound(plain, False, ep)
    # A registered draft model satisfies the bound without any gather.
    verify_static_draft_bound(snapshot, True, ep)
    # An unregistered draft fails closed on a single-rank EP group.
    with pytest.raises(ValueError, match="no EPLB draft model is registered"):
        verify_static_draft_bound(snapshot, False, ep)

    # With PP, every stage's registration state is gathered before the bound.
    pp = _fake_group(0, 2)
    for stage_flags, should_raise in (((True, False), False), ((False, False), True)):

        def _gather(out, obj, group=None, flags=stage_flags):
            out[:] = list(flags)

        with patch("torch.distributed.all_gather_object", side_effect=_gather):
            if should_raise:
                with pytest.raises(ValueError, match="no EPLB draft model is registered"):
                    verify_static_draft_bound(snapshot, False, ep, pp)
            else:
                verify_static_draft_bound(snapshot, False, ep, pp)


def _moe_model(num_layers: int, num_logical: int = 4, num_redundant: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        moe_layers=[object()] * num_layers, num_logical_experts=num_logical, num_redundant_experts=num_redundant
    )


def test_slice_static_role_rows_rejects_mismatched_snapshots():
    snapshot = _snapshot()  # ep_size 2, target 4 logical / 2 redundant, one row
    ep2 = _fake_group(0, 2)

    # The file's ep_size must match the runtime EP group.
    with pytest.raises(ValueError, match="ep_size mismatch"):
        slice_static_role_rows(snapshot, "target", None, _fake_group(0, 4))
    # The requested role must exist in the snapshot.
    with pytest.raises(ValueError, match="missing the expected draft"):
        slice_static_role_rows(snapshot, "draft", None, ep2)
    # Without PP sharding, the local layer count must match the file.
    with pytest.raises(ValueError, match="EPLB target layer count mismatch"):
        slice_static_role_rows(snapshot, "target", _moe_model(2), ep2)
    # Runtime expert counts must match the snapshot entry.
    with pytest.raises(ValueError, match="expert count mismatch"):
        slice_static_role_rows(snapshot, "target", _moe_model(1, num_logical=2), ep2)


def test_slice_static_role_rows_shards_target_rows_across_pp_stages():
    rows = [[3, 0, 1, 0, 2, 1], [1, 2, 0, 3, 1, 0], [0, 1, 2, 3, 3, 2], [2, 3, 0, 1, 1, 0]]
    snapshot = {
        "version": 1,
        "ep_size": 2,
        "target": {"num_logical_experts": 4, "num_redundant_experts": 2, "physical_to_logical_map": rows},
    }

    for stage_counts, ep_rank, pp_rank, local_layers, expected in (
        ([2, 2], 0, 1, 2, rows[2:4]),
        ([4, 0], 0, 1, 0, []),
        ([2, 2], 1, 1, 2, rows[2:4]),
    ):

        def _gather(out, obj, group=None, counts=stage_counts):
            out[:] = list(counts)

        def _bcast(box, src=None, group=None, counts=stage_counts):
            box[0] = list(counts)

        with (
            patch("torch.distributed.all_gather_object", side_effect=_gather),
            patch("torch.distributed.broadcast_object_list", side_effect=_bcast),
            patch("torch.distributed.get_global_rank", return_value=0),
        ):
            model = _moe_model(local_layers)
            ep_group, pp_group = _fake_group(ep_rank, 2), _fake_group(0, 2)
            assert slice_static_role_rows(snapshot, "target", model, ep_group, pp_group, pp_rank=pp_rank) == expected

    # Stages whose layer counts do not add up to the file fail closed.
    def _gather_mismatch(out, obj, group=None):
        out[:] = [1, 1]

    with (
        patch("torch.distributed.all_gather_object", side_effect=_gather_mismatch),
        patch("torch.distributed.broadcast_object_list"),
        patch("torch.distributed.get_global_rank", return_value=0),
    ):
        with pytest.raises(ValueError, match="EPLB target layer count mismatch"):
            slice_static_role_rows(snapshot, "target", _moe_model(2), _fake_group(0, 2), _fake_group(0, 2))


def test_read_static_placement_snapshot_reports_bad_files(tmp_path):
    ep = _fake_group(0, 1)
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid EPLB placement"):
        read_static_placement_snapshot(str(invalid), ep)

    # A JSON document that is not an object is rejected by the snapshot validator.
    not_object = tmp_path / "not_object.json"
    not_object.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid EPLB placement"):
        read_static_placement_snapshot(str(not_object), ep)

    # Non-zero EP ranks never read the file; rank 0 broadcasts the validated packet.
    data = _snapshot()

    def _bcast(box, src=None, group=None):
        box[0] = ("ok", data)

    with (
        patch("torch.distributed.broadcast_object_list", side_effect=_bcast),
        patch("torch.distributed.get_global_rank", return_value=0),
    ):
        assert read_static_placement_snapshot(str(tmp_path / "unused.json"), _fake_group(1, 2)) == data


def test_apply_static_rows_to_model_rejects_replica_overflow():
    # num_redundant_experts=0 leaves no replica headroom for duplicated rows.
    model = SimpleNamespace(moe_layers=[], num_logical_experts=4, num_redundant_experts=0)
    with pytest.raises(ValueError, match="replica capacity"):
        apply_static_rows_to_model(model, [[0, 1, 2, 3, 1, 2]], 2, 0, torch.device("cpu"))


def test_build_stitched_snapshot_merges_stage_rows():
    stage_a = {"num_logical_experts": 4, "num_redundant_experts": 2, "physical_to_logical_map": [[3, 0, 1, 0, 2, 1]]}
    stage_b = {"num_logical_experts": 4, "num_redundant_experts": 2, "physical_to_logical_map": [[1, 2, 0, 3, 1, 0]]}
    draft = {"num_logical_experts": 2, "num_redundant_experts": 0, "physical_to_logical_map": [[1, 0]]}

    merged = _build_stitched_snapshot(2, [stage_a, None, stage_b], draft)
    assert merged["version"] == 1 and merged["ep_size"] == 2
    assert merged["target"]["physical_to_logical_map"] == [
        stage_a["physical_to_logical_map"][0],
        stage_b["physical_to_logical_map"][0],
    ]
    assert merged["draft"] == draft
    # The stitched output must remain schema-valid.
    validate_placement_snapshot(merged)

    # Without a draft the key stays absent.
    assert "draft" not in _build_stitched_snapshot(2, [stage_a, None, stage_b], None)
    # Stages without any target contribute nothing.
    assert _build_stitched_snapshot(2, [None, None], None) is None
    assert _build_stitched_snapshot(2, [], draft) is None

    # Conflicting expert counts across stages fail closed.
    conflicting = {"num_logical_experts": 2, "num_redundant_experts": 0, "physical_to_logical_map": [[1, 0]]}
    with pytest.raises(ValueError, match="inconsistent MoE expert counts"):
        _build_stitched_snapshot(2, [stage_a, conflicting], None)
