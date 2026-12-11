#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import pytest

from vllm_ascend.device.topology import parse_hccs_components


def _topo_matrix(num_npus: int, hccs_pairs: set[tuple[int, int]]) -> str:
    """Build a synthetic `npu-smi info -t topo` matrix."""
    header = " " + "      ".join(f"NPU{i}" for i in range(num_npus))
    lines = [header]
    for i in range(num_npus):
        cells = []
        for j in range(num_npus):
            if i == j:
                cells.append("X")
            elif (i, j) in hccs_pairs or (j, i) in hccs_pairs:
                cells.append("HCCS")
            else:
                cells.append("SYS")
        lines.append(f"NPU{i}  " + "  ".join(cells))
    return "\n".join(lines)


def _full_mesh(ids: range) -> set[tuple[int, int]]:
    return {(i, j) for i in ids for j in ids if i != j}


def test_parse_single_hccs_ring_8_cards():
    topo = _topo_matrix(8, _full_mesh(range(8)))
    components = parse_hccs_components(topo)
    assert set(components.keys()) == set(range(8))
    assert len(set(components.values())) == 1


def test_parse_dual_hccs_ring_16_cards_single_host():
    """The #20051 layout: one chassis, 2 x 8 HCCS rings, SYS in between."""
    hccs_pairs = _full_mesh(range(8)) | _full_mesh(range(8, 16))
    topo = _topo_matrix(16, hccs_pairs)
    components = parse_hccs_components(topo)
    assert len(set(components.values())) == 2
    assert len({components[i] for i in range(8)}) == 1
    assert len({components[i] for i in range(8, 16)}) == 1
    assert components[0] != components[8]


def test_parse_rings_connected_by_one_hccs_link_merge():
    """Two rings bridged by a single HCCS link are one component."""
    hccs_pairs = _full_mesh(range(4)) | _full_mesh(range(4, 8)) | {(3, 4)}
    topo = _topo_matrix(8, hccs_pairs)
    components = parse_hccs_components(topo)
    assert len(set(components.values())) == 1


def test_parse_real_output_with_trailing_cpu_affinity_column():
    """Real `npu-smi info -t topo` rows end with a "CPU Affinity" column.

    Regression test: the strict ``len(cells) == len(header_ids)`` check used
    to skip every real matrix row (one extra token), leaving each NPU as its
    own component -- a healthy single-ring 8-card host would then have been
    misreported as multi-ring and wrongly downgraded to ALLGATHER.
    """
    lines = ["NPU0    NPU1    NPU2    NPU3    CPU Affinity"]
    for i in range(4):
        cells = ["X" if j == i else "HCCS-8" for j in range(4)]
        lines.append(f"NPU{i}    " + "    ".join(cells) + "    0-15,32-47")
    components = parse_hccs_components("\n".join(lines))
    assert set(components.keys()) == set(range(4))
    assert len(set(components.values())) == 1


def test_parse_real_dual_ring_output_with_affinity_column():
    """#20051 layout in the real output format (affinity column present)."""
    lines = ["   ".join(f"NPU{i}" for i in range(16)) + "    CPU Affinity"]
    for i in range(16):
        cells = []
        for j in range(16):
            if i == j:
                cells.append("X")
            elif (i // 8) == (j // 8):
                cells.append(f"HCCS-{j}")
            else:
                cells.append("SYS")
        lines.append(f"NPU{i}   " + "   ".join(cells) + "   0-15,32-47")
    components = parse_hccs_components("\n".join(lines))
    assert len(set(components.values())) == 2
    assert len({components[i] for i in range(8)}) == 1
    assert len({components[i] for i in range(8, 16)}) == 1
    assert components[0] != components[8]


def test_parse_no_header_raises():
    with pytest.raises(ValueError, match="no NPU header"):
        parse_hccs_components("npu-smi: command not found")


def test_parse_skips_non_matrix_rows():
    hccs_pairs = _full_mesh(range(4))
    topo = _topo_matrix(4, hccs_pairs)
    topo = "NPU extra telemetry line\n" + topo
    components = parse_hccs_components(topo)
    assert set(components.keys()) == set(range(4))
    assert len(set(components.values())) == 1

def test_parse_real_168_topo_output():
    """Fixture captured from a real Atlas A2 (910B4, 8 cards, single HCCS
    ring) via `npu-smi info -t topo` on 80.48.37.168, npu-smi 26.0.rc1.

    Anchors the parser's format assumptions to real driver output: header
    row ends with "CPU Affinity", matrix rows carry a trailing affinity
    token (e.g. 192-223), cells are bare "HCCS", plus a Legend trailer.
    """
    from pathlib import Path

    fixture = Path(__file__).parent / "data" / "topo_a2_910b4_single_ring.txt"
    components = parse_hccs_components(fixture.read_text())
    assert set(components.keys()) == set(range(8))
    assert len(set(components.values())) == 1
