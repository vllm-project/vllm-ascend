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

"""Single-host HCCS topology detection for the MoE communication selector.

The plain MC2 operators (MoeDistributeDispatchV2/CombineV2) derive their
communication mesh from the HCCL communicator alone; the selection chain has
no topology input. On single-host layouts that span multiple HCCS rings
(e.g. 16 NPUs in one Atlas chassis wired as 2 x 8 HCCS rings), plain MC2 has
been observed to deadlock during graph capture with vector core timeout
(507034) -- see #20051. Multi-node EP layouts over the same world size are
not affected (verified by reproduction on the same software stack).

This module detects the single-host multi-HCCS-ring layout so the A2
selector can fall back to ALLGATHER. The detection is deliberately
conservative: it only reports an unverified layout when it can prove, from
``npu-smi info -t topo``, that the mc2 (EP) group's devices all live on one
host AND fall into more than one HCCS connected component. Multi-node
layouts, restricted device visibility and any parse/lookup failure keep the
current behavior.
"""

import re
import socket
import subprocess
from functools import lru_cache
from typing import Any

from vllm.logger import logger

_NPU_TOKEN = re.compile(r"NPU(\d+)")
# Same shape as cpu_binding.py's is_cpu_list: "0-15,32-47" style affinity lists.
_CPU_AFFINITY_TOKEN = re.compile(r"\d+(?:-\d+)?(?:,\s*\d+(?:-\d+)?)*")


def parse_hccs_components(topo_output: str) -> dict[int, int]:
    """Map NPU id -> HCCS connected-component id from ``npu-smi info -t topo``.

    The output is a matrix whose cells describe the link between an NPU pair:
    ``X`` (self), ``HCCS`` (same HCCS domain), or ``SYS``/``NIC``/``PCIe``
    otherwise. HCCS connected components are the HCCS rings/domains.

    Raises ``ValueError`` when no NPU header row can be found.
    """
    header_ids: list[int] = []
    for line in topo_output.splitlines():
        tokens = [t for t in line.split() if _NPU_TOKEN.fullmatch(t)]
        if tokens:
            header_ids = [int(_NPU_TOKEN.fullmatch(t).group(1)) for t in tokens]
            break
    if not header_ids:
        raise ValueError("no NPU header row found in npu-smi topo output")

    parent: dict[int, int] = {npu_id: npu_id for npu_id in header_ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_a] = root_b

    for line in topo_output.splitlines():
        parts = line.split()
        if not parts or not _NPU_TOKEN.fullmatch(parts[0]):
            continue
        src = int(_NPU_TOKEN.fullmatch(parts[0]).group(1))
        if src not in parent:
            continue
        cells = parts[1:]
        if len(cells) == len(header_ids) + 1 and _CPU_AFFINITY_TOKEN.fullmatch(cells[-1]):
            # Real ``npu-smi info -t topo`` matrix rows carry a trailing
            # "CPU Affinity" column (e.g. ``0-15,32-47``); cpu_binding.py's
            # parse_topo_affinity reads the same token. Strip it before
            # matching the cells against the NPU header, otherwise every
            # real matrix row would be skipped by the length check below
            # and each NPU would end up as its own HCCS component.
            cells = cells[:-1]
        if len(cells) != len(header_ids):
            # Not a matrix row (header remainder or an unrelated line).
            continue
        for col_id, cell in zip(header_ids, cells):
            if col_id in parent and cell.startswith("HCCS"):
                union(src, col_id)
    return {npu_id: find(npu_id) for npu_id in parent}


def read_npu_smi_topo() -> str:
    """Run ``npu-smi info -t topo`` and return its stdout."""
    result = subprocess.run(
        ["npu-smi", "info", "-t", "topo"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"npu-smi info -t topo failed: {result.stderr.strip()}")
    return result.stdout


@lru_cache(maxsize=1)
def mc2_group_spans_unverified_hccs_layout() -> bool:
    """True iff the mc2 (EP) group spans multiple HCCS rings on one host.

    Called from the per-forward MoE selection path, hence ``lru_cache``:
    at most one collective plus one ``npu-smi`` subprocess per process.

    Symmetry invariant: the collective below runs only on the first guarded
    selection. Every first-call path (profile_run / the first
    ``set_ascend_forward_context``) is executed symmetrically by all mc2
    group ranks -- the selector itself already relies on per-call collectives
    (``num_tokens_across_dp.max()``). Later asymmetric callers (e.g. the
    fault-tolerance scale-down probe) hit the cache and never communicate.

    Each rank self-reports ``(hostname, torch.npu.current_device())`` --
    never infer the rank -> device mapping from global ranks, the worker
    reorders local ranks. The payloads are aggregated over the mc2 group's
    ``cpu_group`` (``all_gather_object`` has no HCCL/device path).
    """
    import torch

    from vllm_ascend.distributed.parallel_state import get_mc2_group

    mc2_group = get_mc2_group()
    if mc2_group.world_size < 2:
        return False

    local_payload: tuple[str, int] = (socket.gethostname(), torch.npu.current_device())
    gathered: list[Any] = [None] * mc2_group.world_size
    torch.distributed.all_gather_object(gathered, local_payload, group=mc2_group.cpu_group)

    hostnames = {payload[0] for payload in gathered}
    if len(hostnames) > 1:
        # Multi-node EP over RoCE is a validated layout for plain MC2.
        return False

    device_ids = {payload[1] for payload in gathered}
    try:
        components = parse_hccs_components(read_npu_smi_topo())
    except Exception as exc:  # conservative: never downgrade on detection failure
        logger.warning("MC2 HCCS guard: could not read/parse npu-smi topo (%s); keeping MC2.", exc)
        return False
    if not device_ids.issubset(components.keys()):
        # torch logical device ids do not match npu-smi ids (e.g. a restricted
        # ASCEND_RT_VISIBLE_DEVICES); a wrong downgrade is worse than no guard.
        logger.warning(
            "MC2 HCCS guard: devices %s not all present in npu-smi topo output %s; keeping MC2.",
            sorted(device_ids),
            sorted(components.keys()),
        )
        return False
    return len({components[device_id] for device_id in device_ids}) > 1
