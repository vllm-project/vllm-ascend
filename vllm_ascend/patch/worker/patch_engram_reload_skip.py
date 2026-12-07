# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep host-offloaded Engram tables out of the layerwise reload.

A CPU-offloaded Engram table is addressed through its registered host range, so the
layerwise reload must not capture its rows to the meta device and materialize them on
the device again: at the released sizes that is a 22.89 GiB-per-rank allocation on top
of the host range, i.e. the OOM this keeps away.

The reload skips a module by class name through ``meta.SKIP_MODULES`` - the same set
it uses for ``HadamardTransform`` - and every maintained vLLM pin has that set, while
none of the released tags has a per-module opt-out flag. Registering the table's class
there keeps capture, restore and materialize off it on all of them.
"""

from vllm.logger import logger

try:
    from vllm.model_executor.model_loader.reload import meta
except ImportError:  # a pin without the reload package: keep worker startup intact
    logger.warning_once(
        "vLLM reload package not found; CPU-offloaded Engram tables stay in the layerwise reload"
    )
else:
    if hasattr(meta, "SKIP_MODULES"):
        meta.SKIP_MODULES.add("AscendParallelEngramEmbedding")
    else:  # pragma: no cover - the skip set exists on every maintained pin
        logger.warning_once(
            "vLLM reload has no SKIP_MODULES; CPU-offloaded Engram tables stay in the layerwise reload"
        )
