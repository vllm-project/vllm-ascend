# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Probe the actual sharded APIs only when selecting the NPU backend."""

from importlib import import_module
from importlib.util import find_spec

_PACKAGE = "vllm.distributed.weight_transfer."
SPLIT = find_spec(_PACKAGE + "sharded_common") is not None


def missing_api() -> str | None:
    common = "sharded_common" if SPLIT else "sharded_rdt_common"
    required: dict[str, tuple[str, ...]] = {
        common: ("PIECE_ALIGNMENT", "box_slices"),
        "sharded_rdt_engine": ("ShardedRDTWeightTransferEngine", "ShardedRDTWeightTransferInitInfo"),
    }
    if SPLIT:
        required["sharded_engine"] = ("ConsumerAPI", "_Bucket")
        required["sharded_trainer"] = (
            "_TrainerServer",
            "_EXPORT_RING_MAX_BYTES",
            "ShardedTrainerWeightTransferEngine",
            "ShardedTrainerInitInfo",
        )
        required["sharded_rdt_engine"] += ("RDTConsumerAPI",)
    else:
        required["sharded_rdt_engine"] += ("_Bucket", "_PullHooks")
        required[common] += ("check_ray_rdt_version",)
    for name, symbols in required.items():
        if find_spec(_PACKAGE + name) is None:
            return name
        module = import_module(_PACKAGE + name)
        for symbol in symbols:
            if not hasattr(module, symbol):
                return f"{name}.{symbol}"
    if not SPLIT and find_spec(_PACKAGE + "sharded_rdt_trainer") is None:
        return "sharded_rdt_trainer"
    return None


def require_backend() -> None:
    missing = missing_api()
    if not missing and not SPLIT:
        # Check Ray before importing the legacy NIXL-decorated server.
        import_module(_PACKAGE + "sharded_rdt_common").check_ray_rdt_version()
        trainer = import_module(_PACKAGE + "sharded_rdt_trainer")
        for symbol in (
            "ShardedRDTTrainerInitInfo",
            "ShardedRDTTrainerWeightTransferEngine",
            "_RDTProducerServer",
            "_EXPORT_RING_MAX_BYTES",
        ):
            if not hasattr(trainer, symbol):
                missing = f"sharded_rdt_trainer.{symbol}"
                break
    if missing:
        raise RuntimeError(
            f"Ascend sharded_rdt requires vLLM API {missing}. "
            "Install the vLLM revision in .github/vllm-main-verified.commit or select hccl."
        )
