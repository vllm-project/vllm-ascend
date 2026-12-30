#!/usr/bin/env python3
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

import argparse
import json
import os
from pathlib import Path

_CONFIG_PATH = Path(__file__).parent.parent / "configs" / "csrc_cache_targets.json"

# Targets record the canonical image that matches the Dockerfile; runners pull
# the same tag from the mirror named by each target's explicit "registry"
# field. Cache keys only embed the image tag, so moving a target between
# registries does not invalidate it.
_MAINLAND_IMAGE_HOST = "swr.cn-north-12.myhuaweicloud.com"
_MAINLAND_IMAGE_REPO = "atlas_inference/cann"
_HK_IMAGE_HOST = "swr.ap-southeast-1.myhuaweicloud.com"
_HK_IMAGE_REPO = "base_image/ascend-ci/atlas_inference/cann"
_REGISTRY_HK = "hk"
_REGISTRY_MAINLAND = "mainland"
_SUPPORTED_REGISTRIES = (_REGISTRY_HK, _REGISTRY_MAINLAND)

_CACHE_KEY_PREFIX = "vllm-ascend-build-v2"


def load_targets(config_path: Path = _CONFIG_PATH) -> dict[str, dict]:
    with config_path.open(encoding="utf-8") as config_file:
        return json.load(config_file)


def _extract_image_tag(image: str) -> str:
    image_name, separator, image_tag = image.rpartition(":")
    if not separator or not image_name or not image_tag or "/" in image_tag or "@" in image_name:
        raise ValueError(f"csrc cache image must use a tag: {image!r}")
    return image_tag


def _canonical_image(image_tag: str) -> str:
    return f"{_MAINLAND_IMAGE_HOST}/{_MAINLAND_IMAGE_REPO}:{image_tag}"


def _validate_canonical_image(target: dict) -> None:
    """Targets record the canonical image; each target's registry field selects the pull mirror."""
    expected = _canonical_image(target["image_tag"])
    if target["image"] != expected:
        raise ValueError(
            f"csrc cache target {target['id']} must record the canonical image {expected}, not {target['image']}"
        )


def _pull_image(registry: str, image_tag: str) -> str:
    if registry not in _SUPPORTED_REGISTRIES:
        raise ValueError(f"Unsupported csrc cache registry {registry!r}; expected one of {_SUPPORTED_REGISTRIES}")
    if registry == _REGISTRY_HK:
        return f"{_HK_IMAGE_HOST}/{_HK_IMAGE_REPO}:{image_tag}"
    return _canonical_image(image_tag)


def build_cache_key(cache_arch: str, image_tag: str, csrc_hash: str) -> str:
    """The single source of truth for the csrc cache key format."""
    return f"{_CACHE_KEY_PREFIX}-{cache_arch}-{image_tag}-{csrc_hash}"


def resolve_targets(
    target_ids: list[str] | None,
    config_path: Path = _CONFIG_PATH,
    *,
    csrc_hash: str,
) -> list[dict]:
    configured = load_targets(config_path)
    selected_ids = list(configured) if target_ids is None else target_ids
    targets = []
    for target_id in selected_ids:
        target = {"id": target_id, **configured[target_id]}
        target["image_tag"] = _extract_image_tag(target["image"])
        _validate_canonical_image(target)
        target["image"] = _pull_image(target["registry"], target["image_tag"])
        target["cache_key"] = build_cache_key(target["cache_arch"], target["image_tag"], csrc_hash)
        targets.append(target)
    return targets


def write_outputs(targets: list[dict]) -> None:
    outputs = {
        "targets": json.dumps(targets, separators=(",", ":")),
        "keys": json.dumps(
            {target["id"]: target["cache_key"] for target in targets},
            separators=(",", ":"),
        ),
        "images": json.dumps(
            {target["id"]: target["image"] for target in targets},
            separators=(",", ":"),
        ),
        "has_targets": str(bool(targets)).lower(),
    }
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as output:
            for name, value in outputs.items():
                output.write(f"{name}={value}\n")
    else:
        for name, value in outputs.items():
            print(f"{name}={value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve csrc cache targets and their cache keys.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true", help="Resolve every configured target.")
    selection.add_argument("--target-ids", help="JSON array of target IDs.")
    parser.add_argument("--csrc-hash", required=True, help="csrc source hash embedded in the cache key.")
    args = parser.parse_args()

    target_ids = None if args.all else json.loads(args.target_ids)
    write_outputs(resolve_targets(target_ids, csrc_hash=args.csrc_hash))


if __name__ == "__main__":
    main()
