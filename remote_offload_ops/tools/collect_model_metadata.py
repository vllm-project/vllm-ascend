#!/usr/bin/env python3
"""临时收集裁层所需元数据；不加载权重、不修改模型，裁剪适配完成后删除。

python3 tools/collect_model_metadata.py /path/to/model --output /tmp/model_metadata.json
输出包含模型路径、配置和权重名称，分享前请检查；不包含 safetensors 数据。
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


def collect(root):
    config = root / "config.json"
    if not config.is_file():
        raise ValueError(f"找不到 {config}")
    paths = {config}
    paths.update(root.glob("*.index.json"))
    paths.update(root.glob("*quant*.json"))
    if (root / "generation_config.json").is_file():
        paths.add(root / "generation_config.json")
    documents = {p.name: json.loads(p.read_text(encoding="utf-8"))
                 for p in sorted(paths)}
    weights = {}
    for name, document in documents.items():
        if name.endswith(".index.json"):
            weights.update(document.get("weight_map", {}))
    layers = Counter()
    non_layer = []
    for name in weights:
        match = re.match(r"(?:model\.)?layers\.(\d+)\.", name)
        if match:
            layers[int(match[1])] += 1
        else:
            non_layer.append(name)
    shards = [{"name": p.name, "bytes": p.stat().st_size}
              for p in sorted(root.glob("*.safetensors"))]
    return {
        "format_version": 1,
        "model_path": str(root),
        "documents": documents,
        "summary": {
            "indexed_tensor_count": len(weights),
            "layer_tensor_counts": dict(sorted(layers.items())),
            "non_layer_tensor_names": non_layer,
            "safetensors_files": shards,
            "safetensors_total_bytes": sum(p["bytes"] for p in shards),
            "note": "仅收集元数据，未读权重；无weight_map时需进一步检查safetensors头。",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="本地Hugging Face模型目录")
    parser.add_argument("--output", type=Path, default=Path("model_metadata.json"))
    args = parser.parse_args()
    try:
        result = collect(args.model.expanduser().resolve())
        # 独占创建：不覆盖已有文件，包括原模型配置。
        with args.output.expanduser().open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"元数据收集失败：{error}\n")
    summary = result["summary"]
    print(f"MODEL_METADATA_OK output={args.output.expanduser().resolve()} "
          f"tensors={summary['indexed_tensor_count']} "
          f"layers={len(summary['layer_tensor_counts'])} "
          f"shards={len(summary['safetensors_files'])}")
    if not summary["indexed_tensor_count"]:
        print("提示：未找到权重索引；此文件仅足以检查配置，暂不足以确定全部权重映射。")


if __name__ == "__main__":
    main()
