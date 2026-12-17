# SPDX-License-Identifier: Apache-2.0
"""Fit attention-aware NOVA-KV artifacts from Ascend capture samples."""

import argparse
import json
from pathlib import Path

import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv.codec import FORMAT_VERSION, NovaCodec


def fit_codebooks(samples, iterations, block_tokens, seed):
    groups, count, width = samples.shape
    generator = torch.Generator().manual_seed(seed)
    books = samples[:, torch.randperm(count, generator=generator)[:256]].clone()
    for _ in range(iterations):
        sums = torch.zeros_like(books)
        counts = torch.zeros((groups, 256), device=samples.device)
        errors = torch.empty((groups, count), device=samples.device)
        norms = books.square().sum(-1).unsqueeze(1)
        for first in range(0, count, block_tokens):
            rows = samples[:, first : first + block_tokens]
            distance = rows.square().sum(-1, keepdim=True) + norms
            distance -= 2 * torch.bmm(rows, books.transpose(-1, -2))
            minimum, assignment = distance.min(-1)
            errors[:, first : first + len(rows[0])] = minimum
            sums.scatter_add_(1, assignment[..., None].expand(-1, -1, width), rows)
            counts.scatter_add_(1, assignment, torch.ones_like(assignment, dtype=torch.float32))
        updated = sums / counts.clamp_min(1)[..., None]
        empty = counts == 0
        if empty.any():
            farthest = errors.topk(256, dim=1).indices
            ranks = (empty.cumsum(1) - 1).clamp_min(0)
            indices = farthest.gather(1, ranks)
            reseeded = samples.gather(1, indices[..., None].expand(-1, -1, width))
            updated = torch.where(empty[..., None], reseeded, updated)
        books = updated
    return books


def fit_head(key, value, query_moment, output_moment, key_sum, key_moment, seen, iterations, device, seed):
    """Use all observed tokens for the bases and paired samples for the centroids."""
    dim = key.shape[-1]
    mean = key_sum / seen
    covariance = key_moment / seen - torch.outer(mean, mean)

    def eigen(matrix):
        return torch.linalg.eigh((matrix + matrix.T) * 0.5)

    spectrum, basis = eigen(query_moment / seen)
    if spectrum.min() <= 0:
        raise ValueError("Singular query moment. Collect more diverse calibration data.")
    scales = spectrum.sqrt()
    root = (basis * scales) @ basis.T
    inverse_root = (basis / scales) @ basis.T
    _, key_basis = eigen(root @ covariance @ root)
    _, value_basis = eigen(output_moment / seen)
    # Mix the principal directions across four-dimensional groups.
    order = torch.arange(dim).reshape(4, dim // 4).T.flatten()
    key_basis = key_basis.flip(-1)[:, order]
    value_transform = value_basis.flip(-1)[:, order]
    transform = root @ key_basis
    inverse = (inverse_root @ key_basis).T

    def fit(rows):
        normalized = rows / rows.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
        samples = normalized.float().reshape(len(rows), dim // 4, 4).transpose(0, 1).contiguous()
        centers = fit_codebooks(samples.to(device), iterations, 4096, seed).cpu().half()
        if not torch.isfinite(centers).all():
            raise ValueError("Non-finite NOVA-KV centers")
        return centers

    return {
        "key_mean": mean.float(),
        "key_transform": transform,
        "key_inverse": inverse,
        "value_transform": value_transform,
        "codebooks": fit((key.double() - mean) @ transform),
        "value_codebooks": fit(value.double() @ value_transform),
    }


def load_capture(root, layer):
    paths = sorted(root.glob(f"{layer}_rank_*.pt"), key=lambda path: int(path.stem.split("_rank_")[1]))
    if [int(path.stem.split("_rank_")[1]) for path in paths] != list(range(len(paths))):
        raise ValueError(f"Missing tensor parallel capture shard for {layer}")
    shards = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    if any(shard["tp_size"] != len(paths) for shard in shards):
        raise ValueError(f"Missing tensor parallel capture shard for {layer}")
    if len({(shard["seen"], len(shard["key"])) for shard in shards}) != 1:
        raise ValueError(f"Tensor parallel captures are not synchronized for {layer}")
    key = torch.cat([s["key"] for s in shards], dim=1)
    value = torch.cat([s["value"] for s in shards], dim=1)
    seen = shards[0]["seen"]
    moments = {
        name: torch.cat([s[name] for s in shards])
        for name in ("query_moment", "output_moment", "key_sum", "key_moment")
    }
    return key, value, seen, moments


def load_layer(roots, layer):
    """Pool full moments while preserving the per-capture sampling budgets."""
    parts = [load_capture(root, layer) for root in roots]
    keys, values, counts, stats = zip(*parts, strict=True)
    if len({x.shape[1:] for x in keys + values}) != 1:
        raise ValueError(f"Inconsistent calibration head layout for {layer}")
    moments = {name: sum(part[name] for part in stats) for name in stats[0]}
    return torch.cat(keys), torch.cat(values), sum(counts), moments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.iterations < 1 or args.threads < 1:
        parser.error("iterations and threads must be positive")
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    layer_sets = [{p.stem.split("_rank_")[0] for p in root.glob("layer_*_rank_*.pt")} for root in args.capture]
    if not layer_sets[0] or any(layers != layer_sets[0] for layers in layer_sets):
        raise ValueError("Capture directories must contain the same nonempty set of layers")
    layers = sorted(layer_sets[0])
    report = {}
    for layer_index, layer in enumerate(layers):
        key, value, seen, moments = load_layer(args.capture, layer)
        if len(key) < 256:
            raise ValueError("At least 256 calibration tokens are required")
        heads = []
        for h in range(key.shape[1]):
            heads.append(
                fit_head(
                    key[:, h],
                    value[:, h],
                    **{name: data[h] for name, data in moments.items()},
                    seen=seen,
                    iterations=args.iterations,
                    device=args.device,
                    seed=layer_index * key.shape[1] + h,
                )
            )
            print(f"{layer} head={h} fit complete", flush=True)
        artifact = {name: torch.stack([h[name] for h in heads]) for name in heads[0]}
        artifact["format_version"] = FORMAT_VERSION
        artifact.update(
            calibration_tokens=len(key),
            k_positions=seen,
            v_positions=seen,
            vvq_samples=len(key),
            iterations=args.iterations,
            vvq_variant="paper_vq_us",
            codebook_format="float16",
            center_precision="direct_fp16",
        )
        path = args.output / f"{layer}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(artifact, temporary)
        codec = NovaCodec.load(str(temporary), torch.device("cpu"), 0, 1, len(heads))
        temporary.replace(path)
        k, v = codec.decode(*codec.encode(key[:256], value[:256]))
        report[layer] = {
            "key_nmse": float(
                (k - key[:256].float()).square().sum() / key[:256].float().square().sum().clamp_min(1e-12)
            ),
            "value_nmse": float(
                (v - value[:256].float()).square().sum() / value[:256].float().square().sum().clamp_min(1e-12)
            ),
            "samples": len(key),
            "positions": seen,
        }
        (args.output / "calibration_metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
