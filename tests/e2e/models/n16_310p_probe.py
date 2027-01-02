# SPDX-License-Identifier: Apache-2.0
"""Manual two-process numerical and lifecycle test. See n16_310p.md."""

import argparse
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from vllm import LLM, SamplingParams

PROMPT = [123, 400, 56, 980]
HISTORY = [1541, 1437]


def write_checkpoint(path, packed):
    path.mkdir()
    config = dict(
        architectures=["Qwen3MoeForCausalLM"],
        model_type="qwen3_moe",
        hidden_size=2048,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        intermediate_size=512,
        moe_intermediate_size=512,
        decoder_sparse_step=1,
        num_experts=256,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        vocab_size=4096,
        max_position_embeddings=128,
        dtype="float16",
        tie_word_embeddings=False,
    )
    (path / "config.json").write_text(json.dumps(config))
    pre = "model.layers.0."
    t = {}
    torch.manual_seed(7)
    for k in ("lm_head.weight", "model.embed_tokens.weight", pre + "mlp.gate.weight"):
        t[k] = (torch.randn(256 if "gate" in k else 4096, 2048) * 0.02).half()
    for name in (
        "model.norm",
        pre + "input_layernorm",
        pre + "post_attention_layernorm",
    ):
        t[name + ".weight"] = torch.ones(2048, dtype=torch.half)
    for name in ("k", "q"):
        t[pre + "self_attn." + name + "_norm.weight"] = torch.ones(128, dtype=torch.half)
    desc = {}
    for name in "qkvo":
        key = pre + "self_attn." + name + "_proj.weight"
        t[key] = (torch.randn(512 if name in "kv" else 2048, 2048) * 0.006).half()
        desc[key] = "FLOAT"
    second = (torch.randn(256, 2048) * 0.02).half()
    for key, val in list(t.items()):
        if key.startswith(pre):
            t[key.replace(pre, "model.layers.1.")] = second if key.endswith("mlp.gate.weight") else val.clone()
    desc.update({k.replace(pre, "model.layers.1."): v for k, v in desc.items()})
    for i in range(2):
        ex = f"model.layers.{i}.mlp.experts."
        banks = {}
        for name, n, k in [("gate_up_proj", 1024, 2048), ("down_proj", 2048, 512)]:
            # Generate codes in storage order. Compute independent signed group sums.
            w = torch.randint(-128, 128, (256, n, k // 2), dtype=torch.int8)
            meta = torch.empty(256, n, k // 128, dtype=torch.half)
            for e, row in enumerate(w):
                raw = row.view(n // 16, k // 128, 2, 16, 32)
                sums = ((raw << 4) >> 4).sum((2, 4)) + (raw >> 4).sum((2, 4))
                meta[e].copy_(sums.reshape_as(meta[e]))
            banks[name + ".weight"] = w
            banks[name + ".weight_sum"] = meta
            banks[name + ".weight_scale"] = torch.full_like(meta, 0.002)
            banks[name + ".weight_offset"] = torch.zeros_like(meta)
        for key, val in banks.items():
            proj, field = key.split(".")
            if packed:
                t[ex + proj + field.removeprefix("weight")] = val
                desc[ex + "weight"] = "W4A8_N16_G128"
            elif field == "weight":
                e, n, h = val.shape
                raw = val.view(e, n // 16, h // 32, 16, 32).transpose(2, 3).reshape(e, n, h)
                signed = torch.stack(((raw << 4) >> 4, raw >> 4), -1).reshape(e, n, h * 2)
                scale = banks[proj + ".weight_scale"].view(e, n // 16, -1, 16)[:, :, 0].reshape(e, n, 1)
                t[ex + proj + field.removeprefix("weight")] = signed.half() * scale
    if packed:
        (path / "quant_model_description.json").write_text(json.dumps(desc))
    groups = [{}, {}]
    mapping = {}
    for key, tensor in t.items():
        bucket = int("gate_up_proj" in key or "embed_tokens" in key)
        groups[bucket][key] = tensor
        mapping[key] = f"model-{bucket + 1:05}-of-00002.safetensors"
    for i, group in enumerate(groups):
        save_file(group, path / f"model-{i + 1:05}-of-00002.safetensors")
    (path / "model.safetensors.index.json").write_text(
        json.dumps(
            dict(
                metadata=dict(total_size=sum(v.nbytes for v in t.values())),
                weight_map=mapping,
            )
        )
    )


def run_requests(llm, packed):
    engine = llm.llm_engine
    model = engine.model_executor.driver_worker.worker.model_runner.get_model()
    pool = engine.engine_core.engine_core.scheduler.kv_cache_manager.block_pool
    baseline = pool.get_num_free_blocks()
    methods = []
    for layer in model.model.layers:
        method = layer.mlp.experts.routed_experts.quant_method
        scheme = getattr(method, "quant_method", method)
        if packed:
            assert type(scheme).__name__ == "N16Scheme" and scheme.ready and scheme.shards is None
        else:
            assert type(scheme).__name__ == "AscendUnquantizedFusedMoEMethod310"
        methods.append(scheme)
    assert len(methods) == 2 and methods[0] is not methods[1]

    def check_idle():
        assert not engine.has_unfinished_requests() and pool.get_num_free_blocks() == baseline

    prompt = dict(prompt_token_ids=PROMPT)
    params = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True, detokenize=False)

    def sample():
        logits = []
        handle = model.logits_processor.register_forward_hook(
            lambda module, args, y: logits.append(y.detach().float().cpu())
        )
        try:
            (result,) = llm.generate([prompt], params, use_tqdm=False)
        finally:
            handle.remove()
        check_idle()
        trace = torch.cat(logits)
        tokens = list(result.outputs[0].token_ids)
        assert result.finished and trace.shape == (3, 4096) and torch.isfinite(trace).all()
        # Reject a different decoding history rather than compare unrelated logits.
        assert tokens[:2] == HISTORY and trace.argmax(-1).tolist() == tokens
        return trace

    expected = sample()
    engine.add_request("abort", prompt, params)
    try:
        engine.step()
        assert pool.get_num_free_blocks() < baseline
        if packed:
            ops = methods[0].ops
            matmul = ops.matmul

            def malformed(*args):
                # Trigger a host-side dimension check, never launch invalid work.
                return matmul(*args[:-1], args[-1][:-1].contiguous())

            with patch.object(ops, "matmul", side_effect=malformed) as launch:
                try:
                    engine.step()
                except RuntimeError as exc:
                    assert "unsupported native INT4 dimensions" in str(exc) and launch.call_count == 1
                else:
                    raise AssertionError("adapter rejection was swallowed")
    finally:
        engine.abort_request(["abort"])
    check_idle()
    assert torch.equal(sample(), expected)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="FP16 logits written in the first run and read in the second")
    parser.add_argument("--adapter", type=Path, help="Load a trusted local INT4 adapter and compare against FP16")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    torch.set_num_threads(3)
    packed = args.adapter is not None
    if packed:
        reference = load_file(args.reference)["logits"]
        assert reference.shape == (3, 4096) and reference.argmax(-1)[:2].tolist() == HISTORY
        torch.ops.load_library(str(args.adapter.resolve(strict=True)))
    elif args.reference.exists():
        raise FileExistsError(args.reference)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "fixture"
        write_checkpoint(target, packed)
        llm = LLM(
            model=str(target),
            quantization="ascend" if packed else None,
            skip_tokenizer_init=True,
            enforce_eager=True,
            dtype="float16",
            enable_prefix_caching=False,
            max_model_len=128,
            max_num_seqs=1,
            max_num_batched_tokens=128,
            async_scheduling=False,
            enable_chunked_prefill=False,
            distributed_executor_backend="uni",
            generation_config="vllm",
            gpu_memory_utilization=0.45,
            worker_cls="vllm_ascend._310p.worker_310p.NPUWorker310",
        )
        try:
            actual = run_requests(llm, packed)
        finally:
            llm.llm_engine.engine_core.shutdown()
    if not packed:
        save_file({"logits": actual}, args.reference)
        print("FP16 reference saved", actual.argmax(-1).tolist())
        return
    relative = (actual - reference).norm(dim=1) / reference.norm(dim=1)
    cosine = F.cosine_similarity(actual, reference, dim=1)
    print("relative L2", relative.tolist(), "cosine", cosine.tolist())
    assert (relative <= 0.05).all() and (cosine >= 0.999).all()


if __name__ == "__main__":
    main()
