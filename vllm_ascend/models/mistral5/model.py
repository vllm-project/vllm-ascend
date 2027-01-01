# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Nano BF16 text decoder."""

from copy import copy
from functools import partial

import torch
from torch import nn
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.linear import StackedColumnParallelLinear
from vllm.model_executor.models.utils import AutoWeightsLoader, make_layers, maybe_prefix
from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers  # type: ignore[import-not-found]
from vllm.models.mistral.mistral5.nvidia import model as mistral5  # type: ignore[import-not-found]
from vllm.models.mistral.mistral5.nvidia import moe  # type: ignore[import-not-found]

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.utils import vllm_version_is

from .attention import NanoGDP, NanoMQA
from .logits import AscendMistral5LogitsProcessor
from .moe import NanoExperts, NanoFFN
from .ops import copy_expert_shard, dequantize_expert_shard
from .sparse import validate_sparse_operators
from .wide_residual import AscendWideResidualConnection, AscendWideResidualReadout

_MAX_PENDING_EXPERT_BYTES = 64 * 1024 * 1024
# The largest E8M0 code for which the maximum FP4 magnitude (6) fits in BF16 after scaling.
_MAX_E8M0_SCALE_CODE_FOR_BF16 = 252


class NanoMoE(moe.MistralLatentMoE):
    """Use the upstream shortcut and forward with TP-only grouped experts."""

    def __init__(self, config, prefix, *, wide_residual=True):
        nn.Module.__init__(self)
        if not vllm_version_is("0.36.0"):
            # MistralLatentMoE.forward reads this on main; NanoExperts all-reduces internally.
            self.fuse_routed_ar_norm = False
        hidden, latent = config.hidden_size, config.moe_latent_size
        self.shortcut_wide_residual = AscendWideResidualReadout(config.num_residual_streams) if wide_residual else None
        self.shortcut_norm = mistral5.RMSNorm(hidden, eps=config.rms_norm_eps)
        self.gate = moe.GateLinear(
            hidden, config.n_routed_experts, out_dtype=torch.float32, force_fp32_compute=True, prefix=f"{prefix}.gate"
        )
        self.router_biases = nn.Parameter(torch.empty(config.n_routed_experts, dtype=torch.float32))
        self.routed_expert_down_proj = moe.ReplicatedLinear(
            hidden, latent, bias=False, prefix=f"{prefix}.routed_expert_down_proj"
        )
        self.routed_expert_norm = mistral5.RMSNorm(latent, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = moe.ReplicatedLinear(
            latent, hidden, bias=False, prefix=f"{prefix}.routed_expert_up_proj"
        )
        self.experts = NanoExperts(
            num_experts=config.n_routed_experts,
            hidden_size=latent,
            intermediate_size=config.moe_intermediate_size,
            top_k=config.num_experts_per_tok,
            renormalize=getattr(config, "norm_topk_prob", True),
            custom_routing_function=partial(
                moe.sigmoid_bias_routing,
                router_biases=self.router_biases,
                routed_scale=getattr(config, "routed_scaling_factor", 1.0),
                bias_space=getattr(config, "router_bias_space", "logit"),
            ),
            activation_clamped_relu2_limit=config.activation_tanh_clamp_scale,
        )
        self.shared_experts = NanoFFN(
            hidden_size=hidden,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            clamp_scale=config.activation_tanh_clamp_scale,
            quant_config=None,
            prefix=f"{prefix}.shared_experts",
            reduce_results=True,
        )


class NanoBlock(mistral5.Mistral5DecoderLayer):
    def __init__(self, vllm_config, spec, prefix, layer_idx, sparse):
        nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.spec = spec
        self.fuse_wide_ar = False
        self.next_wide_reads = None
        config = vllm_config.model_config.hf_text_config
        residual_args = (config.num_residual_streams, config.wide_residual_max_forget)
        self.attention_wide_residual = AscendWideResidualConnection(*residual_args)
        self.input_layernorm = mistral5.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if spec.is_linear_attention:
            self.self_attn = NanoGDP(vllm_config=vllm_config, prefix=f"{prefix}.self_attn", reduce_results=True)
        else:
            self.self_attn = NanoMQA(vllm_config, f"{prefix}.self_attn", sparse, spec.has_indexer)
        self.mlp = None
        if spec.has_ffn:
            self.ffn_wide_residual = AscendWideResidualConnection(*residual_args)
            self.post_attention_layernorm = mistral5.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if spec.is_moe:
                self.mlp = NanoMoE(config, f"{prefix}.mlp")
            else:
                self.mlp = NanoFFN(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    clamp_scale=config.activation_tanh_clamp_scale,
                    quant_config=None,
                    prefix=f"{prefix}.mlp",
                )


class NanoModel(mistral5.Mistral5Model):
    """Construct local layers without changing any vLLM module globals."""

    def __init__(self, vllm_config, prefix):
        nn.Module.__init__(self)
        self.do_not_compile = True
        self.config = config = vllm_config.model_config.hf_text_config
        spec_config = copy(config)
        spec_config.index_topk = config.nano_topk
        self.layer_specs = mistral5.get_mistral5_layer_specs(spec_config)
        self.sparse = vllm_config.model_config.max_model_len > config.nano_topk
        if self.sparse:
            validate_sparse_operators()
        self.num_residual_streams = config.num_residual_streams
        self.residual_in_fp32 = getattr(config, "residual_in_fp32", False)
        self.embed_tokens = mistral5.VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=maybe_prefix(prefix, "embed_tokens")
        )

        def make_nano_block(prefix: str) -> NanoBlock:
            layer_idx = int(prefix.rsplit(".", 1)[-1])
            return NanoBlock(vllm_config, self.layer_specs[layer_idx], prefix, layer_idx, self.sparse)

        self.start_layer, self.end_layer, self.layers = make_layers(
            len(self.layer_specs), make_nano_block, prefix=maybe_prefix(prefix, "layers")
        )
        self.wide_residual_readout = AscendWideResidualReadout(self.num_residual_streams)
        self.norm = mistral5.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        for layer, successor in zip(self.layers, self.layers[1:]):
            layer.next_wide_reads = successor.input_reads
        self.layers[-1].next_wide_reads = lambda: (mistral5.WideRead(self.wide_residual_readout, self.norm),)
        self.make_empty_intermediate_tensors = mistral5._make_empty_wide_residual_intermediate_tensors_factory(
            config.hidden_size, self.num_residual_streams, self.residual_in_fp32
        )


def use_packed_mxfp4_experts() -> bool:
    enabled = get_ascend_config().enable_mxfp4_expert_gmm
    if enabled and not get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP4):
        raise NotImplementedError(
            "Packed MXFP4 experts for Mistral 5 Nano require native MXFP4 hardware support. "
            "Disable enable_mxfp4_expert_gmm to load the same checkpoint in BF16 on this device."
        )
    return enabled


class AscendMistral5NanoForCausalLM(mistral5.Mistral5ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        self.packed_mxfp4 = use_packed_mxfp4_experts()
        self.config = config = vllm_config.model_config.hf_text_config
        self.quant_config = vllm_config.quant_config
        self.model = NanoModel(vllm_config, maybe_prefix(prefix, "model"))
        self.lm_head = mistral5.ParallelLMHead(
            config.vocab_size, config.hidden_size, prefix=maybe_prefix(prefix, "lm_head")
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = AscendMistral5LogitsProcessor(
            config.vocab_size, soft_cap=getattr(config, "softmax_tanh_gating", None)
        )
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        self._packed_experts_ready = False
        self._init_moe_metadata()

    def _init_moe_metadata(self):
        # TP-only grouped experts have no FusedMoE expert map or EPLB state.
        config = self.config
        self.expert_weights = []
        self.moe_layers = [
            layer.mlp.experts for layer in self.model.layers if isinstance(layer.mlp, moe.MistralLatentMoE)
        ]
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = config.n_group
        self.num_shared_experts = config.n_shared_experts
        self.num_routed_experts = self.num_logical_experts = config.n_routed_experts
        self.num_physical_experts = self.num_local_physical_experts = config.n_routed_experts
        self.num_redundant_experts = 0

    def load_weights(self, weights):
        blocks = blocks_of_sublayers(self.config.hybrid_layer_pattern)
        return load_nano_weights(
            self, weights, lambda name: mistral5.map_mistral5_weight_name(name, blocks), self.model.sparse
        )


@torch.no_grad()
def load_nano_weights(module, weights, map_name, sparse, shared=()):
    """Stream the target or draft through the same TP expert loader and completeness checks."""
    if module._packed_experts_ready:
        raise NotImplementedError("Reloading packed MXFP4 experts requires a fresh model instance")
    packed_mxfp4 = module.packed_mxfp4
    check_finite = set()
    rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()
    loaded_experts = set()
    pending: dict[tuple[str, int], tuple[str, torch.Tensor | torch.Size]] = {}
    pending_bytes = 0
    params = dict(module.named_parameters())

    def text_weights():
        nonlocal pending_bytes
        seen = set()
        for raw_name, tensor in weights:
            name = map_name(raw_name)
            if name is None or (".indexer." in name and not sparse) or name.endswith((".qscale_weight", ".qscale_act")):
                continue
            if ".experts." not in name:
                if name in seen:
                    raise ValueError(f"Duplicate Nano text weight {raw_name}")
                seen.add(name)
                if tensor.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError(f"Expected BF16 or FP32 text weight for {raw_name}, got {tensor.dtype}")
                yield name, tensor
                continue

            prefix, suffix = name.split(".experts.")
            expert, projection, leaf = suffix.split(".")
            destination = f"{prefix}.experts.{projection}"
            index = int(expert)
            if not 0 <= index < module.num_routed_experts:
                raise ValueError(f"Invalid expert index in {raw_name}")
            key = (destination, index)
            previous = pending.get(key)
            if key in loaded_experts or leaf not in ("weight", "weight_scale") or (previous and previous[0] == leaf):
                raise ValueError(f"Unexpected or duplicate expert tensor {raw_name}")
            shard = copy_expert_shard(tensor, projection, rank, tp_size)
            is_scale = leaf == "weight_scale"
            if packed_mxfp4:
                dest = destination + "_scale" if is_scale else destination
                target = params[dest][index]
                if is_scale:
                    max_code = shard.max().item()
                    if max_code == 0xFF:
                        raise ValueError(f"Invalid E8M0 scale for {raw_name}")
                    if max_code > _MAX_E8M0_SCALE_CODE_FOR_BF16:
                        check_finite.add(key)
                    shard = shard.T.contiguous()
                if shard.shape != target.shape:
                    raise ValueError(f"Unexpected packed shape for {raw_name}: {shard.shape}")
                target.copy_(shard)
                # Mark the projection loaded only after both checkpoint tensors arrive.
                if previous is None:
                    pending[key] = (leaf, shard.shape)
                else:
                    pending.pop(key)
                    # Only 0xFD and 0xFE need the paired FP4 values to determine overflow.
                    if key in check_finite:
                        weight = params[destination][index].cpu() if is_scale else shard
                        scale = shard.T if is_scale else params[destination + "_scale"][index].cpu().T
                        dequantize_expert_shard(weight, scale.contiguous())  # Raises on BF16 overflow.
                    loaded_experts.add(key)
                continue
            target = params[destination][index]
            rows, packed_cols = shard.shape
            expanded_cols = packed_cols * (2 if leaf == "weight" else 32)
            if target.shape != (expanded_cols, rows):
                raise ValueError(f"Unexpected {leaf} shape for {raw_name}: {shard.shape}")

            if previous is None:
                if pending_bytes + shard.nbytes <= _MAX_PENDING_EXPERT_BYTES:
                    pending[key] = (leaf, shard)
                    pending_bytes += shard.nbytes
                else:
                    # The final BF16 parameter already owns storage for this
                    # projection. BF16 represents every packed byte exactly.
                    target.view(-1)[: shard.numel()].copy_(shard.view(-1))
                    pending[key] = (leaf, shard.shape)
                continue

            _, other = pending.pop(key)
            if isinstance(other, torch.Size):
                other = target.view(-1)[: other.numel()].to(device="cpu", dtype=torch.uint8).view(other)
            else:
                pending_bytes -= other.nbytes
            weight, scale = (shard, other) if leaf == "weight" else (other, shard)
            target.copy_(dequantize_expert_shard(weight, scale))
            loaded_experts.add(key)

    loaded = AutoWeightsLoader(module).load_weights(text_weights(), mapper=module._packed_weights_mapper())
    expected = module.num_moe_layers * module.num_routed_experts * 2
    if pending or len(loaded_experts) != expected:
        raise ValueError(f"Incomplete Nano expert checkpoint: loaded {len(loaded_experts)} of {expected} projections")
    loaded.update(name for name, _ in loaded_experts)
    if packed_mxfp4:
        loaded.update(name + "_scale" for name, _ in loaded_experts)
    # Pixtral consumes the inner loader's result, so the outer default loader
    # cannot detect missing parameters or a partially filled QKV/conv stack.
    loaded.update(shared)
    missing = params.keys() - loaded
    for name, layer in module.named_modules():
        if isinstance(layer, StackedColumnParallelLinear):
            missing.update(f"{name}.{shard}" for shard in layer.pop_missing_shards())
    if missing:
        raise ValueError(f"Incomplete Nano text checkpoint, missing {sorted(missing)[:8]}")
    if packed_mxfp4:
        module._packed_experts_ready = True
    return loaded
