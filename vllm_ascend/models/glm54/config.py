# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import TYPE_CHECKING

import torch
from transformers import GlmMoeDsaConfig, PreTrainedConfig
from vllm.config import CUDAGraphMode, KVTransferConfig
from vllm.model_executor.models.config import VerifyAndUpdateConfig
from vllm.transformers_utils.model_arch_config_convertor import ModelArchConfigConvertorBase

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.hisparse.utils import is_hisparse_enabled
from vllm_ascend.models.glm54.layout import Glm54Layout, expand_glm54_config, map_quantization_layers

GLM54_INDEX_TOPK = 2048
GLM54_MTP_TYPE = "glm_loop_mtp"


def _validate_loop_config(config) -> Glm54Layout:
    layout = Glm54Layout.from_config(config)
    coda = getattr(config, "loop_coda_layers", None)
    if type(coda) is not int or layout.first_loop_end + coda != layout.physical_layers:
        raise ValueError("GLM-5.4 physical layers must equal prelude + loop + coda")
    window = getattr(config, "loop_swa_window", None)
    if type(window) is not int or window <= 0:
        raise ValueError("GLM-5.4 requires a positive integer window size")
    if config.index_topk != GLM54_INDEX_TOPK:
        raise ValueError(f"GLM-5.4 requires index_topk={GLM54_INDEX_TOPK}")
    if config.n_group != 1 or config.topk_group != 1 or not config.norm_topk_prob:
        raise ValueError("GLM-5.4 requires a single expert group with normalized Top-K weights")
    if not config.q_lora_rank or config.qk_rope_head_dim <= 0 or config.qk_rope_head_dim % 2:
        raise ValueError("GLM-5.4 requires Q-LoRA and a positive even qk_rope_head_dim")
    if (
        config.position_embedding_type != "mrope-interleave"
        or not config.rope_interleave
        or not config.indexer_rope_interleave
    ):
        raise ValueError("GLM-5.4 requires interleaved MRoPE for attention and indexers")
    rope = config.rope_parameters or {}
    if rope.get("rope_type") != "default" or rope.get("partial_rotary_factor", 1.0) != 1.0:
        raise ValueError("GLM-5.4 requires default RoPE over the full qk_rope_head_dim")
    sections = rope.get("mrope_section")
    if (
        not isinstance(sections, (list, tuple))
        or len(sections) != 3
        or any(type(width) is not int or width <= 0 for width in sections)
        or sum(sections) * 2 != config.qk_rope_head_dim
    ):
        raise ValueError("GLM-5.4 mrope_section requires three positive widths totaling qk_rope_head_dim / 2")
    return layout


class GlmLoopTextConfig(GlmMoeDsaConfig):
    model_type = "glm_loop_text"
    base_config_key = "text_config"
    ignore_keys_at_rope_validation = {"mrope_section"}

    if TYPE_CHECKING:
        rope_parameters: dict | None
        indexer_types: list[str] | None
        mlp_layer_types: list[str] | None
        first_k_dense_replace: int

    loop_prelude_layers: int = 26
    loop_layers: int = 28
    loop_cycles: int = 2
    loop_coda_layers: int = 24
    loop_swa_window: int = 128
    num_nextn_predict_layers: int = 1
    position_embedding_type: str = "mrope-interleave"
    rope_interleave: bool = True
    indexer_rope_interleave: bool = True

    @staticmethod
    def get_ascend_mla_backends():
        from vllm.config import get_current_vllm_config_or_none

        if is_hisparse_enabled(get_current_vllm_config_or_none()):
            from vllm_ascend.models.glm54.attention import Glm54HiSparseIndexerBackend, Glm54HiSparseSFABackend

            return Glm54HiSparseSFABackend, Glm54HiSparseIndexerBackend

        from vllm_ascend.models.glm54.attention import Glm54IndexerBackend, Glm54SFABackend

        return Glm54SFABackend, Glm54IndexerBackend

    def get_quant_config_mapper(self):
        from vllm_ascend.models.glm54.quantization import Glm54QuantConfigMapper, get_mtp_weights_mapper

        if self.model_type == GLM54_MTP_TYPE:
            return get_mtp_weights_mapper()
        return Glm54QuantConfigMapper(layout=Glm54Layout.from_config(self))

    def __post_init__(self, **kwargs):
        kwargs.pop("swiglu_limit", None)
        kwargs.setdefault("scoring_func", "sigmoid")
        kwargs.setdefault("topk_method", "noaux_tc")
        kwargs.setdefault("moe_router_dtype", "float32")
        if self.rope_parameters is None and kwargs.get("rope_scaling") is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 1_000_000, "mrope_section": [8, 12, 12]}
        physical = kwargs.get("loop_physical_num_hidden_layers", self.num_hidden_layers)
        if self.indexer_types is None:
            self.indexer_types = ["full"] * physical
        if self.mlp_layer_types is None:
            dense = min(self.first_k_dense_replace, physical)
            self.mlp_layer_types = ["dense"] * dense + ["sparse"] * (physical - dense)
        super().__post_init__(**kwargs)
        _validate_loop_config(self)
        if (
            len(self.indexer_types) != physical
            or self.indexer_types[0] != "full"
            or any(kind not in ("full", "shared") for kind in self.indexer_types)
        ):
            raise ValueError("GLM-5.4 requires one full/shared indexer entry per physical layer, starting with full")
        self.index_topk_pattern = "".join("F" if kind == "full" else "S" for kind in self.indexer_types)
        dense = next((i for i, kind in enumerate(self.mlp_layer_types) if kind != "dense"), len(self.mlp_layer_types))
        if list(self.mlp_layer_types) != ["dense"] * dense + ["sparse"] * (physical - dense):
            raise ValueError("GLM-5.4 requires a dense prefix followed by MoE layers")
        if dense > self.loop_prelude_layers:
            raise ValueError("GLM-5.4 requires the shared loop region to follow the dense prefix")
        self.first_k_dense_replace = dense


class GlmLoopVisionConfig(PreTrainedConfig):
    model_type = "glm_loop_vision"
    base_config_key = "vision_config"
    default_rope_type = "axial"
    attribute_map = {"num_attention_heads": "num_heads"}

    depth: int = 24
    hidden_size: int = 1024
    hidden_act: str = "silu"
    attention_bias: bool = True
    attention_dropout: float = 0.0
    num_heads: int = 16
    in_channels: int = 3
    image_size: int | list[int] | tuple[int, int] = 336
    patch_size: int | list[int] | tuple[int, int] = 14
    rms_norm_eps: float = 1e-5
    spatial_merge_size: int = 2
    temporal_patch_size: int | list[int] | tuple[int, int] = 2
    out_hidden_size: int = 1536
    intermediate_size: int = 4096
    initializer_range: float = 0.02
    rope_parameters: dict | None = None
    projection_intermediate_size: int = 10240

    def __post_init__(self, **kwargs):
        kwargs.pop("swiglu_limit", None)
        super().__post_init__(**kwargs)


class GlmLoopConfig(PreTrainedConfig):
    model_type = "glm_loop"
    sub_configs = {"text_config": GlmLoopTextConfig, "vision_config": GlmLoopVisionConfig}
    keys_to_ignore_at_inference = ["past_key_values"]

    image_token_id: int = 154854
    video_token_id: int = 154855
    image_start_token_id: int = 154830
    image_end_token_id: int = 154831
    video_start_token_id: int = 154832
    video_end_token_id: int = 154833
    tie_word_embeddings: bool = False

    def __post_init__(self, text_config=None, vision_config=None, **kwargs):
        super().__post_init__(**kwargs)
        self.text_config = (
            GlmLoopTextConfig(**(text_config or {}))
            if text_config is None or isinstance(text_config, dict)
            else text_config
        )
        # Core HiSparse validation and sparse metadata read the outer config.
        self.index_topk = self.text_config.index_topk
        self.vision_config = (
            GlmLoopVisionConfig(**(vision_config or {}))
            if vision_config is None or isinstance(vision_config, dict)
            else vision_config
        )


GLM54_TARGET_TYPES = (GlmLoopConfig.model_type, GlmLoopTextConfig.model_type)


class Glm54Architecture(ModelArchConfigConvertorBase):
    def is_deepseek_mla(self):
        return True


class Glm54MTPArchitecture(Glm54Architecture):
    def get_num_hidden_layers(self) -> int:
        return self.hf_text_config.num_nextn_predict_layers


def get_glm54_mtp_config(config: PreTrainedConfig) -> GlmLoopTextConfig:
    """Keep the MTP checkpoint offset physical, even after the target expands its loop."""
    text = deepcopy(config.get_text_config())
    n_predict = getattr(text, "num_nextn_predict_layers", 0)
    if type(n_predict) is not int or n_predict != 1:
        raise ValueError("GLM-5.4 MTP requires num_nextn_predict_layers == 1")
    quant = getattr(config, "quantization_config", None) or getattr(text, "quantization_config", None)
    if hasattr(text, "loop_physical_num_hidden_layers"):
        if quant:
            quant = map_quantization_layers(quant, Glm54Layout.from_config(text), expand=False)
        text.num_hidden_layers = text.loop_physical_num_hidden_layers
        del text.loop_physical_num_hidden_layers
    if quant:
        text.quantization_config = _map_quantization_config(quant, "model.")
    text.model_type = GLM54_MTP_TYPE
    text.architectures = ["GlmLoopMTPModel"]
    text.n_predict = n_predict
    return text


def _map_quantization_config(quant, language_prefix):
    quant = deepcopy(quant)
    block = quant.get("weight_block_size")
    if quant.get("quant_method") == "mxfp8" and block is not None and list(block) != [1, 32]:
        raise ValueError("GLM-5.4 MXFP8 requires weight_block_size [1, 32]")
    for key in ("modules_to_not_convert", "ignored_layers"):
        if key in quant:
            names = []
            for name in quant[key]:
                for source in ("model.language_model.", "language_model.model."):
                    if name.startswith(source):
                        name = language_prefix + name[len(source) :]
                        break
                names.append(name.replace(".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."))
            quant[key] = names
    if quant.get("quant_method") == "mxfp8" and not quant.get("ignored_layers") and quant.get("modules_to_not_convert"):
        quant["ignored_layers"] = [*quant["modules_to_not_convert"], "lm_head", "*.head"]
    return quant


class Glm54ModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config):
        text = model_config.hf_text_config
        layout = _validate_loop_config(text)
        already_expanded = hasattr(text, "loop_physical_num_hidden_layers")
        expand_glm54_config(text, layout)
        prefix = "language_model.model." if model_config.hf_config is not text else "model."
        for config in (model_config.hf_config, text):
            quant = getattr(config, "quantization_config", None)
            if isinstance(quant, dict):
                if config is not text and not already_expanded:
                    quant = map_quantization_layers(quant, layout, expand=True)
                config.quantization_config = _map_quantization_config(quant, prefix)
        model_config.model_arch_config = model_config.get_model_arch_config()

    @staticmethod
    def verify_and_update_config(vllm_config):
        validate_glm54_config(vllm_config)


def _validate_hisparse_role(transfer: KVTransferConfig) -> None:
    roles = {transfer.kv_connector: transfer.kv_role}
    if transfer.kv_connector == "MultiConnector":
        roles = {c.get("kv_connector"): c.get("kv_role") for c in transfer.kv_connector_extra_config["connectors"]}
    pd_decode = any(roles.get(name) == "kv_consumer" for name in ("MooncakeConnectorV2", "MooncakePullConnector"))
    role = roles["HiSparseConnector"]
    if role != "kv_both" and not (pd_decode and role == "kv_consumer"):
        raise ValueError("GLM-5.4 local HiSparse requires kv_both")


def uses_catlass_producer(vllm_config) -> bool:
    """Select resident CATLASS only for a pure Mooncake V2 prefill producer."""
    transfer = vllm_config.kv_transfer_config
    return (
        transfer is not None
        and vllm_config.cache_config.cache_dtype == "fp8"
        and getattr(vllm_config.attention_config, "indexer_kv_dtype", None) == "mxfp8"
        and transfer.has_connector("MooncakeConnectorV2")
        # Core derives both roles from the children of a MultiConnector.
        and transfer.is_kv_producer
        and not transfer.is_kv_consumer
    )


def _validate_catlass_producer(vllm_config, text):
    transfer = vllm_config.kv_transfer_config
    if transfer.kv_connector == "MultiConnector":
        names = transfer.connector_names()
        if names.count("MooncakeConnectorV2") != 1 or any(
            name not in ("MooncakeConnectorV2", "AscendStoreConnector") for name in names
        ):
            raise ValueError("GLM-5.4 requires one MooncakeConnectorV2 producer and optional AscendStoreConnector")
    if (
        not vllm_config.model_config.enforce_eager
        or vllm_config.parallel_config.decode_context_parallel_size != 1
        or vllm_config.cache_config.block_size != 128
        or text.loop_swa_window != 128
        or (text.kv_lora_rank, text.qk_rope_head_dim) != (512, 64)
        or text.num_attention_heads // vllm_config.parallel_config.tensor_parallel_size not in (8, 64)
    ):
        raise ValueError(
            "GLM-5.4 CATLASS producer requires eager FP8 KV, MXFP8 indexer, DCP=1, 128-token pages and window, "
            "latent512/RoPE64 and 8 or 64 local heads"
        )


def validate_glm54_config(vllm_config):
    model = vllm_config.model_config
    config = getattr(model, "hf_text_config", model.hf_config)
    layout = _validate_loop_config(config)
    parallel = vllm_config.parallel_config
    if parallel.pipeline_parallel_size != 1:
        raise ValueError("GLM-5.4 currently requires PP=1")
    if config.num_attention_heads % parallel.tensor_parallel_size:
        raise ValueError("GLM-5.4 attention heads must be divisible by TP size")
    if not model.enforce_eager and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
        raise ValueError("GLM-5.4 supports eager and FULL_DECODE_ONLY execution")
    quant = vllm_config.quant_config
    supported_quantization = ("fp8", "mxfp8", "modelopt_mxfp8", "ascend")
    if quant is not None and getattr(quant, "get_name", lambda: "")() not in supported_quantization:
        raise ValueError("GLM-5.4 supports native FP8/MXFP8 or Ascend quantization")
    cache_dtype = vllm_config.cache_config.cache_dtype
    if cache_dtype not in ("auto", "bfloat16", "fp8", "int8"):
        raise ValueError("GLM-5.4 two-bank attention supports BF16, FP8 and INT8 KV")
    if getattr(getattr(vllm_config, "attention_config", None), "indexer_kv_dtype", None) == "mxfp8":
        if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.FP8_OPTIMIZED:
            raise ValueError("GLM-5.4 MXFP8 indexer KV requires Ascend 950")
        if (config.index_n_heads, config.index_head_dim) != (32, 128):
            raise ValueError("GLM-5.4 MXFP8 indexer KV requires 32 heads of width 128")
    if cache_dtype == "int8":
        if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.STANDARD:
            raise ValueError("GLM-5.4 INT8 KV requires the standard device adaptor")
        if (config.kv_lora_rank, config.qk_rope_head_dim) != (512, 64):
            raise ValueError("GLM-5.4 INT8 KV requires latent512/RoPE64")
    if model.dtype != torch.bfloat16:
        raise ValueError("GLM-5.4 requires BF16")
    spec = vllm_config.speculative_config
    if spec is not None and getattr(spec, "method", None) != "mtp":
        raise ValueError("GLM-5.4 only supports speculative decoding with method='mtp'")
    transfer = vllm_config.kv_transfer_config
    # Core infers HiSparseConfig from a local connector after the model hook.
    local_hisparse = transfer is not None and transfer.has_connector("HiSparseConnector")
    if local_hisparse or is_hisparse_enabled(vllm_config):
        if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
            raise ValueError("GLM-5.4 local HiSparse requires PCP=1 and DCP=1")
        if transfer is not None and not transfer.has_connector("HiSparseConnector"):
            raise ValueError("GLM-5.4 local HiSparse or PD decode requires HiSparseConnector")
        if transfer is not None:
            _validate_hisparse_role(transfer)
        # With prefix caching, Core adds Indexer offload after this hook
        # without restoring the corresponding loop window.
        if (
            transfer is None
            and vllm_config.cache_config.enable_prefix_caching
            and getattr(vllm_config.attention_config.hisparse_config, "auto_total_host_mem_gib", None) is not None
        ):
            raise ValueError(
                "GLM-5.4 HiSparse does not support auto_total_host_mem_gib with prefix caching. "
                "Configure HiSparseConnector with host_pool_gib instead."
            )
        if cache_dtype not in ("int8", "fp8"):
            raise ValueError("GLM-5.4 HiSparse requires packed C8 KV")
    elif uses_catlass_producer(vllm_config):
        _validate_catlass_producer(vllm_config, config)
    elif transfer is not None and transfer.kv_connector in ("MooncakeConnectorV2", "MooncakePullConnector"):
        if transfer.is_kv_producer == transfer.is_kv_consumer:
            raise ValueError("GLM-5.4 PD requires exactly one KV transfer role")
    elif transfer is not None and transfer.kv_connector not in (
        "MultiConnector",
        "AscendStoreConnector",
        "MooncakeConnectorStoreV1",
    ):
        raise ValueError("GLM-5.4 text generation requires colocated KV cache")
    if getattr(parallel, "enable_dbo", False):
        raise ValueError("GLM-5.4 does not support DBO")
    if getattr(config, "llama_4_scaling", None) is not None:
        raise ValueError("GLM-5.4 does not support llama_4_scaling")
    return layout
