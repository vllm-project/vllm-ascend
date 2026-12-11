# 🕒 v2 · 2026-12-09 09:35 · dsh-agent ｜ 变更：r38 通用化：模型名从「if 链分支」降级为「别名表」，未知架构走能力探测 + 通用基类兜底（不 raise） ｜ 上一版：v1（按模型名 if 链）

"""DBO 模板选择：按**能力**选，不按模型名（面向 Ascend NPU 的通用 DBO）。

r38（用户裁定：通用 DBO 不该为单一模型服务）把三件事拆开：

1. `_ARCH_ALIASES`：历史兼容别名（架构名 → 模板族）。**只是别名表**——新增模型
   不需要动核心逻辑，最多加一行；没有别名也能工作。
2. `_probe_family()`：能力探测，只看 config 里**有没有某些键**（是否有压缩
   ratio / 稀疏 indexer / MoE 专家），不看模型名。
3. `select_dbo_templates()`：别名命中 → 用别名；未命中 → 用探测结果；都不确定 →
   返回通用基类 `UbatchOverlapBaseTemplate`（无模型假设）并打一条 INFO。

任何情况下都不 raise：模板选错只会少重叠，不该让引擎起不来。

> 边界：本文件是**唯一**允许出现模型架构名的地方（别名表）。通用核其余文件
> （`worker/*`、`dbo/recorder.py`、`dbo/overlap_templates/base.py`）不许出现模型名、
> 层号、top-k、compress_ratio 等模型特定量——由 `CHECK-generic.py` 在构建期拦。
"""

from vllm_ascend.dbo.overlap_templates.bailing_moe_v25 import (
    BailingMoEV25AllgatherTemplate,
    BailingMoEV25AlltoallTemplate,
)
from vllm_ascend.dbo.overlap_templates.base import UbatchOverlapBaseTemplate
from vllm_ascend.dbo.overlap_templates.deepseek import DeepseekAllgatherTemplate, DeepseekAlltoallTemplate
from vllm_ascend.dbo.overlap_templates.glm4_moe import Glm4MoEAllgatherTemplate, Glm4MoEAlltoallTemplate
from vllm_ascend.dbo.overlap_templates.glm_moe_dsa import GlmMoeDsaAllgatherTemplate, GlmMoeDsaAlltoallTemplate
from vllm_ascend.dbo.overlap_templates.qwen3_dense import QwenDenseAllgatherTemplate, QwenDenseAlltoallTemplate
from vllm_ascend.dbo.overlap_templates.qwen3_moe import QwenMoEAllgatherTemplate, QwenMoEAlltoallTemplate
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

# 兼容别名：架构名 → 模板族。**只能出现在这里**（构建期 CHECK-generic 校验）。
_ARCH_ALIASES = {
    "DeepseekV2ForCausalLM": "deepseek",
    "DeepseekV3ForCausalLM": "deepseek",
    "DeepseekV4ForCausalLM": "deepseek",  # 本机 V4-Flash 走 DSA，通信形态同为 AllGather
    "GlmMoeDsaForCausalLM": "glm_moe_dsa",  # MLA + MoE，与 DeepSeek V2/V3 同构
    "Qwen3MoeForCausalLM": "qwen_moe",
    "Glm4MoeForCausalLM": "glm4_moe",
    "BailingMoeV2_5ForCausalLM": "bailing_moe_v25",
    "Qwen3ForCausalLM": "qwen_dense",
}

# 模板族 → (alltoall 版, allgather 版)
_TEMPLATES = {
    "deepseek": (DeepseekAlltoallTemplate, DeepseekAllgatherTemplate),
    "glm_moe_dsa": (GlmMoeDsaAlltoallTemplate, GlmMoeDsaAllgatherTemplate),
    "qwen_moe": (QwenMoEAlltoallTemplate, QwenMoEAllgatherTemplate),
    "glm4_moe": (Glm4MoEAlltoallTemplate, Glm4MoEAllgatherTemplate),
    "bailing_moe_v25": (BailingMoEV25AlltoallTemplate, BailingMoEV25AllgatherTemplate),
    "qwen_dense": (QwenDenseAlltoallTemplate, QwenDenseAllgatherTemplate),
}


def _uses_alltoall() -> bool:
    """通信形态由**硬件**决定（A3 走 alltoall，其余 allgather），不看模型名。"""
    try:
        return get_ascend_device_type() in {AscendDeviceType.A3}
    except Exception:  # noqa: BLE001
        return False


def _has(obj, name: str) -> bool:
    try:
        return obj is not None and getattr(obj, name, None) is not None
    except Exception:  # noqa: BLE001
        return False


def probe_family(model_config) -> str | None:
    """能力探测：只看 config 的**形状**，不看模型名（未知架构也能落到这里）。"""
    try:
        hf = getattr(model_config, "hf_config", None)
        text = getattr(model_config, "hf_text_config", hf)
        # 压缩 KV（MLA + compressor）/ 稀疏 indexer ⇒ DeepSeek 系通信形态
        if _has(text, "compress_ratios") or _has(hf, "compress_ratios") or _has(text, "index_topk"):
            return "deepseek"
        # MoE（专家数/共享专家/MoE 中间维任一存在）
        if (
            _has(text, "n_routed_experts")
            or _has(text, "num_experts")
            or _has(text, "moe_intermediate_size")
            or _has(text, "num_local_experts")
        ):
            return "qwen_moe"
        return None
    except Exception:  # noqa: BLE001
        return None


def select_dbo_templates(vllm_config):
    """选择 DBO 重叠模板；**永不 raise**，认不出就回通用基类。"""
    model_config = getattr(vllm_config, "model_config", None)
    architectures = getattr(getattr(model_config, "hf_config", None), "architectures", []) or []
    family = None
    for arch in architectures:
        family = _ARCH_ALIASES.get(str(arch))
        if family:
            break
    probed = family is None
    if family is None:
        family = probe_family(model_config)
    if family in _TEMPLATES:
        alltoall_cls, allgather_cls = _TEMPLATES[family]
        return alltoall_cls() if _uses_alltoall() else allgather_cls()
    if probed:
        try:
            from vllm.logger import logger

            logger.info(
                "DBO: 未识别的模型架构 %s，能力探测也未命中 ⇒ 使用通用基类模板"
                "（不假设 MLA/MoE/DSA；如需要模型级重叠，请在 _ARCH_ALIASES 里登记别名）",
                architectures,
            )
        except Exception:  # noqa: BLE001
            pass
    return UbatchOverlapBaseTemplate()
