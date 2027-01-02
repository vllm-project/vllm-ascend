"""MkDocs hook for bilingual page, section, and link titles.

The English and Chinese sites share the mappings below. ``DOCS_LANG``
selects the active language and defaults to ``en``.

``TITLES`` maps page source paths to titles. Other pages use MkDocs' usual
title lookup, which can use the first Markdown H1. For the Chinese site,
``tools/generate_zh_docs.py`` translates those headings using ``.po`` files.

``NAV_TITLES`` translates section and link labels from ``mkdocs.yml``.
Sections and links without a translation keep their configured labels.
"""

import os

# ``TITLES`` is a path-keyed lookup: entry order is not significant and does
# not mirror the nav order in ``mkdocs.yml``.
TITLES = {
    "community/contributors.md": {"en": "Contributors", "zh": "贡献者"},
    "community/governance.md": {"en": "Governance", "zh": "治理"},
    "community/index.md": {"en": "Overview", "zh": "概览"},
    "community/issue-workflow-guidelines.md": {"en": "Issue Workflow Guidelines", "zh": "Issue 工作流指南"},
    "community/slash-commands.md": {"en": "Slash Commands", "zh": "Slash 命令"},
    "community/user_stories/llamafactory.md": {"en": "LLaMA-Factory", "zh": "LLaMA-Factory"},
    "community/versioning_policy.md": {"en": "Versioning Policy", "zh": "版本策略"},
    "developer_guide/Design_Documents/ACL_Graph.md": {"en": "ACL Graph", "zh": "ACL 图"},
    "developer_guide/Design_Documents/KV_Cache_Pool_Guide.md": {
        "en": "KV Cache Pool Guide",
        "zh": "KV Cache 池指南",
    },
    "developer_guide/Design_Documents/ModelRunner_prepare_inputs.md": {
        "en": "ModelRunner Prepare Inputs",
        "zh": "ModelRunner 输入准备",
    },
    "developer_guide/Design_Documents/add_custom_aclnn_op.md": {
        "en": "Add Custom ACLNN Op",
        "zh": "添加自定义 ACLNN 算子",
    },
    "developer_guide/Design_Documents/context_parallel.md": {"en": "Context Parallel", "zh": "上下文并行"},
    "developer_guide/Design_Documents/cpu_binding.md": {"en": "CPU Binding", "zh": "CPU 绑定"},
    "developer_guide/Design_Documents/disaggregated_prefill.md": {
        "en": "Disaggregated Prefill",
        "zh": "分离式预填充",
    },
    "developer_guide/Design_Documents/kvpp.md": {"en": "KVPP Design", "zh": "KVPP 设计方案"},
    "developer_guide/Design_Documents/model_runner_v2_eplb.md": {
        "en": "Model Runner V2 EPLB Architecture",
        "zh": "Model Runner V2 EPLB 架构",
    },
    "developer_guide/Design_Documents/npugraph_ex.md": {"en": "NPUGraph Ex", "zh": "NPUGraph 扩展"},
    "developer_guide/Design_Documents/patch.md": {"en": "Patch", "zh": "补丁"},
    "developer_guide/Design_Documents/quantization.md": {"en": "Quantization", "zh": "量化"},
    "developer_guide/contribution/code_style.md": {"en": "Code style", "zh": "代码风格"},
    "developer_guide/contribution/contributing_tilelang_operators.md": {
        "en": "Contributing TileLang operators",
        "zh": "TileLang 算子贡献指南",
    },
    "developer_guide/contribution/ci.md": {"en": "How CI works", "zh": "CI 工作原理"},
    "developer_guide/contribution/ci_profiling.md": {
        "en": "Profile from a PR comment",
        "zh": "通过 PR 评论采集性能数据",
    },
    "developer_guide/contribution/dependency_version_management.md": {
        "en": "Dependency version management",
        "zh": "依赖版本管理",
    },
    "developer_guide/contribution/doc_writing.md": {"en": "Writing documentation", "zh": "编写文档"},
    "developer_guide/contribution/e2e_ci_test.md": {"en": "Run E2E tests on a PR", "zh": "在 PR 上运行 E2E 测试"},
    "developer_guide/contribution/editing_agent_instructions.md": {
        "en": "Editing agent instructions",
        "zh": "编辑智能体指令",
    },
    "developer_guide/contribution/multi_node_test.md": {"en": "Multi-node CI tests", "zh": "多节点 CI 测试"},
    "developer_guide/contribution/nightly_ci_test.md": {
        "en": "Nightly and weekly CI tests",
        "zh": "夜间与每周 CI 测试",
    },
    "developer_guide/contribution/operator_quality_bar.md": {
        "en": "Operator contribution quality bar",
        "zh": "算子贡献质量标准",
    },
    "developer_guide/contribution/pull_requests.md": {"en": "Submit a pull request", "zh": "提交 Pull Request"},
    "developer_guide/contribution/setup.md": {"en": "Set up a development environment", "zh": "搭建开发环境"},
    "developer_guide/contribution/testing.md": {"en": "Write and run tests", "zh": "编写与运行测试"},
    "developer_guide/Design_Documents/tilelang_jit_warmup.md": {
        "en": "TileLang JIT warmup on Ascend",
        "zh": "昇腾 TileLang JIT 预热",
    },
    "developer_guide/evaluation/using_ais_bench.md": {"en": "Using AISBench", "zh": "使用 AISBench"},
    "developer_guide/evaluation/using_evalscope.md": {"en": "Using EvalScope", "zh": "使用 EvalScope"},
    "developer_guide/evaluation/using_lm_eval.md": {"en": "Using lm_eval", "zh": "使用 lm_eval"},
    "developer_guide/evaluation/using_opencompass.md": {"en": "Using OpenCompass", "zh": "使用 OpenCompass"},
    "developer_guide/index.md": {"en": "Overview", "zh": "概览"},
    "developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md": {
        "en": "KV Cache Pool Troubleshooting",
        "zh": "KV 缓存池故障定位指南",
    },
    "developer_guide/performance_and_debug/msprobe_guide.md": {"en": "msprobe Guide", "zh": "msprobe 指南"},
    "developer_guide/performance_and_debug/optimization_and_tuning.md": {
        "en": "Optimization and Tuning",
        "zh": "优化与调优",
    },
    "developer_guide/performance_and_debug/performance_benchmark.md": {
        "en": "Performance Benchmark",
        "zh": "性能基准测试",
    },
    "developer_guide/performance_and_debug/service_profiling_guide.md": {
        "en": "Service Profiling Guide",
        "zh": "服务性能分析指南",
    },
    "faqs.md": {"en": "FAQs", "zh": "常见问题"},
    "getting_started/overview.md": {"en": "Overview", "zh": "概览"},
    "index.md": {"en": "Home", "zh": "首页"},
    "getting_started/installation.md": {"en": "Installation", "zh": "安装指南"},
    "getting_started/quick_start.md": {"en": "Quick Start", "zh": "快速开始"},
    "tutorials/features/pd_colocated_mooncake_multi_instance.md": {
        "en": "PD Colocated (Mooncake, Multi-Instance)",
        "zh": "PD 共置（Mooncake，多实例）",
    },
    "tutorials/features/pd_disaggregation_mooncake_multi_node.md": {
        "en": "PD Disaggregation (Mooncake, Multi Node)",
        "zh": "PD 分离（Mooncake，多节点）",
    },
    "tutorials/features/pd_disaggregation_mooncake_single_node.md": {
        "en": "PD Disaggregation (Mooncake, Single Node)",
        "zh": "PD 分离（Mooncake，单节点）",
    },
    "tutorials/features/ray.md": {"en": "Ray", "zh": "Ray"},
    "tutorials/models/Cohere-Transcribe.md": {"en": "Cohere Transcribe", "zh": "Cohere Transcribe"},
    "tutorials/models/DeepSeek-R1.md": {"en": "DeepSeek-R1", "zh": "DeepSeek-R1"},
    "tutorials/models/DeepSeek-V3.1.md": {"en": "DeepSeek-V3 & 3.1", "zh": "DeepSeek-V3 & 3.1"},
    "tutorials/models/DeepSeek-V3.2.md": {"en": "DeepSeek-V3.2", "zh": "DeepSeek-V3.2"},
    "tutorials/models/DeepSeek-V4-Flash.md": {"en": "DeepSeek-V4-Flash", "zh": "DeepSeek-V4-Flash"},
    "tutorials/models/DeepSeek-V4.1-Flash.md": {
        "en": "DeepSeek-V4.1-Flash",
        "zh": "DeepSeek-V4.1-Flash",
    },
    "tutorials/models/DeepSeek-V4-Pro.md": {"en": "DeepSeek-V4-Pro", "zh": "DeepSeek-V4-Pro"},
    "tutorials/models/DeepSeekOCR2.md": {"en": "DeepSeek-OCR-2", "zh": "DeepSeek-OCR-2"},
    "tutorials/models/Dots3-Note.md": {"en": "Dots3 Note", "zh": "Dots3 Note"},
    "tutorials/models/Gemma4.md": {"en": "Gemma4", "zh": "Gemma4"},
    "tutorials/models/GLM4.x.md": {"en": "GLM-4.x(4.5/4.6/4.7)", "zh": "GLM-4.x(4.5/4.6/4.7)"},
    "tutorials/models/GLM5.2.md": {"en": "GLM-5.2 & GLM-5.3", "zh": "GLM-5.2 & GLM-5.3"},
    "tutorials/models/GLM5.3-Flash.md": {"en": "GLM-5.3-Flash", "zh": "GLM-5.3-Flash"},
    "tutorials/models/GLM5.4.md": {"en": "GLM-5.4 (Experimental)", "zh": "GLM-5.4 (实验性支持)"},
    "tutorials/models/GLM5.md": {"en": "GLM-5 & GLM-5.1", "zh": "GLM-5 & GLM-5.1"},
    "tutorials/models/Hunyuan-A13B-Instruct.md": {"en": "Hunyuan-A13B-Instruct", "zh": "Hunyuan-A13B-Instruct"},
    "tutorials/models/Hy3-preview.md": {"en": "Hy3-preview", "zh": "Hy3-preview"},
    "tutorials/models/Hy4-preview.md": {"en": "Hy4-preview (Experimental)", "zh": "Hy4-preview (实验性支持)"},
    "tutorials/models/Hy4.md": {"en": "Hy4 (Experimental)", "zh": "Hy4 (实验性支持)"},
    "tutorials/models/HY4.1-Flash.md": {
        "en": "Hy4.1-Flash",
        "zh": "Hy4.1-Flash",
    },
    "tutorials/models/HY4-Flash.md": {
        "en": "Hy4-Flash",
        "zh": "Hy4-Flash",
    },
    "tutorials/models/InternVL3.5.md": {"en": "InternVL3.5(38B/241B-A28B)", "zh": "InternVL3.5(38B/241B-A28B)"},
    "tutorials/models/Kimi-K2-Thinking.md": {"en": "Kimi-K2-Thinking", "zh": "Kimi-K2-Thinking"},
    "tutorials/models/Kimi-K2.5.md": {"en": "Kimi-K2.5", "zh": "Kimi-K2.5"},
    "tutorials/models/Kimi-K2.6.md": {"en": "Kimi-K2.6", "zh": "Kimi-K2.6"},
    "tutorials/models/Kimi-K3.md": {"en": "Kimi-K3", "zh": "Kimi-K3"},
    "tutorials/models/LLaVA-OneVision-Qwen2-0.5B-OV.md": {
        "en": "LLaVA-OneVision-Qwen2-0.5B-OV",
        "zh": "LLaVA-OneVision-Qwen2-0.5B-OV",
    },
    "tutorials/models/MiniMax-M2.md": {"en": "MiniMax-M2", "zh": "MiniMax-M2"},
    "tutorials/models/MiniMax-M3.md": {"en": "MiniMax-M3", "zh": "MiniMax-M3"},
    "tutorials/models/MiniMax-M3.1-Flash.md": {
        "en": "MiniMax-M3.1-Flash",
        "zh": "MiniMax-M3.1-Flash",
    },
    "tutorials/models/Minitron-8B-Base.md": {"en": "Minitron-8B-Base", "zh": "Minitron-8B-Base"},
    "tutorials/models/Mistral-Large-4.md": {
        "en": "Mistral Large 4 (Experimental)",
        "zh": "Mistral Large 4 (实验性支持)",
    },
    "tutorials/models/MuseGlimmer.md": {
        "en": "Muse Glimmer 1.5 30B (Experimental)",
        "zh": "Muse Glimmer 1.5 30B (Experimental)",
    },
    "tutorials/models/Mixtral-8x7B-Instruct-v0.1.md": {
        "en": "Mixtral-8x7B-Instruct-v0.1",
        "zh": "Mixtral-8x7B-Instruct-v0.1",
    },
    "tutorials/models/PaddleOCR-VL.md": {"en": "PaddleOCR-VL", "zh": "PaddleOCR-VL"},
    "tutorials/models/Qwen-VL-Dense.md": {"en": "Qwen-VL-Dense(8B/32B)", "zh": "Qwen-VL-Dense(8B/32B)"},
    "tutorials/models/Qwen2.5-Math-RM-72B.md": {"en": "Qwen2.5-Math-RM-72B", "zh": "Qwen2.5-Math-RM-72B"},
    "tutorials/models/Qwen3-235B-A22B.md": {"en": "Qwen3-235B-A22B", "zh": "Qwen3-235B-A22B"},
    "tutorials/models/Qwen3-30B-A3B.md": {"en": "Qwen3-30B-A3B", "zh": "Qwen3-30B-A3B"},
    "tutorials/models/Qwen3-ASR-1.7B.md": {"en": "Qwen3-ASR-1.7B", "zh": "Qwen3-ASR-1.7B"},
    "tutorials/models/Qwen3-Coder-30B-A3B.md": {"en": "Qwen3-Coder-30B-A3B", "zh": "Qwen3-Coder-30B-A3B"},
    "tutorials/models/Qwen3-Dense.md": {
        "en": "Qwen3-Dense(0.6B/1.7B/4B/8B/14B/32B)",
        "zh": "Qwen3-Dense(0.6B/1.7B/4B/8B/14B/32B)",
    },
    "tutorials/models/Qwen3-Next.md": {"en": "Qwen3-Next", "zh": "Qwen3-Next"},
    "tutorials/models/Qwen3.8-Flash-Next.md": {
        "en": "Qwen3.8-Flash-Next",
        "zh": "Qwen3.8-Flash-Next",
    },
    "tutorials/models/Qwen4-35B-A3B.md": {
        "en": "Qwen4-35B-A3B",
        "zh": "Qwen4-35B-A3B",
    },
    "tutorials/models/Qwen3-Omni-30B-A3B-Thinking.md": {
        "en": "Qwen3-Omni-30B-A3B-Thinking",
        "zh": "Qwen3-Omni-30B-A3B-Thinking",
    },
    "tutorials/models/Qwen3-VL-235B-A22B-Instruct.md": {
        "en": "Qwen3-VL-235B-A22B-Instruct",
        "zh": "Qwen3-VL-235B-A22B-Instruct",
    },
    "tutorials/models/Qwen3-VL-30B-A3B-Instruct.md": {
        "en": "Qwen3-VL-30B-A3B-Instruct",
        "zh": "Qwen3-VL-30B-A3B-Instruct",
    },
    "tutorials/models/Qwen3-VL-Embedding.md": {"en": "Qwen3-VL-Embedding", "zh": "Qwen3-VL-Embedding"},
    "tutorials/models/Qwen3-VL-Reranker.md": {"en": "Qwen3-VL-Reranker", "zh": "Qwen3-VL-Reranker"},
    "tutorials/models/Rex-Omni.md": {"en": "Rex-Omni (Qwen2.5-VL-3B)", "zh": "Rex-Omni (Qwen2.5-VL-3B)"},
    "tutorials/models/rex-omni/CASE_STUDY_V2.md": {
        "en": "Case Study V2 (Chinese)",
        "zh": "吞吐优化案例 V2",
    },
    "tutorials/models/rex-omni/METHODOLOGY.md": {
        "en": "Methodology (Chinese)",
        "zh": "部署优化方法论",
    },
    "tutorials/models/rex-omni/REPORT.md": {
        "en": "Report (Chinese)",
        "zh": "部署优化报告",
    },
    "tutorials/models/SigLIP2.md": {"en": "SigLIP2", "zh": "SigLIP2"},
    "tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md": {
        "en": "Qwen3.5-27B & Qwen3.6-27B",
        "zh": "Qwen3.5-27B & Qwen3.6-27B",
    },
    "tutorials/models/Qwen3.5-Dense.md": {
        "en": "Qwen3.5-Dense (2B/4B/9B)",
        "zh": "Qwen3.5-Dense (2B/4B/9B)",
    },
    "tutorials/models/Qwen3.5-397B-A17B.md": {"en": "Qwen3.5-397B-A17B", "zh": "Qwen3.5-397B-A17B"},
    "tutorials/models/Qwen3.6-35B-A3B.md": {"en": "Qwen3.6-35B-A3B", "zh": "Qwen3.6-35B-A3B"},
    "tutorials/models/Qwen3-Embedding.md": {"en": "Qwen3-Embedding", "zh": "Qwen3-Embedding"},
    "tutorials/models/Qwen3-Reranker.md": {"en": "Qwen3-Reranker", "zh": "Qwen3-Reranker"},
    "tutorials/models/Step-5-Preview.md": {"en": "Step-5-Preview", "zh": "Step-5-Preview"},
    "tutorials/models/gpt-oss-120b.md": {"en": "gpt-oss-120b", "zh": "gpt-oss-120b"},
    "user_guide/configuration/additional_config.md": {"en": "Additional Configuration", "zh": "附加配置"},
    "user_guide/configuration/device_selection.md": {"en": "NPU Device Selection", "zh": "NPU 设备选择"},
    "user_guide/configuration/encoder_cache_manager.md": {
        "en": "Score Encoder Cache Manager",
        "zh": "Score 编码器缓存管理器",
    },
    "user_guide/configuration/env_vars.md": {"en": "Environment Variables", "zh": "环境变量"},
    "user_guide/configuration/runtime_config.md": {"en": "Runtime Configuration", "zh": "运行时配置"},
    "user_guide/configuration/unified_output_directory.md": {
        "en": "Unified Output Directory",
        "zh": "统一输出目录",
    },
    "user_guide/deployment_guide/using_mindie_motor.md": {"en": "Using MindIE Motor", "zh": "使用 MindIE Motor"},
    "user_guide/deployment_guide/using_volcano_kthena.md": {"en": "Using Volcano Kthena", "zh": "使用 Volcano Kthena"},
    "user_guide/feature_guide/Ai_QoS_introduction_en.md": {"en": "AI QoS", "zh": "AI QoS"},
    "user_guide/feature_guide/Fine_grained_TP.md": {"en": "Fine-grained TP", "zh": "细粒度 TP"},
    "user_guide/feature_guide/batch_invariance.md": {"en": "Batch Invariance", "zh": "批次不变性"},
    "user_guide/feature_guide/context_parallel.md": {"en": "Context Parallel", "zh": "上下文并行"},
    "user_guide/feature_guide/cpu_binding.md": {"en": "CPU Binding", "zh": "CPU 绑定"},
    "user_guide/feature_guide/decoder_append_prefill.md": {
        "en": "Decoder Append-Prefill",
        "zh": "解码端追加预填充",
    },
    "user_guide/feature_guide/dyntra_lb.md": {
        "en": "DyntraLB: Dynamic Intra-Decoder DP Load Balancing",
        "zh": "DyntraLB：解码内动态 DP 负载均衡",
    },
    "user_guide/feature_guide/epd_disaggregation.md": {"en": "EPD Disaggregation", "zh": "EPD 分离"},
    "user_guide/feature_guide/encoder_cache_offload.md": {
        "en": "Encoder Cache Offload",
        "zh": "编码器缓存卸载",
    },
    "user_guide/feature_guide/expert_parallelism_load_balancer.md": {
        "en": "Expert Parallelism Load Balancer",
        "zh": "专家并行负载均衡",
    },
    "user_guide/feature_guide/flash_attention.md": {"en": "Flash Attention", "zh": "Flash 注意力"},
    "user_guide/feature_guide/graph_mode.md": {"en": "Graph Mode", "zh": "图模式"},
    "user_guide/feature_guide/hisparse.md": {"en": "HiSparse on Ascend", "zh": "昇腾 HiSparse"},
    "user_guide/feature_guide/kv_cache_cpu_offload.md": {"en": "KV Cache CPU Offload", "zh": "KV Cache CPU 卸载"},
    "user_guide/feature_guide/kv_cache_pool_ascend_store.md": {
        "en": "KV Cache Pool (Ascend Store)",
        "zh": "KV 缓存池（昇腾存储）",
    },
    "user_guide/feature_guide/mooncake_layerwise_adaptation_and_optimization.md": {
        "en": "Mooncake Layerwise Adaptation and Optimization",
        "zh": "Mooncake Layerwise 适配与优化",
    },
    "user_guide/feature_guide/mooncake_sfa_v2.md": {
        "en": "Mooncake V2 with SFA KV Offload",
        "zh": "Mooncake V2 与 SFA KV 卸载",
    },
    "user_guide/feature_guide/kvpp.md": {"en": "KVPP", "zh": "KVPP"},
    "user_guide/feature_guide/large_scale_ep.md": {"en": "Large Scale EP", "zh": "大规模 EP"},
    "user_guide/feature_guide/lmcache_deployment.md": {
        "en": "LMCache Deployment",
        "zh": "LMCache 部署",
    },
    "user_guide/feature_guide/lora.md": {"en": "LoRA", "zh": "LoRA"},
    "user_guide/feature_guide/moe_expert_offload.md": {"en": "MoE Expert Offload", "zh": "MoE 专家卸载"},
    "user_guide/feature_guide/netloader.md": {"en": "NetLoader", "zh": "NetLoader"},
    "user_guide/feature_guide/pipeline_parallel.md": {"en": "Pipeline Parallelism", "zh": "流水线并行"},
    "user_guide/feature_guide/quantization.md": {"en": "Quantization", "zh": "量化"},
    "user_guide/feature_guide/qwen_shared_ple.md": {"en": "Shared Qwen PLE Table", "zh": "共享 Qwen PLE 表"},
    "user_guide/feature_guide/rfork.md": {"en": "RFork", "zh": "RFork"},
    "user_guide/feature_guide/sequence_parallelism.md": {"en": "Sequence Parallelism", "zh": "序列并行"},
    "user_guide/feature_guide/short_request_first.md": {
        "en": "ShortRequestFirst Prefill Scheduling",
        "zh": "ShortRequestFirst 预填充调度",
    },
    "user_guide/feature_guide/shared_engram.md": {"en": "Shared host-backed Engram", "zh": "共享主机后端 Engram"},
    "user_guide/feature_guide/shared_engram_rdma.md": {
        "en": "Shared host Engram over HIXL",
        "zh": "基于 HIXL 的共享主机 Engram",
    },
    "user_guide/feature_guide/sleep_mode.md": {"en": "Sleep Mode", "zh": "休眠模式"},
    "user_guide/feature_guide/speculative_decoding.md": {"en": "Speculative Decoding", "zh": "推测解码"},
    "user_guide/feature_guide/structured_output.md": {"en": "Structured Output", "zh": "结构化输出"},
    "user_guide/feature_guide/ucm_deployment.md": {"en": "UCM Deployment", "zh": "UCM 部署"},
    "user_guide/feature_guide/rl.md": {"en": "vLLM-Ascend for RL", "zh": "vLLM-Ascend 强化学习"},
    "user_guide/index.md": {"en": "Overview", "zh": "概览"},
    "user_guide/configuration/ms_service_metric.md": {"en": "MS Service Metric", "zh": "MS 服务指标"},
    "user_guide/release_notes.md": {"en": "Release Notes", "zh": "发布说明"},
    "user_guide/support_matrix/feature_matrix.md": {"en": "Feature Matrix", "zh": "特性矩阵"},
    "user_guide/support_matrix/structured_decisions_models.md": {
        "en": "Structured Decisions Models",
        "zh": "结构化决策模型",
    },
    "user_guide/support_matrix/supported_features.md": {"en": "Supported Features", "zh": "支持的特性"},
    "user_guide/support_matrix/supported_models.md": {"en": "Supported Models", "zh": "支持的模型"},
}

# Use the original English label in mkdocs.yml as the key for sections and
# links. This keeps a section's key stable when its first child is missing
# from a translated build.
NAV_TITLES = {
    "Getting Started": {"en": "Getting Started", "zh": "快速开始"},
    "Model Tutorials": {"en": "Model Tutorials", "zh": "模型教程"},
    "Hunyuan": {"en": "Hunyuan", "zh": "混元"},
    "Other Models": {"en": "Other Models", "zh": "其他模型"},
    "Feature Tutorials": {"en": "Feature Tutorials", "zh": "功能教程"},
    "User Guide": {"en": "User Guide", "zh": "用户指南"},
    "Features and Models": {"en": "Features and Models", "zh": "特性与模型"},
    "Configuration": {"en": "Configuration", "zh": "配置"},
    "Feature Guide": {"en": "Feature Guide", "zh": "特性指南"},
    "Deployment Guide": {"en": "Deployment Guide", "zh": "部署指南"},
    "Developer Guide": {"en": "Developer Guide", "zh": "开发者指南"},
    "Contribution": {"en": "Contribution", "zh": "贡献"},
    "Design Documents": {"en": "Design Documents", "zh": "设计文档"},
    "Evaluation": {"en": "Evaluation", "zh": "评估"},
    "Performance and Debug": {"en": "Performance and Debug", "zh": "性能与调试"},
    "Community": {"en": "Community", "zh": "社区"},
    "User Stories": {"en": "User Stories", "zh": "用户故事"},
    "Blog": {"en": "Blog", "zh": "博客"},
}


def _apply_nav_titles(items, lang):
    """Translate section and link labels from the nav configuration."""
    for item in items:
        if item.is_page:
            continue
        titles = NAV_TITLES.get(item.title)
        if titles and titles.get(lang):
            item.title = titles[lang]
        if item.is_section:
            _apply_nav_titles(item.children, lang)


def on_nav(nav, *, config, files, **kwargs):
    """Translate section and link titles.

    Page titles are set in ``on_page_markdown`` instead, because
    ``Page.read_source()`` (which runs after this event) rebuilds
    ``page.meta`` from front matter and would discard any
    ``meta['title']`` we set here.
    """
    lang = os.environ.get("DOCS_LANG", "en")
    _apply_nav_titles(nav.items, lang)
    return nav


def on_page_markdown(markdown, page, **kwargs):
    """Override the page title for the active language (DOCS_LANG)."""
    lang = os.environ.get("DOCS_LANG", "en")
    titles = TITLES.get(page.file.src_uri)
    if titles and titles.get(lang):
        # ``title`` is a ``weak_property`` without a setter; assigning to
        # ``page.title`` shadows the descriptor with an instance attribute.
        page.title = titles[lang]
    return markdown
