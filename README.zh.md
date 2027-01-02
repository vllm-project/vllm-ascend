<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm-ascend/main/docs/source/logos/vllm-ascend-logo-text-dark.png">
    <img alt="vllm-ascend" src="https://raw.githubusercontent.com/vllm-project/vllm-ascend/main/docs/source/logos/vllm-ascend-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
vLLM Ascend Plugin
</h3>

<div align="center">

[![DeepWiki](https://img.shields.io/badge/DeepWiki-Ask_AI-_.svg?style=flat&color=0052D9&labelColor=000000&logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACwAAAAyCAYAAAAnWDnqAAAAAXNSR0IArs4c6QAAA05JREFUaEPtmUtyEzEQhtWTQyQLHNak2AB7ZnyXZMEjXMGeK/AIi+QuHrMnbChYY7MIh8g01fJoopFb0uhhEqqcbWTp06/uv1saEDv4O3n3dV60RfP947Mm9/SQc0ICFQgzfc4CYZoTPAswgSJCCUJUnAAoRHOAUOcATwbmVLWdGoH//PB8mnKqScAhsD0kYP3j/Yt5LPQe2KvcXmGvRHcDnpxfL2zOYJ1mFwrryWTz0advv1Ut4CJgf5uhDuDj5eUcAUoahrdY/56ebRWeraTjMt/00Sh3UDtjgHtQNHwcRGOC98BJEAEymycmYcWwOprTgcB6VZ5JK5TAJ+fXGLBm3FDAmn6oPPjR4rKCAoJCal2eAiQp2x0vxTPB3ALO2CRkwmDy5WohzBDwSEFKRwPbknEggCPB/imwrycgxX2NzoMCHhPkDwqYMr9tRcP5qNrMZHkVnOjRMWwLCcr8ohBVb1OMjxLwGCvjTikrsBOiA6fNyCrm8V1rP93iVPpwaE+gO0SsWmPiXB+jikdf6SizrT5qKasx5j8ABbHpFTx+vFXp9EnYQmLx02h1QTTrl6eDqxLnGjporxl3NL3agEvXdT0WmEost648sQOYAeJS9Q7bfUVoMGnjo4AZdUMQku50McDcMWcBPvr0SzbTAFDfvJqwLzgxwATnCgnp4wDl6Aa+Ax283gghmj+vj7feE2KBBRMW3FzOpLOADl0Isb5587h/U4gGvkt5v60Z1VLG8BhYjbzRwyQZemwAd6cCR5/XFWLYZRIMpX39AR0tjaGGiGzLVyhse5C9RKC6ai42ppWPKiBagOvaYk8lO7DajerabOZP46Lby5wKjw1HCRx7p9sVMOWGzb/vA1hwiWc6jm3MvQDTogQkiqIhJV0nBQBTU+3okKCFDy9WwferkHjtxib7t3xIUQtHxnIwtx4mpg26/HfwVNVDb4oI9RHmx5WGelRVlrtiw43zboCLaxv46AZeB3IlTkwouebTr1y2NjSpHz68WNFjHvupy3q8TFn3Hos2IAk4Ju5dCo8B3wP7VPr/FGaKiG+T+v+TQqIrOqMTL1VdWV1DdmcbO8KXBz6esmYWYKPwDL5b5FA1a0hwapHiom0r/cKaoqr+27/XcrS5UwSMbQAAAABJRU5ErkJggg==)](https://deepwiki.com/vllm-project/vllm-ascend)
[![vLLM Ascend 博客](https://img.shields.io/badge/vLLM_Ascend-Blog-0052D9)](https://docs.vllm.ai/projects/ascend/blog/)

</div>

<p align="center">
| <a href="https://www.hiascend.com/"><b>关于昇腾</b></a> | <a href="https://docs.vllm.ai/projects/ascend/zh-cn/latest/"><b>官方文档</b></a> | <a href="https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/support_matrix/"><b>支持矩阵</b></a> | <a href="https://inviter.co/vllm-slack"><b>#sig-ascend</b></a> | <a href="https://discuss.vllm.ai/c/hardware-support/vllm-ascend-support"><b>用户论坛</b></a> | <a href="https://tinyurl.com/vllm-ascend-meeting"><b>社区例会</b></a> |
</p>

<p align="center">
<a href="README.md"><b>English</b></a> | <a><b>中文</b></a>
</p>

---
*最新消息* 🔥

- [2027/01] 我们发布了新的正式版本 [v0.34.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.34.0)！请按照[官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.34.0/)开始在 Ascend 上部署 vLLM Ascend Plugin。
- [2026/12] 我们发布了新的候选版本 [v0.35.0rc2](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.35.0rc2)！请按照[官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.35.0rc/)开始在 Ascend 上部署 vLLM Ascend Plugin。
- [2026/12] 我们发布了新的补丁版本 [v0.30.0.post2](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0.post2)！请按照[官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.30.0/)开始在 Ascend 上部署 vLLM Ascend Plugin。
- [2026/10] 我们发布了新的正式版本 [v0.30.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0)！请按照[官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.30.0/)开始在 Ascend 上部署 vLLM Ascend Plugin。
- [2026/08] 我们发布了新的正式版本 [v0.23.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.23.0)！请按照[官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.23.0/)开始在 Ascend 上部署 vLLM Ascend Plugin。
- [2026/05] 我们发布了新的正式版本 [v0.18.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.18.0)！请按照[官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.18.0/)开始在 Ascend 上部署vLLM Ascend Plugin。

<details>
<summary>更多内容</summary>

- [2026/02] 我们发布了新的正式版本 [v0.13.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.13.0)！请按照[官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.13.0/)开始在 Ascend 上部署vLLM Ascend Plugin。
- [2025/12] 我们发布了新的正式版本 [v0.11.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.11.0)！请按照[官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.11.0/)开始在Ascend上部署vLLM Ascend Plugin。
- [2025/09] 我们发布了新的正式版本 [v0.9.1](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.9.1)！请按照[官方指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.9.1/user_guide/feature_guide/Large_Scale_Expert_Parallelism.html)开始在Ascend上部署大型专家并行 (EP)。
- [2025/08] 我们与vLLM和腾讯合作举办了[vLLM北京Meetup](https://mp.weixin.qq.com/s/7n8OYNrCC_I9SJaybHA_-Q)！请查阅[活动幻灯片](https://drive.google.com/drive/folders/1Pid6NSFLU43DZRi0EaTcPgXsAzDvbBqF)。
- [2025/06] [用户案例](https://docs.vllm.ai/projects/ascend/zh-cn/latest/community/user_stories/index.html)现已上线！收录了LLaMA-Factory/verl/TRL/GPUStack等用户案例，展示了vLLM Ascend如何帮助昇腾用户在模型微调、评估、强化学习 (RL) 以及部署等场景中提升体验。
- [2025/06] [贡献者](https://docs.vllm.ai/projects/ascend/zh-cn/latest/community/contributors.html)页面现已上线！所有的贡献都值得被记录，感谢所有的贡献者。
- [2025/05] 我们发布了首个正式版本 [v0.7.3](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.7.3)！我们与 vLLM 社区合作发布了一篇博客文章，分享了我们的实践：[Introducing vLLM Hardware Plugin, Best Practice from Ascend NPU](https://blog.vllm.ai/2025/05/12/hardware-plugin.html)。
- [2025/03] 我们和vLLM团队举办了[vLLM Beijing Meetup](https://mp.weixin.qq.com/s/CGDuMoB301Uytnrkc2oyjg)！请查阅[活动幻灯片](https://drive.google.com/drive/folders/1Pid6NSFLU43DZRi0EaTcPgXsAzDvbBqF)。
- [2025/02] vLLM社区正式创建了[vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend)仓库，让vLLM可以无缝运行在Ascend NPU。
- [2024/12] 我们正在与 vLLM 社区合作，以支持 [[RFC]: Hardware pluggable](https://github.com/vllm-project/vllm/issues/11162)。

</details>

---

## 总览

vLLM 昇腾插件 (`vllm-ascend`) 是一个由社区维护的让vLLM在 Huawei Ascend NPU 上无缝运行的后端插件。

此插件是 vLLM 社区中支持昇腾后端的推荐方式。它遵循[[RFC]: Hardware pluggable](https://github.com/vllm-project/vllm/issues/11162)所述原则：通过解耦的方式提供了vLLM对Ascend NPU的支持。

使用 vLLM 昇腾插件，可以让类Transformer、混合专家（MoE）、嵌入、多模态等流行的大语言模型在 Ascend NPU 上无缝运行。

支持的模型详细信息，请参考[模型支持列表](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/support_matrix/supported_models.html)。

## DeepWiki

[**DeepWiki**](https://deepwiki.com/vllm-project/vllm-ascend) 是一个由社区和 AI 协同维护的动态知识库，旨在为您提供超越常规文档的、更深层次的技术解析。

如果说官方文档是帮助您“快速上手”的操作指南，那么DeepWiki就是陪伴您“深入理解”的技术伙伴。在这里，您可以探索：核心架构与设计原理、关键源码解读、技术背景与决策逻辑。

无论您是希望将 vllm-ascend 用于生产部署的性能调优者，还是想基于它进行二次开发的贡献者，DeepWiki 都能为您提供极具价值的参考。欢迎立即探索，与我们一起深入 vllm-ascend 的技术内核。

## 博客

[**vLLM Ascend 博客**](https://docs.vllm.ai/projects/ascend/blog/)收录昇腾推理的工程实践、性能分析与社区文章。

## 准备

- 硬件：Atlas 800I A2 系列、Atlas 800I A3 系列、Atlas 300I Duo、Ascend 950PR&950DT 系列产品
- 操作系统：Linux
- 软件：
    - Python == 3.12
    - CANN == 9.2.1 (Ascend HDK 版本详见 [版本说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/softwareinst/releasenote/9.2.1/release-notes.md))
    - PyTorch == 2.13.0+cpu, TorchNPU == 2.13.0.post1+dev20261216
    - vLLM（与vllm-ascend版本一致）

## 访问昇腾NPU

如果您需要访问昇腾NPU算力资源进行开发或测试，请进入HiDevLab平台的[HiDevLab-在线开发](https://hidevlab.huawei.com/online-develop-intro) 页面申请并使用算力。

## 开始使用

推荐您使用以下版本快速开始使用：

| Version    | Release type | Doc                                  |
|------------|--------------|--------------------------------------|
| v0.35.0rc2 | 候选版本 | 请查看[快速开始](https://docs.vllm.ai/projects/ascend/zh-cn/v0.35.0rc/getting_started/quick_start.html)和[安装指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.35.0rc/getting_started/installation.html)了解更多 |
| v0.34.0 | 最新正式/稳定版本 | 请查看[快速开始](https://docs.vllm.ai/projects/ascend/zh-cn/v0.34.0/getting_started/quick_start.html)和[安装指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.34.0/getting_started/installation.html)了解更多 |
| v0.30.0.post2 | 正式/稳定版本 | 请查看[快速开始](https://docs.vllm.ai/projects/ascend/zh-cn/v0.30.0/quick_start.html)和[安装指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.30.0/installation.html)了解更多 |
| v0.30.0 | 正式/稳定版本 | 请查看[快速开始](https://docs.vllm.ai/projects/ascend/zh-cn/v0.30.0/quick_start.html)和[安装指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.30.0/installation.html)了解更多 |
| v0.23.0 | 正式/稳定版本 | 请查看[快速开始](https://docs.vllm.ai/projects/ascend/zh-cn/v0.23.0/quick_start.html)和[安装指南](https://docs.vllm.ai/projects/ascend/zh-cn/v0.23.0/installation.html)了解更多 |

## 分支策略

vllm-ascend有主干分支和开发分支。

- **main**: 主干分支，与vLLM的主干分支对应，并通过昇腾CI持续进行质量看护。
- **releases/vX.Y.Z**: 开发分支，随vLLM部分新版本发布而创建，比如`releases/v0.13.0`是vllm-ascend针对vLLM `v0.13.0` 版本的开发分支。

下面是维护中的分支：

| 分支              | 状态         | 备注                  |
|------------------|--------------|----------------------|
| main             | Maintained   | CI 覆盖 vLLM main 分支和正式版本 v0.36.0   |
| releases/v0.13.0 | Maintained   | 只允许Bug修复，不会再发布新版本 |
| releases/v0.18.0 | Maintained   | 基于vLLM v0.18.0版本CI看护 |
| releases/v0.23.0 | Maintained   | 基于vLLM v0.23.0版本CI看护 |
| releases/v0.30.0 | Maintained   | 基于vLLM v0.30.0版本CI看护 |
| releases/v0.34.0 | Maintained   | 基于vLLM v0.34.0版本CI看护 |
| rfc/<feature-name> | Maintained   | 为协作创建的[特性分支](https://docs.vllm.ai/projects/ascend/zh-cn/latest/community/versioning_policy.html#_7) |

请参阅[版本策略](https://docs.vllm.ai/projects/ascend/zh-cn/latest/community/versioning_policy.html)了解更多详细信息。

## 贡献

请参考[CONTRIBUTING](https://docs.vllm.ai/projects/ascend/zh-cn/latest/developer_guide/contribution/index.html)文档了解更多关于开发环境搭建、功能测试以及 PR 提交规范的信息。

我们欢迎并重视任何形式的贡献与合作：

- 请通过[Issue](https://github.com/vllm-project/vllm-ascend/issues)来告知我们您遇到的任何Bug。
- 请通过[用户论坛](https://discuss.vllm.ai/c/hardware-support/vllm-ascend-support)来交流使用问题和寻求帮助。

## 社区例会

- [vLLM Ascend 每周社区例会](https://tinyurl.com/vllm-ascend-meeting)
- 每周三下午，15:00 - 16:00 (UTC+8, 查看[您的时区](https://dateful.com/convert/gmt8?t=15))

## 许可证

Apache 许可证 2.0，如 [LICENSE](./LICENSE) 文件中所示。
