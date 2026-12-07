# A5 池化用例与验证结果

本文汇总本轮改造的 A5 池化用例，包含测试方法、已完成的硬件验证以及待跟进问题。
统计日期为 2026 年 12 月 7 日；执行结果来自此前已完成的测试，不表示当天重新执行。
本文不统计本目录中的其他模型和硬件用例。

## 用例范围

目前共 **3 套模型用例、4 个可执行测试项**，均有完整通过记录。
DeepSeek-V4.1 和 GLM5.3 本轮仅验证 Memcache，暂不测试其 YAML 中的 Mooncake 场景。

| 模型 | 池化后端 | 并行方式 | 传输方式 | 已通过环境 |
| --- | --- | --- | --- | --- |
| Qwen3.8-27B W8A8 MXFP8 | Mooncake | TP1 | 非 layerwise | 26：195.121.10.26 |
| Qwen3.8-27B W8A8 MXFP8 | Memcache | TP1 | layerwise、device_urma | 26：195.121.10.26 |
| DeepSeek-V4.1-Flash FP8 | Memcache | DP8 × TP1、EP | 非 layerwise、device_urma | 26：195.121.10.26 |
| GLM5.3-Flash W8A8 MXFP8 | Memcache | TP8、EP | 非 layerwise、device_urma | 28：195.121.12.28 |

用例文件对应关系：

| 模型 | YAML 部署参考 | Python 测试入口 | 详细记录 |
| --- | --- | --- | --- |
| Qwen3.8 | [qwen3.8-kvpool-A5.yaml](qwen3.8-kvpool-A5.yaml) | [test_qwen38_27b_w8a8_mxfp8_a5.py](test_qwen38_27b_w8a8_mxfp8_a5.py) | [Qwen 说明](README_qwen38_a5.md) |
| DeepSeek-V4.1 | [dsv41-a5.yaml](dsv41-a5.yaml) | [test_dsv41_flash_fp8_memcache_a5.py](test_dsv41_flash_fp8_memcache_a5.py) | [DSV 说明](README_dsv41_a5_memcache.md) |
| GLM5.3 | [glm5.3-a5.yaml](glm5.3-a5.yaml) | [test_glm53_flash_w8a8_mxfp8_memcache_a5.py](test_glm53_flash_w8a8_mxfp8_memcache_a5.py) | [GLM 说明](README_glm53_a5_memcache.md) |

## 测试方法

统一复用 [PR #22099](https://github.com/vllm-project/vllm-ascend/pull/22099)
引入的 Python A/B 测试框架，公共逻辑位于
[kv_pool_watch.py](../../../../e2e/pull_request/kv_pool_watch.py)。
Python 用例直接加载真实权重执行生成，不通过 HTTP 服务和 AISBench 发请求。
YAML 继续作为部署及 AISBench 测试的参考，本文的通过结果来自 Python 测试入口。

### A/B 对照

- **A 组：开启外部池化**，验证 Memcache 或 Mooncake 的缓存保存与加载。
- **B 组：不接入外部池化**，使用本地 prefix cache 作为对照。
- 同一模型的两组尽量保持模型、并行、量化、图模式和负载配置一致。
- Qwen、GLM 的混合缓存使用 `mamba_cache_mode="align"`，两组均开启本地 prefix cache。
  A 组在池化命中轮次、性能探针和每个性能采样波次前清空本地缓存，保留外部池化内容，
  避免把本地命中误计为池化收益；B 组保留本地缓存。

### 正确性与命中检查

1. 在长输入中放入预设答案，检查模型是否能够正确提取。
2. 重复相同输入执行 R1/R2/R3，要求 R2/R3 的外部命中量达到用例规定的下限。
3. R4 使用无关输入，要求外部命中为零，验证请求隔离。
4. Qwen 还检查边界生成、简单算术和池化轮次内的输出一致性。
5. DeepSeek 保留 DSpark5，GLM 保留 MTP5，因此检查语义答案，不要求两组生成 token 完全一致。

R1 不保证是冷请求：此前的正确性检查可能已经发送过相同输入。
R2/R3 的正确性和命中断言才是重复命中验证的重点。

### 性能采样与判定

| 项目 | 方法 |
| --- | --- |
| 单条输入 | 65,536 token |
| 共享前缀 | 约 90%，按模型缓存对齐要求构造 |
| 非共享部分 | 每条性能请求使用不同尾部，避免整条输入重复命中 |
| 并发与每轮请求数 | 16 |
| 预热 | 公共框架执行两轮、每轮两条请求；Qwen 和 GLM 另外启用 16 条并发种子请求预热 |
| 正式采样 | 共 8 轮，丢弃前 3 轮，统计后 5 轮 |
| 可比性检查 | A/B 性能探针命中 token 数必须相同 |
| 性能门槛 | 池化输入吞吐量 ÷ 本地缓存输入吞吐量 ≥ 0.85 |

这里的吞吐量是公共框架统计的 **input token/s**，不是输出 token/s。
探针命中量相同是性能结果有效的前提，不能只根据原始吞吐判断池化收益。

## 已完成的硬件验证

### 完整测试结果

| 测试项 | 环境 | 池化输入吞吐量（token/s） | 本地缓存输入吞吐量（token/s） | A/B 比例 | 结果 |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen3.8 Mooncake | 26 | 39,188.3 | 39,918.2 | 98.17% | 通过 |
| Qwen3.8 Memcache | 26 | 39,274.4 | 39,843.8 | 98.57% | 通过 |
| DeepSeek-V4.1 Memcache | 26 | 420,914.5 | 452,408.6 | 93.04% | 通过 |
| GLM5.3 Memcache | 28 | 135,619.6 | 145,154.9 | 93.43% | 通过 |

- Qwen 两个后端合计：`2 passed`，耗时 **1,510.79 秒**。
- DeepSeek-V4.1：`1 passed`，耗时 **1,121.07 秒**。
- GLM5.3：`1 passed`，耗时 **478.66 秒**。

以上比例均超过 85% 门槛。这些结果用于同一模型的池化与本地缓存对比，
不同模型的并行配置不同，不应直接用表中的绝对吞吐量比较模型性能。
通过记录只覆盖对应环境和配置，不代表这些配置已经在所有节点验证通过。

### 命中量

| 模型 | R2/R3 外部命中量 | A/B 性能探针命中量 |
| --- | ---: | ---: |
| Qwen3.8，两种后端 | 每轮 65,408 token | 两组均为 59,136 token |
| DeepSeek-V4.1 | 每轮合计 524,288 token | 每副本 59,008，八副本合计 472,064 token |
| GLM5.3 | 每轮 63,360 token | 两组均为 58,752 token |

DeepSeek 使用 DP8，探针会在其他副本上重放以保持 EP 集合通信同步，指标按副本累加。
GLM 池化性能计时波次每轮外部命中 **940,032 token**，即 `16 × 58,752`。
三套模型的正确性、重复命中和无关输入隔离检查均已在上述通过记录中完成。

### 服务器上的日志目录

| 测试 | 节点 | 日志与验证记录目录 |
| --- | --- | --- |
| Qwen 两个后端 | 26 | `/home/c00893695/pool-watch-retest.SBPQ0U/` |
| DeepSeek-V4.1 非 layerwise | 26 | `/home/c00893695/dsv41-memcache-nonlayer.ll5zs2xa/` |
| GLM5.3 最终通过版本 | 28 | `/home/c00893695/glm53-memcache-28-shared1-seed.1c54ajqi/` |

测试结束时出现过弃用提示或 multiprocessing 资源清理警告，以上通过记录的 pytest 退出码均为 0。

## GLM5.3 的配置调整与待跟进问题

### 通信配置

最终通过的 28 环境测试保留图模式 `FULL_DECODE_ONLY`、MTP5、非 layerwise 传输和
`TEST_MF_TRANSPORT_FULL_MESH=1`，并设置：

```bash
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
```

原配置曾在长输入性能预热期间出现 HCCL 通道初始化超时，随后报
`aclrtSynchronizeEvent 107000 / EE1016`。
加入这两项配置后的最终通过测试未重现这些错误；这是一轮对应配置的验证结果，
不代表已经分别隔离并证明两项配置各自的作用。

### 让 A/B 达到相同缓存命中量

GLM 的缓存对齐粒度为 **1,152 token**，目标命中为 `51 × 1,152 = 58,752 token`。
无池化 B 组的 MTP 本地缓存哈希还包含检查点之后的 **1 个输入 token**。
因此当前用例采用以下配套调整：

| 项目 | 最终配置 |
| --- | ---: |
| 性能请求总长度 | 65,536 token |
| 共享输入长度 | 58,753 token |
| 预热种子请求的唯一尾部 | 1,151 token |
| 预热种子请求总长度 | 59,904 token |
| 目标缓存命中量 | 58,752 token |

只增加共享长度而不缩短预热尾部，会把预热总长度改为 59,905，改变保留的循环状态检查点，
实际复测仍会导致 B 组零命中。因此共享长度和预热尾部必须一起调整。
最终版本保持预热总长度不变，A/B 性能探针均命中 58,752，完整测试通过。

### 暂缓处理的缓存复用问题

在 28 的定向验证中，服务配置不变，顺序发送具有共同前缀的请求得到：

| 请求关系 | B 组本地命中量 |
| --- | ---: |
| 前 58,752 个输入 token 相同，紧接着的 token 不同 | 0 |
| 额外保证第 58,753 个输入 token 相同 | 58,752 |
| 再次换掉第 58,753 个输入 token | 0 |

这里讨论的 token 属于输入 prompt，不是模型输出。
当前代码中，AscendStore 关闭了核心 lookahead 哈希检查，并保留独立的尾块回退与重算规则；
无池化 B 组则启用了 1-token lookahead 哈希，因此两组在原始请求构造下出现不同命中结果。

这一验证确定了触发条件，但不能据此断言框架没有缺陷。
是否应保留更多循环状态检查点，或回退复用更早的安全前缀，仍需后续分析。
当前多共享 1 个 token 的方案用于继续完成公平的池化 A/B 验证，**并未修复上述复用问题**。

定向验证记录在 28：`/home/c00893695/glm53-b-cache-diag/`，包括
`results.json`、`root_cause_analysis.json` 和 `diagnose.py`。

## 执行命令

在模型权重和运行依赖均已准备好、NPU 空闲的目标容器内，从仓库根目录执行：

```bash
# Qwen：执行 Mooncake 和 Memcache 两个测试项，占用一张卡。
ASCEND_RT_VISIBLE_DEVICES=2 pytest -sv \
  tests/SIT/cases/features/kv_pool/test_qwen38_27b_w8a8_mxfp8_a5.py

# Qwen：单独选择一个后端，可将 mooncake 换成 memcache。
ASCEND_RT_VISIBLE_DEVICES=2 pytest -sv \
  tests/SIT/cases/features/kv_pool/test_qwen38_27b_w8a8_mxfp8_a5.py -k mooncake

# DeepSeek-V4.1：Memcache，占用八张卡。
pytest -sv tests/SIT/cases/features/kv_pool/test_dsv41_flash_fp8_memcache_a5.py

# GLM5.3：Memcache，占用八张卡。
pytest -sv tests/SIT/cases/features/kv_pool/test_glm53_flash_w8a8_mxfp8_memcache_a5.py
```

各用例默认模型路径见对应 Python 文件。28 环境的 GLM 权重实际位于
`/home/weight/GLM-5.3-Flash-w8a8-mxfp8/dir`，当时验证使用该路径；
在其他环境执行前需确认模型路径与实际目录一致。
