# AttnResFwd 适配 Ascend 960DT：代码分析与改动说明

## 状态与范围

本文记录 `attn_res_fwd` 适配 960DT（A6）的当前代码路径、改动文件和修改原因。
本次目标是将算子接入 960DT 的识别、注册和构建路径，不是宣称 vLLM-Ascend
整体已经支持 A6。

**当前状态：代码集成及静态检查已完成；CANN 编译和 960DT 真机验证未完成。**
`arch92` kernel 以现有 `arch35` RegBase 实现为基础，尚未证明它在目标 CANN
版本和 960DT 硬件上能够编译、正确运行或达到预期性能。

本次按以下映射接入：

| 层次 | 960DT 对应值 | 当前用途 |
| --- | --- | --- |
| Ascend C 编译宏 | `__CCE_AICORE__ == 920` | 选择 `arch92` kernel 头文件 |
| Host 架构标识 | `NpuArch::DAV_9201` | 选择 RegBase 和 cooperative tiling 能力 |
| 自定义算子构建名 | `ascend960dt` | CANN 算子注册及构建路由 |
| Python 设备类型 | `AscendDeviceType.A6` | 插件设备配置和测试门控 |
| torch-npu runtime SoC | `270` | 目前代码中的 A6 映射假设，需在目标环境确认 |

## 一、算子代码分析

### 算子做什么

`AttnResFwd` 是 Kimi K3 注意力残差融合算子。输入主要为 BF16：

- `prefix_sum`：当前层的前缀，形状 `[T, H]`。
- `block_residual`：残差 bank，形状 `[T, S, H]`，只使用有效的历史行。
- `proj_weight` 和 `norm_weight`：用于计算候选残差的归一化分数。
- 可选的 `addend`、`output_norm`：分别用于融合加法和输出 RMSNorm。

当启用混合时，算子将 prefix 作为一个候选行，与有效残差行一起计算归一化分数；
对分数做 softmax 后，加权求和原始候选行。结果可继续做输出 RMSNorm，并按配置将
prefix 写入 bank。接口还支持关闭混合、保留 materialized 输出和 prefill 优化。
完整参数约束和数值语义见[算子 README](../README.md)。

### 执行链路

1. **模型调用**：Kimi K3 模型通过 `torch.ops._C_ascend.attn_res_fwd` 调用算子。
2. **Torch/C++ 适配**：[attn_res_fwd_torch_adpt.h](../attn_res_fwd_torch_adpt.h)
   将张量和参数转给公共实现；[attn_res_fwd_common.h](../attn_res_fwd_common.h)
   检查 dtype、shape、stride、epsilon 和写回别名条件，分配输出，再调用 ACLNN。
3. **ACLNN Host 入口**：
   [aclnn_attn_res_fwd.cpp](../op_host/op_api/aclnn_attn_res_fwd.cpp)
   执行 ACL 张量元数据检查并提交 AICore 算子；算子定义在
   [attn_res_fwd_def.cpp](../op_host/attn_res_fwd_def.cpp)。
4. **Tiling**：[attn_res_fwd_tiling.cpp](../op_host/attn_res_fwd_tiling.cpp)
   读取 AIV 核数、UB 大小和 SoC/架构信息，再结合 shape 与 UB 预算选择 tiling。
   现有 key 包括 `RELOAD`、`RESIDENT`、prefill 变体、`COOPERATIVE` 和
   `TOKEN_GROUP`，定义于
   [tiling_key_attn_res_fwd.h](../op_kernel/tiling_key_attn_res_fwd.h)。
5. **Device kernel**：[attn_res_fwd_apt.cpp](../op_kernel/attn_res_fwd_apt.cpp)
   根据编译期 AICore 宏选择架构实现，并根据 tiling key 调度相应 kernel。
   A2/A3 走 `arch22`；原有 A5 路径走 `arch35`；本次为 `__CCE_AICORE__ == 920`
   新增 `arch92` 分支。

### 为什么不能只添加 `arch92`

kernel include 分派只决定编译时使用哪些 Device 头文件，并不会自动让完整算子可用。
960DT 还需要 Host 算子注册和 tiling 识别、CMake/build target 路由，以及 Python 插件
对构建时 SoC 和 runtime SoC 的识别。测试也必须能在目标设备上执行，否则新增路径可能
一直被跳过。

此前的主要缺口是：

- kernel 入口对所有非 `220` 编译目标都落到 `arch35`，没有显式 920 分支。
- Host 算子定义没有注册 `ascend960dt`；Host tiling 只将 `ASCEND950` 视为 RegBase。
- CANN 构建的 compute-unit 列表没有 `ascend960dt`，ACLNN 构建脚本也没有 960DT 路由。
- Python 设备类型和 profile 没有 A6；runtime SoC 检查不认识 960DT。
- AttnResFwd 的 E2E 测试门控只放行 A3/A5。

## 二、修改的代码与原因

### Device kernel 与 Host tiling

| 文件 | 修改 | 原因 |
| --- | --- | --- |
| [attn_res_fwd_apt.cpp](../op_kernel/attn_res_fwd_apt.cpp) | 增加 `__CCE_AICORE__ == 920` 分支，包含 `arch92` 的 reload、resident、cooperative、token-group 头文件。 | 明确隔离 920 编译目标，避免默认误用 A5 的 `arch35`。 |
| [`arch92/`](../op_kernel/arch92/) 下 7 个头文件 | 新增 `attn_res_fwd_cooperative.h`、`attn_res_fwd_cooperative_regbase.h`、`attn_res_fwd_regbase_common.h`、`attn_res_fwd_reload.h`、`attn_res_fwd_resident.h`、`attn_res_fwd_token_group.h` 和 `reduce_common.h`。实现基于 `arch35` RegBase 版本。 | 提供独立的 920 编译 include 路径；复制代码并不等于已验证 960DT 指令、同步或资源行为。 |
| [attn_res_fwd_tiling.cpp](../op_host/attn_res_fwd_tiling.cpp) | 保留 A5 的 `ASCEND950` 判定，同时在 `GetCurNpuArch() == DAV_9201` 时设置 `regBase`。 | 让 Host tiling 与 920 Device 实现选择一致，并避免改变既有 A5 识别。 |
| 同上 | `supportsCooperative` 继续允许 A2/A3，并通过 `regBase` 覆盖 A5 和 `DAV_9201`。 | 让 960DT 可以进入 cooperative 计划；实际 UB、同步和容量边界仍需真机测试。 |

`arch92` 当前没有独立的 960DT 算法优化。它复用 `arch35` RegBase 代码，因此尤其需要
检查 CANN 对 920 编译宏、RegBase API、跨核同步及编译选项的支持。

### 算子注册与构建

| 文件 | 修改 | 原因 |
| --- | --- | --- |
| [attn_res_fwd_def.cpp](../op_host/attn_res_fwd_def.cpp) | 给 `AttnResFwd` 增加 `AddConfig("ascend960dt", config)`。 | 否则 Host 算子注册表不会为该 SoC 暴露此算子。 |
| [op_host/CMakeLists.txt](../op_host/CMakeLists.txt) | `ascend960dt` 使用与 `ascend950` 相同的 AttnResFwd 编译选项。 | 使新目标编译 Host/Device 算子时拿到需要的 include 和编译参数；这些参数尚未在 960DT 工具链验证。 |
| [csrc/build.sh](../../../build.sh) | 将 `ascend960dt` 加入 compute-unit 短名白名单。 | 让通用 CANN 构建脚本保留并传递该 compute unit。 |
| [csrc/build_aclnn.sh](../../../build_aclnn.sh) | 新增 `SOC_VERSION` 以 `ascend960dt` 开头时的分支，当前只将 `attn_res_fwd` 纳入自定义算子列表。 | 使本任务的 ACLNN 构建目标可被选择，同时不推断其他算子已经支持 A6。 |
| [setup.py](../../../../setup.py) | 增加 `SOC_VERSION=ascend960dt` 的错误提示示例。 | 用户未自动检测到 SoC 时，提供与新增构建路由匹配的设置提示。 |

### Python 设备识别与测试门控

| 文件 | 修改 | 原因 |
| --- | --- | --- |
| [hardware.py](../../../../vllm_ascend/device/hardware.py) | 增加 `AscendDeviceType.A6`、`ascend960dt` 构建时映射和 runtime SoC `270` 映射。 | 让插件构建配置和 `check_ascend_device_type()` 能表示 A6。`270` 目前是待目标环境确认的假设，不能当作已经验证的 runtime 值。 |
| [hardware_profile.py](../../../../vllm_ascend/device/hardware_profile.py) | 为 A6 注册最小 profile；仅开放 custom-op runtime 等基础能力，没有复制 A5 的 FP8、FlashAttention 或融合能力集合。 | profile 表必须覆盖新增设备类型；在硬件与软件栈完成验证前，保守避免扩大其他功能声明。 |
| [test_device_config.py](../../../../tests/ut/device/test_device_config.py) | 增加构建 SoC 和 runtime SoC 到 A6 的映射用例。 | 覆盖新设备识别规则。 |
| [test_hardware_profile.py](../../../../tests/ut/device/test_hardware_profile.py) | 增加 A6 profile 的能力集合、权重格式和实现矩阵预期。 | 确认新增设备有完整但保守的 profile。 |
| [test_attn_res_fwd.py](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_attn_res_fwd.py) | 将 A6 加入普通精度 E2E 设备门控。 | 使已构建的 960DT 测试环境可以覆盖常规算子路径。 |
| [test_attn_res_fwd_cooperative.py](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_attn_res_fwd_cooperative.py) | 将 runtime SoC `270` 加入 cooperative 测试白名单。 | 在 runtime 值匹配时运行跨核 cooperative 用例；必须先在目标 torch-npu 上确认该值正确。 |

## 三、编译与测试步骤

以下命令面向安装了目标版本 CANN、torch-npu 和 vLLM 依赖的 Linux 960DT
主机或容器。需要在包含本次改动的仓库根目录执行；本仓库的 Windows 开发环境
不适合运行 CANN 构建和 NPU E2E。

### 1. 检查设备和软件环境

先加载 CANN 环境并核对设备信息：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
python -c 'import torch_npu; print(torch_npu.npu.get_soc_version())'
```

当前 Python 路由假设 960DT 的 runtime SoC 值为 `270`。如果目标机返回其他值，
先确认对应 CANN/torch-npu 的官方设备映射并修正
[hardware.py](../../../../vllm_ascend/device/hardware.py) 和测试门控；不要用
跳过设备匹配的方式继续测试。

### 2. 构建并安装算子

在仓库根目录运行：

```bash
export SOC_VERSION=ascend960dt
export COMPILE_CUSTOM_KERNELS=1
export MAX_JOBS="$(nproc)"
uv pip install -e .
```

`setup.py` 在 `COMPILE_CUSTOM_KERNELS=1` 时会调用
[`build_aclnn.sh`](../../../build_aclnn.sh)。本次 960DT 分支选择
`attn_res_fwd`，再由 `csrc/build.sh` 以
`--pkg --ops=attn_res_fwd --soc=ascend960dt` 构建并安装 CANN 自定义算子；
随后 editable install 构建 vLLM-Ascend 扩展。若只是单独重建 CANN 算子包，
也可以运行：

```bash
bash csrc/build_aclnn.sh "$PWD" "$SOC_VERSION"
```

**注意：** `build_aclnn.sh` 会清理并重建
`vllm_ascend/_cann_ops_custom`。当前 960DT 分支只打包 `attn_res_fwd`，
因此在已有其他本地自定义算子的环境中执行前，应先备份或使用干净的工作环境。
这个构建分支只代表本任务的算子构建接入，不代表其他 ACLNN 算子已支持 960DT。

### 3. 运行设备识别与 profile 单测

在源码构建完成的环境中运行：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv \
  tests/ut/device/test_device_config.py \
  tests/ut/device/test_hardware_profile.py
```

这些用例检查 `ascend960dt`/runtime SoC 到 A6 的映射，以及 A6 hardware profile
的能力集合。它们不验证 CANN kernel 的编译和数值正确性。

### 4. 运行 960DT 算子精度回归

确保当前进程可见目标 NPU（按部署环境设置 `ASCEND_VISIBLE_DEVICES`），然后在
仓库根目录运行：

```bash
pytest -sv -rs \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_attn_res_fwd.py \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_attn_res_fwd_cooperative.py
```

检查 pytest 汇总和 skip reason：必须确认普通与 cooperative 用例确实在 A6
设备执行，而不是因为设备类型、runtime SoC、算子未加载或无 NPU 而跳过。
测试覆盖的形状和组合以这两个测试文件的参数化列表为准；重点关注 BF16 精度、
融合 add、输出 RMSNorm、bank 写回、token-group、非对齐 H 和 H 分段边界。
如果 `attn_res_fwd` 未注册或插件与 runtime SoC 不匹配，应先修复构建/设备映射，
不能将跳过的测试算作通过。

### 5. 检查和记录结果

提交前至少运行：

```bash
uvx --from ruff ruff check \
  vllm_ascend/device/hardware.py \
  vllm_ascend/device/hardware_profile.py \
  tests/ut/device/test_device_config.py \
  tests/ut/device/test_hardware_profile.py \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_attn_res_fwd.py \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_attn_res_fwd_cooperative.py
bash -n csrc/build.sh
bash -n csrc/build_aclnn.sh
git diff --check
```

记录 CANN/torch-npu 版本、`SOC_VERSION`、`torch_npu.npu.get_soc_version()`、
构建日志、pytest 通过/跳过/失败数和设备型号。若要报告性能，还需单独在 960DT
上对照基线测量；精度测试通过不能替代性能验证。

## 四、已做验证与未完成项

### 已完成的本地检查

- Ruff 对修改过的 Python 文件检查通过。
- `git diff --check` 通过。
- Python 文件语法解析通过；构建和 runtime SoC 映射可得到 A6。
- A6 hardware profile 初始化和保守能力断言通过。
- 静态确认 920 入口引用的 4 个 `arch92` 头文件存在，并确认 `ascend960dt`
  Host 注册和 `DAV_9201` tiling 路由存在。

上述结果只覆盖 Python 与静态集成，不代表 Device kernel 编译或 NPU 执行正确。

### 仍需在 960DT 环境完成

1. 记录目标机器实际的 `SOC_VERSION`、`PlatformAscendC::GetCurNpuArch()` 和
   `torch_npu.npu.get_soc_version()`；确认本次使用的 `ascend960dt`、`DAV_9201` 和
   runtime `270` 映射与目标 CANN/torch-npu 版本一致。
2. 使用目标版本 CANN 构建 `attn_res_fwd`，确认 `__CCE_AICORE__ == 920`、
   `NpuArch::DAV_9201`、RegBase API 和 Host 编译参数均可用。
3. 在 960DT 上运行普通及 cooperative AttnResFwd E2E，覆盖 BF16 精度、带/不带加法、
   输出 RMSNorm、bank 写回、token-group、非对齐隐藏维和 H 分段边界。
4. 若要声称性能适配，再对代表性 batch/hidden size 与正确 kernel key 做基线对比；
   当前没有 960DT 性能数据。
5. 只有在以上构建和真机回归通过后，才能将此状态描述为 960DT 上可正常使用。

当前 Windows 工作环境没有可用 CANN 编译器和 NPU；因此没有运行 CANN 构建、pytest
E2E 或真机精度/性能测试。此外，构建脚本的 Bash 语法检查也未能在本机执行，因为
Windows `bash` 启动的 WSL 没有可用发行版。
