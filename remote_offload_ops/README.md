# A5 C8 MTP 远端 KV 卸载原型

## x86 Host → NPU · SDMA 接入

当 CPU 已有请求信息、TopK 和可读 KV 页时，可调用 C++ 库 `host_sdma` 将缺失的 KV 搬到 NPU。
接入点为 [sdma::Selection::Run](host_offload/sdma_selection.h)。调用方提供设备回包区和完成标记区，并在设备消费后归还槽位。
该库可独立构建，无需 URMA。请求和 TopK 如何到达 CPU、新 KV 写回、框架后端选择及 NPU 消费仍由接入方负责。

| 代码位置 | 主要改动 |
|---|---|
| [sdma_selection.cpp](host_offload/sdma_selection.cpp) | 复用 DU 分类、跨层 Miss 计划和 SelectionPump，接入分段 H2D 提交与完成查询 |
| [remote_du_session.h](host_offload/remote_du_session.h) | Gather 直接写入锁页回包区，x86 满足对齐条件时使用流式写入 |
| [sdma_transport.cpp](host_offload/sdma_transport.cpp) | 管理锁页内存、专用 ACL 流和尾事件，按 Payload、Metadata、Completion 的顺序写入 HBM |
| [sdma_placement.h](host_offload/sdma_placement.h) | 支持为 ACL 初始化和 H2D 提交分别绑核 |

先按[接入说明](host_offload/host_sdma.md)编译、构造会话和提交请求。独立测量 CPU Gather 与 SDMA 搬运时，使用[原子测试](microbench/offload-components/sdma/README.md)。

**16 卡并发时，4 核和 6 核均达到每卡 P99 < 550 μs 的目标。** 每卡每次 15,000 个 Token，360 B/Token，分段 2 MiB。
下表为固定 Miss 计划的 Gather + H2D 耗时，未计入 DU 分类、设备消费或模型计算。

| 每卡物理核 | 平均耗时 (μs) | 4 轮中最高单卡 P99 (μs) | 达标卡次 |
|---:|---:|---:|---:|
| 6 | 330.97 | 396.545 | 64/64 |
| 4 | 440.34 | 531.129 | 64/64 |

仓库默认 KV 布局为 **656 B/Token**。上表使用单独的 360 B 测试构建。详见[测试条件、逐卡结果和长尾](prof/sdma-15k-360b/README.md)。

## 独立构建与冒烟测试

在 Linux 上加载 CANN 环境后，从仓库根目录构建。业务接入只需 `host_sdma` 静态库。

```bash
cmake -S host_offload -B tmp/host-sdma -DCMAKE_BUILD_TYPE=Release
cmake --build tmp/host-sdma --target host_sdma --parallel 2
```

基准工程会一并构建该库。下面的示例使用逻辑卡 0，运行前请按实际分配的设备修改卡号，并使用新的输出目录。

```bash
src=microbench/offload-components/sdma
cmake -S "$src" -B tmp/sdma-build -DCMAKE_BUILD_TYPE=Release
cmake --build tmp/sdma-build --target sdma_bench --parallel 2
python3 "$src/run.py" --device 0 --matrix smoke --output tmp/sdma-smoke
```

这两条构建路径都只用到 `aiv_urma/` 中的三个协议头。
[raw_topk_protocol.h](aiv_urma/raw_topk_protocol.h) 定义 TopK 消息格式，
[remote_du_protocol.h](aiv_urma/remote_du_protocol.h) 定义 DU 请求和回包布局，
[remote_store_protocol.h](aiv_urma/remote_store_protocol.h) 定义 Store 交互格式。
无需编译 Torch 扩展或安装算子包。

## DU 索引和槽位复用

业务入口接收 TopK。[CPU DU](host_offload/sorted_du.h) 按源层和稳定请求行维护
`tokenSlots[token]` 与 `owners[slot]` 两张表。每次合并四路 TopK，去重、判断命中并为缺失 Token 选择槽位。
[SelectionSession](host_offload/remote_selection_session.h) 让同组的共享层复用这次选择，按各层页表读取 KV。

[传输模块](host_offload/sdma_transport.cpp) 依次写入数据、元数据和完成标记。
尾事件完成后，Host 可以复用发送缓冲。设备消费完成后，调用方还要按[代次约定](host_offload/host_sdma.md)归还槽位。
独立基准预先给出 Miss 计划，跳过了 DU 分类。业务只提供 TopK 时仍需要这一步。
