# Host SDMA H2D 接入说明

CPU 已持有请求描述符、TopK 和可读 KV 页时，调用 `sdma::Selection::Run()`。
该入口负责 DU 分类、跨层 CPU Gather、分段 H2D 和回包发布。上游负责取得请求、提供设备地址并确认槽位可复用。
库无需 URMA、Torch 或独立的命令接收服务。接入时，在原有 CPU 收到请求和 TopK 的位置调用该库，
由库复用已有的 SelectionSession 和 SelectionPump。无需再为同一回包提交 URMA WRITE。

```text
请求描述符 + TopK → DU 判断命中与缺失 → 按层 Gather 缺失 KV → 分段 SDMA H2D → 发布 Completion
```

**先核对 KV 布局。** [Host Store](remote_kv_store.h) 和 [v5 回包协议](../aiv_urma/remote_du_protocol.h)
默认每个 Token 均为 656 B。接入其他规格时，需同步核对 KV 页内步长、回包大小、设备消费端布局与分配容量。
[360 B 原子测试](../prof/sdma-15k-360b/README.md)仅验证该规格下的聚合和搬运。

## 构建

在 Linux 上加载 CANN 环境，从算子仓根目录执行以下命令。

```bash
cmake -S host_offload -B tmp/host-sdma -DCMAKE_BUILD_TYPE=Release
cmake --build tmp/host-sdma --parallel 2
```

使用 CMake 集成时，在接入方工程中引入以下目标。将 `my_operator` 换为实际算子目标，
`OPS_ROOT` 指向本仓库根目录。若 CANN 未设置 `ASCEND_HOME_PATH`，配置时传入 `-DASCEND_CANN_PACKAGE_PATH=<CANN 目录>`。

```cmake
add_subdirectory("${OPS_ROOT}/host_offload" host_sdma_build)
target_link_libraries(my_operator PRIVATE host_sdma)
```

源码包含 `sdma_selection.h`，可选绑核另含 `sdma_placement.h`。示例还使用 `<algorithm>` 和 `<cstring>`。
需要 C++17、pthread 和 CANN Runtime。调用方负责初始化 ACL，创建、调用和销毁对象时使用同一个 ACL 上下文。

## 可选的线程绑核

在专用提交线程上使用 `sdma_placement.h`。首次初始化 ACL 前绑定运行时 CPU，
设备初始化完成后将当前线程切到提交 CPU，再创建 Selection。绑核只执行一次，不进入逐轮提交路径。

```cpp
sdma::ThreadPlacement placement{runtimeCpu, submitCpu};
placement.Validate(cpus);  // cpus 为显式指定的 Gather 主 Worker 列表
placement.BindForAcl();
// 调用方在这里完成 aclInit 和 aclrtSetDevice，并检查返回值。
placement.BindForSubmission();
```

两个逻辑 CPU 可以是同一物理核的 SMT 线程，均应避开 Gather 使用的物理核。
新建的运行时线程可继承初始化时的亲和性。若框架已初始化 ACL，只在专用提交线程上调用
`BindForSubmission()`，并确认所选 CPU 与已有回收线程错开。该接口不会迁移已有后台线程，
也不会自动恢复调用线程的亲和性。不要在框架共享线程上调用。

## 准备一次会话

- 使用原有 v5 分组协议。设置 `init.version = kSelectionVersion`、`init.reserved = kInitGroupGather`。
  `topology` 指定按序排列的 Full 层位置，从层 0 开始。每个 Full 层到下一个 Full 层前的共享层共用一次选择结果。
  `owners` 按 `[Full 层数, init.requests, init.slots]` 展开，记录设备各槽已驻留的 Token 编号，空槽填 -1。
- 传入已绑定的 [PageSource](remote_du_pages.h)。已有 Store 可通过 [BindPages](remote_store_binding.h) 获取。
  页表按层、稳定行号和逻辑页编号定位，每页 128 个 Token。调用方需保持页映射和数据有效。
- 设置 `options.validateTopk = true`，`options.concurrency = (init.batch + 15) / 16`。
  每组最多 16 个请求，最多两组。每个 Full 层的共享层数乘以配置组数不能超过 8。
- `targets` 包含 HBM 回包区、Completion 区和持有两者的 `owner`。两区分别至少容纳
  `kRawUbCommandSlots * kReplyStride` 和 `kRawUbCommandSlots * kRawUbCompletionStride` 字节。
  初始化时清零 Completion，设备消费者和发送方使用相同的地址、代次和槽位布局。

以下以 1 个 Full 层、2 个共享层、30 个请求为例。接入方提供 `owners`、`pages`、线程列表和设备内存。
在专用线程上构造一次会话，后续请求复用该对象。示例使用 3 个 Gather 物理核和 1 个提交物理核。

```cpp
using namespace remote_du;
Init init{kSelectionVersion, 30, 3, 131072, 8192, 256, 30, kInitGroupGather, 41, {}};
SelectionTopology topology{1, {0}};
ExecutionOptions options;
options.validateTopk = true;
options.concurrency = (init.batch + kMaxGroup - 1) / kMaxGroup;
options.workers = 3;  // cpus 和 siblings 各提供 3 个一一对应的逻辑 CPU
options.gatherPipelineBytes = 2 * 1024 * 1024;
sdma::DeviceTargets targets{{staging, stagingBytes}, {completion, completionBytes}, owner};
sdma::Selection sender(init, topology, owners, pages, options, cpus, siblings, targets);
```

## 从 CPU 提交请求

每轮仅为第一共享层提交 `DuAndGather`。若上游已有完整的 v5 请求，可直接填入
[sdma::Command](sdma_selection.h) 的 `request`、`rows`、`topk` 和 `topkCount`，按组调用一次 `sender.Run(commands)`。
同组后续层自动复用 Miss 计划，各自读取对应层的 KV。

下例沿用上述会话，假设本轮所有请求均活跃且按稳定行号排列。`topk` 是调用方准备的连续
`std::vector<int32_t>`，形状为 `[30, 4, 2048]`。每路索引严格递增，且小于对应行的 `boundTokens`。
`applied` 为设备已确认的各层各行消费代次，首轮全零。示例只读取 Full 层 0 的行。

```cpp
// step 从 0 开始。按 v5 协议将每步代次周期向上对齐到 8。
const uint32_t groups = options.concurrency;
const uint64_t period = ((init.layers * groups + 7) / 8) * 8;
const size_t rowElements = kQueries * kTopk;
std::vector<sdma::Command> commands(groups);
for (uint32_t g = 0; g < groups; ++g) {
    auto& cmd = commands[g];
    auto& r = cmd.request;
    const uint32_t first = g * kMaxGroup;
    r.version = kSelectionVersion;
    r.mode = kMode;
    r.layer = 1;  // Full 层 0 后的第一共享层
    r.group = g;
    r.batch = std::min(kMaxGroup, init.batch - first);
    r.generation = step * period + r.layer * groups + g + 1;
    SelectionFields fields{r.generation, 0, 0, uint32_t(SelectionOperation::DuAndGather), 0};
    std::memcpy(r.reserved, &fields, sizeof(fields));
    for (uint32_t i = 0; i < r.batch; ++i) {
        const auto row = first + i;
        cmd.rows[i] = {pages->handles[row], applied[row], pages->versions[row], row, 0};
    }
    cmd.topk = topk.data() + first * rowElements;
    cmd.topkCount = r.batch * rowElements;  // 元素数
    r.payloadBytes = cmd.topkCount * sizeof(int32_t);
}
sender.Run(commands);
```

例中第一步两组的第一共享层代次为 3、4，第二共享层为 5、6。设备根据
`(generation - 1) % kRawUbCommandSlots` 选槽，并检查 Completion 中的完整代次。
多 Full 层时，`SelectionFields.selectionGroup` 应填入对应 Full 层在拓扑中的下标。

## 完成与回收

- 单线程调用。Worker 直接写入锁页缓冲区。各段 Payload 就绪后开始传输，全组就绪后在同一流上依次写入
  Metadata 和 8 B Completion，最后记录 Event。零 Miss 仍发布元数据及 Completion。
- `Run` 成功返回表示所有组的尾事件及 CPU 收尾已完成，TopK 可复用。设备确认消费前不能覆盖 HBM 槽位。
  调用方取得消费结果后，可用 `sender.Session().Quiescent(applied)` 校验并回收计划。
  `applied` 的长度为 `init.layers * init.requests`，Full 层对应行保存本轮第一共享层的代次。
  只在回收成功后复用槽位或通过 `RefreshSource` 更新页表。不能用传输完成代替消费确认。
- 运行异常时停止提交，销毁发送对象并等待 Worker 退出后再释放 TopK。排空失败时不得复用设备目标区。
  `Drain()` 仅用于终止会话。调用方还需保证设备消费期间目标内存有效。
