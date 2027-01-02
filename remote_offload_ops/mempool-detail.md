# 共享内存池详细代码变更清单

> 本文保留历史设计和实验记录。当前分支的构建与运行方式见[Host SDMA 接入](README.md)。

> 本文是 [`mempool.md`](mempool.md) 的实施索引，不另行定义架构或协议语义。
> 任一代码变更必须在本文中找到变更编号，并能反向核对到 `mempool.md` 的明确章节。
> 若实现过程中需要改变既有语义，应先更新 `mempool.md`，再更新本文和代码。
> 2026-09-18：两种shared placement以主文§12.1和本文件§17为准。
> 下文旧的“Pool生成本地full的KSC计划”路线仅为历史设计，不是新local模式的实现要求。
> 2026-10-19：启动capture/直通PUT见§18；优先于旧版图外TCP PUT和延迟capture描述。

## 1. 目标、边界与实施原则

目标是在不破坏现有本地卸载和 fixture 测试的前提下，逐步打通：

```text
框架真实满页
  → 共享 Store PUT
  → PUT_DONE
  → DU session BIND/REFRESH
  → LISSend/PoolDU 产生唯一计划
  → 本地 full 层 KSC 或远端 shared 层 FETCH
  → SFA/CopySFA
  → APPLIED
```

最小侵入约束如下：

1. `local_all` 继续是默认配置；没有显式选择远端 placement 时，框架行为不变。
2. 当前 `remote_du` v3、`FixtureStore`、`urma_mock_pool` 命令行和现有单测保持可用；真实 Store 使用新协议版本，不在 v3 中重解释字段。
3. 第一阶段只替换 `Session::Token()` 的数据来源，不改 `sorted_du::State`、Classify/Allocate/Commit 算法、records/routes 语义和 URMA 回包方式。
4. 图外控制接口和图内算子严格分层。OPEN/CREATE/PUT_DONE/BIND/REFRESH/CLOSE 不注册成设备算子。
5. Channel、jetty、SQ/CQ、command/reply/completion、region GVA 等通信资源由 C++ runtime 持有，不进入 Torch Schema 或 FX placeholder。
6. 显式 `generation` 和 `ordering_ticket` 暂时保留；在持续运行和 GraphEx 正确性稳定前不进一步隐藏。
7. 远端页目录以 Store 为唯一权威；框架只保存 handle、done/bound 水位和返回版本，不保存远端物理地址表。
8. `DSAResidentTokenPool.cache_slots` 继续是本 D endpoint 的 token→HBM slot residency；不新增第二张 mirror。
9. 首版允许同步 TCP PUT；异步 Pool URMA READ 是不改变 PUT_DONE 语义的后续优化。
10. 临时穿刺放入被忽略的 `tmp/`；正式回归必须直接调用生产协议、Store、DU 或设备算子。

对应方案：`mempool.md` §2.4、§3、§4、§7.5、§7.7、§12、§13。

## 2. 变更编号与依赖关系

| 编号 | 交付物 | 前置 | 是否首个闭环必需 | 对应 `mempool.md` |
| --- | --- | --- | --- | --- |
| `MP-ABI-01` | 固定宽度公共类型、能力和 Store wire | 无 | 是 | §6.1、§7.0、§8 |
| `MP-STORE-01` | 共享 backing、region、请求页目录 | `MP-ABI-01` | 是 | §5.3、§6、§7.9.4 |
| `MP-PUT-01` | CREATE、同步 PUT、PUT_DONE | `MP-STORE-01` | 是 | §7.1–§7.3、§11.1–§11.2 |
| `MP-SERVER-01` | 一 Store、多服务端口 wrapper | `MP-PUT-01` | 是 | §5.1–§5.2 |
| `MP-DU-01` | DU BIND/REFRESH 与真实 page base | `MP-STORE-01` | 是 | §6.0.3、§7.4–§7.5 |
| `MP-WIRE-01` | remote DU v4 descriptor | `MP-DU-01` | 是 | §2.4、§3.1、§8 |
| `MP-CLIENT-01` | 图外 C++/pybind 控制客户端 | `MP-ABI-01` | 是 | §7.0、§7.9.1 |
| `MP-FW-01` | 框架 Store facade、placement 与三水位 | `MP-CLIENT-01` | 是 | §6.2–§6.4、§12 |
| `MP-E2E-01` | 真实 PUT→DU/Get→CopySFA 闭环 | 上述首版项 | 是 | §11.3、§13.3 |
| `MP-QUEUE-01` | SQ/CQ、reply credit 和长期复用 | `MP-E2E-01` | 连续运行必需 | §11.3.7、§13.1 P2 |
| `MP-PLAN-01` | PLAN_READY 与共享计划缓存 | `MP-QUEUE-01` | GLM5.2 必需 | §10、§12.1.1 |
| `MP-FETCH-01` | shared layer FETCH/DATA_READY | `MP-PLAN-01` | GLM5.2 必需 | §7.7、§12.1 |
| `MP-APPLIED-01` | CopySFA 完成 ring＋常驻 AICPU | `MP-PLAN-01` | 性能路径必需 | §10.2、§12.1.4 |
| `MP-PUT-02` | 图内异步 PUT、Pool URMA READ | `MP-E2E-01` | 否 | §7.7、§11.2 |
| `MP-GRAPH-01` | GraphEx 双流与稳定地址验收 | 稳定 eager 闭环 | 最终验收必需 | §11.3、§13.1 P4 |
| `MP-TP-01` | TP2 producer 协调、64 heads | `MP-E2E-01` | GLM5.2 必需 | §7.1.1、§13.1 P3 |
| `MP-PD-01` | PD attach/detach 与源页回收 | `MP-TP-01` | 首版否 | §11.0–§11.1、§13.1 P5 |

严格依赖主线：

```text
ABI → Store → PUT → Server ─┐
              Store → DU ───┼→ Client/Framework → eager闭环 → Queue
                             └───────────────────────────────┘
Queue → shared Plan → FETCH/CopySFA/APPLIED → GraphEx/TP2 → PD
```

## 3. 公共 ABI 与协议

### 3.1 新增 Store 控制协议（`MP-ABI-01`）

新增文件：

- `aiv_urma/remote_store_protocol.h`

实现内容：

- 固定端序和固定宽度的消息头；禁止直接发送含 `std::string`、指针或 ABI 相关 padding 的对象。
- OPEN、CREATE、PUT、WAIT_PUT_DONE、QUERY_PAGE_TABLE、CLOSE_REQUESTS 的 opcode、请求和响应。
- `PoolCapabilities`、`StoreLayout`、`RemotePageRef`、`RemotePageTableHeader` 的 wire 版本。
- CPU Tensor 批量返回的列数、dtype、无效值和最大数量常量。
- `store_identity` 必须包含进程重启后变化的实例身份；旧 handle 不能只靠 endpoint 重新解释。

公共逻辑类型复用主文 §6.0–§6.2。以下列出与本清单相关的项；StoreLayout 完整字段仍按主文，
不把此处简写另做一个 wire 版本：

```cpp
using StoreId = uint64_t;
using RequestHandle = uint64_t;
using RemotePageTableVersion = uint64_t;
using LogicalPage = int32_t;  // -1 无效
using RequestRow = int32_t;  // -1 无效
using PayloadLayer = uint32_t;
using RegionId = uint32_t;
using StoreRegionId = uint32_t; // Store backing 身份，与连接注册 RegionId 独立

struct StoreLayout {
    uint32_t page_tokens;       // 首版 128
    uint32_t token_bytes;       // 首版 656
    uint32_t payload_layers;
    uint32_t format;            // packed C8 656
};

struct RemotePageRef {
    StoreRegionId region_id; // 0 无效
    uint32_t reserved;       // 0
    uint64_t offset;         // 页相对 backing 的字节偏移；不是物理块号
};
```

`RemotePageRef` 只跨 Store 控制面；NPU 数据面不接收它。DU 控制线程在 BIND/REFRESH 时把它解析成本进程可直接访问的 `uint8_t* page_base`。

能力位至少实现：

```cpp
kPutCpuBytes | kSelectGet | kPackedC8_656
```

`kPutPullUrma`、`kSelectPlan`、`kFetchShared`、`kAsyncApplied` 只有真实实现后才返回，不能为了通过配置检查提前宣称。

对应方案：§6.0、§6.1、§7.0、§8。

### 3.2 新增 remote DU v4，保留 v3（`MP-WIRE-01`）

修改文件：

- `aiv_urma/remote_du_protocol.h`
- `host_offload/remote_du_pump.h`
- `host_offload/remote_du_session.h`

要求：

- 现有 `kVersion == 3` 的结构、offset、reply layout 和 fixture 入口不改。
- 新协议放入独立命名空间或使用明确的 `V4` 类型，不能用条件编译改变同名结构尺寸。
- v4 每请求描述符固定 32B：

```cpp
struct alignas(32) DuRequestDescriptorV4 {
    uint64_t request_row_plus_one;
    uint64_t applied_generation;
    uint64_t remote_page_table_version;
    uint64_t reserved;
};
```

- v4 不发送 `tailBegin`、`committedTokens`、`queryLengths[4]`、`validTopk[4]`。
- Pool 只接收逻辑 TopK token，并用 binding 中的 `D_bound` 校验 `0 <= token < D_bound`；不推导 NPU tail 或因果 mask。
- v3 `requestHandle=row+1` 的旧命名继续只代表 session row；全局 Store handle 永不直接作为 DU 数组下标。

第一版接入方式：在 host 收包处分派 v3 fixture 和 v4 shared 两条入口；不要在热循环内对每个 token 判断协议版本。

对应方案：§2.4、§3.1、§7.7、§8、§9。

### 3.3 协议验证

新增正式 Host 测试：

- `test/test_remote_store_protocol.cpp`
- 扩展现有 `test/test_remote_du_protocol.cpp`（若实际文件名不同，扩展现有生产协议测试，不新增替身测试）。

覆盖：结构尺寸/对齐、大小端编码、最大长度、截断报文、v3/v4 严格分派、旧版本拒绝新字段、store identity 不匹配。

## 4. Pool 侧 Store 与服务编排

### 4.1 共享 Store（`MP-STORE-01`）

新增文件：

- `host_offload/remote_kv_store.h`
- `host_offload/remote_kv_store.cpp`

核心接口：

以下声明是拟实现的合同；注释中的“返回”均指成功返回。控制接口在 capture/replay 外调用，
失败通过异常/协议错误向调用者传播；部分页写入不承诺回滚，调用者不能据此推进 done/bound。

```cpp
class RemoteKvStore {
public:
    // 返回本 Store 实例身份；供建链和旧 handle 校验，不访问或分配 KV。
    StoreId id() const;
    // 返回本实例固定的页/格式/层布局；引用有效期为 Store 对象存活期。
    const StoreLayout& layout() const;

    // 批量创建请求身份，specs 为 N 个 namespace/request_id/容量描述。
    // 相同身份且配置一致时复用 handle，冲突则失败；结果与输入逐项对应。
    // 只建立目录，不证明任何 KV 页已写入，也不创建 D 的 residency。
    std::vector<CreatedRequest> Create(
        ArrayView<const CreateRequestSpec> specs);

    // 同步写入一个 payload layer 的 N 个完整 packed 页，可跨多个请求。
    // handles[i]/pages[i] 为目的请求及请求内逻辑页号，目的物理块由 Store 分配。
    // packed_pages 是 CPU 连续原始字节，长度 N*128*656；第 i 段对应第 i 个目的页。
    // 返回时本批字节及单页 READY 记录已写完，输入视图不再被持有，可复用源 buffer。
    // 自动检查全部 required layers 的连续前缀；满足条件时推进 PUT_DONE 版本/水位。
    // 仅本批 PUT 成功不保证请求目标前缀已完整；调用者仍用 WaitPutDone 确认。
    // 不更新 DU binding/HBM mirror，不允许覆盖已进入 PUT_DONE 前缀的页。
    void PutPackedPages(
        PayloadLayer layer,
        ArrayView<const RequestHandle> handles,
        ArrayView<const LogicalPage> pages,
        ArrayView<const uint8_t> packed_pages);

    // 等 N 个请求各自达到 target_full_pages[i] 指定的连续前缀，单位为页。
    // 返回每请求的 handle、可读版本、实际已完成前缀，顺序与 handles 一致。
    // 只等待/查询 PUT 自动产生的状态，不搬运 KV，不另行发布，不推进 D_bound。
    // 实际前缀可超过目标；全部成功后框架才接受整批结果，随后执行 Bind/Refresh。
    std::vector<PutDoneRequest> WaitPutDone(
        ArrayView<const RequestHandle> handles,
        ArrayView<const uint32_t> target_full_pages);

    // DU 控制线程取得指定 handle/version 的不可变页表快照；不隐式取最新版本。
    // 返回 region/块定位及该版本前缀，供本进程解析 page_base；不返回 NPU GVA。
    // 快照及其引用页的生命周期覆盖 DU binding、plan 和在途 DMA。
    RemotePageTableSnapshot GetPageTable(
        RequestHandle handle,
        RemotePageTableVersion version) const;

    // 请求已停发并经 DU drain 后调用；禁止新 PUT，确认 binding/plan/DMA 已排空。
    // 返回表示这些请求完成逻辑关闭；物理页允许按作业规则延迟回收。
    // 不关闭其他请求/session；drain 失败不能据此释放仍可能被 DMA 访问的内存。
    void CloseRequests(ArrayView<const RequestHandle> handles);
};
```

`ArrayView` 表示当前 C++17 构建中仅含 `pointer + size` 的非 owning 视图；也可复用仓库已有
等价类型。Host Store 不为使用 `std::span` 升级语言标准，也不为使用 `c10::ArrayRef` 引入
Torch 依赖。

内部数据结构最小集合：

```cpp
struct RequestDirectory {
    uint32_t token_capacity;
    uint32_t done_full_pages;
    RemotePageTableVersion version;
    // CREATE 时 resize 到 L*ceil(token_capacity/128)，其后 PUT 不扩容。
    // [payload_layer][logical_page] -> RemotePageRef；只填对应有效项。
    std::vector<RemotePageRef> pages;
    // 与 pages 同容量，CREATE 时置零，单页完成后更新。
    std::vector<uint8_t> ready;
    // CREATE 时分配 L 项；增量推进每层前缀，不反复扫描 L*P 全目录。
    std::vector<uint32_t> ready_prefix_by_layer;
};

struct Region {
    StoreRegionId id;
    uint32_t block_bytes;       // 128 * 656 = 83,968B
    uint32_t block_count;
    uint8_t* local_base;
};
```

职责和不变量：

- Store 按 layer-first 组织物理 region；逻辑页身份仍是 `(request, payload_layer, logical_page)`。
- `PutPackedPages` 分配目的块、复制 128 × 656B 原始字节并写 READY；禁止 FP8 数值转换。
- 同一请求/层/页首版只允许一个 writer；已进入 PUT_DONE 前缀的页不可覆盖。
- `K_done = min(required payload layers 的连续 READY 前缀)`。
- 只有页数据和页记录都完成后，才以 release 顺序推进 `done_full_pages/version`。
- page-table snapshot 在读者、plan 和 DMA 排空前保持有效；首版可延迟到整个作业结束统一回收。
- Store 不包含 `sorted_du::State`、owners、mirror 或 destination slot；这些属于每个 D 的 DU session。

兼容实现：把当前 `Session` 内的 `backing_ + FillToken + pageBases_` 抽象为 `FixtureStore`，但不强制移动所有代码。最小改动可以先引入只读 `TokenSource` 接口，由 fixture 和 shared binding 分别提供地址。

对应方案：§4、§5.3–§5.4、§6、§7.2.1、§12。

### 4.2 Store 控制 handler（`MP-PUT-01`）

新增文件：

- `host_offload/remote_store_control.h`
- `host_offload/remote_store_control.cpp`

职责：

- 解析 `remote_store_protocol.h`，校验 batch 长度和 layout。
- OPEN 返回真实 capability。
- CREATE 以 `(producer_namespace, request_id)` 幂等创建请求；相同键但容量/layout 不同则失败。
- 同步 PUT 首版在 socket 收到完整 payload 后调用一次 `PutPackedPages`，不拆成三次客户端上传。
- WAIT_PUT_DONE 等真实 Store 状态，不使用 sleep 推断完成。
- QUERY_PAGE_TABLE 只返回指定 handle/version 的不可变快照。
- CLOSE_REQUESTS 只回收已无 session/plan/DMA 引用的请求；首版可标记关闭并延迟回收。

PUT_DONE 返回连续 CPU 列：

```text
request_handles             INT64[N]
remote_page_table_versions  INT64[N]
done_full_blocks            INT32[N]
```

PUT_DONE 不是另一笔数据搬运，也不替代 APPLIED。

对应方案：§7.1–§7.3、§7.9.4、§11.3.4–§11.3.6。

### 4.3 多端口服务 wrapper（`MP-SERVER-01`）

新增文件：

- `host_offload/urma_pool_server.h`
- `host_offload/urma_pool_server.cpp`
- `test/urma_mock_pool/urma_pool_server.cpp`

修改文件：

- `test/urma_mock_pool/build.sh`
- 相关 CMake/构建源文件列表（以当前构建脚本实际入口为准）

进程模型：

```text
UrmaPoolServer
  ├─ 1 × RemoteKvStore
  ├─ 1 × StoreControlService（OPEN/CREATE/PUT/PUT_DONE）
  └─ N × RemoteDuService（每个 NPU endpoint 独立 session/URMA 资源）
```

要求：

- Store 和 DU 分别监听明确端口；新增连接不能覆盖或关闭已有 DU endpoint。
- DU 断链只销毁该 session 的 residency、worker 和通信资源，不删除共享 Store 请求数据。
- 现有 `urma_mock_pool` 可执行文件和默认参数不变；新 wrapper 使用新二进制名或显式 `--shared-store`。
- 所有 listener、worker 和 DMA 资源有明确 join/drain 次序。
- 首版不实现在线负载均衡、prefix cache 淘汰或跨 Pool fan-out。

建议新命令形态：

```text
urma_pool_server \
  --store-port <port> \
  --du-port <port> \
  --store-bytes <bytes> \
  --payload-layers <L> \
  --requests <R> \
  --source-capacity <C> \
  --slots <S>
```

具体 URMA/EID/CPU affinity 参数复用现有 `urma_mock_pool` 解析逻辑，避免维护第二套语义。

对应方案：§5.1–§5.4、§11.3.2、§11.3.9。

## 5. DU：绑定真实 Store，但不重写算法

### 5.1 Session binding（`MP-DU-01`）

修改文件：

- `host_offload/remote_du_session.h`
- `host_offload/remote_du_pump.h`

新增进程内结构：

```cpp
struct BoundRequest {
    RequestHandle request;
    RemotePageTableVersion version;
    uint32_t done_full_pages;
    uint32_t bound_tokens;             // D_bound
    // 首次 BIND resize 到 L*ceil(C/128)，REFRESH 只补静止点确认的增量。
    std::vector<uint8_t*> page_bases;  // [payload_layer][logical_page]
    bool accepting;
};

struct BindRequestSpec {
    uint32_t row;
    uint32_t reserved;
    RequestHandle request;
    RemotePageTableVersion version;
};
```

新增控制方法：

```cpp
// 静止点绑定 specs 中的 row→handle/指定版本，解析页表并初始化本 D 的 cold DU。
// 返回与 specs 等长、同序的 BoundBatch；只有成功 ACK 后该版本才可用于 SELECT。
// 不继承 P 或其他 D 的 HBM slot，不重新分配框架 stable row。
std::vector<BoundRequestResult> Bind(ArrayView<const BindRequestSpec>);
// 静止点安装已绑定 row 的指定新版本；保留已有 DU residency。
// 返回实际安装版本及其前缀，不以 Store 最新水位替代；调用者据此推进 D_bound。
std::vector<BoundRequestResult> Refresh(ArrayView<const RefreshRequestSpec>);
// 框架先停发并完成本地消费者，再等待真实最终确认、plan/gather/回包 DMA 排空。
// 成功后逻辑解绑这些 row；首版作业内不复用 row，不删除 Store payload。
void DrainRows(ArrayView<const uint32_t> rows);
```

对当前 `Session` 的最小修改：

1. 保留现有 fixture 构造函数和 `FillToken`。
2. 新增 shared-store 构造/工厂，接收 Store 引用和 session 配置。
3. 将 `Token(layer,row,token)` 的地址来源改成可选择的 `FixtureStore` 或 `bindings_[row].page_bases`。
4. `Start()` 在 v4 路径校验 row 已绑定、descriptor version 等于 binding version、TopK token 小于 `bound_tokens`。
5. `Refresh()` 只追加/替换不可变页表快照和 bound 水位，不重置 `sorted_du::State`。
6. BIND/REFRESH 只能在该 row 没有 active plan、gather、回包 DMA 或未完成消费时执行。
7. `DrainRows()` 先停止接单，再等待 busy、Pump stage、DMA/CQE、APPLIED 全部完成；首版不复用 row。

明确不改：

- `ClassifyUnion()`、`AllocateMissSlots()`、`CommitIndexUpdate()`；
- `Install{token,slot,victim_token}`、routes 和 payload 布局；
- gather 的 656B 复制语义；
- 每 D endpoint 私有的 `sorted_du::State/owners`。

对应方案：§3.3、§4、§6.0.3、§7.4–§7.5、§12。

### 5.2 PLAN_READY 与共享计划（`MP-PLAN-01`，第二阶段）

修改文件：

- `host_offload/remote_du_session.h`
- `host_offload/remote_du_pump.h`
- `aiv_urma/remote_du_protocol.h`

新增 Pool 内部对象：

```cpp
struct PlanKey {
    SessionId session;
    uint32_t selection_group;
    uint64_t plan_generation;
    uint16_t network_group;
};

struct PlanSnapshot {
    // 均为计划槽 backing 的只读非 owning 视图，仅覆盖本轮有效项。
    // backing 在 Connect 时分配；SELECT 构建完成后至计划释放不再改变。
    ArrayView<const InstallRecord> records;
    ArrayView<const uint32_t> routes;
    ArrayView<const RequestRow> rows;
    ArrayView<const uint32_t> record_offsets; // [b+1]，逐请求 record 范围
    ArrayView<const uint32_t> query_offsets;  // [b,5]，每请求四路 routes 范围
    ArrayView<const RequestHandle> handles;  // [b]，创建时的绑定身份
    ArrayView<const RemotePageTableVersion> versions; // [b]，固定页表快照
};

struct PlanControl {
    // 可变生命周期头，与 immutable snapshot 分开；不包含每条 miss 的计数器。
    PlanKey key;
    uint32_t pending_payload_layers;
    bool applied;
};
```

以上为 Pool 进程内类型，不进入 wire/Torch Schema。槽的写入视图只在 SELECT 构造期间使用；
发布 PLAN_READY 后 FETCH 取得只读视图。实际 job 完成、DMA 完成与层消费确认须分别记账，
不能以单个 pending 计数替代所有回收条件；沿用主文 §11.3.7 的 credit 和生命周期。

功能：

- `SELECT_PLAN` 只完成 Classify/Allocate 和 records/routes，立即发布 PLAN_READY。
- plan 是 selection group 内唯一的 victim/destination/routes 事实；full/shared 层不得重新做 DU。
- plan 与单层 reply slot 解耦，直到所有 payload layer 和最终 APPLIED 完成才释放。
- 现有 `DU_AND_GATHER` 保留给 `remote_all` 功能对照和 fixture。

对应方案：§10、§12.1.1。

### 5.3 GATHER_ONLY（`MP-FETCH-01`，第二阶段）

修改/新增文件：

- `host_offload/remote_du_pump.h`
- `aiv_urma/remote_du_protocol.h`
- `torch_extension/csrc/npu_pool_fetch_shared.cpp`
- `csrc/src/pool_fetch_shared/`
- `torch_extension/csrc/ops_def_registration.cpp`

目标设备接口：

```cpp
// 图内异步提交 FETCH：只提交已存在 plan 的指定层取数请求，不重新执行 DU。
// status 是提交结果；payload 真正可读由 DATA_READY 通知，后续 CopySFA 消费。
pool_fetch_shared(
    Tensor packed_kv,                // NPU [P,128,1,656]，已登记的层 view；本算子不读写 KV
    Tensor request_rows,             // NPU INT32[B]，session stable row
    Tensor plan_generation,          // NPU INT64[G]，引用 full 层创建的 plan
    Tensor transfer_generation,      // NPU INT64[G]，本次层传输的独立代次
    Tensor(a!) ordering_ticket,      // NPU INT64[G,2]，generation/error 依赖
    Tensor(b!) status) -> ()         // NPU INT64[B,4]，generation/error/submitted_requests/0
```

功能：

- wrapper 通过 `packed_kv` 的注册地址在隐藏 runtime 中确定 payload layer；Pool wire 不携带 NPU 物理页目录。
- Pool 按现有 plan 的 miss token 查指定 payload layer，gather 并 URMA WRITE。
- `DATA_READY` 只代表该层 payload/reply 完整可见，不代表 CopySFA 已安装或 plan 可释放。
- 每层归还自己的 reply/staging credit；plan 生命周期延续到组末。

对应方案：§7.7、§10、§11.3.7、§12.1。

### 5.4 预分配审计与热路径执行约束

本节落实主文 §7.0.1，属于 `MP-STORE-01/MP-DU-01/MP-PLAN-01/MP-QUEUE-01/MP-FW-01`，
不新增公开接口或要求用户设置另一组容量开关；容量由既有模型/连接能力和调度上限推导。

**当前代码核对结果：**

- `host_offload/sorted_du.h`：`owners_/marks_/misses_/free_/tokenSlots_` 在 State 构造时分配；
  `merge_` 是固定数组。当前 Merge/Classify/Allocate/Commit 不调用 resize/reserve/push_back。
- `sorted_du::MissPlan` 的 origins/routes/counts 为 `std::array`；每 job 持有一份，
  Classify 只清四个 counts。没有逐 query 构造 vector。
- `remote_du_session.h`：states/backing/pageBases 在 Session 构造时建立，contexts/jobs 为
  固定数组。当前 `PollPrepare` 算 offsets，worker 将有效 routes 和 records 写入 reply，
  这属于已有打包流量，并非 vector 动态扩容。
- 目前不存在 PlanSnapshot 缓存或 shared FETCH；本节约束未来实现，不声称它们已测得零开销。
- State 当前按 layer/row 保存；shared 模式按 selection group/row 归属时，保留这一分配策略，
  不顺带重写 Classify 算法。已有 marks 清零成本依然存在，预分配不会消除它。

**所有拟议 vector 的分配分类：**

| 容器/返回值 | 是否在每层数据热路径上 | 分配与复用决定 |
| --- | --- | --- |
| `Create → vector<CreatedRequest>` | 否，图外接入 | 保留 owning 返回；同序批量返回，允许一次结果分配 |
| `WaitPutDone → vector<PutDoneRequest>` | 否，但满页 step 会等待它 | 保留返回 ABI；RPC 小结果允许分配，大块暂存预分配；计入整步时间 |
| `Bind/Refresh → vector<BoundRequestResult>` | 否，静止点控制 | 保留返回 ABI；内部 pageBases 不因返回结果而复制/扩容 |
| `RequestDirectory.pages/ready/ready_prefix_by_layer` | PUT 路径 | CREATE 分配最终容量，PUT 只按下标填充并推进前缀 |
| `BoundRequest.page_bases` | SELECT/FETCH 读取 | 首次 BIND 分配容量，REFRESH 补增量；worker 使用固定地址 |
| `PlanSnapshot.records/routes/rows` | 是 | 已改为只读 ArrayView；Connect 分配背后的计划槽，逐轮只写有效区 |
| `PlanSnapshot.offsets/handles/versions` | 是 | 同一计划槽内预分配；为共享计划固定路由边界及绑定身份 |
| `RemoteDeviceRuntime.rows/layer_to_selection_group` | wrapper/发送读取 | Connect 分配，rows 在静止点更新，层映射不变 |
| 主文 server config 的 poll/gather CPU、endpoint 列表 | 否 | 启动分配并冻结，不在接单时重建 |
| 主文 `PlanRef` 的 Span/本文 ArrayView/c10::ArrayRef | 是或图外 | 都不 owning、不分配；不能指向下一 job 即将复用的 scratch |

`vector.resize(capacity)` 在初始化完成即可；之后以独立 `count` 表示有效范围。仅 reserve 后
跨 size 下标写入是越界，不能这样“预分配”。热循环中不得 clear 再 resize 全容量，
不得通过 vector 拷贝赋值、临时 vector、shrink_to_fit 或 push_back 引入分配/多余初始化。
固定 size 的 `.data()`/下标访问可以保留，不必为了容器名字全部换裸指针。

**计划容量与内存预算：**

```text
bmax = 握手每网络组最大请求数，首版不超过16
Umax = min(C, 4*2048)      # 单请求最大 union，不是400
Rmax = 4*2048             # 单请求四路miss引用总上限
每计划槽 records = bmax*Umax*12B
每计划槽 routes  = bmax*Rmax*4B
另加 rows/handles/versions、record_offsets[bmax+1]、query_offsets[bmax,5]和控制头
每传输槽 payload = bmax*Umax*656B，另加当前wire所需metadata/对齐
```

当 bmax=16、C>=8192 时，records 最大1.5MiB、routes最大0.5MiB；payload 最大82MiB。
因此 plan metadata 与 payload 使用两种独立槽池：同一 plan 的多层 FETCH 复用 metadata，
payload 按在途层数和 credit 预算，不能为每个 SG、每个历史 generation 各保留一份82MiB。
Host State 的 tokenSlots 大约每状态 `C*4B`，页目录为 `L*ceil(C/128)` 项；总容量必须乘
实际活跃 session/row/selection group，不能只核算单个请求。

允许握手选择较小合法容量，但必须同时限制工作负载并对超限返回错误。测试 miss=400
不能作为生产容量；真实 cold-start 的 union 还受 HBM slot预算约束，无法容纳时不得继续分配。

plan 池槽数由可同时存活的计划数量推导：包括尚未 APPLIED 的旧计划和跨层延迟。
轻量索引表可为 `[SG, network_groups] → slot_id`；只有调度保证该索引下至多一个活跃计划
时才使用单槽映射。若多个不相交请求集合要共用同一个 network_group 并发，则该项指向
预分配的有界槽列表，按 generation 查固定小表，不得覆盖旧计划或引入动态哈希。
现有每row busy/APPLIED约束仍需成立。

**SELECT/FETCH 的数据访问：**

```text
SELECT:
  定位 session/SG 和可用 plan 槽
  → 固定 rows/handles/versions
  → worker 在复用 scratch 做 DU
  → 写 records/routes/offsets 的有效区一次
  → 发布 immutable snapshot 和 PLAN_READY

FETCH:
  用连接 + SG/network_group + generation 定位计划一次
  → 检查/固定该计划的生命周期引用
  → worker 持只读视图和绑定的 pageBases 做本层 gather
  → 如 wire 要重复 metadata，仅复制有效区到已注册 reply
  → DATA_READY、DMA/消费credit归还；plan留到最终APPLIED
```

不能把整个 `Job` 里的 MissPlan 复制到每层 plan，也不能把 `sorted_du::State` 的 owners
复制成快照。首次 DU 确定 victim 时直接保存 records；CPU Commit 后继续读取同一记录。
一次必要打包不等于“零复制”；审计应区分有效数据打包和不必要的整容量清零/深拷贝。

**框架与 PUT 暂存：**

- 复用现有 dump 源/目的 job 数组；增加的 handles、logical pages、三水位数组按请求/job 上限
  初始化。row 重排只填有效索引，不重新创建大 Tensor。
- CPU PUT 字节暂存按 `max_pages_per_put*128*656B` 分配有界 buffer；大 prefill 分批上传。
  从 HBM 提取页应写入复用暂存，而不是每批重新构造同尺寸 `.cpu()`/`clone()` 结果。
  首版同步路径仍然等待真实 producer 和 D2H，不能把预分配当成异步完成。
- 每个 Graph bucket 的 generation/ticket/status/prepared slots 和算子 workspace 在运行前
  固定容量。普通 view 可以复用；会分配 storage 的 contiguous/clone/stack/cat 不能隐式落入
  每层发送/消费 wrapper。
- PUT_DONE版本快照复用不可变页项；CREATE预算页目录和版本头，REFRESH只传有效增量。
  图外小型返回 vector/CPU Tensor 暂不改成新的 out API，不扩大接口面。

**验收：**

- [ ] 逐个检查新增 SELECT/FETCH/worker/callback 成功路径中的 new/malloc/vector增长和深拷贝。
- [ ] 真实 Host DU/shared-plan 回归连续复用槽，核对 backing地址/capacity不变、有效计数变化。
- [ ] 构造超过400的合法miss及重复FETCH，确认不按性能测试规模截断、不引用已复用scratch。
- [ ] 分开统计首次初始化、图外控制、稳态SELECT/FETCH、满页PUT step；不新增默认热路径打点。
- [ ] 若需分配追踪，仅在诊断构建中按目标线程/执行区间启用；不把整个进程的后台分配当成DU分配。

## 6. 图外客户端与 Torch runtime

### 6.1 控制客户端（`MP-CLIENT-01`）

新增文件：

- `torch_extension/csrc/remote_pool_client.h`
- `torch_extension/csrc/remote_pool_client.cpp`
- `torch_extension/csrc/remote_pool_binding.cpp`

修改文件：

- `torch_extension/csrc/ops_def_registration.cpp`

当前 `torch_extension/setup.py` 已通过 `csrc/*.cpp` glob 收集上述新增客户端源文件，因此
按该落点实现时不需要修改 source list。只有以后复用 `host_offload/*.cpp` 的非 header-only
实现时，才把对应文件显式加入 `setup.py`，不能为“保险”重复加入同一源文件。

C++ API：

```cpp
class RemoteKvStoreClient {
public:
    // 图外连接 Store 控制端口，核对 layout 并返回实例身份/真实 capabilities。
    // producer_shard_id 是固定存储契约标识，不因当前 TP rank 不同就分片 656B latent。
    // 不创建请求，不建立 NPU DU 数据连接。
    OpenStoreResult Open(const std::string& endpoint,
                         const StoreLayout&, uint32_t producer_shard_id);
    // 编码一批 CREATE，返回与输入同序的 handles/capacities；不上传 KV。
    // request_specs_cpu 为声明简写；正式 binding 的键/容量两列输入按主文 §7.0/7.9.4。
    CpuBatch Create(const at::Tensor& request_specs_cpu);
    // 图外同步 PUT RPC：handles_cpu INT64[N]、pages_cpu INT32[N]，均为连续 CPU Tensor。
    // bytes_cpu 为 CPU UINT8[N,128,656] 原始字节；数据只上传一次，不做 FP8 数值 cast。
    // 等服务端数据/单页记录完成 ACK 后返回，允许复用 CPU 源；不代表 BIND 完成。
    // 整个请求的目标前缀必须另外由 WaitPutDone 确认；本方法不操作 HBM residency。
    void PutPackedPages(uint32_t payload_layer,
                        const at::Tensor& handles_cpu,
                        const at::Tensor& pages_cpu,
                        const at::Tensor& bytes_cpu);
    // handles_cpu INT64[N]；target_pages_cpu INT32[N]，每项是目标连续页数。
    // 同步返回 PutDoneBatch 三列：handle/version INT64[N]、done_full_blocks INT32[N]。
    // 等 Store 自动推进，不发起额外数据上传，不改变本 D 的 bound。
    CpuBatch WaitPutDone(const at::Tensor& handles_cpu,
                         const at::Tensor& target_pages_cpu);
    // handles_cpu 为 CPU INT64[N]；请求停发、DU 排空后执行逻辑关闭。
    // ACK 不等于立即释放全部页；回收遵守 Store 的引用/作业生命周期。
    void CloseRequests(const at::Tensor& handles_cpu);
};

class RemoteDuSessionClient {
public:
    // 图外建立独立 DU 控制/URMA 数据连接、关联 Store 实例并分配隐藏通信资源。
    // options 汇总主文 §7.9.5 的 endpoint/device/config/layer 映射；此时尚无 row binding。
    SessionId Connect(const DuConnectOptions&);
    // specs_cpu 简写 row/handle/version 三列，正式 dtype 采用主文 §7.4 的分列 Tensor。
    // 同步等待指定快照安装和 cold DU 初始化；返回同序 BoundBatch 四列。
    CpuBatch Bind(const at::Tensor& specs_cpu);
    // specs_cpu 简写 row/version 两列；静止点刷新，保留已有 residency，返回 BoundBatch。
    CpuBatch Refresh(const at::Tensor& specs_cpu);
    // rows_cpu INT32[N]；等待真实设备消费确认及远端在途任务结束，再逻辑解绑。
    // 调用者须先停止新提交；不伪造 APPLIED，不关闭其他 row/session。
    void DrainRows(const at::Tensor& rows_cpu);
    // 停止本 session 提交并 drain 全部行；图已不再 replay 后释放本连接资源。
    // 不关闭共享 Store，也不删除其他 session 的数据。
    void Close();
};
```

pybind 只暴露图外对象方法或 opaque handle。输入输出必须是连续 CPU Tensor；批量列布局按 `mempool.md` §7.0、§7.3、§7.4 固定。

禁止：

- 在 Python 中自行编码 socket 报文；
- 返回远端 GVA、Channel 或 jetty；
- 将控制 RPC 注册成 `torch.library` 图内 op；
- 用设备 `generation` Tensor 代替 CPU 控制面的 target version。

## 7. 框架侧最小接入

路径前缀 `F/` 表示兄弟仓库 `../vLLM-ascend-DSA-remote-offload/`。这些是后续跨仓库变更，不应在当前仓库用同名替身实现。

### 7.1 配置与能力校验（`MP-FW-01`）

修改：

- `F/vllm_ascend/dsa_offload/config.py`

新增单一枚举：

```python
class DsaKvPlacement(str, Enum):
    LOCAL_ALL = "local_all"
    HBM_FULL_REMOTE_SHARED = "hbm_full_remote_shared"
    LOCAL_FULL_REMOTE_SHARED = "local_full_remote_shared"
```

新增配置仅包括图外 endpoint、容量和 placement；transport 细节不进入模型配置 Tensor。默认 `LOCAL_ALL`，保持当前行为。

校验：

- `HBM_FULL_REMOTE_SHARED` 要求完整full HBM分配、LISSend原生TopK输出、PoolDU、共享FETCH、ScatterSFA和组APPLIED。
- `LOCAL_FULL_REMOTE_SHARED` 要求本地LIDU搬运plan发送、Pool无DU的搬运执行、共享FETCH、ScatterSFA和组APPLIED。
- 本轮不依赖Store/PUT；合成数据路径必须显式标明，不能作为精度验收。
- 不支持的组合启动即失败，不静默回退。
- placement 在 capture 前冻结；运行期切换必须重建 backend/runtime/Graph。

对应方案：§7.0、§12.1。

### 7.2 Store facade 与 Tensor 外观

新增：

- `F/vllm_ascend/dsa_offload/remote_store.py`

接口：

```python
class RemoteKvStore:
    def create_requests(self, specs_cpu) -> tuple[torch.Tensor, torch.Tensor]:
        """图外批量 CREATE，返回同序 handles/capacities；只建立身份，不上传页。

        specs_cpu 是示意合称；正式输入为主文的 CPU I64[N,2] 键及 I32[N] 容量。
        """
        ...
    def dump_packed_pages(
        self, layer_id, packed_hbm, source_block_ids,
        request_handles, logical_block_ids
    ) -> None:
        """图外同步上传指定层的 N 个 HBM 完整页。

        source_block_ids: CPU I32[N]，索引 packed_hbm[P,128,1,656]；
        request_handles/logical_block_ids: CPU I64[N]/I32[N]，指定请求内目的页。
        等真实 producer 流完成，按字节提取 CPU U8[N,128,656]，调用一次 PUT。
        返回时本次源提取和单层 PUT 完成；请求前缀和 DU 可读性仍须 PUT_DONE/REFRESH。
        """
        ...

    def wait_put_done(self, handles, target_full_blocks) -> PutDoneBatch:
        """图外等待每请求目标连续页数，返回 handle/version/done 三列；不推进 bound。"""
        ...

    def close_requests(self, handles) -> None:
        """停发并 drain 后关闭 CPU I64[N] handles；物理页按作业引用规则回收。"""
        ...

class RemotePackedArena:
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device          # CPU facade
    def data_ptr(self):
        """远端 arena 没有可解引用的本地指针；实际字节访问通过 PUT/Get。"""
        raise RuntimeError("remote arena has no local data pointer")
```

目的：让上层容量/shape 检查可以复用本地 DRAM store 习惯，但任何实际读写必须经 PUT/Get API；不能分配一块等大的本地假 DRAM。

修改：

- `F/vllm_ascend/dsa_offload/runtime.py`

把当前只接受 `DSAHotDRAMStore` 的绑定点抽象为后端协议，例如 `bind_kv_store()`；`DSAHotDRAMStore` 继续实现原路径，默认不受影响。

对应方案：§6.3–§6.4、§7.9.1、§12。

### 7.3 远端 backend 与设备调用

新增：

- `F/vllm_ascend/dsa_offload/remote_backend.py`

职责：

- 持有 Store client、DU session、row→handle、`planned/done/bound_full_blocks`。
- capture 前准备固定 generation、ticket、status、prepared slots 和注册 layer view。
- 为每层创建不可变 `LayerPlacement`，调用 LISSend/FETCH/CopySFA；不把 endpoint、GVA 或通信对象传到模型 forward。
- 对 TP leader/follower 隐藏控制面协调。

建议框架内协议：

```python
class PackedKvStoreBackend(Protocol):
    # 以下仅为职责占位；实参采用主文 §7.9.3，不能作为另一套公开 API。
    def plan_dump(...): ...        # 计算 row/logical_page/source_block；只推进 planned
    def dump_pages(...): ...       # 首版同步提交单层 PUT；不提前推进 done/bound
    def wait_durable(...): ...     # 等 PUT_DONE，核对版本/前缀；REFRESH 成功后才推进 bound
    def release_request(...): ...  # 请求停发→最终确认/drain→逻辑解绑/close
```

本地与远端仅在上述接口后分派；不要在 `_prepare_dump_plan()` 的内层循环到处增加 placement 判断。

### 7.4 复用现有 dump plan，拆开三个水位

修改：

- `F/vllm_ascend/dsa_offload/runtime.py`

复用现有：

- `_dump_pool_indices`
- `_dump_logical_indices`
- `_dump_source_blocks`
- `_prepare_dump_plan()` 中稳定 row、logical page、HBM source block 的计算

远端分支不得调用本地 `reserve_blocks()` 或分配假的 DRAM physical block。分派边界固定为：

```text
共用：row / logical_page / source_hbm_block
local：reserve → dump → durable commit
remote：row→handle → PUT → PUT_DONE → REFRESH → bound commit
```

新增并严格区分：

- `planned_full_blocks`：已形成上传计划；
- `done_full_blocks`：Store 已 PUT_DONE；
- `bound_full_blocks`：本 DU session 已 BIND/REFRESH。

只有 TP 组全部 REFRESH 成功后才能推进共同 bound 水位；失败不能把 planned/done 假装成 bound。

对应方案：§2.5、§6.2、§7.3–§7.5、§12。

### 7.5 稳定 row 与 mirror 复用

原则上不修改：

- `F/vllm_ascend/dsa_offload/resident_pool.py`

复用已有：

```text
resident_pool_indices[batch_row] → stable_pool_row
cache_slots_pool[selection_group, stable_pool_row, token] → HBM slot
```

必要时只增加只读 accessor 或类型注释，不复制/切片 `cache_slots`，不改变 acquire/release 算法。

修改接入点：

- `F/vllm_ascend/dsa_offload/input_batch.py`：请求首次获得 stable row 后 CREATE/BIND；batch 重排只更新 batch→row，不重新创建 Store request。
- 实际请求销毁 owner（需在框架接入时以调用链确认，可能位于 KV cache manager/coordinator）：先停止调度，再 DrainRows，最后 CloseRequests。不要仅在 Python 对象析构中发送 RPC。

对应方案：§3.3–§3.5、§7.4、§11.3.8–§11.3.10。

## 8. 图内算子变更

### 8.2 CopySFA

修改：

- `torch_extension/csrc/npu_copy_sfa_mtp_c8.cpp`
- `csrc/src/copy_sfa_mtp_c8/`

首个真实 Store 闭环只验证当前 records/routes/payload 可被消费，不借机重写 SFA 数学流水。后续 shared-plan 接入要求：

- 等指定 payload layer 的 DATA_READY；
- 从 staging gather miss 并安装到 records 指定 slot；
- 原地更新唯一 `cache_slots_pool` mirror；
- 组末错误为 0 才提交完成 ring；
- 支持实际 TP2 的 64 heads，32-head 保持回归，128-head单列后续验收。

目标 caller-owned schema、`status[B,4]` 和 2304/2308 迁移边界以 `mempool.md` §7.7 为准，不能只改 Python shape 注释。

### 8.5 eager、GraphEx、TP 与 PD 的改动边界

`MP-GRAPH-01` 修改 `remote_backend.py` 中的图编排和正式 GraphEx 回归；若需要修改 stream
switch、Event 或外部注册地址锚定，先完整阅读 `experience/graphex.md`，实现后把新的通用经验
回写该文件。`mempool-detail.md` 只记录设计/落点，不把 GraphEx 经验混入这里。

`MP-TP-01` 主要修改 `remote_store.py/remote_backend.py` 的 TP producer 选举和错误协调，以及
CopySFA 的 64-head 支持。656B latent payload 是 TP replica，Store 不新增 TP shard 维；每个
TP rank 仍有独立 DU session、destination slots、mirror 和 completion。

`MP-PD-01` 暂缓。未来只在框架已有 PD 生命周期 owner 中增加 Store handle/version 交接、D 侧
cold BIND 和源页回收约束；不改变 Store 的 `(request, payload_layer, logical_page)` 身份，
也不让普通 PD connector 的 block id 直接充当 Store handle。

对应方案：§7.1.1、§11.0–§11.1、§12.1、§13.1 P3–P5。

## 9. 生命周期与调用顺序

### 9.1 启动

```text
Pool wrapper 创建 SharedStore
→ StoreControl listener
→ 各 DU listener
→ 框架解析 placement
→ OPEN 并核对 capability/layout
→ Connect DU session，注册隐藏 HBM/URMA 资源
→ 建立 layer placement
→ capture/预热
```

预热使用独立 namespace/row，不能把 fixture residency 带入正式请求。

### 9.2 请求与 prefill

```text
resident pool acquire → stable row
→ CREATE_REQUEST → request_handle
→ producer rank 按 layer 批量 PUT pages
→ WAIT_PUT_DONE(target K)
→ 各 TP rank BIND(row, handle, version)
→ 全组核对 BoundBatch 后推进 D_bound
```

首版同步 PUT 可以在 prefill 返回 scheduler 前完成。已 PUT_DONE 不等于 HBM 可立即淘汰；dense tail 和在途读者仍由框架原生命周期保护。

### 9.3 一个 decode step

```text
上一轮 accepted/rejected 状态确定
→ 若产生新满页：PUT → PUT_DONE → 静止点 REFRESH
→ full 层 LISSend/SELECT_PLAN
→ 可移动投影窗口
→ PLAN_READY
→ full: 本地 KSC + 原生 SFA
→ shared: GATHER_ONLY → DATA_READY → CopySFA
→ 组末完成 ring → AICPU APPLIED
```

本轮 accepted token 只能进入下一 step 的可读历史；不回填当前 plan。

### 9.4 结束和失败

```text
停止新 SELECT/FETCH/PUT
→ 完成或有界终止设备消费者
→ APPLIED/最终确认
→ DrainRows
→ 销毁 Graph
→ 注销通信内存并关闭 DU
→ CloseRequests / 关闭 Store namespace
```

TCP 断开、Host 抛异常或 timeout 均不等价于 DMA 已停止；未知状态内存不可复用。

对应方案：§11.3。

## 11. 逐文件变更总表

### 11.1 当前算子/Pool 仓库

| 文件 | 变更 | 主要接口/功能 | 编号 | `mempool.md` |
| --- | --- | --- | --- | --- |
| `aiv_urma/remote_store_protocol.h` | 新增 | Store wire、capability、page ref、固定列布局 | `MP-ABI-01` | §6、§7.0、§8 |
| `host_offload/remote_kv_store.{h,cpp}` | 新增 | shared region、request目录、PUT/PUT_DONE、snapshot | `MP-STORE-01/MP-PUT-01` | §5.3、§6、§7.2–§7.3 |
| `host_offload/remote_store_control.{h,cpp}` | 新增 | OPEN/CREATE/PUT/WAIT/CLOSE handler | `MP-PUT-01` | §7、§8 |
| `host_offload/urma_pool_server.{h,cpp}` | 新增 | 一Store、多DU服务、启停/drain | `MP-SERVER-01` | §5.1–§5.2 |
| `test/urma_mock_pool/urma_pool_server.cpp` | 新增 | 新共享模式可执行入口 | `MP-SERVER-01` | §5.1 |
| `test/urma_mock_pool/build.sh` | 修改 | 增加新target，不改变旧target | `MP-SERVER-01` | §12 |
| `aiv_urma/remote_du_protocol.h` | 修改 | v4 descriptor、PLAN/FETCH/APPLIED后续opcode；v3不动 | `MP-WIRE-01/MP-PLAN-01` | §2.4、§8、§12.1.1 |
| `host_offload/remote_du_session.h` | 修改 | binding、shared pageBases、静止点refresh/drain | `MP-DU-01` | §6.0.3、§7.4–§7.6 |
| `host_offload/remote_du_pump.h` | 修改 | v3/v4分派、PLAN/FETCH、CQ/credit | `MP-DU-01/MP-QUEUE-01` | §7.8、§11.3.7 |
| `torch_extension/csrc/remote_pool_client.{h,cpp}` | 新增 | Store/DU图外控制客户端 | `MP-CLIENT-01` | §7.0、§7.9.1 |
| `torch_extension/csrc/remote_pool_binding.cpp` | 新增 | 批量CPU Tensor pybind | `MP-CLIENT-01` | §7.0、§7.3–§7.4 |
| `torch_extension/csrc/ops_def_registration.cpp` | 修改 | 注册控制binding；后续注册新device op | `MP-CLIENT-01/MP-FETCH-01` | §7.9.8 |
| `torch_extension/setup.py` | 通常不改 | `csrc/*.cpp`会自动纳入新客户端；仅在链接额外host源时改 | `MP-CLIENT-01` | §7.9.8 |
| `torch_extension/csrc/npu_pool_fetch_shared.cpp` | 后续新增 | shared layer fetch wrapper | `MP-FETCH-01` | §7.7、§12.1 |
| `csrc/src/pool_fetch_shared/` | 后续新增 | FETCH command发布 | `MP-FETCH-01` | §7.7 |
| `torch_extension/csrc/npu_copy_sfa_mtp_c8.cpp` | 后续修改 | shared plan、status、完成ring | `MP-FETCH-01/MP-APPLIED-01` | §7.7、§12.1.4 |
| `csrc/src/copy_sfa_mtp_c8/` | 后续修改 | DATA_READY消费、64 heads、组末提交 | `MP-FETCH-01/MP-APPLIED-01` | §10、§12.1 |

### 11.2 框架仓库

| 文件 | 变更 | 主要接口/功能 | 编号 | `mempool.md` |
| --- | --- | --- | --- | --- |
| `vllm_ascend/dsa_offload/config.py` | 修改 | `DsaKvPlacement`、endpoint、能力校验，默认local | `MP-FW-01` | §12.1 |
| `vllm_ascend/dsa_offload/remote_store.py` | 新增 | Store facade、PUT_DONE、RemotePackedArena | `MP-FW-01` | §6.4、§7.1–§7.4 |
| `vllm_ascend/dsa_offload/remote_backend.py` | 新增 | DU session、hidden tensor、layer placement | `MP-FW-01` | §7.9.1、§12.1 |
| `vllm_ascend/dsa_offload/runtime.py` | 修改 | backend分派、共用dump plan、三水位 | `MP-FW-01` | §2.5、§12 |
| `vllm_ascend/dsa_offload/input_batch.py` | 小改 | row acquire/release与handle/binding生命周期衔接 | `MP-FW-01` | §3.3–§3.5 |
| `vllm_ascend/dsa_offload/resident_pool.py` | 原则不改 | 直接复用stable row和cache_slots backing | `MP-FW-01` | §3.3.1 |
| `vllm_ascend/dsa_offload/ops.py` | 小改 | 生产Torch op薄封装；不放socket资源 | `MP-FW-01` | §7.7 |
| 实际模型layer接入文件 | 联调后确定 | 按`LayerPlacement`选择LISSend/KSC/FETCH/CopySFA | `MP-PLAN-01/MP-FETCH-01` | §12.1–§12.1.2 |
| 实际request销毁owner | 联调后确定 | stop→drain→unbind/close；不可放在析构偶然执行 | `MP-FW-01` | §11.3.8–§11.3.10 |

最后两项必须通过框架调用链审计确定真实落点后，再把精确文件名补回本文；当前不凭猜测指定文件。

## 12. 测试与验收清单

### 12.1 Host 单元测试

- [ ] `MP-ABI-01`：所有 wire struct 的 `sizeof/alignof/offset` 和 golden bytes。
- [ ] `MP-STORE-01`：多请求、多 layer、非连续 PUT；只有所有 required layer 连续前缀完成才产生 PUT_DONE。
- [ ] `MP-STORE-01`：PUT_DONE 后修改客户端源 buffer 不改变 Store 数据。
- [ ] `MP-PUT-01`：重复 CREATE 幂等；layout/capacity 不同明确失败。
- [ ] `MP-DU-01`：未绑定 row、旧 store identity、错误 version、token≥D_bound 均被拒绝。
- [ ] `MP-DU-01`：REFRESH 追加页后旧 residency 不清空。
- [ ] `MP-DU-01`：同一真实 Store 页由两个 DU session 读取，但 owners/residency 相互隔离。
- [ ] `MP-SERVER-01`：PUT 端口写入、另一 DU 端口读取，证明跨 service 共享同一 backing。

### 12.3 框架与 GraphEx

- [ ] eager 单 TP：真实 prefill→PUT_DONE→cold sparse→跨一个新增满页→EOS。
- [ ] TP2：单 producer 上传，两个 DU endpoint BIND 同一 payload，residency 各自独立。
- [ ] `local_all` 在未配置远端时结果、性能和启动依赖不变。
- [ ] `remote_all` 功能闭环；`local_full_remote_shared` 只在 capability 完整时启用。
- [ ] GraphEx FX 参数中不存在 staging/completion/command/control/GVA placeholder。
- [ ] 实际注册地址、GVA、流和 Event 与 eager 等价；多 replay 的 generation、credit 不回退。
- [ ] 正常退出和故障退出都不会在 DMA 未确认结束时释放地址。

### 12.4 性能口径

按 `mempool.md` §13.3 分开报告：

- 模型加载/建链/图预热；
- prefill 与同步/异步 PUT；
- cold-start；
- 稳态 decode；
- 跨满页的 PUT step；
- 退出 drain；
- TopK command bytes、plan metadata bytes、KV payload bytes；
- `LISSend结束→PLAN_READY`、`DATA_READY等待` 和完整模型 step。

最终准入仍是同 BS/seqlen 相比不卸载回退不超过 1%，并可通过增加 batch 提升吞吐。局部 DU、Pool 或 kernel 指标不能替代整步结果。

## 13. 构建与部署边界

| 变更类型 | 需要重建/重启 |
| --- | --- |
| Store/DU host C++、wrapper、wire | 重编 Pool 二进制并重启 Pool；客户端版本必须匹配 |
| pybind 控制客户端 | 重编并安装 Torch extension |
| LISSend/CopySFA/FETCH/PUT schema、tiling、kernel | 重编 OPP 和 Torch extension，重新建图 |
| 仅框架 Python 编排 | 重启 worker；若影响图结构则重新 capture |
| `remote_store_protocol.h` wire 变化 | Pool 与客户端同时部署；禁止滚动混用不兼容版本 |

新增构建开关只能控制新 shared 能力是否编译，不改变旧 fixture target 的默认行为。正式 `build_and_install.sh` 应最终包含 Store client 和新设备算子；首个 Host Store 单测不要求编译 OPP。

## 14. 分阶段提交建议

每个提交只跨越一个可独立核对的边界：

1. `store protocol + host unit tests`（`MP-ABI-01`）。
2. `shared store + PUT_DONE tests`（`MP-STORE-01/PUT-01`）。
3. `pool wrapper + cross-service test`（`MP-SERVER-01`）。
4. `DU binding + real page source`（`MP-DU-01`）。
5. `v4 LISSend + shared eager test`（`MP-WIRE-01/E2E-01`）。
6. `control pybind + framework remote_all`（`MP-CLIENT-01/FW-01`）。
7. `queue/credit long-run`（`MP-QUEUE-01`）。
8. `shared plan + FETCH`（`MP-PLAN-01/FETCH-01`）。
9. `CopySFA group commit + async APPLIED`（`MP-APPLIED-01`）。
10. `GraphEx + TP2/64 heads`（`MP-GRAPH-01/TP-01`）。
11. `async PUT`（`MP-PUT-02`，独立性能提交）。

每次提交说明必须列出对应编号、`mempool.md` 章节、兼容路径和实测范围。不得把“编译通过”“fixture通过”“共享 Store 通过”“整网 GraphEx 通过”混写成同一完成状态。

## 15. 明确暂缓项

以下内容不随首个共享 Store 闭环隐式实现：

- 在线 prefix cache、跨请求去重、持久化恢复和 Store compaction；
- 多 Pool 分片、跨节点 fan-out、动态迁移和故障恢复；
- 17-bit/delta TopK 压缩；
- Prolog＋LI/LISSend 核内融合；
- 128-head 性能优化；
- 磁盘后端和 `max_subios_per_wqe` 等盘模拟参数；
- PD connector 接入、Indexer cache/tail 的跨 P/D 传输；
- 运行时 placement 切换；
- 以固定 sleep 代替 PUT_DONE/CQE/APPLIED 的任何“简化”。

这些项目需要新增设计条目后再实施，不能借首版接口预留之名扩大 Torch Schema 或 wire。

## 16. 完成状态

- [x] 已有 LISSend→fixture Pool DU/Get→CopySFA/Consume 基线。
- [x] 已有稳定 request row 和 `DSAResidentTokenPool.cache_slots` 可复用。
- [x] 已有 records/routes/payload 与 generation/APPLIED 的 fixture 语义。
- [ ] `MP-ABI-01` Store wire。
- [ ] `MP-STORE-01` SharedStore。
- [ ] `MP-PUT-01` PUT/PUT_DONE。
- [ ] `MP-SERVER-01` 多服务 wrapper。
- [ ] `MP-DU-01` 真实页 binding。
- [ ] `MP-WIRE-01` v4 数据面。
- [ ] `MP-CLIENT-01` 图外控制客户端。
- [ ] `MP-FW-01` 框架远端 backend。
- [ ] `MP-E2E-01` 首个真实 eager 闭环。
- [ ] `MP-QUEUE-01` 持续队列和 credit。
- [ ] `MP-PLAN-01/MP-FETCH-01` GLM5.2 唯一计划与 shared fetch。
- [ ] `MP-APPLIED-01` 常驻 AICPU 异步确认。
- [ ] `MP-GRAPH-01/MP-TP-01` GraphEx、TP2、64 heads。
- [ ] `MP-PUT-02` 异步 PUT。
- [ ] `MP-PD-01` PD 接入。

## 17. 两种shared placement实施增量（2026-09-18）

对应主文§12.1；两模式总体仍是部分实现。`hbm_full_remote_shared`已接首轮eager功能链，
真实启动/限制见`docs/shared_placement_review.md` §8；尚未完成设备验收。

| 编号 | 位置与功能 | 当前状态 |
| --- | --- | --- |
| `MP-FW-PLAN-02` | 框架`execution_plan.py`：从indexer_types生成逐层ops、唯一DU所有者、plan/transfer代次、首层预取和末层确认；runner分配前生成、绑定时核对 | 已编码；纯CPU计划检查通过，框架pytest缺vLLM未执行 |
| `MP-FETCH-CACHE-02` | `host_offload/remote_transfer_plan.h`：预分配外部token/slot计划，固定PageSource，各层只gather，不建立DU状态；区分gather/CQE/APPLIED | CPU测试通过；未接URMA分派 |
| `MP-DU-GROUP-02` | `host_offload/remote_selection_session.h`：SG共享residency、DU_AND_GATHER冻结metadata、GATHER_ONLY复用常驻worker只搬运；逐层消费和组APPLIED分离 | 生产CPU/ASAN/UBSAN测试通过；v5网络分派已接，设备待验 |
| `MP-OP-MIRROR-02` | `copy_sfa_mtp_c8_out(..., bool update_mirror=True)`：显式选择索引写者；False同时关AIC更新与AIV结果握手，保留安装/计算/完成状态 | 已编码，CANN编译/NPU验收待做 |
| `MP-OP-SEND-02` | LISSend双输出供full原生SFA和shared ScatterSFA使用；另一模式新增MissPlanSend发送LIDU有效搬运前缀 | 逻辑TopK、v5动态durable域及框架causal tail已接；设备待验。MissPlanSend尚未实现 |
| `MP-WIRE-GROUP-02` | 显式区分selection group/payload layer、DU_AND_GATHER/MISS_PLAN_AND_GATHER/GATHER_ONLY和能力协商；支持首填充而非固定8192 miss上限 | v5 DU_AND_GATHER/GATHER_ONLY及拓扑协商已接；MISS_PLAN_AND_GATHER/大于8192的本地首填充未实现 |
| `MP-OP-CONSUME-02` | ScatterSFA消费本地LIDU slots及直接搬运计划，安装无query引用的首填充记录；框架mirror stride适配 | 完整连续行宽W≥C适配已编码，单测增加padding/dummy row保护检查，待设备验证；首填充消费未实现 |
| `MP-FW-CACHE-02` | full完整HBM与shared resident物理cache分别分配；prefill写入及原生SFA block table绑定 | full plane计入Indexer KV spec容量但独立分配，复用完整页生命周期/写入/原生SFA与dump，待框架实机 |
| `MP-FW-RUN-02` | 两模式真实runtime连接、请求绑定、算子派发、FETCH/APPLIED、错误传播、图捕获和退出drain | hbm_full_remote_shared首轮DP1/TP1 MTP3 eager接入；边界集中全层prewrite后REFRESH。另一模式、动态行、GraphEx与异步PUT待完成 |

部署注意：`MP-OP-MIRROR-02`修改了ACLNN属性和tiling布局，C8 OPP与Torch extension须配套重编。
Torch旧调用省略末尾bool仍默认True；不能混用旧libopapi和新wrapper。

验证顺序：先无池ScatterSFA的mirror开/关，后MissPlanSend/FETCH真实链，最后模型runtime。
首填充、零miss、共享payload逐层隔离、连续generation以及组内中间错误均须覆盖。
不得以单算子通过替代框架整网验收；本地CPU测试也不证明URMA可见性。
