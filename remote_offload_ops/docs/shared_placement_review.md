# Shared层远端卸载：本阶段实现与代码审查

> 本文保留历史设计和实验记录。当前分支的构建与运行方式见[Host SDMA 接入](../README.md)。

## 1. 首阶段代码范围与大的变更（历史记录）

| 类别 | 本轮实际变更 | 兼容与风险 |
| --- | --- | --- |
| 框架调度 | 新`execution_plan.py`从indexer_types/placement自动生成逐层算子和通信计划；runner在分配前生成，在cache绑定时核对 | `local_all`默认不变；新remote placement能力缺失时拒绝启动，不回退成本地 |
| 算子接口 | `copy_sfa_mtp_c8_out`末尾新增`bool update_mirror=True`，对应ACLNN属性与tiling字段 | 旧Python调用省略参数仍默认True；新旧OPP/extension不能混装 |
| 算子功能 | False时同时关闭AIC mirror写入与AIV索引done/ACK；KV安装、原计算流水、completion检查与最终drain保留 | 不改变原生SFA，不关闭raw UB复用保护；设备编译、正确性和死锁验证待做 |
| Pool内部接口 | 新`TransferPlanCache`接收NPU提供的`CopyRecord {int32_t token,slot;}` | 不是wire ABI，也尚未接Session/Pump；不调用Classify/Allocate/Commit |
| 内存管理 | 计划records与逐层transfer状态在构造时预分配；活跃计划固定PageSource及backing引用 | 无shared后继的组不分配records；每层gather、DMA CQE、APPLIED都完成才Release |
| 网络协议 | **本轮未修改**现有v3/v4命令、reply及握手 | 新MISS_GET/FETCH、容量协商、组级确认仍未实现，不应发送新planner代次给旧协议 |
| Profiling | 支持识别`update_mirror=False`，不再虚构Q0索引owner | 旧日志缺该字段按True兼容；安装/等待数据仍统计 |

本轮没有修改hcomm/AICPU kernel，没有新增通信stream，没有新增外部注册buffer的
Torch参数。仓库已有其他未提交改动不属于本阶段实现，不应一起打包解释或提交。

## 2. 自动下发计划

以`full/full/full/shared/shared`为例：

| 层 | hbm_full_remote_shared | local_full_remote_shared |
| --- | --- | --- |
| 0、1 | 原生LI → 原生SFA，无远端DU | LIDU → 本地KSC → SFA，无远端命令 |
| 2 | LISSend用durable候选D发送选择并预取layer3；本层完整HBM上的SFA消费历史TopK＋causal tail | LIDU → MissPlanSend发送有效token/slot并预取layer3 → 本地KSC → SFA |
| 3 | ScatterSFA，mirror更新关闭 | ScatterSFA，mirror更新关闭 |
| 4 | GATHER_ONLY同一计划的layer4 → ScatterSFA更新mirror → APPLIED | GATHER_ONLY同一计划的layer4 → ScatterSFA不更新mirror → APPLIED |

HBM full模式的DU在Pool，本地full模式的DU在NPU LIDU。两者都只有一个索引管理者。
自动计划固定来源组、首payload层、plan/transfer命令、mirror唯一写者和组末确认。
不同step/传输/network group有不同逻辑generation；尚未接入实际ring credit管理。

在框架仓可不加载Torch，先只看配置生成的计划：

```bash
python vllm_ascend/dsa_offload/execution_plan.py \
  --config /path/to/model/config.json --placement hbm_full_remote_shared
python vllm_ascend/dsa_offload/execution_plan.py \
  --config /path/to/model/config.json --placement local_full_remote_shared --json
```

> Z: Both configs LG2M

这是计划预检命令，不是整网执行命令。枚举和绑定元数据已加入框架，
当时runner只允许`local_all`实际运行；本次新增的真实启动入口见§8。

## 3. 审查发现与已修正项

- 关闭AIC索引更新时必须同步关闭AIV的结果等待，否则形成永久等待。本轮使用同一
  `indexOwner`条件控制两边；不触碰QK/PV和raw安装的Event。
- 关闭索引更新后仍需校验KV逐字节安装、attention与status；单测另校验mirror完全未变，
  下一轮fixture的H2D重置在被测算子之外，不是生产路径的一部分。
- 无索引owner的profile不能套用旧日志的Q0回退。解析器增加显式状态和零握手校验。
- 不给没有shared消费者的full组预分配搬运records，避免按所有模型层放大内存。
- 不能只等本地CQE就回收源数据，也不能只等远端APPLIED。CPU测试覆盖两种观察顺序，
  且验证释放外部shared_ptr后活跃计划仍固定页数据，Release后引用才解除。
- 当前Pool缓存的PageSource必须在计划存活时不可变；该组件没有自动断线取消和后台drain。
  关闭连接须先停发、join worker、排空DMA/消费者，再销毁缓存。

## 4. 首阶段尚未实现的关键项（进度更新见§8）

1. **完整HBM分配**：当前框架target cache是resident plane；原生full SFA不能拿它
   冒充完整历史KV。须增加full与shared不同的cache spec/分配/写入绑定。
2. **LISSend双用途结果**：full原生SFA需要原生逻辑TopK；shared ScatterSFA需要
   相应residency下的路由。不能拿shared slot给full的原生block table寻址。
3. **MissPlanSend与FETCH**：需要设备发送、Pool协议与分派、回复容量、代次/信用管理。
   新CPU缓存尚未被真实URMA服务引用，不具备对外服务能力。
4. **本地LIDU消费适配**：首填充可达resident budget，包含未被任何query引用的token，
   且record顺序不一定有序。必须全部安装，不能直接套用现有query miss routing。
5. **mirror布局实机验收**：LISSend/CopySFA已支持完整连续`[R,W]`行（W≥C，64B对齐），
   tiling从shape取得行宽，不把metadata当token区；仍需真实设备验证。不能只切`[:, :C]`
   后调用`.contiguous()`制造另一份residency。dummy row存在不等于已支持padding query。
6. **组级完成与错误**：组中任一层失败必须阻止成功APPLIED；所有shared消费完才允许
   下一轮复用计划、slot、reply与completion。不能仅凭末层status或经过时间确认。
7. **GraphEx与实机**：目前无法检查生成FX、VA/GVA或设备timeline；实际连接稳定地址、
   buffer复用、连续replay及双TP/多DP均尚待验证。

这些不是调试时可以关闭的检查；当前保留能力门禁，避免产生看似跑通的错误推理结果。

## 5. 本机验证与服务器接续

本机已验证：

- 生产CPU DU完整回归（1/16/32 workers、concurrency 1/2）通过。
- 外部搬运计划的跨层字节核对、并存network group、零搬运、12288条首填充、旧代次拒绝和
  源内存生命周期测试通过。这里不涉及NPU/URMA可见性。
- 外部搬运计划测试在AddressSanitizer/UndefinedBehaviorSanitizer下通过。
- 自动计划穷举765种配置（1–8层的合法full/shared组合×3种模式）检查通过。
- CopySFA profile解析器6项测试通过；相关Python文件语法编译通过。
- 框架pytest在缺少`vllm`的导入阶段停止；本机无CANN/NPU，不报告设备测试通过。

算子仓CPU验证：

```bash
c++ -std=c++17 -O2 -pthread test/test_remote_du_clean.cpp -o /tmp/remote_du_clean_stage_test
/tmp/remote_du_clean_stage_test
python test/test_copy_sfa_profile_summary.py
```

Z: 没有报错，这两个测试是干嘛的？

说明：`test_remote_du_clean.cpp`直接运行生产CPU算法/Session/Pump，核对分类、跨层
plan复用、656B搬运内容以及CQE/APPLIED后的回收；不启动URMA或NPU。
`test_copy_sfa_profile_summary.py`只验证已有profiling日志的解析/汇总，防止关闭mirror
更新时把零计时误判成Q0工作；它不执行CopySFA算子，也不是性能测试。

服务器先验证**无池ScatterSFA功能**（已有CANN环境）：

```bash
ENABLE_AICPU_KERNEL=0 ENABLE_C8_MTP_OPS=1 BUILD_JOBS=16 bash build_and_install.sh

python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 4 --heads 64 --misses 400 --iterations 3
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 4 --heads 64 --misses 400 --iterations 3 --no-update-mirror --profile
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 4 --heads 64 --misses 400 --iterations 3 --no-update-mirror --execution graphex
```

> Z: ok

已按上述反馈记录：这三条无池命令（含关闭mirror更新的eager/GraphEx）在服务器通过。
这不覆盖下面尚未报告的padded mirror、真实URMA、多TP/DP或新的shared整网路径。

随后覆盖miss=0/100/2048、heads=32/64、随机block table/slot和延迟completion。
零miss的既有超时问题仍作为遗留项，不能因CPU零搬运通过而关闭。
上述测试无需Pool或hcomm；OPP和extension必须同时更新并使用新Python进程。
已有真实Pool联合测试可做旧链回归，但不代表新的placement/FETCH整网已经通过。

## 6. 2026-09-20：Host共享计划与当时边界

- [x] 框架计划加入固定`LayerExecutionPath`及`SelectionDomain`。无shared后继的full采用
  `VISIBLE_CAUSAL`；LISSend源full采用`DURABLE_WITH_CAUSAL_TAIL`；shared复用`SOURCE_PLAN`。
  这些是静态派发契约，尚未替换框架forward。
- [x] `remote_selection_session.h`中的`SelectionSession`复用生产Session/Pump/常驻worker，
  同组只有一份DU状态，初始owners形状为`[SG,R,S]`；KV仍按`[physical_layer,R,page]`读取。
  `SelectionCommand`明确plan/transfer generation、SG/network group和payload layer。
- [x] `DU_AND_GATHER`运行原算法，冻结Install records、offsets及routes的有效前缀；
  `GATHER_ONLY`允许TopK空指针，仅搬运当前层656B/token的数据，不执行分类或索引提交。
- [x] 每层`Consumed(plan,layer,transfer_generation,status)`与Host CQE分开。
  组`Applied(plan)`要求每层已成功消费；最终释放还要等全部CQE和唯一一次CPU commit。
  错误保留计划并阻止继续fetch/成功APPLIED，不自动取消DMA或假装恢复。
- [x] 冻结metadata、逐层状态和row占用表在构造时分配；不保留下一次job会修改的plan引用。
  即使CPU提前commit，同一SG/stable row在group APPLIED前不能启动新DU。
  PageSource由Session固定；析构先join worker，再释放计划，禁止活跃期间REFRESH。
- [x] CPU回归覆盖1/2 worker的新共享路径和原1/16/32 worker路径；新路径覆盖G0/G1并行、
  跨组row重排、两层字节隔离、2432条冷启动miss、后续零miss、乱序CQE、错误阻止APPLIED，
  caller TopK和工作reply被改写后计划仍不变。ASAN/UBSAN检查通过。
- [x] LISSend/CopySFA按实际mirror行宽寻址，完整metadata/padding仍属原caller-owned表；
  扩展已有CopySFA与联合测试的`--padded-mirror`选项，待实机运行。
- [ ] 协商新wire版本、server分派到SelectionPump、NPU的GATHER_ONLY发送和逐层消费确认。
  **当前重编Pool仍运行旧v3/v4链，不能发送SelectionCommand的内存布局当成wire。**
- [ ] LISSend durable mask/双输出/动态有效行，框架full HBM分配和真实forward派发。
- [ ] 实机CANN编译、eager功能、FX/VA/GVA与连续GraphEx replay验证。

本机静态planner独立检查765种配置通过，未加载框架；当前Python没有pytest，框架UT未执行。
没有NPU/CANN，算子仅完成源码审计和Python语法检查，不能报设备正确性或性能通过。

本次mirror行宽进入tiling，LISSend与CopySFA的C8 OPP和extension必须一起部署；wire与hcomm不变。

```bash
ENABLE_AICPU_KERNEL=0 ENABLE_C8_MTP_OPS=1 BUILD_JOBS=16 bash build_and_install.sh
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 4 --heads 64 --misses 400 \
  --layers 2 --iterations 3 --padded-mirror
# 沿用已跑通的真实Pool参数，在联合测试末尾加 --padded-mirror --check-lis-slots（仅eager）。
c++ -std=c++17 -O2 -pthread test/test_remote_du_clean.cpp -o /tmp/remote_du_selection_test
/tmp/remote_du_selection_test --selection-plan-only
```

## 8. 真实 hbm_full_remote_shared 整网首轮验证

### 8.1 本次接通的路径

以5层`full/full/full/shared/shared`、GLM5.2 TP1的64个attention heads为例：

```text
Prefill：原生计算 → 各层完整页dump → 真实Store PUT → 跨层PUT_DONE
Decode满块边界：首层prolog前集中prewrite所有target层 → PUT_DONE → 静止点REFRESH
Decode计算：
  full0/1：原生LI（真实可见长度V、causal）→ 完整HBM上的原生SFA
  full2  ：LISSend（durable D、不对四路历史候选加causal截断）
            ├→ 逻辑TopK + 框架causal tail → 完整HBM上的原生SFA
            └→ DU_AND_GATHER(layer3) → Pool DU → layer3回包
  shared3：ScatterSFA，安装本层KV，update_mirror=False
  shared4：GATHER_ONLY(layer4，同一plan) → ScatterSFA → 组末APPLIED
下一轮：LISSend捎带上一轮APPLIED；不重新计算shared层DU
结束：停止下发 → 设备完成 → CQ检查 → DRAIN ACK → Store CLOSE
```

本次没有替换模型整个`forward`：在现有selection/attention/dump接入点派发。
full层新增独立packed KV plane，使用Indexer完整页的block table和生命周期；新增
`128×656B/page`计入cache spec容量规划。Indexer的key/scale仍为原两项接口。
shared仍使用原resident cache和双tail，不能拿shared slot寻址full的完整KV。
为降低接入风险，原resident分配及本地dump副本暂未裁掉；本轮不是最终内存占用结果。

### 8.3 Pool启动

使用probe已经验证可连通的一对CPU/NPU EID。以下为BS1、5层、容量25600的示例；
`--payload-layers`必须等于裁层模型target层数，不包含MTP proposer层。

```bash
tmp/mempool-build/urma_pool_server \
  --backing /dev/shm/kv-shared-smoke-run01 --store-bytes 1073741824 \
  --payload-layers 5 --requests 8 --source-capacity 25600 \
  --store-ports 19080 --du-ports 19090 --trace-lifecycle \
  --pool-binary "$PWD/test/urma_mock_pool/urma_mock_pool" -- \
  --device <Pool设备名> --eid-index <Pool_EID_index> \
  --jetty-count 1 --blocks 8 --poll-cpus 2 \
  --gather-threads 1 --gather-cpus 4 --du-sibling-cpus 6 \
  --du-workers 1 --du-concurrency 1 --pipeline-mib 0
```

CPU编号换成当前cpuset允许的不同物理核。backing需新文件；服务不会自动删除backing。
没有开启pipeline、固定WQE粒度或聚合率限制。不要沿用旧列头的overlap CSV。

### 8.4 框架启动

在框架仓准备一个**不提交的本机JSON**，例如`/tmp/remote-shared.json`：

```json
{
  "store_endpoint": "127.0.0.1:19080",
  "du_endpoint": "127.0.0.1:19090",
  "device_eid": "替换为probe验证的NPU端32位十六进制EID",
  "eid_index": 0,
  "pool_eid": "替换为同一连通对的Pool端32位十六进制EID"
}
```

地址换为实际Pool IPv4；`eid_index`为**NPU端**序号，不是Pool端序号。设备选择沿用框架的
可见设备设置；例如`ASCEND_RT_VISIBLE_DEVICES=6`时worker通常使用逻辑`npu:0`，EID仍必须
匹配那张物理卡。不同设备枚举环境应重新probe，不能照抄index=0。

```bash
export VLLM_ASCEND_SMOKE_MODEL_PATH=/path/to/GLM-5.2-w4a4c8-mxfp4-5-layer
export VLLM_ASCEND_SMOKE_TENSOR_PARALLEL_SIZE=1
export VLLM_ASCEND_SMOKE_DATA_PARALLEL_SIZE=1
export VLLM_ASCEND_SMOKE_MAX_NUM_SEQS=1
export VLLM_ASCEND_SMOKE_RUN_MODE=eager
export VLLM_ASCEND_SMOKE_ENABLE_OFFLOAD=1
export VLLM_ASCEND_SMOKE_ENABLE_MTP=1
export VLLM_ASCEND_SMOKE_ENABLE_MTP_GRAPH=0
export VLLM_ASCEND_SMOKE_ENABLE_PROFILE=0
export VLLM_ASCEND_SMOKE_MAX_TOKENS=16
export VLLM_ASCEND_SMOKE_MAX_MODEL_LEN=25600
export VLLM_ASCEND_SMOKE_MAX_NUM_BATCHED_TOKENS=25600
export VLLM_ASCEND_SMOKE_DATASET=chinese_23k

python examples/dsa_demo/simple_test_1p.py --remote-shared-config /tmp/remote-shared.json --dry-run
python examples/dsa_demo/simple_test_1p.py --remote-shared-config /tmp/remote-shared.json
```

`simple_test_1p.py`文件默认是DP4/TP2，不能省略上述覆盖。检查dry-run的placement、
DP1/TP1、MTP3、eager及remote_shared配置。不要再叠加`--store-endpoint`或ready shadow；
新入口本身创建Store并执行真实GET，不是原store_shadow。

这是**同步诊断入口，不是性能入口**：LISSend/fetch/APPLIED检查ticket，ScatterSFA逐层
读回status；Store PUT也包含D2H/TCP。用户无需手改forward或关闭能力门禁。

### 8.5 看哪些日志才算进入真实链

依次确认：

2. `DSA_STORE_PUT_DONE`：真实prefill已跨target层上传；不能只有CREATE。
3. `DSA_SHARED_CONNECT_BEGIN/OK wire=5 backend=real_store`；Pool对应
   `REMOTE_DU_SOURCE kind=shared_store request_protocol=5`。
4. `DSA_SHARED_SELECT source=2 payload=3`；随后3、4各有`DSA_SHARED_CONSUMED`，
   3不更新mirror，4更新mirror并APPLIED。若报ticket/status错，不要跳过。
5. 至少两轮SELECT/CONSUMED，确认不只冷启动；末尾`DSA_SHARED_DRAIN_OK`中
   select/gather_only/scatter_sfa都非零，再有Store CLOSE。

这些表示实际执行/完成检查，不等价于与原生模型精度一致。数值验收仍需固定输入轨迹、
比较逻辑TopK和同token的656B数据，再比attention/输出token；不要比较不同DU的物理slot号。

### 8.6 当前明确限制及故障定位

- 单机支持TP1/TP2、多DP；每DP仍限BS1、A5 C8、每请求实际Q=4、所有行SPARSE；Indexer Q heads=32，
  SFA支持32/64。启用MTP3不保证每一次scheduler输出都是Q=4；若出现Q=1/padding，
  本轮明确拒绝，不伪造query、不静默回退本地。记录首个失败step继续适配。
- 源full候选D必须已在所有层PUT_DONE且绑定。满块边界会打印
  `DSA_SHARED_PREWRITE_BEGIN/END`，先保存上一轮已确认KV，再让任何层prolog覆盖tail；
  首次selection需要时打印`DSA_SHARED_REFRESH_OK`。若仍报`candidate D exceeds all-layer PUT_DONE`，
  是dump水位或调度错误，不能跳过。此全层同步PUT仍在图外执行，异步版本未实现。
- 一个进程一个DU连接，活动batch/rows/budget固定；连接重建会清理旧临时buffer并重建mirror。
  首轮冷启动owners为空，可能产生远大于400的miss，属于真实TopK而非固定miss性能测试。
- SQ/CQ仍沿用已有PoC的有限累计下发容量，满时ticket报错；不是无限token服务。
- miss=0的既有设备超时问题仍未关闭；若第二轮全hit出现卡住，请保留generation/status/Pool日志。
- `local_full_remote_shared`、GraphEx编译优化、跨机物理卡映射未开放；decode原生FULL图见§8.10。

### 8.7 本机核验范围

- 生产CPU完整回归通过：workers=1/16/32，concurrency=1/2。
- 新v5生产Session/Pump测试通过：3轮DU、3次GATHER_ONLY、2次捎带APPLIED、最终DRAIN，
  并核对不同payload层的656B内容；不使用NPU/URMA替身结果宣称设备可见性通过。
- 同一组测试ASAN/UBSAN通过；Store双端口、双Session和REFRESH/DRAIN的现有Host测试通过。
  其中新增v5真实Store snapshot用例，核对冷启动2048 miss、REFRESH后100 miss及真实页字节。
- smoke的DP1/TP1新配置dry-run通过（不初始化设备）。
- Python变更语法检查通过；缓存spec既有测试新增0/656B参数，核对full plane容量与merge保留。
- 本机没有pytest/Torch/vLLM/CANN/NPU，框架UT、OPP编译和整网需服务器执行。
  `bash format.sh ci`也因缺少pre-commit未执行；`git diff --check`通过。

框架服务器可先执行：

```bash
python -m pytest tests/ut/dsa_offload/test_kv_cache.py \
  tests/ut/dsa_offload/test_config.py tests/ut/dsa_offload/test_remote_store.py -q
```

### 8.9 每DP的BS32离线单批：不复用row（待NPU实机验收）

本节替代前面真实远端链的BS1限制，拓扑/EID仍沿用§8.8。支持首次decode绑定
`1 <= B <= 32`，随后原请求可缩批、重排；不支持绑定后补入新请求、同名请求重启、
退役row复用或MTP padding。首次绑定要求row集合为`0..B-1`且HBM budget一致，
不要求batch按row升序排列；例如`[15,0,1,...,14]`是合法首次输入。
binding/Store水位按稳定row索引，query/candidate按batch排列，两者通过输入rows对应；
后续REFRESH仍生成稳定row顺序的全量快照，不能沿用首次batch的排列。
本次首次重排修复仅修改框架Python，无需重编Pool/OPP/extension；重启worker重新捕获图。
这是一批离线请求的功能验证，不是通用continuous batching。

请求结束只标记退役，不关闭DU连接、不CLOSE Store handle、不回收resident row；
在worker shutdown统一DRAIN后CLOSE。缩批/重排时，图外REFRESH携带全部原始row的
APPLIED快照确认旧plan（包含已退役请求），保持身份和residency不变。
它不是为新请求重新BIND；不新增wire消息。

连接容量、generation的layer/group步幅固定；本次LISSend、ScatterSFA、GATHER_ONLY、
APPLIED的输入/status只覆盖活跃batch。特别修复CopySFA末尾按连接容量写status的问题，
因此需要**重编C8 OPP和Torch extension**，仅更新框架Python不够；不需重编hcomm。

沿用已通过BS1的eager/MTP3配置，先DP1/TP1或TP2，再八卡DP4/TP2：

```bash
export VLLM_ASCEND_SMOKE_MAX_NUM_SEQS=32
export VLLM_ASCEND_SMOKE_RUN_MODE=eager
export VLLM_ASCEND_SMOKE_ENABLE_MTP_GRAPH=0
export VLLM_ASCEND_SMOKE_ENABLE_CHUNKED_PREFILL=0
# 23k同长度prompt：给首批32请求完整prefill留足token预算，实际仍受HBM容量约束。
export VLLM_ASCEND_SMOKE_MAX_NUM_BATCHED_TOKENS=819200
python examples/dsa_demo/simple_test_1p.py --remote-shared-config /绝对路径/remote-shared.json --dry-run
python examples/dsa_demo/simple_test_1p.py --remote-shared-config /绝对路径/remote-shared.json
```

`max_num_seqs=32`只是上限，必须看`DSA_SHARED_CONNECT_BEGIN rows=...`确认首轮实际B。
若prefill预算或HBM不足导致部分请求晚进入、首次decode只绑定了小批，后续补入会明确报错，
不能当作已经支持BS32。128K输入需要相应提高model长度及整批prefill预算；裁层仍须保留MTP3。

八个DU服务可先各用`--du-concurrency 2 --du-workers 8 --pipeline-mib 0`，一个worker
允许顺序处理多个请求，不要求32请求占32核；auto affinity须检查实际CPU分配读回。
单Store的`--requests`至少为`DP × TP × B`，DP4/TP2/BS32为256（不是1024），重跑仍用新backing。
五层、C=131072时有效KV容量为`5 × 256 × 131072 × 656B = 102.5GiB`，另留管理空间。
当前Full层PUT冗余仍未移除；不能只给两个shared层预留容量。

验收日志：请求结束见`DSA_SHARED_RETIRED ... row_reusable=0`，其它请求继续消费；
活跃行变化见`DSA_SHARED_REFRESH_OK ... connection_retained=1`；最终每worker仅统一DRAIN。
现有Host测试已覆盖32→31→16→1、跨G0/G1重排、2路并发/8 workers、shared层真实页内容
和最终释放；DMA仍是Host回调，不能替代NPU/URMA、多卡整网正确性或性能验证。

### 8.10 真实decode FULL图：DP4、每DP BS32、TP1/TP2

本轮框架改动允许`remote_shared + enable_row_mode_decode_graph=True`，不改变Pool/wire/算子ABI。
沿用§8.9已跑通的配置，把`VLLM_ASCEND_SMOKE_RUN_MODE=graph`；继续
`ENABLE_MTP_GRAPH=0`作为draft eager对照，target Q=4；独立draft图见下面§8.10.1。有真实MTP权重正常使用；没有权重时保留临时
`VLLM_ASCEND_SMOKE_SYNTHETIC_DRAFT=1`，不把它当真实MTP精度结论。
DP4/TP2使用8卡、8条独立DU连接，每DP BS32，不是DP32。

- [x] 连接、PUT/PUT_DONE、REFRESH放在图外；decode满块在任一层prolog之前集中prewrite。
- [x] 每个payload层持有独立generation/status；图外每步更新generation，禁止跨层共用可变输入。
- [x] 无真实数据的启动dummy不执行远端算子；每种真实batch先eager预热，再延迟capture。
- [x] capture之后显式replay一次执行当前step；后续相同shape直接replay。
- [x] 复用原生DP collective统一graph mode；任一rank未预热或各rank token数不同则全部eager。
- [x] 只接受精确capture shape，不为远端服务生成PAD请求；逐步在图外检查各层status和组末APPLIED。
- [ ] DP1/BS1 capture及连续replay的NPU验收；跨128-token满块边界PUT→REFRESH验证。
- [ ] DP4/BS32、TP1/TP2实机验收，包含各DP不同结束时刻、缩批与idle阶段。

这条路径使用vLLM 0.23外层`ACLGraphWrapper/NPUGraph`，暂跳过Dynamo编译forward，
并非单测的GraphEx多流路径。注册command/reply/completion仍藏在C++ runtime里；
无新增Torch/FX外部buffer参数。普通model输入及attention metadata地址在replay前核对；
实际设备VA/GVA、流及URMA可见性仍须实机检查。

显式设置remote-shared JSON的`"validate": true`后，验收日志顺序：`DSA_SHARED_GRAPH_DEFERRED` → 真实PUT及CONNECT →
首步`DSA_SHARED_STEP_OK` → `DSA_SHARED_GRAPH_CAPTURE_BEGIN/END first_replay=1` →
`Replaying aclgraph`及每步`DSA_SHARED_STEP_OK`。详细replay日志为DEBUG级别。
保留各rank日志；不能仅凭rank0的FULL或Pool收到首组命令判定成功。

默认`validate=false`，不进行逐层ticket/status及decode输入值的同步D2H验收，也不打印
上述`DSA_SHARED_STEP_OK`；开启`debug`会恢复检查。性能测量关闭两者，功能验收显式开启。
设备completion/APPLIED、PUT_DONE、绑定/复用与图输入地址检查仍保留；默认关闭验收
不改变Q4/SPARSE/tail输入契约，也不表示取消prepare绑定所需的全部Host同步。

启动期不再预先分配远端decode图，因此启动KV容量估算不含延迟capture的graph/workspace；
须保留HBM余量。Host状态检查仍同步，不作为零开销性能实现。非Q4、非SPARSE、请求补入/row复用
仍是既有限制；此次未将其伪装成图支持。框架Python更新即可，已有OPP/Pool不需因本轮重编。

#### 8.10.1 远端卸载＋独立MTP3 draft图

框架`SmokeConfig.enable_mtp_graph=True`现可用于`hbm_full_remote_shared`，不需要向
`remote-shared.json`增加字段；JSON继续只描述Store/DU/EID及eager诊断。
沿用已通过的模型、设备表、TP/DP、batch和Pool启动参数：

```bash
export VLLM_ASCEND_SMOKE_RUN_MODE=graph
export VLLM_ASCEND_SMOKE_ENABLE_MTP=1
export VLLM_ASCEND_SMOKE_SYNTHETIC_DRAFT=0
export VLLM_ASCEND_SMOKE_ENABLE_MTP_GRAPH=1
python examples/dsa_demo/simple_test_1p.py --remote-shared-config /绝对路径/remote-shared.json
```

不要再传`--mtp-eager`，它优先于配置并强制draft eager；JSON中的`debug`也须移除。
对应的底层配置是`speculative_config.enforce_eager=False`，target仍是`FULL_DECODE_ONLY`。
仅真实GLM MTP3、A5、draft TP等于target TP的既有专用图路径启用；不支持的SP、
shared-expert-DP、FlashComm2等组合仍记录warning并回退draft eager，不扩大算子支持范围。
synthetic没有真实draft模型，`enable_mtp_graph`不会把它变成MTP图。

远端模式跳过启动期dummy capture，draft因此按每种图key依次：

1. 正常执行一次三步draft作为预热，并返回本轮真实结果。
2. 下一轮捕获三步draft及其设备端位置/RoPE/slot预处理，并立即replay一次。
3. 后续同key直接replay；输入和attention metadata使用独立固定地址buffer。

draft使用新的`is_draft_model=True`上下文，不继承target的远端runtime，也不执行
LISSend/CopySFA/PUT/APPLIED。DP模式继续由已有collective统一，包含idle rank；
target和draft各自判定图资格，不能由target的FULL日志推断draft已入图。
预热是在当前正常调用中完成，不在一个调用里重复执行draft来预热。

验收日志应分别看到：

- `[GLM MTP graph] Enabled separate 3-step draft graph`；
- `[GLM MTP graph] Runtime warmup`；
- `[GLM MTP graph] Runtime capture complete: first_replay=1`；
- `[GLM MTP graph] Replaying separate merged 3-step draft graph`。

用`--mtp-eager`在相同target图、Pool和输入下做对照。先DP1/TP1，再DP4/TP2，检查
多轮生成、draft acceptance、缩批及idle阶段；采集性能时排除首次预热/capture。
延迟捕获的draft图同样不在启动期显存估算内，需要额外HBM余量。
本轮只改框架Python，不需重编OPP、Torch extension或Pool；本地仅完成Host侧检查，
真实NPU capture/replay、输出正确性及多rank通信仍待服务器验收。

### 8.11 eager请求对拍、实际IO计数与Store原始页dump

此功能用于确认真实请求发出了什么、Pool回传了多少token；默认关闭，不改变模型使用的
选择结果或索引状态。仅支持eager，开启后额外LI、同步、D2H和落盘会改变调度，不能用来
评价性能。纯full层没有LISSend时不额外发送命令；`full/full/full/shared/shared`中，
在第2层对照LISSend，逐层读取第3、4层的真实回包。

在已跑通的`remote-shared.json`中增加顶层字段，其余Store、设备和EID配置保持不变：

```json
"debug": {
  "directory": "./remote_debug_run1",
  "steps": 3,
  "topk_rows": [0],
  "ranks": [[0, 0]],
  "compare_li": true,
  "topk_print_limit": 16,
  "capture_kv": true
}
```

`ranks`为`[DP rank, TP rank]`，不是物理设备号；`topk_rows`是稳定pool row，不是
本轮batch位置。所选rank的IO摘要覆盖全部活跃row，完整TopK仅保存指定row。
`steps`计数前若干次真实远端decode forward，不是已接受token数；必须生成足够多步，
否则汇总标记覆盖不足。先选一个rank、一个row；每次诊断使用新目录。

框架仓沿用模型、prompt、TP/DP、MTP3等原配置，只改：

```bash
export VLLM_ASCEND_SMOKE_RUN_MODE=eager
export VLLM_ASCEND_SMOKE_ENABLE_MTP_GRAPH=0
python examples/dsa_demo/simple_test_1p.py --remote-shared-config /绝对路径/remote-shared.json
```

观察三类输出：

- `DSA_LI_COMPARE`：每query的LISSend逻辑token及两种原生LI结果，终端只打印前N项。
  `li_same_domain`使用相同完整batch/TND、Q/K/scale/block table及候选`[0,D)`，
  `sparse_mode=0`。集合不同、重复token或LISSend越界记为失败，不因排序不同失败。
  `li_full`使用真实可见长度V、`sparse_mode=3`，只作为full原生选择策略对照；它可选中
  tail，因此不能直接要求与LISSend集合相等。没有为了单row观察把BS32改成BS1。
- `DSA_REMOTE_IO`：每payload层实际`fetch_tokens`及`payload_bytes`，包含逐请求计数。
  token数来自真实reply的offsets，即每请求四路union后的miss数；字节数为`tokens×656`。
  `DU_AND_GATHER`执行DU并搬运；`GATHER_ONLY`复用计划，但搬的是当前层自己的KV。
- `DSA_REMOTE_DEBUG_SUMMARY`：generate后通过worker RPC汇总。数值差异记录后继续执行，
  完成DP结束屏障才报告失败；设备执行错误不保证可恢复。未选中的rank不做诊断；
  选中的rank没有IO、步数不足、指定row未出现或对拍失败均不能算通过。

目录按`store{ID}_ns{namespace}/dp{DP}_tp{TP}`隔离，包含：

- `summary.csv`：step、source/payload layer、generation/plan_generation、稳定row、
  request_id、Store handle/version、实际miss/victim/字节数和completion/status。
  `union_hits_derived`仅在DU层填入，表示union TopK数减实际miss数，不是每query hit数。
  `group_*_bytes`是整组值，在每请求行中重复，不要直接逐行求和。
- `step*_layer*_row*_gen*.pt`：CPU Tensor形式的完整`logical_topk`、原生两份参考、
  `records[M,3]`；DU层额外保存从真实发送区读回的`sent_topk`，并与logical逐项比较。
  GATHER_ONLY没有TopK payload，不把残留发送区内容当成新TopK。
- 同名`.json`：对应身份和IO摘要。终端中的`DSA_REMOTE_DEBUG_ERROR`保留首要定位信息。

快照在当前层CopySFA完成、下一层复用槽之前读取，校验命令/回包/completion的generation、
row/handle/version以及shared计划身份。它不写ready、不推进APPLIED；只证明命令、回包
及完成状态对应，不自动证明KV原始字节或attention精度一致。

#### 自动读取Store并核对已安装KV

`capture_kv`默认关闭；设为true后，仅对选中的rank/step/稳定row，在当前层CopySFA完整
结束后，将本轮miss目标slot的原始字节存入同一`.pt`的`installed_kv: uint8[M,656]`。
行顺序与`records[M,3]`完全相同；同时保存`physical_token_indices`供诊断。
使用当前batch位置查询该层block table，不把稳定row当作batch位置，不复制整个HBM池。
这是额外的eager D2H，只用于验证，不能用于测性能；无miss保存空Tensor，不算搬运覆盖。

跑完推理后保持**原Store进程存活**，在算子仓执行：

```bash
python tools/check_remote_kv.py \
  --remote-shared-config /绝对路径/remote-shared.json \
  --debug-dir /绝对路径/remote_debug_run1 \
  --output ./kv_check_run1
```

只需要CPU版torch，不需要NPU、框架import或算子扩展。也可不用配置文件，直接指定
`--debug-dir <诊断目录> --endpoint <Store地址>`。`--debug-dir`可以是根目录或某rank子目录；
递归处理每个完整请求快照。若省略它，使用配置中的`debug.directory`，相对路径仍以
启动时cwd为准。脚本按快照的Store ID、handle、**payload_layer**、固定kv_version与token
读取实际miss所涉及的页；不是用source层，也不默认使用最新版本。相邻页最多合并16页。

输出：

- `DSA_KV_CHECK`：每个快照的比较token数、错误token/字节数，及第一个错误的token/slot/byte。
- `DSA_KV_CHECK_SUMMARY`与`report.json`：总体pass/fail/incomplete；`summary.csv`便于表格查看。
- 每快照`.bin/.json`：从Store提取、按records顺序排列的`uint8[M,656]`，不是整页文件。

正常对拍退出码：0通过，1存在数据/协议/读取错误，2缺少参考或没有非零miss覆盖。
旧目录没有`installed_kv`时仍可dump，但标记`missing_reference`，不能假装通过；需加开关重跑。
显式`--dump-only`只导出Store数据，结果是`dumped_not_verified`，成功退出也不代表对拍通过。
Store重启会因ID不匹配拒绝读取；CLOSE后的保留数据允许读取。每次使用新的输出目录。

**验证范围**：证明选中请求、步骤、payload层的本轮miss，Store原始KV与CopySFA安装后
HBM slot逐字节一致，覆盖远端gather/传输/install结果；不是完整模型精度验收，也没有
独立记录PUT前producer字节，因而不能排除PUT前选错源数据。既有hit/tail和SFA数值结果
也不属于本脚本比较范围。下一阶段若核对PUT本身，需要增加producer侧独立参考。
本轮仅修改Python诊断及工具，已有DEBUG_READ能力的Store、extension和C8 OPP均无需重编。

本地已验证真实Store的19页分包、旧版本/CLOSE后读取、单字节错误定位、缺失参考、错误
Store ID及零miss退出口径；寻址仅在CPU Tensor上检查，NPU快照采集和真实URMA链待服务器验证。

#### 手动读取真实Store KV

可在NPU推理结束后、原Store服务仍存活时，用CSV里的身份读取：

```bash
python tools/dump_remote_kv.py \
  --endpoint 127.0.0.1:19080 --store-id <CSV中的store_id> \
  --request-handle <CSV中的request_handle> --layer 3 \
  --page-start 0 --page-count 2 --version <CSV中的kv_version> \
  --output ./kv_dump_run1
```

此命令在算子仓运行，纯Python标准库，不需要torch/NPU。`--layer all --all-pages`
读取指定版本的全部层及可读前缀；大请求自动按最多16页分包。`--version 0`先解析最新
PUT_DONE版本，然后所有分包固定该版本。页内布局为原始`uint8[N,128,656]`，输出
`layerN.bin`和包含shape/身份/版本的`layerN.json`，不转换FP8或BF16。
每页为`128×656B`；logical token t位于page=`t//128`、页内token=`t%128`。

新增控制接口`DEBUG_READ`允许读取CLOSE后的保留页，但不恢复请求、不创建lease、不允许
读取未PUT_DONE页。普通Get/绑定仍拒绝已关闭请求。它不是磁盘恢复接口：Store重启后
即使backing文件还在，也不能沿用旧store_id/handle。输出目录必须是新目录；中途失败
可能留下部分bin，只有带`complete=true`的对应JSON才表示该层读取完成。
读取原始KV会短暂持Store锁复制最多16页，不要在性能测试过程中dump。

#### 部署与验证边界

新增的是Torch extension的图外pybind接口和Store控制协议能力位；没有改LISSend、
CopySFA、APPLIED kernel或DU数据面wire，不需要重编C8 OPP/hcomm。
在已有编译环境中：

```bash
# 算子仓：构建Store wrapper及现有Host回归；二进制位于tmp/mempool-build。
bash test/urma_mock_pool/build_store.sh
# 算子仓：使用运行框架的Python环境重编extension。
(cd torch_extension && ENABLE_AICPU_KERNEL=0 MAX_JOBS=32 python3 setup.py build_ext --inplace)
```

部署新Store、保持其backing/容量配置，NPU worker使用新版extension及框架Python。
若只用eager对拍、不用手动页dump，可以继续使用旧Store；缺少新extension会明确报错。

- [x] 真实Host Store：跨层/跨页原始字节、CLOSE后读取、固定旧版本及非法范围验证。
- [x] dump CLI：真实Store两层19页分包读取，全部原始字节对拍通过。
- [x] Python语法/配置检查；没有新增临时mock测试入库。
- [ ] CANN环境extension编译、真实NPU eager LI对拍及DP/TP汇总验收。

本地Host通过不代表URMA/NPU可见性已验证；关闭`debug`后原图模式配置与性能路径不变。
