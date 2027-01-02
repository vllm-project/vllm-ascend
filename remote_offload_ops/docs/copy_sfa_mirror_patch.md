# CopySFA v3：去掉 HBM owners，单 AIV 稀疏更新 mirror

本页归档 `592dafc73` 的单 AIV 实现与服务器反馈；当前索引路径已替换为
[AIC Scalar 三元组更新](copy_sfa_mirror_aic.md)。以下流水/构建描述属于旧版本，协议 v3 仍沿用。

## 1. 范围与进度

- [x] 旧索引实现及开关归档到已推送标签 `wzh/dev-with-owner`。
- [x] 删除生产模式0–4及其 AIC 输入、Scalar、混合调度；AIC恢复 C8 QK/PV 数学流水。
- [x] 保留现有 hit/tail/miss gather、raw双缓冲、656B唯一安装、L1-ready 和 V1/V2 调度。
- [x] Pool 返回12B三元组；runtime和独立Consume也不再分配/访问HBM owners。
- [x] 单AIV小批patch：Vector排序、Scalar按行分组、双缓冲按64B行读改写。
- [x] CPU生产Pool回归、协议/WQE回归；新增kernel真实header在本机临时DMA模型中通过ASan/UBSan。
- [ ] CCE编译、UB资源、设备数值与事件复用、多层多轮GraphEx验证。
- [ ] BS32/miss400与原生SFA、归档版本的无打点msprof比较。

本机没有 CANN/NPU；模型不验证设备缓存、事件硬件语义或性能。临时模型不加入仓库。
正式设备测试继续调用生产算子；没有新增“仅复制公式、不调用算子”的测试文件。

### 服务器反馈：当前方案未通过性能准入

用户对当前v3版本的实测：BS32、union miss=400/请求，CopySFA约508µs，原生SFA约348µs；
暴露增量160µs（约46.0%）。当前单AIV按64B行读改写实现不适合作为性能目标方案。
本次未附原始采集文件及profile开关，先记录为用户报告，不推断统计分位或单阶段占比。
该结果否定当前实现的性能，不等于否定去HBM owners及victim三元组协议。

源码审计发现：Vector只负责patch展开、排序和UB内Scatter；排序后逐patch的GetValue、
行分组、targets.SetValue、逐行MTE2/MTE3下发和bank状态推进仍在同一个AIV Scalar上。
400条record要分7批；若victim均非空，最多800个有效patch；极端分散时最多800次行读和
800次行写下发。7次排序后V→Scalar观察及批尾drain进一步切断流水。
这些操作与KV gather共用AIV Scalar，不能把“Vector排序/Scatter”称为索引完全向量化，
也不能仅凭端到端增量把全部160µs归因于此处。

该版审计时的下一步候选（AIC 路径现已实现，见上方链接）：

- Vector计算行首标记、压紧行号和patch目标偏移，删除逐patch Scalar读写；但逐行DMA下发仍在，
  只有局部向量化不能保证足够收益。当前MicroAPI Scatter只写UB，不是对HBM的向量Scatter。
- 优先做最小AIC Scalar穿刺：由Q0对应AIC直接消费三元组并清旧/写新mirror，删除AIV整条
  排序/按行RMW/index DMA路径；不恢复owners，不搬旧RMW状态机到AIC。按S2 tile小批有界推进，
  保留completion授权和最终完成依赖，不在KV供数链上增加循环等待。仍需验证GM写发布、
  AIC下发竞争及完整kernel时延，不能提前承诺可掩盖。

## 2. 数据与部署边界

共享协议升级为v3：

```text
Install[M,3] = {token, destination_slot, victim_token}  # int32，12B/条
payload[M,656]                                       # 与Install一一对应
routes[q,j] = request_local_ordinal | install_bit    # 语义不变
```

Pool在Commit前读取CPU旧owners取得victim；空slot为-1。CPU owners继续作为权威索引，
初始化上传的CPU owners参数不变。新路径不保留NPU owners；mirror仍是普通HBM Tensor，
不是swapped memory。KV安装不使用victim，只有mirror更新使用它。

每请求400 miss新增1600B；BS32新增51,200B wire metadata。仅按20GB/s序列化是2.56µs，
不包括CPU读owners、WQE、排队或设备更新。metadata/payload仍一起受现有completion发布约束，
**没有提前META_READY**。

固定payload偏移改为2,097,664B；reply stride为88,080,896B，8槽预留672MiB。
实际只传有效metadata和payload，不传预留空洞。完整字段见[共享协议](remote_du_protocol.md)。
capture三元组格式也升级，旧二进制capture用基线标签重放，当前版本需重新采集。

使用同版本的 Torch 扩展和 C8 OPP，重启进程并重新捕获图。
Torch schema未增加资源参数；generation/ticket仍显式，reply/completion/context仍通过runtime属性绑定。

## 3. 新索引流水

每请求固定Q0/subblock0为唯一mirror写入者，其他AIV继续原计算和唯一KV安装，不参与索引。
一次取最多64条record，形成最多128个patch：

```text
非空victim → (victim, -1)
新token   → (token, destination_slot)
```

Vector按token生成精确bit key，Sort32＋MrgSort对这128项排序；不排序routes。
Scalar顺扫排序结果，生成紧凑的目标行与patch边界，不遍历整个mirror。
每次最多4行（256B）：

```text
MTE2 读取目标64B行 → Vector应用patch → MTE3写回
              bank0/bank1交替；仅复用时等待旧写回
```

最多四行含64个不同token，单次VF能够处理；空victim不产生patch。
该批所有行完成写回后，才读下一批records并复用scratch。不同record批次可能修改同一行，
不能省掉这个边界，否则后读的旧行可能覆盖已提交patch。没有全局AIC/AIV索引握手。

推进位置保持现有KV插空接口：

- `Progress`：每tile在V1/V2下发后探测completion，确认后绑定本请求records。
- `IndexBeforeKvWait`：准备小批计划，或消费已加载mirror行。
- `IndexAfterKvReady`：排下一波mirror行读取。
- `IndexAfterKvSubmit`：排已修改行写回，不挡住当前L1-ready。
- Q0尾部：完成未推进的patch；整体算子结束前完成所有写入。

这仍有Scalar排序结果分组、MTE指令下发与批间drain，不是“全Vector零Scalar”。
最多800次int32修改不能当成仅3.2KiB实际流量：400miss最坏分散到800行，
单次行读写约100KiB，还可能因跨批同一行多次访问而产生冗余。profile单独统计行访问数。

## 4. 正确性与依赖

Pool成功请求保证新token唯一、destination唯一，victim与新token集合不相交，
且victim不在本轮hit中。CPU回归检验这些不变量；生产不新增集合相交扫描。
因此不同目标行不需要“全核清旧完毕→全核写新”屏障。同一行必须合并或串行读改写。

仍须保留：

- completion确认后才首次读取reply，不提前预取header/records/payload；
- patch的MTE2→Vector→MTE3及bank/批次复用；
- raw UB的Vector读完、KV安装MTE3读完后才能复用；
- 所有KV安装、mirror写入、SFA完成后才APPLIED；下一轮LISSend依赖整个CopySFA完成。

本轮SFA使用prepared/routes/staging，不消费更新中的mirror。镜像提前更新并不意味着
下一轮可以提前开始，也不意味着KV已经安装。

UB新增5KiB：4KiB records/key/value/sort区，1KiB targets及两份256B行buffer。
原先owners输入、owners构造/写回、L1索引中转和AIC索引mailbox均已删除。
最终资源使用须看编译器报告。

## 5. 构建与验证命令

NPU端：

```bash
BUILD_JOBS=32 SOC_VERSION=ascend950 ENABLE_LOCAL_AIV=1 ENABLE_C8_MTP_OPS=1 KVCACHE_SCATTER_COPY_OP_NAME=ALL bash build_and_install.sh
```

Pool端：

```bash
bash test/urma_mock_pool/build.sh
```

旧 `COPY_SFA_INDEX_*` 参数已删除，不再选择生产路径。下面先不建Pool，调用真实CopySFA：

```bash
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 --source-capacity 131072 --miss-pattern boundary --index-slots boundary --record-order interleaved --layers 4 --iterations 3 --check-index-reuse
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 4 --misses 513 --miss-pattern random --index-slots free --record-order interleaved --iterations 3
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 1 --misses 2048 --miss-pattern random --index-slots random --iterations 3
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 0 --layers 4 --iterations 3
```

覆盖完整mirror、KV和原生SFA输出；owners仅保留在CPU oracle。interleaved故意打散record，
让同一mirror行跨批重复访问，并检验非单调ordinal。再跑63/64/65边界及
`--execution graphex`；延迟发布用eager加`--delay-us 200`。

性能和细粒度诊断分开跑，性能模式每轮恢复固定miss负载：

```bash
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 --perf --warmup 5 --iterations 10 --with-msprof --profile-dir copy_sfa_v3_perf
python test/test_copy_sfa_mtp_c8.py --device npu:6 --bs 32 --misses 400 --perf --warmup 1 --iterations 3 --profile
```

## 6. Profile v3

每query/subblock32个uint64，`[L,B,4,2,32]`；关闭profile不读新增时钟，
仍保留功能状态/安装计数。原0–15字段语义不变，新增：

| 字段 | 含义 |
| --- | --- |
| 16 | record MTE下发/观察等待 |
| 17 | patch展开、排序、按行分组与同步 |
| 18 | mirror行读取下发/观察等待 |
| 19 | Vector应用patch |
| 20 | MTE3写回下发 |
| 21 | bank复用和批尾drain |
| 22 / 23 | mirror行访问次数 / 有效patch数量 |
| 24–31 | 保留，清零 |

16–21已经包含在mirror总计时中，不与总计时重复相加，也不相加各核最大值。
profile开启会在局部Vector阶段加V→Scalar观察点，诊断会扰动流水；
性能结论以关闭细粒度profile的msprof完整kernel/chain为准。

`--profile`直接打印各组表格和新增mirror明细。加`--profile-raw`才保留JSON；
离线用`python test/copy_sfa_profile.py 日志文件 --warmup 1`。
新解析器拒绝v2记录，旧结果请用基线标签的解析器，不要混算。

MarkStamp编码仍为request×128＋query×32＋phase。
v3 Q0写入者中27/31表示一小批patch计划构造起止（不再代表旧模式整批mirror更新）；
15为mirror行MTE2下发，28为records加载。最终drain的28使用batch31/query3，不与Q0混淆。
