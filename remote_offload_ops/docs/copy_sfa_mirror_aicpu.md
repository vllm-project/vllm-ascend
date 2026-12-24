# 可选 AICPU mirror kernel

## 范围与状态

- [x] 独立 `CopySfaMirrorAicpu(void*)`，无 Hcomm、owners、KV 搬运或 Pool 协议修改。
- [x] queue-safe Torch launcher、Meta、图外预加载；mock/真实连接复用同一隐藏runtime。
- [x] 扩展现有真实 CopySFA 单测：同流、eager双流、PAD、错误、完整mirror与KV对照。
- [x] 本机生产kernel Host算法的临时 ASAN/UBSAN 检查；不提交该临时入口。
- [ ] CANN/设备加载、AICPU缓存可见性、图捕获/重放、性能与多轮设备验证。
- [ ] 整网并行支线及错误汇合接入。**本次不修改整网默认路径**。

默认仍走已有 CopySFA SIMD/AIC 后端。本kernel仅维护mirror，不替代ScatterSFA、
completion、完整KV安装或APPLIED。初版一笔batch是一个AICPU task，内部请求串行处理；
尚未做AICPU多task/多核调度，不能预先承诺比AIC/SIMD快或能完全掩盖。
整网还需同时观察HCCL/MoE尾时延：索引工作迁到AICPU后仍可能与通信/runtime争用资源。
此版不改AICPU绑核、调度优先级或原HCCL配置。

## 构建与加载

`ENABLE_MIRROR_AICPU=1`只启用新launcher，与历史 `ENABLE_AICPU_KERNEL` 独立，
后者可保持0。不需要重编Pool/Hcomm，不修改CANN系统目录或安全验签设置。

若普通/C8 OPP已部署，只构建新so和extension：

```bash
bash csrc/build_mirror_aicpu.sh
export COPY_SFA_MIRROR_AICPU_JSON="$PWD/tmp/mirror-aicpu/libcopy_sfa_mirror_aicpu.json"
cd torch_extension
ENABLE_AICPU_KERNEL=0 ENABLE_MIRROR_AICPU=1 MAX_JOBS=32 \
  python setup.py build_ext --inplace --force
cd ..
```

脚本按CANN环境查找aarch64 Linux编译器；也可指定
`AICPU_CXX_COMPILER=/实际路径/aarch64-target-linux-gnu-g++`。
设备so仅依赖标准C/C++环境，不包含CANN/Hcomm头。`MIRROR_AICPU_OUT_DIR`可改输出目录；
默认产物在忽略的 `tmp/mirror-aicpu/`，不能提交。

完整构建可用 `ENABLE_MIRROR_AICPU=1 ENABLE_AICPU_KERNEL=0 bash build_and_install.sh`，
但仍应在测试进程中设置上述JSON环境变量。仅打开mirror不会打开历史AICPU/Hcomm。

`.json`与`.so`同目录、同名。使用
[CANN自定义库加载模式cpuKernelMode=1](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1810.html)，
不复用旧Hcomm的内置mode=0，也不修改`ccl_kernel.json`。若设备拒绝自定义so加载，
先保留真实错误码并核对驱动/CANN部署要求，不能把编译成功当成已能在AICPU运行。
设备未验证前不自动修改机器安全配置。

图外设置设备后调用 `native.remote_du_mirror_aicpu_load()`；单测已调用。
binary按当前context/配置缓存，存活到进程退出；不能在活跃图/任务期间重编替换so、
关闭连接或reset设备，也不跨context使用同一function handle。

## Torch接口与结果

```python
torch.ops.nanovllm_dsa.remote_du_mirror_aicpu_out(
    req_pool_entries, generation, ordering_ticket,
    mirror, index_status, copy_status=None,
    profile=False, timeout_ms=5000,
)  # -> ()
```

| 参数 | 类型/shape | 语义 |
| --- | --- | --- |
| req_pool_entries | INT32 `[B]` | 稳定row的有效前缀，后续PAD=-1；B为图容量1..32 |
| generation | INT64 `[ceil(B/16)]` | 执行时读取，沿用连接的全局layer/group编码 |
| ordering_ticket | INT64 `[ceil(B/16),2]` | **只读**检查generation/error，不确认消费、不推进ticket |
| mirror | INT32 `[R,W]` | 普通caller-owned完整连续HBM表；W含metadata/padding，64B行对齐 |
| index_status | INT64 `[B,8]` | 新独立caller-owned输出，每请求64B独写；不得与其它参数重叠 |
| copy_status | 可选INT64 `[B,4]` | 同流join模式：读已有CopySFA状态，索引错误写入其error；不是并发输入 |

runtime、reply、completion仍在C++内部解析，不放进Torch schema/FX。字段不含channel、jetty
或新的generation计数器。显式内存参数都是普通图内Tensor，不伪装成外部注册区。
index_status八列依次为generation、error、union records、layer、wait_ns、update_ns、cache_ns、
row_total_ns；不开profile仍输出前四列，后四列为0。PAD整行写0。

wait是组级poll/检查窗口，复制给该组各请求，**不可相加**。update为三元组应用累计；
cache含records刷新/本地复制及mirror写前、写后维护。row_total含该请求工作和本组wait，
不含前面请求的串行排队，不等于整个AICPU kernel时延；kernel总时长看msprof。
业务错误写status后正常退出，ABI/空指针等不可安全报告的错误才返回kernel错误。

## 更新与缓存所有权

```text
读取本轮rows/generation/ticket（先刷新）
 → 等本组completion的对应generation（civac + acquire，有界超时）
 → 首次刷新并读取header/offsets
 → 每批最多128条Install（1.5KiB固定栈）：
      刷新并复制records → 检查边界
      → 对实际token/victim涉及的mirror行civac，批末dsb
      → 清mirror[victim]、写mirror[token]=slot
      → 同批mirror行civac并dsb，发布本批修改
 → 完整64B index_status发布；可选把错误join回CopySFA status
 → kernel完成（不发送APPLIED）
```

只维护涉及的cache line，不扫描整张mirror、不排序/建hash目录。重复line允许重复civac；
同批所有写前维护结束后才开始store，写后统一维护，避免同批不同patch互相踩踏。
此方案仍有Scalar随机写和cache维护成本，只是转移到独立AICPU，不代表这些成本消失。
Pool须保持victims与new tokens互不相交、各自唯一的既有不变量。

mirror唯一写者必须为此AICPU：CopySFA显式传`update_mirror=False`，其它AIC/AIV/SIMD不得
同时写同一行。本轮CopySFA用prepared slots/routes，不消费更新中的mirror；下一次LISSend
必须等AICPU和CopySFA两支线完成。不能只依赖CopySFA结束或经过一个step的时间。
本kernel对外部DMA数据做cache维护，不能把AIC/AIV跨kernel退出假设直接套到AICPU DCache。
receipt、kernel完成、索引status和APPLIED是不同概念。

## 两种接续方式

**同流正确性基线**：

```text
CopySFA(update_mirror=False)
  → AICPU(copy_status=CopySFA status)
  → 原APPLIED / 下一轮LISSend
```

kernel只在CopySFA status与generation正确后更新；索引错误合入原status，APPLIED不会
因此误确认。这是串行基线，不是性能掩盖方案。原CopySFA及APPLIED仍不可删除。

**独立流eager穿刺**：

```text
输入ready Event ─┬→ CopySFA(update_mirror=False) ───┐
                └→ AICPU(copy_status=None) ─ Event┤
                                                 ↓
                                      汇合 → 验收两份status
```

现有单测`--aicpu-overlap`覆盖此方式，所有Tensor由测试持有到汇合及验证完成。
join使用真实stream Event，没有Host中间同步，不轮询AIV写出的微粒度mailbox。
**它尚未接入整网APPLIED**：只等index_done仍不足以传播index_status错误，接整网前
必须补设备侧错误join/门禁或明确的完整图出口验收；不能忽略独立状态直接APPLIED。
GraphEx模式暂只测同流路径；原CopySFA schema仍保守声明mirror可写，不能宣称后端会
自动把两节点并行。未来图内并行还需审计readonly边界及join，不能把eager结果套用。

## 无池真实算子验证

```bash
# 同流：数值、安装、完整mirror、metadata/padding、逆序records；可测试H64。
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 32 --heads 64 --misses 400 \
  --source-capacity 131072 --miss-pattern boundary --index-slots free \
  --record-order interleaved --padded-mirror --mirror-backend aicpu --profile

# 有界延迟completion + 独立流；不启动额外AIV作为publisher。
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 4 --misses 400 \
  --mirror-backend aicpu --aicpu-overlap --delay-us 100 --profile

# 固定容量图覆盖动态B/全PAD（同流，先完成eager验收）。
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 32 --misses 400 \
  --active-batches 32,17,3,0,7 --iterations 5 --execution graphex --mirror-backend aicpu

# 完整链Event计时：包括CopySFA、AICPU及汇合，不以单个CopySFA变短作为收益。
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 32 --misses 400 \
  --source-capacity 131072 --mirror-backend aicpu --aicpu-overlap \
  --perf --warmup 3 --iterations 10
```

最后一项打印 `COPY_SFA_AICPU_CHAIN_PERF_JSON`，包含candidate完整链及原生SFA的mean/p50、
配对差值，scope明确包含launch gap和事件join。不要与原`--with-msprof`的单kernel准入混用；
如需时间线，用外部msprof包住同一命令，同时看`CopySfaMirrorAicpu`和`A5CopySfaMtpC8`。
原单kernel自动准入入口对aicpu模式拒绝，避免把索引时长漏掉。

还应覆盖M=0/1/1025/4096、pool-error、连续generation和相同records幂等；
`index_status`失败时必须停止确认，不可把部分mirror已修改当成可继续推理。
本机仅编译/运行了生产C++的Host算法路径（非aarch64时cache维护为空），
不代表so能够部署、cache指令可用、GraphEx参数地址或真实URMA可见性已通过。
