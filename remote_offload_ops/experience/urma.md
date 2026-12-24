# URMA 通信错误与排障经验

本文记录已确认案例及错误解释边界，不将一个状态码绑定为唯一根因。
数据面完成错误、管理面 API 返回值、HCCP 错误码和设备原始 CQE 字段不是同一编码空间。

## 2026-11-04：Host UB 设备配对不通也会报告 LOCAL_ACCESS_ERR

### 现场与已确认结论

C6a 独立 CPU→NPU WRITE 探针在第一轮地址校验失败：

```text
context=address_preflight mapping=ordinary base=0 delta=4194304 generation=1
expected_cookie=1 code=4 cqe_valid=1 actual_cookie=0 actual_status=4
actual_flag=0x2 actual_opcode=0 actual_length=0 actual_tpn=0
```

4KiB 和 hugetlb-2m 两种源页型均复现。大页现场已确认64MiB payload物化在指定NUMA，
CPU源VA与注册VA一致；编译使用系统URMA头，运行加载系统liburma。
用户最终确认：**选错Host UB设备，该Host设备与所选NPU不通；改用可连通的配对后通过。**
错误发生在正式性能矩阵前，尚未执行fixed/refill与chain/per_wr的采样。
这不是已证明的大页、源页缺失、队列容量或新增测试算法错误；本案例也没有确定驱动内部
究竟在哪个保护/路由检查点将该情况归一成LOCAL_ACCESS_ERR。

### 不应误读的字段

- `actual_status=4`在对应公开URMA枚举中为`URMA_CR_LOC_ACCESS_ERR`。它是排查线索，
  **不能仅凭名字断定CPU源内存注册坏了，也不能据此排除Host设备/EID配对不通。**
- C6a链中的payload WR使用`user_ctx=0`，尾部ready才使用递增cookie。payload发生错误时
  也可能返回错误CQE，早于期待的尾CQE；因此本例的cookie=0不构成独立的cookie算法错误。
  不能跳过错误CQE、只继续等待cookie=1。
- `flag=0x2`按对应公开布局表示发送侧Jetty完成；`opcode`只对接收完成有定义。
  不能看到`opcode=0`就认定实际WRITE被误发成SEND。
- 错误完成的`length=0/tpn=0`不能反推提交的WR长度/TP必然为0，应核对原描述符及
  资源创建/导入日志。
- `mapping=ordinary`在source probe里表示不使用VA别名，与`source_pages=4k/hugetlb-2m`
  是不同维度；不能把ordinary当作“小页已生效”。

### 推荐排查顺序

1. 先保存实际Host设备名/EID/index、NPU逻辑与物理ID/EID/index，验证**同一配对的真实
   数据面往返**。能够枚举EID、创建context、查询TP或导入资源，都不等于WRITE已经可用。
   换机器后不可沿用“同一设备名肯定连同一组NPU”的假定。
2. 区分失败阶段：分配/预触→MR注册→资源导入→首次post/CQE→正式迭代。
   第一轮就失败时，不优先调整长期在途预算、CQ深度或性能分段参数。
3. 对照源/目的VA和注册GVA、MR长度、SGE范围、token/权限及资源context归属；
   比较编译头/库路径与进程实际加载的liburma/provider/HCCP，不能仅看命令行环境变量。
4. 页型仅作为单变量对照；4KiB与hugetlb都失败后，不继续把增加大页数量当作修复。
5. 仍无法定位时，保存近期内核/UMMU/UDMA日志及实际WR描述符，必要时从单条小WRITE开始
   分级自检。未知在途DMA不能注销/复用MR，错误不确认成功、不静默重连。

本例的Host错误选择已由用户现场修正，不在文档中硬编码可用设备名/EID；测试应使用当台
机器已验证的配置。该次原始失败记录保留在历史提交`46f2bcde4`的`urma.txt`；
临时日志已从当前版本清理，后续精简诊断统一放在[`log/`](../log/README.md)。

## 状态语义速查：不是根因对照表

下列CQE数值对应本文核对的公开枚举；部署时仍以实际URMA头文件及provider版本为准。
除上述status=4案例外，此表不表示本仓逐一复现过这些故障。

| 来源/数值 | 语义 | 排查边界 |
| --- | --- | --- |
| CQE status=0，cookie不符 | 成功完成，但不属于当前期望WR | 检查多owner、旧CQE、cookie分配/匹配；不能一律当作可丢弃旧项 |
| CQE status=4 | 本地访问错误 | 本地资源/MR/权限及设备配对均需核对；本例由Host设备选错触发 |
| CQE status=8 | 远端访问或终止错误 | 核对远端MR、权限、地址范围和生命周期，不仅检查本地源 |
| CQE status=9 | ACK超时 | 核对路由、对端状态、TP及重传；不能只提高等待超时 |
| CQE status=10 | RNR重试耗尽 | 核对实际动词与远端接收资源；不要给纯WRITE路径无依据地补RECV |
| CQE status=11 | WR被flush | 回溯更早的首个错误，flush可能只是后续结果 |
| `urma_init`返回EEXIST（常见17） | 当前进程已初始化 | 与CQE status不同；借用已有owner，不为重试随意uninit其它模块的资源 |

状态枚举与字段定义参考[openEuler URMA API文档](https://docs.openeuler.org/zh/docs/24.03_LTS_SP4/unifiedbus/unifiedbus/urma/URMA%20API%20Guide.ch.html)。
注册内存/图生命周期另见[GraphEx经验](graphex.md)，AICPU缓存和完成边界见[AICPU经验](aicpu.md)。
