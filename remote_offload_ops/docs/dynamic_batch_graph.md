# 同容量图覆盖动态真实 Batch

## 设备合同

`B_cap`决定query、actual_q、rows、status与workspace的形状；实际`B`仅由运行时
`req_pool_entries`的值决定。有效稳定row为前缀，尾部PAD使用`-1`，不是框架本地的
`padding_pool_index`。负数非法值、PAD之后再出现真实row、越过连接容量均报错。
框架根据`row_modes`生成此向量，不改变原来的TND累计query长度：例如容量6、真实3时，
仍可传`[4,8,12,16,20,24]`，rows为`[r0,r1,r2,-1,-1,-1]`。

| 节点 | 实际工作 | PAD行为 |
| --- | --- | --- |
| LISSend | 真实前缀QLI/排序/查mirror，发送ceil(B/16)组 | logical/prepared置-1；不访问绑定或SQ |
| 源full层原生SFA | 保留框架容量、真实seq_lens及完整选择Tensor | 使用原生padding语义 |
| GATHER_ONLY | 验证前层真实status，发送真实组 | 不构造descriptor、不读取PAD status |
| CopySFA | 真实前缀计算、安装、mirror更新、等待对应completion | attention/status置零；不等回包 |
| APPLIED | 仅确认真实row完整消费 | 不修改PAD或已退出row的APPLIED |

LISSend/CopySFA在进入数学流水之前，让所有AIC/AIV从同一输入得到一致工作量。
零真实请求直接走局部输出初始化与返回，不建立只有一侧参与的握手。
有效query仍限定MTP3四路；这不是任意query长度、稀疏PAD洞或新增请求的支持。

连接的groups/period保持初始化值，不能用缩批后的groups解码layer。部分组使用原有
紧凑wire布局，PAD不上传，不需要Pool协议改动。图容量可大于连接初始batch；有效B
仍不可超过连接容量，所有多余group不得访问外部命令/回包槽。

64-head内部一个请求对应两个数学head tile；收尾status汇总已改回真实请求数，避免
将两倍数学任务数当成status/generation数组长度。此项仍需实机验证。

## 框架与旧实现的区别

- 去掉`(BatchDescriptor, active B)`图key，恢复仅按原生BatchDescriptor缓存。
- 去掉图内`query[:4*B]`、`table[:B]`等真实前缀切片；scratch按图容量保留。
- 连接成功并完成一次真实eager预热后，缩批不再要求按新B额外预热。
- 图外binding/PUT/REFRESH仍只读取真实行；它们不是模型的图内切片。
- 已连接的idle可在同容量图中变成全PAD；从未建链的idle仍eager。o_proj/MoE照常参与。
- cache写入不再冻结capture时的真实token数，沿用原生slot=-1过滤PAD的方式。

容量本身变化仍可选择另一张图；连接地址变化仍报错。暂不支持新请求补入或稳定row复用。

## 部署与单算子验证

需要同时更新框架Python、extension、C8 OPP（LISSend/CopySFA）及普通OPP
（GATHER_ONLY/APPLIED）。不需要重编Pool/hcomm。必须重新启动进程、重新建图。

```bash
SOC_VERSION=ascend950 ENABLE_C8_MTP_OPS=1 ENABLE_LOCAL_AIV=1 \
  ENABLE_AICPU_KERNEL=0 BUILD_JOBS=32 bash build_and_install.sh
source .kvcache_scatter_copy_env

# 不开Pool，使用真实CopySFA＋隐藏mock回包。每层只capture一次。
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 32 --heads 32 \
  --misses 400 --layers 2 --iterations 7 --execution aclgraph \
  --active-batches 32,17,16,3,0,7,32 --padded-mirror

# 从全PAD首次capture，再出现真实请求；另测64-head。
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 6 --heads 64 \
  --misses 100 --iterations 5 --execution aclgraph --active-batches 0,6,3,0,5

# 初次真实B小于capture容量；验证不把额外行当成连接中的真实row。
python test/test_copy_sfa_mtp_c8.py --device npu:0 --bs 32 --runtime-bs 16 \
  --heads 32 --layers 2 --misses 100 --iterations 4 --execution aclgraph --active-batches 16,3,0,16
```

也可用`--execution graphex`检查FX外部buffer占位符和是否发生重新编译。
PAD组不预置对应generation的completion：误轮询会超时，而不是被mock假ready遮住。
单测比较有效attention、完整KV原始字节和mirror（包括PAD稳定row不变），PAD status/output
必须全零。这仅覆盖CopySFA；LISSend发送及APPLIED必须继续用真实链路验证。

## 整网验收

先DP2/TP1，再DP4/TP2；同容量分别覆盖真实B=6/5、6/3、6/0，以及32→17→16的G1消失。
保留原有remote-shared JSON，先开启validate，固定Q=4、初始cohort和不复用row。

1. DEBUG查看`DSA_SHARED_GRAPH_ROWS`的active变化、graph_rows不变。
2. 同容量后续应为`DSA_SHARED_GRAPH_REPLAY`，不因active B变化重新CAPTURE或报warmup。
3. Pool每层命令数为ceil(B/16)，全PAD时为零；真实request handle/row映射仍正确。
4. 核对TopK/真实KV以及status；不能只用FULL日志或进程未超时判断正确。
5. 核对注册command/reply/completion仍隐藏、VA/GVA未变、消费→APPLIED→下轮发送顺序。
6. 关闭validate/debug后才采性能。PAD初始化和设备读取有效B不是零成本。

本地无CANN/NPU，当前仅Host检查通过；上述设备编译、图回放、PAD cache写入语义和
多DP/TP通信正确性均待服务器实测。既有MTE error不能仅凭此次修改就归因为padding。
