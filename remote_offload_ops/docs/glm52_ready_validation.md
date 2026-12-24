# GLM-5.2：真实轨迹上的 CopySFA ready 旁路验证

## 范围与进度

先分离“数据消费正确性”与“LISSend/PoolDU选择正确性”。模型继续执行
本地 **LIDU → KSC → 原生SFA**；旁路消费同一逻辑TopK、同一搬运plan和真实KV，
使用 **ready回包 → CopySFA**。不发送URMA，不把Python封包当作PoolDU验证。

- [x] CopySFA增加32/64头入口，64头在一个kernel中按两个32头tile调度。
- [x] 新输入消费框架256槽位causal tail与环形slot，不构造`257+query`个tail。
- [x] 采集LIDU之前mirror、KSC之前KV/plan，以及真实Q和本地SFA参考输出。
- [x] 默认抽所选selection group前3次稳定BS1/MTP3调用，覆盖full及shared跟随层。
- [x] 失败保存独立CPU快照；单次CopySFA离线重放、payload/route错误注入入口。
- [x] CPU数据转换/快照生命周期检查、配置与启动脚本单测。
- [ ] A5/CANN编译与32/64头数值、动态tail、真实模型旁路实机验收。
- [ ] 固定同一TopK对拍真实PoolDU；独立比较LISSend和LIDU选择。
- [ ] 远端Get/shared FETCH整网、DP4、TP1的128头支持。

首轮限 **DP1、TP1/TP2、BS1、MTP3、eager**；实际attention必须32或64头。
GLM-5.2若TP1产生128头，本轮不支持，先用TP2。裁层需保留完整full/shared组，
使`num_hidden_layers`、`indexer_types`及实际权重一致；不自动修改checkpoint。

## 核内适配与部署

新输入`query[4B,H,576]` BF16、`prepared_slots[4B,1,2304]` INT32，
`H=32/64`，output为`[4B,H,512]` BF16。每路前2048项是hit slot或负编码miss token；
后256项来自框架：有效slot前缀，其后填`-1`，有效部分可在256-slot ring中回绕。
历史联合测试的2308宽度暂时兼容，其语义仍为`257+q`；新框架/独立单测使用2304。
不要混作性能对照，否则会同时改变S2 tile数。

64头内部使用`(request, head_tile)`调度，计算仍为32头/每AIV16行，不扩大H32的UB/VF
容量，也不在Python拆成两次kernel。Q/输出按真实H寻址，metadata按真实request寻址。
只有head_tile0执行安装与AIC mirror更新，另一组直接从同一staging计算。
status汇总所有head tile，安装计数不重复。细粒度profile只保存head_tile0，不代表64头
完整设备时长；后者需msprof。没有更改wire、Pool或hcomm。

算子仓重编配套Torch extension与C8 OPP：

```bash
BUILD_JOBS=32 SOC_VERSION=ascend950 ENABLE_C8_MTP_OPS=1 ENABLE_AICPU_KERNEL=0 bash build_and_install.sh
python test/test_copy_sfa_mtp_c8.py --device npu:0 --heads 64 --bs 1 --misses 400 --layers 2 --iterations 3
python test/test_copy_sfa_mtp_c8.py --device npu:0 --heads 64 --bs 32 --misses 400 --tail-tokens 256 --perf --warmup 2 --iterations 5
python test/test_copy_sfa_mtp_c8.py --device npu:0 --heads 64 --bs 1 --misses 100 --tail-tokens 0 --iterations 2
```

默认tail-start=127，覆盖回绕；还需覆盖heads32/64、miss0/100/400、tail0/1/64/256、
BS1/4/16/32。零miss此前的超时问题不能因接口适配宣称解决，见`mempool-issues.md`。
`--delay-us`沿用已有SDMA延迟发布单测，先eager，不用于模型shadow。

## 在线验证：框架仓

先安装本仓extension（或将本仓`torch_extension`加入PYTHONPATH），更新框架Python。
`examples/dsa_demo/simple_test_1p.py`默认模型为`/home/models/GLM-5.2-w4a4c8-mxfp4_99`，
默认DP4/TP2；以下显式改成DP1/TP2：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
VLLM_ASCEND_SMOKE_MODEL_PATH=/absolute/path/to/cropped_glm52 \
VLLM_ASCEND_SMOKE_DATA_PARALLEL_SIZE=1 \
VLLM_ASCEND_SMOKE_TENSOR_PARALLEL_SIZE=2 \
VLLM_ASCEND_SMOKE_MAX_NUM_SEQS=1 \
VLLM_ASCEND_SMOKE_RUN_MODE=eager \
VLLM_ASCEND_SMOKE_ENABLE_OFFLOAD=1 \
VLLM_ASCEND_SMOKE_ENABLE_MTP=1 \
VLLM_ASCEND_SMOKE_MTP_NUM_SPECULATIVE_TOKENS=3 \
VLLM_ASCEND_SMOKE_ENABLE_MTP_GRAPH=0 \
python examples/dsa_demo/simple_test_1p.py --mtp-eager \
  --ready-shadow-dir ./ready_shadow --ready-shadow-steps 3 --ready-shadow-group 0
```

可先加`--dry-run`。默认23k输入超过8192 resident预算；短prompt可能不触发sparse，
报告覆盖不足是失败，不是pass。first-fill和非四query调用不计入覆盖。
group是full层的紧凑selection-state id，不是物理层号。

模型始终返回本地SFA结果，candidate只写副本，full/shared各取本层KV。
验证有D2H、临时HBM、Host校验与同步，**不可测性能**；这里只比较固定参考选择的消费，
不证明LISSend与LIDU产生相同TopK。

`DSA_READY_SHADOW_RESULT`包含source=ready/path=remote、rank/layer/epoch、
字节/mirror/attention差异数、max_abs/relative_l2及status。KV/mirror严格一致，
attention固定`atol=0.08, rtol=0.03`，不自动放宽。KSC之后状态是字节oracle，
LIDU之后状态是mirror oracle；候选执行前副本不包含本轮KSC安装。

精度失败不在层内抛出，避免另一TP rank阻塞在后续collective。`generate`结束后用
vLLM的[collective_rpc](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/llm/#vllm.entrypoints.llm.LLM.collective_rpc)
汇总小型worker报告。全部rank、整个group及要求次数通过才成功；缺覆盖失败。
设备硬故障/超时不保证可恢复，此机制不能掩盖kernel挂死。

## 失败重放

默认只在失败时落盘，保存真实Q/TopK/tail、搬运数据、前后KV/mirror及rank/group/epoch。
不保存连接或注册地址；重放创建独立mock，generation固定1。这是单次真实输入重放，
不是重新自由生成，也不重新校准随机数据。

```bash
python -m kvcache_scatter_copy_custom_ops.ready_shadow ready_shadow/rank0_step8_layer0.pt --device npu:0
python -m kvcache_scatter_copy_custom_ops.ready_shadow ready_shadow/rank0_step8_layer0.pt --device npu:0 --inject payload
python -m kvcache_scatter_copy_custom_ops.ready_shadow ready_shadow/rank0_step8_layer0.pt --device npu:0 --inject route
```

注入需要非零miss：payload修改应被字节比较抓到，非法ordinal应由kernel status定位。
采集阶段失败先看`phase=before_lidu/before_ksc`，不能将不完整快照用于算子重放。
