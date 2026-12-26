# 仓库协作约定

本仓库的设计与开发文档统一使用中文。

## 临时验证与正式测试

- 临时穿刺、小型逻辑模型、源码片段抽取后配合 mock/stub 的验证，仅在仓库根目录
  已忽略的 `tmp/`、仓库外临时目录或命令行中运行；不要放入 `test/` 等正式目录，也不要提交。
- 为本次改动编写的配置文件、EID表、CLI参数解析、命令拼接和启动脚本等小型辅助验证，
  默认属于临时测试，只能放在根目录已忽略的 `tmp/`、仓库外或命令行中运行。
  即使直接调用生产Python/C++实现、使用unittest或测试全部通过，也不能据此自行升级为
  正式测试；没有用户明确要求保留为入库测试，不得新增到 `test/` 等正式目录。
- 用户要求实现配置解析器或运行脚本，不等于要求提交其配套单元测试。生产工具可按任务
  入库，临时验证文件不能随之提交，也不要在正式文档中将其列为长期回归入口。
- 即使抽取了生产代码，只要没有在真实算子执行环境中验证，也不能将这种临时检查
  当作正式算子测试引入仓库。验证结果应说明范围，不能替代算子编译、设备正确性或性能验证。
- 优先扩展已有正式测试；新增入库测试应服务于明确的长期回归需求，并直接调用真实
  算子或生产实现。用户明确要求保留的独立算法测试、测试工具按其指定范围处理。
- 已有此类临时测试不自动批量删除，需要清理时先确认范围。

## 诊断信息交换

- 与用户交换的诊断日志、性能摘要和精简结果统一放在根目录 `log/`，按实验或问题分子目录；
  不再向根目录或设计文档目录新增一次性日志、`overlap-*.csv`、`task_time*.csv` 等采集产物。
- `log/` 只保留用户需要交换的小型文本、CSV、JSON及复现信息；原始 PROF/perf/trace、
  Tensor、二进制、大型数据和临时验证程序仍放在已忽略的 `tmp/` 或仓库外，不得混入提交。
- 清理旧日志采用普通提交，不擅自重写 Git 历史；删除或提交范围必须显式列出，
  不顺带暂存他人的未提交代码、测试或文档。

## GraphEx 相关修改

修改以下任一内容前，必须完整阅读 [`experience/graphex.md`](experience/graphex.md)：

- `torch.compile(..., backend="npugraph_ex")` 的图编排；
- `torchair.scope.npu_stream_switch`、跨流 Event 或多流流水；
- Hcomm、URMA、MemFabric 等外部设备直接访问的内存；
- persistent AICPU/CPU worker 与 AIV 算子之间的共享地址；
- caller-owned、swapped-memory、注册 HBM 或 raw GVA 的图内传递。

实现后必须检查 FX 参数列表，确保外部注册的 staging、completion、command/control
buffer 没有被提升为普通 GraphEx placeholder；同时核对实际设备地址、注册 GVA、流归属
和跨流依赖。新增经验应回写 `experience/graphex.md`，不要只留在临时日志或提交说明中。

## AICPU 相关修改

修改以下任一内容前，必须完整阅读 [`experience/aicpu.md`](experience/aicpu.md)：

- `hcomm_kernel/` 下的 device kernel、参数结构或 polling 循环；
- AICPU 与 CPU、AIV、URMA/DMA 共享的 HBM 控制结构；
- generation、ready、command、completion、profile ring 的内存序和缓存维护；
- `507011`、AICPU timeout、debug/非 debug 行为不同等问题。

涉及 GraphEx 中的 AICPU 通信时，必须同时阅读 `experience/graphex.md` 和
`experience/aicpu.md`。实现后需要明确 cache-line 所有者、写入者、读取者、复用周期和
部署边界；新增经验应回写对应文档。
