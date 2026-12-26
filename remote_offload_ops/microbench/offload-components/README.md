# 卸载组件测试

[Host SDMA H2D 测试](sdma/README.md)包含独立的 CMake 工程和运行脚本。
测试使用固定 Miss 计划，覆盖单独搬运、CPU Gather、完成标记写入、串行执行与流水执行。
需要验证从 TopK 到 HBM 的完整路径时，请使用 [Host SDMA 库](../../host_offload/host_sdma.md)。

- [gather_balance.cpp](gather_balance.cpp) 用于测量多端口 Gather 的负载分布。
- [C2/C3 离线统计](../../plot/README.md)说明如何从已有结果包生成覆盖表和图表。
