# 清理前 Pool DU 参考实现

来自本仓库 `e830cac57`，对应 tag `pool-du-before-clean-baseline-20260908`。
保留旧算法候选、打点、Session/Pump，供旧重放及正确性对照使用。
相对 include 路径已调整，算法保持原样。

生产 Pool 不包含本目录。当前生产测试为 `test/test_remote_du_clean.cpp`；
旧 `remote_du_replay`、`test_remote_du_parallel`、`test_sorted_du` 使用这里的参考。
部署和范围见 [无打点基线](../../docs/remote_du_clean_baseline.md)。
