# 来源

仓库：`https://github.com/xwLearnsLLM/vLLM-ascend-DSA`。
分支：`ops_lidu_scattercopy_sfa_a5`。
提交：`0fc1c89e71fe6375512379cb86c7fbe190ab6f1d`。
原目录：`csrc/src/kvcache_scatter_copy_c8`。

保留设备及 Host OpDef/tiling 实现，目录改名以避免覆盖当前 KSC。
许可沿用源文件声明及同次引入的 `../fused_copy_sfa_c8/LICENSE`。
接口、测试和适配差异见
[`docs/reference_copy_sfa_a5.md`](../../../docs/reference_copy_sfa_a5.md)。
