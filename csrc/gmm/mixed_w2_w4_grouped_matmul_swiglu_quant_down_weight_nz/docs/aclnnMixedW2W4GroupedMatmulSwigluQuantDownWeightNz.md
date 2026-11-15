# aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：面向MoE FFN的专家前馈网络场景，在一次算子调用中融合Gate/Up GroupedMatmul、W2输出随路缩放、SwiGLU、MXFP8动态量化和Down GroupedMatmul，输出BF16结果。每个专家可独立选择W2A8或W4A8权重路径，适用于已经完成专家路由、且同一专家的token在输入中连续存放的计算场景。

- 权重格式：Gate/Up和Down权重均为预打包zN数据。W2权重使用2-bit code和N32×K32（GS32×32）pair LUT；W4权重使用MXFP4 E2M1 code和K32 E8M0 scale。输入激活及SwiGLU后的内部中间结果使用MXFP8 E4M3FN编码。

- 功能边界：当前不支持bias、smooth scale、top-k路由权重和额外残差输入。`groupList`固定采用count语义。SwiGLU变种按一次接口调用统一选择，不能在同一次调用中为不同专家选择不同变种。

- 接口关系：本接口为独立的新算子。本文中的两个C接口共同组成两段式调用流程：`aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNzGetWorkspaceSize`用于校验参数、构造执行器并返回workspace大小；`aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz`用于在指定stream上执行计算。

- 专家路径：`isGateUpWeightW4`和`isDownWeightW4`均为`UINT32` Tensor，每个专家只占用1 bit。专家编号为 $e$ 时，word索引为 $\lfloor e/32\rfloor$，bit索引为 $e\bmod 32$；bit为0表示W2，bit为1表示W4。

  | Gate/Up bit | Down bit | 专家路径 | 生效的随路scale |
  | :---: | :---: | --- | --- |
  | 0 | 0 | W2A8 Gate/Up + W2A8 Down | `gateUpNormScale`、`downNormScale` |
  | 0 | 1 | W2A8 Gate/Up + W4A8 Down | `gateUpNormScale` |
  | 1 | 1 | W4A8 Gate/Up + W4A8 Down | 无 |
  | 1 | 0 | 不支持 | 不适用 |

- Host tiling：Gate/Up与Down分别根据packed weight的精确Byte长度判断是否存在W2/W4专家，
  仅构建实际启用分支的tiling。每阶段满足
  `weightBytes=(E+W4Count)*Kstage*Nstage/4`；两个权重Tensor的逻辑长度必须等于按位图拼接后的实际长度，
  不包含额外容量padding。纯W2+W2的`stageMask=0x5`，纯W4+W4为`0xA`，
  全W2 Gate/Up + 全W4 Down为`0x9`。不增加公开参数，也不读取设备位图或增加D2H同步。

- SwiGLU变种和目标模型：Gate/Up结果固定沿最后一维前后分半，前半部分为激活分支，后半部分为线性分支。`swigluVariant`是唯一的SwiGLU模式参数。

  | `swigluVariant` | 变种 | 目标模型 |
  | :---: | --- | --- |
  | 0 | 标准SwiGLU | GLM-5.3 |
  | 1 | 固定阈值10.0的限幅SwiGLU | DeepSeek-V4、DeepSeek-V4.1 |
  | 2 | 固定系数4.0和25.0的SiTU-GLU | Kimi-K3 |

- 计算公式：

  公式中的符号含义如下。

  | 符号 | 含义 |
  | --- | --- |
  | $E$ | 专家数量 |
  | $M_e$ | 专家 $e$ 对应的token数量 |
  | $M$ | 输入行容量，$0\le\sum_{e=0}^{E-1}M_e\le M$；有效token连续位于开头 |
  | $K$ | Gate/Up Matmul的归约维度 |
  | $N$ | Gate和Up的总输出宽度 |
  | $H$ | SwiGLU输出宽度及Down Matmul的归约维度，$H=N/2$ |
  | $D$ | Down Matmul的输出宽度 |
  | $X_e$ | 专家 $e$ 的输入激活，逻辑shape为 $[M_e,K]$ |
  | $s_e^X$ | 专家 $e$ 的输入激活scale，沿 $K$ 方向每32个元素广播一次 |
  | $Z_e$ | 专家 $e$ 的Gate/Up结果，逻辑shape为 $[M_e,N]$ |
  | $S_e$ | 专家 $e$ 的SwiGLU结果，逻辑shape为 $[M_e,H]$ |
  | $Q_e$、$s_e^Q$ | $S_e$动态量化得到的内部E4M3FN数据及E8M0 scale |
  | $Y_e$ | 专家 $e$ 的最终输出，逻辑shape为 $[M_e,D]$ |

  1. `groupList`固定保存各专家的token数量。根据前缀和确定专家 $e$ 的连续输入区间：

     $$\operatorname{rowBegin}(e)=\sum_{i=0}^{e-1}groupList[i]$$

     $$M_e=groupList[e]$$

     $$X_e=x[\operatorname{rowBegin}(e):\operatorname{rowBegin}(e)+M_e,:]$$

  2. 输入激活的MXFP8反量化对W2和W4路径相同：先将E4M3FN值与对应的K32 E8M0 scale相乘。

     $$\widetilde{X}_e[m,k]=X_e[m,k]\cdot s_e^X[m,k]$$

     当`isGateUpWeightW4`中专家 $e$ 的bit为0时，执行W2 Gate/Up路径。W2权重的每两个2-bit code通过所属N32×K32 pair LUT查表，得到两个E4M3FN值。完成FP32累加后，再逐输出通道应用W2随路scale并转为BF16：

     $$R_e^{GU}[m,n]=\sum_{k=0}^{K-1}\widetilde{X}_e[m,k]\cdot\operatorname{DecodeW2Lut}(gateUpWeight,gateUpWeightAux,e,n,k)$$

     $$Z_e[m,n]=\operatorname{BF16}\!\left(R_e^{GU}[m,n]\cdot gateUpNormScale[e,n]\right)$$

  3. 当`isGateUpWeightW4`中专家 $e$ 的bit为1时，执行W4 Gate/Up路径。W4权重code先由E2M1精确解码，再与`gateUpWeightAux`中对应输出通道、对应K32组的E8M0 scale相乘, 记解码后的权重scale为 $s_e^{W,GU}[n,g]$：

     $$\widetilde{W}_e^{GU}[n,k]=\operatorname{DecodeE2M1}(gateUpWeight,e,n,k)\cdot s_e^{W,GU}[n,\lfloor k/32\rfloor]$$

     $$Z_e[m,n]=\operatorname{BF16}\!\left(\sum_{k=0}^{K-1}\widetilde{X}_e[m,k]\cdot\widetilde{W}_e^{GU}[n,k]\right)$$

     W4路径不读取`gateUpNormScale`。

  4. $Z_e$的逻辑列顺序固定为`[Gate,Up]`，沿最后一维前后分半：

     $$x_{\mathrm{glu}}=Z_e[:,0:H],\qquad x_{\mathrm{linear}}=Z_e[:,H:N]$$

     根据`swigluVariant`选择计算公式。`sigmoid`、`tanh`和乘法使用FP32中间计算。

     - `swigluVariant=0`，标准SwiGLU：

       $$S_e=\left(x_{\mathrm{glu}}\cdot\operatorname{sigmoid}(x_{\mathrm{glu}})\right)\odot x_{\mathrm{linear}}$$

     - `swigluVariant=1`，DeepSeek-V4限幅SwiGLU：

       $$\widehat{x}_{\mathrm{glu}}=\min(x_{\mathrm{glu}},10.0)$$

       $$\widehat{x}_{\mathrm{linear}}=\operatorname{clamp}(x_{\mathrm{linear}},-10.0,10.0)$$

       $$S_e=\left(\widehat{x}_{\mathrm{glu}}\cdot\operatorname{sigmoid}(\widehat{x}_{\mathrm{glu}})\right)\odot\widehat{x}_{\mathrm{linear}}$$

     - `swigluVariant=2`，Kimi SiTU-GLU：

       $$\operatorname{SiTU}(x_{\mathrm{glu}})=4.0\cdot\operatorname{tanh}\!\left(\frac{x_{\mathrm{glu}}}{4.0}\right)\cdot\operatorname{sigmoid}(x_{\mathrm{glu}})$$

       $$\operatorname{LinearTanh}(x_{\mathrm{linear}})=25.0\cdot\operatorname{tanh}\!\left(\frac{x_{\mathrm{linear}}}{25.0}\right)$$

       $$S_e=\operatorname{SiTU}(x_{\mathrm{glu}})\odot\operatorname{LinearTanh}(x_{\mathrm{linear}})$$

  5. 将 $S_e$按最近偶数舍入转为BF16，再沿 $H$ 方向每32个元素形成一个MX量化组。量化固定采用cuBLAS方式，不提供算法选择参数。缩放乘法使用FP32中间计算，结果经BF16 RNE舍入后再转为FP8。固定某token行并省略行索引，设第 $g$ 个量化组中的BF16元素为 $V_{e,g,j}$，其中 $0\le j<32$，则：

     $$a_{e,g}=\max_{0\le j<32}\left|V_{e,g,j}\right|$$

     对有限非零的 $a_{e,g}$：

     $$r_{e,g}=\frac{a_{e,g}}{448},\qquad \eta_{e,g}=\max\left(-126,\left\lceil\log_2 r_{e,g}\right\rceil\right),\qquad s_{e,g}^{Q}=2^{\eta_{e,g}}$$

     $$Q_{e,g,j}=\operatorname{cast}_{\mathrm{E4M3FN},\mathrm{RNE},\mathrm{SAT}}\!\left(\operatorname{BF16}\!\left(V_{e,g,j}\cdot\operatorname{BF16}\!\left(\frac{1}{s_{e,g}^{Q}}\right)\right)\right)$$

     $s_{e,g}^{Q}$以带偏置的E8M0编码保存；每64个元素连续保存两个K32 scale。全零组使用单位scale，数值为$2^0=1$，对应E8M0编码`127`，量化结果为0。$Q_e$保存在workspace中；$s_e^Q$通过`intermediateScale`输出。Gate/Up在限幅之前出现NaN或Inf，或SwiGLU结果非有限时，对应scale编码为`255`，调用方必须拒绝该结果。

  6. 当`isDownWeightW4`中专家 $e$ 的bit为0时，执行W2 Down路径。W2权重同样由N32×K32 pair LUT解码；完成FP32累加后，逐输出通道应用W2随路scale并转为BF16。下式 $s_e^Q[m,g]$ 表示内部E8M0编码解码后的实际scale：

     $$R_e^{D}[m,d]=\sum_{h=0}^{H-1}\operatorname{DecodeE4M3FN}(Q_e[m,h])\cdot s_e^Q[m,\lfloor h/32\rfloor]\cdot\operatorname{DecodeW2Lut}(downWeight,downWeightAux,e,d,h)$$

     $$Y_e[m,d]=\operatorname{BF16}\!\left(R_e^{D}[m,d]\cdot downNormScale[e,d]\right)$$

  7. 当`isDownWeightW4`中专家 $e$ 的bit为1时，执行W4 Down路径。E2M1权重与`downWeightAux`中的K32 E8M0 scale共同完成反量化,记解码后的权重scale为 $s_e^{W,D}[d,g]$：

     $$\widetilde{W}_e^{D}[d,h]=\operatorname{DecodeE2M1}(downWeight,e,d,h)\cdot s_e^{W,D}[d,\lfloor h/32\rfloor]$$

     $$Y_e[m,d]=\operatorname{BF16}\!\left(\sum_{h=0}^{H-1}\left(\operatorname{DecodeE4M3FN}(Q_e[m,h])\cdot s_e^Q[m,\lfloor h/32\rfloor]\right)\cdot\widetilde{W}_e^{D}[d,h]\right)$$

     W4路径不读取`downNormScale`。

  8. 所有 $Y_e$按专家顺序拼接为最终`output`。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNzGetWorkspaceSize`接口获取计算所需的workspace大小以及包含算子计算流程的执行器，再调用`aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz`接口执行计算。

```cpp
aclnnStatus aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNzGetWorkspaceSize(
    const aclTensor*  x,
    const aclTensor*  gateUpWeight,
    const aclTensor*  gateUpWeightAux,
    const aclTensor*  gateUpNormScale,
    const aclTensor*  downWeight,
    const aclTensor*  downWeightAux,
    const aclTensor*  downNormScale,
    const aclTensor*  xScale,
    const aclTensor*  groupList,
    const aclTensor*  isGateUpWeightW4,
    const aclTensor*  isDownWeightW4,
    int64_t           swigluVariant,
    aclTensor*        output,
    aclTensor*        intermediateScale,
    uint64_t*         workspaceSize,
    aclOpExecutor**   executor);
```

```cpp
aclnnStatus aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz(
    void*           workspace,
    uint64_t        workspaceSize,
    aclOpExecutor*  executor,
    aclrtStream     stream);
```

## aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNzGetWorkspaceSize

该接口完成输入参数校验、输出shape校验、内部混合路由和偏移元数据构造以及算子执行流程构造，并返回执行所需的workspace大小和executor。

- **参数说明**

  <table style="undefined;table-layout:fixed;width:1500px"><colgroup>
  <col style="width:230px"><col style="width:85px"><col style="width:250px"><col style="width:415px">
  <col style="width:145px"><col style="width:85px"><col style="width:160px"><col style="width:130px">
  </colgroup>
  <thead><tr><th style="white-space:nowrap">参数名</th><th style="white-space:nowrap">输入/输出</th><th>描述</th><th>使用说明</th><th>数据类型</th><th>数据格式</th><th style="white-space:nowrap">维度(shape)</th><th>非连续Tensor</th></tr></thead>
  <tbody>
    <tr><td style="white-space:nowrap">x（aclTensor*）</td><td>输入</td><td>MXFP8格式的输入激活。</td><td>$M$非负，$K$为64的正整数倍；同一专家的token连续存放，支持尾部容量padding。</td><td>FLOAT8_E4M3FN</td><td>ND</td><td>2维，$[M,K]$</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">gateUpWeight（aclTensor*）</td><td>输入</td><td>预打包的Gate/Up权重。</td><td>不支持空Tensor。按专家编号拼接为连续Byte Tensor；各段编码和长度由`isGateUpWeightW4`决定。逻辑列顺序为`[Gate,Up]`，设备段内部按Gate32、Up32交错。</td><td>UINT8</td><td>ND</td><td>1维，$[gateUpWeightBytes]$</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">gateUpWeightAux（aclTensor*）</td><td>输入</td><td>Gate/Up权重的辅助数据。</td><td>不支持空Tensor。按专家编号拼接；W2段保存N32×K32 pair LUT，W4段保存K32 E8M0 scale，沿N方向按Gate32、Up32交错，与对应权重的物理通道顺序一致；每个通道连续保存K/32个scale，每个W4专家段内部布局等价于`[N,K/64,2]`，公开输入仍为拼接后的一维UINT8 Tensor。W4段中的`0xFF`无效。</td><td>UINT8</td><td>ND</td><td>1维，$[gateUpAuxBytes]$</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">gateUpNormScale（aclTensor*）</td><td>输入</td><td>W2 Gate/Up累加结果的逐输出通道随路scale。</td><td>不支持空Tensor。$N$为128的正整数倍；每行对应一个专家，列顺序保持逻辑`[Gate,Up]`。W4专家对应行保留但不参与计算；编码要求见参数补充说明。</td><td>UINT64</td><td>ND</td><td>2维，[E,N]</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">downWeight（aclTensor*）</td><td>输入</td><td>预打包的Down权重。</td><td>不支持空Tensor。按专家编号拼接为连续Byte Tensor；各段编码和长度由`isDownWeightW4`决定。</td><td>UINT8</td><td>ND</td><td>1维，[downWeightBytes]</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">downWeightAux（aclTensor*）</td><td>输入</td><td>Down权重的辅助数据。</td><td>不支持空Tensor。按专家编号拼接；W2段保存N32×K32 pair LUT，W4段保存K32 E8M0 scale。W4段中的`0xFF`无效。</td><td>UINT8</td><td>ND</td><td>1维，$[downAuxBytes]$</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">downNormScale（aclTensor*）</td><td>输入</td><td>W2 Down累加结果的逐输出通道随路scale。</td><td>不支持空Tensor。每行对应一个专家；W4专家对应行保留但不参与计算；编码要求见参数补充说明。</td><td>UINT64</td><td>ND</td><td>2维，$[E,D]$</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">xScale（aclTensor*）</td><td>输入</td><td>输入激活的MX量化因子。</td><td>不支持空Tensor。沿$K$方向每64个元素存储两个连续的K32 E8M0 scale；`0xFF`不是有效编码。</td><td>FLOAT8_E8M0</td><td>ND</td><td>3维，$[M,\lceil K/64\rceil,2]$</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">groupList（aclTensor*）</td><td>输入</td><td>各专家的token数量。</td><td>长度为$E$，$E$的取值范围为$[1,256]$；元素非负，允许全0，总和不得超过$M$。</td><td>INT64</td><td>ND</td><td>1维，$[E]$</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">isGateUpWeightW4（aclTensor*）</td><td>输入</td><td>Gate/Up权重路径的1-bit专家位图。</td><td>不支持空Tensor。每个专家占1 bit；0表示W2，1表示W4。末尾word中超出专家数量的高位必须为0。</td><td>UINT32</td><td>ND</td><td>1维，$[\lceil E/32\rceil]$</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">isDownWeightW4（aclTensor*）</td><td>输入</td><td>Down权重路径的1-bit专家位图。</td><td>不支持空Tensor。每个专家占1 bit；0表示W2，1表示W4。末尾word中超出专家数量的高位必须为0。</td><td>UINT32</td><td>ND</td><td>1维，$[\lceil E/32\rceil]$</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">swigluVariant（int64_t）</td><td>输入</td><td>SwiGLU变种选择。</td><td>对本次调用的所有专家统一生效；0表示标准SwiGLU，1表示DeepSeek-V4限幅SwiGLU，2表示Kimi SiTU-GLU。</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
    <tr><td style="white-space:nowrap">output（aclTensor*）</td><td>输出</td><td>最终Down Matmul输出。</td><td>由调用方创建并传入；$D$为32的正整数倍。只写有效行，padding内容未定义。</td><td>BFLOAT16</td><td>ND</td><td>2维，$[M,D]$</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">intermediateScale（aclTensor*）</td><td>输出</td><td>SwiGLU后的E8M0 scale原始编码。</td><td>只读取有效行；`255`表示非有限中间结果。padding不初始化。</td><td>UINT8</td><td>ND</td><td>2维，$[M,N/64]$</td><td>×</td></tr>
    <tr><td style="white-space:nowrap">workspaceSize（uint64_t*）</td><td>输出</td><td>Device侧workspace大小。</td><td>不支持空指针；由第一段接口写入。</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
    <tr><td style="white-space:nowrap">executor（aclOpExecutor**）</td><td>输出</td><td>包含算子计算流程的执行器。</td><td>不支持空指针；由第一段接口写入并传给第二段接口。</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
  </tbody>
  </table>

### 参数补充说明

两项当前都是必填输入。虽然 W4 路径不读取它们，纯 W4 调用仍需提供 `[E,N]`、`[E,D]` 的合法 Tensor；
API 校验、InferShape 和 tiling 使用这些 shape 获取 N/D，暂不支持 `nullptr` 或空 Tensor。
数据大小合计为 `8 * E * (N + D)` Byte；设备数据占用 HBM，调用者保留的 Host 数据缓冲另占等量 Host 内存。
W4 权重的 MX E8M0 scale 位于 WeightAux 中，仍按原约定提供。

`gateUpNormScale`和`downNormScale`的每个scale元素占用一个`uint64_t`：

- 低32 bit保存IEEE FP32位模式；
- 高32 bit必须为0；
- 当前硬件路径使用FP32位模式的`[31:13]`，低13 bit必须为0；
- 解码后的FP32 scale必须为有限值，不允许NaN或Inf；
- 同一专家的scale在该专家的所有token行上广播；
- W4专家对应行不会被读取，但Tensor仍须保留完整shape。

- **返回值**

  `aclnnStatus`：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

第一段接口完成入参校验，出现以下场景时报错：

<table style="undefined;table-layout: fixed;width: 1180px"><colgroup>
<col style="width: 230px"><col style="width: 120px"><col style="width: 830px">
</colgroup>
<thead><tr><th>返回码</th><th>错误码</th><th>描述</th></tr></thead>
<tbody>
<tr><td>ACLNN_ERR_PARAM_NULLPTR</td><td>161001</td><td>x、gateUpWeight、gateUpWeightAux、gateUpNormScale、downWeight、downWeightAux、downNormScale、xScale、groupList、isGateUpWeightW4、isDownWeightW4、output、workspaceSize或executor为空指针。</td></tr>
<tr><td rowspan="6">ACLNN_ERR_PARAM_INVALID</td><td rowspan="6">161002</td><td>输入或输出的数据类型、数据格式、维度或shape不满足支持范围。</td></tr>
<tr><td>两个W4位图的长度不等于$\lceil E/32\rceil$、末尾高位不为0，或存在不支持的W4 Gate/Up + W2 Down路径。</td></tr>
<tr><td>权重或权重辅助数据的实际Byte数与两个W4位图推导出的总长度不一致。</td></tr>
<tr><td>Host `groupList`含负数，长度不等于$E$，或元素之和大于$M$。Device counts在kernel入口校验；非法时停止计算并将diagnostic输出设为`255`。</td></tr>
<tr><td>`swigluVariant`不为0、1或2。</td></tr>
<tr><td>当前设备不属于Ascend 950PR&950DT系列产品。</td></tr>
</tbody>
</table>

## aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz

该接口使用第一段接口返回的executor，在指定stream上执行算子计算。

- **参数说明**

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| `workspace` | 输入 | Device侧申请的workspace内存地址；`workspaceSize`大于0时不能为空，等于0时可传`nullptr`。 |
| `workspaceSize` | 输入 | Device侧workspace大小，必须使用第一段接口返回的值。 |
| `executor` | 输入 | 第一段接口返回的op executor，不能为空。 |
| `stream` | 输入 | 指定算子执行的ACL stream。 |

- **返回值**

返回`aclnnStatus`状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

当`executor`为空，或`workspaceSize`大于0且`workspace`为空时，返回`ACLNN_ERR_PARAM_NULLPTR`（161001）。

## 约束说明

- **确定性计算**：默认确定性实现。

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT系列产品</term>：

    - 所有关联参数必须使用同一组 $E$、$M$、$K$、$N$、$H$ 和 $D$。`xScale`、`groupList`、两个W4位图、两组随路scale、`output`以及四个权重或辅助数据blob之间的shape和长度必须相互匹配。
    - 不支持某个专家的Gate/Up bit为1且Down bit为0，即W4 Gate/Up + W2 Down路径。
    - 每个零token专家仍须保留完整的权重段、辅助数据段和随路scale行。
    - `swigluVariant`只支持0、1和2；固定公式及常量见“计算公式”，不提供额外变种参数。
    - SwiGLU后的MXFP8动态量化固定采用cuBLAS方式和RNE舍入，不提供量化算法或舍入模式参数。
<!-- end id7 -->

### `groupList`语义

`groupList[e]`固定表示专家 $e$ 的token数，即 $M_e$。所有元素必须非负，且满足：

$$0\le\sum_{e=0}^{E-1}groupList[e]\le M$$

记有效行数为`live_rows=sum(groupList)`。输出和diagnostic只对`[0, live_rows)`有效；所有后续读取必须mask掉padding。当`live_rows=0`时不执行GEMM，不写任何输出。调用方还须校验counts非负且总和不超过容量，不能仅检查有效行的scale。

例如：

```text
groupList = [3,1,0,2]
```

| 专家 | token数 | `x`/`output`行范围 |
| :---: | :---: | --- |
| 0 | 3 | `[0,3)` |
| 1 | 1 | `[3,4)` |
| 2 | 0 | 空分组 |
| 3 | 2 | `[4,6)` |

专家2虽然没有token，仍占用自己的packed weight、aux和随路scale段。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

<!-- npu="950" id8 -->
- <term>Ascend 950PR&950DT系列产品</term>：

  以下示例展示两段式接口调用。Tensor创建、预打包权重和输入数据准备应在完整示例源码中完成。

  ```cpp
  #include "acl/acl.h"
  #include "aclnnop/aclnn_mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz.h"

  aclnnStatus RunMixedW2W4Ffn(
      const aclTensor *x,
      const aclTensor *gateUpWeight,
      const aclTensor *gateUpWeightAux,
      const aclTensor *gateUpNormScale,
      const aclTensor *downWeight,
      const aclTensor *downWeightAux,
      const aclTensor *downNormScale,
      const aclTensor *xScale,
      const aclTensor *groupList,
      const aclTensor *isGateUpWeightW4,
      const aclTensor *isDownWeightW4,
      aclTensor *output,
      aclTensor *intermediateScale,
      aclrtStream stream)
  {
      // 0: 标准SwiGLU；1: DeepSeek-V4限幅SwiGLU；2: Kimi SiTU-GLU。
      constexpr int64_t swigluVariant = 0;

      uint64_t workspaceSize = 0;
      aclOpExecutor *executor = nullptr;
      auto ret = aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNzGetWorkspaceSize(
          x,
          gateUpWeight,
          gateUpWeightAux,
          gateUpNormScale,
          downWeight,
          downWeightAux,
          downNormScale,
          xScale,
          groupList,
          isGateUpWeightW4,
          isDownWeightW4,
          swigluVariant,
          output,
          intermediateScale,
          &workspaceSize,
          &executor);
      if (ret != ACL_SUCCESS) {
          return ret;
      }

      void *workspace = nullptr;
      if (workspaceSize > 0) {
          const auto aclRet = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          if (aclRet != ACL_SUCCESS) {
              return static_cast<aclnnStatus>(aclRet);
          }
      }

      ret = aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz(
          workspace, workspaceSize, executor, stream);
      const auto syncRet = aclrtSynchronizeStream(stream);
      if (workspace != nullptr) {
          aclrtFree(workspace);
      }
      if (ret != ACL_SUCCESS) {
          return ret;
      }
      return static_cast<aclnnStatus>(syncRet);
  }
  ```
<!-- end id8 -->
