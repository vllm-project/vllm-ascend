// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"
#include "w4a8_gmm2.h"

using namespace AscendC;
using namespace matmul;
using namespace vllm_ascend::w4a8;
namespace {
template <typename T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR addr) {
  GlobalTensor<T> t;
  t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(addr));
  return t;
}

using In = MatmulType<TPosition::GM, CubeFormat::ND, int4b_t, false>;
using Weight = MatmulType<TPosition::GM, CubeFormat::NZ, int4b_t, false>;
using Out = MatmulType<TPosition::GM, CubeFormat::ND, half, false>;
using Bias = MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;
template <int V>
using D = AscendC::Std::integral_constant<int32_t, V>;
template <int A, int B, int C>
using Shape3 = AscendC::Std::tuple<D<A>, D<B>, D<C>>;
template <int K>
__aicore__ constexpr MatmulApiStaticTiling MakeConfig() {
  auto m = GetMDLConfig(false, false, 0, true, false, false, true);
  m.basicM = 16;
  m.basicN = TILE_N;
  m.basicK = 128;
  m.singleCoreM = 16;
  m.singleCoreN = TILE_N;
  m.singleCoreK = K;
  m.enableSetBias = false;
  return AscendC::GetMatmulApiTiling<In, Weight, Out, Bias, Shape3<16, TILE_N, K>, Shape3<16, TILE_N, K>,
                                     Shape3<16, TILE_N, 128>>(m);
}

template <int K>
struct Projection {
  static constexpr auto config = MakeConfig<K>();
  using Kernel = matmul::MatmulImpl<In, Weight, Out, Bias, config>;
};

// Each cube core handles one contiguous N tile at a time. NZ offset is in int4 elements.
template <int K>
__aicore__ inline void Project(GM_ADDR table, GM_ADDR packed, GM_ADDR w, GM_ADDR scale, GM_ADDR partial,
                               uint32_t width) {
  auto jobs = Global<uint32_t>(table);
  uint32_t tasks = jobs.GetValue(0);
  uint32_t cores = GetBlockNum();
  typename Projection<K>::Kernel mm;
  TCubeTiling t{};
  t.M = 16;
  t.N = width;
  t.Ka = K;
  t.Kb = K;
  t.singleCoreM = 16;
  t.singleCoreN = TILE_N;
  t.singleCoreK = K;
  t.baseM = 16;
  t.baseN = TILE_N;
  t.baseK = 128;
  t.stepM = 1;
  t.stepN = 1;
  t.stepKa = K / 128;
  t.stepKb = K / 128;
  t.depthA1 = K / 128;
  t.depthB1 = K / 128;
  t.usedCoreNum = cores;
  t.dbL0A = 2;
  t.dbL0B = 2;
  t.dbL0C = 1;
  mm.SetSubBlockIdx(0);
  mm.Init(&t);
  mm.SetOrgShape(16, width, K);
  auto a = Global<int4b_t>(packed);
  auto b = Global<int4b_t>(w);
  auto s = Global<uint64_t>(scale);
  auto y = Global<half>(partial);
  for (uint32_t j = GetBlockIdx(); j < tasks * (width / TILE_N); j += cores) {
    uint32_t desc = jobs.GetValue(1 + j / (width / TILE_N));
    uint32_t expert = desc & 255, row = (desc >> 8) & 255, rows = desc >> 16;
    uint32_t col = (j % (width / TILE_N)) * TILE_N;
    mm.SetSingleShape(rows * 2, TILE_N, K);
    mm.SetTensorA(a[row * 2 * K]);
    auto wb = b[(expert * width + col) * K];
    mm.SetTensorB(wb);
    mm.SetQuantVector(s[expert * width + col]);
    mm.Iterate();
    mm.GetTensorC(y[row * 2 * width + col]);
  }
  mm.End();
}

}  // namespace

extern "C" __global__ __aicore__ void w4a8_gmm2_cube(GM_ADDR table, GM_ADDR packed, GM_ADDR w, GM_ADDR scale,
                                                     GM_ADDR partial, uint32_t k, uint32_t n) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
  if ASCEND_IS_AIC {
    TPipe pipe;
    if (k == 512)
      Project<512>(table, packed, w, scale, partial, n);
    else
      Project<1024>(table, packed, w, scale, partial, n);
  }
}

namespace vllm_ascend::w4a8 {
void LaunchCube(void* stream, uint8_t* table, uint8_t* packed, uint8_t* weight, uint8_t* scale, uint8_t* partial,
                uint32_t k, uint32_t n, uint32_t cubeCores) {
  w4a8_gmm2_cube<<<cubeCores, nullptr, stream>>>(table, packed, weight, scale, partial, k, n);
}
}  // namespace vllm_ascend::w4a8
