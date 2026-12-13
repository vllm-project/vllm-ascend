// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "mxfp4_fwht_simd_out_tiling_data.h"
#include "mxfp4_fwht_simd_out_template_tiling_key.h"
#include "vf/mxfp4_fwht_simd_out_vf.cpp"

#include "kernel_operator.h"

namespace {
using namespace AscendC;
constexpr uint32_t kWidth = vllm_ascend::mxfp4_simd::HEAD_SIZE;
class Mxfp4SimdOutKernel {
 public:
  __aicore__ inline void Init(GM_ADDR input, GM_ADDR signs, GM_ADDR output) {
    inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    signsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(signs));
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    InitBuffer();
  }

  __aicore__ inline void LoadSigns() { DataCopy(signs_, signsGm_, kWidth); }

  template <bool Inverse, bool SingleTile>
  __aicore__ inline void Process(uint64_t partition) {
    const uint32_t core = GetBlockIdx();
    const auto rowsPerBlock = static_cast<uint32_t>(partition);
    const auto extraBlocks = static_cast<uint32_t>(partition >> 32);
    begin_ = core * rowsPerBlock + (core < extraBlocks ? core : extraBlocks);
    end_ = begin_ + rowsPerBlock + (core < extraBlocks);

    if constexpr (SingleTile) {
      const uint32_t count = end_ - begin_;
      CopyIn(begin_, count, 0);
      WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
      RunRotateVf<Inverse>(0, count);
      CopyOut(begin_, count, 0);
      WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    } else {
      ProcessTiles<Inverse>();
    }
  }

 private:
  template <bool Inverse>
  __aicore__ inline void ProcessTiles() {
    uint32_t count = RowsInTile(begin_);
    CopyIn(begin_, count, 0);
    for (uint32_t row = begin_, tile = 0; row < end_; ++tile) {
      const uint32_t bank = tile % kBanks;
      const uint32_t next = row + count;
      const uint32_t nextCount = RowsInTile(next);
      if (nextCount != 0) {
        const uint32_t nextBank = (tile + 1) % kBanks;
        if (tile + 1 >= kBanks) {
          WaitFlag<HardEvent::MTE3_MTE2>(nextBank);
        }
        CopyIn(next, nextCount, nextBank);
      }

      WaitFlag<HardEvent::MTE2_V>(bank);
      RunRotateVf<Inverse>(bank, count);
      CopyOut(row, count, bank);
      row = next;
      count = nextCount;
    }
    // Retire the outstanding store before reusing either UB bank.
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    if (end_ - begin_ > kTileRows) {
      WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
  }

  static constexpr uint32_t kTileRows = vllm_ascend::mxfp4_simd::TILE_ROWS;
  static constexpr uint32_t kBanks = 2;
  static constexpr uint32_t kTileElements = kTileRows * kWidth;
  static constexpr uint32_t kTileBytes = kTileElements * sizeof(bfloat16_t);

  __aicore__ inline void InitBuffer() {
    // The VF loads each row into registers before replacing it in the same bank.
    for (uint32_t bank = 0; bank < kBanks; ++bank) {
      input_[bank] = LocalTensor<bfloat16_t>(TPosition::VECIN, bank * kTileBytes, kTileElements);
      output_[bank] = LocalTensor<bfloat16_t>(TPosition::VECOUT, bank * kTileBytes, kTileElements);
    }
    signs_ = LocalTensor<float>(TPosition::VECIN, kBanks * kTileBytes, kWidth);
  }

  __aicore__ inline uint32_t RowsInTile(uint32_t row) const { return end_ - row < kTileRows ? end_ - row : kTileRows; }

  __aicore__ inline void CopyIn(uint32_t row, uint32_t count, uint32_t bank) {
    DataCopy(input_[bank], inputGm_[static_cast<uint64_t>(row) * kWidth], count * kWidth);
    SetFlag<HardEvent::MTE2_V>(bank);
  }

  template <bool Inverse>
  __aicore__ inline void RunRotateVf(uint32_t bank, uint32_t count) {
    auto* tile = reinterpret_cast<__ubuf__ bfloat16_t*>(input_[bank].GetPhyAddr());
    asc_vf_call<vllm_ascend::mxfp4_simd::vf::RotateTileVf<Inverse>>(
        tile, reinterpret_cast<__ubuf__ float*>(signs_.GetPhyAddr()), tile, static_cast<uint16_t>(count));
  }

  __aicore__ inline void CopyOut(uint32_t row, uint32_t count, uint32_t bank) {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(outputGm_[static_cast<uint64_t>(row) * kWidth], output_[bank], count * kWidth);
    SetFlag<HardEvent::MTE3_MTE2>(bank);
  }

  LocalTensor<bfloat16_t> input_[kBanks], output_[kBanks];
  LocalTensor<float> signs_;
  GlobalTensor<bfloat16_t> inputGm_, outputGm_;
  GlobalTensor<float> signsGm_;
  uint32_t begin_, end_;
};
}  // namespace

template <bool INVERSE, bool SINGLE_TILE>
__global__ __aicore__ void mxfp4_fwht_simd_out(GM_ADDR input, GM_ADDR signs, GM_ADDR output, GM_ADDR workspace,
                                               GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(Mxfp4FwhtSimdOutTilingData);
  InitSocState();
  Mxfp4SimdOutKernel kernel;
  kernel.Init(input, signs, output);
  kernel.LoadSigns();
  GET_TILING_DATA_PTR_WITH_STRUCT(Mxfp4FwhtSimdOutTilingData, data, tiling);
  kernel.Process<INVERSE, SINGLE_TILE>(data->partition);
}
