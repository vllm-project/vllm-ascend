/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dequant_swiglu_quant_cut_group.h
 * \brief
 */

#ifndef DEQUANT_SWIGLU_QUANT_CUT_GROUP_H
#define DEQUANT_SWIGLU_QUANT_CUT_GROUP_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "dequant_swiglu_quant.h"

namespace DequantSwigluQuantGroupOps {
using namespace AscendC;
constexpr static int64_t GROUPINDEX_STRIDE = 2;

TEMPLATE_DSQ_DECLARE
class DequantSwigluQuantGroup : public DequantSwigluQuantOps::DequantSwigluQuantBase<TEMPLATE_DSQ_ARGS> {
 public:
 __aicore__ inline DequantSwigluQuantGroup(TPipe* pipe) : DequantSwigluQuantOps::DequantSwigluQuantBase<TEMPLATE_DSQ_ARGS>(pipe)
  {
    this->pipe_ = pipe;
  };
  __aicore__ inline void Process();

 private:
  __aicore__ inline void ProcessGroupCounts();
};

TEMPLATE_DSQ_DECLARE
__aicore__ inline void DequantSwigluQuantGroup<TEMPLATE_DSQ_ARGS>::ProcessGroupCounts() {
  // Give each block one contiguous row range across the expert list.
  // Only experts intersecting the range need their scales loaded.
  const int64_t total = this->tl_->inDimx;
  const int64_t blocks = this->tl_->maxCoreNum;
  const int64_t span = (total + blocks - 1) / blocks;
  int64_t begin = this->blockIdx_ * span;
  const int64_t end = begin + span < total ? begin + span : total;
  int64_t offset = 0;
  for (int64_t group = 0; group < this->tl_->inGroupNum && begin < end; ++group) {
    const int64_t rows = this->groupIndexGm_(group);
    if (rows <= 0) {
      continue;
    }
    offset += rows;
    if (begin < offset) {
      const int64_t stop = offset < end ? offset : end;
      this->ProcessSingleGroupPerCore(group, stop - begin, begin);
      begin = stop;
    }
  }
}

TEMPLATE_DSQ_DECLARE
__aicore__ inline void DequantSwigluQuantGroup<TEMPLATE_DSQ_ARGS>::Process() {
  this->CreateOffsetLocalTensor(this->UbSingleOutSize_, this->tl_->swigluMode);
  if (this->tl_->speGroupType == 0) {
    ProcessGroupCounts();
    return;
  }
  this->groupOffset_ = 0;
  int64_t cuGroupIdx = this->blockIdx_;
  for (int32_t groupIdx = 0; groupIdx < this->tl_->inGroupNum; ++groupIdx) {
    int64_t realGroupIdx = this->groupIndexGm_(groupIdx * GROUPINDEX_STRIDE);
    this->realDimx_ = this->groupIndexGm_(groupIdx * GROUPINDEX_STRIDE + 1);
    if (this->realDimx_ <= 0) {
      break;
    }
    if (groupIdx == cuGroupIdx) {
      this->ProcessSingleGroupPerCore(realGroupIdx, this->realDimx_, this->groupOffset_);
      cuGroupIdx += this->tl_->maxCoreNum;
    }
    this->groupOffset_ += this->realDimx_;
  }
}

}  // namespace DequantSwigluQuantGroupOps
#endif  // DEQUANT_SWIGLU_QUANT_CUT_GROUP_H
