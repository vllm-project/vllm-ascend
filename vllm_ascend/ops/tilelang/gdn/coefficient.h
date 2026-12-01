// SPDX-License-Identifier: Apache-2.0
// A3: keep FP32 solve intermediates; quantize only the final BF16 coefficient.
constexpr AscendC::FixpipeConfig GDN_COEF_NZ = {AscendC::CO2Layout::NZ, false};
constexpr AscendC::FixpipeConfig GDN_INVERSE_ND = {AscendC::CO2Layout::ROW_MAJOR, false};

__aicore__ inline void gdn_coef_inverse_tiles(const AscendC::GlobalTensor<float>& inverse,
                                              const AscendC::GlobalTensor<bfloat16_t>& coefficient,
                                              AscendC::LocalTensor<float> accumulator) {
  constexpr event_t event = static_cast<event_t>(7);
  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(event);
  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(event);
  AscendC::FixpipeParamsV220 params;
  params.nSize = 16;
  params.mSize = 16;
  params.srcStride = 32;
  params.dstStride = 64;
  params.ndNum = 2;
  // V220 NZ2ND source batch stride is in 16x16 fractals: 3*256=768.
  params.srcNdStride = 3;
  params.dstNdStride = 32 * 64 + 32;
  params.quantPre = QuantMode_t::NoQuant;
  AscendC::Fixpipe<float, float, GDN_INVERSE_ND>(inverse[16 * 64], accumulator, params);
  params.quantPre = QuantMode_t::F322BF16;
  AscendC::Fixpipe<bfloat16_t, float, GDN_INVERSE_ND>(coefficient[16 * 64], accumulator, params);
  AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(event);
  AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(event);
  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(event);
  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(event);
}

__aicore__ inline void gdn_coef_coef_to_l1(AscendC::LocalTensor<bfloat16_t> destination,
                                           AscendC::LocalTensor<float> accumulator) {
  constexpr event_t event = static_cast<event_t>(7);
  AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(event);
  AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(event);
  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(event);
  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(event);
  AscendC::FixpipeParamsV220 params;
  params.nSize = 32;
  params.mSize = 32;
  params.srcStride = 32;
  params.dstStride = 64;
  params.quantPre = QuantMode_t::F322BF16;
  params.ndNum = 1;
  // NZ indexing: a row offset of 32 is 32 * C0(16) elements.
  AscendC::Fixpipe<bfloat16_t, float, GDN_COEF_NZ>(destination[32 * 16], accumulator, params);
  AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(event);
  AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(event);
  AscendC::SetFlag<AscendC::HardEvent::FIX_M>(event);
  AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(event);
}
