#ifndef VLLM_QLIH_ARCH22_WORKSPACE_H
#define VLLM_QLIH_ARCH22_WORKSPACE_H

#include <cstdint>

// 本头同时被 host 侧 (tiling.cpp) 包含以共享 S2_BASE_SIZE 等布局常量——
// s2 chunk 粒度必须 kernel/host 单一来源, 双份定义曾靠注释同步(易漂移)。
// host 编译单元无 __aicore__ 宏, 置空使下方函数可解析; 设备侧已由
// kernel_operator.h 先行定义, 不受影响。
#ifndef __aicore__
#define __aicore__
#endif

namespace MtpC8Workspace {
// s2 chunk 粒度。2026-09-07 起对齐 lightning_indexer_quant(2048): 打分段
// chunk 数 ÷4, 摊薄逐 chunk 的跨核握手/ProcessVec prolog/kScale gather 固定
// 开销(aiv_scalar 2.50 vs F 0.65us/chunk 的主项)。512 是 bf16 血统 per-head
// mm1Res ×H 的 workspace 遗产, C8 头归约进 cube 后约束已不存在。
// 关联: kernel.h S2_BASE_SIZE / tiling.cpp workspace 公式均引此处。
constexpr uint64_t S2_BASE_SIZE = 2048U;
constexpr uint64_t S1_BASE_SIZE = 4U;
constexpr uint64_t DOUBLE_BUFFER = 2U;
constexpr uint64_t LD_HEAD_TAIL = 2U;
constexpr uint64_t VALUE_AND_INDEX = 2U;
constexpr uint64_t TOPK = 2048U;
constexpr uint64_t LD_PARAM_NUM = 16U;
constexpr uint64_t HIT_MAP_WORDS = 8192U;
constexpr uint64_t ROUTE_COUNT_STRIDE = 8U;
constexpr uint64_t METADATA_FIELDS = 4U;
constexpr uint32_t OFFLOAD_BITMAP_ALIGN_WORDS = 8U;
constexpr uint32_t OFFLOAD_BITMAP_WINDOW_WORDS = S2_BASE_SIZE / 32U;

__aicore__ inline uint64_t OffloadBitmapStride(uint64_t tokenCapacity, uint32_t kvBlockSize)
{
    // One 32-byte DMA block encodes 256 logical KV blocks.
    const uint64_t bitsPerDma = OFFLOAD_BITMAP_ALIGN_WORDS * 32U;
    const uint64_t tokensPerDma = bitsPerDma * kvBlockSize;
    return (tokenCapacity + tokensPerDma - 1U) / tokensPerDma * OFFLOAD_BITMAP_ALIGN_WORDS;
}

__aicore__ inline uint64_t WeightBufferElements(uint64_t headNum)
{
    constexpr uint64_t CUBE_BLOCK_ELEMENTS = 16U;
    return S1_BASE_SIZE * headNum * CUBE_BLOCK_ELEMENTS;
}

__aicore__ inline uint64_t WeightBufferOffset(uint32_t firstTile, uint64_t headNum)
{
    // The first tile's score-buffer parity also selects its group's weight buffer.
    return (firstTile % DOUBLE_BUFFER) * WeightBufferElements(headNum);
}

__aicore__ inline uint64_t LiWorkspaceBytes(uint64_t blockNum, uint64_t headNum)
{
    uint64_t bytes = blockNum * DOUBLE_BUFFER * S1_BASE_SIZE * S2_BASE_SIZE * sizeof(float);
    bytes += blockNum * DOUBLE_BUFFER * WeightBufferElements(headNum) * sizeof(uint16_t);
    bytes += blockNum * S1_BASE_SIZE * LD_HEAD_TAIL * VALUE_AND_INDEX * TOPK * sizeof(float);
    bytes += blockNum * S1_BASE_SIZE * LD_HEAD_TAIL * LD_PARAM_NUM * sizeof(int64_t);
    return bytes;
}

__aicore__ inline uint64_t HitMapOffset(uint64_t blockNum, uint64_t headNum)
{
    return LiWorkspaceBytes(blockNum, headNum);
}

__aicore__ inline uint64_t RouteCountOffset(uint64_t blockNum, uint64_t headNum, uint64_t batch)
{
    return HitMapOffset(blockNum, headNum) + batch * HIT_MAP_WORDS * sizeof(int32_t);
}

// Scalar loads of offload lengths can cache the last route count before
// MTE3 publishes it. Keep the two regions on separate cache lines.
__aicore__ inline uint64_t RouteCountBytes(uint64_t rows)
{
    constexpr uint64_t lineBytes = 128U;
    const uint64_t bytes = rows * ROUTE_COUNT_STRIDE * sizeof(int32_t);
    return (bytes + lineBytes - 1U) & ~(lineBytes - 1U);
}

__aicore__ inline uint64_t MetadataStride(uint64_t batch)
{
    return (batch + 7U) & ~7ULL;
}

} // namespace MtpC8Workspace

#endif
