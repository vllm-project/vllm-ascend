// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "raw_topk_protocol.h"

// 业务协议与 echo 独立；固定宽度、无指针。CPU VA / 注册地址只存在于各端 runtime。
namespace remote_du {
constexpr uint32_t kCapability = 2;
constexpr uint32_t kVersion = 3;
constexpr uint32_t kSharedVersion = 4;
constexpr uint32_t kSharedCapability = 4;
constexpr uint32_t kSelectionVersion = 5;
constexpr uint32_t kDeferredSelectionVersion = 6;
constexpr uint32_t kDeferredCapability = 64;
constexpr uint32_t kSelectionCapability = 8;
constexpr uint32_t kReservedCapability = 16;
// 单次DU触发同组全部payload；不改变Request/Response或固定8槽布局。
constexpr uint32_t kGroupGatherCapability = 128;
constexpr uint32_t kResidentBlocksCapability = 512; // 256已由WRITE bench占用。
constexpr uint32_t kFirstSharedScatterCapability = 1024;
constexpr uint32_t kInitReserved = 1;
constexpr uint32_t kInitDirectPut = 2;
constexpr uint32_t kInitGroupGather = 4;
constexpr uint32_t kInitResidentBlocks = 8;
constexpr uint32_t kInitFirstSharedScatter = 16;
constexpr uint32_t kMode = 4;
constexpr uint32_t kTokenBytes = 656;
constexpr uint32_t kPageTokens = 128;
constexpr uint32_t kMaxGroup = 16;
constexpr uint32_t kTopk = 2048;
constexpr uint32_t kQueries = 4;
constexpr uint32_t kMaxMisses = kMaxGroup * kQueries * kTopk;
constexpr uint32_t kMaxRoutes = kMaxMisses;
constexpr uint32_t kInstallBit = 0x80000000U;
constexpr uint64_t Align64(uint64_t n) { return (n + 63) & ~uint64_t(63); }
constexpr uint64_t kDescriptorsOffset = 64;
constexpr uint64_t kTopkOffset = 64 + kMaxGroup * 64;
constexpr uint64_t kOffsetsOffset = 64;
constexpr uint64_t kPlanOffsetsOffset = 64 + Align64((kMaxGroup + 1) * 4);
constexpr uint64_t kRecordsOffset = kPlanOffsetsOffset + kMaxGroup * (kQueries + 1) * 4;
struct Install { int32_t token, slot, victim_token; };
constexpr uint32_t kInstallWords = sizeof(Install)/sizeof(int32_t);
constexpr uint64_t kPayloadOffset = Align64(kRecordsOffset + kMaxMisses * sizeof(Install) + kMaxRoutes * 4ULL);
constexpr uint64_t kReplyStride = Align64(kPayloadOffset + kMaxMisses * kTokenBytes);

struct alignas(64) Init {
    uint32_t version, requests, layers, sourceCapacity;
    uint32_t slots, tailTokens, batch, reserved;
    uint64_t seed, reserved64[3];
};
struct alignas(64) Request {
    uint64_t generation;
    uint32_t payloadBytes, mode;
    uint32_t version, layer, batch, group;
    uint64_t reserved[4];
};
// v5：一份DU计划跨physical layer复用。拓扑在握手时下发，热路径不传地址。
// Request的前32B保持不变；以下32B仅在协商v5后解释，不能用于v3/v4。
enum class SelectionOperation : uint32_t { DuAndGather=1, GatherOnly=2 };
struct SelectionFields {
    uint64_t planGeneration, previousTransferGeneration;
    uint32_t selectionGroup, operation;
    uint64_t reserved;
};
struct SelectionTopology {
    uint32_t groups;
    uint32_t sourceLayers[128];
};
static_assert(sizeof(SelectionFields)==32 && sizeof(SelectionTopology)==516);
struct alignas(64) Descriptor {
    uint64_t requestHandle, appliedGeneration, kvVersion;
    uint32_t committedTokens, tailBegin;
    uint32_t queryLengths[4];
    uint32_t validTopk[4];
};
// v4 删除 tail/accepted/query length；row 仅在本连接内有效，handle/version 来自 BIND。
struct alignas(32) DescriptorV4 {
    uint64_t requestHandle, appliedGeneration, kvVersion;
    uint32_t row, reserved;
};
// v6仅将reserved解释为D_select；D_remote仍来自本步冻结的BIND，TopK offset不变。
struct alignas(32) BindSpec {
    uint64_t requestHandle, kvVersion;
    uint32_t boundTokens, reserved;
    uint64_t reserved64;
};
static_assert(sizeof(DescriptorV4)==32 && sizeof(BindSpec)==32);
// 保留共享模式建链TCP，不进入AIV数据面；REFRESH/DRAIN要求静止点，STEP_BEGIN不要求。
constexpr uint32_t kSessionControlMagic=0x44554334;
enum class ControlOp : uint32_t { Refresh=1,Drain=2,StepBegin=3,PutSources=4,ProducerRows=5,ResidentBlocks=6 };
struct SessionControlHeader {
    uint32_t magic, op, rows, layers, bytes, status;
    uint64_t store;
};
static_assert(sizeof(SessionControlHeader)==32);
// 单向Host通知，无ACK、不访问设备Tensor。epoch=0/groups=0仅用于建链后首次休眠。
// 正常通知在模型提交后发送，finalGeneration按network group而不是context编号。
struct StepBegin {
    uint64_t epoch;
    uint32_t groups,reserved;
    uint64_t finalGeneration[2];
};
static_assert(sizeof(StepBegin)==32);
// 首版保留原注册 TopK offset，描述符区剩余512B为padding，不改变QLI直写地址。
struct alignas(64) Response {
    uint64_t generation;
    uint32_t status, missCount;
    uint64_t duNs, gatherNs;
    uint32_t version, routeCount, routesOffset, metadataBytes;
    uint64_t reserved[2];
};
// resident-blocks沿用records/payload一一对应；missCount为实际IO条数（含原位重传hit）。
// reserved[0]为真实union miss数，reserved[1]为本能力标记；routes为slot而非ordinal。
// token==victim_token的记录表示hit原位重传；其mirror映射不变。
enum Status : uint32_t { OK, BAD_REQUEST, BAD_STATE, NO_VICTIM, BAD_PAGE };
static_assert(sizeof(Init) == 64 && sizeof(Request) == 64 && sizeof(Descriptor) == 64);
static_assert(sizeof(Response) == 64 && sizeof(Install) == 12);
static_assert(kTopkOffset + kMaxGroup * kQueries * kTopk * 4ULL < kRawUbCommandCommitOffset);

// 初版功能 fixture：layer-first，page 128 token；低成本生成合法有限 C8 数值。
// FP8 CKV、BF16 KPE、4 个 FP32 scale，与 request/layer/token/dim 均相关。
inline void FillToken(uint8_t* out, uint32_t request, uint32_t layer, uint32_t token, uint64_t seed)
{
    const uint32_t salt = uint32_t(seed) + request * 17 + layer * 31 + token * 13;
    for (uint32_t d = 0; d < 512; ++d) out[d] = uint8_t(0x20 + ((salt + d) & 31));
    for (uint32_t d = 0; d < 64; ++d) {
        const uint16_t x = uint16_t(0x3e00 + ((salt + d) & 127));
        out[512 + d*2] = uint8_t(x); out[513 + d*2] = uint8_t(x >> 8);
    }
    for (uint32_t d = 0; d < 4; ++d) {
        out[640+d*4] = out[641+d*4] = 0;
        out[642+d*4] = 0x80; out[643+d*4] = 0x3f;
    }
}
} // namespace remote_du
