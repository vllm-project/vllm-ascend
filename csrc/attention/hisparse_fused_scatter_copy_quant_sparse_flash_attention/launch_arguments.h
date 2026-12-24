#pragma once
#include <cstring>
#include "api.h"
#include "arguments.h"

// Host descriptor decoding for the fused A5 launcher.
// No tensor contents are read on the host.
namespace copy_sfa_hisparse {
template<class T> static inline void SetPointer(T& target, void* source) {
    static_assert(sizeof(target) == sizeof(source), "device pointer ABI");
    std::memcpy(&target, &source, sizeof(target));
}
static inline LaunchParameters LaunchArguments(const CopySfaPipelineTensor* t, int32_t residentNull, float scale) {
    LaunchParameters a{};
    SetPointer(a.query, t[0].data); SetPointer(a.hbm, t[1].data); SetPointer(a.dram, t[2].data);
    SetPointer(a.sourceTable, t[3].data); SetPointer(a.residentTable, t[4].data); SetPointer(a.hotTable, t[5].data);
    SetPointer(a.queryEnds, t[6].data); SetPointer(a.kvLengths, t[7].data); SetPointer(a.firstFill, t[8].data);
    SetPointer(a.sources, t[9].data); SetPointer(a.slots, t[10].data); SetPointer(a.queryMisses, t[11].data);
    SetPointer(a.copySources, t[12].data); SetPointer(a.copyDestinations, t[13].data); SetPointer(a.copyCounts, t[14].data);
    SetPointer(a.output, t[15].data); SetPointer(a.physicalRows, t[16].data);
    a.capacityQueries = t[0].shape[0]; a.capacityBatch = t[6].shape[0];
    a.hbmBlocks = t[1].shape[0]; a.dramBlocks = t[2].shape[0];
    a.hbmPageStride = t[1].stride[0]; a.dramPageStride = t[2].stride[0];
    a.page = t[1].shape[1]; a.pageShift = 0;
    for (int p = a.page; p > 1; p >>= 1) ++a.pageShift;
    a.sourceWidth = t[3].shape[1]; a.sourceStride = t[3].stride[0];
    a.residentWidth = t[4].shape[1]; a.residentStride = t[4].stride[0];
    a.hotWidth = t[5].shape[1]; a.hotStride = t[5].stride[0];
    a.residentNull = residentNull; a.scale = scale;
    return a;
}
}
