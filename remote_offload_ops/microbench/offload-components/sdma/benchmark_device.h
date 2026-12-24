// SPDX-License-Identifier: Apache-2.0
/**
 * @file benchmark_device.h
 * @brief 为独立基准管理进程级 ACL 环境、测试 HBM 和计时区间外的填充与回读。
 *
 * 测试用一块 HBM 模拟两个独立的设备区。传输对象持有同一分配的引用，
 * 只有在传输排空且基准不再使用后，才释放 HBM 并结束独立进程的 ACL 环境。
 */
#pragma once

#include "../../../host_offload/sdma_placement.h"
#include "../../../host_offload/sdma_transport.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace sdma {
class BenchmarkDevice {
public:
    BenchmarkDevice(int32_t device, const ThreadPlacement& placement, size_t stagingBytes, size_t completionBytes = 0);
    [[nodiscard]] DeviceTargets Targets() const;

    /// 仅在首次提交前填充，所有尾事件完成后才能回读。
    void Fill(uint8_t value) const;
    void ReadBack(void* destination, size_t capacity) const;

private:
    struct Allocation;
    std::shared_ptr<Allocation> allocation_;
    const size_t stagingBytes_;
};
}  // namespace sdma
