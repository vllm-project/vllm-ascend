// SPDX-License-Identifier: Apache-2.0
/**
 * @file benchmark_device.cpp
 * @brief 在独立测试进程中初始化 ACL，申请连续 HBM 并提供整块校验所需的读写操作。
 */
#include "benchmark_device.h"

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace sdma {
namespace {
void Check(aclError rc, const char* operation)
{
    if (rc != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed, ACL error " + std::to_string(rc));
    }
}

void CheckCleanup(aclError rc, const char* operation) noexcept
{
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "%s failed during cleanup, ACL error %d\n", operation, rc);
    }
}
}  // namespace

// 各步骤成功后再记录状态，确保构造中途失败时也能逆序回收。
struct BenchmarkDevice::Allocation {
    bool initialized = false;
    int32_t device = -1;
    void* hbm = nullptr;
    size_t bytes = 0;

    ~Allocation()
    {
        if (hbm) {
            CheckCleanup(aclrtFree(hbm), "aclrtFree");
        }
        if (device >= 0) {
            CheckCleanup(aclrtResetDevice(device), "aclrtResetDevice");
        }
        if (initialized) {
            CheckCleanup(aclFinalize(), "aclFinalize");
        }
    }
};

BenchmarkDevice::BenchmarkDevice(int32_t device, const ThreadPlacement& placement,
                                 size_t stagingBytes, size_t completionBytes)
    : allocation_(std::make_shared<Allocation>()), stagingBytes_(stagingBytes)
{
    if (device < 0 || !stagingBytes || completionBytes > std::numeric_limits<size_t>::max() - stagingBytes) {
        throw std::invalid_argument("invalid benchmark device or allocation size");
    }
    auto& memory = *allocation_;
    placement.BindForAcl();
    Check(aclInit(nullptr), "aclInit");
    memory.initialized = true;
    Check(aclrtSetDevice(device), "aclrtSetDevice");
    memory.device = device;
    placement.BindForSubmission();
    memory.bytes = stagingBytes + completionBytes;
    Check(aclrtMalloc(&memory.hbm, memory.bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
}

DeviceTargets BenchmarkDevice::Targets() const
{
    auto* staging = static_cast<uint8_t*>(allocation_->hbm);
    const size_t tail = allocation_->bytes - stagingBytes_;
    return {{staging, stagingBytes_}, {tail ? staging + stagingBytes_ : nullptr, tail}, allocation_};
}

void BenchmarkDevice::Fill(uint8_t value) const
{
    Check(aclrtMemset(allocation_->hbm, allocation_->bytes, value, allocation_->bytes), "aclrtMemset");
}

void BenchmarkDevice::ReadBack(void* destination, size_t capacity) const
{
    if (!destination || capacity < allocation_->bytes) {
        throw std::invalid_argument("benchmark readback buffer too small");
    }
    Check(aclrtMemcpy(destination, capacity, allocation_->hbm, allocation_->bytes, ACL_MEMCPY_DEVICE_TO_HOST),
          "aclrtMemcpy D2H");
}
}  // namespace sdma
