// SPDX-License-Identifier: Apache-2.0
/**
 * @file sdma_placement.h
 * @brief 分开设置 ACL 初始化和 H2D 提交时的线程亲和性，减少回收线程抢占提交线程的机会。
 */
#pragma once

#include "cpu_placement.h"

namespace sdma {
/// 只调整当前专用线程。两个 CPU 可以是同一物理核上的不同硬件线程。
struct ThreadPlacement {
    int runtimeCpu = -1;
    int submitCpu = -1;

    /// Gather 的主线程与 Helper 已按物理核配对，两种角色都要避开这些物理核。
    void Validate(const std::vector<uint32_t>& workers) const
    {
        if (runtimeCpu == -1 && submitCpu == -1) return;
        if (runtimeCpu < 0 || submitCpu < 0 || runtimeCpu == submitCpu) {
            throw std::invalid_argument("runtime and submission require two distinct logical CPUs");
        }
        for (int cpu : {runtimeCpu, submitCpu}) {
            auto placement = workers;
            placement.push_back(static_cast<uint32_t>(cpu));
            remote_du::CheckCpuList(placement);
        }
    }

    /// 首次初始化 ACL 和设备前调用，使此时创建的后台线程继承初始化线程的亲和性。
    void BindForAcl() const
    {
        if (runtimeCpu >= 0) remote_du::BindAndReport("sdma_runtime", 0, runtimeCpu);
    }

    /// 设备初始化完成后调用一次。只迁移提交线程，不修改已创建的运行时线程。
    void BindForSubmission() const
    {
        if (submitCpu >= 0) remote_du::BindAndReport("sdma_submit", 0, submitCpu);
    }
};
}  // namespace sdma
