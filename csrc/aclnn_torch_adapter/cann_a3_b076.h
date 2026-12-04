// SPDX-License-Identifier: Apache-2.0
#ifndef VLLM_ASCEND_CANN_A3_B076_H
#define VLLM_ASCEND_CANN_A3_B076_H

#include <acl/acl_base_rt.h>
#include <algorithm>
#include <initializer_list>
#include <string_view>

#include "op_api_common.h"

namespace vllm_ascend {

inline bool CannManifestContains(const std::string &path, std::initializer_list<std::string_view> fields)
{
    std::ifstream manifest(path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(manifest, line)) {
        lines.push_back(line);
    }
    return std::all_of(fields.begin(), fields.end(), [&](const auto &field) {
        return std::find(lines.begin(), lines.end(), std::string(field)) != lines.end();
    });
}

inline const std::string &CannA3B076ArchPath()
{
    static const auto arch_path = []() -> std::string {
        const char *home = std::getenv("ASCEND_HOME_PATH");
        if (home == nullptr || *home == '\0') {
            return {};
        }
        const auto path = real_path(std::string(home) + "/aarch64-linux");
        if (path.empty() ||
            !CannManifestContains(path + "/ascend_toolkit_install.info",
                {"package_name=Ascend-cann-toolkit", "version=9.3.0.P257"}) ||
            !CannManifestContains(path + "/ascend_ops_install.info",
                {"package_name=Ascend-cann-A3-ops", "version=9.3.0", "innerversion=V100R001C13B076"})) {
            return {};
        }
        return path;
    }();
    return arch_path;
}

inline bool IsCannA3B076()
{
    const char *soc = aclrtGetSocName();
    return soc != nullptr && std::string_view(soc).rfind("Ascend910_93", 0) == 0 && !CannA3B076ArchPath().empty();
}

inline void *OpenCannA3B076Library(const char *library)
{
    const auto &arch_path = CannA3B076ArchPath();
    if (arch_path.empty()) {
        return nullptr;
    }
    const auto path = real_path(arch_path + "/lib64/" + library);
    return path.empty() ? nullptr : dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
}

}  // namespace vllm_ascend

#endif
