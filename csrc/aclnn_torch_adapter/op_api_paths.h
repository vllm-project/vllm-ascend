// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace vllm_ascend::op_api {

// Internal linkage keeps dladdr relative to the importing DSO, even when
// multiple extensions include this header.
static inline std::string packaged_vendor_path()
{
    static int module_anchor = 0;
    Dl_info info{};
    char module[PATH_MAX];
    if (!dladdr(&module_anchor, &info) || !info.dli_fname || !realpath(info.dli_fname, module)) {
        return {};
    }
    std::string path(module);
    path = path.substr(0, path.rfind('/')) + "/_cann_ops_custom/vendors/custom_transformer";
    return realpath(path.c_str(), module) ? module : std::string();
}

inline std::vector<std::string> default_vendor_paths()
{
    const char *opp = std::getenv("ASCEND_OPP_PATH");
    if (!opp || !*opp) {
        return {};
    }
    const std::string base = std::string(opp) + "/vendors/";
    std::ifstream config(base + "config.ini");
    std::vector<std::string> paths;
    std::string line;
    while (std::getline(config, line)) {
        const std::string prefix = "load_priority=";
        if (line.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        std::istringstream names(line.substr(prefix.size()));
        std::string name;
        while (std::getline(names, name, ',')) {
            name.erase(0, name.find_first_not_of(" \t"));
            name.erase(name.find_last_not_of(" \t\r") + 1);
            char vendor[PATH_MAX];
            struct stat st{};
            if (!name.empty() && name != "." && name != ".." && name.find_first_of("/:") == std::string::npos &&
                realpath((base + name).c_str(), vendor) && stat(vendor, &st) == 0 && S_ISDIR(st.st_mode) &&
                std::find(paths.begin(), paths.end(), vendor) == paths.end()) {
                paths.emplace_back(vendor);
            }
        }
        break;
    }
    return paths;
}

}  // namespace vllm_ascend::op_api
