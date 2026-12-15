#pragma once
#include <string>

namespace copy_sfa_hisparse {
// 910C is also exposed as 910_93; some CANN releases use the arch22
// binary-sharing name 910B. This does not claim separate A2 validation.
inline int Architecture(const char* name) {
    const std::string soc = name ? name : "";
    if (soc.find("Ascend950") == 0) return 310;
    if (soc.find("Ascend910_93") == 0 || soc.find("Ascend910C") == 0 ||
        soc.find("Ascend910B") == 0) return 220;
    return 0;
}
} // namespace copy_sfa_hisparse
