// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

namespace glm5next_meta {

constexpr int kMaxSlotMappingGroups = 8;

struct SlotMappingGroup {
    uint64_t block_table;
    uint64_t slot_mapping;
    uint64_t table_shape;   // high 32 bits: column count, low 32 bits: row stride
    uint64_t block_config;  // bit 32: circular, low 32 bits: block size
};

}  // namespace glm5next_meta

// Keep the scalar parameter order in the BiSheng entry point and host array identical.
#define GLM5NEXT_SLOT_MAPPING_GROUPS(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7)
