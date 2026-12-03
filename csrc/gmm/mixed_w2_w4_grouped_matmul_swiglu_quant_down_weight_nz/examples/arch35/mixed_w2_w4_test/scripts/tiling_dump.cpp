/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License for details. Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTY OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * SEE THE LICENSE FOR THE SPECIFIC LANGUAGE GOVERNING PERMISSIONS AND LIMITATIONS UNDER THE LICENSE.
 */

// T13 辅助工具：把单个 tiling builder 的输出按 uint64 原始字转储为文本，
// 供基线与 HEAD 之间做逐字节对比。仅依赖标准 C++，无需 CANN 环境。
//
// 每个 builder 编译一次（BUILDER_HEADER 指向组件头文件，以 -I 指定的仓库根解析）：
//   g++ -std=c++17 -O1 -I <op_root> \
//       -DBUILDER_HEADER='"op_kernel/arch35/components/gate_w2/gate_w2_tiling_builder.h"' \
//       -o tiling_dump_gate_w2 tiling_dump.cpp
//
// 用法： ./tiling_dump_<builder> <K> <N 或 D>
// 输出： 每个结构体字一行 "<下标>=<值>"；构造失败时输出 "THROW <message>"。

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#ifndef BUILDER_HEADER
#error "compile with -DBUILDER_HEADER=\"<op_root-relative builder header>\""
#endif
#include BUILDER_HEADER

// 序列化说明：MixedW2W4TilingData 是全 uint64_t 的可平凡复制结构体（无 padding），
// 各 builder 内的 static_assert 已保证 sizeof 是 8 的倍数。这里用 memcpy 而非
// 指针重解释，避免对齐/严格别名问题；输出内容不含未初始化字节。
int main(int argc, char **argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <K> <N>\n", argv[0]);
        return 2;
    }
    const uint64_t k = std::strtoull(argv[1], nullptr, 0);
    const uint64_t n = std::strtoull(argv[2], nullptr, 0);
    try {
        static_assert(std::is_trivially_copyable<MixedW2W4TilingData>::value,
                      "tiling struct must be trivially copyable");
        constexpr size_t kWordCount = sizeof(MixedW2W4TilingData) / sizeof(uint64_t);
        static_assert(kWordCount * sizeof(uint64_t) == sizeof(MixedW2W4TilingData),
                      "tiling struct must be uint64 words");
        const MixedW2W4TilingData tiling = BuildTiling(k, n);
        uint64_t words[kWordCount] = {};
        std::memcpy(words, &tiling, sizeof(tiling));
        for (size_t i = 0; i < kWordCount; ++i) {
            std::printf("%zu=%llu\n", i, static_cast<unsigned long long>(words[i]));
        }
    } catch (const std::exception &error) {
        std::printf("THROW %s\n", error.what());
    }
    return 0;
}
