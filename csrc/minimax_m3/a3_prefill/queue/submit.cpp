#include <array>
#include <algorithm>
#include "torch_npu/csrc/framework/OpCommand.h"

using P = uint8_t*;
using G = void (*)(void*, P*, unsigned, unsigned, unsigned);
using M = void (*)(void*, P, P, P, P, P, P, P, P, P, P, P, unsigned, unsigned);

extern "C" void submit_g(G fn, void* stream, P* src, unsigned batch, unsigned width, unsigned consistent)
{
    std::array<P, 15> p;
    std::copy_n(src, p.size(), p.begin());
    at_npu::native::OpCommand::RunOpApi("M31SparseAttention", [=]() mutable {
        fn(stream, p.data(), batch, width, consistent);
        return 0;
    });
}
extern "C" void submit_m(M fn, void* stream, P* src, unsigned chunks)
{
    std::array<P, 11> p;
    std::copy_n(src, p.size(), p.begin());
    at_npu::native::OpCommand::RunOpApi("M31IndexScore", [=]() {
        fn(stream, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], 0, chunks);
        return 0;
    });
}

using F = void (*)(void*, P*);
using I = void (*)(void*, P, P);

extern "C" void submit_f(F fn, void* stream, P* src)
{
    std::array<P, 19> p;
    std::copy_n(src, p.size(), p.begin());
    at_npu::native::OpCommand::RunOpApi("M31MegaMoe", [=]() mutable {
        fn(stream, p.data());
        return 0;
    });
}
extern "C" void submit_i(I fn, void* stream, P* src)
{
    auto ctx = src[0], dst = src[1];
    at_npu::native::OpCommand::RunOpApi("M31MegaMoeContext", [=]() {
        fn(stream, ctx, dst);
        return 0;
    });
}
