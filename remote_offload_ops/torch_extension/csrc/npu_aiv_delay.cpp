#include <tuple>

#include "ops_common.h"

namespace custom {
void AivDelayNpu(at::Tensor ticket, int64_t delayUs)
{
    TORCH_CHECK(ticket.scalar_type() == at::kLong && ticket.is_contiguous(),
        "AIV delay ticket must be contiguous int64.");
    auto keepalive = std::make_tuple(ticket);
    EXEC_NPU_CMD_ORDERED(
        aclnnA5AivDelay, keepalive, ticket, delayUs, ticket);
}

void AivDelayMeta(at::Tensor, int64_t) {}
}  // namespace custom

TORCH_LIBRARY_FRAGMENT(custom, m)
{
    m.def("aiv_delay(Tensor(a!) ordering_ticket, int delay_us) -> ()");
}

TORCH_LIBRARY_IMPL(custom, PrivateUse1, m)
{
    m.impl("aiv_delay", &custom::AivDelayNpu);
}

TORCH_LIBRARY_IMPL(custom, Meta, m)
{
    m.impl("aiv_delay", &custom::AivDelayMeta);
}
