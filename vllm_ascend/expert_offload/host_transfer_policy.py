"""Integer cost units for native CPU MoE admission."""

from fractions import Fraction
from math import lcm


def planner_cost_units(config, costs):
    """Scale first-route, extra-route, copy and fixed NPU costs to exact integers."""
    cpu = Fraction(costs.first_route_ns, 1000)
    extra = Fraction(costs.extra_route_ns, 1000)
    copy = Fraction(costs.copy_expert_ns, 1000)
    fixed = Fraction(str(getattr(config, "balance_npu_fixed_us", 0.0)))
    scale = lcm(cpu.denominator, extra.denominator, copy.denominator, fixed.denominator)
    return int(cpu * scale), int(extra * scale), int(copy * scale), int(fixed * scale)
