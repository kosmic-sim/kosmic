from __future__ import annotations

from ..ir.laws import StdlibFixedFlrwBackground


def fixed_flrw_background(
    mode: str = "radiation",
    a0: float = 1.0,
    h0: float = 1.0,
    t0: float = 0.0,
    time_coord: str = "COSMIC",
    name: str = "FixedFlrw",
) -> StdlibFixedFlrwBackground:
    """Analytic FLRW background backed by kosmic::stdlib::background::FixedFlrwBackground."""
    return StdlibFixedFlrwBackground(mode=mode, a0=a0, h0=h0, t0=t0, time_coord=time_coord.upper(), name=name)


U1_VALUE_TYPE = ("kosmic::stdlib::math::U1", "Kosmic/Stdlib/Math/LieGroup.h", "Kosmic::Stdlib::Math")
SU2_VALUE_TYPE = ("kosmic::stdlib::math::SU2", "Kosmic/Stdlib/Math/LieGroup.h", "Kosmic::Stdlib::Math")
SYM_TENSOR3_VALUE_TYPE = ("kosmic::stdlib::gw::SymTensor3", "Kosmic/Stdlib/Gw/PassiveGwStrategy.h", "Kosmic::Stdlib::Gw")
METRIC_TENSOR3_VALUE_TYPE = ("kosmic::stdlib::relativity::MetricTensor3", "Kosmic/Stdlib/Relativity/Metric3Plus1Diagnostics.h", "Kosmic::Stdlib::Relativity")
