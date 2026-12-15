from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TheorySpec:
    name: str
    kind: str
    dimension: int
    metric_signature: str
    sectors: dict[str, list[str]]
    parameters: dict[str, float]
    units: str = "natural (hbar=c=1, Heaviside-Lorentz)"
    conventions: dict[str, str] = field(default_factory=lambda: {"metric": "(-,+,+,+)", "units": "natural"})

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "dimension": self.dimension,
            "metric_signature": self.metric_signature,
            "sectors": self.sectors,
            "parameters": dict(self.parameters),
            "units": self.units,
            "conventions": dict(self.conventions),
        }


def ScalarFieldTheory(
    *,
    mass: float = 0.5,
    lam: float = 0.25,
    init_amplitude: float = 0.2,
    name: str = "quartic_klein_gordon_3d",
) -> TheorySpec:
    return TheorySpec(
        name=name,
        kind="scalar_3d",
        dimension=3,
        metric_signature="MOSTLY_PLUS",
        sectors={"scalar": ["phi", "pi"], "gw": ["gw_u", "gw_pi"]},
        parameters={"mass": float(mass), "lam": float(lam), "init_amplitude": float(init_amplitude)},
    )


def AbelianHiggsTheory(
    *,
    g: float = 0.8,
    lam: float = 1.0,
    vev: float = 1.0,
    damping: float = 0.05,
    name: str = "abelian_higgs_3d",
) -> TheorySpec:
    return TheorySpec(
        name=name,
        kind="abelian_higgs_3d",
        dimension=3,
        metric_signature="MOSTLY_PLUS",
        sectors={
            "higgs": ["phi_re", "phi_im", "pi_re", "pi_im", "phi_mag"],
            "gauge": ["ax", "ay", "az", "ex", "ey", "ez"],
            "gw": ["gw_u", "gw_pi"],
        },
        parameters={"g": float(g), "lam": float(lam), "vev": float(vev), "damping": float(damping)},
    )
