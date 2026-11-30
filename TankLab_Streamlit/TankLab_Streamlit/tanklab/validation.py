"""Conservation and analytical checks for a finished run."""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .model import Result


@dataclass
class Validation:
    max_mass_residual: float
    max_energy_residual: float
    analytical: bool                    # True when an exact solution applies
    T2_sim: Optional[float] = None
    T2_exact: Optional[float] = None
    m2_sim: Optional[float] = None
    m2_exact: Optional[float] = None

    @property
    def T2_error_pct(self) -> Optional[float]:
        if self.T2_exact is None:
            return None
        return 100 * abs(self.T2_sim - self.T2_exact) / self.T2_exact


def validation_checks(r: Result) -> Validation:
    """Max relative residuals, plus exact comparisons when hA = 0 and no faults:

    Fill:  m2 = m1 + V (P2 - P1) / (k R T_line),  T2 = P2 V / (m2 R)
           (from m2 u2 - m1 u1 = (m2 - m1) h_line)
    Empty: T2 = T1 (P2/P1)^((k-1)/k)   (isentropic expansion of the gas left in the tank)
    """
    p, gas = r.params, r.params.gas
    v = Validation(
        max_mass_residual=float(np.max(np.abs(r.mass_residual_rel))),
        max_energy_residual=float(np.max(np.abs(r.energy_residual_rel))),
        analytical=(p.hA == 0 and not p.faults and not p.hold_after_target),
    )
    if v.analytical:
        P1, T1, m1, P2 = r.P[0], r.T[0], r.m[0], r.P[-1]
        if p.mode == "fill":
            m2 = m1 + p.V * (P2 - P1) / (gas.k * gas.R * p.T_line)
            T2 = P2 * p.V / (m2 * gas.R)
        else:
            T2 = T1 * (P2 / P1) ** ((gas.k - 1) / gas.k)
            m2 = P2 * p.V / (gas.R * T2)
        v.T2_sim, v.T2_exact = float(r.T[-1]), float(T2)
        v.m2_sim, v.m2_exact = float(r.m[-1]), float(m2)
    return v
