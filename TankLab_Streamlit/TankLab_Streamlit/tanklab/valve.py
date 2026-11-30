"""Compressible ideal-gas flow through a valve orifice."""
import math

from .properties import Gas


def orifice_flow(cd_area: float, p_up: float, t_up: float, p_down: float, gas: Gas) -> float:
    """Mass flow rate [kg/s] through an orifice, choked or unchoked.

    mdot = Cd*A * P_up / sqrt(R*T_up) * psi(r),   r = P_down / P_up

    Choked   (r <= r*):  psi = sqrt(k) * (2/(k+1))^((k+1)/(2(k-1)))
    Unchoked (r >  r*):  psi = sqrt( 2k/(k-1) * (r^(2/k) - r^((k+1)/k)) )
    with the critical ratio r* = (2/(k+1))^(k/(k-1))  (~0.528 for air).

    Returns 0 when the valve is closed or there is no forward pressure difference.
    """
    if cd_area <= 0 or p_up <= p_down:
        return 0.0
    k = gas.k
    r = p_down / p_up
    r_crit = (2 / (k + 1)) ** (k / (k - 1))
    if r <= r_crit:
        psi = math.sqrt(k) * (2 / (k + 1)) ** ((k + 1) / (2 * (k - 1)))
    else:
        psi = math.sqrt(2 * k / (k - 1) * (r ** (2 / k) - r ** ((k + 1) / k)))
    return cd_area * p_up / math.sqrt(gas.R * t_up) * psi
