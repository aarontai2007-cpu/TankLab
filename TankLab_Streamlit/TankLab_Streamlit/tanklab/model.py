"""Mass and energy balances for a rigid tank (transient control volume) and the solver.

Governing equations (rigid tank, no shaft work, negligible KE/PE):
    dm/dt = mdot_in - mdot_out
    dU/dt = mdot_in*h_in - mdot_out*h + Qdot,     Qdot = hA*(T_amb - T)
    P = m*R*T/V,  U = m*cv*T,  h = cp*T

State vector y (7 entries):
    y[0] m     tank mass [kg]
    y[1] U     tank internal energy [J]
    y[2] Min   cumulative mass in [kg]          (bookkeeping)
    y[3] Mout  cumulative mass out [kg]         (bookkeeping)
    y[4] Q     cumulative heat into tank [J]    (bookkeeping)
    y[5] Hin   cumulative enthalpy in [J]       (bookkeeping)
    y[6] Hout  cumulative enthalpy out [J]      (bookkeeping)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import List, Optional

import numpy as np
from scipy.integrate import solve_ivp

from .properties import Gas, gas_properties
from .valve import orifice_flow

P_ATM = 101325.0   # [Pa]


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
@dataclass
class Fault:
    """A step change applied at time `time` [s].

    kind = 'valve_close'  -> valve opening set to `value` (usually 0)
           'cooling_loss' -> hA set to `value` (usually 0)
           'supply_step'  -> supply pressure set to `value` [Pa]
    """
    kind: str
    time: float
    value: float = 0.0


@dataclass
class Params:
    mode: str = "fill"                 # 'fill' (supply line -> tank) or 'empty' (tank -> atmosphere)
    gas: Gas = field(default_factory=lambda: gas_properties("air"))
    V: float = 0.05                    # tank volume [m^3] (50 L)
    hA: float = 5.0                    # heat-transfer coefficient x area [W/K] (0 = insulated)
    T_amb: float = 298.15              # ambient temperature [K]
    P_atm: float = P_ATM               # atmospheric pressure [Pa]
    P_line: float = 20e5               # supply line pressure [Pa]
    T_line: float = 298.15             # supply line temperature [K]
    Cd: float = 0.8                    # valve discharge coefficient [-]
    A_valve: float = 2e-6              # full-open valve area [m^2]
    opening: float = 1.0               # valve opening, 0..1
    P0: Optional[float] = None         # initial tank pressure [Pa] (None -> mode default)
    T0: float = 298.15                 # initial tank temperature [K]
    t_end: float = 300.0               # max simulated time [s]
    P_target: Optional[float] = None   # stop at this pressure [Pa] (None = no target)
    P_max: float = 25e5                # pressure limit [Pa]
    T_max: float = 400.0               # high temperature limit [K]
    T_min: float = 200.0               # low temperature limit [K]
    stop_at_limits: bool = True        # stop the run when a limit is reached
    hold_after_target: bool = False    # close valve at target and keep simulating
    faults: List[Fault] = field(default_factory=list)
    rtol: float = 1e-8
    atol: float = 1e-10

    def __post_init__(self):
        if self.P0 is None:
            self.P0 = self.P_atm if self.mode == "fill" else 20e5


def default_params(mode: str = "fill", **overrides) -> Params:
    """Baseline operating conditions; any field can be overridden by keyword."""
    return Params(mode=mode, **overrides)


# ----------------------------------------------------------------------------
# Right-hand side of the ODE system
# ----------------------------------------------------------------------------
def tank_state(y, p: Params):
    """Temperature [K] and pressure [Pa] from the state (m, U)."""
    m, U = y[0], y[1]
    T = U / (m * p.gas.cv)
    P = m * p.gas.R * T / p.V
    return T, P


def flows(y, p: Params):
    """Mass flow in/out [kg/s], inlet enthalpy [J/kg] and heat rate into tank [W]."""
    gas = p.gas
    T, P = tank_state(y, p)
    cd_area = p.Cd * p.A_valve * p.opening
    mdot_in = mdot_out = h_in = 0.0
    if p.mode == "fill":
        mdot_in = orifice_flow(cd_area, p.P_line, p.T_line, P, gas)
        h_in = gas.cp * p.T_line
    else:
        mdot_out = orifice_flow(cd_area, P, T, p.P_atm, gas)
    q_dot = p.hA * (p.T_amb - T)
    return mdot_in, mdot_out, h_in, q_dot


def tank_ode(t, y, p: Params):
    """dy/dt for the mass and energy balances (see module docstring)."""
    T, _ = tank_state(y, p)
    mdot_in, mdot_out, h_in, q_dot = flows(y, p)
    h = p.gas.cp * T                    # gas leaves at the tank's own state
    return [
        mdot_in - mdot_out,                       # mass balance
        mdot_in * h_in - mdot_out * h + q_dot,    # energy balance
        mdot_in,
        mdot_out,
        q_dot,
        mdot_in * h_in,
        mdot_out * h,
    ]


# ----------------------------------------------------------------------------
# Events (targets and limits)
# ----------------------------------------------------------------------------
EVENT_NAMES = ["target pressure reached", "pressure limit", "temperature limit (high)",
               "temperature limit (low)", "pressure equalized"]


def _make_events(p: Params):
    def ev_target(t, y, *_):
        if p.P_target is None:
            return 1.0
        _, P = tank_state(y, p)
        return P - p.P_target if p.mode == "fill" else p.P_target - P
    ev_target.terminal, ev_target.direction = True, 1

    def ev_pmax(t, y, *_):
        return tank_state(y, p)[1] - p.P_max
    ev_pmax.terminal, ev_pmax.direction = p.stop_at_limits, 1

    def ev_tmax(t, y, *_):
        return tank_state(y, p)[0] - p.T_max
    ev_tmax.terminal, ev_tmax.direction = p.stop_at_limits, 1

    def ev_tmin(t, y, *_):
        return p.T_min - tank_state(y, p)[0]
    ev_tmin.terminal, ev_tmin.direction = p.stop_at_limits, 1

    def ev_equal(t, y, *_):
        _, P = tank_state(y, p)
        if p.mode == "fill":
            return (p.P_line - P) - 1e-3 * p.P_line
        return (P - p.P_atm) - 1e-3 * p.P_atm
    ev_equal.terminal, ev_equal.direction = True, -1

    return [ev_target, ev_pmax, ev_tmax, ev_tmin, ev_equal]


def apply_faults(p: Params, t: float) -> Params:
    """Parameters with every fault whose time <= t applied."""
    q = replace(p)
    for f in p.faults:
        if f.time <= t:
            if f.kind == "valve_close":
                q.opening = f.value
            elif f.kind == "cooling_loss":
                q.hA = f.value
            elif f.kind == "supply_step":
                q.P_line = f.value
            else:
                raise ValueError(f"Unknown fault '{f.kind}'")
    return q


# ----------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------
@dataclass
class Result:
    t: np.ndarray
    m: np.ndarray
    U: np.ndarray
    Min: np.ndarray
    Mout: np.ndarray
    Q: np.ndarray
    Hin: np.ndarray
    Hout: np.ndarray
    T: np.ndarray
    P: np.ndarray
    v: np.ndarray
    s: np.ndarray
    mdot_in: np.ndarray
    mdot_out: np.ndarray
    q_dot: np.ndarray
    mass_residual_rel: np.ndarray
    energy_residual_rel: np.ndarray
    stop_reason: str
    params: Params

    @property
    def stop_time(self) -> float:
        return float(self.t[-1])


def _integrate(p, t0, t1, y0):
    """One RK45 segment. Returns the solution and the index of the terminal
    event that stopped it (or None)."""
    events = _make_events(p)
    sol = solve_ivp(tank_ode, (t0, t1), y0, method="RK45", args=(p,),
                    rtol=p.rtol, atol=p.atol, max_step=(t1 - t0) / 50,
                    events=events)
    stopped = None
    if sol.status == 1:
        hits = [(te[0], i) for i, te in enumerate(sol.t_events)
                if len(te) and events[i].terminal]
        stopped = min(hits)[1] if hits else None
    return sol, stopped


def run_simulation(p: Params) -> Result:
    """Integrate the tank model with RK45 (scipy solve_ivp), applying faults and limits.

    The run is split into segments at each fault time, so step changes are applied
    cleanly between solver calls. With hold_after_target, the valve closes when the
    target pressure is reached and integration continues to t_end.
    """
    gas = p.gas
    m0 = p.P0 * p.V / (gas.R * p.T0)
    U0 = m0 * gas.cv * p.T0
    y0 = np.array([m0, U0, 0, 0, 0, 0, 0], dtype=float)

    f_times = sorted({f.time for f in p.faults if 0 < f.time < p.t_end})
    edges = [0.0] + f_times + [p.t_end]

    ts, ys = [np.array([0.0])], [y0[:, None]]
    stop_reason = "end time"
    for t0, t1 in zip(edges[:-1], edges[1:]):
        seg = apply_faults(p, t0)
        sol, stopped = _integrate(seg, t0, t1, y0)
        ts.append(sol.t[1:]); ys.append(sol.y[:, 1:])
        y0 = sol.y[:, -1]
        if stopped is not None:  # a terminal event fired
            stop_reason = EVENT_NAMES[stopped]
            break

    t_hold = None
    if (p.hold_after_target and stop_reason == "target pressure reached"
            and ts[-1][-1] < p.t_end):
        t_hold = float(ts[-1][-1])
        hold = apply_faults(p, t_hold)
        hold.opening, hold.P_target = 0.0, None
        sol, stopped = _integrate(hold, t_hold, p.t_end, y0)
        ts.append(sol.t[1:]); ys.append(sol.y[:, 1:])
        stop_reason = "valve closed at target, held to end time"
        if stopped is not None and 1 <= stopped <= 3:
            stop_reason = EVENT_NAMES[stopped]

    t = np.concatenate(ts)
    Y = np.concatenate(ys, axis=1)
    m, U, Min, Mout, Q, Hin, Hout = Y
    T = U / (m * gas.cv)
    P = m * gas.R * T / p.V

    # Flow and heat rates at each output time (valve shut during any hold phase)
    mdot_in = np.zeros_like(t); mdot_out = np.zeros_like(t); q_dot = np.zeros_like(t)
    for j in range(len(t)):
        pk = apply_faults(p, t[j])
        if t_hold is not None and t[j] > t_hold:
            pk.opening = 0.0
        mdot_in[j], mdot_out[j], _, q_dot[j] = flows(Y[:, j], pk)

    # Conservation residuals (should be ~0)
    mass_res = (m - m0) - (Min - Mout)
    energy_res = (U - U0) - (Hin - Hout + Q)
    mass_scale = max(m0, Min.max(), Mout.max())
    energy_scale = max(U0, np.abs(Hin).max(), np.abs(Hout).max(), np.abs(Q).max())

    return Result(
        t=t, m=m, U=U, Min=Min, Mout=Mout, Q=Q, Hin=Hin, Hout=Hout, T=T, P=P,
        v=p.V / m,
        s=gas.cp * np.log(T / p.T0) - gas.R * np.log(P / p.P0),
        mdot_in=mdot_in, mdot_out=mdot_out, q_dot=q_dot,
        mass_residual_rel=mass_res / mass_scale,
        energy_residual_rel=energy_res / energy_scale,
        stop_reason=stop_reason, params=p,
    )
