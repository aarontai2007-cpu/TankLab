"""Mission definitions and scoring for mission mode.

Each mission fixes the setup, unlocks only some controls, and scores the finished
run on engineering criteria (time, temperature margin, pressure accuracy).
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List

import numpy as np

from .model import Result

# Control-panel values every mission starts from (units as shown in the app)
BASE = dict(mode="Fill", gas="Air", V_L=50.0, P0_bar=1.013, T0=298.15,
            Pline_bar=20.0, Tline=298.15, opening_pct=100.0, hA=5.0,
            Ptarget_bar=15.0, Pmax_bar=25.0, Tmax=400.0, Tmin=200.0, t_end=300.0,
            fault="None", fault_time=60.0, fault_value_bar=10.0)


@dataclass
class Score:
    passed: bool
    score: int
    text: str


@dataclass
class Mission:
    name: str
    brief: str
    values: Dict
    editable: List[str]
    score: Callable[[Result], Score]
    extra: Dict = field(default_factory=dict)   # model settings not on the panel


def _timed_temp_score(r: Result, t_limit: float, T_limit: float, kind: str) -> Score:
    """Pass if the target was reached within t_limit without crossing T_limit.
    Score: 60 for passing + up to 20 for time margin + up to 20 for temperature margin."""
    reached = r.stop_reason == "target pressure reached"
    if kind == "max":
        T_ext, T_marg, label = float(np.max(r.T)), T_limit - float(np.max(r.T)), "Peak"
    else:
        T_ext, T_marg, label = float(np.min(r.T)), float(np.min(r.T)) - T_limit, "Min"
    passed = reached and r.stop_time <= t_limit and T_marg >= 0
    score = 0
    if passed:
        score = round(60 + 20 * min((t_limit - r.stop_time) / t_limit / 0.2, 1)
                      + 20 * min(T_marg / 20, 1))
    text = (f"Time: {r.stop_time:.1f} s (limit {t_limit:g} s) · "
            f"{label} T: {T_ext:.1f} K (limit {T_limit:g} K) · Stop: {r.stop_reason}")
    return Score(passed, score, text)


def _settle_score(r: Result, goal: float, tol: float) -> Score:
    P_final = r.P[-1] / 1e5
    err = abs(P_final - goal)
    passed = err <= tol and r.stop_reason.startswith("valve closed")
    return Score(passed, round(100 - 200 * err) if passed else 0,
                 f"Settled pressure: {P_final:.3f} bar (goal {goal} ± {tol}) · Final T: {r.T[-1]:.1f} K")


def _fill_it_up(r: Result) -> Score:
    ok = r.stop_reason == "target pressure reached"
    return Score(ok, 100 if ok else 0, f"Reached {r.P[-1]/1e5:.2f} bar in {r.stop_time:.1f} s.")


MISSIONS: List[Mission] = [
    Mission("1. Fill It Up",
            "Fill the 50 L tank to 15 bar without hitting a limit. You control the valve opening.",
            dict(BASE), ["opening_pct"], _fill_it_up),
    Mission("2. Beat the Clock",
            "Reach 15 bar in 50 s or less without the gas going above 375 K. You control the supply "
            "pressure and valve opening. Faster filling means less time to cool.",
            {**BASE, "Tmax": 375.0}, ["Pline_bar", "opening_pct"],
            lambda r: _timed_temp_score(r, 50, 375, "max")),
    Mission("3. Keep It Cool",
            "Fill to 15 bar in 320 s or less while keeping the gas at or below 320 K. Cooling is fixed "
            "at hA = 10 W/K. You control the valve opening.",
            {**BASE, "hA": 10.0, "Tmax": 320.0, "t_end": 1000.0}, ["opening_pct"],
            lambda r: _timed_temp_score(r, 320, 320, "max")),
    Mission("4. Controlled Blowdown",
            "Vent the tank from 20 bar to 3 bar in 600 s or less without the gas dropping below 240 K. "
            "You control the valve opening.",
            {**BASE, "mode": "Blowdown", "P0_bar": 20.0, "Ptarget_bar": 3.0, "hA": 2.0,
             "Tmin": 240.0, "t_end": 1500.0}, ["opening_pct"],
            lambda r: _timed_temp_score(r, 600, 240, "min")),
    Mission("5. Settle Down",
            "The valve closes when the tank reaches your shut-off pressure, then the hot gas cools to "
            "ambient. Pick the shut-off pressure (Target pressure) so the tank SETTLES at 12.0 ± 0.2 bar.",
            {**BASE, "t_end": 1500.0, "Ptarget_bar": 12.0}, ["Ptarget_bar", "opening_pct"],
            lambda r: _settle_score(r, 12.0, 0.2), extra={"hold_after_target": True}),
]
