"""Parameter studies and validation figures for the report.

Run:  python run_investigations.py
Saves PNG figures to ./figures and prints the summary tables.

Investigation 1: fill rate (valve opening) vs. fill time and peak T
Investigation 2: heat transfer (hA) vs. temperature and mass stored
Investigation 3: gas type (air, helium, CO2) during adiabatic filling
Investigation 4: blowdown rate vs. minimum temperature
Investigation 5: hot fill, then cool-down (pressure drop after sealing)
Validation:      analytical checks, solver tolerance study, conservation residuals
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tanklab.model import Fault, default_params, run_simulation
from tanklab.properties import gas_properties
from tanklab.validation import validation_checks

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 2,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


# ---- Investigation 1: valve opening ------------------------------------------
openings = [0.10, 0.25, 0.50, 0.75, 1.00]
print("INVESTIGATION 1: valve opening during fill to 15 bar (hA = 5 W/K)")
print(f"{'Opening':>8} {'Fill time [s]':>14} {'Peak T [K]':>11}")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
t_fill, T_pk = [], []
for op in openings:
    r = run_simulation(default_params("fill", P_target=15e5, opening=op, t_end=3000, stop_at_limits=False))
    t_fill.append(r.stop_time); T_pk.append(r.T.max())
    a1.plot(r.t, r.T, label=f"{op:.0%} open")
    print(f"{op:>8.0%} {r.stop_time:>14.1f} {r.T.max():>11.1f}")
a1.set(xlabel="t [s]", ylabel="T [K]", title="Tank temperature during fill"); a1.legend()
a2.plot(t_fill, T_pk, "o-")
for op, x, y in zip(openings, t_fill, T_pk):
    a2.annotate(f"{op:.0%}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=9)
a2.set(xlabel="Fill time to 15 bar [s]", ylabel="Peak T [K]", title="Speed vs. heating trade-off")
save(fig, "inv1_valve_opening.png")

# ---- Investigation 2: heat transfer --------------------------------------------
print("\nINVESTIGATION 2: heat transfer during full-open fill to 15 bar")
print(f"{'hA [W/K]':>9} {'Final T [K]':>11} {'Mass [kg]':>10}")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
for hA in [0, 5, 20, 50]:
    r = run_simulation(default_params("fill", P_target=15e5, hA=hA, stop_at_limits=False))
    a1.plot(r.t, r.T, label=f"hA = {hA} W/K"); a2.plot(r.t, r.m, label=f"hA = {hA} W/K")
    print(f"{hA:>9} {r.T[-1]:>11.1f} {r.m[-1]:>10.4f}")
a1.set(xlabel="t [s]", ylabel="T [K]", title="Temperature"); a1.legend()
a2.set(xlabel="t [s]", ylabel="m [kg]", title="Mass in tank"); a2.legend()
save(fig, "inv2_heat_transfer.png")

# ---- Investigation 3: gas type ---------------------------------------------------
print("\nINVESTIGATION 3: adiabatic fill of a nearly empty tank (0.01 bar), by gas")
print(f"{'Gas':>7} {'k':>6} {'Final T [K]':>11} {'k*T_line':>9}")
fig, ax = plt.subplots(figsize=(7, 4.2))
for name in ["helium", "air", "co2"]:
    g = gas_properties(name)
    r = run_simulation(default_params("fill", gas=g, hA=0, P0=0.01e5, P_target=15e5,
                                      stop_at_limits=False, t_end=1000))
    ax.plot(r.t, r.T, label=f"{name} (k = {g.k:.2f})")
    ax.axhline(g.k * 298.15, ls=":", color=ax.lines[-1].get_color(), lw=1)
    print(f"{name:>7} {g.k:>6.3f} {r.T[-1]:>11.1f} {g.k * 298.15:>9.1f}")
ax.set(xlabel="t [s]", ylabel="T [K]", title=r"Adiabatic fill from near vacuum: $T \rightarrow k\,T_{line}$ (dotted)")
ax.legend()
save(fig, "inv3_gas_type.png")

# ---- Investigation 4: blowdown rate ----------------------------------------------
print("\nINVESTIGATION 4: blowdown 20 -> 3 bar (hA = 2 W/K)")
print(f"{'Opening':>8} {'Time [s]':>9} {'Min T [K]':>10}")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
t_bd, T_mn = [], []
for op in openings:
    r = run_simulation(default_params("empty", P_target=3e5, hA=2, opening=op, t_end=5000, stop_at_limits=False))
    t_bd.append(r.stop_time); T_mn.append(r.T.min())
    a1.plot(r.t, r.T, label=f"{op:.0%} open")
    print(f"{op:>8.0%} {r.stop_time:>9.1f} {r.T.min():>10.1f}")
a1.set(xlabel="t [s]", ylabel="T [K]", title="Tank temperature during blowdown"); a1.legend()
a2.plot(t_bd, T_mn, "o-")
for op, x, y in zip(openings, t_bd, T_mn):
    a2.annotate(f"{op:.0%}", (x, y), textcoords="offset points", xytext=(6, -12), fontsize=9)
a2.set(xlabel="Blowdown time to 3 bar [s]", ylabel="Minimum T [K]", title="Speed vs. chilling trade-off")
save(fig, "inv4_blowdown.png")

# ---- Investigation 5: hot fill, then cool-down -----------------------------------
print("\nINVESTIGATION 5: fill to shut-off pressure, seal, cool to ambient (hA = 5 W/K)")
print(f"{'Shut-off [bar]':>15} {'Settled [bar]':>14} {'Loss':>7}")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
shut = [10, 12, 14, 16, 18]; settled = []
for ps in shut:
    r = run_simulation(default_params("fill", P_target=ps * 1e5, hold_after_target=True, t_end=1500))
    settled.append(r.P[-1] / 1e5)
    a1.plot(r.t, r.P / 1e5, label=f"shut at {ps} bar")
    print(f"{ps:>15.1f} {settled[-1]:>14.2f} {100 * (ps - settled[-1]) / ps:>6.1f}%")
a1.set(xlabel="t [s]", ylabel="P [bar]", title="Pressure: fill, seal, cool"); a1.legend(fontsize=9)
a2.plot(shut, settled, "o-", label="Simulated"); a2.plot(shut, shut, "k--", lw=1, label="No cooling loss")
a2.set(xlabel="Shut-off pressure [bar]", ylabel="Settled pressure [bar]", title="Settled vs. shut-off pressure")
a2.legend()
save(fig, "inv5_cooldown.png")

# ---- Validation 1: analytical checks ---------------------------------------------
print("\nVALIDATION 1: comparison with exact adiabatic solutions")
rF = run_simulation(default_params("fill", hA=0, P_target=15e5, stop_at_limits=False)); vF = validation_checks(rF)
rE = run_simulation(default_params("empty", hA=0, P_target=5e5, stop_at_limits=False)); vE = validation_checks(rE)
print(f"  Fill:     T2 = {vF.T2_sim:.3f} K, exact {vF.T2_exact:.3f} K, error {vF.T2_error_pct:.2e} %")
print(f"  Blowdown: T2 = {vE.T2_sim:.3f} K, exact {vE.T2_exact:.3f} K, error {vE.T2_error_pct:.2e} %")
k = rE.params.gas.k
Pex = np.linspace(rE.P.min(), rE.P.max(), 200)
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.plot(Pex / 1e5, rE.T[0] * (Pex / rE.P[0]) ** ((k - 1) / k), "k-", lw=3, label=r"Exact: $T = T_1 (P/P_1)^{(k-1)/k}$")
ax.plot(rE.P[::4] / 1e5, rE.T[::4], "o", color="#D9342B", ms=4, label="Simulation (RK45)")
ax.set(xlabel="P [bar]", ylabel="T [K]", title="Adiabatic blowdown: simulation vs. isentropic relation"); ax.legend()
save(fig, "val1_blowdown_exact.png")

# ---- Validation 2: solver tolerance study ----------------------------------------
print("\nVALIDATION 2: solver tolerance study (adiabatic blowdown to 5 bar)")
print(f"{'rtol':>8} {'T2 error [%]':>13} {'Energy residual':>16}")
tols = [10.0 ** -e for e in range(3, 11)]
err_T, res_E = [], []
for tol in tols:
    r = run_simulation(default_params("empty", hA=0, P_target=5e5, stop_at_limits=False, rtol=tol, atol=tol * 1e-2))
    v = validation_checks(r)
    err_T.append(v.T2_error_pct); res_E.append(v.max_energy_residual)
    print(f"{tol:>8.0e} {v.T2_error_pct:>13.2e} {v.max_energy_residual:>16.2e}")
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.loglog(tols, np.maximum(err_T, 1e-16), "o-", label="T₂ error vs. exact [%]")
ax.loglog(tols, np.maximum(res_E, 1e-18), "s-", label="Max relative energy residual")
ax.invert_xaxis()
ax.set(xlabel="solve_ivp rtol", ylabel="Error", title="Results do not change with solver tolerance"); ax.legend()
save(fig, "val2_tolerance.png")

# ---- Validation 3: residuals with heat transfer + faults --------------------------
r = run_simulation(default_params("fill", t_end=400,
                                  faults=[Fault("cooling_loss", 60), Fault("supply_step", 120, 10e5)]))
print("\nVALIDATION 3: fill with cooling loss (60 s) and supply drop to 10 bar (120 s)")
print(f"  max |mass residual| = {np.abs(r.mass_residual_rel).max():.2e}, "
      f"max |energy residual| = {np.abs(r.energy_residual_rel).max():.2e}")
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
a1.plot(r.t, r.P / 1e5); a1.set(ylabel="P [bar]",
                               title="Fill with faults: cooling lost at 60 s, supply drops to 10 bar at 120 s")
a2.semilogy(r.t, np.maximum(np.abs(r.mass_residual_rel), 1e-18), label="Mass")
a2.semilogy(r.t, np.maximum(np.abs(r.energy_residual_rel), 1e-18), label="Energy")
a2.set(xlabel="t [s]", ylabel="|relative residual|", ylim=(1e-18, 1e-12)); a2.legend()
save(fig, "val3_residuals_faults.png")

print(f"\nAll figures saved to {FIG}")
