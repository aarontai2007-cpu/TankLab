"""Quick checks of the tank model (run:  python test_tank_model.py)."""
from tanklab.model import Fault, default_params, run_simulation
from tanklab.validation import validation_checks

# 1) Adiabatic fill vs. exact solution
r1 = run_simulation(default_params("fill", hA=0, P_target=15e5, stop_at_limits=False))
v1 = validation_checks(r1)
print(f"1) Adiabatic fill: t = {r1.stop_time:.1f} s ({r1.stop_reason})")
print(f"   T2 sim = {v1.T2_sim:.2f} K, exact = {v1.T2_exact:.2f} K, error = {v1.T2_error_pct:.2e} %")

# 2) Adiabatic blowdown vs. isentropic result
r2 = run_simulation(default_params("empty", hA=0, P_target=5e5, stop_at_limits=False))
v2 = validation_checks(r2)
print(f"2) Adiabatic blowdown: t = {r2.stop_time:.1f} s ({r2.stop_reason})")
print(f"   T2 sim = {v2.T2_sim:.2f} K, exact = {v2.T2_exact:.2f} K, error = {v2.T2_error_pct:.2e} %")

# 3) Fill with heat transfer and two faults
r3 = run_simulation(default_params("fill", t_end=400, faults=[Fault("cooling_loss", 60), Fault("valve_close", 120)]))
v3 = validation_checks(r3)
print(f"3) Fill with faults: ran to t = {r3.stop_time:.1f} s ({r3.stop_reason})")
print(f"   peak T = {r3.T.max():.1f} K, final P = {r3.P[-1]/1e5:.2f} bar")
print(f"   max residuals: mass {v3.max_mass_residual:.1e}, energy {v3.max_energy_residual:.1e}")

# 4) Settle Down: shut at 14.45 bar, cool to ambient
r4 = run_simulation(default_params("fill", P_target=14.45e5, hold_after_target=True, t_end=1500))
print(f"4) Settle: final P = {r4.P[-1]/1e5:.3f} bar ({r4.stop_reason})")
