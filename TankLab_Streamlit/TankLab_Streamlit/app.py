"""Tank Fill & Blowdown Virtual Lab: Streamlit interface (AME 310).

Run locally:   streamlit run app.py

The thermodynamic model lives in the tanklab package (properties, valve, model,
validation). This file only builds the controls, runs the model, and shows results.
"""
import numpy as np
import pandas as pd
import streamlit as st

from tanklab.missions import BASE, MISSIONS
from tanklab.model import Fault, default_params, run_simulation
from tanklab.properties import gas_properties
from tanklab.validation import validation_checks
from tanklab import visuals

st.set_page_config(page_title="Tank Fill & Blowdown Virtual Lab", page_icon="🛢️", layout="wide")

CONTROLS = list(BASE.keys())
FAULT_KINDS = {"None": None, "Valve closure": "valve_close", "Loss of cooling": "cooling_loss",
               "Supply pressure step": "supply_step"}
MISSION_NAMES = [m.name for m in MISSIONS]

# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
ss = st.session_state
for key, val in BASE.items():
    ss.setdefault(key, val)
ss.setdefault("lab", "Free Play")
ss.setdefault("mission", MISSION_NAMES[0])
ss.setdefault("pred_P", 0.0)
ss.setdefault("pred_T", 0.0)
for key in ["res", "res_label", "res_mission", "res_pred", "caseA"]:
    ss.setdefault(key, None)


def current_mission():
    return MISSIONS[MISSION_NAMES.index(ss.mission)]


def apply_mission():
    """Load the selected mission's setup into the controls."""
    for key, val in current_mission().values.items():
        ss[key] = val


def on_lab_change():
    if ss.lab == "Mission":
        apply_mission()


def on_mode_change():
    if ss.lab == "Free Play":
        if ss.mode == "Fill":
            ss.P0_bar, ss.Ptarget_bar = 1.013, 15.0
        else:
            ss.P0_bar, ss.Ptarget_bar = 20.0, 5.0


def locked(key: str) -> bool:
    """In mission mode, only the mission's editable controls stay unlocked."""
    return ss.lab == "Mission" and key not in current_mission().editable


# ----------------------------------------------------------------------------
# Sidebar: main menu and controls
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Lab mode")
    st.radio("Mode", ["Free Play", "Mission"], key="lab", horizontal=True, on_change=on_lab_change,
             label_visibility="collapsed")
    st.selectbox("Mission", MISSION_NAMES, key="mission", disabled=ss.lab != "Mission",
                 on_change=apply_mission)
    if ss.lab == "Mission":
        st.info(f"**Mission:** {current_mission().brief}")
    else:
        st.caption("Free Play: change any condition, run, and explore.")

    c1, c2, c3 = st.columns(3)
    run_clicked = c1.button("▶ Run", type="primary", width="stretch")
    save_clicked = c2.button("Save A", width="stretch",
                             help="Save the last run as Case A for the Compare tab")
    reset_clicked = c3.button("Reset", width="stretch")

    st.subheader("Setup")
    st.selectbox("Mode", ["Fill", "Blowdown"], key="mode", disabled=locked("mode"), on_change=on_mode_change)
    st.selectbox("Gas", ["Air", "Helium", "CO2"], key="gas", disabled=locked("gas"))
    st.number_input("Tank volume [L]", 1.0, 5000.0, key="V_L", disabled=locked("V_L"))
    st.number_input("Initial pressure [bar]", 0.1, 300.0, key="P0_bar", format="%.3f", disabled=locked("P0_bar"))
    st.number_input("Initial temperature [K]", 150.0, 600.0, key="T0", disabled=locked("T0"))

    st.subheader("Supply line / valve")
    st.number_input("Supply pressure [bar]", 0.5, 300.0, key="Pline_bar", disabled=locked("Pline_bar"))
    st.number_input("Supply temperature [K]", 150.0, 600.0, key="Tline", disabled=locked("Tline"))
    st.slider("Valve opening [%]", 0.0, 100.0, key="opening_pct", step=1.0, disabled=locked("opening_pct"))
    st.number_input("Heat transfer hA [W/K]", 0.0, 1000.0, key="hA", disabled=locked("hA"))

    st.subheader("Targets / limits")
    st.number_input("Target pressure [bar] (0 = none)", 0.0, 300.0, key="Ptarget_bar", format="%.2f",
                    disabled=locked("Ptarget_bar"))
    st.number_input("P max [bar]", 1.0, 400.0, key="Pmax_bar", disabled=locked("Pmax_bar"))
    st.number_input("T max [K]", 200.0, 1000.0, key="Tmax", disabled=locked("Tmax"))
    st.number_input("T min [K]", 50.0, 300.0, key="Tmin", disabled=locked("Tmin"))
    st.number_input("Max simulation time [s]", 1.0, 1e5, key="t_end", disabled=locked("t_end"))

    st.subheader("Fault scenario")
    st.selectbox("Fault", list(FAULT_KINDS), key="fault", disabled=locked("fault"))
    st.number_input("Fault time [s]", 0.0, 1e5, key="fault_time", disabled=locked("fault_time"))
    st.number_input("New supply pressure [bar] (step fault)", 0.5, 300.0, key="fault_value_bar",
                    disabled=locked("fault_value_bar"))
    st.caption("Predict before you run (optional):")
    st.number_input("Your prediction: final P [bar]", 0.0, 400.0, key="pred_P")
    st.number_input("Your prediction: peak T [K]", 0.0, 1000.0, key="pred_T")


# ----------------------------------------------------------------------------
# Build parameters from the controls
# ----------------------------------------------------------------------------
def build_params():
    mode = "fill" if ss.mode == "Fill" else "empty"
    faults = []
    kind = FAULT_KINDS[ss.fault]
    if kind == "supply_step":
        faults = [Fault(kind, ss.fault_time, ss.fault_value_bar * 1e5)]
    elif kind:
        faults = [Fault(kind, ss.fault_time, 0.0)]
    extra = current_mission().extra if ss.lab == "Mission" else {}
    p = default_params(
        mode, gas=gas_properties(ss.gas), V=ss.V_L / 1000, P0=ss.P0_bar * 1e5, T0=ss.T0,
        P_line=ss.Pline_bar * 1e5, T_line=ss.Tline, opening=ss.opening_pct / 100, hA=ss.hA,
        P_target=ss.Ptarget_bar * 1e5 if ss.Ptarget_bar > 0 else None, P_max=ss.Pmax_bar * 1e5,
        T_max=ss.Tmax, T_min=ss.Tmin, t_end=ss.t_end, faults=faults, **extra)

    # Physical consistency checks
    if mode == "fill" and p.P_line <= p.P0:
        return None, "Supply pressure must be above the initial tank pressure to fill."
    if mode == "empty" and p.P0 <= p.P_atm:
        return None, "Initial tank pressure must be above atmospheric to blow down."
    if p.T_min >= p.T_max:
        return None, "T min must be below T max."
    if p.P0 >= p.P_max:
        return None, "Initial pressure is already above P max."
    if not (p.T_min < p.T0 < p.T_max):
        return None, "Initial temperature must be between T min and T max."

    label = f"{ss.gas} {ss.mode}, {ss.opening_pct:.0f}% open, hA {ss.hA:g}"
    if mode == "fill":
        label += f", {ss.Pline_bar:g} bar supply"
    if faults:
        label += f", {ss.fault}"
    return (p, label), None


if reset_clicked:
    for key in ["res", "res_label", "res_mission", "res_pred"]:
        ss[key] = None

if run_clicked:
    built, err = build_params()
    if err:
        st.sidebar.error(err)
    else:
        p, label = built
        with st.spinner("Solving the mass and energy balances..."):
            ss.res = run_simulation(p)
        ss.res_label = label
        ss.res_mission = ss.mission if ss.lab == "Mission" else None
        ss.res_pred = (ss.pred_P, ss.pred_T) if p.faults else None

if save_clicked:
    if ss.res is None:
        st.sidebar.warning("Run a simulation first, then save it as Case A.")
    else:
        ss.caseA = (ss.res, ss.res_label)
        st.sidebar.success(f"Saved as Case A: {ss.res_label}")


# ----------------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------------
st.title("Tank Fill & Blowdown Virtual Lab")
st.caption("AME 310 · Transient thermodynamic systems · A rigid tank filled from a supply line "
           "or vented to the atmosphere through a valve")

r = ss.res
if r is None:
    st.markdown(
        """
**How to use the lab**
1. Pick **Free Play** or a **Mission** in the sidebar.
2. Set the tank, supply line, valve, heat transfer, limits, and (optionally) a fault.
3. Press **▶ Run**. The model solves the mass and energy balances, then every tab shows the result.
4. Use **▶ Play / ❚❚ Pause** and the time slider on the Tank and Operating Map tabs to step through the run.
5. Press **Save A**, change something, and run again to compare two cases on the Compare tab.

**Model:** dm/dt = ṁ_in − ṁ_out,  dU/dt = ṁ_in·h_in − ṁ_out·h + Q̇,  P = mRT/V
"""
    )
    st.stop()

p = r.params
v = validation_checks(r)

# ---- Status, warnings, key numbers --------------------------------------------
peak_T, min_T, final_P = float(r.T.max()), float(r.T.min()), float(r.P[-1] / 1e5)
worst = max(visuals.limit_level(Pb, T, p) for Pb, T in zip(r.P / 1e5, r.T))
if r.stop_reason in ("pressure limit", "temperature limit (high)", "temperature limit (low)"):
    st.error(f"⛔ LIMIT EXCEEDED: run stopped at t = {r.stop_time:.1f} s ({r.stop_reason}).")
elif worst >= 1:
    st.warning(f"⚠️ Approached an operating limit. Run ended at t = {r.stop_time:.1f} s ({r.stop_reason}).")
else:
    st.success(f"✅ Normal operation. Run ended at t = {r.stop_time:.1f} s ({r.stop_reason}).")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Final pressure", f"{final_P:.2f} bar")
m2.metric("Peak temperature", f"{peak_T:.1f} K")
m3.metric("Min temperature", f"{min_T:.1f} K")
m4.metric("Final mass", f"{r.m[-1]:.4f} kg")
m5.metric("Energy residual", f"{v.max_energy_residual:.1e}")

if ss.res_mission:
    mission = MISSIONS[MISSION_NAMES.index(ss.res_mission)]
    sc = mission.score(r)
    box = st.success if sc.passed else st.error
    box(f"**{mission.name}: {'PASSED' if sc.passed else 'FAILED'}**, score {sc.score}/100  \n{sc.text}")

if ss.res_pred and (ss.res_pred[0] > 0 or ss.res_pred[1] > 0):
    pP, pT = ss.res_pred
    lines = ["**Your prediction vs. the simulation**"]
    if pP > 0:
        lines.append(f"Final P: {pP:.2f} bar predicted, {final_P:.2f} bar actual "
                     f"({100 * abs(pP - final_P) / final_P:.0f}% off)")
    if pT > 0:
        lines.append(f"Peak T: {pT:.1f} K predicted, {peak_T:.1f} K actual "
                     f"({100 * abs(pT - peak_T) / peak_T:.0f}% off)")
    st.info("  \n".join(lines))

if v.analytical:
    st.caption(f"Analytical check (adiabatic, no faults): T₂ = {v.T2_sim:.2f} K vs. exact {v.T2_exact:.2f} K, "
               f"error {v.T2_error_pct:.1e} %")

# ---- Tabs ----------------------------------------------------------------------
tabs = st.tabs(["Tank", "Time Plots", "State Diagrams", "Operating Map", "Conservation", "Compare"])

with tabs[0]:
    st.plotly_chart(visuals.tank_animation(r), width="stretch")
    st.caption("Press ▶ Play to animate the run; ❚❚ Pause or drag the slider to stop at any time. "
               "Tank color = temperature, gauge = pressure, flow line thickness = mass flow rate, "
               "valve turns red when flow stops.")

with tabs[1]:
    st.plotly_chart(visuals.time_plots(r), width="stretch")

with tabs[2]:
    kind = st.radio("Diagram", ["P–v", "T–s", "P–T"], horizontal=True)
    st.plotly_chart(visuals.state_diagram(r, kind), width="stretch")

with tabs[3]:
    st.plotly_chart(visuals.operating_map(r), width="stretch")
    st.caption(f"Warning band: within {visuals.P_MARGIN:.0%} of P max or {visuals.T_MARGIN:.0f} K of a "
               "temperature limit. The dot changes color as the state approaches or crosses a limit.")

with tabs[4]:
    k = st.slider("Time [s]", 0.0, float(r.t[-1]), float(r.t[-1]), help="Accounting at the selected time")
    j = int(np.searchsorted(r.t, k, side="right") - 1)
    table = pd.DataFrame({
        "Quantity": ["Cumulative mass in [kg]", "Cumulative mass out [kg]", "Mass stored, m − m₀ [kg]",
                     "Mass residual (relative)", "Enthalpy in [kJ]", "Enthalpy out [kJ]",
                     "Heat into tank [kJ]", "Energy stored, U − U₀ [kJ]", "Energy residual (relative)"],
        "Value": [f"{r.Min[j]:.5f}", f"{r.Mout[j]:.5f}", f"{r.m[j] - r.m[0]:.5f}",
                  f"{r.mass_residual_rel[j]:.2e}", f"{r.Hin[j] / 1e3:.3f}", f"{r.Hout[j] / 1e3:.3f}",
                  f"{r.Q[j] / 1e3:.3f}", f"{(r.U[j] - r.U[0]) / 1e3:.3f}", f"{r.energy_residual_rel[j]:.2e}"],
    })
    c1, c2 = st.columns([1, 1.4])
    c1.dataframe(table, hide_index=True, width="stretch")
    c1.caption("Mass: m − m₀ = M_in − M_out.  Energy: U − U₀ = H_in − H_out + Q.")
    c2.plotly_chart(visuals.residual_plot(r), width="stretch")

with tabs[5]:
    if ss.caseA is None:
        st.info("Run once, press **Save A**, change something (e.g. valve opening), and run again.")
    else:
        a, a_label = ss.caseA
        st.plotly_chart(visuals.compare_plots(a, a_label, r, ss.res_label), width="stretch")

        def metrics(x):
            return [x.stop_time, x.P[-1] / 1e5, x.T.max(), x.T.min(), x.m[-1], x.Min[-1], x.Mout[-1],
                    x.Q[-1] / 1e3, (x.U[-1] - x.U[0]) / 1e3, float(np.max(np.abs(x.energy_residual_rel)))]

        names = ["Run time [s]", "Final P [bar]", "Peak T [K]", "Min T [K]", "Final mass [kg]",
                 "Mass in [kg]", "Mass out [kg]", "Heat into tank [kJ]", "Energy stored [kJ]",
                 "Max energy residual"]
        ma, mb = metrics(a), metrics(r)
        fmt = lambda i, x: f"{x:.1e}" if i == len(names) - 1 else f"{x:.4g}"
        st.dataframe(pd.DataFrame({
            "Quantity": names,
            "Case A": [fmt(i, x) for i, x in enumerate(ma)],
            "Current": [fmt(i, x) for i, x in enumerate(mb)],
            "Current − A": [fmt(i, y - x) for i, (x, y) in enumerate(zip(ma, mb))],
        }), hide_index=True, width="stretch")
