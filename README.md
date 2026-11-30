# Tank Fill & Blowdown Virtual Lab

AME 310 (Engineering Thermodynamics) final project, Fall 2026 · Aaron Tai

An interactive Streamlit app that simulates a rigid gas tank being **filled** from a
high-pressure supply line or **emptied** (blown down) to the atmosphere through a valve.
It is a Category 5 project: a transient thermodynamic system.

**Live app:** [(https://tanklab-qkdrzs7hytb7ewsy3r5hzj.streamlit.app/)]

## What it does
- Solves the transient mass and energy balances for the tank:
  `dm/dt = ṁ_in − ṁ_out`, `dU/dt = ṁ_in·h_in − ṁ_out·h + Q̇`, `P = mRT/V`
- Valve modeled as a compressible orifice (choked and unchoked flow)
- Free Play and five scored missions
- Tabs: animated tank (play/pause), time plots, P–v / T–s / P–T diagrams,
  operating map with safety limits, live conservation dashboard, run comparison
- Fault scenarios (valve closure, loss of cooling, supply pressure step) with predictions

## Run it locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `tanklab/properties.py` | Ideal-gas properties (air, helium, CO2) |
| `tanklab/valve.py` | Compressible orifice flow |
| `tanklab/model.py` | Mass/energy balances, events, faults, solver (SciPy RK45) |
| `tanklab/validation.py` | Conservation residuals and analytical checks |
| `tanklab/missions.py` | Mission definitions and scoring |
| `tanklab/visuals.py` | Plotly figures and animations |
| `run_investigations.py` | Five investigations + validation figures (saved to `figures/`) |
| `test_tank_model.py` | Quick model checks |

## Validation (summary)
- Adiabatic blowdown matches the exact isentropic result to about 1e-8 %
- Adiabatic fill from vacuum gives T = k·T_line for air, helium and CO2
- Mass and energy residuals stay below 1e-15 in every run
- Results unchanged for solver tolerances from 1e-3 to 1e-10
