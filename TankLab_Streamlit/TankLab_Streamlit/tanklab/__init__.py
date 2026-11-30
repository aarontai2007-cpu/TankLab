"""TankLab: transient rigid-tank fill & blowdown model (AME 310 project).

Thermodynamic model (no UI code):
    properties  - ideal-gas properties
    valve       - compressible orifice flow
    model       - mass/energy balances and the ODE solver
    validation  - conservation residuals and analytical checks
Game / UI support:
    missions    - mission definitions and scoring
    visuals     - Plotly figures used by the Streamlit app
"""
