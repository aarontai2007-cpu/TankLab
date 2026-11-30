"""Plotly figures for the TankLab Streamlit app (visualization only, no physics)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from .model import Result

N_FRAMES = 120                      # animation frames per run
BLUE, ORANGE, GRAY = "#2F7FD1", "#E8742A", "#8A93A3"
SAFE, WARN, OUT = "#2E9E4F", "#E8B21A", "#D9342B"
T_MARGIN = 15.0                      # warning band near a temperature limit [K]
P_MARGIN = 0.10                      # warning band below P_max (fraction)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def playback(r: Result, n: int = N_FRAMES) -> dict:
    """Resample a run onto a uniform time grid for animation."""
    t, idx = np.unique(r.t, return_index=True)
    tg = np.linspace(0, t[-1], n)
    out = {"t": tg}
    for name in ["P", "T", "m", "v", "s", "mdot_in", "mdot_out", "Min", "Mout",
                 "Q", "Hin", "Hout", "U", "mass_residual_rel", "energy_residual_rel"]:
        out[name] = np.interp(tg, t, getattr(r, name)[idx])
    out["Pbar"] = out["P"] / 1e5
    return out


def limit_level(P_bar: float, T: float, p) -> int:
    """0 = safe, 1 = approaching a limit, 2 = at or past a limit."""
    Pm = p.P_max / 1e5
    if P_bar >= Pm or T >= p.T_max or T <= p.T_min:
        return 2
    if P_bar >= (1 - P_MARGIN) * Pm or T >= p.T_max - T_MARGIN or T <= p.T_min + T_MARGIN:
        return 1
    return 0


def _t_color(T: float, p) -> str:
    f = (T - p.T_min) / (p.T_max - p.T_min)
    return sample_colorscale("Jet", [min(max(f, 0.0), 1.0)])[0]


def _anim_controls(tg, prefix="t = "):
    """Play / Pause buttons and a time slider for a figure with frames."""
    buttons = [dict(type="buttons", direction="left", x=0.0, y=-0.12, xanchor="left",
                    yanchor="top", pad=dict(r=10, t=0),
                    buttons=[
                        dict(label="▶ Play", method="animate",
                             args=[None, dict(frame=dict(duration=45, redraw=True),
                                              transition=dict(duration=0), fromcurrent=True)]),
                        dict(label="❚❚ Pause", method="animate",
                             args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                mode="immediate", transition=dict(duration=0))]),
                    ])]
    sliders = [dict(active=0, x=0.16, len=0.84, y=-0.06, yanchor="top", pad=dict(t=0, b=0),
                    currentvalue=dict(prefix=prefix, suffix=" s", font=dict(color="#333", size=13)),
                    font=dict(color="rgba(0,0,0,0)"), ticklen=3,
                    steps=[dict(method="animate", label=f"{t:.0f}",
                                args=[[f"f{k}"], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                      transition=dict(duration=0))])
                           for k, t in enumerate(tg)])]
    return buttons, sliders


# ----------------------------------------------------------------------------
# Tank tab: animated tank + live P/T plot
# ----------------------------------------------------------------------------
def tank_animation(r: Result) -> go.Figure:
    p = r.params
    d = playback(r)
    tg, n = d["t"], len(d["t"])
    fill = p.mode == "fill"
    md = d["mdot_in"] if fill else d["mdot_out"]
    md_max = max(md.max(), 1e-12)
    Pm = p.P_max / 1e5

    fig = make_subplots(rows=1, cols=2, column_widths=[0.42, 0.58],
                        specs=[[{}, {"secondary_y": True}]], horizontal_spacing=0.1)

    # Scene geometry
    px = [0.3, 3.5] if fill else [6.5, 9.7]
    vx = 1.9 if fill else 8.1
    cx, cy, rg = 5.0, 9.1, 1.2
    th = np.linspace(np.pi, 0, 100)
    frac = 1 - th / np.pi
    tank_x = [3.5, 6.5, 6.5, 3.5, 3.5]
    tank_y = [1.0, 1.0, 8.0, 8.0, 1.0]
    valve_x = [vx - 0.4, vx + 0.4, vx + 0.4, vx - 0.4, vx - 0.4]
    valve_y = [5.6, 6.4, 5.6, 6.4, 5.6]

    def needle(Pb):
        a = np.pi * (1 - min(max(Pb / Pm, 0), 1))
        return [cx, cx + 1.08 * np.cos(a)], [cy, cy + 1.08 * np.sin(a)]

    def label(k):
        return (f"P = {d['Pbar'][k]:.2f} bar<br>T = {d['T'][k]:.1f} K<br>"
                f"m = {d['m'][k]:.3f} kg<br>t = {tg[k]:.1f} s")

    k0 = 0
    nx, ny = needle(d["Pbar"][k0])
    traces = [
        go.Scatter(x=px, y=[6, 6], mode="lines", line=dict(color="#555", width=14), hoverinfo="skip"),   # 0 pipe
        go.Scatter(x=px, y=[6, 6], mode="lines", line=dict(color=BLUE, width=2), hoverinfo="skip"),      # 1 flow
        go.Scatter(x=valve_x, y=valve_y, fill="toself", mode="lines", line=dict(color="#222", width=1),
                   fillcolor=SAFE, hoverinfo="skip"),                                                     # 2 valve
        go.Scatter(x=tank_x, y=tank_y, fill="toself", mode="lines", line=dict(color="#111", width=3),
                   fillcolor=_t_color(d["T"][k0], p), hoverinfo="skip"),                                  # 3 tank
        go.Scatter(x=[5], y=[4.5], mode="text", text=[label(k0)],
                   textfont=dict(size=13, color="white"), hoverinfo="skip"),                              # 4 text
        go.Scatter(x=cx + rg * np.cos(th[frac <= 0.9]), y=cy + rg * np.sin(th[frac <= 0.9]), mode="lines",
                   line=dict(color=SAFE, width=6), hoverinfo="skip"),                                     # 5 arc
        go.Scatter(x=cx + rg * np.cos(th[frac >= 0.9]), y=cy + rg * np.sin(th[frac >= 0.9]), mode="lines",
                   line=dict(color=OUT, width=6), hoverinfo="skip"),                                      # 6 arc
        go.Scatter(x=[cx, cx], y=[8, cy], mode="lines", line=dict(color="#ddd", width=2), hoverinfo="skip"),  # 7
        go.Scatter(x=nx, y=ny, mode="lines", line=dict(color="white", width=4), hoverinfo="skip"),        # 8 needle
        go.Scatter(x=[None], y=[None], mode="markers", hoverinfo="skip",
                   marker=dict(colorscale="Jet", cmin=p.T_min, cmax=p.T_max, color=[p.T_min],
                               showscale=True, colorbar=dict(title="T [K]", x=-0.07, xanchor="right", len=0.85, thickness=14))),  # 9
    ]
    for tr in traces:
        tr.showlegend = False
        fig.add_trace(tr, row=1, col=1)
    fig.add_trace(go.Scatter(x=tg[:1], y=d["Pbar"][:1], name="P [bar]", line=dict(color=BLUE, width=3)),
                  row=1, col=2, secondary_y=False)                                                        # 10
    fig.add_trace(go.Scatter(x=tg[:1], y=d["T"][:1], name="T [K]", line=dict(color=ORANGE, width=3)),
                  row=1, col=2, secondary_y=True)                                                         # 11

    frames = []
    for k in range(n):
        nx, ny = needle(d["Pbar"][k])
        frames.append(go.Frame(name=f"f{k}", traces=[1, 2, 3, 4, 8, 10, 11], data=[
            go.Scatter(line=dict(color=BLUE, width=1 + 10 * md[k] / md_max)),
            go.Scatter(fillcolor=SAFE if md[k] > 0 else OUT),
            go.Scatter(fillcolor=_t_color(d["T"][k], p)),
            go.Scatter(text=[label(k)]),
            go.Scatter(x=nx, y=ny),
            go.Scatter(x=tg[:k + 1], y=d["Pbar"][:k + 1]),
            go.Scatter(x=tg[:k + 1], y=d["T"][:k + 1]),
        ]))
    fig.frames = frames

    buttons, sliders = _anim_controls(tg)
    fig.update_layout(
        height=560, margin=dict(l=90, r=10, t=50, b=110), updatemenus=buttons, sliders=sliders,
        legend=dict(orientation="h", x=0.62, y=1.08),
        annotations=[
            dict(text=f"{p.gas.name.upper()} tank, {'fill' if fill else 'blowdown'} mode", x=0.17, y=1.07,
                 xref="paper", yref="paper", showarrow=False, font=dict(size=15)),
            dict(text="Supply" if fill else "Atm", x=px[0] + 0.6 if fill else px[1] - 0.6, y=6.6, xref="x",
                 yref="y", showarrow=False, font=dict(color="#ddd", size=11)),
            dict(text="0", x=cx - rg - 0.2, y=cy - 0.2, xref="x", yref="y", showarrow=False,
                 font=dict(color="#ddd", size=10)),
            dict(text=f"{Pm:.0f} bar", x=cx + rg + 0.5, y=cy - 0.2, xref="x", yref="y", showarrow=False,
                 font=dict(color="#ddd", size=10)),
        ],
        plot_bgcolor="#1b2233",
    )
    fig.update_xaxes(range=[0, 10], visible=False, row=1, col=1)
    fig.update_yaxes(range=[0, 11], visible=False, scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_xaxes(title="t [s]", range=[0, tg[-1]], row=1, col=2, showgrid=True,
                     gridcolor="#2c3650")
    fig.update_yaxes(title="P [bar]", range=[0, 1.1 * d["Pbar"].max()], secondary_y=False, row=1, col=2,
                     color=BLUE, gridcolor="#2c3650")
    fig.update_yaxes(title="T [K]", range=[d["T"].min() - 10, d["T"].max() + 10], secondary_y=True,
                     row=1, col=2, color=ORANGE, showgrid=False, tickformat=".0f")
    return fig


# ----------------------------------------------------------------------------
# Time plots
# ----------------------------------------------------------------------------
def time_plots(r: Result) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Tank pressure", "Tank temperature", "Tank mass"))
    fig.add_trace(go.Scatter(x=r.t, y=r.P / 1e5, line=dict(color=BLUE, width=2.5), name="P"), 1, 1)
    fig.add_trace(go.Scatter(x=r.t, y=r.T, line=dict(color=ORANGE, width=2.5), name="T"), 2, 1)
    fig.add_trace(go.Scatter(x=r.t, y=r.m, line=dict(color="#4A5568", width=2.5), name="m"), 3, 1)
    for f in r.params.faults:
        if f.time < r.t[-1]:
            fig.add_vline(x=f.time, line=dict(color=OUT, dash="dash"),
                          annotation_text=f"Fault: {f.kind.replace('_', ' ')}", annotation_position="top left")
    fig.update_yaxes(title_text="P [bar]", row=1, col=1)
    fig.update_yaxes(title_text="T [K]", row=2, col=1)
    fig.update_yaxes(title_text="m [kg]", row=3, col=1)
    fig.update_xaxes(title_text="t [s]", row=3, col=1)
    fig.update_layout(height=720, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
    return fig


# ----------------------------------------------------------------------------
# State diagrams
# ----------------------------------------------------------------------------
def state_diagram(r: Result, kind: str) -> go.Figure:
    if kind == "P–v":
        x, y, xl, yl = r.v, r.P / 1e5, "v [m³/kg]", "P [bar]"
    elif kind == "T–s":
        x, y, xl, yl = r.s / 1000, r.T, "s − s₀ [kJ/kg·K]", "T [K]"
    else:
        x, y, xl, yl = r.T, r.P / 1e5, "T [K]", "P [bar]"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=BLUE, width=3), name="Process path",
                             customdata=r.t, hovertemplate="t = %{customdata:.1f} s<extra></extra>"))
    fig.add_trace(go.Scatter(x=[x[0]], y=[y[0]], mode="markers", marker=dict(size=12, color=SAFE, symbol="square"),
                             name="Start"))
    fig.add_trace(go.Scatter(x=[x[-1]], y=[y[-1]], mode="markers", marker=dict(size=12, color=OUT),
                             name="End"))
    fig.update_layout(height=560, xaxis_title=xl, yaxis_title=yl, title=f"{kind} diagram",
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig


# ----------------------------------------------------------------------------
# Operating map (animated)
# ----------------------------------------------------------------------------
def operating_map(r: Result) -> go.Figure:
    p = r.params
    d = playback(r)
    tg = d["t"]
    Pm, Tlo, Thi = p.P_max / 1e5, p.T_min, p.T_max
    colors = [SAFE, WARN, OUT]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["T"][:1], y=d["Pbar"][:1], mode="lines", line=dict(color="#14213D", width=3),
                             name="Trajectory"))
    lvl0 = limit_level(d["Pbar"][0], d["T"][0], p)
    fig.add_trace(go.Scatter(x=d["T"][:1], y=d["Pbar"][:1], mode="markers",
                             marker=dict(size=16, color=colors[lvl0], line=dict(color="black", width=1.5)),
                             name="Current state"))
    fig.frames = [go.Frame(name=f"f{k}", traces=[0, 1], data=[
        go.Scatter(x=d["T"][:k + 1], y=d["Pbar"][:k + 1]),
        go.Scatter(x=[d["T"][k]], y=[d["Pbar"][k]],
                   marker=dict(size=16, color=colors[limit_level(d["Pbar"][k], d["T"][k], p)],
                               line=dict(color="black", width=1.5))),
    ]) for k in range(len(tg))]

    shapes = [
        dict(type="rect", x0=Tlo - 25, x1=Thi + 25, y0=0, y1=1.12 * Pm, fillcolor="#FBD5D2", line_width=0, layer="below"),
        dict(type="rect", x0=Tlo, x1=Thi, y0=0, y1=Pm, fillcolor="#FCEFB4", line_width=0, layer="below"),
        dict(type="rect", x0=Tlo + T_MARGIN, x1=Thi - T_MARGIN, y0=0, y1=(1 - P_MARGIN) * Pm,
             fillcolor="#CFEFD6", line_width=0, layer="below"),
        dict(type="rect", x0=Tlo, x1=Thi, y0=0, y1=Pm, line=dict(color=OUT, width=2), layer="below"),
    ]
    buttons, sliders = _anim_controls(tg)
    fig.update_layout(
        height=600, shapes=shapes, updatemenus=buttons, sliders=sliders,
        xaxis=dict(title="T [K]", range=[Tlo - 25, Thi + 25]),
        yaxis=dict(title="P [bar]", range=[0, 1.12 * Pm]),
        title="Operating map: green = safe, yellow = approaching a limit, red = outside",
        margin=dict(l=10, r=10, t=60, b=110), legend=dict(orientation="h", y=1.02, x=0.6),
        annotations=[dict(text="SAFE", x=Tlo + T_MARGIN + 12, y=0.86 * Pm, showarrow=False,
                          font=dict(color="#1d6b35", size=16)),
                     dict(text="LIMIT", x=Thi + 12, y=1.05 * Pm, showarrow=False,
                          font=dict(color=OUT, size=16))],
    )
    return fig


# ----------------------------------------------------------------------------
# Conservation residuals
# ----------------------------------------------------------------------------
def residual_plot(r: Result) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r.t, y=np.maximum(np.abs(r.mass_residual_rel), 1e-18), name="Mass",
                             line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=r.t, y=np.maximum(np.abs(r.energy_residual_rel), 1e-18), name="Energy",
                             line=dict(color=ORANGE, width=2)))
    fig.update_layout(height=380, yaxis_type="log", yaxis=dict(range=[-18, -2], title="|relative residual|", exponentformat="power"),
                      xaxis_title="t [s]", title="Conservation residuals (numerical accuracy)",
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig


# ----------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------
def compare_plots(a: Result, a_label: str, b: Result, b_label: str) -> go.Figure:
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Pressure [bar]", "Temperature [K]", "Mass [kg]"))
    for col, (fa, fb) in enumerate([(a.P / 1e5, b.P / 1e5), (a.T, b.T), (a.m, b.m)], start=1):
        fig.add_trace(go.Scatter(x=a.t, y=fa, line=dict(color=BLUE, width=2.5, dash="dash"),
                                 name=f"A: {a_label}", showlegend=col == 1), 1, col)
        fig.add_trace(go.Scatter(x=b.t, y=fb, line=dict(color=ORANGE, width=2.5),
                                 name=f"Now: {b_label}", showlegend=col == 1), 1, col)
        fig.update_xaxes(title_text="t [s]", row=1, col=col)
    fig.update_layout(height=430, legend=dict(orientation="h", y=-0.22), margin=dict(l=10, r=10, t=40, b=10))
    return fig
