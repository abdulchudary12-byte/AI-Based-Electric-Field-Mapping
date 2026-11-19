""""
Real-time demo:  streamlit run app.py
Drag the sliders to move/change charges; the trained AI surrogate redraws the
potential map and field lines instantly.  Tick the box to compare with the
physics solver (ground truth).

Run `python efield_ai.py train` (or `all`) first so that outputs/efield_model.pt exists.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

import efield_ai as ea

st.set_page_config(page_title="AI Electric Field Mapper", layout="wide")
st.title("⚡ AI-Based Real-Time Electric Field Mapping")
st.caption("2-D line charges inside a grounded conducting box · "
           "trained surrogate vs. finite-difference Poisson solver")


@st.cache_resource
def load():
    return ea.load_surrogate(), ea.PoissonSolver()


sur, solver = load()

with st.sidebar:
    st.header("Charges")
    n = st.slider("Number of charges", 1, ea.KMAX, 2)
    defaults = [(0.30, 0.50, 0.9), (0.70, 0.50, -0.9), (0.50, 0.25, 0.6), (0.50, 0.75, -0.6)]
    pos = np.full((ea.KMAX, 2), 0.5)
    q = np.zeros(ea.KMAX)
    for i in range(n):
        st.subheader(f"Charge {i + 1}")
        dx, dy, dq = defaults[i]
        pos[i, 0] = st.slider("x", ea.POS_LO, ea.POS_HI, dx, 0.01, key=f"x{i}")
        pos[i, 1] = st.slider("y", ea.POS_LO, ea.POS_HI, dy, 0.01, key=f"y{i}")
        q[i] = st.slider("value (±)", -1.0, 1.0, dq, 0.05, key=f"q{i}")
    compare = st.checkbox("Compare with physics solver", value=True)
    st.caption("The model was trained on |q| in [0.3, 1.0]; values outside this range are extrapolation.")

p = torch.tensor(pos[None], dtype=torch.float32)
qq = torch.tensor(q[None], dtype=torch.float32)

with torch.no_grad():
    t0 = time.perf_counter()
    V_ai = sur(p, qq)[0]
    t_ai = (time.perf_counter() - t0) * 1e3

vlim = max(float(V_ai.abs().max()) * 0.8, 1e-6)
cols = st.columns(2 if compare else 1)
fig, ax = plt.subplots(figsize=(5, 5))
ea._plot_field(ax, V_ai, pos[:n], q[:n], "AI prediction", vlim)
cols[0].pyplot(fig)
cols[0].metric("AI inference time", f"{t_ai:.1f} ms")

if compare:
    t0 = time.perf_counter()
    V_true = torch.tensor(ea.solve_config(solver, p, qq))[0].float()
    t_s = (time.perf_counter() - t0) * 1e3
    fig2, ax2 = plt.subplots(figsize=(5, 5))
    ea._plot_field(ax2, V_true, pos[:n], q[:n], "Physics solver (truth)", vlim)
    cols[1].pyplot(fig2)
    rel = float((V_ai - V_true).norm() / V_true.norm().clamp_min(1e-9))
    cols[1].metric("Relative error of V (AI vs solver)", f"{rel * 100:.2f} %")
    cols[1].caption(f"Direct sparse solver time: {t_s:.2f} ms")