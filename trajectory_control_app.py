
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib

st.set_page_config(page_title="Real-Time Borehole Trajectory Control", layout="wide")
st.title("🕳️ Real‑Time Borehole Trajectory Control Dashboard")

@st.cache_resource
def load_model():
    return joblib.load('rf_trajectory_model.pkl')

model = load_model()

st.sidebar.header("⚙️ Simulation Parameters")
n_points = st.sidebar.slider("Number of depth steps", 20, 200, 50)
threshold = st.sidebar.slider("Correction threshold (degrees)", 0.1, 2.0, 0.5, 0.1)
correction_step = st.sidebar.slider("Correction step size (degrees)", 0.05, 0.5, 0.2, 0.05)

# Generate synthetic wellbore data
np.random.seed(42)
depths = np.linspace(0, 1000, n_points)
planned_inclination = np.linspace(0, 60, n_points)
inclination = planned_inclination + np.random.normal(0, 0.8, n_points)
azimuth = 90 + np.random.normal(0, 0.5, n_points)
data = pd.DataFrame({'Depth': depths, 'Inclination': inclination, 'Azimuth': azimuth})

def simulate_control(threshold, correction_step):
    # Without control
    current_inc = data['Inclination'].iloc[0]
    raw_deviations = []
    for i in range(1, len(data)):
        pred = model.predict([[current_inc, data['Azimuth'].iloc[i]]])[0]
        raw_deviations.append(abs(pred - planned_inclination[i]))
        current_inc = pred
    # With control
    current_inc = data['Inclination'].iloc[0]
    ctrl_deviations = []
    corrections = 0
    for i in range(1, len(data)):
        pred = model.predict([[current_inc, data['Azimuth'].iloc[i]]])[0]
        dev = pred - planned_inclination[i]
        if abs(dev) > threshold:
            corrections += 1
            pred -= correction_step if dev > 0 else -correction_step
        ctrl_deviations.append(abs(pred - planned_inclination[i]))
        current_inc = pred
    return np.mean(raw_deviations), np.mean(ctrl_deviations), ((np.mean(raw_deviations)-np.mean(ctrl_deviations))/np.mean(raw_deviations))*100, corrections

raw_avg, ctrl_avg, improvement, corrections = simulate_control(threshold, correction_step)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Deviation (No Control)", f"{raw_avg:.3f}°")
col2.metric("Deviation (With Control)", f"{ctrl_avg:.3f}°")
col3.metric("Improvement", f"{improvement:.1f}%")
col4.metric("Corrections", f"{corrections} of {len(data)-1}")

# 3D Plot
coords = {'X': depths * np.sin(np.radians(inclination)) * np.cos(np.radians(azimuth)),
          'Y': depths * np.sin(np.radians(inclination)) * np.sin(np.radians(azimuth)),
          'Z': depths}
fig = go.Figure(data=go.Scatter3d(x=coords['X'], y=coords['Y'], z=coords['Z'], mode='lines', line=dict(color='red', width=4)))
fig.update_layout(scene=dict(xaxis_title='Easting (ft)', yaxis_title='Northing (ft)', zaxis_title='Depth (ft)'), height=600)
st.plotly_chart(fig, use_container_width=True)
st.success("✅ Real‑time control simulation complete!")
