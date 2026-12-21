"""Streamlit demo for GreenTrade AI 96-step electricity forecasts."""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import predict_frame


st.set_page_config(
    page_title="GreenTrade AI",
    page_icon=":material/bolt:",
    layout="wide",
)
st.title("GreenTrade AI")
mode = st.radio("Forecast model", ["General (any compatible meter)", "Specialized steel LSTM"], horizontal=True)
if mode.startswith("General"):
    if __package__:
        from .general_ui import render
    else:
        from general_ui import render
    render()
    st.stop()

st.caption("Forecast the next 24 hours of steel-plant electricity use.")

with st.sidebar:
    st.subheader("Forecast input")
    st.caption("Use 96 raw observations (24 hours).")
    uploaded = st.file_uploader(
        "Upload CSV",
        type=["csv"],
    )
    st.caption("Upload raw UCI or conventional chronological meter readings.")
    timestamp_mode = st.selectbox("Timestamp format", ["Auto-detect", "Raw UCI (midnight quirk)", "Normal timestamps"])
    timestamp_mode = {"Auto-detect": None, "Raw UCI (midnight quirk)": False, "Normal timestamps": True}[timestamp_mode]
    if st.button("Show test failure example", icon=":material/troubleshoot:"):
        worst = pd.read_csv(ROOT / "experiments" / "test_worst_20.csv").iloc[0]
        st.warning(
            f"Window {int(worst['window_index'])}: {worst['failure_category']} "
            f"(actual peak {worst['actual_peak_kWh']:.2f} kWh; "
            f"predicted peak {worst['predicted_peak_kWh']:.2f} kWh).",
            icon=":material/warning:",
        )

if uploaded is None:
    st.info("Upload a CSV containing at least 96 consecutive raw observations.")
else:
    raw = pd.read_csv(uploaded)
    if len(raw) < 96:
        st.error("The CSV must contain at least 96 rows.")
    else:
        if st.button("Generate 24-hour forecast", type="primary", icon=":material/analytics:"):
            try:
                result = predict_frame(raw, timestamps_adjusted=timestamp_mode)
            except Exception as exc:
                st.error(str(exc))
            else:
                values = result["forecast_kWh"]
                with st.container(horizontal=True):
                    st.metric(
                        "Highest forecast",
                        f"{result['peak_kWh']:.2f} kWh",
                        border=True,
                        chart_data=values,
                        chart_type="line",
                    )
                    st.metric(
                        "Predicted peak step",
                        f"{result['peak_step']} / 96",
                        border=True,
                    )
                    st.metric(
                        "Inference time",
                        f"{result['inference_time_ms']:.3f} ms",
                        border=True,
                    )

                forecast = pd.DataFrame({
                    "15-minute step": range(1, 97),
                    "Forecast (kWh)": values,
                })
                with st.container(border=True):
                    st.subheader("Next 24-hour forecast")
                    st.line_chart(
                        forecast,
                        x="15-minute step",
                        y="Forecast (kWh)",
                        x_label="15-minute step",
                        y_label="Forecast (kWh)",
                    )
                st.caption(result["model"] + " • " + result["postprocessing"])
                if result["negative_steps_clipped"]:
                    st.caption(f"Floored {result['negative_steps_clipped']} negative forecast steps at zero.")
                st.caption(result["confidence"])
