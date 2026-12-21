"""Shared UI for independent general forecasting. No TensorFlow required."""
from pathlib import Path
import io
import pandas as pd
import streamlit as st
from src.generalization import predict_general, ROOT

def _guess(cols, choices, fallback=0):
    lower={c.lower():i for i,c in enumerate(cols)}
    return next((lower[c.lower()] for c in choices if c.lower() in lower),fallback)

def render():
    st.header("General electricity forecast")
    st.caption("Train once across companies; forecast a new meter using only timestamps and electricity readings.")
    summary = pd.read_csv(ROOT / "experiments/generalization/summary.csv")
    held = summary[summary.evaluation=="external_unseen"].set_index("model")
    a,b,c=st.columns(3)
    a.metric("Unseen companies tested",int(held.loc["shared_general","sites"]))
    b.metric("Mean per-site MAE",f"{held.loc['shared_general','macro_mae_kWh']:.2f} kWh")
    c.metric("Mean per-site WAPE",f"{held.loc['shared_general','macro_wape_pct']:.2f}%")
    st.caption("Independent company holdout: metrics are equally weighted across six sites, with errors per 15-minute interval. Five of six improved relative to yesterday's profile.")
    with st.expander("Generalization evaluation and baseline comparison"):
        st.dataframe(summary,hide_index=True)
        st.dataframe(pd.read_csv(ROOT/"experiments/generalization/per_site_metrics.csv").query("split == 'test'"), hide_index=True)
        st.caption("The original specialized LSTM is still recommended for the original six-channel steel dataset. New sites must be validated with their own actual readings.")
    demo=ROOT/"data/general_demo.csv"
    st.download_button("Download two-column example",demo.read_bytes(),"general_demo.csv","text/csv")
    use_demo=st.checkbox("Use real German industrial demo")
    uploaded=st.file_uploader("Upload a meter CSV",type=["csv"],key="general_upload")
    if uploaded is None and not use_demo:
        st.info("Provide at least 24 consecutive hours of meter readings. No CO₂, reactive-power or power-factor columns are required.")
        return
    try:
        frame=pd.read_csv(io.BytesIO(uploaded.getvalue() if uploaded is not None else demo.read_bytes()),sep=None,engine="python")
        if len(frame.columns)<2:
            raise ValueError("CSV needs a timestamp and a consumption column.")
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        return
    cols=list(frame.columns)
    d=st.selectbox("Date/timestamp column",cols,index=_guess(cols,["timestamp","date","datetime","time","Datum"]))
    split_time=st.checkbox("Date and time are in separate columns")
    if split_time:
        opts=[c for c in cols if c!=d]
        t=st.selectbox("Time column",opts,index=_guess(opts,["Uhrzeit","time"]))
        frame=frame.copy()
        combined="__greentrade_timestamp__"
        frame[combined]=frame[d].astype(str)+" "+frame[t].astype(str)
        exclude={d,t}
        d=combined
    else:
        exclude={d}
    opts=[c for c in cols if c not in exclude]
    if not opts:
        st.error("Select a consumption column.")
        return
    energy=st.selectbox("Consumption column (one meter)",opts,index=_guess(opts,["energy_kWh","Usage_kWh","consumption","kWh","power_kW","kW","load"]))
    unit=st.radio("Measurement unit",["kWh","kW"],horizontal=True,help="kWh = energy per interval, kW = mean power within each interval.")
    label=st.radio("Timestamp labels",["end","start"],horizontal=True)
    dayfirst=st.radio("Non-ISO dates",["Day/month/year","Month/day/year"],horizontal=True)=="Day/month/year"
    uci=st.checkbox("Raw UCI steel timestamps (special midnight convention)")
    if st.button("Generate next 24-hour forecast",type="primary",key="general_run"):
        try:
            result=predict_general(frame,d,energy,unit,label,dayfirst,uci)
        except Exception as exc:
            st.error(f"Forecast not created: {exc}")
            return
        for note in result["notes"]:
            st.warning(note)
        out=pd.DataFrame({"date":result["timestamps"],"forecast_kWh":result["forecast_kWh"]})
        for k in ("empirical_lower_kWh", "empirical_upper_kWh"):
            if k in result:
                out[k] = result[k]
        a,b,c=st.columns(3)
        a.metric("Forecast energy",f"{result['total_kWh']:.2f} kWh")
        b.metric("Peak interval average",f"{result['peak_average_kW']:.2f} kW")
        c.metric("Forecast intervals",f"{len(out)} × {result['interval_minutes']} min")
        st.line_chart(out,x="date",y=[c for c in out.columns if c != "date"])
        st.dataframe(out,hide_index=True)
        st.download_button("Download forecast",out.to_csv(index=False),"general_forecast.csv","text/csv")
        st.caption(result["confidence"])
