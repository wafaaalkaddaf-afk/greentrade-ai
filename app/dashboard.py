"""GreenTrade AI: eight-screen dashboard.

Run from the repository root with:
    python -m streamlit run app/dashboard.py

All forecasts use the frozen three-seed ensemble. Cost, renewable and carbon
outputs are illustrative scenarios, not verified business or compliance results.
"""


from __future__ import annotations


from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
root_path = str(ROOT)
if root_path in sys.path:
    sys.path.remove(root_path)
sys.path.insert(0, root_path)


import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app import core

st.set_page_config(page_title="GreenTrade AI", page_icon="⚡", layout="wide")

SCREENS = [
    "1. Overview",
    "2. Energy Forecast",
    "3. Energy Saving Simulator",
    "4. Carbon Analysis",
    "5. Reports",
    "6. Renewable Energy",
    "7. CBAM Calculator",
    "8. General Forecast",
]

GREY = "#444444"
RED = "#d1495b"
TEAL = "#2a9d8f"
GOLD = "#f4c95d"


# --------------------------------------------------------------------------- #
# Cached artifacts
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_model():
    return core.load_ensemble()


@st.cache_data(show_spinner=False)
def get_data():
    return core.load_sequences()


@st.cache_data(show_spinner=False)
def get_bundle():
    return core.build_forecast_bundle(get_model(), get_data())


@st.cache_data(show_spinner=False)
def get_emission_factor():
    return core.emission_factor(get_data())


@st.cache_data(show_spinner=False)
def get_three_seed_mae():
    return get_bundle()["seed_metrics"]


@st.cache_data(show_spinner=False)
def get_comparison_table():
    return core.comparison_table()


def get_uploaded_forecast(raw: bytes, timestamp_mode: str):
    # Do not put users' uploaded data in the shared Streamlit cache.
    return core.forecast_uploaded_csv(raw, get_model(), timestamp_mode)


# --------------------------------------------------------------------------- #
# Small shared pieces
# --------------------------------------------------------------------------- #
def day_label(index: int, bundle: dict) -> str:
    start = bundle["window_starts"][index]
    return f"{start:%a %d %b %Y}  -  MAE {bundle['per_window_mae'][index]:.1f} kWh"


def money(value: float) -> str:
    return f"{value:,.0f} KRW"


def render_figure(fig):
    st.pyplot(fig)
    plt.close(fig)


def profile_chart(values, stamps, title: str, actual=None, cap=None, bands=True,
                  after=None, ylabel="kWh per 15 minutes"):
    """The forecast profile, with the peak-tariff bands shaded."""
    fig, ax = plt.subplots(figsize=(11, 3.8))
    if bands:
        for i, (start, end) in enumerate(_band_spans(stamps, "peak")):
            ax.axvspan(start, end, color=GOLD, alpha=0.30, lw=0,
                       label="peak tariff band" if i == 0 else None)
    if actual is not None:
        ax.plot(stamps, actual, color=GREY, lw=1.6, label="Actual")
    ax.plot(stamps, values, color=RED, lw=1.8, label="Forecast (LSTM ensemble)")
    if after is not None:
        ax.plot(stamps, after, color=TEAL, lw=1.8, label="After the shift")
    if cap is not None:
        ax.axhline(cap, color=GREY, ls="--", lw=1.1, label="day's original peak interval")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(list(stamps[::12]))
    ax.set_xticklabels([s.strftime("%H:%M") for s in stamps[::12]])
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def _band_spans(stamps, band: str):
    """Contiguous spans in which the tariff band is `band`."""
    spans, start = [], None
    for i, stamp in enumerate(stamps):
        inside = core.tou_band(stamp) == band
        if inside and start is None:
            start = stamp
        if not inside and start is not None:
            spans.append((start, stamps[i]))
            start = None
    if start is not None:
        spans.append((start, stamps[-1] + pd.Timedelta(minutes=15)))
    return spans


def source_note(text: str):
    st.caption(text)


# --------------------------------------------------------------------------- #
# 1. Overview
# --------------------------------------------------------------------------- #
def screen_overview():
    bundle = get_bundle()
    ef = get_emission_factor()
    index = bundle["demo_index"]
    stamps = bundle["demo_stamps"]
    day = core.daily_business_layer(bundle["forecast"][index], stamps, ef["kg_per_kwh"])

    st.header("The plant's day at a glance")
    st.markdown(
        f"Forecast day **{stamps[0]:%A %d %B %Y}**, the 24 hours from "
        f"{stamps[0]:%H:%M} to {stamps[-1] + pd.Timedelta(minutes=15):%H:%M}, "
        f"taken from the held-out test split of the trained three-seed LSTM ensemble. "
        "It is the weekday with the median forecast error of the test weekdays, so it is a "
        "typical day rather than the best one."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Energy", f"{day['total_kwh']:,.0f} kWh")
    c2.metric("Estimated energy charge", money(day["cost_krw"]), help="Illustrative tariff assumption, not the actual bill")
    c3.metric("CO2", f"{day['kg_co2']:,.0f} kg", help=f"{ef['kg_per_kwh']:.4f} kg CO2 per kWh")
    c4.metric("Peak hour", f"{day['peak_hour']:02d}:00", help=f"{day['peak_hour_kwh']:,.0f} kWh in that hour")
    c5.metric("Peak 15-min demand", f"{day['peak_kw']:,.0f} kW")

    render_figure(
        profile_chart(
            bundle["forecast"][index],
            stamps,
            f"Forecast profile, {stamps[0]:%d %B %Y}  (peak {day['peak_hour']:02d}:00, "
            f"{day['peak_kw']:,.0f} kW)",
        )
    )

    st.markdown(
        f"- **Peak hour** {day['peak_hour']:02d}:00 with {day['peak_hour_kwh']:,.0f} kWh, "
        f"against a quietest hour of {day['trough_hour_kwh']:,.0f} kWh at {day['trough_hour']:02d}:00."
    )
    st.markdown(
        f"- **Peak 15-minute demand** {day['peak_kw']:,.0f} kW is the highest quarter-hour of the day "
        f"({day['peak_kw'] * 0.25:,.1f} kWh in 15 minutes x 4). The billing demand is set from peaks like this one."
    )
    st.markdown(
        f"- **Estimated average energy rate** {day['mean_price_krw']:,.0f} KRW/kWh, after the peak and off-peak bands "
        "are applied to the hours they fall in."
    )
    source_note(
        "Numbers: outputs/prepared_sequences.npz, outputs/scaler_parameters.npz, "
        "experiments/phase4/final_seed{42,43,44}.keras, and the illustrative tariff in app/core.py."
    )


# --------------------------------------------------------------------------- #
# 2. Energy Forecast
# --------------------------------------------------------------------------- #
def screen_forecast():
    bundle = get_bundle()
    three = get_three_seed_mae()

    st.header("24-hour forecast against actual")

    default = bundle["demo_index"]
    options = list(range(len(bundle["forecast"])))
    chosen = st.selectbox(
        "Test day",
        options,
        index=options.index(default),
        format_func=lambda i: day_label(i, bundle),
        help="53 non-overlapping 24-hour windows from the test split, 8 Nov - 31 Dec 2018.",
    )

    forecast = bundle["forecast"][chosen]
    actual = bundle["actual"][chosen]
    stamps = core.day_stamps(bundle["window_starts"][chosen])
    mae = float(bundle["per_window_mae"][chosen])

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE for this day", f"{mae:.1f} kWh", help="Mean absolute error per 15-minute interval")
    c2.metric("Forecast energy", f"{forecast.sum():,.0f} kWh")
    c3.metric("Actual energy", f"{actual.sum():,.0f} kWh")

    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(stamps, actual, color=GREY, lw=1.6, label="Actual")
    ax.plot(stamps, forecast, color=RED, lw=1.8, label="Forecast (LSTM ensemble)")
    ax.set_title(f"{stamps[0]:%A %d %B %Y} - forecast against actual (MAE {mae:.1f} kWh per 15 min)")
    ax.set_ylabel("kWh per 15 minutes")
    ax.set_xticks(list(stamps[::12]))
    ax.set_xticklabels([s.strftime("%H:%M") for s in stamps[::12]])
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    render_figure(fig)

    st.info(
        f"Served three-seed ensemble test MAE: **{bundle['mae']:.4f} kWh** (nonnegative forecasts). "
        f"Original raw ensemble MAE: **{bundle['raw_mae']:.4f} kWh**. "
        f"Individual-seed mean ± sample SD: **{three['mean']:.3f} ± {three['std']:.3f} kWh**. "
        f"{bundle['negative_steps_clipped']} negative ensemble predictions were floored at zero."
    )
    with st.expander("The three seeds, recomputed from the saved models"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Seed": [str(s) for s in three["per_seed"]],
                    "Test MAE (kWh)": list(three["per_seed"].values()),
                }
            ),
            hide_index=True,
        )
        st.caption(
            f"mean {three['mean']:.3f} kWh, standard deviation {three['std']:.3f} kWh. "
            "Computed here from experiments/phase4/final_seed42.keras, final_seed43.keras and final_seed44.keras."
        )

    # ---- model comparison -------------------------------------------------- #
    st.subheader("Model comparison")
    st.markdown(
        "The three recurrent models and the three baselines, all on the **same validation split** "
        "(53 non-overlapping 24-hour windows, 11 features, chronological 70/15/15). Because the split "
        "is the same, the numbers in one row can be read against the numbers in another."
    )
    table = get_comparison_table()
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "MAE (kWh)": st.column_config.NumberColumn(format="%.4f"),
            "RMSE (kWh)": st.column_config.NumberColumn(format="%.4f"),
            "R2": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    st.caption(
         "Values from the saved-artifact Adam rows (P3-006 to P3-008) and "
        "experiments/baseline_results_reproduced.csv. They are read, not recomputed."
    )

    st.subheader("Forecast your own consumption file")
    st.markdown("Use at least 96 consecutive 15-minute meter readings. The model uses the latest "
                "96 readings and the original training scalers to predict the following 24 hours.")
    st.download_button("Download example CSV", (core.REPO_ROOT / "data" / "demo_window.csv").read_bytes(),
                       file_name="demo_window.csv", mime="text/csv")
    timestamp_mode = st.selectbox("Timestamp format", ["auto", "normal", "uci"],
                                  help="Use UCI only for original UCI end-of-day midnight timestamps.")
    example = st.checkbox("Use included example")
    uploaded = st.file_uploader("Consumption CSV", type=["csv"])
    with st.expander("Required columns"):
        st.write(list(core.REQUIRED_COLUMNS))
    if uploaded is None and not example:
        return
    raw = uploaded.getvalue() if uploaded is not None else (core.REPO_ROOT / "data/demo_window.csv").read_bytes()
    try:
        with st.spinner("Validating readings and generating the forecast..."):
            result = get_uploaded_forecast(raw, timestamp_mode)
    except Exception as exc:
        st.error(f"No forecast created: {exc}")
        return
    stamps, forecast = result["stamps"], result["forecast"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows read", f"{result['rows_read']:,}")
    c2.metric("Forecast energy", f"{forecast.sum():,.1f} kWh")
    c3.metric("Forecast starts", f"{stamps[0]:%d %b %Y %H:%M}")
    render_figure(profile_chart(forecast, stamps, "Next 24 hours — forecast only", bands=False))
    st.download_button("Download forecast CSV",
                       pd.DataFrame({"date": stamps, "forecast_kWh": forecast}).to_csv(index=False),
                       file_name="greentrade_forecast.csv", mime="text/csv")
    st.caption("Future measurements are not provided, so an actual MAE cannot be computed. "
               "All other dashboard screens still use the bundled held-out test day.")


# --------------------------------------------------------------------------- #
# 3. Energy Saving Simulator
# --------------------------------------------------------------------------- #
def screen_simulator():
    bundle = get_bundle()
    ef = get_emission_factor()
    index = bundle["demo_index"]
    stamps = bundle["demo_stamps"]
    values = bundle["forecast"][index]

    st.header("Energy Saving Simulator")
    st.markdown(
        "This what-if assumes the same daily electricity use; only **when** it is used changes. "
        "Load moves out of the hours the tariff charges most into the hours it charges least. "
        "The same six scenarios the project designed are shown, and the slider adds your own share."
    )

    c1, c2 = st.columns([2, 1])
    share = c1.slider("Share of the movable load to move", 0, 100, int(st.session_state.get("saved_shift_pct", 50)), step=5,
                      help="The movable load is the energy inside the peak-tariff intervals of the day.") / 100.0
    mode = c2.radio("Distribution", ["spread", "concentrated"], index=int(st.session_state.get("saved_shift_mode", "spread") == "concentrated"), horizontal=True,
                    help="Spread: evenly over the off-peak intervals. Concentrated: into the off-peak "
                         "intervals with the most room, filled up to the day's original peak.")

    st.session_state["saved_shift_pct"] = round(share * 100)
    st.session_state["saved_shift_mode"] = mode
    table, context = core.scenario_table(values, stamps, ef["kg_per_kwh"], share=share, mode=mode)
    base = context["base"]

    st.subheader("Scenario comparison")
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Moved (kWh)": st.column_config.NumberColumn(format="%.1f"),
            "Cost (KRW)": st.column_config.NumberColumn(format="%,.0f"),
            "Saving (KRW)": st.column_config.NumberColumn(format="%,.0f"),
            "Saving (%)": st.column_config.NumberColumn(format="%.1f"),
            "CO2 (kg)": st.column_config.NumberColumn(format="%.1f"),
            "Peak (kW)": st.column_config.NumberColumn(format="%.1f"),
            "Daily energy (kWh)": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.caption(
        f"Day {stamps[0]:%A %d %B %Y}. Original peak 15-minute demand {context['original_peak_kw']:,.1f} kW; "
        f"movable load {context['movable_kwh']:,.1f} kWh in the peak-tariff intervals; "
        f"cap {context['cap_kwh']:,.1f} kWh per interval. The busiest peak hour is " +
        (f"{context['busiest_peak_hour']:02d}:00." if context["busiest_peak_hour"] is not None else "not present.")
    )

    st.markdown(
        "**Two rules every row holds, checked in code before the table is shown:** the daily energy stays "
        f"at {base['total_kwh']:,.1f} kWh, and no interval rises above the day's original peak of "
        f"{context['original_peak_kw']:,.1f} kW. If a row broke either rule the screen would refuse to "
        "render it rather than print it."
    )
    st.markdown(
        f"**CO2 is {base['kg_co2']:,.1f} kg in every row.** That is not a bug: the emission factor is one "
        "fixed training-input ratio, so the same kilowatt-hours carry the same kilograms wherever they are used. "
        "Only using less electricity, or a grid whose intensity changes by hour, would move this number."
    )

    st.subheader("Saving per scenario")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    labels = [s.split(". ", 1)[-1] for s in table["Scenario"]]
    savings = table["Saving (KRW)"].to_numpy()
    colors = [TEAL if "Your choice" in s else (GREY if i == 0 else RED) for i, s in enumerate(table["Scenario"])]
    bars = ax.barh(range(len(labels)), savings, color=colors)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Saving (KRW, energy charge only)")
    ax.set_title(f"Saving per scenario, {stamps[0]:%d %B %Y}")
    for bar, value, pct in zip(bars, savings, table["Saving (%)"]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                f" {value:,.0f} ({pct:.1f}%)", va="center", fontsize=8)
    ax.set_xlim(0, max(savings.max() * 1.35, 1))
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    render_figure(fig)

    st.subheader("What the shift does to the shape of the day")
    custom_label = table["Scenario"].iloc[-1]
    after = context["extras"][custom_label]["values"]
    render_figure(
        profile_chart(
            values,
            stamps,
            f"{custom_label}: {context['extras'][custom_label]['moved_kwh']:,.0f} kWh moved, "
            f"saving {table['Saving (KRW)'].iloc[-1]:,.0f} KRW",
            cap=context["cap_kwh"],
            after=after,
        )
    )

    st.warning(
        "Read the saving as an upper bound. The scenario assumes the load can leave the peak hours at all, "
        "and it prices only the KEPCO energy charge. The base charge on billing demand, the climate charge, "
        "the fuel-cost adjustment, the industry fund and VAT are excluded. This is not a bill prediction."
    )
    source_note("Scenarios: app/core.py, using the supplied illustrative tariff table (not independently verified).")


# --------------------------------------------------------------------------- #
# 4. Carbon Analysis
# --------------------------------------------------------------------------- #
def screen_carbon():
    bundle = get_bundle()
    ef = get_emission_factor()
    index = bundle["demo_index"]
    stamps = bundle["demo_stamps"]
    values = bundle["forecast"][index]
    day = core.daily_business_layer(values, stamps, ef["kg_per_kwh"])

    st.header("Carbon Analysis")
    st.markdown(
        "This screen covers **electricity-related emissions only**. Nothing here counts fuel burned on site, "
        "process emissions from the furnace, or the embodied emissions of raw materials."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Emission factor", f"{ef['kg_per_kwh']:.4f} kg CO2/kWh")
    c2.metric("The day's CO2", f"{day['kg_co2']:,.0f} kg", help=f"{day['kg_co2'] / 1000:,.2f} tCO2")
    c3.metric("Energy it came from", f"{day['total_kwh']:,.0f} kWh")

    st.subheader("How the training-data ratio is calculated")
    st.markdown(
        "The dataset carries its own `CO2(tCO2)` column next to `Usage_kWh`, so the factor does not have to be "
        "assumed from an outside source: it is the ratio between the CO2 those readings emitted and the energy "
        "they consumed. Overlapping training input windows are deduplicated; the numerator and denominator use the "
        "same timestamps. The last 96 training target-only rows are excluded because their CO2 is not in the inputs."
    )
    st.latex(
        r"\text{factor} = \frac{"
        + f"{ef['total_tco2']:,.2f}"
        + r"\ \text{tCO}_2 \times 1000}{"
        + f"{ef['total_kwh']:,.0f}"
        + r"\ \text{kWh}} = "
        + f"{ef['kg_per_kwh']:.4f}"
        + r"\ \text{kg CO}_2/\text{kWh}"
    )
    st.markdown(
        f"- CO2 over {ef['unique_rows']:,} unique training-input readings: **{ef['total_tco2']:,.2f} tCO2**\n"
        f"- Energy over the same readings: **{ef['total_kwh']:,.0f} kWh**\n"
        f"- Ratio: **{ef['kg_per_kwh']:.4f} kg CO2 per kWh**"
    )

    st.subheader("Why shifting load does not change it")
    st.markdown(
        "The factor is **one fixed training-data ratio**, not an hourly signal. Every kilowatt-hour in the day therefore "
        f"carries the same {ef['kg_per_kwh']:.4f} kg, no matter which hour it is used in. Move the whole evening peak into the "
        "night and the day's kilograms stay exactly where they were: only the money changes. A carbon saving "
        "from rescheduling would need a grid whose intensity differs by hour, and this project does not have "
        "that data."
    )
    st.markdown(
        f"That is why the simulator shows **{day['kg_co2']:,.1f} kg** for every scenario, and why the honest "
        "statement is that load shifting saves cost, not carbon."
    )

    st.info(
        "Scope: this ratio is derived from **this dataset's own CO2 column** over the available training inputs. It is not the Korean grid average, not a certified factor, and the repository's own "
        "design notes warn that the `CO2(tCO2)` unit should not be read as a verified grid-emissions factor. "
        "Treat it as this plant's recorded ratio."
    )


# --------------------------------------------------------------------------- #
# 5. Reports
# --------------------------------------------------------------------------- #
def screen_reports():
    bundle = get_bundle()
    ef = get_emission_factor()
    index = bundle["demo_index"]
    stamps = bundle["demo_stamps"]
    day = core.daily_business_layer(bundle["forecast"][index], stamps, ef["kg_per_kwh"])

    st.header("Reports")
    st.markdown(
        "Assemble the day's numbers, the scenario table and the metrics into one file, then download it. "
        "The text file is written for a person reading it; the CSV is the scenario table on its own, for a "
        "spreadsheet."
    )

    st.markdown(
        f"- Day: **{stamps[0]:%A %d %B %Y}**, 24 hours from {stamps[0]:%H:%M}\n"
        f"- Energy **{day['total_kwh']:,.1f} kWh**, cost **{money(day['cost_krw'])}**, "
        f"CO2 **{day['kg_co2']:,.1f} kg**, peak **{day['peak_kw']:,.1f} kW** at {day['peak_hour']:02d}:00\n"
        f"- Served ensemble test MAE **{bundle['mae']:.4f} kWh**, raw ensemble **{bundle['raw_mae']:.4f} kWh**\n"
        f"- Emission factor **{ef['kg_per_kwh']:.4f} kg CO2/kWh**"
    )

    st.markdown(
        "The download also carries the inputs used on the two calculator screens, with each one labelled as an "
        "assumption, so no number leaves this app without its assumptions attached."
    )

    if st.button("Assemble the report", type="primary"):
        share = st.session_state.get("saved_shift_pct", 50) / 100
        mode = st.session_state.get("saved_shift_mode", "spread")
        table, _ = core.scenario_table(bundle["forecast"][index], stamps, ef["kg_per_kwh"], share=share, mode=mode)
        pv_capacity = float(st.session_state.get("saved_pv_capacity", core.PV_DEFAULTS["capacity_kwp"]))
        pv_cf = float(st.session_state.get("saved_pv_cf", core.PV_DEFAULTS["capacity_factor"]))
        pv_self = float(st.session_state.get("saved_pv_self", core.PV_DEFAULTS["self_consume_share"]))
        cbam_output = float(st.session_state.get("saved_cbam_output", core.CBAM_DEFAULTS["annual_output_t"]))
        cbam_intensity = float(st.session_state.get("saved_cbam_intensity", core.CBAM_DEFAULTS["mwh_per_tonne"]))
        cbam_price = float(st.session_state.get("saved_cbam_price", core.CBAM_DEFAULTS["ets_price_eur"]))

        renewable = core.renewable_scenario(bundle["forecast"][index], stamps, ef["kg_per_kwh"],
                                            pv_capacity, pv_cf, pv_self)
        renewable.update({"capacity_kwp": pv_capacity, "capacity_factor": pv_cf,
                          "self_consume_share": pv_self})
        cbam = core.cbam_estimate(cbam_output, cbam_intensity, cbam_price, ef["kg_per_kwh"])
        cbam.update({"annual_output_t": cbam_output, "mwh_per_tonne": cbam_intensity,
                     "ets_price_eur": cbam_price})
        text = core.build_report_text(bundle, ef, table, share=share, mode=mode,
                                      renewable=renewable, cbam=cbam)
        st.session_state["report_text"] = text
        st.session_state["report_csv"] = table.to_csv(index=False)
        st.success("Report assembled. Download it below.")

    if "report_text" in st.session_state:
        st.subheader("Preview")
        st.text(st.session_state["report_text"])
        c1, c2 = st.columns(2)
        c1.download_button(
            "Download the summary (.txt)",
            data=st.session_state["report_text"],
            file_name=f"greentrade_summary_{stamps[0]:%Y%m%d}.txt",
            mime="text/plain",
        )
        c2.download_button(
            "Download the scenario table (.csv)",
            data=st.session_state["report_csv"],
            file_name=f"greentrade_scenarios_{stamps[0]:%Y%m%d}.csv",
            mime="text/csv",
        )
    else:
        st.caption("Nothing assembled yet - press the button above.")


# --------------------------------------------------------------------------- #
# 6. Renewable Energy
# --------------------------------------------------------------------------- #
def screen_renewable():
    bundle = get_bundle()
    ef = get_emission_factor()
    index = bundle["demo_index"]
    stamps = bundle["demo_stamps"]
    values = bundle["forecast"][index]

    st.header("Renewable Energy")
    st.markdown(
        "A what-if on solar output for this forecast day. **Every input below is an assumption you can "
        "move, not a measurement of this site.** The project has no irradiance data and no installed "
        "capacity, so the numbers are only as good as the assumptions you set here."
    )

    c1, c2, c3 = st.columns(3)
    capacity = c1.number_input("PV capacity (kWp)", min_value=1.0, max_value=5000.0,
                               value=float(st.session_state.get("saved_pv_capacity", core.PV_DEFAULTS["capacity_kwp"])), step=10.0,
                               key="pv_capacity",
                               help="Assumption, not a measurement. Sized against the day's peak demand "
                                    f"of {bundle['forecast'][index].max() * 4:,.0f} kW.")
    cf = c2.slider("Capacity factor", 0.05, 0.30, float(st.session_state.get("saved_pv_cf", core.PV_DEFAULTS["capacity_factor"])), step=0.01,
                   key="pv_cf",
                   help="Assumption, not a measurement: the share of 24 h the array would run at full output.")
    self_share = c3.slider("Share the plant can self-consume", 0.0, 1.0,
                           float(st.session_state.get("saved_pv_self", core.PV_DEFAULTS["self_consume_share"])), step=0.05,
                           key="pv_self",
                           help="Assumption: what is left is exported and not valued here.")
    st.caption(
        f"Defaults are assumptions, not measurements: {core.PV_DEFAULTS['capacity_kwp']:,.0f} kWp, "
        f"{core.PV_DEFAULTS['capacity_factor']:.0%} capacity factor, "
        f"{core.PV_DEFAULTS['self_consume_share']:.0%} self-consumed."
    )

    st.session_state["saved_pv_capacity"] = capacity
    st.session_state["saved_pv_cf"] = cf
    st.session_state["saved_pv_self"] = self_share
    result = core.renewable_scenario(values, stamps, ef["kg_per_kwh"], capacity, cf, self_share)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Generation", f"{result['generation_kwh']:,.0f} kWh", help="Capacity × 24 h × assumed capacity factor, capped at nameplate output")
    c2.metric("Self-consumed", f"{result['self_consumed_kwh']:,.0f} kWh")
    c3.metric("Share of the day's load", f"{result['coverage']:.0%}")
    c4.metric("CO2 avoided", f"{result['kg_co2_avoided']:,.0f} kg", help=f"at {ef['kg_per_kwh']:.4f} kg CO2/kWh")
    c5.metric("Money saved", money(result["krw_saved"]), help="Energy charge on the intervals it offsets")

    if result["nameplate_limited"]:
        st.caption("The assumed curve was capped at PV nameplate capacity; actual scenario generation is below the requested energy.")
    st.caption(
        f"Exported and not valued: {result['exported_kwh']:,.0f} kWh. Peak output {result['peak_generation_kw']:,.0f} kW. "
        + ("The plant's own load capped self-consumption below the share you set, because a kWh cannot be "
           "self-consumed in an interval where the plant is not using it." if result["load_capped"] else
           "The plant's load never capped self-consumption, so the share you set was fully used.")
    )

    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.fill_between(stamps, 0, result["profile"] / 0.25, color=GOLD, alpha=0.55, label="PV generation (kW, assumed shape)")
    ax.plot(stamps, values / 0.25, color=RED, lw=1.6, label="Plant load (kW, forecast)")
    ax.plot(stamps, (values - result["offset"]) / 0.25, color=TEAL, lw=1.4, label="Load left after self-consumption")
    ax.set_title(f"Assumed solar shape: zero before {core.SUN_UP_HOUR:.0f}:00 and after {core.SUN_DOWN_HOUR:.0f}:00, "
                 f"half-sine peaking at {core.SOLAR_PEAK_HOUR:.1f}:00")
    ax.set_ylabel("kW")
    ax.set_xticks(list(stamps[::12]))
    ax.set_xticklabels([s.strftime("%H:%M") for s in stamps[::12]])
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    render_figure(fig)

    st.subheader("How much the answer moves with the assumptions")
    rows = []
    for label, scale in (("capacity factor -3 points", cf - 0.03), ("your inputs", cf), ("capacity factor +3 points", cf + 0.03)):
        alt = core.renewable_scenario(values, stamps, ef["kg_per_kwh"], capacity, max(scale, 0.01), self_share)
        rows.append({
            "Case": label,
            "Capacity factor (%)": max(scale, 0.01) * 100.0,
            "Generation (kWh)": alt["generation_kwh"],
            "Self-consumed (kWh)": alt["self_consumed_kwh"],
            "Share of load (%)": alt["coverage"] * 100.0,
            "CO2 avoided (kg)": alt["kg_co2_avoided"],
            "Money saved (KRW)": alt["krw_saved"],
        })
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        column_config={
            "Capacity factor (%)": st.column_config.NumberColumn(format="%.0f"),
            "Generation (kWh)": st.column_config.NumberColumn(format="%,.0f"),
            "Self-consumed (kWh)": st.column_config.NumberColumn(format="%,.0f"),
            "Share of load (%)": st.column_config.NumberColumn(format="%.0f"),
            "CO2 avoided (kg)": st.column_config.NumberColumn(format="%,.0f"),
            "Money saved (KRW)": st.column_config.NumberColumn(format="%,.0f"),
        },
    )

    st.info(
        "**This is a what-if, not the plant's measured solar potential.** It uses no irradiance data: the "
        "generation curve is a half-sine whose hours and peak are assumptions printed on the chart, and the "
        "daily energy comes from the capacity and capacity factor you set, capped at nameplate output. A real study needs the site's "
        "measured solar resource, the installed capacity, the capex and the tariff paid for exported "
        "electricity. The money saved is the KEPCO energy charge on the intervals the solar output offsets."
    )


# --------------------------------------------------------------------------- #
# 7. CBAM Calculator
# --------------------------------------------------------------------------- #
def screen_cbam():
    ef = get_emission_factor()

    st.header("CBAM Calculator")
    st.error(
        "**Electricity component of embedded emissions only.** Process emissions, precursors, free "
        "allocation, the product benchmark and the CN code are **not** modelled. The figure below is "
        "indicative, it is **not a compliance calculation**, and it is **not a CBAM cost for the plant**."
    )

    c1, c2, c3 = st.columns(3)
    output = c1.number_input("Annual steel output (tonnes)", min_value=1.0, max_value=10_000_000.0,
                             value=float(st.session_state.get("saved_cbam_output", core.CBAM_DEFAULTS["annual_output_t"])), step=1000.0,
                             key="cbam_output", help="Assumption. This project has no production data.")
    intensity = c2.number_input("Electricity per tonne (MWh/t)", min_value=0.01, max_value=20.0,
                                value=float(st.session_state.get("saved_cbam_intensity", core.CBAM_DEFAULTS["mwh_per_tonne"])), step=0.05,
                                key="cbam_intensity", help="Assumption. Not measured anywhere in this project.")
    price = c3.number_input("EU ETS certificate price (EUR/tCO2)", min_value=0.0, max_value=500.0,
                            value=float(st.session_state.get("saved_cbam_price", core.CBAM_DEFAULTS["ets_price_eur"])), step=5.0,
                            key="cbam_price",
                            help="Assumption you set, not a live quote. Check the current EUA price before quoting a figure.")
    st.caption(
        f"Defaults are assumptions: {core.CBAM_DEFAULTS['annual_output_t']:,.0f} t/year, "
        f"{core.CBAM_DEFAULTS['mwh_per_tonne']:.2f} MWh/t, {core.CBAM_DEFAULTS['ets_price_eur']:,.0f} EUR/tCO2. "
        f"The grid factor is fixed at {ef['kg_per_kwh']:.4f} kg CO2/kWh, derived from the dataset's own CO2 column "
        "and shown on the Carbon Analysis screen."
    )

    st.session_state["saved_cbam_output"] = output
    st.session_state["saved_cbam_intensity"] = intensity
    st.session_state["saved_cbam_price"] = price
    result = core.cbam_estimate(output, intensity, price, ef["kg_per_kwh"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Electricity per tonne", f"{result['kwh_per_tonne']:,.0f} kWh/t")
    c2.metric("Emissions per tonne", f"{result['tco2_per_tonne']:.4f} tCO2/t", help="Electricity only")
    c3.metric("Total electricity emissions", f"{result['total_tco2']:,.0f} tCO2/yr")
    c4.metric("Indicative cost at that price", f"EUR {result['total_eur']:,.0f}", help=f"EUR {result['eur_per_tonne']:,.1f} per tonne")

    st.markdown(
        f"- {result['kwh_per_tonne']:,.0f} kWh per tonne x {ef['kg_per_kwh']:.4f} kg CO2/kWh = "
        f"**{result['tco2_per_tonne']:.4f} tCO2 per tonne** (electricity only)\n"
        f"- x {output:,.0f} t/year = **{result['total_tco2']:,.1f} tCO2 per year**\n"
        f"- x EUR {price:,.2f}/tCO2 = **EUR {result['total_eur']:,.0f} per year**, "
        f"or EUR {result['eur_per_tonne']:,.1f} per tonne of steel"
    )

    st.warning(
        "This is an illustrative electricity-emissions valuation at the assumed carbon price, not an "
        "estimate of a CBAM obligation. Production, process emissions and verified product data are not available."
    )
    st.caption("Every input on this screen is an assumption you set; the factor is an estimate derived from the training inputs.")


# --------------------------------------------------------------------------- #
# Navigation
# --------------------------------------------------------------------------- #
def screen_general():
    from app.general_ui import render

    render()


def main():
    requested = st.query_params.get("screen", SCREENS[0])
    index = SCREENS.index(requested) if requested in SCREENS else 0

    with st.sidebar:
        st.title("GreenTrade AI")
        st.caption("Electricity forecasting for a steel plant")
        choice = st.radio("Screen", SCREENS, index=index)
        st.divider()
        st.caption(
            "Built from the committed artifacts of this repository. Screens 1-5 use held-out forecasts and illustrative scenario assumptions; "
            "screens 6 and 7 are illustrative what-if calculators. Screen 8 supports new sites with only timestamp and consumption."
        )

    if choice != requested:
        st.query_params["screen"] = choice

    screens = {
        SCREENS[0]: screen_overview,
        SCREENS[1]: screen_forecast,
        SCREENS[2]: screen_simulator,
        SCREENS[3]: screen_carbon,
        SCREENS[4]: screen_reports,
        SCREENS[5]: screen_renewable,
        SCREENS[6]: screen_cbam,
        SCREENS[7]: screen_general,
    }
    screens[choice]()


main()
