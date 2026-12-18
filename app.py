"""Local Royal Hope capacity dashboard. Developed with OpenAI Codex assistance."""

from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from math import ceil, floor

from capacity_dss import (
    MISSED_PRESSURE_COST,
    OTHER_REVIEW_COST,
    PRESSURE_RATE,
    calibrate_bed_uncertainty,
    capacity_decision,
    compare_policies,
    explain_next_day,
    forecast_accuracy,
    forecast_next_day,
    load_sitrep,
    occupied_forecast,
    rolling_forecasts,
    rescore_policies,
    select_rule,
)


SOURCE = Path(__file__).with_name("Royal_Hope_Hospital_Daily_Sitrep.csv")
BANNER = Path(__file__).parent / "assets" / "hospital.webp"


def load_dashboard(source):
    data = load_sitrep(source)
    features, development_dates, test_dates, forecasts = rolling_forecasts(data)
    planned = data["beds_open"].shift()
    pressure = data["occupancy_pct"] >= 100 * PRESSURE_RATE
    rule = select_rule(forecasts, development_dates, planned, pressure).iloc[0]
    method, rate = rule["Method"], float(rule["Review threshold"])
    date, ridge, estimates = forecast_next_day(data, features)
    uncertainty = calibrate_bed_uncertainty(data, forecasts, method, development_dates, test_dates)
    historical = pd.DataFrame({
        "Observed": data.loc[test_dates, "beds_occupied"],
        "Decision forecast": occupied_forecast(forecasts, method, test_dates),
        "Review trigger": planned.loc[test_dates] * rate,
        "Pressure threshold": data.loc[test_dates, "beds_open"] * PRESSURE_RATE,
    })
    alerts = [
        capacity_decision(beds, capacity, rate, PRESSURE_RATE).review
        for beds, capacity in zip(historical["Decision forecast"], planned.loc[test_dates])
    ]
    historical["Missed pressure day"] = pressure.loc[test_dates] & ~pd.Series(
        alerts, index=test_dates
    )
    return {
        "date": date,
        "last_sitrep": data.index[-1],
        "default_capacity": int(data["beds_open"].iloc[-1]),
        "method": method,
        "rate": rate,
        "attendances": ridge["attendances"],
        "occupied_beds": estimates[method],
        "history": historical,
        "policy_scores": compare_policies(forecasts, test_dates, planned, pressure, method, rate),
        "accuracy": forecast_accuracy(data, forecasts, test_dates),
        "uncertainty": uncertainty,
        "explanations": {
            target: explain_next_day(data, features, target)
            for target in ("attendances", "beds_occupied")
        },
    }


def backtest_chart(history):
    series = ["Observed", "Decision forecast", "Review trigger", "Pressure threshold"]
    chart_data = (
        history[series].rename_axis("Date").reset_index()
        .melt(id_vars="Date", var_name="Series", value_name="Occupied beds")
    )
    lines = alt.Chart(chart_data).mark_line(strokeWidth=2).encode(
        x=alt.X("Date:T", axis=alt.Axis(format="%d %b")),
        y=alt.Y("Occupied beds:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=alt.Scale(
            domain=series, range=["#243a51", "#007d83", "#a15c15", "#896383"],
        ), legend=alt.Legend(title=None, orient="bottom")),
        strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(
            domain=series, range=[[1, 0], [6, 3], [2, 3], [8, 4, 2, 4]],
        ), legend=None),
        tooltip=[
            alt.Tooltip("Date:T", format="%d %b %Y"),
            alt.Tooltip("Series:N"),
            alt.Tooltip("Occupied beds:Q", format=".1f"),
        ],
    )
    misses = history.loc[history["Missed pressure day"]].rename_axis("Date").reset_index()
    markers = alt.Chart(misses).mark_point(
        shape="diamond", filled=True, size=95, color="#b62432", stroke="white", strokeWidth=1,
    ).encode(
        x="Date:T",
        y=alt.Y("Observed:Q", title="Occupied beds"),
        tooltip=[
            alt.Tooltip("Date:T", format="%d %b %Y"),
            alt.Tooltip("Observed:Q", title="Observed occupied beds"),
            alt.Tooltip("Decision forecast:Q", format=".1f"),
        ],
    )
    return (lines + markers).properties(height=340)


def scenario_chart(base_occupancy, scenario_occupancy, review_rate):
    labels = ["Base forecast", "Selected scenario"]
    values = pd.DataFrame({
        "Case": labels,
        "Occupancy": [base_occupancy, scenario_occupancy],
    })
    thresholds = pd.DataFrame([
        {"Case": case, "Threshold": name, "Occupancy": value}
        for case in labels
        for name, value in [
            ("Review trigger", review_rate), ("Planning target", PRESSURE_RATE),
            ("Staffed capacity", 1.0),
        ]
    ])
    upper_limit = max(1.12, base_occupancy * 1.15, scenario_occupancy * 1.15)
    axis = alt.X(
        "Occupancy:Q", title="Projected occupancy",
        axis=alt.Axis(format=".0%", tickCount=6, labelOverlap=True),
        scale=alt.Scale(domain=[0, upper_limit], nice=False),
    )
    rows = alt.Y("Case:N", sort=labels, title=None,
                 scale=alt.Scale(domain=labels, paddingInner=0.35),
                 axis=alt.Axis(labelLimit=160, labelPadding=12, labelFontSize=12))
    bars = alt.Chart(values).mark_bar(size=24, cornerRadiusEnd=4).encode(
        x=axis,
        y=rows,
        color=alt.Color("Case:N", scale=alt.Scale(
            domain=labels, range=["#8ea5b8", "#007d83"],
        ), legend=None),
        tooltip=["Case:N", alt.Tooltip("Occupancy:Q", format=".1%")],
    )
    rules = alt.Chart(thresholds).mark_tick(orient="vertical", size=42, thickness=3).encode(
        x=axis, y=rows,
        color=alt.Color("Threshold:N", scale=alt.Scale(
            domain=["Review trigger", "Planning target", "Staffed capacity"],
            range=["#a15c15", "#896383", "#243a51"],
        ), legend=None),
        tooltip=["Threshold:N", alt.Tooltip("Occupancy:Q", format=".0%")],
    )
    annotations = alt.Chart(values).mark_text(
        align="right", dx=-8, fontWeight="bold", color="white", fontSize=13,
    ).encode(x=axis, y=rows, text=alt.Text("Occupancy:Q", format=".1%"))
    return (bars + rules + annotations).resolve_scale(color="independent").properties(height=180)


def demand_curve(base_beds, capacity, selected_shock, review_rate):
    upper = max(80, selected_shock)
    shocks = list(range(upper + 1))
    points = pd.DataFrame({
        "Extra occupied beds": shocks,
        "Projected occupancy": [(base_beds + shock) / capacity for shock in shocks],
    })
    thresholds = pd.DataFrame({
        "Threshold": ["Review trigger", "Planning target"],
        "Projected occupancy": [review_rate, PRESSURE_RATE],
    })
    lower_limit = min(points["Projected occupancy"].min(), review_rate) - 0.015
    upper_limit = max(points["Projected occupancy"].max(), PRESSURE_RATE) + 0.015
    x = alt.X("Extra occupied beds:Q", title="Additional occupied beds",
              scale=alt.Scale(domain=[0, upper], nice=False))
    y = alt.Y("Projected occupancy:Q", axis=alt.Axis(format=".0%"),
              scale=alt.Scale(domain=[max(0, lower_limit), upper_limit], nice=False))
    line = alt.Chart(points).mark_line(color="#007D83", strokeWidth=3).encode(x=x, y=y)
    selected = alt.Chart(points.loc[points["Extra occupied beds"].eq(selected_shock)]).mark_point(
        size=120, filled=True, color="#007D83", stroke="white", strokeWidth=2,
    ).encode(x=x, y=y, tooltip=[
        "Extra occupied beds:Q", alt.Tooltip("Projected occupancy:Q", format=".1%"),
    ])
    guides = alt.Chart(thresholds).mark_rule(strokeDash=[5, 4], strokeWidth=2).encode(
        y=y,
        color=alt.Color("Threshold:N",
                        scale=alt.Scale(domain=["Review trigger", "Planning target"],
                                        range=["#A15C15", "#896383"]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Threshold:N", alt.Tooltip("Projected occupancy:Q", format=".0%")],
    )
    return (line + guides + selected).properties(height=230)


def policy_chart(scores, total_days):
    labels = {
        "Frozen rule": "Model alert",
        "Always review": "Review every day",
        "Routine monitoring only": "Routine monitoring",
    }
    columns = ["Pressure days flagged", "Other days flagged", "Pressure days missed", "Other days unflagged"]
    comparison = scores.assign(**{
        "Other days unflagged": total_days - scores["Total reviews"] - scores["Pressure days missed"],
    })[columns].rename(index=labels).rename_axis("Policy").reset_index()
    comparison = comparison.melt(id_vars="Policy", var_name="Outcome", value_name="Days")
    comparison["Order"] = comparison["Outcome"].map({name: i for i, name in enumerate(columns)})
    comparison = comparison.sort_values(["Policy", "Order"])
    comparison["Midpoint"] = comparison.groupby("Policy")["Days"].cumsum() - comparison["Days"] / 2
    base = alt.Chart(comparison).encode(
        y=alt.Y("Policy:N", title=None, sort=list(labels.values()),
                axis=alt.Axis(labelLimit=160, labelPadding=10)),
        x=alt.X("Days:Q", stack="zero", title="Days in test period",
                scale=alt.Scale(domain=[0, total_days]), axis=alt.Axis(tickMinStep=1)),
        order=alt.Order("Order:Q", sort="ascending"),
    )
    bars = base.mark_bar(size=28).encode(
        color=alt.Color("Outcome:N", sort=columns,
                        scale=alt.Scale(domain=columns, range=["#007D83", "#A15C15", "#B62432", "#526B81"]),
                        legend=None),
        tooltip=["Policy:N", "Outcome:N", "Days:Q"],
    )
    text_labels = base.mark_text(color="white", fontWeight="bold").encode(
        x=alt.X("Midpoint:Q", title="Days in test period",
                scale=alt.Scale(domain=[0, total_days])), text=alt.condition(
            alt.datum.Days > 0, alt.Text("Days:Q", format="d"), alt.value("")),
    )
    return (bars + text_labels).properties(height=210)


def accuracy_chart(accuracy):
    chart_data = accuracy.rename_axis("Method").reset_index()
    ordered = chart_data.sort_values("Occupied-bed MAE")["Method"].tolist()
    chart = alt.Chart(chart_data).encode(
        y=alt.Y("Method:N", title=None, sort=ordered, axis=alt.Axis(labelLimit=180)),
        x=alt.X("Occupied-bed MAE:Q", title="Average absolute error (beds)",
                scale=alt.Scale(domainMin=0, nice=True)),
        tooltip=["Method:N", alt.Tooltip("Attendance MAE:Q", format=".2f"),
                 alt.Tooltip("Occupied-bed MAE:Q", format=".2f")],
    )
    bars = chart.mark_bar(size=26, cornerRadiusEnd=3).encode(
        color=alt.condition(alt.datum.Method == "Ridge regression", alt.value("#007D83"),
                            alt.value("#90A4B5")),
    )
    labels = chart.mark_text(align="right", dx=-7, color="white", fontWeight="bold").encode(
        text=alt.Text("Occupied-bed MAE:Q", format=".2f"),
    )
    return (bars + labels).properties(height=210)


def cost_chart(scores):
    costs = scores["Decision cost"].rename(index={
        "Frozen rule": "Model alert", "Always review": "Review every day",
        "Routine monitoring only": "Routine monitoring",
    }).rename_axis("Policy").reset_index()
    best = costs["Decision cost"].min()
    base = alt.Chart(costs).encode(
        y=alt.Y("Policy:N", sort=alt.SortField("Decision cost", order="ascending"), title=None),
        x=alt.X("Decision cost:Q", title="Illustrative cost points"),
        tooltip=["Policy:N", "Decision cost:Q"],
    )
    bars = base.mark_bar(size=27, cornerRadiusEnd=3).encode(
        color=alt.condition(alt.datum["Decision cost"] == best,
                            alt.value("#007D83"), alt.value("#90A4B5")),
    )
    return bars.properties(height=155)


st.set_page_config(page_title="Royal Hope | Bed Capacity Planner", page_icon="🏥", layout="wide")
photo = ""
if BANNER.is_file():
    encoded_banner = b64encode(BANNER.read_bytes()).decode("ascii")
    photo = f", url('data:image/webp;base64,{encoded_banner}')"
st.html(f"""
    <style>
      .capacity-hero {{
        margin-bottom: 0;
        padding: 1.25rem 1.75rem;
        min-height: 7rem;
        display: flex;
        flex-direction: column;
        justify-content: center;
        border-radius: .85rem;
        color: white;
        background-color: #123b46;
        background-image: linear-gradient(90deg,#0b2833 0%,#102d39ee 42%,#102d397d 100%){photo};
        background-size: cover;
        background-position: center;
      }}
      .capacity-hero h1 {{color: white; margin: .25rem 0 .55rem; padding: 0;
        font-size: clamp(1.7rem, 3.4vw, 2.65rem); line-height: 1.07; letter-spacing: -.035em;}}
      .capacity-hero p {{margin: 0; max-width: 37rem; color: #f4faf9;}}
      .capacity-hero .hospital {{font-size: .9rem; font-weight: 700; color: #bbede5;}}
      [data-testid="stMainBlockContainer"] {{
        padding-top: 3rem; padding-bottom: 2rem; max-width: 1480px;
      }}
      [data-testid="stMetric"] {{
        border: 1px solid rgba(0,125,131,.25);
        border-radius: .8rem;
        padding: .7rem .9rem;
        min-height: 6rem;
        background: rgba(0,125,131,.035);
      }}
      [data-testid="stMetricLabel"] p {{white-space: normal;}}
      [data-testid="stMetricValue"] {{font-variant-numeric: tabular-nums;}}
      [data-testid="stMetricValue"] > div {{font-size: clamp(1.5rem, 2.5vw, 2.2rem);}}
      [data-testid="stTabs"] [role="tab"] {{font-weight: 650; min-height: 2.75rem; padding-inline: 1rem;}}
      .decision-summary {{padding: 1rem 1.25rem; border-radius: .85rem;
        background: #e9f6f2; color: #14584d; border: 1px solid #b5ded2;
        display: flex; align-items: center; justify-content: space-between; gap: 1rem; flex-wrap: wrap;}}
      .decision-summary.review {{background: #fff3df; color: #79440c; border-color: #eac898;}}
      .decision-summary.high-pressure {{background: #fce9dc; color: #8c420d; border-color: #efc3a7;}}
      .decision-summary.critical {{background: #fbe5e6; color: #96242f; border-color: #edb2b6;}}
      .decision-summary p {{margin: .28rem 0 0; color: inherit; font-size: .9rem;}}
      .decision-summary strong {{font-size: clamp(1.25rem, 2.2vw, 1.75rem); line-height: 1.2;}}
      .decision-summary .decision-target {{font-size: .88rem; text-align: right; font-weight: 650;}}
      .data-strip {{display: flex; flex-wrap: wrap; gap: .5rem 1.2rem; font-size: .85rem; color: inherit;}}
      .data-strip span {{opacity: .85;}}
      .data-strip b {{font-weight: 650;}}
      .capacity-legend {{display: flex; flex-wrap: wrap; gap: .5rem 1.5rem;
        align-items: center; font-size: .85rem; margin: .1rem 0 .3rem;}}
      .capacity-legend span {{display: inline-flex; align-items: center; gap: .4rem;}}
      .capacity-legend i {{width: .8rem; height: .8rem; border-radius: .15rem; display: inline-block;}}
      [data-testid="stTabs"] [aria-selected="true"] {{color: #007d83;}}
      @media (max-width: 640px) {{
        .capacity-hero {{background-position: 60% center; padding: 1.35rem;}}
      }}
    </style>
    <header class="capacity-hero">
      <p class="hospital">Royal Hope Hospital · Emergency department</p>
      <h1>Bed capacity planner</h1>
    </header>
""")

try:
    if SOURCE.is_file():
        csv_data = SOURCE.read_bytes()
    else:
        upload = st.file_uploader("Upload the lecturer’s hospital sitrep CSV", type=["csv"])
        if upload is None:
            st.session_state.pop("coursework_view", None)
            st.info("Upload Royal_Hope_Hospital_Daily_Sitrep.csv to see the forecasts and backtest.")
            st.stop()
        csv_data = upload.getvalue()
    fingerprint = sha256(csv_data).hexdigest()
    saved = st.session_state.get("coursework_view")
    if saved is None or saved[0] != fingerprint or "uncertainty" not in saved[1]:
        st.session_state.pop("coursework_view", None)
        with st.spinner("Calculating forecasts and backtest results…"):
            saved = (fingerprint, load_dashboard(BytesIO(csv_data)))
        st.session_state["coursework_view"] = saved
    view = saved[1]
except (OSError, ValueError, KeyError) as error:
    st.error(f"Manual review required. The hospital sitrep could not be processed. {error}")
    st.stop()

st.html(
    f'<div class="data-strip"><span>Forecast date <b>{view["date"]:%d %b %Y}</b></span>'
    f'<span>Last available sitrep <b>{view["last_sitrep"]:%d %b %Y}</b></span>'
    '<span>Source <b>Coursework dataset</b></span></div>'
)
plan_tab, test_tab, explain_tab = st.tabs(["Capacity planner", "Backtest", "Explainable AI"])


def reset_scenario(default_capacity):
    st.session_state["staffed_beds"] = default_capacity
    st.session_state["demand_shock"] = 0

with plan_tab:
    with st.container(border=True):
        st.markdown("#### Scenario controls")
        staffed_col, shock_col, reset_col = st.columns([1.3, 2, 1], vertical_alignment="bottom")
        with staffed_col:
            capacity = st.number_input(
                "Planned staffed beds", min_value=1, step=1, value=view["default_capacity"],
                key="staffed_beds",
            )
        with shock_col:
            shock = st.slider("Additional occupied beds", 0, 80, 0, key="demand_shock")
        with reset_col:
            st.button("Reset scenario", on_click=reset_scenario,
                      args=(view["default_capacity"],), width="stretch")

    projected_beds = view["occupied_beds"] + shock
    decision = capacity_decision(projected_beds, capacity, view["rate"], PRESSURE_RATE)
    relation = "at or above" if decision.review else "below"
    review_class = {"Normal": "", "Watch": " review", "High pressure": " high-pressure",
                    "Critical": " critical"}[decision.risk_level]
    st.html(f"""
        <div class="decision-summary{review_class}" role="status">
            <div><strong>{decision.risk_level} · {decision.action}</strong>
            <p>Occupancy is {relation} the {view['rate']:.0%} review trigger.</p></div>
            <div class="decision-target">Review trigger {view["rate"]:.0%}<br>
            Planning target {PRESSURE_RATE:.0%}</div>
        </div>
    """)
    st.caption(
        f"Normal below {view['rate']:.0%} · Watch from {view['rate']:.0%} to below "
        f"{PRESSURE_RATE:.0%} · High pressure from {PRESSURE_RATE:.0%} to below 100% · Critical at 100% or higher."
        if view["rate"] < PRESSURE_RATE else
        f"Normal below {PRESSURE_RATE:.0%} · High pressure from {PRESSURE_RATE:.0%} to below 100% · Critical at 100% or higher."
    )

    demand, beds, occupancy, extra = st.columns(4)
    demand.metric("Forecast A&E attendances", f"{view['attendances']:.0f}")
    beds.metric("Projected occupied beds", f"{projected_beds:.1f}")
    occupancy.metric(
        "Projected occupancy", f"{decision.occupancy:.1%}",
        delta=f"+{100 * shock / capacity:.1f} pp vs base" if shock else None,
        delta_color="inverse",
    )
    extra.metric(
        "Extra staffed beds", decision.extra_staffed_beds,
        help=f"Additional staffed beds needed to bring projected occupancy to {PRESSURE_RATE:.0%} or below.",
    )

    uncertainty = view["uncertainty"]
    margin = uncertainty["margin"]
    lower_beds, upper_beds = max(0, projected_beds - margin), projected_beds + margin
    upper_decision = capacity_decision(upper_beds, capacity, view["rate"], PRESSURE_RATE)
    with st.container(border=True):
        st.markdown("#### Forecast uncertainty")
        low, high, coverage = st.columns(3)
        low.metric("Lower occupancy estimate", f"{lower_beds / capacity:.1%}")
        high.metric("Upper occupancy estimate", f"{upper_beds / capacity:.1%}")
        coverage.metric("Historical interval coverage",
                        f"{uncertainty['test_covered']} of {uncertainty['test_days']}")
        st.write(
            f"Empirical {uncertainty['level']:.0%} target range: {lower_beds:.1f}–{upper_beds:.1f} "
            f"occupied beds. At the upper estimate, risk is **{upper_decision.risk_level}** "
            f"and {upper_decision.extra_staffed_beds} additional staffed beds would meet the planning target."
        )
        st.caption(
            f"Margin ±{margin:.1f} beds estimated from {uncertainty['development_days']} earlier "
            "forecast errors. The later test coverage is shown above. The range is illustrative, "
            "uses the selected demand shock as fixed, and has no guaranteed future coverage."
        )

    with st.container(border=True):
        st.markdown("#### Current capacity position")
        st.altair_chart(
            scenario_chart(view["occupied_beds"] / capacity, decision.occupancy, view["rate"]),
            width="stretch",
        )
        st.html(f"""
            <div class="capacity-legend" aria-label="Occupancy thresholds">
                <span><i style="background:#a15c15"></i>Review trigger {view["rate"]:.0%}</span>
                <span><i style="background:#896383"></i>Planning target {PRESSURE_RATE:.0%}</span>
                <span><i style="background:#243a51"></i>Staffed capacity 100%</span>
            </div>
        """)
        st.caption("Before opening beds, confirm live occupancy, expected discharges and staffing.")
    with st.container(border=True):
        st.markdown("#### Occupancy as demand rises")
        st.altair_chart(
            demand_curve(view["occupied_beds"], capacity, shock, view["rate"]),
            width="stretch",
        )
        st.caption(f"The dot shows your selected scenario with {capacity} staffed beds.")
    rows = []
    for extra_demand in sorted({0, 10, 20, 30, shock}):
        projected = view["occupied_beds"] + extra_demand
        result = capacity_decision(projected, capacity, view["rate"], PRESSURE_RATE)
        rows.append({
            "Additional occupied beds": extra_demand,
            "Projected occupied beds": projected,
            "Occupancy (%)": 100 * result.occupancy,
            "Extra staffed beds": result.extra_staffed_beds,
            "Risk level": result.risk_level,
            "Action": result.action,
        })
    scenario_table = pd.DataFrame(rows).round(1)
    st.markdown("#### Scenario results")
    st.dataframe(
        scenario_table, hide_index=True, width="stretch",
        column_config={
            "Projected occupied beds": st.column_config.NumberColumn(format="%.1f"),
            "Occupancy (%)": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )
    export = scenario_table.assign(
        **{
            "Forecast date": view["date"].date().isoformat(),
            "Planned staffed beds": capacity,
            "Alert method": view["method"],
            "Review threshold (%)": 100 * view["rate"],
            "Planning target (%)": 100 * PRESSURE_RATE,
            "Selected scenario": scenario_table["Additional occupied beds"].eq(shock),
        }
    )
    st.download_button(
        "Download scenarios (CSV)", export.to_csv(index=False).encode("utf-8"),
        file_name=f"royal-hope-scenarios-{view['date']:%Y-%m-%d}.csv", mime="text/csv",
    )

with test_tab:
    history = view["history"]
    st.subheader("How the alert performed")
    st.caption(
        f"{history.index[0]:%d %b} to {history.index[-1]:%d %b %Y} · {len(history)} test days · "
        f"{view['method']} with a {view['rate']:.0%} review threshold"
    )
    st.write(
        f"Replays {len(history)} one-day-ahead forecasts and compares each prediction with the actual sitrep. "
        f"A high-pressure day means actual occupancy reached {PRESSURE_RATE:.0%} or higher."
    )
    scores = view["policy_scores"]
    frozen = scores.loc["Frozen rule"]
    hits, misses, reviews, recall = st.columns(4)
    pressure_days = frozen["Pressure days flagged"] + frozen["Pressure days missed"]
    hits.metric("Pressure days flagged", f"{frozen['Pressure days flagged']} of {pressure_days}")
    misses.metric("Pressure days missed", int(frozen["Pressure days missed"]))
    reviews.metric("Total reviews", f"{frozen['Total reviews']} of {len(history)}")
    recall.metric("Pressure detection rate",
                  f"{frozen['Pressure days flagged'] / pressure_days:.1%}" if pressure_days else "N/A")
    with st.container(border=True):
        st.markdown("#### Forecast vs actual occupied beds")
        st.altair_chart(backtest_chart(history), width="stretch")
        st.caption("The review trigger applies to the forecast. The pressure threshold applies to the actual occupied beds.")
        if history["Missed pressure day"].any():
            dates = ", ".join(day.strftime("%d %b %Y") for day in history.index[history["Missed pressure day"]])
            st.warning(f"Red diamonds mark missed high-pressure days: {dates}.")
    with st.container(border=True):
        st.markdown("#### Decision policy comparison")
        st.altair_chart(policy_chart(scores, len(history)), width="stretch")
        st.html("""
            <div class="capacity-legend" aria-label="Decision outcomes">
                <span><i style="background:#007d83"></i>Pressure days caught</span>
                <span><i style="background:#a15c15"></i>Other days reviewed</span>
                <span><i style="background:#b62432"></i>Pressure days missed</span>
                <span><i style="background:#526b81"></i>Other days unflagged</span>
            </div>
        """)
        always = scores.loc["Always review"]
        st.write(
            f"The model triggered {frozen['Other days flagged']} reviews on days below the pressure threshold. "
            f"Compared with reviewing every day, it saved {always['Total reviews'] - frozen['Total reviews']} "
            f"reviews and missed {frozen['Pressure days missed']} pressure days."
        )
        st.caption(
            f"Illustrative cost score (lower is better): model {frozen['Decision cost']} · "
            f"review every day {always['Decision cost']} · "
            f"routine monitoring {scores.loc['Routine monitoring only', 'Decision cost']}."
        )
    with st.expander("View exact policy counts and cost scores"):
        st.dataframe(scores, width="stretch")
    st.caption(
        f"Illustrative cost: {MISSED_PRESSURE_COST} points per missed pressure day "
        f"and {OTHER_REVIEW_COST} per review on another day."
    )
    with st.container(border=True):
        st.markdown("#### Decision cost sensitivity")
        cost_left, cost_right = st.columns(2)
        missed_cost = cost_left.slider("Cost per missed high-pressure day", 1, 10, MISSED_PRESSURE_COST)
        other_cost = cost_right.slider("Cost per review on another day", 1, 10, OTHER_REVIEW_COST)
        rescored = rescore_policies(scores, missed_cost, other_cost)
        st.altair_chart(cost_chart(rescored), width="stretch")
        st.dataframe(rescored[["Decision cost"]].sort_values("Decision cost"), width="stretch")
        st.caption(
            "Lower is better. These are illustrative relative costs applied to the same held-out decisions. "
            "Changing them does not refit the model or select a new alert threshold."
        )
    with st.container(border=True):
        st.markdown("#### Forecast accuracy by model")
        st.altair_chart(accuracy_chart(view["accuracy"]), width="stretch")
        st.caption("Mean absolute error (MAE) measures the average size of the prediction error. Lower values indicate smaller errors.")
        st.dataframe(view["accuracy"].sort_values("Occupied-bed MAE").round(2), width="stretch")

with explain_tab:
    st.subheader("Explainable AI assistant")
    st.caption("Evidence-based answers calculated from the current scenario, fitted model and historical test results.")
    question = st.radio(
        "What would you like to understand?",
        ["Why this recommendation?", "What influenced the forecast?",
         "What would change the decision?", "How reliable is the alert?"],
        horizontal=True,
    )
    if question == "Why this recommendation?":
        st.markdown(f"### {decision.action}")
        st.write(
            f"The selected scenario forecasts {projected_beds:.1f} occupied beds across "
            f"{capacity} staffed beds. Dividing these gives {decision.occupancy:.1%} occupancy. "
            f"The review trigger is {view['rate']:.0%}, and the planning target is {PRESSURE_RATE:.0%}."
        )
        if decision.extra_staffed_beds:
            st.write(
                f"At least {ceil(projected_beds / PRESSURE_RATE)} staffed beds would be needed "
                f"to meet the planning target, an increase of {decision.extra_staffed_beds}."
            )
        else:
            st.write("The planned capacity already meets the occupancy target for this scenario.")
    elif question == "What influenced the forecast?":
        target_label = st.radio("Forecast to explain", ["Occupied beds", "A&E attendances"], horizontal=True)
        target = "beds_occupied" if target_label == "Occupied beds" else "attendances"
        result = view["explanations"][target]
        if target == "beds_occupied" and view["method"] != "Ridge regression":
            st.info(f"The selected capacity rule uses {view['method']}. The chart explains the Ridge comparison forecast.")
        st.markdown(f"### {result['prediction']:.1f} predicted {target_label.lower()}")
        st.write(
            f"The forecast starts from a training baseline of {result['baseline']:.1f}. "
            "The signed contributions below show how the current inputs change that baseline."
        )
        contributions = pd.DataFrame({
            "Feature": list(result["contributions"]),
            "Contribution": list(result["contributions"].values()),
        }).sort_values("Contribution")
        chart = alt.Chart(contributions).mark_bar(cornerRadius=3).encode(
            y=alt.Y("Feature:N", sort=contributions["Feature"].tolist(), title=None),
            x=alt.X("Contribution:Q", title=f"Change in predicted {target_label.lower()}"),
            color=alt.condition(alt.datum.Contribution >= 0, alt.value("#A15C15"), alt.value("#007D83")),
            tooltip=["Feature:N", alt.Tooltip("Contribution:Q", format="+.2f")],
        ).properties(height=300)
        st.altair_chart(chart, width="stretch")
        st.caption("These are exact additive model contributions relative to training means. They describe the fitted model's associations.")
    elif question == "What would change the decision?":
        if decision.review:
            beds_below_review = floor(projected_beds / view["rate"]) + 1
            st.write(
                f"With demand held fixed, {beds_below_review} staffed beds would put occupancy "
                f"below the {view['rate']:.0%} review trigger. Reaching the planning target "
                f"requires {decision.extra_staffed_beds} additional staffed beds."
            )
        else:
            demand_to_review = max(0, ceil(capacity * view["rate"] - projected_beds))
            st.write(
                f"With staffed capacity held fixed, {demand_to_review} more occupied beds "
                f"would reach the {view['rate']:.0%} review trigger."
            )
        st.caption("Adjust the controls in Capacity planner to explore these alternatives.")
    else:
        rule = view["policy_scores"].loc["Frozen rule"]
        always = view["policy_scores"].loc["Always review"]
        st.write(
            f"On the 45-day held-out test, the rule caught {rule['Pressure days flagged']} "
            f"pressure days, missed {rule['Pressure days missed']} and triggered "
            f"{rule['Total reviews']} reviews."
        )
        st.write(
            f"The illustrative decision cost was {rule['Decision cost']} points for the model alert "
            f"and {always['Decision cost']} for reviewing every day. "
            "The duty manager should confirm live capacity, expected discharges and staffing."
        )
