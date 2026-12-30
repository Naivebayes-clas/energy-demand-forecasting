"""Interactive dashboard for saved forecasting results and API health.

Run from the repository root:
    streamlit run dashboard/app.py
"""

import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


st.set_page_config(
    page_title="Energy Forecasting",
    page_icon="⚡",
    layout="wide",
)


@st.cache_data
def load_csv(path: str):
    file_path = Path(path)
    if not file_path.is_file():
        return None
    return pd.read_csv(file_path)


@st.cache_data
def load_json(path: str):
    file_path = Path(path)
    if not file_path.is_file():
        return None
    with file_path.open(encoding="utf-8") as file:
        return json.load(file)


def metric_text(value, suffix=""):
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:,.3f}{suffix}"


def check_api(base_url: str):
    url = base_url.rstrip("/") + "/health/ready"
    try:
        with urlopen(url, timeout=3) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, ValueError) as exc:
        return None, str(exc)


st.title("⚡ Energy Demand Forecasting")
st.caption(
    "Historical one-step-ahead evaluation, per-building diagnostics, "
    "and inference API health."
)

st.warning(
    "These are historical evaluation results, not live forecasts. "
    "The historical test period was inspected during development, so it is "
    "diagnostic rather than an untouched final holdout. Forecasting horizon: "
    "one step ahead."
)

predictions = load_csv(str(DOCS / "test_predictions.csv"))
results = load_json(str(DOCS / "results.json"))
rolling = load_json(str(DOCS / "rolling_origin_results.json"))
rolling_summary = load_csv(str(DOCS / "rolling_origin_summary.csv"))
rolling_detail = load_csv(str(DOCS / "rolling_origin_by_building.csv"))
gap_monthly = load_csv(str(DOCS / "target_gap_audit_monthly.csv"))
gap_intervals = load_csv(str(DOCS / "target_gap_intervals.csv"))

tab_overview, tab_building, tab_rolling, tab_data, tab_api = st.tabs(
    ["Overview", "Building explorer", "Rolling evaluation", "Data quality", "API"]
)

with tab_overview:
    st.subheader("Test-set overview")

    if predictions is None or predictions.empty:
        st.info("No test predictions found. Run `python src/train.py` first.")
    else:
        predictions["date"] = pd.to_datetime(
            predictions["date"], errors="coerce"
        )
        buildings = sorted(predictions["building_id"].astype(str).unique())
        model_columns = [
            name for name in (
                "persistence_24h",
                "weekly_168h",
                "xgboost",
                "lightgbm",
                "ensemble",
            )
            if name in predictions.columns
        ]

        overall_cols = st.columns(4)
        overall_cols[0].metric("Buildings", len(buildings))
        overall_cols[1].metric("Observed rows", f"{len(predictions):,}")
        overall_cols[2].metric(
            "Test start",
            str(predictions["date"].min().date()),
        )
        overall_cols[3].metric(
            "Test end",
            str(predictions["date"].max().date()),
        )

        st.markdown("#### Per-building test scores")
        score_rows = []
        for building_id, group in predictions.groupby("building_id"):
            actual = group["actual"].astype(float)
            for model_name in model_columns:
                predicted = group[model_name].astype(float)
                error = predicted - actual
                denominator = actual.abs().sum()
                score_rows.append({
                    "building_id": str(building_id),
                    "model": model_name,
                    "rows": len(group),
                    "zero target rate (%)": 100 * (actual == 0).mean(),
                    "MAE (kWh)": error.abs().mean(),
                    "RMSE (kWh)": (error.pow(2).mean()) ** 0.5,
                    "WAPE (%)": (
                        100 * error.abs().sum() / denominator
                        if denominator > 0 else None
                    ),
                })

        scores = pd.DataFrame(score_rows)
        st.dataframe(
            scores.style.format({
                "zero target rate (%)": "{:.1f}",
                "MAE (kWh)": "{:.3f}",
                "RMSE (kWh)": "{:.3f}",
                "WAPE (%)": "{:.3f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Scores are computed from saved test predictions. MAE and RMSE "
            "use the saved forecasts, which are clipped to non-negative values. "
            "WAPE is undefined when a building's actual total is zero."
        )

        if results:
            split_dates = results.get("split_dates", {})
            with st.expander("Training run details"):
                st.json({
                    "task": results.get("task"),
                    "split_dates": split_dates,
                    "feature_count": len(results.get("feature_columns", [])),
                })

with tab_building:
    st.subheader("Explore forecasts by building")

    if predictions is None or predictions.empty:
        st.info("No test predictions found. Run `python src/train.py` first.")
    else:
        predictions["date"] = pd.to_datetime(
            predictions["date"], errors="coerce"
        )
        buildings = sorted(predictions["building_id"].astype(str).unique())
        building_id = st.selectbox("Building", buildings)

        building_data = predictions[
            predictions["building_id"].astype(str) == building_id
        ].sort_values("date")

        model_columns = [
            name for name in (
                "persistence_24h",
                "weekly_168h",
                "xgboost",
                "lightgbm",
                "ensemble",
            )
            if name in building_data.columns
        ]

        if not building_data.empty:
            start_date = building_data["date"].min().date()
            end_date = building_data["date"].max().date()
            date_range = st.date_input(
                "Date range",
                value=(start_date, end_date),
                min_value=start_date,
                max_value=end_date,
            )

            filtered = building_data
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start, end = date_range
                filtered = filtered[
                    (filtered["date"].dt.date >= start)
                    & (filtered["date"].dt.date <= end)
                ]

            selected_models = st.multiselect(
                "Forecast series",
                model_columns,
                default=model_columns,
            )

            if not filtered.empty:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=filtered["date"],
                    y=filtered["actual"],
                    name="Actual",
                    mode="lines",
                    line={"color": "black", "width": 2},
                ))
                for model_name in selected_models:
                    fig.add_trace(go.Scatter(
                        x=filtered["date"],
                        y=filtered[model_name],
                        name=model_name,
                        mode="lines",
                    ))

                fig.update_layout(
                    title=f"One-step-ahead forecasts: {building_id}",
                    xaxis_title="Date",
                    yaxis_title="Electricity (kWh)",
                    hovermode="x unified",
                    legend_title="Series",
                )
                st.plotly_chart(fig, use_container_width=True)

                actual = filtered["actual"].astype(float)
                rows = []
                for model_name in model_columns:
                    pred = filtered[model_name].astype(float)
                    error = pred - actual
                    rows.append({
                        "model": model_name,
                        "rows": len(filtered),
                        "MAE (kWh)": error.abs().mean(),
                        "RMSE (kWh)": (error.pow(2).mean()) ** 0.5,
                        "zero target rate (%)": 100 * (actual == 0).mean(),
                    })

                st.markdown("#### Selected-period metrics")
                st.dataframe(
                    pd.DataFrame(rows).style.format({
                        "MAE (kWh)": "{:.3f}",
                        "RMSE (kWh)": "{:.3f}",
                        "zero target rate (%)": "{:.1f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

with tab_rolling:
    st.subheader("Expanding-window rolling evaluation")
    st.caption(
        "Recent and transition tracks answer different questions and are "
        "intentionally not combined into one headline score."
    )

    if rolling_summary is None or rolling_summary.empty:
        st.info(
            "No rolling summary found. Run "
            "`python src/rolling_origin.py --config configs/default.json`."
        )
    else:
        tracks = sorted(rolling_summary["track"].dropna().unique())
        selected_track = st.selectbox("Evaluation track", tracks)
        track_summary = rolling_summary[
            rolling_summary["track"] == selected_track
        ].copy()

        if "std_MAE" in track_summary.columns:
            st.caption(
                "The standard deviation shown is variation between folds, "
                "not a confidence interval."
            )

        display_columns = [
            col for col in (
                "model",
                "building_id",
                "folds",
                "mean_MAE",
                "std_MAE",
                "mean_RMSE",
                "std_RMSE",
                "mean_zero_target_rate_percent",
                "total_negative_raw_predictions",
            )
            if col in track_summary.columns
        ]
        st.dataframe(
            track_summary[display_columns],
            use_container_width=True,
            hide_index=True,
        )

        if rolling_detail is not None and not rolling_detail.empty:
            detail = rolling_detail[
                rolling_detail["track"] == selected_track
            ].copy()

            if not detail.empty and {
                "fold", "model", "building_id", "MAE"
            }.issubset(detail.columns):
                building_ids = sorted(detail["building_id"].unique())
                building_id = st.selectbox(
                    "Building for fold chart",
                    building_ids,
                    key=f"rolling_building_{selected_track}",
                )
                building_detail = detail[
                    detail["building_id"] == building_id
                ]
                fig = px.line(
                    building_detail,
                    x="fold",
                    y="MAE",
                    color="model",
                    markers=True,
                    title=f"Fold MAE: {building_id} ({selected_track})",
                )
                fig.update_layout(
                    xaxis_title="Validation fold",
                    yaxis_title="MAE (kWh)",
                )
                st.plotly_chart(fig, use_container_width=True)

        if rolling:
            with st.expander("Evaluation notes"):
                st.write(rolling.get("warning", "No additional notes saved."))
                st.write(
                    "Tracks:",
                    ", ".join(rolling.get("tracks", {}).keys()),
                )

with tab_data:
    st.subheader("Data quality and target coverage")

    if gap_monthly is None or gap_monthly.empty:
        st.info(
            "No target-gap audit found. Run "
            "`python src/audit_target_gaps.py --config configs/default.json`."
        )
    else:
        if "month" in gap_monthly.columns:
            gap_monthly["month"] = gap_monthly["month"].astype(str)

        building_ids = sorted(gap_monthly["building_id"].astype(str).unique())
        selected_building = st.selectbox(
            "Building for monthly coverage",
            building_ids,
            key="gap_building",
        )
        building_gaps = gap_monthly[
            gap_monthly["building_id"].astype(str) == selected_building
        ].copy()

        if {
            "month", "coverage_percent", "zero_rate_of_observed_percent"
        }.issubset(building_gaps.columns):
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=building_gaps["month"],
                y=building_gaps["coverage_percent"],
                name="Target coverage (%)",
            ))
            fig.add_trace(go.Scatter(
                x=building_gaps["month"],
                y=building_gaps["zero_rate_of_observed_percent"],
                name="Zero rate among observed targets (%)",
                mode="lines+markers",
                yaxis="y2",
            ))
            fig.update_layout(
                title=f"Monthly data coverage: {selected_building}",
                xaxis_title="Month",
                yaxis={"title": "Coverage (%)", "range": [0, 105]},
                yaxis2={
                    "title": "Zero rate (%)",
                    "overlaying": "y",
                    "side": "right",
                    "range": [0, 105],
                },
                legend={"orientation": "h"},
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Monthly raw target audit")
        st.dataframe(building_gaps, use_container_width=True, hide_index=True)

    if gap_intervals is not None and not gap_intervals.empty:
        st.markdown("#### Missing target intervals")
        selected_building_for_intervals = st.selectbox(
            "Building for missing intervals",
            sorted(gap_intervals["building_id"].astype(str).unique()),
            key="gap_interval_building",
        )
        interval_view = gap_intervals[
            gap_intervals["building_id"].astype(str)
            == selected_building_for_intervals
        ].copy()

        if "hours" in interval_view.columns:
            interval_view = interval_view.sort_values(
                "hours", ascending=False
            )
        st.dataframe(
            interval_view,
            use_container_width=True,
            hide_index=True,
        )

    st.info(
        "Missing readings are not zero consumption. The audit shows when "
        "readings are absent; it cannot determine the cause."
    )

with tab_api:
    st.subheader("Inference API health")
    st.caption(
        "This checks service readiness only. It does not create a live forecast. "
        "The API expects all engineered features listed by its /schema endpoint."
    )

    api_url = st.text_input(
        "API base URL",
        value="http://127.0.0.1:8001",
    )

    if st.button("Check API readiness"):
        status_code, response = check_api(api_url)
        if status_code == 200:
            st.success(f"API ready (HTTP {status_code})")
            st.json(response)
        else:
            st.error(f"API did not respond as ready: {response}")

    st.code(
        "GET  /health/ready\n"
        "GET  /schema\n"
        "POST /predict",
        language="text",
    )

st.divider()
st.caption(
    "Prototype dashboard. Historical metrics are diagnostic; no later "
    "untouched final holdout has been evaluated."
)
