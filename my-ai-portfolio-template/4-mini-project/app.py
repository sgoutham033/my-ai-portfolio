from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import altair as alt
from dotenv import load_dotenv
from groq import APIConnectionError, APIError, APIStatusError, Groq
from streamlit.errors import StreamlitSecretNotFoundError


APP_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = APP_DIR / "data" / "sample_rides.csv"
MODEL_NAME = "llama-3.3-70b-versatile"
REQUIRED_COLUMNS = {
    "pickup_zone",
    "start_time",
    "distance_km",
    "fare",
    "rating",
    "cancelled",
}
TRUE_VALUES = {"true", "1", "yes", "y"}
FALSE_VALUES = {"false", "0", "no", "n"}


class DataValidationError(ValueError):
    """Raised when an uploaded CSV cannot support the required analysis."""


def read_csv(source: Any) -> pd.DataFrame:
    try:
        frame = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("The CSV is empty. Upload a file with column headers and trip rows.") from exc
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise DataValidationError(f"Could not read this CSV: {exc}") from exc

    if frame.empty:
        raise DataValidationError("The CSV has headers but no trip rows.")
    return frame


def validate_and_prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if raw.empty:
        raise DataValidationError("The CSV has no trip rows.")

    missing = sorted(REQUIRED_COLUMNS.difference(raw.columns))
    if missing:
        raise DataValidationError(f"Missing required column(s): {', '.join(missing)}.")

    frame = raw.copy()
    warnings: list[str] = []

    status_text = frame["cancelled"].astype("string").str.strip().str.lower()
    status = status_text.map(
        lambda value: True
        if value in TRUE_VALUES
        else False
        if value in FALSE_VALUES
        else pd.NA
    )
    invalid_status_count = int(status.isna().sum())
    if invalid_status_count:
        raise DataValidationError(
            f"{invalid_status_count} row(s) have an invalid 'cancelled' value. "
            "Use true/false, yes/no, or 1/0."
        )
    frame["_cancelled"] = status.astype(bool)

    frame["_timestamp"] = pd.to_datetime(frame["start_time"], errors="coerce", utc=True)
    frame["_hour"] = frame["_timestamp"].dt.hour.astype("Int64")
    invalid_time_count = int(frame["_timestamp"].isna().sum())
    if invalid_time_count:
        warnings.append(
            f"{invalid_time_count} row(s) have an invalid start_time and are excluded from hourly and zone-hour tables."
        )

    frame["_zone"] = frame["pickup_zone"].astype("string").str.strip()
    missing_zone = frame["_zone"].isna() | frame["_zone"].eq("")
    frame.loc[missing_zone, "_zone"] = pd.NA
    missing_zone_count = int(missing_zone.sum())
    if missing_zone_count:
        warnings.append(
            f"{missing_zone_count} row(s) have no pickup_zone and are excluded from zone-level tables."
        )

    for column in ("distance_km", "fare", "rating"):
        frame[f"_{column}"] = pd.to_numeric(frame[column], errors="coerce")

    invalid_distance = frame["_distance_km"].isna() | frame["_distance_km"].le(0)
    invalid_fare = frame["_fare"].isna() | frame["_fare"].lt(0)
    invalid_rating = frame["_rating"].notna() & ~frame["_rating"].between(1, 5)
    invalid_rating |= frame["_rating"].isna() & frame["rating"].notna()

    if invalid_distance.any():
        warnings.append(
            f"{int(invalid_distance.sum())} row(s) have missing, non-numeric, or non-positive distance; "
            "they are excluded from fare-per-km calculations."
        )
    if invalid_fare.any():
        warnings.append(
            f"{int(invalid_fare.sum())} row(s) have missing, non-numeric, or negative fare; "
            "they are excluded from fare-per-km calculations."
        )
    if invalid_rating.any():
        warnings.append(
            f"{int(invalid_rating.sum())} row(s) have an invalid rating; ratings must be numeric from 1 to 5."
        )
    frame.loc[invalid_rating, "_rating"] = float("nan")

    frame["_completed"] = ~frame["_cancelled"]
    frame["_rated_completed"] = frame["_completed"] & frame["_rating"].notna()
    frame["_low_rating"] = frame["_rated_completed"] & frame["_rating"].le(2)
    frame["_fare_trip_valid"] = (
        frame["_completed"] & ~invalid_distance & ~invalid_fare
    )
    frame["_fare_per_km"] = (
        frame["_fare"] / frame["_distance_km"]
    ).where(frame["_fare_trip_valid"])

    cancelled_with_fare = (
        frame["_cancelled"] & frame["_fare"].notna() & frame["_fare"].ge(0)
    )
    if cancelled_with_fare.any():
        warnings.append(
            f"{int(cancelled_with_fare.sum())} cancelled trip(s) have a recorded fare; "
            "they remain in cancellation counts but are excluded from fare-per-km."
        )

    return frame, warnings


def _ratio_outlier_mask(ratios: pd.Series) -> pd.Series:
    outliers = pd.Series(False, index=ratios.index, dtype=bool)
    if len(ratios) < 4:
        return outliers

    first_quartile = ratios.quantile(0.25)
    third_quartile = ratios.quantile(0.75)
    spread = third_quartile - first_quartile
    lower_fence = first_quartile - 1.5 * spread
    upper_fence = third_quartile + 1.5 * spread
    return ratios.lt(lower_fence) | ratios.gt(upper_fence)


def compute_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    analysis = frame.copy()
    valid_ratios = analysis.loc[analysis["_fare_trip_valid"], "_fare_per_km"]
    fare_outliers = _ratio_outlier_mask(valid_ratios)
    analysis["_fare_outlier"] = False
    analysis.loc[fare_outliers.index, "_fare_outlier"] = fare_outliers
    analysis["_fare_inlier"] = analysis["_fare_trip_valid"] & ~analysis["_fare_outlier"]

    overall_trips = len(analysis)
    cancelled_count = int(analysis["_cancelled"].sum())
    rated_completed_count = int(analysis["_rated_completed"].sum())
    low_rating_count = int(analysis["_low_rating"].sum())
    fare_rows = analysis.loc[analysis["_fare_inlier"]]
    fare_distance = float(fare_rows["_distance_km"].sum())
    fare_total = float(fare_rows["_fare"].sum())

    by_hour = (
        analysis.loc[analysis["_hour"].notna()]
        .groupby("_hour", as_index=False)
        .agg(
            trips=("_cancelled", "size"),
            cancellations=("_cancelled", "sum"),
            low_rated_trips=("_low_rating", "sum"),
        )
        .rename(columns={"_hour": "hour"})
        .sort_values("hour")
    )
    if not by_hour.empty:
        by_hour["cancellation_rate"] = by_hour["cancellations"] / by_hour["trips"]
        by_hour["low_rating_share"] = (
            by_hour["low_rated_trips"]
            / analysis.loc[analysis["_hour"].notna()]
            .groupby("_hour")["_rated_completed"]
            .sum()
            .reindex(by_hour["hour"].astype(int))
            .to_numpy()
        )
    else:
        by_hour["cancellation_rate"] = pd.Series(dtype=float)
        by_hour["low_rating_share"] = pd.Series(dtype=float)

    groupable = analysis.loc[analysis["_hour"].notna() & analysis["_zone"].notna()]
    hour_zone = (
        groupable.groupby(["_hour", "_zone"], as_index=False)
        .agg(
            trips=("_cancelled", "size"),
            cancellations=("_cancelled", "sum"),
            rated_completed=("_rated_completed", "sum"),
            low_rated_trips=("_low_rating", "sum"),
        )
        .rename(columns={"_hour": "hour", "_zone": "zone"})
        .sort_values(["hour", "zone"])
    )
    if not hour_zone.empty:
        hour_zone["cancellation_rate"] = hour_zone["cancellations"] / hour_zone["trips"]
        hour_zone["low_rating_share"] = (
            hour_zone["low_rated_trips"]
            / hour_zone["rated_completed"].replace(0, float("nan"))
        )

    zone_counts = (
        groupable.groupby("_zone", as_index=False)
        .agg(
            trips=("_cancelled", "size"),
            cancellations=("_cancelled", "sum"),
            rated_completed=("_rated_completed", "sum"),
            low_rated_trips=("_low_rating", "sum"),
        )
        .rename(columns={"_zone": "zone"})
    )
    if not zone_counts.empty:
        zone_counts["cancellation_rate"] = zone_counts["cancellations"] / zone_counts["trips"]
        zone_counts["low_rating_share"] = (
            zone_counts["low_rated_trips"]
            / zone_counts["rated_completed"].replace(0, float("nan"))
        )

    fare_by_zone = (
        analysis.loc[analysis["_fare_inlier"] & analysis["_zone"].notna()]
        .groupby("_zone")
        .agg(fare_total=("_fare", "sum"), distance_total=("_distance_km", "sum"))
    )
    if not fare_by_zone.empty:
        fare_by_zone["fare_per_km"] = fare_by_zone["fare_total"] / fare_by_zone["distance_total"]
        zone_counts = zone_counts.merge(
            fare_by_zone[["fare_per_km"]],
            left_on="zone",
            right_index=True,
            how="left",
        )
    elif "fare_per_km" not in zone_counts.columns:
        zone_counts["fare_per_km"] = float("nan")

    completed_fare_per_km = fare_total / fare_distance if fare_distance else None
    summary = {
        "trip_count": overall_trips,
        "cancellations": cancelled_count,
        "cancellation_rate": cancelled_count / overall_trips if overall_trips else None,
        "completed_trips": int(analysis["_completed"].sum()),
        "rated_completed_trips": rated_completed_count,
        "low_rating_count": low_rating_count,
        "low_rating_share": (
            low_rating_count / rated_completed_count if rated_completed_count else None
        ),
        "fare_per_km": completed_fare_per_km,
        "fare_outlier_count": int(fare_outliers.sum()),
        "fare_per_km_trip_count": int(len(fare_rows)),
        "cancelled_with_fare_count": int(
            (
                analysis["_cancelled"]
                & analysis["_fare"].notna()
                & analysis["_fare"].ge(0)
            ).sum()
        ),
    }

    fare_chart = (
        zone_counts.loc[zone_counts["fare_per_km"].notna(), ["zone", "fare_per_km"]]
        .sort_values("zone")
        .reset_index(drop=True)
    )
    return {
        "summary": summary,
        "by_hour": by_hour.reset_index(drop=True),
        "hour_zone": hour_zone.reset_index(drop=True),
        "by_zone": zone_counts.sort_values("zone").reset_index(drop=True),
        "fare_chart": fare_chart,
        "prepared": analysis,
    }


def allocation_suggestions(hour_zone: pd.DataFrame) -> pd.DataFrame:
    columns = ["hour", "from_zone", "to_zone", "from_trips", "to_trips", "suggestion"]
    if hour_zone.empty:
        return pd.DataFrame(columns=columns)

    suggestions: list[dict[str, Any]] = []
    for hour, group in hour_zone.groupby("hour"):
        counts = group.set_index("zone")["trips"].sort_values()
        if len(counts) < 2:
            continue
        average = float(counts.mean())
        low_demand = counts[counts <= average * 0.8]
        high_demand = counts[counts >= average * 1.2]
        for from_zone, from_trips in low_demand.items():
            for to_zone, to_trips in high_demand.items():
                if from_zone == to_zone:
                    continue
                suggestions.append(
                    {
                        "hour": int(hour),
                        "from_zone": from_zone,
                        "to_zone": to_zone,
                        "from_trips": int(from_trips),
                        "to_trips": int(to_trips),
                        "suggestion": (
                            f"Consider shifting some standby capacity from {from_zone} "
                            f"to {to_zone}; observed demand was {from_trips} vs {to_trips} trips."
                        ),
                    }
                )
    return pd.DataFrame(suggestions, columns=columns)


def _format_percent(value: float | None) -> str:
    return "Not available" if value is None else f"{value:.1%}"


def _format_number(value: float | int | None, decimals: int = 2) -> str:
    return "Not available" if value is None else f"{value:,.{decimals}f}"


def build_deterministic_brief(metrics: dict[str, Any]) -> str:
    summary = metrics["summary"]
    hourly = metrics["by_hour"]
    hour_zone = metrics["hour_zone"]
    peak_hour = (
        f"{int(hourly.loc[hourly['trips'].idxmax(), 'hour']):02d}:00"
        if not hourly.empty
        else "Not available"
    )
    peak_pair = (
        hour_zone.sort_values(["trips", "hour", "zone"], ascending=[False, True, True])
        .iloc[0]
        if not hour_zone.empty
        else None
    )
    peak_zone_hour = (
        f"{peak_pair['zone']} at {int(peak_pair['hour']):02d}:00 "
        f"({int(peak_pair['trips'])} trip(s))"
        if peak_pair is not None
        else "Not available"
    )

    allocations = allocation_suggestions(hour_zone)
    allocation_lines = (
        [
            f"- {row.suggestion}"
            for row in allocations.itertuples(index=False)
        ]
        if not allocations.empty
        else ["- No strong zone imbalance met the allocation heuristic."]
    )
    return "\n".join(
        [
            "# Ride Operations Brief",
            "",
            "## Demand",
            f"- Trips analyzed: {summary['trip_count']:,}.",
            f"- Busiest pickup hour: {peak_hour}.",
            f"- Busiest zone-hour: {peak_zone_hour}.",
            "",
            "## Cancellations",
            f"- {summary['cancellations']:,} cancellations "
            f"({ _format_percent(summary['cancellation_rate']) } of trips).",
            f"- Cancelled trips with a recorded fare (excluded from fare-per-km): "
            f"{summary['cancelled_with_fare_count']:,}.",
            "",
            "## Ratings",
            f"- Low-rating share (rating <= 2 among completed trips with a valid rating): "
            f"{_format_percent(summary['low_rating_share'])} "
            f"({summary['low_rating_count']:,}/{summary['rated_completed_trips']:,}).",
            "",
            "## Fare and data quality",
            f"- Completed-trip fare per km: {_format_number(summary['fare_per_km'])} fare units/km.",
            f"- Fare-per-km ratio outliers excluded from fare metrics: "
            f"{summary['fare_outlier_count']:,}. Demand, cancellation and rating counts retain these trips.",
            "",
            "## Suggested driver allocation changes",
            *allocation_lines,
        ]
    )


def load_prompt(prompt_name: str) -> str:
    prompt_path = APP_DIR / "prompts" / prompt_name
    try:
        return prompt_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RuntimeError(f"Could not load prompt file '{prompt_name}': {exc}") from exc


def parse_ai_json(content: str | None, required_fields: set[str]) -> dict[str, Any]:
    if not content or not content.strip():
        raise ValueError("The AI returned an empty response.")
    if len(content) > 8000:
        raise ValueError("The AI response exceeded the 8,000-character safety limit.")
    try:
        result = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("The AI response was not valid JSON. Please retry.") from exc
    if not isinstance(result, dict) or set(result) != required_fields:
        raise ValueError("The AI response did not contain the required fields. Please retry.")
    return result


def get_api_key() -> str | None:
    try:
        secret = st.secrets.get("GROQ_API_KEY", "")
    except StreamlitSecretNotFoundError:
        secret = ""
    if secret:
        return str(secret)

    load_dotenv(APP_DIR / ".env", override=False)
    return os.getenv("GROQ_API_KEY")


def call_groq_json(system_prompt: str, payload: dict[str, Any]) -> dict[str, Any]:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "Groq API key is not configured. Add GROQ_API_KEY to Streamlit secrets or your local .env file."
        )

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(payload, ensure_ascii=True, allow_nan=False),
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    if not response.choices:
        raise ValueError("Groq returned an empty response. Please retry.")
    content = response.choices[0].message.content
    return parse_ai_json(content, {"answer"})


def _records_for_prompt(frame: pd.DataFrame, limit: int = 40) -> list[dict[str, Any]]:
    records = frame.head(limit).to_dict(orient="records")
    json_records: list[dict[str, Any]] = []
    for record in records:
        clean_record: dict[str, Any] = {}
        for key, value in record.items():
            if pd.isna(value):
                clean_record[key] = None
            elif hasattr(value, "item"):
                clean_record[key] = value.item()
            else:
                clean_record[key] = value
        json_records.append(clean_record)
    return json_records


def make_brief_ai_payload(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "summary": metrics["summary"],
        "hourly_demand_and_cancellations": _records_for_prompt(metrics["by_hour"], 24),
        "zone_hour_demand": _records_for_prompt(
            metrics["hour_zone"].sort_values(["trips", "hour", "zone"], ascending=[False, True, True]),
            40,
        ),
        "zone_quality_and_fare": _records_for_prompt(metrics["by_zone"], 40),
    }


def make_follow_up_payload(question: str, metrics: dict[str, Any]) -> dict[str, Any]:
    normalized = question.lower()
    tables: dict[str, list[dict[str, Any]]] = {}
    if any(word in normalized for word in ("hour", "peak", "time", "demand", "zone")):
        tables["zone_hour_demand"] = _records_for_prompt(
            metrics["hour_zone"].sort_values(["trips", "hour", "zone"], ascending=[False, True, True]),
            40,
        )
        tables["hourly_demand"] = _records_for_prompt(metrics["by_hour"], 24)
    if any(word in normalized for word in ("cancel", "rating", "fare", "km", "quality", "rate")):
        tables["zone_metrics"] = _records_for_prompt(metrics["by_zone"], 40)
        tables["overall_summary"] = [metrics["summary"]]
    if not tables:
        tables["hourly_demand"] = _records_for_prompt(metrics["by_hour"], 24)
        tables["zone_metrics"] = _records_for_prompt(metrics["by_zone"], 40)
        tables["overall_summary"] = [metrics["summary"]]
    return {"question": question, "computed_tables": tables}


def _show_ai_error(error: Exception) -> None:
    if isinstance(error, (APIConnectionError, APIStatusError, APIError)):
        st.error(f"Groq request failed: {error}")
    elif isinstance(error, (RuntimeError, ValueError)):
        st.error(str(error))
    else:
        st.error(f"Could not complete the AI request: {error}")


def render_dashboard(metrics: dict[str, Any], warnings: list[str]) -> None:
    summary = metrics["summary"]
    for warning in warnings:
        st.warning(warning)

    st.subheader("At a glance")
    first, second, third, fourth = st.columns(4)
    first.metric("Trips", f"{summary['trip_count']:,}")
    second.metric("Cancellation rate", _format_percent(summary["cancellation_rate"]))
    third.metric("Low-rating share", _format_percent(summary["low_rating_share"]))
    fourth.metric("Fare per km", _format_number(summary["fare_per_km"]))

    st.subheader("Trip data preview")
    public_columns = [
        column
        for column in (
            "pickup_zone",
            "drop_zone",
            "start_time",
            "distance_km",
            "fare",
            "rating",
            "cancelled",
            "end_time",
        )
        if column in metrics["prepared"].columns
    ]
    st.dataframe(metrics["prepared"][public_columns].head(100), use_container_width=True)

    st.subheader("Demand by pickup hour and zone")
    if metrics["hour_zone"].empty:
        st.info("No rows have both a valid start_time and pickup_zone; the demand heatmap is empty.")
    else:
        heatmap_data = metrics["hour_zone"].copy()
        st.caption("Cells show trip attempts, including cancellations.")
        heatmap = (
            alt.Chart(heatmap_data)
            .mark_rect()
            .encode(
                x=alt.X("hour:O", title="Pickup hour"),
                y=alt.Y("zone:N", title="Pickup zone"),
                color=alt.Color("trips:Q", title="Trips", scale=alt.Scale(scheme="yelloworangered")),
                tooltip=["hour:O", "zone:N", "trips:Q", "cancellations:Q"],
            )
            .properties(height=280)
        )
        st.altair_chart(heatmap, use_container_width=True)

    st.subheader("Fare per km by pickup zone")
    if metrics["fare_chart"].empty:
        st.info("No completed trips have a valid fare and positive distance for this chart.")
    else:
        st.bar_chart(metrics["fare_chart"].set_index("zone"), use_container_width=True)
    st.caption(
        "Fare per km is total fare divided by total distance for completed trips. "
        "Cancelled trips and IQR-flagged fare/km outliers are excluded from this metric only."
    )

    st.subheader("Suggested driver reallocation")
    allocations = allocation_suggestions(metrics["hour_zone"])
    if allocations.empty:
        st.info(
            "The available hourly zone counts do not show a strong enough imbalance "
            "for a reallocation suggestion."
        )
    else:
        st.caption(
            "Heuristic only: compare zone trip counts within each hour; consider shifting standby "
            "capacity only where one zone is at least 1.2x and another at most 0.8x the hourly mean."
        )
        st.dataframe(allocations, use_container_width=True, hide_index=True)

    deterministic_brief = build_deterministic_brief(metrics)
    st.subheader("Operations brief")
    st.markdown(deterministic_brief)
    st.download_button(
        "Download brief as Markdown",
        data=deterministic_brief,
        file_name="ride_operations_brief.md",
        mime="text/markdown",
    )

    with st.expander("AI-assisted interpretation (optional)"):
        st.caption(
            f"Model: {MODEL_NAME}. Only aggregate pandas tables are sent to Groq; "
            "trip-level records and identifiers are not sent."
        )
        if st.button("Generate AI interpretation", key="generate_brief"):
            try:
                result = call_groq_json(
                    load_prompt("operations_brief.md"),
                    make_brief_ai_payload(metrics),
                )
                answer = result["answer"]
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("The AI response did not contain a usable brief.")
                st.session_state["ai_brief"] = answer.strip()
            except (APIConnectionError, APIStatusError, APIError, RuntimeError, ValueError) as exc:
                _show_ai_error(exc)
        if st.session_state.get("ai_brief"):
            st.markdown(st.session_state["ai_brief"])

    st.subheader("Ask about the computed results")
    st.caption("Answers are based only on the aggregate tables shown above.")
    with st.form("follow_up_form"):
        question = st.text_input("Your question", max_chars=500)
        submitted = st.form_submit_button("Ask Groq")
    if submitted:
        if not question.strip():
            st.error("Enter a question before submitting.")
        else:
            try:
                response = call_groq_json(
                    load_prompt("follow_up.md"),
                    make_follow_up_payload(question.strip(), metrics),
                )
                answer = response["answer"]
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("The AI response did not contain a usable answer.")
                st.session_state["follow_up_answer"] = answer.strip()
            except (APIConnectionError, APIStatusError, APIError, RuntimeError, ValueError) as exc:
                _show_ai_error(exc)
    if st.session_state.get("follow_up_answer"):
        st.markdown(st.session_state["follow_up_answer"])


def main() -> None:
    st.set_page_config(page_title="Ride Operations Analyst", page_icon="🚕", layout="wide")
    st.title("Ride Operations Analyst")
    st.write(
        "Explore pickup demand, cancellations, ratings and fare efficiency by hour and zone. "
        "All figures are computed locally with pandas."
    )
    uploaded = st.file_uploader("Upload a ride trips CSV", type=["csv"])

    try:
        if uploaded is not None:
            raw = read_csv(uploaded)
            st.caption(f"Analyzing uploaded file: {uploaded.name}")
        else:
            raw = read_csv(SAMPLE_CSV)
            st.caption("Showing the bundled synthetic sample. Upload a CSV to replace it.")
        prepared, warnings = validate_and_prepare(raw)
        metrics = compute_metrics(prepared)
        render_dashboard(metrics, warnings)
    except DataValidationError as exc:
        st.error(f"Invalid CSV: {exc}")
    except OSError as exc:
        st.error(f"Could not load the sample CSV: {exc}")


if __name__ == "__main__":
    main()
