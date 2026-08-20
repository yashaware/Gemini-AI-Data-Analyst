import pandas as pd
import streamlit as st
import plotly.express as px


def detect_date_columns(df):
    """
    Automatically detect columns that appear to contain dates.
    Works with arbitrary datasets.
    """

    date_columns = []

    for column in df.columns:

        series = df[column]

        # Already datetime
        if pd.api.types.is_datetime64_any_dtype(series):
            date_columns.append(column)
            continue

        # Only attempt parsing text/object columns
        if (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):

            sample = series.dropna().astype(str).head(100)

            if sample.empty:
                continue

            try:

                parsed = pd.to_datetime(
                    sample,
                    errors="coerce"
                )

                valid_ratio = (
                    parsed.notna().mean()
                )

                # Require reasonably strong evidence
                if valid_ratio >= 0.80:
                    date_columns.append(column)

            except Exception:
                pass

    return date_columns


def show_date_analysis(df):
    """
    Professional date/time analysis for any dataset.
    """

    st.divider()

    st.header("📅 Date & Time Analysis")

    if df is None or df.empty:
        st.info("No dataset available.")
        return

    date_columns = detect_date_columns(df)

    if not date_columns:

        st.info(
            "No reliable date/time columns were automatically detected."
        )

        return

    st.success(
        f"Detected {len(date_columns)} date/time column(s): "
        + ", ".join(date_columns)
    )

    # ========================================================
    # SELECT DATE COLUMN
    # ========================================================

    selected_date = st.selectbox(
        "Select a date/time column",
        date_columns,
        key="date_analysis_column"
    )

    # Convert safely
    dates = pd.to_datetime(
        df[selected_date],
        errors="coerce"
    )

    valid_dates = dates.dropna()

    if valid_dates.empty:

        st.warning(
            "The selected column does not contain usable dates."
        )

        return

    # ========================================================
    # DATE OVERVIEW
    # ========================================================

    st.subheader("📋 Date Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Valid Dates",
        f"{len(valid_dates):,}"
    )

    col2.metric(
        "Invalid / Missing",
        f"{len(df) - len(valid_dates):,}"
    )

    col3.metric(
        "Earliest",
        valid_dates.min().strftime("%Y-%m-%d")
    )

    col4.metric(
        "Latest",
        valid_dates.max().strftime("%Y-%m-%d")
    )

    # ========================================================
    # DATE RANGE
    # ========================================================

    date_range_days = (
        valid_dates.max()
        - valid_dates.min()
    ).days

    st.caption(
        f"Date range: approximately "
        f"**{date_range_days:,} days**"
    )

    # ========================================================
    # TEMPORARY DATAFRAME
    # ========================================================

    date_df = df.copy()

    date_df["_analysis_date"] = dates

    date_df = date_df[
        date_df["_analysis_date"].notna()
    ]

    # ========================================================
    # YEAR DISTRIBUTION
    # ========================================================

    st.subheader("📊 Records by Year")

    date_df["_year"] = (
        date_df["_analysis_date"]
        .dt.year
    )

    yearly_counts = (
        date_df["_year"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    yearly_counts.columns = [
        "Year",
        "Records"
    ]

    year_chart = px.bar(
        yearly_counts,
        x="Year",
        y="Records",
        text="Records",
        title="Records by Year"
    )

    year_chart.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        year_chart,
        use_container_width=True
    )

    # ========================================================
    # MONTH DISTRIBUTION
    # ========================================================

    st.subheader("📅 Records by Month")

    date_df["_month"] = (
        date_df["_analysis_date"]
        .dt.month
    )

    monthly_counts = (
        date_df["_month"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    monthly_counts.columns = [
        "Month",
        "Records"
    ]

    month_chart = px.bar(
        monthly_counts,
        x="Month",
        y="Records",
        text="Records",
        title="Records by Month"
    )

    month_chart.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        month_chart,
        use_container_width=True
    )

    # ========================================================
    # DAY OF WEEK
    # ========================================================

    st.subheader("🗓️ Records by Day of Week")

    date_df["_day_name"] = (
        date_df["_analysis_date"]
        .dt.day_name()
    )

    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    weekday_counts = (
        date_df["_day_name"]
        .value_counts()
        .reindex(
            weekday_order,
            fill_value=0
        )
        .reset_index()
    )

    weekday_counts.columns = [
        "Day",
        "Records"
    ]

    weekday_chart = px.bar(
        weekday_counts,
        x="Day",
        y="Records",
        text="Records",
        title="Records by Day of Week"
    )

    weekday_chart.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        weekday_chart,
        use_container_width=True
    )

    # ========================================================
    # NUMERIC TREND
    # ========================================================

    numeric_columns = (
        df
        .select_dtypes(
            include="number"
        )
        .columns
        .tolist()
    )

    if numeric_columns:

        st.subheader("📈 Numeric Trend Over Time")

        selected_numeric = st.selectbox(
            "Select a numeric column",
            numeric_columns,
            key="date_numeric_column"
        )

        trend_df = date_df[
            [
                "_analysis_date",
                selected_numeric
            ]
        ].copy()

        trend_df[selected_numeric] = pd.to_numeric(
            trend_df[selected_numeric],
            errors="coerce"
        )

        trend_df = trend_df.dropna(
            subset=[selected_numeric]
        )

        if not trend_df.empty:

            # Aggregate by date
            daily = (
                trend_df
                .groupby("_analysis_date")[
                    selected_numeric
                ]
                .mean()
                .reset_index()
            )

            daily.columns = [
                "Date",
                "Average"
            ]

            trend_chart = px.line(
                daily,
                x="Date",
                y="Average",
                title=f"Average {selected_numeric} Over Time"
            )

            st.plotly_chart(
                trend_chart,
                use_container_width=True
            )

    # ========================================================
    # DATA TABLE
    # ========================================================

    with st.expander(
        "🔎 View processed date information"
    ):

        display_df = date_df[
            [
                "_analysis_date",
                "_year",
                "_month",
                "_day_name"
            ]
        ].copy()

        display_df.columns = [
            "Date",
            "Year",
            "Month",
            "Day"
        ]

        st.dataframe(
            display_df.head(100),
            use_container_width=True,
            hide_index=True
        )