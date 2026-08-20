import streamlit as st
import pandas as pd
import numpy as np
import time


# ============================================================
# UNIVERSAL REAL-TIME DATA DASHBOARD
# ============================================================

def show_live_dashboard(df):
    """
    Universal real-time monitoring dashboard.

    Works with any Pandas DataFrame.

    Features
    --------
    - Live monitoring
    - Automatic refresh
    - Numeric KPI monitoring
    - Trend analysis
    - Category analysis
    - Missing-value monitoring
    - Duplicate monitoring
    - Outlier detection
    - Latest-record monitoring
    """

    if df is None or df.empty:

        st.info(
            "Upload a dataset to enable real-time monitoring."
        )

        return

    # ========================================================
    # SECTION HEADER
    # ========================================================

    st.divider()

    st.header(
        "🔴 Real-Time Data Monitor"
    )

    st.write(
        "Monitor your uploaded dataset with automatic "
        "refresh, live statistics, data-quality indicators "
        "and anomaly detection."
    )

    # ========================================================
    # INITIALIZE SESSION STATE
    # ========================================================

    if "live_monitoring" not in st.session_state:

        st.session_state.live_monitoring = False

    if "live_interval" not in st.session_state:

        st.session_state.live_interval = 5

    if "live_snapshot" not in st.session_state:

        st.session_state.live_snapshot = None

    # ========================================================
    # DATA TYPES
    # ========================================================

    numeric_columns = (
        df
        .select_dtypes(
            include="number"
        )
        .columns
        .tolist()
    )

    non_numeric_columns = (
        df
        .select_dtypes(
            exclude="number"
        )
        .columns
        .tolist()
    )

    # ========================================================
    # CONTROL PANEL
    # ========================================================

    st.subheader(
        "⚙️ Monitoring Controls"
    )

    control1, control2, control3 = st.columns(3)

    # --------------------------------------------------------
    # START / STOP
    # --------------------------------------------------------

    with control1:

        if st.session_state.live_monitoring:

            if st.button(
                "⏹️ Stop Monitoring",
                use_container_width=True,
                key="stop_live_monitoring"
            ):

                st.session_state.live_monitoring = False

                st.rerun()

        else:

            if st.button(
                "▶️ Start Monitoring",
                type="primary",
                use_container_width=True,
                key="start_live_monitoring"
            ):

                st.session_state.live_monitoring = True

                st.rerun()

    # --------------------------------------------------------
    # REFRESH INTERVAL
    # --------------------------------------------------------

    with control2:

        interval = st.selectbox(
            "Refresh interval",
            options=[
                1,
                2,
                5,
                10,
                15,
                30
            ],
            index=2,
            format_func=lambda x: (
                f"Every {x} second"
                if x == 1
                else f"Every {x} seconds"
            ),
            key="live_refresh_interval"
        )

        st.session_state.live_interval = interval

    # --------------------------------------------------------
    # MANUAL REFRESH
    # --------------------------------------------------------

    with control3:

        if st.button(
            "🔄 Refresh Now",
            use_container_width=True,
            key="manual_live_refresh"
        ):

            st.rerun()

    # ========================================================
    # STATUS
    # ========================================================

    if st.session_state.live_monitoring:

        st.success(
            "🔴 Live monitoring is ACTIVE"
        )

    else:

        st.info(
            "⚪ Live monitoring is paused."
        )

    # ========================================================
    # MONITORING INFORMATION
    # ========================================================

    info1, info2, info3, info4 = st.columns(4)

    with info1:

        st.metric(
            "Current Records",
            f"{len(df):,}"
        )

    with info2:

        st.metric(
            "Columns",
            f"{len(df.columns):,}"
        )

    with info3:

        st.metric(
            "Numeric Columns",
            f"{len(numeric_columns):,}"
        )

    with info4:

        st.metric(
            "Non-Numeric Columns",
            f"{len(non_numeric_columns):,}"
        )

    # ========================================================
    # NUMERIC MONITOR
    # ========================================================

    if numeric_columns:

        st.divider()

        st.subheader(
            "📈 Live Numeric Monitor"
        )

        selected_numeric = st.selectbox(
            "Select numeric column to monitor",
            numeric_columns,
            key="live_numeric_column"
        )

        numeric_series = pd.to_numeric(
            df[selected_numeric],
            errors="coerce"
        ).dropna()

        if not numeric_series.empty:

            latest_value = (
                numeric_series.iloc[-1]
            )

            average_value = (
                numeric_series.mean()
            )

            minimum_value = (
                numeric_series.min()
            )

            maximum_value = (
                numeric_series.max()
            )

            median_value = (
                numeric_series.median()
            )

            std_value = (
                numeric_series.std()
            )

            # ------------------------------------------------
            # KPI ROW
            # ------------------------------------------------

            kpi1, kpi2, kpi3 = st.columns(3)

            with kpi1:

                st.metric(
                    "Latest Value",
                    format_number(
                        latest_value
                    )
                )

            with kpi2:

                st.metric(
                    "Average",
                    format_number(
                        average_value
                    )
                )

            with kpi3:

                st.metric(
                    "Median",
                    format_number(
                        median_value
                    )
                )

            kpi4, kpi5, kpi6 = st.columns(3)

            with kpi4:

                st.metric(
                    "Minimum",
                    format_number(
                        minimum_value
                    )
                )

            with kpi5:

                st.metric(
                    "Maximum",
                    format_number(
                        maximum_value
                    )
                )

            with kpi6:

                st.metric(
                    "Std. Deviation",
                    format_number(
                        std_value
                    )
                )

            # ------------------------------------------------
            # TREND
            # ------------------------------------------------

            st.markdown(
                "### 📊 Value Trend"
            )

            trend_data = numeric_series.tail(100)

            trend_df = pd.DataFrame(
                {
                    "Value": trend_data.values
                }
            )

            st.line_chart(
                trend_df,
                use_container_width=True
            )

            # ------------------------------------------------
            # CHANGE DETECTION
            # ------------------------------------------------

            if len(numeric_series) >= 2:

                previous_value = (
                    numeric_series.iloc[-2]
                )

                change = (
                    latest_value
                    - previous_value
                )

                if previous_value != 0:

                    change_percentage = (
                        change
                        / abs(previous_value)
                        * 100
                    )

                else:

                    change_percentage = 0

                st.markdown(
                    "### 📉 Latest Change"
                )

                change_col1, change_col2 = (
                    st.columns(2)
                )

                with change_col1:

                    st.metric(
                        "Absolute Change",
                        format_number(change)
                    )

                with change_col2:

                    st.metric(
                        "Percentage Change",
                        f"{change_percentage:.2f}%"
                    )

    else:

        st.info(
            "No numeric columns are available "
            "for numeric monitoring."
        )

    # ========================================================
    # CATEGORY MONITOR
    # ========================================================

    if non_numeric_columns:

        st.divider()

        st.subheader(
            "📊 Live Category Monitor"
        )

        selected_category = st.selectbox(
            "Select categorical column",
            non_numeric_columns,
            key="live_category_column"
        )

        category_series = (
            df[selected_category]
            .dropna()
            .astype(str)
        )

        if not category_series.empty:

            category_counts = (
                category_series
                .value_counts()
                .head(15)
                .reset_index()
            )

            category_counts.columns = [
                "Category",
                "Count"
            ]

            st.dataframe(
                category_counts,
                use_container_width=True,
                hide_index=True
            )

            # ------------------------------------------------
            # CATEGORY CHART
            # ------------------------------------------------

            st.bar_chart(
                category_counts.set_index(
                    "Category"
                )["Count"],
                use_container_width=True
            )

            # ------------------------------------------------
            # MOST COMMON
            # ------------------------------------------------

            most_common = (
                category_counts.iloc[0]
            )

            st.success(
                f"Most common category: "
                f"**{most_common['Category']}** "
                f"({int(most_common['Count']):,} records)"
            )

    # ========================================================
    # DATA QUALITY MONITOR
    # ========================================================

    st.divider()

    st.subheader(
        "🛡️ Live Data Quality"
    )

    missing_count = int(
        df.isnull()
        .sum()
        .sum()
    )

    duplicate_count = int(
        df.duplicated()
        .sum()
    )

    total_cells = (
        len(df)
        * len(df.columns)
    )

    if total_cells > 0:

        missing_percentage = (
            missing_count
            / total_cells
            * 100
        )

    else:

        missing_percentage = 0

    quality1, quality2, quality3 = (
        st.columns(3)
    )

    with quality1:

        st.metric(
            "Missing Values",
            f"{missing_count:,}"
        )

    with quality2:

        st.metric(
            "Missing %",
            f"{missing_percentage:.2f}%"
        )

    with quality3:

        st.metric(
            "Duplicate Rows",
            f"{duplicate_count:,}"
        )

    # ========================================================
    # MISSING VALUE DETAILS
    # ========================================================

    missing_by_column = (
        df.isnull()
        .sum()
    )

    missing_by_column = (
        missing_by_column[
            missing_by_column > 0
        ]
        .sort_values(
            ascending=False
        )
    )

    if not missing_by_column.empty:

        st.markdown(
            "#### ⚠️ Missing Values by Column"
        )

        missing_table = pd.DataFrame(
            {
                "Column":
                    missing_by_column.index,

                "Missing Values":
                    missing_by_column.values,

                "Missing %":
                    (
                        missing_by_column.values
                        / len(df)
                        * 100
                    ).round(2)
            }
        )

        st.dataframe(
            missing_table,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "✅ No missing values detected."
        )

    # ========================================================
    # OUTLIER DETECTION
    # ========================================================

    if numeric_columns:

        st.divider()

        st.subheader(
            "🚨 Outlier Monitor"
        )

        outlier_results = []

        for column in numeric_columns:

            series = pd.to_numeric(
                df[column],
                errors="coerce"
            ).dropna()

            if len(series) < 4:

                continue

            q1 = series.quantile(
                0.25
            )

            q3 = series.quantile(
                0.75
            )

            iqr = q3 - q1

            if iqr == 0:

                outlier_count = 0

            else:

                lower_bound = (
                    q1
                    - 1.5 * iqr
                )

                upper_bound = (
                    q3
                    + 1.5 * iqr
                )

                outlier_count = int(
                    (
                        (series < lower_bound)
                        |
                        (series > upper_bound)
                    ).sum()
                )

            outlier_results.append(
                {
                    "Column": column,
                    "Outliers": outlier_count,
                    "Outlier %": round(
                        (
                            outlier_count
                            / len(series)
                            * 100
                        ),
                        2
                    )
                }
            )

        if outlier_results:

            outlier_df = (
                pd.DataFrame(
                    outlier_results
                )
                .sort_values(
                    "Outliers",
                    ascending=False
                )
            )

            st.dataframe(
                outlier_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "Not enough numeric data "
                "for outlier detection."
            )

    # ========================================================
    # LATEST RECORDS
    # ========================================================

    st.divider()

    st.subheader(
        "🕐 Latest Records"
    )

    latest_records = (
        df.tail(10)
        .copy()
    )

    st.dataframe(
        latest_records,
        use_container_width=True,
        hide_index=True
    )

    # ========================================================
    # MONITORING TIMESTAMP
    # ========================================================

    current_time = (
        pd.Timestamp.now()
        .strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    )

    st.caption(
        f"Last dashboard refresh: {current_time}"
    )

    # ========================================================
    # AUTOMATIC REFRESH
    # ========================================================

    if st.session_state.live_monitoring:

        st.caption(
            f"🔄 Dashboard will refresh every "
            f"{st.session_state.live_interval} seconds."
        )

        time.sleep(
            st.session_state.live_interval
        )

        st.rerun()


# ============================================================
# NUMBER FORMATTER
# ============================================================

def format_number(value):
    """
    Format numbers professionally.
    """

    try:

        value = float(value)

    except Exception:

        return str(value)

    if np.isnan(value):

        return "N/A"

    if abs(value) >= 1_000_000_000:

        return f"{value / 1_000_000_000:.2f}B"

    if abs(value) >= 1_000_000:

        return f"{value / 1_000_000:.2f}M"

    if abs(value) >= 1_000:

        return f"{value:,.2f}"

    if value.is_integer():

        return f"{int(value):,}"

    return f"{value:.2f}"