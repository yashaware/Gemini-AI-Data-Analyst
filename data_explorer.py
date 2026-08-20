import pandas as pd
import streamlit as st


def show_data_explorer(df):
    """
    Professional interactive data explorer.
    Works with any pandas DataFrame.
    """

    st.divider()

    st.header("🔬 Data Explorer")

    st.write(
        "Explore individual columns, values, distributions "
        "and exact statistics without using the AI API."
    )

    if df is None or df.empty:
        st.info("No dataset available.")
        return

    # ========================================================
    # COLUMN SELECTOR
    # ========================================================

    columns = df.columns.tolist()

    selected_column = st.selectbox(
        "Select a column to investigate",
        columns,
        key="explorer_column"
    )

    series = df[selected_column]

    # ========================================================
    # COLUMN OVERVIEW
    # ========================================================

    st.subheader("📋 Column Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Data Type",
        str(series.dtype)
    )

    col2.metric(
        "Records",
        f"{len(series):,}"
    )

    col3.metric(
        "Missing",
        f"{series.isna().sum():,}"
    )

    col4.metric(
        "Unique",
        f"{series.nunique(dropna=True):,}"
    )

    # ========================================================
    # MISSING %
    # ========================================================

    missing_count = int(series.isna().sum())

    missing_percentage = (
        missing_count / len(series) * 100
        if len(series) > 0
        else 0
    )

    st.caption(
        f"Missing values: {missing_percentage:.2f}%"
    )

    # ========================================================
    # NUMERIC COLUMN
    # ========================================================

    if pd.api.types.is_numeric_dtype(series):

        st.subheader("📈 Numeric Analysis")

        numeric_series = series.dropna()

        if numeric_series.empty:

            st.warning(
                "This column contains no valid numeric values."
            )

            return

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Mean",
            f"{numeric_series.mean():,.4f}"
        )

        c2.metric(
            "Median",
            f"{numeric_series.median():,.4f}"
        )

        c3.metric(
            "Minimum",
            f"{numeric_series.min():,.4f}"
        )

        c4.metric(
            "Maximum",
            f"{numeric_series.max():,.4f}"
        )

        statistics = pd.DataFrame(
            {
                "Statistic": [
                    "Count",
                    "Mean",
                    "Median",
                    "Standard Deviation",
                    "Minimum",
                    "25th Percentile",
                    "75th Percentile",
                    "Maximum"
                ],

                "Value": [
                    numeric_series.count(),
                    numeric_series.mean(),
                    numeric_series.median(),
                    numeric_series.std(),
                    numeric_series.min(),
                    numeric_series.quantile(0.25),
                    numeric_series.quantile(0.75),
                    numeric_series.max()
                ]
            }
        )

        st.dataframe(
            statistics,
            use_container_width=True,
            hide_index=True
        )

        # ====================================================
        # OUTLIER DETECTION
        # ====================================================

        st.subheader("🚨 Outlier Screening")

        q1 = numeric_series.quantile(0.25)
        q3 = numeric_series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = numeric_series[
            (numeric_series < lower_bound)
            | (numeric_series > upper_bound)
        ]

        outlier_percentage = (
            len(outliers)
            / len(numeric_series)
            * 100
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Potential Outliers",
            f"{len(outliers):,}"
        )

        c2.metric(
            "Outlier %",
            f"{outlier_percentage:.2f}%"
        )

        c3.metric(
            "IQR",
            f"{iqr:,.4f}"
        )

        st.caption(
            "Outliers are screened using the IQR rule. "
            "They are not automatically errors."
        )

    # ========================================================
    # CATEGORICAL / TEXT COLUMN
    # ========================================================

    else:

        st.subheader("🔤 Category Analysis")

        counts = (
            series
            .fillna("[Missing]")
            .astype(str)
            .value_counts()
            .head(20)
        )

        if counts.empty:

            st.info(
                "No values available for analysis."
            )

            return

        category_table = (
            counts
            .rename("Count")
            .reset_index()
        )

        category_table.columns = [
            "Value",
            "Count"
        ]

        category_table["Percentage"] = (
            category_table["Count"]
            / len(series)
            * 100
        ).round(2)

        st.dataframe(
            category_table,
            use_container_width=True,
            hide_index=True
        )

        # ====================================================
        # TOP CATEGORY
        # ====================================================

        if not counts.empty:

            top_value = counts.index[0]
            top_count = counts.iloc[0]

            top_percentage = (
                top_count
                / len(series)
                * 100
            )

            st.success(
                f"Most common value: **{top_value}** "
                f"({top_count:,} records, "
                f"{top_percentage:.2f}%)"
            )


# ============================================================
# DATA QUALITY DETAILS
# ============================================================

def show_data_quality(df):

    st.divider()

    st.header("🛡️ Advanced Data Quality")

    if df is None or df.empty:
        return

    results = []

    for column in df.columns:

        series = df[column]

        missing = int(series.isna().sum())

        unique = int(
            series.nunique(
                dropna=True
            )
        )

        duplicated_values = int(
            series.duplicated(
                keep=False
            ).sum()
        )

        results.append(
            {
                "Column": column,
                "Data Type": str(series.dtype),
                "Missing": missing,
                "Missing %": round(
                    missing / len(df) * 100,
                    2
                ),
                "Unique": unique,
                "Duplicate Values": duplicated_values
            }
        )

    quality_df = pd.DataFrame(results)

    st.dataframe(
        quality_df,
        use_container_width=True,
        hide_index=True
    )