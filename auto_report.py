import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px


# ============================================================
# DATASET QUALITY SCORE
# ============================================================

def calculate_quality_score(df):

    if df is None or df.empty:
        return 0

    score = 100.0

    # --------------------------------------------------------
    # Missing values penalty
    # --------------------------------------------------------

    total_cells = df.shape[0] * df.shape[1]

    if total_cells > 0:

        missing_cells = int(
            df.isnull().sum().sum()
        )

        missing_percentage = (
            missing_cells
            / total_cells
            * 100
        )

        score -= min(
            missing_percentage * 0.5,
            30
        )

    # --------------------------------------------------------
    # Duplicate penalty
    # --------------------------------------------------------

    duplicate_count = int(
        df.duplicated().sum()
    )

    if len(df) > 0:

        duplicate_percentage = (
            duplicate_count
            / len(df)
            * 100
        )

        score -= min(
            duplicate_percentage * 0.3,
            15
        )

    # --------------------------------------------------------
    # Constant columns penalty
    # --------------------------------------------------------

    constant_columns = 0

    for column in df.columns:

        if df[column].nunique(
            dropna=True
        ) <= 1:

            constant_columns += 1

    score -= min(
        constant_columns * 2,
        10
    )

    return max(
        0,
        round(score, 1)
    )


# ============================================================
# DATASET PROFILE
# ============================================================

def generate_profile(df):

    numeric_columns = (
        df
        .select_dtypes(
            include="number"
        )
        .columns
        .tolist()
    )

    categorical_columns = (
        df
        .select_dtypes(
            exclude="number"
        )
        .columns
        .tolist()
    )

    missing_total = int(
        df.isnull().sum().sum()
    )

    duplicate_total = int(
        df.duplicated().sum()
    )

    constant_columns = []

    for column in df.columns:

        if df[column].nunique(
            dropna=True
        ) <= 1:

            constant_columns.append(
                column
            )

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "missing_values": missing_total,
        "duplicate_rows": duplicate_total,
        "constant_columns": constant_columns,
    }


# ============================================================
# TOP CATEGORICAL VALUES
# ============================================================

def get_top_categories(df):

    results = []

    categorical_columns = (
        df
        .select_dtypes(
            exclude="number"
        )
        .columns
        .tolist()
    )

    for column in categorical_columns:

        series = (
            df[column]
            .dropna()
            .astype(str)
        )

        if series.empty:
            continue

        counts = (
            series
            .value_counts()
            .head(5)
        )

        for value, count in counts.items():

            percentage = (
                count
                / len(series)
                * 100
            )

            results.append(
                {
                    "Column": column,
                    "Value": value,
                    "Count": int(count),
                    "Percentage": round(
                        percentage,
                        2
                    )
                }
            )

    return pd.DataFrame(results)


# ============================================================
# NUMERIC INSIGHTS
# ============================================================

def get_numeric_insights(df):

    results = []

    numeric_columns = (
        df
        .select_dtypes(
            include="number"
        )
        .columns
        .tolist()
    )

    for column in numeric_columns:

        series = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = series[
            (series < lower)
            | (series > upper)
        ]

        results.append(
            {
                "Column": column,
                "Mean": round(
                    series.mean(),
                    3
                ),
                "Median": round(
                    series.median(),
                    3
                ),
                "Std Dev": round(
                    series.std(),
                    3
                ),
                "Minimum": round(
                    series.min(),
                    3
                ),
                "Maximum": round(
                    series.max(),
                    3
                ),
                "Potential Outliers": int(
                    len(outliers)
                )
            }
        )

    return pd.DataFrame(results)


# ============================================================
# CORRELATION INSIGHTS
# ============================================================

def get_correlation_insights(df):

    numeric_df = (
        df
        .select_dtypes(
            include="number"
        )
    )

    if numeric_df.shape[1] < 2:

        return pd.DataFrame()

    correlation = (
        numeric_df
        .corr()
    )

    results = []

    columns = correlation.columns

    for i in range(
        len(columns)
    ):

        for j in range(
            i + 1,
            len(columns)
        ):

            value = correlation.iloc[
                i,
                j
            ]

            if pd.isna(value):
                continue

            results.append(
                {
                    "Variable 1": columns[i],
                    "Variable 2": columns[j],
                    "Correlation": round(
                        value,
                        3
                    ),
                    "Absolute Correlation": round(
                        abs(value),
                        3
                    )
                }
            )

    result_df = pd.DataFrame(
        results
    )

    if result_df.empty:
        return result_df

    return (
        result_df
        .sort_values(
            "Absolute Correlation",
            ascending=False
        )
        .head(10)
    )


# ============================================================
# AUTOMATIC REPORT
# ============================================================

def show_auto_report(df):

    st.divider()

    st.header(
        "📑 Professional Dataset Report"
    )

    st.write(
        "Automatically generated analytical profile "
        "based on the uploaded dataset."
    )

    if df is None or df.empty:

        st.info(
            "No dataset available."
        )

        return

    profile = generate_profile(df)

    quality_score = calculate_quality_score(
        df
    )

    # ========================================================
    # DATA QUALITY SCORE
    # ========================================================

    st.subheader(
        "🛡️ Data Quality Score"
    )

    score_col1, score_col2 = st.columns(
        [1, 2]
    )

    with score_col1:

        st.metric(
            "Quality Score",
            f"{quality_score}/100"
        )

    with score_col2:

        st.progress(
            quality_score / 100
        )

        if quality_score >= 90:

            st.success(
                "Excellent data quality."
            )

        elif quality_score >= 75:

            st.info(
                "Good data quality with some issues."
            )

        elif quality_score >= 50:

            st.warning(
                "Moderate data quality. Review the dataset."
            )

        else:

            st.error(
                "Poor data quality. Significant cleaning may be required."
            )

    # ========================================================
    # KEY METRICS
    # ========================================================

    st.subheader(
        "📊 Dataset Health"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Records",
        f"{profile['rows']:,}"
    )

    c2.metric(
        "Features",
        f"{profile['columns']:,}"
    )

    c3.metric(
        "Missing Cells",
        f"{profile['missing_values']:,}"
    )

    c4.metric(
        "Duplicates",
        f"{profile['duplicate_rows']:,}"
    )

    # ========================================================
    # DATASET STRUCTURE
    # ========================================================

    st.subheader(
        "🧩 Dataset Structure"
    )

    structure = pd.DataFrame(
        {
            "Metric": [
                "Rows",
                "Columns",
                "Numeric Columns",
                "Non-Numeric Columns",
                "Missing Cells",
                "Duplicate Rows",
                "Constant Columns"
            ],

            "Value": [
                profile["rows"],
                profile["columns"],
                len(
                    profile[
                        "numeric_columns"
                    ]
                ),
                len(
                    profile[
                        "categorical_columns"
                    ]
                ),
                profile[
                    "missing_values"
                ],
                profile[
                    "duplicate_rows"
                ],
                len(
                    profile[
                        "constant_columns"
                    ]
                )
            ]
        }
    )

    st.dataframe(
        structure,
        use_container_width=True,
        hide_index=True
    )

    # ========================================================
    # NUMERIC INSIGHTS
    # ========================================================

    st.subheader(
        "📈 Numeric Feature Analysis"
    )

    numeric_insights = get_numeric_insights(
        df
    )

    if numeric_insights.empty:

        st.info(
            "No numeric features available."
        )

    else:

        st.dataframe(
            numeric_insights,
            use_container_width=True,
            hide_index=True
        )

    # ========================================================
    # CORRELATION INSIGHTS
    # ========================================================

    st.subheader(
        "🔗 Strongest Numeric Relationships"
    )

    correlation_df = get_correlation_insights(
        df
    )

    if correlation_df.empty:

        st.info(
            "At least two suitable numeric columns "
            "are required."
        )

    else:

        st.dataframe(
            correlation_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Correlation indicates statistical association; "
            "it does not establish causation."
        )

    # ========================================================
    # CATEGORY INSIGHTS
    # ========================================================

    st.subheader(
        "🔤 Important Categorical Values"
    )

    category_df = get_top_categories(
        df
    )

    if category_df.empty:

        st.info(
            "No categorical features available."
        )

    else:

        st.dataframe(
            category_df,
            use_container_width=True,
            hide_index=True
        )

    # ========================================================
    # DATA QUALITY ISSUES
    # ========================================================

    st.subheader(
        "⚠️ Potential Data Quality Issues"
    )

    issues = []

    # Missing values
    missing_columns = (
        df.isnull()
        .sum()
    )

    missing_columns = (
        missing_columns[
            missing_columns > 0
        ]
    )

    if not missing_columns.empty:

        for column, count in missing_columns.items():

            percentage = (
                count
                / len(df)
                * 100
            )

            issues.append(
                f"`{column}` contains "
                f"{int(count):,} missing values "
                f"({percentage:.2f}%)."
            )

    # Duplicates
    if profile["duplicate_rows"] > 0:

        issues.append(
            f"The dataset contains "
            f"{profile['duplicate_rows']:,} duplicate rows."
        )

    # Constant columns
    if profile["constant_columns"]:

        issues.append(
            "Constant columns detected: "
            + ", ".join(
                profile[
                    "constant_columns"
                ]
            )
        )

    # No issues
    if not issues:

        st.success(
            "✅ No major automatic data-quality issues were detected."
        )

    else:

        for issue in issues:

            st.warning(
                issue
            )

    # ========================================================
    # AUTOMATIC RECOMMENDATIONS
    # ========================================================

    st.subheader(
        "💡 Recommended Next Steps"
    )

    recommendations = []

    if profile["missing_values"] > 0:

        recommendations.append(
            "Review missing values and determine "
            "whether to impute, remove, or retain them."
        )

    if profile["duplicate_rows"] > 0:

        recommendations.append(
            "Investigate duplicate records before modeling."
        )

    if len(
        profile["numeric_columns"]
    ) >= 2:

        recommendations.append(
            "Investigate relationships between numeric variables."
        )

    if profile[
        "categorical_columns"
    ]:

        recommendations.append(
            "Analyze important categorical distributions."
        )

    if len(
        profile["numeric_columns"]
    ) >= 1:

        recommendations.append(
            "Screen numeric features for potential outliers."
        )

    recommendations.append(
        "Use domain knowledge before interpreting "
        "patterns as meaningful relationships."
    )

    for index, recommendation in enumerate(
        recommendations,
        start=1
    ):

        st.write(
            f"**{index}.** {recommendation}"
        )

    # ========================================================
    # DOWNLOAD REPORT DATA
    # ========================================================

    st.subheader(
        "📥 Report Data"
    )

    report_data = pd.DataFrame(
        {
            "Metric": [
                "Quality Score",
                "Rows",
                "Columns",
                "Missing Values",
                "Duplicate Rows"
            ],

            "Value": [
                quality_score,
                profile["rows"],
                profile["columns"],
                profile["missing_values"],
                profile["duplicate_rows"]
            ]
        }
    )

    csv = report_data.to_csv(
        index=False
    )

    st.download_button(
        "📥 Download Report Summary",
        data=csv,
        file_name="dataset_report.csv",
        mime="text/csv",
        use_container_width=True
    )