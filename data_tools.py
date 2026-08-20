import pandas as pd
import numpy as np


# ============================================================
# HELPER
# ============================================================

def _check_dataframe(df):
    """Validate that the input is a Pandas DataFrame."""

    if df is None:
        raise ValueError("Dataset is None.")

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Expected a pandas DataFrame."
        )


def _check_column(df, column):
    """Validate that a column exists."""

    if column not in df.columns:

        raise ValueError(
            f"Column '{column}' was not found in the dataset."
        )


# ============================================================
# DATASET OVERVIEW
# ============================================================

def dataset_overview(df):
    """
    Return exact high-level information about the dataset.
    """

    _check_dataframe(df)

    total_cells = (
        df.shape[0] * df.shape[1]
    )

    missing_cells = int(
        df.isnull().sum().sum()
    )

    missing_percentage = (
        missing_cells / total_cells * 100
        if total_cells > 0
        else 0
    )

    return {
        "rows": int(df.shape[0]),

        "columns": int(df.shape[1]),

        "column_names": [
            str(column)
            for column in df.columns
        ],

        "missing_values": missing_cells,

        "missing_percentage": round(
            missing_percentage,
            2
        ),

        "duplicate_rows": int(
            df.duplicated().sum()
        ),

        "memory_usage_mb": round(
            df.memory_usage(
                deep=True
            ).sum() / 1024 / 1024,
            2
        )
    }


# ============================================================
# COLUMN INFORMATION
# ============================================================

def column_information(df):
    """
    Return detailed information for every column.
    """

    _check_dataframe(df)

    results = []

    for column in df.columns:

        series = df[column]

        missing = int(
            series.isna().sum()
        )

        non_null = int(
            series.notna().sum()
        )

        unique = int(
            series.nunique(
                dropna=True
            )
        )

        results.append({

            "column": str(column),

            "dtype": str(
                series.dtype
            ),

            "missing": missing,

            "missing_percentage": round(
                missing / len(df) * 100,
                2
            ) if len(df) > 0 else 0,

            "non_null": non_null,

            "unique": unique,

            "unique_percentage": round(
                unique / len(df) * 100,
                2
            ) if len(df) > 0 else 0,

            "example_values": [
                str(value)
                for value in (
                    series
                    .dropna()
                    .head(5)
                    .tolist()
                )
            ]
        })

    return results


# ============================================================
# VALUE COUNTS
# ============================================================

def value_counts(
    df,
    column,
    n=10
):
    """
    Return exact value frequencies.
    """

    _check_dataframe(df)

    _check_column(
        df,
        column
    )

    counts = (
        df[column]
        .value_counts(
            dropna=False
        )
        .head(n)
    )

    results = []

    for value, count in counts.items():

        if pd.isna(value):

            value_display = "Missing"

        else:

            value_display = str(
                value
            )

        results.append({

            "value": value_display,

            "count": int(count),

            "percentage": round(
                count / len(df) * 100,
                2
            ) if len(df) > 0 else 0
        })

    return results


# ============================================================
# NUMERIC SUMMARY
# ============================================================

def numeric_summary(
    df,
    column
):
    """
    Calculate exact statistics for a numeric column.
    """

    _check_dataframe(df)

    _check_column(
        df,
        column
    )

    series = pd.to_numeric(
        df[column],
        errors="coerce"
    ).dropna()

    if series.empty:

        raise ValueError(
            f"Column '{column}' does not contain numeric data."
        )

    return {

        "column": str(column),

        "count": int(
            series.count()
        ),

        "missing": int(
            df[column].isna().sum()
        ),

        "mean": round(
            float(series.mean()),
            4
        ),

        "median": round(
            float(series.median()),
            4
        ),

        "minimum": round(
            float(series.min()),
            4
        ),

        "maximum": round(
            float(series.max()),
            4
        ),

        "standard_deviation": round(
            float(series.std()),
            4
        ),

        "variance": round(
            float(series.var()),
            4
        ),

        "q1": round(
            float(series.quantile(0.25)),
            4
        ),

        "q3": round(
            float(series.quantile(0.75)),
            4
        ),

        "range": round(
            float(
                series.max()
                - series.min()
            ),
            4
        )
    }


# ============================================================
# ALL NUMERIC SUMMARIES
# ============================================================

def all_numeric_summaries(df):
    """
    Calculate statistics for every numeric column.
    """

    _check_dataframe(df)

    numeric_columns = (
        df
        .select_dtypes(
            include="number"
        )
        .columns
    )

    results = {}

    for column in numeric_columns:

        try:

            results[str(column)] = (
                numeric_summary(
                    df,
                    column
                )
            )

        except Exception:

            continue

    return results


# ============================================================
# MISSING VALUE ANALYSIS
# ============================================================

def missing_value_analysis(df):
    """
    Return exact missing-value statistics.
    """

    _check_dataframe(df)

    results = []

    for column in df.columns:

        missing = int(
            df[column].isna().sum()
        )

        percentage = (
            missing / len(df) * 100
            if len(df) > 0
            else 0
        )

        results.append({

            "column": str(column),

            "missing_values": missing,

            "missing_percentage": round(
                percentage,
                2
            ),

            "complete_values": int(
                df[column].notna().sum()
            )
        })

    # Most missing columns first

    results.sort(
        key=lambda x: x[
            "missing_values"
        ],
        reverse=True
    )

    return results


# ============================================================
# TOP CATEGORIES
# ============================================================

def top_categories(
    df,
    column,
    n=10
):
    """
    Return the most common categories.
    """

    _check_dataframe(df)

    _check_column(
        df,
        column
    )

    if n <= 0:

        n = 10

    return value_counts(
        df,
        column,
        n
    )


# ============================================================
# UNIQUE VALUES
# ============================================================

def unique_values(
    df,
    column,
    max_values=100
):
    """
    Return unique values for a column.
    """

    _check_dataframe(df)

    _check_column(
        df,
        column
    )

    series = df[column]

    unique_count = int(
        series.nunique(
            dropna=True
        )
    )

    values = (
        series
        .dropna()
        .unique()
        .tolist()
    )

    values = [
        str(value)
        for value in values[:max_values]
    ]

    return {

        "column": str(column),

        "unique_count": unique_count,

        "returned_values": len(values),

        "values": values,

        "truncated": (
            unique_count > max_values
        )
    }


# ============================================================
# CORRELATION
# ============================================================

def correlation(
    df,
    column1,
    column2
):
    """
    Calculate Pearson correlation between
    two numeric columns.
    """

    _check_dataframe(df)

    _check_column(
        df,
        column1
    )

    _check_column(
        df,
        column2
    )

    x = pd.to_numeric(
        df[column1],
        errors="coerce"
    )

    y = pd.to_numeric(
        df[column2],
        errors="coerce"
    )

    valid = pd.concat(
        [x, y],
        axis=1
    ).dropna()

    if len(valid) < 2:

        raise ValueError(
            "Not enough valid observations "
            "to calculate correlation."
        )

    coefficient = valid.iloc[:, 0].corr(
        valid.iloc[:, 1]
    )

    return {

        "column1": str(column1),

        "column2": str(column2),

        "correlation": round(
            float(coefficient),
            4
        ),

        "observations": int(
            len(valid)
        )
    }


# ============================================================
# CORRELATION MATRIX
# ============================================================

def correlation_matrix(df):
    """
    Calculate the complete numeric correlation matrix.
    """

    _check_dataframe(df)

    numeric_df = (
        df
        .select_dtypes(
            include="number"
        )
    )

    if numeric_df.shape[1] < 2:

        return {}

    matrix = numeric_df.corr()

    return (
        matrix
        .round(4)
        .to_dict()
    )


# ============================================================
# FILTER DATA
# ============================================================

def filter_data(
    df,
    column,
    value
):
    """
    Find rows matching a value.
    """

    _check_dataframe(df)

    _check_column(
        df,
        column
    )

    value_string = str(
        value
    ).strip().lower()

    series = (
        df[column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    mask = (
        series == value_string
    )

    matching_rows = df.loc[
        mask
    ]

    return {

        "column": str(column),

        "value": str(value),

        "matching_rows": int(
            len(matching_rows)
        ),

        "percentage": round(
            len(matching_rows)
            / len(df)
            * 100,
            2
        ) if len(df) > 0 else 0
    }


# ============================================================
# YEAR DISTRIBUTION
# ============================================================

def year_distribution(
    df,
    column
):
    """
    Count records by year from a date-like column.
    """

    _check_dataframe(df)

    _check_column(
        df,
        column
    )

    dates = pd.to_datetime(
        df[column],
        errors="coerce"
    )

    valid_dates = dates.dropna()

    if valid_dates.empty:

        raise ValueError(
            f"Column '{column}' could not be interpreted as dates."
        )

    counts = (
        valid_dates
        .dt.year
        .value_counts()
        .sort_index()
    )

    return [
        {
            "year": int(year),
            "count": int(count)
        }

        for year, count
        in counts.items()
    ]


# ============================================================
# GROUPED MEAN
# ============================================================

def grouped_mean(
    df,
    category_column,
    numeric_column
):
    """
    Calculate the mean of a numeric column
    grouped by another column.
    """

    _check_dataframe(df)

    _check_column(
        df,
        category_column
    )

    _check_column(
        df,
        numeric_column
    )

    numeric_series = pd.to_numeric(
        df[numeric_column],
        errors="coerce"
    )

    temporary = pd.DataFrame({

        "category": df[
            category_column
        ],

        "value": numeric_series

    })

    temporary = temporary.dropna(
        subset=["category", "value"]
    )

    if temporary.empty:

        raise ValueError(
            "No valid data available for grouping."
        )

    grouped = (
        temporary
        .groupby("category")[
            "value"
        ]
        .agg(
            ["count", "mean"]
        )
        .sort_values(
            "mean",
            ascending=False
        )
    )

    results = []

    for category, row in grouped.iterrows():

        results.append({

            "category": str(
                category
            ),

            "count": int(
                row["count"]
            ),

            "mean": round(
                float(row["mean"]),
                4
            )
        })

    return results


# ============================================================
# OUTLIER ANALYSIS
# ============================================================

def outlier_analysis(
    df,
    column
):
    """
    Detect potential outliers using the IQR method.
    """

    _check_dataframe(df)

    _check_column(
        df,
        column
    )

    series = pd.to_numeric(
        df[column],
        errors="coerce"
    ).dropna()

    if series.empty:

        raise ValueError(
            f"Column '{column}' is not numeric."
        )

    q1 = series.quantile(0.25)

    q3 = series.quantile(0.75)

    iqr = q3 - q1

    lower_bound = (
        q1 - 1.5 * iqr
    )

    upper_bound = (
        q3 + 1.5 * iqr
    )

    outliers = series[
        (series < lower_bound)
        |
        (series > upper_bound)
    ]

    return {

        "column": str(column),

        "q1": round(
            float(q1),
            4
        ),

        "q3": round(
            float(q3),
            4
        ),

        "iqr": round(
            float(iqr),
            4
        ),

        "lower_bound": round(
            float(lower_bound),
            4
        ),

        "upper_bound": round(
            float(upper_bound),
            4
        ),

        "outlier_count": int(
            len(outliers)
        ),

        "outlier_percentage": round(
            len(outliers)
            / len(series)
            * 100,
            2
        )
    }


# ============================================================
# DATASET OUTLIER SUMMARY
# ============================================================

def all_outlier_analysis(df):
    """
    Detect potential outliers in all numeric columns.
    """

    _check_dataframe(df)

    numeric_columns = (
        df
        .select_dtypes(
            include="number"
        )
        .columns
    )

    results = {}

    for column in numeric_columns:

        try:

            results[str(column)] = (
                outlier_analysis(
                    df,
                    column
                )
            )

        except Exception:

            continue

    return results


# ============================================================
# CONSTANT COLUMNS
# ============================================================

def constant_columns(df):
    """
    Find columns containing only one unique value.
    """

    _check_dataframe(df)

    result = []

    for column in df.columns:

        if (
            df[column]
            .nunique(
                dropna=False
            )
            <= 1
        ):

            result.append(
                str(column)
            )

    return result


# ============================================================
# DATASET SAMPLE
# ============================================================

def dataset_sample(
    df,
    n=5
):
    """
    Return a small safe dataset sample.
    """

    _check_dataframe(df)

    sample = (
        df
        .head(n)
        .copy()
    )

    sample = sample.replace(
        {
            np.nan: None
        }
    )

    return sample.to_dict(
        orient="records"
    )


# ============================================================
# COMPREHENSIVE DATASET ANALYSIS
# ============================================================

def comprehensive_analysis(df):
    """
    Generate a complete machine-readable analysis
    of the uploaded dataset.
    """

    _check_dataframe(df)

    return {

        "overview":
            dataset_overview(df),

        "columns":
            column_information(df),

        "missing_values":
            missing_value_analysis(df),

        "numeric_summary":
            all_numeric_summaries(df),

        "correlations":
            correlation_matrix(df),

        "outliers":
            all_outlier_analysis(df),

        "constant_columns":
            constant_columns(df),

        "sample":
            dataset_sample(df)
    }


# ============================================================
# MODULE TEST
# ============================================================

if __name__ == "__main__":

    sample_df = pd.DataFrame({

        "Name": [
            "Alice",
            "Bob",
            "Charlie",
            "David"
        ],

        "Age": [
            22,
            25,
            30,
            28
        ],

        "Department": [
            "IT",
            "HR",
            "IT",
            "Finance"
        ],

        "Salary": [
            50000,
            60000,
            75000,
            65000
        ]
    })

    print(
        "Testing data_tools.py..."
    )

    print(
        dataset_overview(
            sample_df
        )
    )

    print(
        numeric_summary(
            sample_df,
            "Salary"
        )
    )

    print(
        value_counts(
            sample_df,
            "Department"
        )
    )

    print(
        grouped_mean(
            sample_df,
            "Department",
            "Salary"
        )
    )

    print(
        "Data tools working correctly."
    )