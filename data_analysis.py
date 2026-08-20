import pandas as pd


# ============================================================
# BASIC DATASET INFORMATION
# ============================================================

def get_basic_info(df):
    """
    Return basic information about a dataset.
    """

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(
            df.isnull().sum().sum()
        ),
        "duplicate_rows": int(
            df.duplicated().sum()
        )
    }


# ============================================================
# COLUMN TYPES
# ============================================================

def get_column_types(df):
    """
    Create a professional column information table.
    """

    result = []

    for column in df.columns:

        dtype = str(
            df[column].dtype
        )

        missing = int(
            df[column].isnull().sum()
        )

        unique = int(
            df[column].nunique()
        )

        missing_percentage = (
            missing / len(df) * 100
            if len(df) > 0
            else 0
        )

        result.append(
            {
                "Column": column,
                "Data Type": dtype,
                "Missing Values": missing,
                "Missing %": round(
                    missing_percentage,
                    2
                ),
                "Unique Values": unique
            }
        )

    return pd.DataFrame(result)


# ============================================================
# NUMERIC SUMMARY
# ============================================================

def get_numeric_summary(df):
    """
    Return statistical summary of numeric columns.
    """

    numeric_columns = (
        df.select_dtypes(
            include="number"
        )
        .columns
    )

    if len(numeric_columns) == 0:

        return None

    summary = (
        df[numeric_columns]
        .describe()
        .T
        .round(2)
    )

    summary["missing"] = (
        df[numeric_columns]
        .isnull()
        .sum()
    )

    summary["unique"] = (
        df[numeric_columns]
        .nunique()
    )

    return summary


# ============================================================
# MISSING VALUE ANALYSIS
# ============================================================

def get_missing_values(df):
    """
    Return missing-value statistics.
    """

    missing = (
        df.isnull()
        .sum()
        .reset_index()
    )

    missing.columns = [
        "Column",
        "Missing Values"
    ]

    missing["Missing %"] = (
        missing["Missing Values"]
        / len(df)
        * 100
    ).round(2)

    return missing[
        missing["Missing Values"] > 0
    ]


# ============================================================
# CATEGORICAL SUMMARY
# ============================================================

def get_categorical_summary(df):
    """
    Return top values for categorical columns.
    """

    categorical_columns = (
        df.select_dtypes(
            exclude="number"
        )
        .columns
    )

    results = []

    for column in categorical_columns:

        counts = (
            df[column]
            .astype(str)
            .value_counts()
            .head(10)
        )

        for value, count in counts.items():

            results.append(
                {
                    "Column": column,
                    "Value": value,
                    "Count": int(count)
                }
            )

    return pd.DataFrame(results)


# ============================================================
# DATASET PROFILE
# ============================================================

def create_dataset_profile(df, filename):
    """
    Create a compact dataset profile for AI analysis.
    """

    numeric_columns = (
        df.select_dtypes(
            include="number"
        )
        .columns
        .tolist()
    )

    categorical_columns = (
        df.select_dtypes(
            exclude="number"
        )
        .columns
        .tolist()
    )

    missing = (
        df.isnull()
        .sum()
    )

    missing = (
        missing[
            missing > 0
        ]
        .to_dict()
    )

    if numeric_columns:

        numeric_summary = (
            df[numeric_columns]
            .describe()
            .round(2)
            .to_dict()
        )

        correlation = (
            df[numeric_columns]
            .corr()
            .round(2)
            .to_dict()
        )

    else:

        numeric_summary = {}
        correlation = {}

    categorical_summary = {}

    for column in categorical_columns:

        categorical_summary[column] = (
            df[column]
            .dropna()
            .astype(str)
            .value_counts()
            .head(10)
            .to_dict()
        )

    sample_rows = (
        df.head(5)
        .fillna("")
        .to_dict(
            orient="records"
        )
    )

    return f"""
DATASET PROFILE

Dataset name:
{filename}

Rows:
{len(df)}

Columns:
{len(df.columns)}

Column names:
{list(df.columns)}

Data types:
{df.dtypes.astype(str).to_dict()}

Numeric columns:
{numeric_columns}

Categorical columns:
{categorical_columns}

Missing values:
{missing}

Total missing values:
{int(df.isnull().sum().sum())}

Duplicate rows:
{int(df.duplicated().sum())}

Numeric summary:
{numeric_summary}

Categorical distributions:
{categorical_summary}

Correlation matrix:
{correlation}

Sample rows:
{sample_rows}
"""