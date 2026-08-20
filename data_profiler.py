import pandas as pd
import numpy as np


# ============================================================
# UNIVERSAL DATA PROFILER
# ============================================================

def profile_dataset(df):
    """
    Automatically profile ANY Pandas DataFrame.

    Detects:
    - Numeric columns
    - Categorical columns
    - Date columns
    - Boolean columns
    - ID-like columns
    - High-cardinality columns
    - Missing-value-heavy columns
    """

    if df is None or df.empty:
        return {
            "rows": 0,
            "columns": 0,
            "numeric_columns": [],
            "categorical_columns": [],
            "date_columns": [],
            "boolean_columns": [],
            "id_columns": [],
            "high_cardinality_columns": [],
            "missing_heavy_columns": [],
            "column_profiles": []
        }

    rows = len(df)
    columns = len(df.columns)

    numeric_columns = []
    categorical_columns = []
    date_columns = []
    boolean_columns = []
    id_columns = []
    high_cardinality_columns = []
    missing_heavy_columns = []

    column_profiles = []

    # ========================================================
    # ANALYZE EACH COLUMN
    # ========================================================

    for column in df.columns:

        series = df[column]

        dtype = str(series.dtype)

        missing_count = int(series.isna().sum())

        missing_percentage = (
            missing_count / rows * 100
            if rows > 0
            else 0
        )

        unique_count = int(
            series.nunique(dropna=True)
        )

        unique_percentage = (
            unique_count / rows * 100
            if rows > 0
            else 0
        )

        # ----------------------------------------------------
        # INITIAL TYPE
        # ----------------------------------------------------

        column_type = "unknown"

        # ----------------------------------------------------
        # BOOLEAN
        # ----------------------------------------------------

        if pd.api.types.is_bool_dtype(series):

            column_type = "boolean"

            boolean_columns.append(column)

        # ----------------------------------------------------
        # NUMERIC
        # ----------------------------------------------------

        elif pd.api.types.is_numeric_dtype(series):

            column_type = "numeric"

            numeric_columns.append(column)

        # ----------------------------------------------------
        # DATETIME
        # ----------------------------------------------------

        elif pd.api.types.is_datetime64_any_dtype(series):

            column_type = "date"

            date_columns.append(column)

        else:

            # =================================================
            # TRY DATE DETECTION
            # =================================================

            sample = (
                series
                .dropna()
                .astype(str)
                .head(100)
            )

            detected_as_date = False

            if len(sample) > 0:

                parsed_dates = pd.to_datetime(
                    sample,
                    errors="coerce"
                )

                valid_ratio = (
                    parsed_dates.notna().mean()
                )

                if valid_ratio >= 0.8:

                    column_type = "date"

                    date_columns.append(column)

                    detected_as_date = True

            # =================================================
            # CATEGORICAL
            # =================================================

            if not detected_as_date:

                column_type = "categorical"

                categorical_columns.append(column)

        # ====================================================
        # ID DETECTION
        # ====================================================

        column_lower = str(column).lower()

        id_keywords = [
            "id",
            "identifier",
            "code",
            "number",
            "no.",
            "serial",
            "index",
            "uuid"
        ]

        looks_like_id = any(
            keyword in column_lower
            for keyword in id_keywords
        )

        # High uniqueness is also a strong ID signal
        if rows > 0:

            if unique_percentage >= 95:

                if not pd.api.types.is_bool_dtype(series):

                    looks_like_id = True

        if looks_like_id:

            id_columns.append(column)

        # ====================================================
        # HIGH CARDINALITY
        # ====================================================

        if rows > 0:

            if unique_percentage >= 50:

                high_cardinality_columns.append(
                    column
                )

        # ====================================================
        # MISSING-HEAVY COLUMN
        # ====================================================

        if missing_percentage >= 30:

            missing_heavy_columns.append(
                column
            )

        # ====================================================
        # BASIC PROFILE
        # ====================================================

        profile = {
            "column": column,
            "dtype": dtype,
            "detected_type": column_type,
            "missing": missing_count,
            "missing_%": round(
                missing_percentage,
                2
            ),
            "unique": unique_count,
            "unique_%": round(
                unique_percentage,
                2
            ),
            "is_id_like": looks_like_id
        }

        column_profiles.append(
            profile
        )

    # ========================================================
    # RETURN PROFILE
    # ========================================================

    return {

        "rows": rows,

        "columns": columns,

        "numeric_columns": numeric_columns,

        "categorical_columns": categorical_columns,

        "date_columns": date_columns,

        "boolean_columns": boolean_columns,

        "id_columns": list(
            dict.fromkeys(id_columns)
        ),

        "high_cardinality_columns": list(
            dict.fromkeys(
                high_cardinality_columns
            )
        ),

        "missing_heavy_columns": list(
            dict.fromkeys(
                missing_heavy_columns
            )
        ),

        "column_profiles": column_profiles
    }


# ============================================================
# DATASET QUALITY SCORE
# ============================================================

def calculate_quality_score(df):
    """
    Calculate a simple dataset quality score from 0-100.

    The score considers:
    - Missing values
    - Duplicate rows
    - Empty columns
    """

    if df is None or df.empty:

        return 0

    rows = len(df)
    columns = len(df.columns)

    # ========================================================
    # MISSING DATA PENALTY
    # ========================================================

    total_cells = rows * columns

    missing_cells = int(
        df.isnull().sum().sum()
    )

    missing_ratio = (
        missing_cells / total_cells
        if total_cells > 0
        else 0
    )

    missing_penalty = (
        missing_ratio * 50
    )

    # ========================================================
    # DUPLICATE PENALTY
    # ========================================================

    duplicate_ratio = (
        df.duplicated().sum() / rows
        if rows > 0
        else 0
    )

    duplicate_penalty = (
        duplicate_ratio * 30
    )

    # ========================================================
    # EMPTY COLUMN PENALTY
    # ========================================================

    empty_columns = 0

    for column in df.columns:

        if df[column].isna().all():

            empty_columns += 1

    empty_ratio = (
        empty_columns / columns
        if columns > 0
        else 0
    )

    empty_penalty = (
        empty_ratio * 20
    )

    # ========================================================
    # FINAL SCORE
    # ========================================================

    score = 100

    score -= missing_penalty
    score -= duplicate_penalty
    score -= empty_penalty

    score = max(
        0,
        min(100, score)
    )

    return round(
        score,
        2
    )


# ============================================================
# QUALITY LABEL
# ============================================================

def quality_label(score):
    """
    Convert quality score into a readable label.
    """

    if score >= 90:

        return "Excellent"

    elif score >= 75:

        return "Good"

    elif score >= 60:

        return "Fair"

    elif score >= 40:

        return "Needs Cleaning"

    else:

        return "Poor"


# ============================================================
# DATASET PROFILE TEXT
# ============================================================

def create_profile_text(df, filename=None):
    """
    Create a structured text profile that can be
    safely sent to an AI model.
    """

    profile = profile_dataset(df)

    quality_score = calculate_quality_score(
        df
    )

    quality = quality_label(
        quality_score
    )

    text = f"""
UNIVERSAL DATASET PROFILE

Dataset:
{filename or "Uploaded Dataset"}

Rows:
{profile["rows"]}

Columns:
{profile["columns"]}

Dataset Quality Score:
{quality_score}/100

Dataset Quality:
{quality}

Numeric Columns:
{profile["numeric_columns"]}

Categorical Columns:
{profile["categorical_columns"]}

Date Columns:
{profile["date_columns"]}

Boolean Columns:
{profile["boolean_columns"]}

ID-like Columns:
{profile["id_columns"]}

High Cardinality Columns:
{profile["high_cardinality_columns"]}

Missing-heavy Columns:
{profile["missing_heavy_columns"]}

Column Details:
"""

    for item in profile["column_profiles"]:

        text += f"""
- {item["column"]}
  Data Type: {item["dtype"]}
  Detected Type: {item["detected_type"]}
  Missing: {item["missing"]} ({item["missing_%"]}%)
  Unique: {item["unique"]} ({item["unique_%"]}%)
  ID-like: {item["is_id_like"]}
"""

    return text


# ============================================================
# MODULE TEST
# ============================================================

if __name__ == "__main__":

    sample = pd.DataFrame({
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

        "Join_Date": [
            "2024-01-10",
            "2024-02-15",
            "2024-03-20",
            "2024-04-10"
        ],

        "Department": [
            "IT",
            "HR",
            "IT",
            "Finance"
        ],

        "Employee_ID": [
            1001,
            1002,
            1003,
            1004
        ]
    })

    print(
        create_profile_text(
            sample,
            "Sample Dataset"
        )
    )