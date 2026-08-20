import streamlit as st
import pandas as pd

from gemini_api import ask_gemini


# ============================================================
# DATASET PROFILE
# ============================================================

def create_professional_dataset_profile(
    df,
    filename
):
    """
    Create a structured dataset profile for the AI.

    Pandas calculates the facts.
    Gemini interprets those facts.
    """

    numeric_columns = (
        df
        .select_dtypes(include="number")
        .columns
        .tolist()
    )

    categorical_columns = (
        df
        .select_dtypes(
            include=["object", "category", "bool"]
        )
        .columns
        .tolist()
    )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    missing = (
        df.isnull()
        .sum()
    )

    missing = missing[
        missing > 0
    ]

    missing_dict = {
        str(k): int(v)
        for k, v in missing.items()
    }

    # --------------------------------------------------------
    # Data types
    # --------------------------------------------------------

    data_types = {
        str(column): str(df[column].dtype)
        for column in df.columns
    }

    # --------------------------------------------------------
    # Numeric summary
    # --------------------------------------------------------

    numeric_summary = {}

    if numeric_columns:

        numeric_summary = (
            df[numeric_columns]
            .describe()
            .round(3)
            .to_dict()
        )

    # --------------------------------------------------------
    # Categorical summary
    # --------------------------------------------------------

    categorical_summary = {}

    for column in categorical_columns:

        try:

            counts = (
                df[column]
                .dropna()
                .astype(str)
                .value_counts()
                .head(10)
                .to_dict()
            )

            categorical_summary[
                column
            ] = {
                str(k): int(v)
                for k, v in counts.items()
            }

        except Exception:

            categorical_summary[
                column
            ] = {}

    # --------------------------------------------------------
    # Sample rows
    # --------------------------------------------------------

    sample = (
        df.head(5)
        .copy()
    )

    sample = sample.fillna("")

    sample_records = (
        sample
        .to_dict(
            orient="records"
        )
    )

    # --------------------------------------------------------
    # Duplicate rows
    # --------------------------------------------------------

    duplicate_rows = int(
        df.duplicated().sum()
    )

    # --------------------------------------------------------
    # Memory
    # --------------------------------------------------------

    memory_mb = (
        df.memory_usage(
            deep=True
        ).sum()
        / 1024
        / 1024
    )

    # --------------------------------------------------------
    # PROFILE
    # --------------------------------------------------------

    profile = f"""
============================================================
PROFESSIONAL DATASET PROFILE
============================================================

Dataset name:
{filename}

Dataset dimensions:
Rows: {len(df):,}
Columns: {len(df.columns):,}

Total cells:
{len(df) * len(df.columns):,}

Duplicate rows:
{duplicate_rows:,}

Total missing values:
{int(df.isnull().sum().sum()):,}

Approximate memory usage:
{memory_mb:.2f} MB


============================================================
COLUMN NAMES
============================================================

{list(df.columns)}


============================================================
DATA TYPES
============================================================

{data_types}


============================================================
NUMERIC COLUMNS
============================================================

{numeric_columns}


============================================================
CATEGORICAL / TEXT COLUMNS
============================================================

{categorical_columns}


============================================================
MISSING VALUES
============================================================

{missing_dict}


============================================================
NUMERIC STATISTICS
============================================================

{numeric_summary}


============================================================
TOP CATEGORICAL VALUES
============================================================

{categorical_summary}


============================================================
SAMPLE RECORDS
============================================================

{sample_records}


============================================================
IMPORTANT INSTRUCTION
============================================================

This profile describes the actual uploaded dataset.

Do not assume a specific domain.

Do not invent information.

For exact calculations, Python/Pandas tools are the
source of truth.
"""

    return profile


# ============================================================
# QUICK QUESTIONS
# ============================================================

QUICK_QUESTIONS = {

    "🔍 Dataset Overview":
        """
Give me a professional overview of this dataset.

Explain:

1. What the dataset appears to contain
2. Its likely domain, if reasonably inferable
3. Dataset dimensions
4. Important columns
5. Data types
6. Data quality
7. Potential analysis opportunities

Clearly distinguish facts from interpretation.
Do not invent information.
""",

    "📚 Explain Columns":
        """
Explain the columns in this dataset.

For each important column provide:

- Column name
- Actual data type
- Likely meaning
- Number of unique values
- Missing values
- Possible analytical role

If the meaning cannot be confidently determined
from the dataset, explicitly say so.
""",

    "💡 Generate Insights":
        """
Perform a professional exploratory analysis of this dataset.

Identify:

1. Important patterns
2. Major distributions
3. Dominant categories
4. Missing-value issues
5. Potential outliers
6. Strong numerical relationships
7. Interesting observations
8. Data-quality concerns
9. Possible analytical opportunities
10. Recommended next steps

Use exact values from the Python analysis tools
where applicable.

Do not claim causation from correlation.
""",

    "🧹 Data Quality":
        """
Perform a professional data-quality assessment.

Check:

- Missing values
- Duplicate rows
- Constant columns
- Potential outliers
- Data types
- Unique values
- Suspicious or unusual data patterns
- Possible cleaning requirements

Give practical recommendations.
""",

    "📊 Statistical Analysis":
        """
Perform a statistical overview of this dataset.

Focus on:

- Numeric distributions
- Mean
- Median
- Minimum
- Maximum
- Standard deviation
- Important categorical distributions
- Strong correlations
- Potential outliers

Use exact Python calculations.
""",

    "🎯 Recommendations":
        """
Based on the actual dataset, recommend useful next analyses.

Consider:

- Exploratory Data Analysis
- Visualization
- Statistical analysis
- Feature engineering
- Machine learning possibilities
- Business or research questions

Only recommend techniques that make sense
for the actual dataset.
"""
}


# ============================================================
# DISPLAY AI RESPONSE
# ============================================================

def display_ai_response(
    answer
):

    if not answer:

        st.error(
            "Gemini did not return an answer."
        )

        st.info(
            "The local Pandas analysis engine can "
            "still be used when Gemini is unavailable."
        )

        return

    st.success(
        "Analysis completed."
    )

    st.subheader(
        "🤖 AI Analysis"
    )

    st.markdown(
        answer
    )


# ============================================================
# GEMINI ANALYSIS
# ============================================================

def run_gemini_analysis(
    question,
    dataset_summary,
    df
):

    with st.spinner(
        "Analyzing your dataset..."
    ):

        try:

            answer = ask_gemini(
                question,
                dataset_summary,
                df
            )

            return answer

        except Exception as e:

            st.error(
                f"Analysis error: {e}"
            )

            return None


# ============================================================
# UNIVERSAL AI
# ============================================================

def show_universal_ai(
    df,
    filename
):
    """
    Professional Universal AI interface.

    Works with any CSV dataset.
    """

    st.divider()

    st.header(
        "✨ AI Data Analyst"
    )

    st.write(
        "Ask questions about your dataset using "
        "natural language. Python/Pandas provides "
        "exact calculations while Gemini provides "
        "interpretation and explanations."
    )

    # ========================================================
    # CREATE PROFILE
    # ========================================================

    dataset_summary = (
        create_professional_dataset_profile(
            df,
            filename
        )
    )

    # ========================================================
    # STATUS
    # ========================================================

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Dataset Rows",
            f"{len(df):,}"
        )

    with col2:

        st.metric(
            "Dataset Columns",
            f"{len(df.columns):,}"
        )

    with col3:

        missing_count = int(
            df.isnull()
            .sum()
            .sum()
        )

        st.metric(
            "Missing Values",
            f"{missing_count:,}"
        )

    # ========================================================
    # QUICK ANALYSIS
    # ========================================================

    st.subheader(
        "⚡ Quick Analysis"
    )

    quick_columns = st.columns(3)

    quick_items = list(
        QUICK_QUESTIONS.items()
    )

    for index, (
        label,
        question
    ) in enumerate(
        quick_items
    ):

        with quick_columns[
            index % 3
        ]:

            if st.button(
                label,
                use_container_width=True,
                key=f"quick_ai_{index}"
            ):

                st.session_state[
                    "selected_ai_question"
                ] = question

    # ========================================================
    # CUSTOM QUESTION
    # ========================================================

    st.subheader(
        "💬 Ask Your Own Question"
    )

    selected_question = st.session_state.get(
        "selected_ai_question",
        ""
    )

    question = st.text_area(
        "Your question",
        value=selected_question,
        placeholder=(
            "Examples:\n"
            "• Which category is most common?\n"
            "• What is the average value of salary?\n"
            "• Which columns have missing values?\n"
            "• What are the strongest correlations?\n"
            "• What patterns can you find?\n"
            "• Is this dataset suitable for machine learning?"
        ),
        height=130,
        key="universal_ai_question"
    )

    # ========================================================
    # ANALYZE
    # ========================================================

    if st.button(
        "🚀 Analyze Dataset",
        type="primary",
        use_container_width=True,
        key="universal_ai_analyze"
    ):

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

            return

        answer = run_gemini_analysis(
            question,
            dataset_summary,
            df
        )

        display_ai_response(
            answer
        )

    # ========================================================
    # DATASET PROFILE
    # ========================================================

    with st.expander(
        "🔎 View Dataset Profile"
    ):

        st.code(
            dataset_summary,
            language="text"
        )

    # ========================================================
    # AI METHODOLOGY
    # ========================================================

    with st.expander(
        "🧠 How the AI Analysis Works"
    ):

        st.markdown(
            """
### 1. 📂 Dataset Upload

Your CSV is loaded using **Pandas**.

### 2. 🔎 Dataset Profiling

The application automatically detects:

- Rows
- Columns
- Data types
- Missing values
- Duplicate rows
- Numeric columns
- Categorical columns
- Unique values
- Statistical summaries
- Sample records

### 3. 🧮 Exact Analysis

Pandas performs calculations such as:

- Counts
- Percentages
- Mean
- Median
- Min / Max
- Correlations
- Missing-value analysis
- Grouped statistics
- Outlier detection

### 4. ✨ AI Interpretation

Gemini receives the verified analysis and explains
the results in natural language.

### 5. 🎯 Universal Dataset Support

The application does **not** assume that your dataset
is about satellites, healthcare, finance, sales or any
other specific domain.

It analyzes the structure and content of the uploaded
dataset dynamically.
"""
        )

    # ========================================================
    # ACCURACY NOTICE
    # ========================================================

    st.caption(
        "🎯 Accuracy design: numerical results are calculated "
        "with Python/Pandas whenever possible. Gemini is used "
        "primarily for interpretation and natural-language "
        "explanations."
    )