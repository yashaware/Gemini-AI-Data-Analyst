import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from auto_report import show_auto_report
from live_dashboard import show_live_dashboard
from gemini_api import ask_gemini
from data_explorer import (
    show_data_explorer,
    show_data_quality
)
from date_analysis import show_date_analysis


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Gemini AI Data Analyst",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 0px;
    }

    .subtitle {
        font-size: 18px;
        color: #777;
        margin-bottom: 25px;
    }

    .ai-card {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.25);
        margin-bottom: 15px;
    }

    .small-text {
        font-size: 14px;
        color: #777;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">🤖 Gemini AI Data Analyst</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Universal AI-powered data analysis for any CSV dataset'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Data Analyst")

    st.write(
        """
        Upload any CSV dataset and explore it using
        Python, Pandas, Plotly and Google Gemini.
        """
    )

    st.divider()

    st.subheader("🛠️ Technologies")

    st.write("🐍 Python")
    st.write("🐼 Pandas")
    st.write("🔢 NumPy")
    st.write("📊 Plotly")
    st.write("🎨 Streamlit")
    st.write("✨ Google Gemini")

    st.divider()

    st.subheader("🧠 Analysis Architecture")

    st.write(
        "✅ Exact calculations → Pandas"
    )

    st.write(
        "📊 Visualization → Plotly"
    )

    st.write(
        "✨ Interpretation → Gemini"
    )

    st.write(
        "🎯 Universal CSV support"
    )

    st.divider()

    st.subheader("🎯 Accuracy")

    st.caption(
        "Numerical facts are calculated locally "
        "with Python/Pandas whenever possible."
    )

    # ========================================================
    # AUTHOR INFORMATION
    # ========================================================

    st.divider()

    st.markdown(
        "### 👤 Yash Aware"
    )

    st.caption(
        "Computer Science and Engineering\n"
        "(Data Science)"
    )


# ============================================================
# FILE UPLOAD
# ============================================================

st.header("📂 Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload any CSV file",
    type=["csv"]
)


# ============================================================
# NO DATASET
# ============================================================

if uploaded_file is None:

    st.info(
        "👆 Upload a CSV file to start analyzing your dataset."
    )

    st.markdown(
        """
        ## 🚀 What this application can do

        ### 📊 Data Analysis

        - Dataset dimensions
        - Column information
        - Data types
        - Missing values
        - Duplicate rows
        - Numeric statistics
        - Categorical distributions
        - Unique values

        ### 📈 Visualization

        - Histograms
        - Category distributions
        - Scatter plots
        - Correlation heatmaps

        ### 🧮 Exact Analysis

        Pandas calculates numerical answers locally.

        Examples:

        - How many rows?
        - What is the average?
        - Which category is most common?
        - How many missing values?
        - What is the maximum?
        - What is the minimum?
        - What is the correlation?

        ### ✨ Gemini AI

        Gemini handles:

        - Dataset explanation
        - Column interpretation
        - Pattern interpretation
        - Research ideas
        - Business insights
        - Domain interpretation
        - Further analysis suggestions

        ### 🎯 Universal Dataset Support

        This application does not assume that your dataset
        is about healthcare, satellites, finance, sales,
        education or any particular domain.
        """
    )

    st.stop()


# ============================================================
# READ DATASET
# ============================================================

try:

    df = pd.read_csv(
        uploaded_file
    )

except Exception as e:

    st.error(
        f"❌ Could not read the CSV file: {e}"
    )

    st.stop()


# ============================================================
# EMPTY DATASET CHECK
# ============================================================

if df.empty:

    st.error(
        "❌ The uploaded CSV does not contain any records."
    )

    st.stop()


# ============================================================
# DATASET LOADED
# ============================================================

st.success(
    f"✅ **{uploaded_file.name}** loaded successfully."
)


# ============================================================
# DATASET OVERVIEW
# ============================================================

st.header("📋 Dataset Overview")


total_rows = len(df)

total_columns = len(df.columns)

total_missing = int(
    df.isnull().sum().sum()
)

duplicate_rows = int(
    df.duplicated().sum()
)

total_cells = (
    total_rows * total_columns
)


col1, col2, col3, col4 = st.columns(4)


col1.metric(
    "Rows",
    f"{total_rows:,}"
)


col2.metric(
    "Columns",
    f"{total_columns:,}"
)


col3.metric(
    "Missing Values",
    f"{total_missing:,}"
)


col4.metric(
    "Duplicate Rows",
    f"{duplicate_rows:,}"
)


# ============================================================
# DATASET PREVIEW
# ============================================================

st.header("📊 Dataset Preview")


preview_rows = st.slider(
    "Number of rows to preview",
    min_value=1,
    max_value=min(100, len(df)),
    value=min(20, len(df))
)


st.dataframe(
    df.head(preview_rows),
    use_container_width=True,
    height=400
)


# ============================================================
# COLUMN INFORMATION
# ============================================================

st.header("🔎 Column Information")


column_info = pd.DataFrame(
    {
        "Column": df.columns,

        "Data Type": [
            str(df[column].dtype)
            for column in df.columns
        ],

        "Missing Values": [
            int(df[column].isnull().sum())
            for column in df.columns
        ],

        "Missing %": [
            round(
                (
                    df[column].isnull().sum()
                    / len(df)
                ) * 100,
                2
            )
            for column in df.columns
        ],

        "Unique Values": [
            int(
                df[column].nunique(
                    dropna=True
                )
            )
            for column in df.columns
        ]
    }
)


st.dataframe(
    column_info,
    use_container_width=True
)


# ============================================================
# COLUMN TYPES
# ============================================================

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


col1, col2 = st.columns(2)


with col1:

    st.subheader("🔢 Numeric Columns")

    if numeric_columns:

        for column in numeric_columns:

            st.write(
                f"• `{column}`"
            )

    else:

        st.info(
            "No numeric columns."
        )


with col2:

    st.subheader("🔤 Non-Numeric Columns")

    if categorical_columns:

        for column in categorical_columns:

            st.write(
                f"• `{column}`"
            )

    else:

        st.info(
            "No non-numeric columns."
        )


# ============================================================
# STATISTICAL SUMMARY
# ============================================================

st.header("📈 Statistical Summary")


if numeric_columns:

    summary = (
        df[numeric_columns]
        .describe()
        .T
        .round(3)
    )

    st.dataframe(
        summary,
        use_container_width=True
    )

else:

    st.info(
        "No numeric columns available."
    )


# ============================================================
# MISSING VALUE ANALYSIS
# ============================================================

st.header("🧹 Missing Value Analysis")


missing = (
    df.isnull()
    .sum()
)


missing = missing[
    missing > 0
]


if missing.empty:

    st.success(
        "✅ No missing values were found."
    )

else:

    missing_table = pd.DataFrame(
        {
            "Column": missing.index,
            "Missing Values": missing.values,
            "Missing %": (
                missing.values
                / len(df)
                * 100
            ).round(2)
        }
    )

    st.dataframe(
        missing_table,
        use_container_width=True
    )


# ============================================================
# ADVANCED DATA EXPLORER
# ============================================================

st.divider()

st.header("🔬 Advanced Data Explorer")

show_data_explorer(df)

show_data_quality(df)


# ============================================================
# DATE & TIME ANALYSIS
# ============================================================

st.divider()

show_date_analysis(df)


# ============================================================
# AUTOMATIC REPORT
# ============================================================

st.divider()

show_auto_report(df)


# ============================================================
# REAL-TIME DATA MONITOR
# ============================================================

st.divider()

show_live_dashboard(df)


# ============================================================
# VISUALIZATION
# ============================================================

st.divider()

st.header("📊 Interactive Visualization")


# ============================================================
# HISTOGRAM
# ============================================================

if numeric_columns:

    st.subheader(
        "📈 Numeric Distribution"
    )

    selected_numeric = st.selectbox(
        "Select a numeric column",
        numeric_columns,
        key="histogram_column"
    )

    histogram = px.histogram(
        df,
        x=selected_numeric,
        title=f"Distribution of {selected_numeric}",
        marginal="box"
    )

    histogram.update_layout(
        height=500
    )

    st.plotly_chart(
        histogram,
        use_container_width=True
    )


# ============================================================
# CATEGORY DISTRIBUTION
# ============================================================

if categorical_columns:

    st.subheader(
        "📊 Category Distribution"
    )

    selected_category = st.selectbox(
        "Select a categorical column",
        categorical_columns,
        key="category_column"
    )

    category_counts = (
        df[selected_category]
        .astype(str)
        .value_counts()
        .head(20)
        .reset_index()
    )

    category_counts.columns = [
        selected_category,
        "Count"
    ]

    bar_chart = px.bar(
        category_counts,
        x=selected_category,
        y="Count",
        title=f"Distribution of {selected_category}",
        text="Count"
    )

    bar_chart.update_traces(
        textposition="outside"
    )

    bar_chart.update_layout(
        height=500
    )

    st.plotly_chart(
        bar_chart,
        use_container_width=True
    )


# ============================================================
# SCATTER PLOT
# ============================================================

if len(numeric_columns) >= 2:

    st.subheader(
        "🔵 Relationship Between Variables"
    )

    col1, col2 = st.columns(2)

    with col1:

        x_column = st.selectbox(
            "X-axis",
            numeric_columns,
            key="scatter_x"
        )

    with col2:

        y_options = [
            column
            for column in numeric_columns
            if column != x_column
        ]

        y_column = st.selectbox(
            "Y-axis",
            y_options,
            key="scatter_y"
        )

    scatter = px.scatter(
        df,
        x=x_column,
        y=y_column,
        title=f"{x_column} vs {y_column}"
    )

    scatter.update_layout(
        height=550
    )

    st.plotly_chart(
        scatter,
        use_container_width=True
    )


# ============================================================
# CORRELATION
# ============================================================

if len(numeric_columns) >= 2:

    st.subheader(
        "🔗 Correlation Heatmap"
    )

    correlation = (
        df[numeric_columns]
        .corr()
        .round(2)
    )

    heatmap = go.Figure(
        data=go.Heatmap(
            z=correlation.values,
            x=correlation.columns,
            y=correlation.columns,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            text=correlation.values,
            texttemplate="%{text}"
        )
    )

    heatmap.update_layout(
        title="Feature Correlation Matrix",
        height=650
    )

    st.plotly_chart(
        heatmap,
        use_container_width=True
    )


# ============================================================
# BUILD DATASET SUMMARY
# ============================================================

missing_dict = {
    str(column): int(value)
    for column, value in df.isnull().sum().items()
    if value > 0
}


data_types = {
    str(column): str(df[column].dtype)
    for column in df.columns
}


numeric_summary = {}

if numeric_columns:

    numeric_summary = (
        df[numeric_columns]
        .describe()
        .round(3)
        .to_dict()
    )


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


sample_records = (
    df.head(5)
    .fillna("")
    .to_dict(
        orient="records"
    )
)


dataset_summary = f"""
============================================================
PROFESSIONAL DATASET PROFILE
============================================================

Dataset name:
{uploaded_file.name}

Rows:
{total_rows}

Columns:
{total_columns}

Total cells:
{total_cells}

Missing values:
{missing_dict}

Total missing values:
{total_missing}

Duplicate rows:
{duplicate_rows}

Column names:
{list(df.columns)}

Data types:
{data_types}

Numeric columns:
{numeric_columns}

Non-numeric columns:
{categorical_columns}

Numeric statistical summary:
{numeric_summary}

Top categorical values:
{categorical_summary}

Sample records:
{sample_records}

IMPORTANT:

This is the actual uploaded dataset.

Do not assume a specific domain.

Do not invent information.

Use Python/Pandas tool results as the source
of truth for exact calculations.
"""


# ============================================================
# GEMINI AI
# ============================================================

st.divider()

st.header(
    "✨ Gemini AI Data Analyst"
)

st.write(
    "Ask questions about your dataset in natural language."
)


# ============================================================
# QUICK QUESTIONS
# ============================================================

st.subheader(
    "⚡ Quick Analysis"
)


quick1, quick2, quick3 = st.columns(3)


if "selected_ai_question" not in st.session_state:

    st.session_state.selected_ai_question = ""


with quick1:

    if st.button(
        "🔍 Dataset Overview",
        use_container_width=True,
        key="quick_dataset_overview"
    ):

        st.session_state.selected_ai_question = (
            "Give me a professional overview of this dataset. "
            "Explain what it appears to represent, its likely "
            "domain if reasonably inferable, important columns, "
            "data characteristics, data quality and possible "
            "real-world use cases. Clearly separate facts from "
            "interpretation and do not invent information."
        )


with quick2:

    if st.button(
        "📚 Explain Columns",
        use_container_width=True,
        key="quick_explain_columns"
    ):

        st.session_state.selected_ai_question = (
            "Explain the important columns in this dataset. "
            "For each column, provide its actual data type, "
            "likely meaning based only on the available data, "
            "unique values, missing values and possible "
            "analytical role. Clearly identify uncertain "
            "interpretations."
        )


with quick3:

    if st.button(
        "💡 Generate Insights",
        use_container_width=True,
        key="quick_generate_insights"
    ):

        st.session_state.selected_ai_question = (
            "Perform a professional exploratory analysis of "
            "this dataset. Identify important patterns, major "
            "distributions, dominant categories, missing-value "
            "issues, unusual observations, potential outliers, "
            "strong numerical relationships, data-quality "
            "concerns and recommended next steps. Use exact "
            "Python results where available. Do not claim "
            "causation from correlation."
        )


# ============================================================
# SECOND ROW OF QUICK QUESTIONS
# ============================================================

quick4, quick5, quick6 = st.columns(3)


with quick4:

    if st.button(
        "🧹 Data Quality",
        use_container_width=True,
        key="quick_data_quality"
    ):

        st.session_state.selected_ai_question = (
            "Perform a professional data-quality assessment. "
            "Analyze missing values, duplicates, data types, "
            "unique values, constant columns, potential "
            "outliers and suspicious data patterns. "
            "Give practical cleaning recommendations."
        )


with quick5:

    if st.button(
        "📊 Statistical Analysis",
        use_container_width=True,
        key="quick_statistics"
    ):

        st.session_state.selected_ai_question = (
            "Perform a statistical overview of this dataset. "
            "Discuss numeric distributions, mean, median, "
            "minimum, maximum, standard deviation, categorical "
            "distributions, correlations and potential outliers. "
            "Use exact Python calculations."
        )


with quick6:

    if st.button(
        "🎯 Recommendations",
        use_container_width=True,
        key="quick_recommendations"
    ):

        st.session_state.selected_ai_question = (
            "Based on the actual dataset, recommend useful "
            "next analyses. Consider exploratory analysis, "
            "visualization, statistical analysis, feature "
            "engineering and machine-learning possibilities. "
            "Only recommend approaches that make sense for "
            "this dataset."
        )


# ============================================================
# QUESTION
# ============================================================

question = st.text_area(
    "💬 Your question",
    value=st.session_state.selected_ai_question,
    placeholder=(
        "Examples:\n"
        "• Which category is most common?\n"
        "• What is the average value of this column?\n"
        "• Which columns have missing values?\n"
        "• What are the strongest correlations?\n"
        "• What patterns can you find?\n"
        "• Is this dataset suitable for machine learning?"
    ),
    height=130,
    key="ai_question_box"
)


# ============================================================
# ASK BUTTON
# ============================================================

if st.button(
    "🚀 Analyze Dataset",
    type="primary",
    use_container_width=True,
    key="analyze_dataset_button"
):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        with st.spinner(
            "Gemini is analyzing the dataset..."
        ):

            try:

                answer = ask_gemini(
                    question,
                    dataset_summary,
                    df
                )

            except Exception as e:

                answer = None

                st.error(
                    f"Gemini error: {e}"
                )


        if answer:

            st.success(
                "Analysis completed successfully."
            )

            st.subheader(
                "🤖 Gemini Analysis"
            )

            st.markdown(
                answer
            )

        else:

            st.warning(
                "⚠️ Gemini is temporarily unavailable."
            )

            st.info(
                "The local Pandas analysis features "
                "are still available. Gemini API quota, "
                "connection or configuration may need "
                "attention."
            )


# ============================================================
# AI METHODOLOGY
# ============================================================

with st.expander(
    "🧠 How this AI Data Analyst works"
):

    st.markdown(
        """
### 1. 📂 Upload

Your CSV is loaded using Pandas.

### 2. 🔎 Profile

The application automatically identifies:

- Dataset dimensions
- Column names
- Data types
- Numeric columns
- Non-numeric columns
- Missing values
- Duplicate rows
- Unique values
- Statistical information
- Categorical distributions

### 3. 🧮 Calculate

Exact numerical calculations are performed
locally using Python/Pandas.

### 4. 📊 Visualize

Plotly generates interactive charts.

### 5. ✨ Interpret

Gemini analyzes the verified dataset information
and provides natural-language explanations.

### 6. 🎯 Universal Support

The application does not assume a particular
dataset domain.

You can upload:

- Satellite datasets
- Sales datasets
- Financial datasets
- Healthcare datasets
- Student datasets
- Employee datasets
- Marketing datasets
- Scientific datasets
- IoT datasets
- Machine-learning datasets
- Any other CSV dataset
        """
    )


# ============================================================
# DATASET PROFILE
# ============================================================

with st.expander(
    "🔎 View Dataset Profile Used by Gemini"
):

    st.code(
        dataset_summary,
        language="text"
    )


# ============================================================
# DOWNLOAD DATASET
# ============================================================

st.divider()

st.header(
    "📥 Download Dataset"
)


csv_data = df.to_csv(
    index=False
)


st.download_button(
    label="📥 Download CSV",
    data=csv_data,
    file_name=uploaded_file.name,
    mime="text/csv",
    use_container_width=True
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🤖 Gemini AI Data Analyst | "
    "Python • Pandas • Plotly • Streamlit • Google Gemini"
)

st.caption(
    "🎯 Numerical accuracy powered by Pandas | "
    "Natural-language analysis powered by Gemini"
)