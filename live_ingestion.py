import os
import pandas as pd
import streamlit as st


# ============================================================
# LIVE CSV INGESTION
# ============================================================

def load_live_csv(file_path):
    """
    Load a CSV file from disk.
    """

    if not file_path:
        raise ValueError("CSV file path is empty.")

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    if not file_path.lower().endswith(".csv"):
        raise ValueError(
            "The selected file must be a CSV file."
        )

    return pd.read_csv(file_path)


# ============================================================
# FILE INFORMATION
# ============================================================

def get_file_info(file_path):
    """
    Return information about the live CSV file.
    """

    if not file_path or not os.path.exists(file_path):
        return {
            "exists": False,
            "size": 0,
            "modified": None,
            "filename": None
        }

    return {
        "exists": True,
        "size": os.path.getsize(file_path),
        "modified": os.path.getmtime(file_path),
        "filename": os.path.basename(file_path)
    }


# ============================================================
# FILE CHANGE DETECTION
# ============================================================

def file_changed(
    file_path,
    previous_modified_time
):
    """
    Check whether the CSV file has changed.
    """

    info = get_file_info(file_path)

    if not info["exists"]:
        return False

    current_modified_time = (
        info["modified"]
    )

    if previous_modified_time is None:
        return True

    return (
        current_modified_time
        != previous_modified_time
    )


# ============================================================
# LIVE CSV MONITOR
# ============================================================

def show_live_csv_monitor():
    """
    Professional live CSV monitoring interface.
    """

    st.header("🔴 Live Data Monitor")

    st.write(
        "Monitor a CSV file and automatically detect "
        "changes to the underlying data."
    )

    st.divider()

    # ========================================================
    # FILE PATH
    # ========================================================

    st.subheader("📂 Data Source")

    file_path = st.text_input(
        "CSV file path",
        placeholder=(
            r"C:\Users\yasha\gemini-ai-data-analyst\data\live_data.csv"
        ),
        help=(
            "Enter the complete path of a CSV file "
            "stored on your computer."
        )
    )

    # ========================================================
    # SETTINGS
    # ========================================================

    col1, col2 = st.columns(2)

    with col1:

        refresh_seconds = st.number_input(
            "🔄 Refresh interval",
            min_value=1,
            max_value=300,
            value=5,
            step=1
        )

    with col2:

        start_monitoring = st.toggle(
            "🔴 Enable Live Monitoring",
            value=False
        )

    # ========================================================
    # NO FILE
    # ========================================================

    if not file_path:

        st.info(
            "Enter the path of your CSV file "
            "to begin monitoring."
        )

        st.markdown(
            """
            ### Example

            ```text
            C:\\Users\\yasha\\gemini-ai-data-analyst\\data\\live_data.csv
            ```
            """
        )

        return

    # ========================================================
    # FILE INFORMATION
    # ========================================================

    info = get_file_info(
        file_path
    )

    if not info["exists"]:

        st.error(
            "❌ CSV file was not found."
        )

        st.info(
            "Check that the path exists and "
            "points to a CSV file."
        )

        return

    # ========================================================
    # LOAD DATA
    # ========================================================

    try:

        df = load_live_csv(
            file_path
        )

    except Exception as e:

        st.error(
            f"❌ Unable to load CSV: {e}"
        )

        return

    # ========================================================
    # FILE STATUS
    # ========================================================

    st.success(
        f"🟢 Connected to **{info['filename']}**"
    )

    status1, status2, status3, status4 = (
        st.columns(4)
    )

    with status1:

        st.metric(
            "Rows",
            f"{len(df):,}"
        )

    with status2:

        st.metric(
            "Columns",
            f"{len(df.columns):,}"
        )

    with status3:

        st.metric(
            "Missing Values",
            f"{int(df.isnull().sum().sum()):,}"
        )

    with status4:

        st.metric(
            "File Size",
            f"{info['size'] / 1024:.2f} KB"
        )

    # ========================================================
    # LAST UPDATED
    # ========================================================

    from datetime import datetime

    updated_time = datetime.fromtimestamp(
        info["modified"]
    )

    st.caption(
        f"Last modified: "
        f"{updated_time.strftime('%Y-%m-%d %H:%M:%S')}"
    )

    # ========================================================
    # DATA PREVIEW
    # ========================================================

    st.subheader(
        "📊 Latest Records"
    )

    preview_count = st.slider(
        "Records to display",
        min_value=5,
        max_value=min(100, max(5, len(df))),
        value=min(20, max(5, len(df)))
    )

    st.dataframe(
        df.tail(preview_count),
        use_container_width=True,
        height=400
    )

    # ========================================================
    # DATA QUALITY
    # ========================================================

    st.subheader(
        "🛡️ Live Data Quality"
    )

    quality1, quality2, quality3 = (
        st.columns(3)
    )

    with quality1:

        missing_count = int(
            df.isnull().sum().sum()
        )

        if missing_count == 0:

            st.success(
                "✅ No missing values"
            )

        else:

            st.warning(
                f"⚠️ {missing_count:,} "
                "missing values"
            )

    with quality2:

        duplicates = int(
            df.duplicated().sum()
        )

        if duplicates == 0:

            st.success(
                "✅ No duplicates"
            )

        else:

            st.warning(
                f"⚠️ {duplicates:,} "
                "duplicate rows"
            )

    with quality3:

        constant_columns = [
            column
            for column in df.columns
            if df[column].nunique(
                dropna=False
            ) <= 1
        ]

        if not constant_columns:

            st.success(
                "✅ No constant columns"
            )

        else:

            st.warning(
                f"⚠️ {len(constant_columns)} "
                "constant columns"
            )

    # ========================================================
    # SESSION STATE
    # ========================================================

    if (
        "live_last_modified"
        not in st.session_state
    ):

        st.session_state.live_last_modified = (
            info["modified"]
        )

    if (
        "live_previous_rows"
        not in st.session_state
    ):

        st.session_state.live_previous_rows = (
            len(df)
        )

    # ========================================================
    # MONITORING DISABLED
    # ========================================================

    if not start_monitoring:

        st.info(
            "🟡 Live monitoring is currently disabled."
        )

        return

    # ========================================================
    # CHANGE DETECTION
    # ========================================================

    previous_modified = (
        st.session_state.live_last_modified
    )

    current_modified = (
        info["modified"]
    )

    previous_rows = (
        st.session_state.live_previous_rows
    )

    current_rows = len(df)

    if current_modified != previous_modified:

        row_difference = (
            current_rows
            - previous_rows
        )

        st.session_state.live_last_modified = (
            current_modified
        )

        st.session_state.live_previous_rows = (
            current_rows
        )

        st.success(
            "🔄 Dataset changed — latest "
            "version loaded."
        )

        if row_difference > 0:

            st.info(
                f"📥 {row_difference:,} "
                "new row(s) detected."
            )

        elif row_difference < 0:

            st.warning(
                f"⚠️ {abs(row_difference):,} "
                "row(s) were removed."
            )

        else:

            st.info(
                "ℹ️ Dataset changed, but "
                "row count remained unchanged."
            )

    else:

        st.success(
            "🟢 Live monitoring active"
        )

    # ========================================================
    # MONITOR STATUS
    # ========================================================

    st.caption(
        f"Checking for changes every "
        f"{refresh_seconds} second(s)."
    )

    st.caption(
        "Keep this browser tab open while "
        "monitoring is enabled."
    )

    # ========================================================
    # AUTO REFRESH
    # ========================================================

    import time

    time.sleep(
        refresh_seconds
    )

    st.rerun()