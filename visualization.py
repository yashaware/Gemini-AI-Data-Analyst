import matplotlib.pyplot as plt
import pandas as pd


# ============================================================
# HISTOGRAM
# ============================================================

def create_histogram(df, column):
    """
    Create a histogram for a numeric column.
    """

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.hist(
        df[column].dropna(),
        bins=30
    )

    ax.set_title(
        f"Distribution of {column}"
    )

    ax.set_xlabel(
        column
    )

    ax.set_ylabel(
        "Frequency"
    )

    ax.grid(
        alpha=0.2
    )

    fig.tight_layout()

    return fig


# ============================================================
# BAR CHART
# ============================================================

def create_bar_chart(df, column):
    """
    Create a bar chart for a categorical column.
    """

    counts = (
        df[column]
        .astype(str)
        .value_counts()
        .head(20)
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        f"Distribution of {column}"
    )

    ax.set_xlabel(
        column
    )

    ax.set_ylabel(
        "Count"
    )

    ax.tick_params(
        axis="x",
        rotation=45
    )

    fig.tight_layout()

    return fig


# ============================================================
# CORRELATION
# ============================================================

def create_correlation_matrix(df):
    """
    Create a correlation matrix for numeric columns.
    """

    numeric_df = (
        df.select_dtypes(
            include="number"
        )
    )

    if numeric_df.shape[1] < 2:

        return None

    return (
        numeric_df
        .corr()
        .round(2)
    )