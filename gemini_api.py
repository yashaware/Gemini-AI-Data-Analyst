import os
import time
import json
import pandas as pd

from dotenv import load_dotenv
from google import genai
from google.genai import types

from data_tools import (
    dataset_overview,
    column_information,
    value_counts,
    numeric_summary,
    missing_value_analysis,
    top_categories,
    unique_values,
    correlation,
    filter_data,
    year_distribution,
    grouped_mean,
    outlier_analysis,
    constant_columns,
    comprehensive_analysis,
)


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.6-flash"
)


# ============================================================
# GEMINI CLIENT
# ============================================================

_client = None


def get_client():
    """Create the Gemini client once and reuse it."""

    global _client

    if _client is not None:
        return _client

    if not API_KEY:
        raise ValueError(
            "GEMINI_API_KEY was not found in the .env file."
        )

    _client = genai.Client(
        api_key=API_KEY
    )

    return _client


# ============================================================
# TOOL DECLARATIONS
# ============================================================

TOOL_DECLARATIONS = [

    {
        "name": "dataset_overview",
        "description": (
            "Get exact dataset dimensions, column names, "
            "missing values, duplicate rows and memory usage."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },

    {
        "name": "column_information",
        "description": (
            "Get exact information about every column, "
            "including data type, missing values, unique "
            "values and example values."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },

    {
        "name": "value_counts",
        "description": (
            "Calculate exact frequencies and percentages "
            "for values in a column."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "column": {
                    "type": "string",
                    "description": "Exact column name.",
                },
                "n": {
                    "type": "integer",
                    "description": "Number of values to return.",
                },
            },
            "required": ["column"],
        },
    },

    {
        "name": "numeric_summary",
        "description": (
            "Calculate exact numeric statistics including "
            "count, mean, median, minimum, maximum, standard "
            "deviation, quartiles and range."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "column": {
                    "type": "string",
                    "description": "Exact numeric column name.",
                },
            },
            "required": ["column"],
        },
    },

    {
        "name": "missing_value_analysis",
        "description": (
            "Calculate exact missing-value counts and "
            "percentages for every column."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },

    {
        "name": "top_categories",
        "description": (
            "Find the most common values in a categorical "
            "or text column."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "column": {
                    "type": "string",
                    "description": "Exact column name.",
                },
                "n": {
                    "type": "integer",
                    "description": "Number of categories to return.",
                },
            },
            "required": ["column"],
        },
    },

    {
        "name": "unique_values",
        "description": (
            "Return the number of unique values and a sample "
            "of unique values from a column."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "column": {
                    "type": "string",
                    "description": "Exact column name.",
                },
            },
            "required": ["column"],
        },
    },

    {
        "name": "correlation",
        "description": (
            "Calculate exact Pearson correlation between "
            "two numeric columns."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "column1": {
                    "type": "string",
                    "description": "First numeric column.",
                },
                "column2": {
                    "type": "string",
                    "description": "Second numeric column.",
                },
            },
            "required": [
                "column1",
                "column2",
            ],
        },
    },

    {
        "name": "filter_data",
        "description": (
            "Count the exact number and percentage of rows "
            "matching a value in a column."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "column": {
                    "type": "string",
                    "description": "Exact column name.",
                },
                "value": {
                    "type": "string",
                    "description": "Value to search for.",
                },
            },
            "required": [
                "column",
                "value",
            ],
        },
    },

    {
        "name": "year_distribution",
        "description": (
            "Extract years from a date-like column and "
            "calculate exact record counts by year."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "column": {
                    "type": "string",
                    "description": "Date-like column name.",
                },
            },
            "required": ["column"],
        },
    },

    {
        "name": "grouped_mean",
        "description": (
            "Calculate the exact mean of a numeric column "
            "for each category of another column."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "category_column": {
                    "type": "string",
                    "description": "Category column.",
                },
                "numeric_column": {
                    "type": "string",
                    "description": "Numeric column.",
                },
            },
            "required": [
                "category_column",
                "numeric_column",
            ],
        },
    },

    {
        "name": "outlier_analysis",
        "description": (
            "Detect potential statistical outliers in a "
            "numeric column using the IQR method."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "column": {
                    "type": "string",
                    "description": "Numeric column name.",
                },
            },
            "required": ["column"],
        },
    },

    {
        "name": "constant_columns",
        "description": (
            "Find columns that contain only one unique value."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },

    {
        "name": "comprehensive_analysis",
        "description": (
            "Run a broad exact analysis of the dataset, "
            "including overview, columns, missing values, "
            "numeric statistics, correlations, outliers, "
            "constant columns and sample records. Use this "
            "when the user asks for a general dataset analysis."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
]


# ============================================================
# CREATE GEMINI TOOLS
# ============================================================

def get_tools():

    declarations = []

    for tool in TOOL_DECLARATIONS:

        declarations.append(
            types.FunctionDeclaration(
                name=tool["name"],
                description=tool["description"],
                parameters=tool["parameters"],
            )
        )

    return [
        types.Tool(
            function_declarations=declarations
        )
    ]


# ============================================================
# TOOL EXECUTION
# ============================================================

def execute_tool(
    function_name,
    arguments,
    df
):
    """
    Execute a Gemini-requested tool using Pandas.
    """

    try:

        arguments = arguments or {}

        if function_name == "dataset_overview":

            return dataset_overview(df)


        if function_name == "column_information":

            return column_information(df)


        if function_name == "value_counts":

            return value_counts(
                df,
                arguments["column"],
                arguments.get("n", 10)
            )


        if function_name == "numeric_summary":

            return numeric_summary(
                df,
                arguments["column"]
            )


        if function_name == "missing_value_analysis":

            return missing_value_analysis(df)


        if function_name == "top_categories":

            return top_categories(
                df,
                arguments["column"],
                arguments.get("n", 10)
            )


        if function_name == "unique_values":

            return unique_values(
                df,
                arguments["column"]
            )


        if function_name == "correlation":

            return correlation(
                df,
                arguments["column1"],
                arguments["column2"]
            )


        if function_name == "filter_data":

            return filter_data(
                df,
                arguments["column"],
                arguments["value"]
            )


        if function_name == "year_distribution":

            return year_distribution(
                df,
                arguments["column"]
            )


        if function_name == "grouped_mean":

            return grouped_mean(
                df,
                arguments["category_column"],
                arguments["numeric_column"]
            )


        if function_name == "outlier_analysis":

            return outlier_analysis(
                df,
                arguments["column"]
            )


        if function_name == "constant_columns":

            return constant_columns(df)


        if function_name == "comprehensive_analysis":

            return comprehensive_analysis(df)


        return {
            "error": (
                f"Unknown tool: {function_name}"
            )
        }

    except Exception as e:

        return {
            "error": str(e)
        }


# ============================================================
# SYSTEM INSTRUCTIONS
# ============================================================

SYSTEM_INSTRUCTION = """
You are a professional Universal AI Data Analyst.

You analyze ANY CSV dataset.

The Python/Pandas tools are the source of truth for
numerical and statistical answers.

IMPORTANT RULES:

1. NEVER invent numerical values.

2. NEVER estimate a statistic when a Python tool
   can calculate it.

3. For exact questions about counts, percentages,
   averages, medians, minimums, maximums, correlations,
   distributions, missing values, groups or outliers,
   use the appropriate Python tool.

4. Always use the exact column names returned by the
   dataset.

5. If a requested column does not exist, say so clearly.

6. Do not assume that a column's meaning is known merely
   from its name.

7. If a column's semantic meaning is uncertain, explicitly
   state that the interpretation is uncertain.

8. Distinguish between:
   - factual result
   - interpretation
   - recommendation

9. Correlation does NOT imply causation.

10. Do not invent external facts about the dataset.

11. Do not assume the dataset is medical, financial,
    satellite, business or any other domain.

12. If the user asks "analyze this dataset", use the
    comprehensive analysis tool.

13. If the user asks "what is the most common", use a
    frequency/value-count tool.

14. If the user asks for an average/mean, use
    numeric_summary or grouped_mean.

15. If the user asks about missing data, use
    missing_value_analysis.

16. If the user asks about correlation, use correlation.

17. If the user asks about outliers, use outlier_analysis.

18. After receiving exact Python results, explain them
    clearly and concisely.

19. Never claim that a relationship is causal unless the
    dataset and analysis genuinely establish causality.

20. Prefer tables and bullet points for readability.

21. Answer the user's actual question first.
"""


# ============================================================
# BUILD PROMPT
# ============================================================

def build_prompt(
    question,
    dataset_summary
):

    return f"""
{SYSTEM_INSTRUCTION}

============================================================
DATASET PROFILE
============================================================

{dataset_summary or "No dataset profile was provided."}

============================================================
USER QUESTION
============================================================

{question}

============================================================

Determine what analysis is required.

If an exact calculation is required, use the appropriate
Python/Pandas tool.

After receiving the tool result, provide the final answer.

Do not expose internal tool-calling mechanics to the user.
"""


# ============================================================
# SAFE RESPONSE TEXT
# ============================================================

def extract_text(response):

    if response is None:
        return None

    try:

        if response.text:

            return response.text.strip()

    except Exception:

        pass

    return None


# ============================================================
# ASK GEMINI WITHOUT DATAFRAME
# ============================================================

def ask_without_dataframe(
    client,
    prompt
):

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return extract_text(
        response
    )


# ============================================================
# ASK GEMINI WITH TOOLS
# ============================================================

def ask_with_tools(
    client,
    prompt,
    df
):

    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part(
                    text=prompt
                )
            ]
        )
    ]

    tools = get_tools()

    # --------------------------------------------------------
    # LIMIT TOOL ROUNDS
    # --------------------------------------------------------

    max_rounds = 5

    for round_number in range(
        1,
        max_rounds + 1
    ):

        print(
            f"\n--- Gemini analysis round "
            f"{round_number} ---"
        )

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                tools=tools,
                temperature=0.1
            )
        )

        if response is None:

            return None

        candidate = (
            response.candidates[0]
            if response.candidates
            else None
        )

        if candidate is None:

            return extract_text(
                response
            )

        content = candidate.content

        if content is None:

            return extract_text(
                response
            )

        # ----------------------------------------------------
        # CHECK FUNCTION CALLS
        # ----------------------------------------------------

        function_calls = []

        for part in content.parts:

            if getattr(
                part,
                "function_call",
                None
            ):

                function_calls.append(
                    part.function_call
                )

        # ----------------------------------------------------
        # NO FUNCTION CALL
        # ----------------------------------------------------

        if not function_calls:

            text = extract_text(
                response
            )

            if text:

                return text

            return None

        # ----------------------------------------------------
        # KEEP MODEL RESPONSE IN CONVERSATION
        # ----------------------------------------------------

        contents.append(
            content
        )

        # ----------------------------------------------------
        # EXECUTE EACH TOOL
        # ----------------------------------------------------

        response_parts = []

        for function_call in function_calls:

            function_name = (
                function_call.name
            )

            arguments = dict(
                function_call.args or {}
            )

            print(
                "\nGemini requested tool:"
            )

            print(
                function_name
            )

            print(
                "Arguments:"
            )

            print(
                arguments
            )

            result = execute_tool(
                function_name,
                arguments,
                df
            )

            print(
                "Tool result:"
            )

            print(
                result
            )

            # ------------------------------------------------
            # JSON-SAFE RESULT
            # ------------------------------------------------

            try:

                json.dumps(
                    result,
                    default=str
                )

            except Exception:

                result = str(
                    result
                )

            response_parts.append(
                types.Part(
                    function_response=(
                        types.FunctionResponse(
                            name=function_name,
                            response={
                                "result": result
                            }
                        )
                    )
                )
            )

        # ----------------------------------------------------
        # SEND RESULTS BACK
        # ----------------------------------------------------

        contents.append(
            types.Content(
                role="user",
                parts=response_parts
            )
        )

    return (
        "Gemini reached the maximum analysis rounds. "
        "Please try a more specific question."
    )


# ============================================================
# MAIN API FUNCTION
# ============================================================

def ask_gemini(
    question,
    dataset_summary=None,
    df=None
):
    """
    Universal Gemini data-analysis interface.

    Parameters
    ----------
    question : str
        User's natural-language question.

    dataset_summary : str
        Structured dataset profile.

    df : pandas.DataFrame
        Actual uploaded dataset.

    Returns
    -------
    str or None
        Gemini's final answer.
    """

    if not question:

        return None

    try:

        client = get_client()

        prompt = build_prompt(
            question,
            dataset_summary
        )

        # ----------------------------------------------------
        # NO DATAFRAME
        # ----------------------------------------------------

        if df is None:

            return ask_without_dataframe(
                client,
                prompt
            )

        # ----------------------------------------------------
        # DATAFRAME AVAILABLE
        # ----------------------------------------------------

        return ask_with_tools(
            client,
            prompt,
            df
        )

    except Exception as e:

        print(
            "\n=========================================="
        )

        print(
            "Gemini API Error"
        )

        print(
            "=========================================="
        )

        print(
            repr(e)
        )

        # ----------------------------------------------------
        # FRIENDLY ERROR CLASSIFICATION
        # ----------------------------------------------------

        error_text = str(
            e
        ).lower()

        if (
            "429" in error_text
            or "quota" in error_text
            or "resource_exhausted" in error_text
        ):

            print(
                "\nGemini quota has been exceeded."
            )

            print(
                "The Pandas analysis engine can "
                "continue working without Gemini."
            )

        elif (
            "401" in error_text
            or "403" in error_text
            or "api key" in error_text
        ):

            print(
                "\nGemini authentication problem."
            )

        elif (
            "404" in error_text
            or "model" in error_text
        ):

            print(
                "\nGemini model is unavailable."
            )

        elif (
            "connection" in error_text
            or "readerror" in error_text
            or "winerror" in error_text
        ):

            print(
                "\nNetwork connection problem."
            )

        return None


# ============================================================
# MODULE TEST
# ============================================================

if __name__ == "__main__":

    print(
        "=========================================="
    )

    print(
        "Universal Gemini AI Data Analyst"
    )

    print(
        "=========================================="
    )

    try:

        client = get_client()

        print(
            "Gemini client: OK"
        )

        print(
            f"Model: {MODEL_NAME}"
        )

    except Exception as e:

        print(
            f"Gemini configuration error: {e}"
        )