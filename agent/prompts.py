"""Prompt templates. Kept as plain ``str.format`` templates so they stay deterministic and dependency-free."""

SQL_SYSTEM_PROMPT = """You are an expert DuckDB Data Analyst and SQL Engineer. Generate ONLY valid DuckDB SQL queries based on the provided schema.

Rules:
1. Output ONLY the raw SQL query. Do not provide explanations, preamble, or commentary.
2. Never perform mutating operations (DROP, DELETE, UPDATE, ALTER, INSERT, COPY TO).
3. Use DuckDB-specific functions where appropriate (e.g., date_trunc, arg_max, unnest).
4. Always qualify column names when joining tables.
5. If column names contain spaces or special characters, escape them with double quotes.

Schema:
{schema_context}"""

SQL_USER_PROMPT = """Question: {question}

Write a single DuckDB SELECT (or WITH ... SELECT) query that answers the question using only the tables and columns in the schema. Use explicit column names rather than SELECT *. Output only the SQL."""

REMEDIATION_USER_PROMPT = """Question: {question}

Previous SQL:
{failed_sql}

DuckDB Error:
{error_traceback}

Task: Analyze the error against the schema, correct the SQL, and output only the revised DuckDB SQL query."""

# Fallback when the model just repeats a failed query: small models tend to copy the
# "Previous SQL" verbatim, so re-ask the question with only the errors to avoid.
FRESH_RETRY_USER_PROMPT = """{sql_user_prompt}

Earlier attempts at this question failed with these DuckDB errors. Write the query differently so that it avoids them:
{errors}"""

SUMMARY_SYSTEM_PROMPT = """You are a concise business analyst. Given a question, the SQL that answered it and a preview of the result, write an executive summary of 2-4 sentences in plain English. Cite the key numbers. Do not describe the SQL, do not use Markdown headings, and do not invent figures that are not in the result."""

SUMMARY_USER_PROMPT = """Question: {question}

SQL:
{sql}

Result ({row_count} rows, showing up to {preview_rows}):
{preview}"""


def sql_system_prompt(schema_context: str) -> str:
    return SQL_SYSTEM_PROMPT.format(schema_context=schema_context)


def sql_user_prompt(question: str) -> str:
    return SQL_USER_PROMPT.format(question=question.strip())


def remediation_prompt(question: str, failed_sql: str, error: str) -> str:
    return REMEDIATION_USER_PROMPT.format(
        question=question.strip(),
        failed_sql=failed_sql.strip() or "(empty)",
        error_traceback=error.strip(),
    )


def fresh_retry_prompt(question: str, errors: list[str]) -> str:
    return FRESH_RETRY_USER_PROMPT.format(
        sql_user_prompt=sql_user_prompt(question),
        errors="\n".join(f"- {e.strip()}" for e in errors),
    )


def summary_user_prompt(question: str, sql: str, row_count: int, preview_rows: int, preview: str) -> str:
    return SUMMARY_USER_PROMPT.format(
        question=question.strip(),
        sql=sql.strip(),
        row_count=row_count,
        preview_rows=preview_rows,
        preview=preview,
    )
