"""Read-only SQL guard: cleans model output and rejects anything but a single SELECT/WITH query."""

from __future__ import annotations

import re

# Mutating / side-effecting statements and keywords that must never reach DuckDB.
BLACKLISTED_KEYWORDS = (
    "ALTER",
    "ATTACH",
    "CALL",
    "CHECKPOINT",
    "COPY",
    "CREATE",
    "DELETE",
    "DETACH",
    "DROP",
    "EXECUTE",
    "EXPORT",
    "IMPORT",
    "INSERT",
    "INSTALL",
    "LOAD",
    "MERGE",
    "PRAGMA",
    "PREPARE",
    "SET",
    "TRUNCATE",
    "UPDATE",
    "VACUUM",
)

_BLACKLIST_RE = re.compile(r"\b(" + "|".join(BLACKLISTED_KEYWORDS) + r")\b", re.IGNORECASE)
_LEADING_RE = re.compile(r"^\(*\s*(SELECT|WITH)\b", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*\n?(.*?)```", re.DOTALL)
_SQL_START_RE = re.compile(r"\b(WITH|SELECT)\b", re.IGNORECASE)

# Strings, quoted identifiers and comments, in the order DuckDB's lexer would see them.
_LEXICAL_RE = re.compile(
    r"""
      '(?:[^']|'')*'          # single-quoted string literal
    | "(?:[^"]|"")*"          # double-quoted identifier
    | --[^\n]*                # line comment
    | /\*.*?\*/               # block comment
    """,
    re.VERBOSE | re.DOTALL,
)


class SQLGuardError(ValueError):
    """Raised when a query fails the read-only safety check."""


def strip_reasoning(text: str) -> str:
    """Remove Qwen3 chain-of-thought blocks, including an unterminated trailing one."""
    return _THINK_RE.sub("", text).strip()


def extract_sql(text: str) -> str:
    """Pull the SQL statement out of raw model output.

    Handles ``<think>`` blocks, Markdown fences and leading prose. Returns an empty
    string when nothing that looks like SQL is present.
    """
    text = strip_reasoning(text)

    fences = _FENCE_RE.findall(text)
    if fences:
        # Prefer the first fence that actually contains a query.
        text = next((f for f in fences if _SQL_START_RE.search(f)), fences[0])
    else:
        # Drop unterminated fence markers and any preamble before the query.
        text = re.sub(r"```[a-zA-Z0-9_-]*", "", text)
        match = _SQL_START_RE.search(text)
        if match:
            text = text[match.start():]

    return text.strip().rstrip(";").strip()


def _mask_lexical(sql: str) -> str:
    """Blank out strings, quoted identifiers and comments so keyword scans ignore them."""

    def repl(m: re.Match[str]) -> str:
        token = m.group(0)
        if token.startswith(("--", "/*")):
            return " "
        return token[0] + "_" * (len(token) - 2) + token[-1]

    return _LEXICAL_RE.sub(repl, sql)


def validate_read_only(sql: str) -> str:
    """Return the normalised query if it is a single read-only SELECT/WITH statement.

    Raises:
        SQLGuardError: with a message suitable for feeding back to the model.
    """
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise SQLGuardError("Empty query: the model did not return any SQL.")

    masked = _mask_lexical(cleaned).strip()

    if ";" in masked:
        raise SQLGuardError("Multiple statements are not allowed; return exactly one query.")

    if not _LEADING_RE.match(masked):
        raise SQLGuardError("Only read-only queries are allowed: the query must start with SELECT or WITH.")

    hit = _BLACKLIST_RE.search(masked)
    if hit:
        keyword = hit.group(1).upper()
        raise SQLGuardError(
            f"Forbidden keyword '{keyword}' found; only read-only SELECT queries are allowed. "
            f"If '{hit.group(1)}' is a column or table name, wrap it in double quotes."
        )

    return cleaned
