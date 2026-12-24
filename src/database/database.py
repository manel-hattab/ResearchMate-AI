
"""
ResearchMate-AI
Dynamic Natural Language to SQL engine.

Features:
- Gemini-powered SQL generation
- SQLite read-only connection
- SQL validation
- SQLite authorizer for read-only execution
- Query timeout
- Result limit
- Structured error handling
- Partial title and author matching
"""

import json
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv
from google import genai
from google.genai import types


# =========================================================
# CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_PATH = (
    PROJECT_ROOT / "data" / "database" / "researchmate.db"
)

load_dotenv(PROJECT_ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.1-flash-lite"
)

GEMINI_TEMPERATURE = float(
    os.getenv("GEMINI_TEMPERATURE", "0.1")
)

GEMINI_MAX_TOKENS = int(
    os.getenv("GEMINI_MAX_TOKENS", "500")
)

MAX_ROWS = 100
QUERY_TIMEOUT_SECONDS = 5
SQLITE_LOCK_TIMEOUT_SECONDS = 1
QUERY_PROGRESS_INTERVAL = 1000
GEMINI_REQUEST_TIMEOUT_MS = 30_000
GEMINI_HTTP_ATTEMPTS = 2


# =========================================================
# SQL DATABASE
# =========================================================

class SQLDatabase:
    """Generate and execute safe, read-only SQL queries."""

    def __init__(self):

        if not DATABASE_PATH.exists():
            raise FileNotFoundError(
                f"SQLite database not found: {DATABASE_PATH}"
            )

        self.client = None

        self.model_name = GEMINI_MODEL

        self.schema = self._get_schema()
        self.paper_titles = self._get_paper_titles()

        print("SQL Database initialized.")
        print(f"Database: {DATABASE_PATH}")

    # =====================================================
    # DATABASE CONNECTION
    # =====================================================

    def _connect(self):
        """Open SQLite database in read-only mode."""

        connection = sqlite3.connect(
            f"{DATABASE_PATH.as_uri()}?mode=ro",
            uri=True,
            timeout=SQLITE_LOCK_TIMEOUT_SECONDS
        )

        connection.row_factory = sqlite3.Row

        return connection

    # =====================================================
    # SCHEMA
    # =====================================================

    def _get_schema(self) -> str:
        """Read the database schema."""

        connection = self._connect()

        try:
            cursor = connection.execute("""
                SELECT sql
                FROM sqlite_master
                WHERE type = 'table'
                  AND name NOT LIKE 'sqlite_%'
                ORDER BY name
            """)

            definitions = [
                row["sql"]
                for row in cursor.fetchall()
                if row["sql"]
            ]

            return "\n\n".join(definitions)

        finally:
            connection.close()

    def _get_paper_titles(self) -> list[str]:
        """Return the paper titles available for SQL query generation."""

        connection = self._connect()

        try:
            cursor = connection.execute(
                "SELECT title FROM papers ORDER BY title"
            )
            return [row["title"] for row in cursor.fetchall()]
        finally:
            connection.close()

    # =====================================================
    # SQL GENERATION
    # =====================================================

    def generate_sql(self, question: str) -> str:
        """Convert a natural-language question into SQL."""
        return self._generate_sql(question)

    def _generate_sql(
        self,
        question: str,
        llm_usage: Dict[str, Any] | None = None,
    ) -> str:
        """Generate SQL and optionally collect this request's LLM usage."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY not found in environment variables."
            )

        if self.client is None:
            self.client = genai.Client(
                api_key=GEMINI_API_KEY,
                http_options=types.HttpOptions(
                    timeout=GEMINI_REQUEST_TIMEOUT_MS,
                    retry_options=types.HttpRetryOptions(
                        attempts=GEMINI_HTTP_ATTEMPTS,
                        initial_delay=0.5,
                        max_delay=2.0,
                    ),
                ),
            )

        prompt = f"""
You are an expert SQLite SQL query generator.

Convert the user's question into ONE valid,
read-only SQLite query.

DATABASE SCHEMA:
{self.schema}

PAPER TITLES CURRENTLY STORED IN THE DATABASE:
{json.dumps(self.paper_titles, ensure_ascii=False)}

STRICT RULES:

1. Generate only SELECT queries.

2. WITH clauses are allowed only for read-only CTEs.

3. JOIN, WHERE, GROUP BY, HAVING and ORDER BY
   are allowed.

4. Use only tables and columns present in the schema.

5. Never generate INSERT, UPDATE, DELETE, DROP,
   ALTER, CREATE, REPLACE, PRAGMA, ATTACH or DETACH.

6. Never modify the database.

7. Do not invent table names or column names.

8. Return SQL only, without Markdown or explanations.

9. Do not include more than one SQL statement.

10. Add a reasonable LIMIT when the question asks
    for a list of records.

11. When the user gives a partial or abbreviated paper
    title, use LIKE with wildcards instead of exact
    equality.

    Example:
    WHERE title LIKE '%Retrieval-Augmented Generation%'

12. Never invent a complete title when only part of
    the title is provided.

13. For partial author names, use LIKE with wildcards.

14. When matching a paper by a partial title, always
    use the actual title column from the papers table.

15. For questions about authors of a paper, join:
    papers -> paper_authors -> authors.

16. When listing authors of a paper, order them by
    paper_authors.author_order.

17. Use COUNT and GROUP BY for counting questions.

18. Use HAVING for conditions on aggregate results.

19. If the question asks for all authors of a paper,
    do not add an unnecessary LIMIT.

20. Match paper references such as a topic, nickname, or
    abbreviated title against the stored paper titles above.
    When there is a clear match, filter using the exact stored
    title instead of searching for the topic word. For example,
    when that title is listed, "the Transformer paper" refers
    to "Attention Is All You Need".

21. If no stored title clearly matches the question, do not
    substitute another paper or invent a title.

USER QUESTION:
{question}

SQL QUERY:
"""

        if llm_usage is not None:
            llm_usage["llm_calls"] = 1

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=GEMINI_TEMPERATURE,
                max_output_tokens=GEMINI_MAX_TOKENS
            )
        )

        usage = getattr(response, "usage_metadata", None)
        if llm_usage is not None and usage is not None:
            prompt_tokens = int(
                getattr(usage, "prompt_token_count", 0) or 0
            )
            output_tokens = int(
                getattr(usage, "candidates_token_count", 0) or 0
            )
            total_tokens = getattr(usage, "total_token_count", None)
            llm_usage["token_usage"] = {
                "input_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "total_tokens": (
                    int(total_tokens)
                    if total_tokens is not None
                    else prompt_tokens + output_tokens
                ),
            }
            llm_usage["token_usage_available"] = True

        if not response.text:
            raise ValueError(
                "Gemini returned an empty SQL query."
            )

        sql = response.text.strip()

        # Remove Markdown code fences.
        sql = re.sub(
            r"^```(?:sql)?\s*",
            "",
            sql,
            flags=re.IGNORECASE
        )

        sql = re.sub(r"\s*```$", "", sql)

        return sql.strip()

    # =====================================================
    # SQL VALIDATION
    # =====================================================

    @staticmethod
    def validate_sql(sql: str) -> bool:
        """Validate that SQL contains only one read-only query."""

        if not sql or not sql.strip():
            raise ValueError("SQL query is empty.")

        cleaned_sql = sql.strip()

        # Only SELECT or WITH queries are accepted.
        if not re.match(
            r"^(SELECT|WITH)\b",
            cleaned_sql,
            flags=re.IGNORECASE
        ):
            raise ValueError(
                "Only SELECT and read-only WITH queries are allowed."
            )

        # Reject multiple SQL statements.
        without_trailing_semicolon = (
            cleaned_sql.rstrip(";").strip()
        )

        if ";" in without_trailing_semicolon:
            raise ValueError(
                "Multiple SQL statements are not allowed."
            )

        forbidden_keywords = re.compile(
            r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|"
            r"REPLACE|PRAGMA|ATTACH|DETACH|VACUUM|"
            r"REINDEX|ANALYZE)\b",
            flags=re.IGNORECASE
        )

        if forbidden_keywords.search(cleaned_sql):
            raise ValueError(
                "Forbidden SQL operation detected."
            )

        return True

    # =====================================================
    # SQL EXECUTION
    # =====================================================

    def execute_sql(self, sql: str) -> Dict[str, Any]:
        """Execute a validated query in read-only mode."""

        connection = None

        try:
            self.validate_sql(sql)

            connection = self._connect()

            # Allow only read operations.
            allowed_actions = {
                sqlite3.SQLITE_SELECT,
                sqlite3.SQLITE_READ,
                sqlite3.SQLITE_FUNCTION,
                sqlite3.SQLITE_RECURSIVE
            }

            def authorizer(
                action,
                arg1,
                arg2,
                database,
                trigger
            ):
                if action in allowed_actions:
                    return sqlite3.SQLITE_OK

                return sqlite3.SQLITE_DENY

            connection.set_authorizer(authorizer)

            # Check the wall-clock deadline while SQLite executes the query.
            deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS
            connection.set_progress_handler(
                lambda: int(time.monotonic() >= deadline),
                QUERY_PROGRESS_INTERVAL
            )

            cursor = connection.execute(sql)

            columns = [
                description[0]
                for description in cursor.description or []
            ]

            fetched_rows = cursor.fetchmany(MAX_ROWS + 1)

            truncated = len(fetched_rows) > MAX_ROWS

            fetched_rows = fetched_rows[:MAX_ROWS]

            rows = [
                dict(row)
                for row in fetched_rows
            ]

            return {
                "success": True,
                "sql": sql,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "truncated": truncated,
                "error": None
            }

        except (sqlite3.DatabaseError, ValueError) as error:

            return {
                "success": False,
                "sql": sql,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "truncated": False,
                "error": str(error)
            }

        finally:
            if connection is not None:
                connection.close()

    # =====================================================
    # COMPLETE NATURAL LANGUAGE QUERY
    # =====================================================

    def query(self, question: str) -> Dict[str, Any]:
        """
        Natural language -> SQL -> validation -> execution.
        """

        llm_usage: Dict[str, Any] = {
            "llm_calls": 0,
            "token_usage_available": False,
            "token_usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            },
        }

        try:
            sql = self._generate_sql(question, llm_usage)

            result = self.execute_sql(sql)

            result["question"] = question
            result["generated_sql"] = sql
            result.update(llm_usage)

            return result

        except Exception as error:

            return {
                "success": False,
                "question": question,
                "generated_sql": None,
                "sql": None,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "truncated": False,
                "error": str(error),
                **llm_usage,
            }
