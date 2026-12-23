
import sqlite3

import pytest

from src.database.database import SQLDatabase


@pytest.fixture
def database():
    return SQLDatabase()


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM papers;",
        "DROP TABLE papers;",
        "UPDATE papers SET publication_year = 2025;",
        "INSERT INTO papers (title) VALUES ('Test');",
        "SELECT * FROM papers; DROP TABLE papers;",
        "",
    ],
)
def test_rejects_non_read_only_or_invalid_queries(database, sql):
    result = database.execute_sql(sql)

    assert not result["success"]
    assert result["error"]


def test_select_and_join_return_seeded_data(database):
    result = database.execute_sql(
        """
        SELECT p.title, COUNT(pa.author_id) AS author_count
        FROM papers AS p
        JOIN paper_authors AS pa ON pa.paper_id = p.id
        GROUP BY p.id
        ORDER BY p.id;
        """
    )

    assert result["success"]
    assert len(result["rows"]) == 3
    assert result["rows"][0]["author_count"] == 8


def test_read_only_connection_blocks_direct_writes(database):
    connection = database._connect()

    try:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute(
                "DELETE FROM papers WHERE id = 999;"
            )
    finally:
        connection.close()


def test_empty_select_result_is_successful(database):
    result = database.execute_sql(
        "SELECT * FROM papers WHERE title = 'Unknown Paper';"
    )

    assert result["success"]
    assert result["row_count"] == 0


def test_long_running_query_is_interrupted(database, monkeypatch):
    monkeypatch.setattr(
        "src.database.database.QUERY_TIMEOUT_SECONDS",
        0.001
    )

    result = database.execute_sql(
        """
        WITH RECURSIVE numbers(value) AS (
            SELECT 1
            UNION ALL
            SELECT value + 1 FROM numbers LIMIT 10000000
        )
        SELECT SUM(value) FROM numbers;
        """
    )

    assert not result["success"]
    assert "interrupt" in result["error"].lower()


def test_sql_generation_requires_api_key_only_when_requested(
    database,
    monkeypatch
):
    monkeypatch.setattr(
        "src.database.database.GEMINI_API_KEY",
        None
    )

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        database.generate_sql("How many papers are there?")
