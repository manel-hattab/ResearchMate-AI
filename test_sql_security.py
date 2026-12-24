
import sqlite3
from types import SimpleNamespace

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


def test_transformer_metadata_is_available_in_sql(database):
    result = database.execute_sql(
        """
        SELECT p.publication_year, a.full_name
        FROM papers AS p
        JOIN paper_authors AS pa ON pa.paper_id = p.id
        JOIN authors AS a ON a.id = pa.author_id
        WHERE p.title = 'Attention Is All You Need'
        ORDER BY pa.author_order;
        """
    )

    assert result["success"]
    assert [row["publication_year"] for row in result["rows"]] == [2017] * 8
    assert [row["full_name"] for row in result["rows"]] == [
        "Ashish Vaswani",
        "Noam Shazeer",
        "Niki Parmar",
        "Jakob Uszkoreit",
        "Llion Jones",
        "Aidan N. Gomez",
        "Illia Polosukhin",
        "Lukasz Kaiser",
    ]


def test_sql_generation_prompt_includes_stored_paper_titles(
    database,
    monkeypatch
):
    class FakeModels:
        contents = None

        def generate_content(self, **kwargs):
            self.contents = kwargs["contents"]
            return SimpleNamespace(
                text="SELECT title FROM papers LIMIT 1"
            )

    class FakeClient:
        def __init__(self):
            self.models = FakeModels()

    fake_client = FakeClient()
    database.client = fake_client
    monkeypatch.setattr(
        "src.database.database.GEMINI_API_KEY",
        "test-key"
    )

    database.generate_sql(
        "What year was the Transformer paper published?"
    )

    assert "Attention Is All You Need" in fake_client.models.contents
    assert "the Transformer paper" in fake_client.models.contents


def test_query_reports_sql_generation_call_and_token_usage(
    database,
    monkeypatch
):
    class FakeModels:
        def generate_content(self, **kwargs):
            return SimpleNamespace(
                text="SELECT COUNT(*) AS paper_count FROM papers",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=12,
                    candidates_token_count=3,
                    total_token_count=15,
                ),
            )

    captured_client_options = {}

    def create_fake_client(**kwargs):
        captured_client_options.update(kwargs)
        return SimpleNamespace(models=FakeModels())

    database.client = None
    monkeypatch.setattr(
        "src.database.database.genai.Client",
        create_fake_client,
    )
    monkeypatch.setattr(
        "src.database.database.GEMINI_API_KEY",
        "test-key"
    )

    result = database.query("How many papers are stored?")

    assert result["success"]
    assert result["llm_calls"] == 1
    assert result["token_usage_available"] is True
    assert result["token_usage"] == {
        "input_tokens": 12,
        "output_tokens": 3,
        "total_tokens": 15,
    }
    http_options = captured_client_options["http_options"]
    assert http_options.timeout == 30_000
    assert http_options.retry_options.attempts == 2
    assert http_options.retry_options.max_delay == 2.0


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
