import json

import pytest

from src.tools import web_search as web_search_module
from src.tools.web_search import search_web_results, web_search


class FakeDDGS:
    def __init__(self, timeout):
        self.timeout = timeout

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def text(self, query, max_results):
        self.query = query
        self.max_results = max_results
        return [
            {
                "title": "ResearchMate paper",
                "href": "https://www.example.org/paper",
                "body": "A useful search result."
            },
            {
                "title": "Duplicate result",
                "href": "https://www.example.org/paper",
                "body": "This duplicate should be ignored."
            },
            {
                "title": "Invalid URL",
                "href": "javascript:alert(1)",
                "body": "This result should be ignored."
            }
        ]


def test_search_results_are_normalized_and_deduplicated(monkeypatch):
    monkeypatch.setattr(web_search_module, "DDGS", FakeDDGS)

    results = search_web_results("  RAG papers  ", max_results=5)

    assert results == [
        {
            "title": "ResearchMate paper",
            "url": "https://www.example.org/paper",
            "snippet": "A useful search result.",
            "source": "example.org"
        }
    ]


@pytest.mark.parametrize(
    ("query", "max_results"),
    [
        ("", 5),
        ("RAG", 0),
        ("RAG", 11),
        ("RAG", True),
        ("x" * 501, 5),
    ],
)
def test_rejects_invalid_search_inputs(query, max_results):
    with pytest.raises(ValueError):
        search_web_results(query, max_results)


def test_langchain_tool_returns_citable_json(monkeypatch):
    monkeypatch.setattr(
        web_search_module,
        "DDGS",
        FakeDDGS
    )

    raw_result = web_search.invoke({
        "query": "RAG papers",
        "max_results": 3
    })
    result = json.loads(raw_result)

    assert result["provider"] == "DuckDuckGo"
    assert result["query"] == "RAG papers"
    assert result["results"][0]["url"] == (
        "https://www.example.org/paper"
    )


def test_provider_errors_are_not_hidden(monkeypatch):
    class FailingDDGS(FakeDDGS):
        def text(self, query, max_results):
            raise RuntimeError("Search provider unavailable")

    monkeypatch.setattr(
        web_search_module,
        "DDGS",
        FailingDDGS
    )

    with pytest.raises(RuntimeError, match="provider unavailable"):
        search_web_results("RAG papers")
