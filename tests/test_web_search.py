import json
from urllib.request import Request

import pytest
from ddgs.exceptions import (
    DDGSException,
    RatelimitException,
    TimeoutException,
)

from src.tools import web_search as web_search_module
from src.tools.web_search import (
    fetch_source_url,
    search_web_results,
    web_search,
)


class FakeDDGS:
    def __init__(self, timeout):
        self.timeout = timeout

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def text(self, query, max_results, region="us-en"):
        self.query = query
        self.max_results = max_results
        self.region = region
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


def test_search_retries_no_results_in_world_region(monkeypatch):
    regions = []

    class RegionFallbackDDGS(FakeDDGS):
        def text(self, query, max_results, region="us-en"):
            regions.append(region)
            if region == "us-en":
                raise DDGSException("No results found.")
            return super().text(query, max_results, region)

    monkeypatch.setattr(
        web_search_module,
        "DDGS",
        RegionFallbackDDGS
    )

    results = search_web_results("Agentic RAG", max_results=5)

    assert regions == ["us-en", "uk-en"]
    assert len(results) == 1
    assert results[0]["url"] == "https://www.example.org/paper"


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


def test_langchain_tool_returns_structured_provider_error(monkeypatch):
    class FailingDDGS(FakeDDGS):
        def text(self, query, max_results, region="us-en"):
            raise DDGSException("Temporary search engine failure.")

    monkeypatch.setattr(
        web_search_module,
        "DDGS",
        FailingDDGS
    )

    result = json.loads(web_search.invoke({
        "query": "Agentic RAG research",
        "max_results": 5,
    }))

    assert result["results"] == []
    assert result["error"] == {
        "type": "search_unavailable",
        "message": "Temporary search engine failure.",
    }


def test_langchain_tool_reports_empty_search_results(monkeypatch):
    regions = []

    class EmptyDDGS(FakeDDGS):
        def text(self, query, max_results, region="us-en"):
            regions.append(region)
            return []

    monkeypatch.setattr(
        web_search_module,
        "DDGS",
        EmptyDDGS
    )

    result = json.loads(web_search.invoke({
        "query": "Agentic RAG research",
        "max_results": 5,
    }))

    assert regions == ["us-en", "uk-en"]
    assert result["results"] == []
    assert result["error"]["type"] == "no_results"


def test_langchain_tool_reports_rate_limit_separately(monkeypatch):
    class RateLimitedDDGS(FakeDDGS):
        def text(self, query, max_results, region="us-en"):
            raise RatelimitException("Rate limit exceeded.")

    monkeypatch.setattr(
        web_search_module,
        "DDGS",
        RateLimitedDDGS
    )

    result = json.loads(web_search.invoke({
        "query": "Agentic RAG research",
        "max_results": 5,
    }))

    assert result["results"] == []
    assert result["error"]["type"] == "rate_limited"


def test_langchain_tool_reports_timeouts_separately(monkeypatch):
    class TimedOutDDGS(FakeDDGS):
        def text(self, query, max_results, region="us-en"):
            raise TimeoutException("Search timed out.")

    monkeypatch.setattr(
        web_search_module,
        "DDGS",
        TimedOutDDGS
    )

    result = json.loads(web_search.invoke({
        "query": "Agentic RAG research",
        "max_results": 5,
    }))

    assert result["results"] == []
    assert result["error"]["type"] == "timeout"


def test_direct_source_tool_fetches_allowlisted_page(monkeypatch):
    source_url = "https://www.ibm.com/think/topics/agentic-rag"

    class FakeHeaders:
        def get_content_type(self):
            return "text/html"

        def get_content_charset(self):
            return "utf-8"

    class FakeResponse:
        headers = FakeHeaders()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def read(self, size):
            assert size == web_search_module.MAX_SOURCE_BYTES + 1
            return (
                b"<html><head><title>IBM Agentic RAG</title></head>"
                b"<body><p>Official agentic RAG content.</p>"
                b"<script>ignore this script</script></body></html>"
            )

    class FakeOpener:
        def open(self, request, timeout):
            assert request.full_url == source_url
            assert timeout == web_search_module.SOURCE_FETCH_TIMEOUT_SECONDS
            return FakeResponse()

    monkeypatch.setattr(
        web_search_module,
        "build_opener",
        lambda redirect_handler: FakeOpener()
    )

    result = json.loads(fetch_source_url.invoke({"url": source_url}))

    assert result["error"] is None
    assert result["results"][0]["title"] == "IBM Agentic RAG"
    assert result["results"][0]["url"] == source_url
    assert result["results"][0]["snippet"] == (
        "IBM Agentic RAG Official agentic RAG content."
    )


def test_direct_source_tool_rejects_unapproved_urls():
    result = json.loads(fetch_source_url.invoke({
        "url": "https://example.com/agentic-rag"
    }))

    assert result["results"] == []
    assert result["error"]["type"] == "url_not_allowed"


def test_direct_source_redirect_rejects_unapproved_host():
    redirect_handler = web_search_module._AllowedSourceRedirectHandler()

    with pytest.raises(ValueError, match="approved HTTPS"):
        redirect_handler.redirect_request(
            Request("https://www.ibm.com/think/topics/agentic-rag"),
            None,
            302,
            "Found",
            {},
            "https://example.com/redirected",
        )


def test_provider_errors_are_not_hidden(monkeypatch):
    class FailingDDGS(FakeDDGS):
        def text(self, query, max_results, region="us-en"):
            raise RuntimeError("Search provider unavailable")

    monkeypatch.setattr(
        web_search_module,
        "DDGS",
        FailingDDGS
    )

    with pytest.raises(RuntimeError, match="provider unavailable"):
        search_web_results("RAG papers")
