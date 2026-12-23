"""Web search tool returning concise, citable search results."""

import json
from typing import TypedDict
from urllib.parse import urlsplit

from ddgs import DDGS
from langchain_core.tools import tool


DEFAULT_MAX_RESULTS = 5
MAX_ALLOWED_RESULTS = 10
MAX_QUERY_LENGTH = 500
MAX_SNIPPET_LENGTH = 1000
SEARCH_TIMEOUT_SECONDS = 10


class WebSearchResult(TypedDict):
    title: str
    url: str
    snippet: str
    source: str


def search_web_results(
    query: str,
    max_results: int = DEFAULT_MAX_RESULTS
) -> list[WebSearchResult]:
    """Search the public Web and normalize results for citation."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    query = query.strip()

    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError(
            f"Search query cannot exceed {MAX_QUERY_LENGTH} characters."
        )

    if (
        isinstance(max_results, bool)
        or not isinstance(max_results, int)
        or not 1 <= max_results <= MAX_ALLOWED_RESULTS
    ):
        raise ValueError(
            f"max_results must be an integer from 1 to "
            f"{MAX_ALLOWED_RESULTS}."
        )

    normalized_results: list[WebSearchResult] = []
    seen_urls: set[str] = set()

    with DDGS(timeout=SEARCH_TIMEOUT_SECONDS) as search_client:
        results = search_client.text(
            query,
            max_results=max_results
        )

        for result in results:
            title = str(result.get("title") or "").strip()
            url = str(
                result.get("href") or result.get("url") or ""
            ).strip()
            parsed_url = urlsplit(url)

            if (
                not title
                or parsed_url.scheme not in {"http", "https"}
                or not parsed_url.netloc
                or url in seen_urls
            ):
                continue

            snippet = str(
                result.get("body") or result.get("snippet") or ""
            ).strip()

            normalized_results.append({
                "title": title,
                "url": url,
                "snippet": snippet[:MAX_SNIPPET_LENGTH],
                "source": parsed_url.netloc.removeprefix("www.")
            })
            seen_urls.add(url)

            if len(normalized_results) == max_results:
                break

    return normalized_results


@tool("web_search")
def web_search(
    query: str,
    max_results: int = DEFAULT_MAX_RESULTS
) -> str:
    """Search the Web and return JSON results with titles, snippets, and URLs."""

    results = search_web_results(query, max_results)

    return json.dumps(
        {
            "provider": "DuckDuckGo",
            "query": query.strip(),
            "results": results
        },
        ensure_ascii=False
    )
