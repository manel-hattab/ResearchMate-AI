"""Web search tool returning concise, citable search results."""

import json
import re
from html.parser import HTMLParser
from typing import TypedDict
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
from langchain_core.tools import tool


DEFAULT_MAX_RESULTS = 5
MAX_ALLOWED_RESULTS = 10
MAX_QUERY_LENGTH = 500
MAX_SNIPPET_LENGTH = 1000
SEARCH_TIMEOUT_SECONDS = 10
SEARCH_REGIONS = ("us-en", "uk-en")
SOURCE_FETCH_TIMEOUT_SECONDS = 15
MAX_SOURCE_BYTES = 1_000_000
MAX_SOURCE_TEXT_LENGTH = 12_000

ALLOWED_SOURCE_PATHS = {
    "www.ibm.com": {"/think/topics/agentic-rag"},
    "docs.nvidia.com": {"/rag/latest/agentic-rag.html"},
}


class WebSearchResult(TypedDict):
    title: str
    url: str
    snippet: str
    source: str


class SourceFetchError(Exception):
    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type


class _PageTextParser(HTMLParser):
    _ignored_tags = {"script", "style", "noscript", "svg"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text_parts: list[str] = []
        self.title_parts: list[str] = []
        self._ignored_depth = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self._ignored_tags:
            self._ignored_depth += 1
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag in self._ignored_tags and self._ignored_depth:
            self._ignored_depth -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._ignored_depth:
            return

        text = data.strip()
        if not text:
            return

        self.text_parts.append(text)
        if self._in_title:
            self.title_parts.append(text)


def _normalize_allowed_source_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Source URL cannot be empty.")

    parsed = urlsplit(url.strip())
    hostname = parsed.hostname

    if (
        parsed.scheme.lower() != "https"
        or hostname not in ALLOWED_SOURCE_PATHS
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError(
            "Only approved HTTPS source URLs are allowed."
        )

    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError(
            "Source URL has an invalid port."
        ) from error

    path = parsed.path.rstrip("/") or "/"
    if port not in (None, 443) or path not in ALLOWED_SOURCE_PATHS[hostname]:
        raise ValueError(
            "Only approved IBM Agentic RAG and NVIDIA RAG pages are allowed."
        )

    return urlunsplit(("https", hostname, path, "", ""))


class _AllowedSourceRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        allowed_url = _normalize_allowed_source_url(new_url)
        return super().redirect_request(
            request,
            file_pointer,
            code,
            message,
            headers,
            allowed_url,
        )


def _fetch_source_page(url: str) -> WebSearchResult:
    normalized_url = _normalize_allowed_source_url(url)
    request = Request(
        normalized_url,
        headers={
            "User-Agent": "ResearchMate-AI/1.0",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    opener = build_opener(_AllowedSourceRedirectHandler())

    with opener.open(
        request,
        timeout=SOURCE_FETCH_TIMEOUT_SECONDS
    ) as response:
        content_type = response.headers.get_content_type()
        if content_type not in {"text/html", "application/xhtml+xml"}:
            raise SourceFetchError(
                "unsupported_content_type",
                f"Expected an HTML page, received {content_type}.",
            )

        charset = response.headers.get_content_charset() or "utf-8"
        page_bytes = response.read(MAX_SOURCE_BYTES + 1)
        if len(page_bytes) > MAX_SOURCE_BYTES:
            raise SourceFetchError(
                "source_too_large",
                f"Source exceeds the {MAX_SOURCE_BYTES}-byte limit.",
            )

    parser = _PageTextParser()
    parser.feed(page_bytes.decode(charset, errors="replace"))
    text = re.sub(r"\s+", " ", " ".join(parser.text_parts)).strip()

    if not text:
        raise SourceFetchError(
            "empty_page",
            "The approved source page contained no readable text.",
        )

    title = re.sub(
        r"\s+",
        " ",
        " ".join(parser.title_parts)
    ).strip()
    hostname = urlsplit(normalized_url).hostname or ""

    return {
        "title": title or hostname,
        "url": normalized_url,
        "snippet": text[:MAX_SOURCE_TEXT_LENGTH],
        "source": hostname.removeprefix("www."),
    }


def _is_no_results_error(error: DDGSException) -> bool:
    return "no results found" in str(error).casefold()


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

    with DDGS(timeout=SEARCH_TIMEOUT_SECONDS) as search_client:
        for region in SEARCH_REGIONS:
            try:
                results = search_client.text(
                    query,
                    max_results=max_results,
                    region=region,
                )
            except DDGSException as error:
                if not _is_no_results_error(error):
                    raise
                continue

            normalized_results: list[WebSearchResult] = []
            seen_urls: set[str] = set()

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

            if normalized_results:
                return normalized_results

    return []


@tool("web_search")
def web_search(
    query: str,
    max_results: int = DEFAULT_MAX_RESULTS
) -> str:
    """Search the Web and return JSON results with titles, snippets, and URLs."""

    try:
        results = search_web_results(query, max_results)
    except DDGSException as error:
        if isinstance(error, RatelimitException):
            error_type = "rate_limited"
        elif isinstance(error, TimeoutException):
            error_type = "timeout"
        else:
            error_type = "search_unavailable"

        return json.dumps(
            {
                "provider": "DuckDuckGo",
                "query": query.strip(),
                "results": [],
                "error": {
                    "type": error_type,
                    "message": str(error),
                },
            },
            ensure_ascii=False
        )

    return json.dumps(
        {
            "provider": "DuckDuckGo",
            "query": query.strip(),
            "results": results,
            "error": (
                None
                if results
                else {
                    "type": "no_results",
                    "message": "The search provider returned no results.",
                }
            ),
        },
        ensure_ascii=False
    )


@tool("fetch_source_url")
def fetch_source_url(url: str) -> str:
    """Fetch text directly from the approved IBM Agentic RAG or NVIDIA RAG page."""

    try:
        source = _fetch_source_page(url)
    except ValueError as error:
        error_payload = {
            "type": "url_not_allowed",
            "message": str(error),
        }
    except SourceFetchError as error:
        error_payload = {
            "type": error.error_type,
            "message": str(error),
        }
    except (HTTPError, URLError, TimeoutError, OSError) as error:
        error_payload = {
            "type": "fetch_failed",
            "message": str(error),
        }
    else:
        return json.dumps(
            {
                "provider": "Direct URL",
                "query": source["url"],
                "results": [source],
                "error": None,
            },
            ensure_ascii=False
        )

    return json.dumps(
        {
            "provider": "Direct URL",
            "query": url,
            "results": [],
            "error": error_payload,
        },
        ensure_ascii=False
    )
