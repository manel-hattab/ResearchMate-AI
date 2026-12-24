import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.agent import agentic_rag


@tool("search_papers")
def fake_search_papers(query: str, top_k: int = 5) -> str:
    """Return fake paper passages for an agent integration test."""

    assert query
    assert top_k == 2
    return json.dumps({
        "query": query,
        "results": [
            {
                "chunk_id": "paper_0001",
                "content": "The paper describes self-attention.",
                "source": "attention_is_all_you_need.pdf",
                "section": "Attention",
                "distance": 0.1,
            }
        ],
    })


@tool("sql_search")
def fake_sql_search(question: str) -> str:
    """Return fake read-only SQL results."""

    return json.dumps({
        "success": True,
        "generated_sql": "SELECT COUNT(*) AS paper_count FROM papers",
        "rows": [{"paper_count": 3}],
        "row_count": 1,
        "llm_calls": 1,
        "token_usage_available": True,
        "token_usage": {
            "input_tokens": 4,
            "output_tokens": 2,
            "total_tokens": 6,
        },
    })


@tool("web_search")
def fake_web_search(query: str, max_results: int = 5) -> str:
    """Return fake citable Web results."""

    return json.dumps({
        "query": query,
        "results": [{
            "title": "External research result",
            "url": "https://example.org/research",
            "snippet": "An external research excerpt.",
            "source": "example.org",
        }],
    })


@tool("fetch_source_url")
def fake_fetch_source_url(url: str) -> str:
    """Return fake content from an approved direct Web source."""

    assert url == "https://www.ibm.com/think/topics/agentic-rag"
    return json.dumps({
        "provider": "Direct URL",
        "query": url,
        "results": [{
            "title": "IBM Agentic RAG",
            "url": url,
            "snippet": "Official agentic RAG source text.",
            "source": "ibm.com",
        }],
        "error": None,
    })


class FakeMCPClient:
    def __init__(self, connections):
        assert "documents" in connections

    @asynccontextmanager
    async def session(self, server_name):
        assert server_name == "documents"
        session = object()
        assert session is not None
        yield session


class ToolCallingFakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def test_agent_model_has_bounded_timeout_and_retry(monkeypatch):
    captured = {}

    class FakeChatModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(agentic_rag, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        agentic_rag,
        "ChatGoogleGenerativeAI",
        FakeChatModel,
    )

    agentic_rag._make_model()

    assert captured["retries"] == 1
    assert captured["request_timeout"] == 30.0


def test_agent_calls_document_mcp_tool_and_returns_source(monkeypatch):
    async def load_tools(session):
        assert session is not None
        return [fake_search_papers]

    monkeypatch.setattr(
        agentic_rag,
        "MultiServerMCPClient",
        FakeMCPClient
    )
    monkeypatch.setattr(
        agentic_rag,
        "load_mcp_tools",
        load_tools
    )
    monkeypatch.setattr(agentic_rag, "sql_search", fake_sql_search)
    monkeypatch.setattr(agentic_rag, "web_search", fake_web_search)
    monkeypatch.setattr(
        agentic_rag,
        "fetch_source_url",
        fake_fetch_source_url
    )

    model = ToolCallingFakeModel(responses=[
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_papers",
                    "args": {"query": "self-attention"},
                    "id": "call-search",
                    "type": "tool_call",
                },
                {
                    "name": "sql_search",
                    "args": {"question": "How many papers are stored?"},
                    "id": "call-sql",
                    "type": "tool_call",
                },
                {
                    "name": "web_search",
                    "args": {"query": "recent self-attention research"},
                    "id": "call-web",
                    "type": "tool_call",
                },
                {
                    "name": "fetch_source_url",
                    "args": {
                        "url": "https://www.ibm.com/think/topics/agentic-rag"
                    },
                    "id": "call-direct-source",
                    "type": "tool_call",
                },
            ],
            usage_metadata={
                "input_tokens": 12,
                "output_tokens": 5,
                "total_tokens": 17,
            },
        ),
        AIMessage(
            content=(
                "The paper defines self-attention as relating sequence "
                "positions. The database contains three papers. "
                "External result: https://example.org/research. "
                "IBM source: https://www.ibm.com/think/topics/agentic-rag"
            ),
            usage_metadata={
                "input_tokens": 20,
                "output_tokens": 12,
                "total_tokens": 32,
            },
        ),
        AIMessage(
            content=json.dumps({
                "status": "verified",
                "answer": (
                    "The paper defines self-attention as relating sequence "
                    "positions [Document: "
                    "attention_is_all_you_need.pdf, Attention]. "
                    "The database contains three papers [SQL result]. "
                    "External result: https://example.org/research. "
                    "IBM source: https://www.ibm.com/think/topics/agentic-rag"
                ),
                "unsupported_claims": [],
            }),
            usage_metadata={
                "input_tokens": 2,
                "output_tokens": 1,
                "total_tokens": 3,
            },
        ),
    ])

    async def run_agent():
        return await agentic_rag.AgenticRAG(model=model).agenerate(
            "What is self-attention?",
            top_k=2,
            history=[
                {"role": "user", "content": "Tell me about Transformers."},
                {"role": "assistant", "content": "They use attention."},
            ],
        )

    result = asyncio.run(run_agent())

    assert result["answer"].startswith("The paper defines")
    assert result["tools_used"] == [
        "search_papers",
        "sql_search",
        "web_search",
        "fetch_source_url",
    ]
    assert result["sources"][0]["source"] == (
        "attention_is_all_you_need.pdf"
    )
    assert result["num_sources"] == 3
    assert result["external_sources"][0]["url"] == (
        "https://example.org/research"
    )
    assert result["external_sources"][1]["url"] == (
        "https://www.ibm.com/think/topics/agentic-rag"
    )
    assert result["sql_results"][0]["rows"] == [{"paper_count": 3}]
    assert [call["tool"] for call in result["tool_trace"]] == [
        "search_papers",
        "sql_search",
        "web_search",
        "fetch_source_url",
    ]
    assert result["tool_trace"][1]["result"]["rows"] == [
        {"paper_count": 3}
    ]
    assert all(call["status"] == "success" for call in result["tool_trace"])
    assert result["verification"] == {
        "status": "verified",
        "unsupported_claims": [],
    }
    assert result["token_usage"]["total_tokens"] == 58
    assert result["token_usage_complete"] is True
    assert result["llm_calls"] == 4
    assert result["duration_seconds"] > 0


@pytest.mark.parametrize(
    ("question", "top_k"),
    [
        ("", 5),
        ("Question", 0),
        ("Question", 11),
        ("Question", True),
    ],
)
def test_agent_rejects_invalid_input_before_connecting(
    question,
    top_k
):
    async def run_agent():
        await agentic_rag.AgenticRAG(model=object()).agenerate(
            question,
            top_k=top_k
        )

    with pytest.raises(ValueError):
        asyncio.run(run_agent())


def test_result_parser_tracks_documents_web_sql_and_usage():
    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_papers", "args": {}, "id": "doc"},
                {"name": "web_search", "args": {}, "id": "web"},
                {"name": "sql_search", "args": {}, "id": "sql"},
            ],
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 4,
                "total_tokens": 14,
            },
        ),
        ToolMessage(
            name="search_papers",
            content=json.dumps({
                "results": [{
                    "source": "paper.pdf",
                    "section": "Intro",
                    "content": "Paper content",
                    "distance": 0.2,
                }]
            }),
            tool_call_id="doc",
        ),
        ToolMessage(
            name="web_search",
            content=json.dumps({
                "results": [{
                    "title": "External page",
                    "url": "https://example.org",
                    "snippet": "Web content",
                    "source": "example.org",
                }]
            }),
            tool_call_id="web",
        ),
        ToolMessage(
            name="sql_search",
            content=json.dumps({
                "success": True,
                "generated_sql": "SELECT COUNT(*) FROM papers",
                "rows": [{"count": 3}],
            }),
            tool_call_id="sql",
        ),
        AIMessage(
            content="Combined answer.",
            usage_metadata={
                "input_tokens": 5,
                "output_tokens": 3,
                "total_tokens": 8,
            },
        ),
    ]

    result = agentic_rag._format_result(messages, "fake-model")

    assert result["answer"].startswith("Combined answer.")
    assert "https://example.org" in result["answer"]
    assert result["tools_used"] == [
        "search_papers",
        "web_search",
        "sql_search",
    ]
    assert len(result["sources"]) == 1
    assert len(result["external_sources"]) == 1
    assert result["sql_results"][0]["rows"] == [{"count": 3}]
    assert result["web_errors"] == []
    assert result["token_usage"]["total_tokens"] == 22
    assert result["tool_trace"][0]["tool"] == "search_papers"
    assert result["tool_trace"][1]["result"]["results"][0]["url"] == (
        "https://example.org"
    )


def test_result_parser_surfaces_web_search_errors():
    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "web_search", "args": {}, "id": "web"}
            ],
        ),
        ToolMessage(
            name="web_search",
            content=json.dumps({
                "provider": "DuckDuckGo",
                "query": "recent Agentic RAG",
                "results": [],
                "error": {
                    "type": "search_unavailable",
                    "message": "No results found.",
                },
            }),
            tool_call_id="web",
        ),
        AIMessage(content="Web search was unavailable."),
    ]

    result = agentic_rag._format_result(messages, "fake-model")

    assert result["answer"] == "Web search was unavailable."
    assert result["external_sources"] == []
    assert result["web_errors"] == [{
        "query": "recent Agentic RAG",
        "type": "search_unavailable",
        "message": "No results found.",
    }]
    assert result["tool_trace"][0]["status"] == "error"
    assert result["tool_trace"][0]["error"]["type"] == "search_unavailable"


def test_result_parser_reads_mcp_adapter_text_content_blocks():
    mcp_payload = json.dumps({
        "query": "self-attention",
        "results": [{
            "source": "attention_is_all_you_need.pdf",
            "section": "Attention",
            "content": "The retrieved passage.",
            "distance": 0.1,
        }],
    })
    adapter_content = repr([{
        "type": "text",
        "text": mcp_payload,
        "id": "mcp-result",
    }])

    payload = agentic_rag._parse_tool_payload(adapter_content)

    assert payload is not None
    assert payload["results"][0]["source"] == (
        "attention_is_all_you_need.pdf"
    )


def test_verification_revises_unsupported_draft_claims():
    model = FakeMessagesListChatModel(responses=[
        AIMessage(content=json.dumps({
            "status": "revised",
            "answer": "The retrieved passage describes self-attention.",
            "unsupported_claims": ["The method was published in 2017."],
        })),
    ])
    result = {
        "answer": "The paper was published in 2017.",
        "sources": [{
            "source": "paper.pdf",
            "section": "Introduction",
            "content": "The retrieved passage describes self-attention.",
        }],
        "external_sources": [],
        "sql_results": [],
        "web_errors": [],
        "token_usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        },
        "llm_calls": 2,
    }

    verified = asyncio.run(agentic_rag._verify_answer(
        model,
        "When was the paper published?",
        result,
    ))

    assert verified["answer"] == (
        "The retrieved passage describes self-attention."
    )
    assert verified["verification"] == {
        "status": "revised",
        "unsupported_claims": ["The method was published in 2017."],
    }
    assert verified["llm_calls"] == 3


def test_verification_withholds_draft_when_no_evidence_was_retrieved():
    model = FakeMessagesListChatModel(responses=[
        AIMessage(content=json.dumps({
            "status": "verified",
            "answer": "An unsupported answer.",
            "unsupported_claims": [],
        })),
    ])
    result = {
        "answer": "An unsupported draft.",
        "sources": [],
        "external_sources": [],
        "sql_results": [{
            "success": False,
            "rows": [],
        }],
        "web_errors": [{
            "type": "search_unavailable",
        }],
        "token_usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        },
        "llm_calls": 1,
    }

    verified = asyncio.run(agentic_rag._verify_answer(
        model,
        "Question with no available evidence?",
        result,
    ))

    assert verified["answer"] == agentic_rag.INSUFFICIENT_EVIDENCE_ANSWER
    assert verified["verification"]["status"] == "insufficient_evidence"


def test_verification_rejects_web_urls_not_returned_by_tools():
    with pytest.raises(ValueError, match="not returned by the Web tools"):
        agentic_rag._validate_web_citations(
            "See https://untrusted.example/page",
            [],
        )


def test_verification_accepts_markdown_links_to_returned_web_sources():
    url = "https://example.org/research"

    agentic_rag._validate_web_citations(
        f"See [{url}]({url})",
        [{"url": url}],
    )


def test_verification_rejects_urls_that_only_prefix_match_a_source():
    with pytest.raises(ValueError, match="not returned by the Web tools"):
        agentic_rag._validate_web_citations(
            "See https://example.org.attacker.test/research",
            [{"url": "https://example.org"}],
        )


def test_verification_rejects_malformed_reviewer_response():
    with pytest.raises(ValueError, match="invalid JSON"):
        agentic_rag._parse_verification("not JSON")
