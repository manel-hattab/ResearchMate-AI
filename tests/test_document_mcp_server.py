import asyncio
import json

import pytest

from src.tools import document_mcp_server


class FakeRetriever:
    def retrieve(self, query, top_k):
        assert query == "self-attention"
        assert top_k == 2
        return [
            {
                "chunk_id": "attention_0001",
                "content": "Self-attention relates positions in a sequence.",
                "metadata": {
                    "source": "attention_is_all_you_need.pdf",
                    "section": "3. Attention"
                },
                "distance": 0.12
            }
        ]


def test_mcp_tool_returns_retrieved_passages(monkeypatch):
    monkeypatch.setattr(
        document_mcp_server,
        "_retriever",
        FakeRetriever()
    )

    result = json.loads(
        document_mcp_server.search_papers(
            "self-attention",
            top_k=2
        )
    )

    assert result["query"] == "self-attention"
    assert result["results"] == [
        {
            "chunk_id": "attention_0001",
            "content": "Self-attention relates positions in a sequence.",
            "source": "attention_is_all_you_need.pdf",
            "section": "3. Attention",
            "distance": 0.12
        }
    ]


@pytest.mark.parametrize(
    ("query", "top_k"),
    [
        ("", 5),
        ("self-attention", 0),
        ("self-attention", 11),
        ("self-attention", True),
    ],
)
def test_mcp_tool_rejects_invalid_inputs(query, top_k):
    with pytest.raises(ValueError):
        document_mcp_server.search_papers(query, top_k)


def test_mcp_server_registers_document_search_tool():
    tools = asyncio.run(document_mcp_server.mcp.list_tools())

    assert "search_papers" in [
        tool.name for tool in tools
    ]
