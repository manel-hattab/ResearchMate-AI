"""MCP server exposing the existing ResearchMate document retriever."""

import json
import sys
from contextlib import redirect_stdout
from typing import Any

from mcp.server.fastmcp import FastMCP

from src.retrieval.retrieve import ResearchRetriever


DEFAULT_TOP_K = 5
MAX_TOP_K = 10

mcp = FastMCP(
    "ResearchMate Document Search",
    instructions=(
        "Search the indexed ResearchMate scientific papers. "
        "Return the retrieved passages with their paper and section sources."
    )
)

_retriever: ResearchRetriever | None = None


def _get_retriever() -> ResearchRetriever:
    """Create the retriever on first use without polluting MCP stdio."""

    global _retriever

    if _retriever is None:
        with redirect_stdout(sys.stderr):
            _retriever = ResearchRetriever()

    return _retriever


@mcp.tool(
    name="search_papers",
    description=(
        "Find relevant passages in the indexed scientific papers. "
        "Returns JSON with passage content, paper source, section, "
        "chunk ID, and retrieval distance."
    )
)
def search_papers(
    query: str,
    top_k: int = DEFAULT_TOP_K
) -> str:
    """Search the document corpus and return JSON-encoded source passages."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or not 1 <= top_k <= MAX_TOP_K
    ):
        raise ValueError(
            f"top_k must be an integer from 1 to {MAX_TOP_K}."
        )

    retrieved_chunks = _get_retriever().retrieve(
        query.strip(),
        top_k=top_k
    )

    results: list[dict[str, Any]] = []

    for chunk in retrieved_chunks:
        metadata = chunk.get("metadata") or {}

        results.append({
            "chunk_id": chunk.get("chunk_id", ""),
            "content": chunk.get("content", ""),
            "source": metadata.get("source", "Unknown source"),
            "section": metadata.get("section", "Unknown section"),
            "distance": chunk.get("distance")
        })

    return json.dumps(
        {
            "query": query.strip(),
            "results": results
        },
        ensure_ascii=False
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
