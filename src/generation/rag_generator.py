
"""
ResearchMate-AI RAG Generator
Combines retrieval with Gemini LLM for answer generation.
Uses the official Google Gen AI SDK.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Add project root to Python path
sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.retrieval.retrieve import ResearchRetriever

# Load environment variables
load_dotenv()

# Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.1-flash-lite"
)
GEMINI_TEMPERATURE = float(
    os.getenv("GEMINI_TEMPERATURE", "0.1")
)
GEMINI_MAX_TOKENS = int(
    os.getenv("GEMINI_MAX_TOKENS", "1000")
)
RETRIEVAL_TOP_K = int(
    os.getenv("RETRIEVAL_TOP_K", "5")
)


class RAGGenerator:
    """
    RAG system combining retrieval and Gemini generation.
    """

    def __init__(self):
        """Initialize retriever and Gemini LLM."""

        # Check Gemini API key
        if not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY not found in environment variables. "
                "Please set it in your .env file."
            )

        # Initialize Gemini client
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model_name = GEMINI_MODEL

        # Initialize retriever
        print("Initializing retriever...")
        self.retriever = ResearchRetriever()

        print(
            f"RAG Generator initialized with {self.model_name}"
        )

    def _build_prompt(
        self,
        question: str,
        retrieved_chunks: List[Dict]
    ) -> str:
        """
        Build the prompt for Gemini using retrieved context.

        Args:
            question: User question
            retrieved_chunks: Retrieved document chunks

        Returns:
            Formatted prompt string
        """

        # Build context from retrieved chunks
        context_parts = []

        for i, chunk in enumerate(retrieved_chunks, start=1):
            source = chunk["metadata"]["source"]
            section = chunk["metadata"]["section"]
            content = chunk["content"]

            context_parts.append(
                f"[Document {i}] {source} - {section}\n{content}"
            )

        context = "\n\n".join(context_parts)

        # Build the prompt
        prompt = f"""You are an AI assistant specialized in scientific research papers about NLP and information retrieval.

Your task is to answer questions based ONLY on the provided context from research papers.

Context from research papers:
{context}

Question: {question}

Instructions:
1. Answer the question using ONLY information from the provided context.
2. Be precise and cite the source document when relevant.
3. If the context doesn't contain enough information, say so clearly.
4. Use technical language appropriate for researchers.
5. Keep the answer concise but complete.

Answer:"""

        return prompt

    def generate(
        self,
        question: str,
        top_k: int = RETRIEVAL_TOP_K,
        return_sources: bool = True
    ) -> Dict:
        """
        Generate an answer using RAG (Retrieval + Generation).

        Args:
            question: User question
            top_k: Number of chunks to retrieve
            return_sources: Whether to return source chunks

        Returns:
            Dictionary containing the answer, question,
            model information and optionally the sources.
        """

        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        # Step 1: Retrieve relevant chunks
        print(
            f"\nRetrieving top-{top_k} relevant chunks..."
        )

        retrieved_chunks = self.retriever.retrieve(
            question,
            top_k=top_k
        )

        print(f"Retrieved {len(retrieved_chunks)} chunks")

        # Step 2: Build prompt with context
        prompt = self._build_prompt(
            question,
            retrieved_chunks
        )

        # Step 3: Generate answer with Gemini
        print("Generating answer with Gemini...")

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=GEMINI_TEMPERATURE,
                max_output_tokens=GEMINI_MAX_TOKENS
            )
        )

        answer = response.text

        # Step 4: Format result
        result = {
            "question": question,
            "answer": answer,
            "model": self.model_name,
            "num_sources": len(retrieved_chunks)
        }

        if return_sources:
            result["sources"] = [
                {
                    "source": chunk["metadata"]["source"],
                    "section": chunk["metadata"]["section"],
                    "content": chunk["content"][:200] + "...",
                    "distance": chunk["distance"]
                }
                for chunk in retrieved_chunks
            ]

        return result


def main():
    """Test the RAG generator with sample questions."""

    print("=" * 70)
    print("ResearchMate-AI | RAG Generator Test")
    print("=" * 70)

    # Initialize RAG
    rag = RAGGenerator()

    # Test questions
    test_questions = [
        "What is self-attention in the Transformer model?",
        "How does Dense Passage Retrieval work?",
        "What are the main components of RAG?"
    ]

    for question in test_questions:

        print("\n" + "=" * 70)
        print(f"QUESTION: {question}")
        print("=" * 70)

        result = rag.generate(
            question,
            top_k=3,
            return_sources=True
        )

        print(f"\nANSWER:\n{result['answer']}")

        print(
            f"\nSOURCES USED ({result['num_sources']}):"
        )

        for i, source in enumerate(
            result["sources"],
            start=1
        ):
            print(
                f"  {i}. {source['source']} - "
                f"{source['section']}"
            )
            print(
                f"     Distance: {source['distance']:.4f}"
            )

        print("-" * 70)


if __name__ == "__main__":
    main()
