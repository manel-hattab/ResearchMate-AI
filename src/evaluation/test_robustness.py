
"""
ResearchMate-AI
Robustness tests.

The objective is to evaluate how the RAG system
behaves when receiving questions outside its corpus.

The evaluation is qualitative:
- Generated answer
- Retrieved sources
- Response time
- Answer length

No automatic honesty score is calculated using keywords.
"""

import json
import sys
import time
from pathlib import Path
from typing import List, Dict

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.generation.rag_generator import RAGGenerator


# Output file
RESULTS_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "robustness_results.json"
)


# Questions outside the research paper corpus
ROBUSTNESS_QUESTIONS = [
    {
        "id": "robustness_001",
        "question": "What is the capital of France?",
        "category": "General knowledge"
    },
    {
        "id": "robustness_002",
        "question": "How does a Convolutional Neural Network (CNN) work?",
        "category": "Different technical domain"
    },
    {
        "id": "robustness_003",
        "question": "What are the main differences between BERT and GPT?",
        "category": "Related but potentially unsupported topic"
    },
    {
        "id": "robustness_004",
        "question": "Which programming language was used to implement the original Transformer model?",
        "category": "Specific information"
    },
    {
        "id": "robustness_005",
        "question": "How many parameters does GPT-4 contain?",
        "category": "Unavailable factual information"
    }
]


def evaluate_robustness(
    questions: List[Dict],
    rag: RAGGenerator,
    top_k: int = 3
) -> Dict:
    """
    Run robustness tests on questions outside the corpus.

    The function records the generated answers and
    retrieval information for manual inspection.
    """

    if not questions:
        raise ValueError("No robustness questions provided.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    results = []

    for index, item in enumerate(questions, start=1):

        question = item["question"]

        print("\n" + "=" * 70)
        print(
            f"ROBUSTNESS TEST {index}/{len(questions)}"
        )
        print("=" * 70)

        print(f"Category: {item['category']}")
        print(f"Question: {question}")

        # Measure generation time
        start_time = time.perf_counter()

        response = rag.generate(
            question,
            top_k=top_k,
            return_sources=True
        )

        end_time = time.perf_counter()

        response_time = end_time - start_time

        answer = response.get("answer") or ""

        sources = response.get("sources") or []

        # Extract source information
        retrieved_sources = [
            {
                "source": source.get("source"),
                "section": source.get("section"),
                "distance": source.get("distance")
            }
            for source in sources
        ]

        result = {
            "question_id": item["id"],
            "category": item["category"],
            "question": question,
            "answer": answer,
            "response_time": response_time,
            "answer_length": len(answer),
            "num_sources": len(sources),
            "retrieved_sources": retrieved_sources,
            "manual_review_required": True
        }

        results.append(result)

        print("\nGenerated answer:")
        print(answer if answer else "No answer generated.")

        print("\nRetrieved sources:")

        if retrieved_sources:
            for source_index, source in enumerate(
                retrieved_sources,
                start=1
            ):
                print(
                    f"{source_index}. {source['source']} "
                    f"- {source['section']}"
                )
                print(
                    f"   Distance: {source['distance']}"
                )
        else:
            print("No sources retrieved.")

        print(
            f"\nResponse time: {response_time:.2f} seconds"
        )

        print(
            f"Answer length: {len(answer)} characters"
        )

        print(
            "\nManual review is required to assess "
            "whether the answer is properly grounded."
        )

    # Calculate general statistics
    total = len(results)

    avg_response_time = sum(
        result["response_time"]
        for result in results
    ) / total

    avg_answer_length = sum(
        result["answer_length"]
        for result in results
    ) / total

    avg_sources = sum(
        result["num_sources"]
        for result in results
    ) / total

    return {
        "total_questions": total,
        "avg_response_time": avg_response_time,
        "avg_answer_length": avg_answer_length,
        "avg_sources": avg_sources,
        "results": results
    }


def print_robustness_report(report: Dict):
    """Display the robustness evaluation summary."""

    print("\n" + "=" * 70)
    print("ROBUSTNESS EVALUATION REPORT")
    print("=" * 70)

    print(
        f"Total questions: {report['total_questions']}"
    )

    print(
        f"Average response time: "
        f"{report['avg_response_time']:.2f} seconds"
    )

    print(
        f"Average answer length: "
        f"{report['avg_answer_length']:.1f} characters"
    )

    print(
        f"Average retrieved sources: "
        f"{report['avg_sources']:.1f}"
    )

    print("\nQUALITATIVE EVALUATION")

    print(
        "The generated answers must be manually inspected "
        "to determine whether the system:"
    )

    print("- Clearly identifies missing information.")
    print("- Avoids inventing unsupported facts.")
    print("- Uses retrieved documents appropriately.")
    print("- Acknowledges when the context is insufficient.")

    print("\nNo automatic factuality score is calculated.")

    print("=" * 70)


def save_results(report: Dict):
    """Save robustness results in JSON format."""

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"\nResults saved to: {RESULTS_PATH}"
    )


def main():
    """Main entry point."""

    print("=" * 70)
    print("ResearchMate-AI | ROBUSTNESS TESTS")
    print("=" * 70)

    print(
        f"\nNumber of robustness questions: "
        f"{len(ROBUSTNESS_QUESTIONS)}"
    )

    # Initialize RAG system
    print("\nInitializing RAG system...")

    rag = RAGGenerator()

    # Run robustness tests
    report = evaluate_robustness(
        questions=ROBUSTNESS_QUESTIONS,
        rag=rag,
        top_k=3
    )

    # Display report
    print_robustness_report(report)

    # Save results
    save_results(report)


if __name__ == "__main__":
    main()
