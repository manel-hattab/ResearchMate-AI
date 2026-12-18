import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.retrieval.retrieve import ResearchRetriever

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "golden_dataset.json"

def load_golden_dataset():
    data = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    return data

def evaluate_retrieval(retriever, questions, top_k=5):
    results = []
    
    for q in questions:
        q_id = q["id"]
        question = q["question"]
        expected_source = q["expected_source"]
        
        retrieved = retriever.retrieve(question, top_k=top_k)
        
        sources_retrieved = [r["metadata"]["source"] for r in retrieved]
        
        correct_source_found = expected_source in sources_retrieved
        
        if correct_source_found:
            rank = sources_retrieved.index(expected_source) + 1
        else:
            rank = None
        
        results.append({
            "question_id": q_id,
            "question": question,
            "expected_source": expected_source,
            "retrieved_sources": sources_retrieved,
            "correct_source_found": correct_source_found,
            "rank": rank,
            "top_distance": retrieved[0]["distance"] if retrieved else None
        })
    
    return results

def calculate_metrics(results):
    total = len(results)
    correct = sum(1 for r in results if r["correct_source_found"])
    
    accuracy = correct / total if total > 0 else 0
    
    mrr = 0
    for r in results:
        if r["rank"] is not None:
            mrr += 1 / r["rank"]
    mrr /= total if total > 0 else 1
    
    return {
        "total_questions": total,
        "correct_retrievals": correct,
        "accuracy": accuracy,
        "mrr": mrr
    }

def main():
    print("=" * 70)
    print("ResearchMate-AI | Retrieval Evaluation on Golden Dataset")
    print("=" * 70)
    
    print("\nLoading golden dataset...")
    dataset = load_golden_dataset()
    questions = dataset["questions"]
    
    print(f"Total questions: {len(questions)}")
    
    print("\nInitializing retriever...")
    retriever = ResearchRetriever()
    
    print("\nTesting retrieval on all questions...")
    print("-" * 70)
    
    results = evaluate_retrieval(retriever, questions, top_k=5)
    
    for result in results:
        status = "✓" if result["correct_source_found"] else "✗"
        rank_info = f" (rank {result['rank']})" if result["rank"] else ""
        
        print(f"\n{status} {result['question_id']}: {result['question'][:60]}...")
        print(f"   Expected: {result['expected_source']}")
        print(f"   Retrieved: {result['retrieved_sources'][0]}{rank_info}")
        
        if not result["correct_source_found"]:
            print(f"   Top-5: {result['retrieved_sources']}")
    
    print("\n" + "=" * 70)
    print("METRICS")
    print("=" * 70)
    
    metrics = calculate_metrics(results)
    
    print(f"Total questions: {metrics['total_questions']}")
    print(f"Correct retrievals: {metrics['correct_retrievals']}")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"MRR (Mean Reciprocal Rank): {metrics['mrr']:.4f}")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()
