"""
Système d'évaluation complet pour ResearchMate-AI
Évalue la qualité du retrieval et de la génération
"""

import json
import time
from pathlib import Path
from typing import List, Dict
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.generation.rag_generator import RAGGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "golden_dataset.json"
RESULTS_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_results.json"


def load_golden_dataset() -> List[Dict]:
    """Charge le golden dataset."""
    data = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    return data["questions"]


def evaluate_retrieval_quality(questions: List[Dict], rag: RAGGenerator, top_k: int = 5) -> Dict:
    """
    Évalue la qualité du retrieval.
    
    Métriques:
    - Accuracy: Le bon document est-il dans les top-K ?
    - MRR (Mean Reciprocal Rank): Position du bon document
    - Precision@K: Proportion de documents pertinents
    """
    results = []
    
    for q in questions:
        question = q["question"]
        expected_source = q["expected_source"]
        
        # Retrieve
        retrieved = rag.retriever.retrieve(question, top_k=top_k)
        retrieved_sources = [r["metadata"]["source"] for r in retrieved]
        
        # Metrics
        correct = expected_source in retrieved_sources
        rank = retrieved_sources.index(expected_source) + 1 if correct else None
        
        results.append({
            "question_id": q["id"],
            "correct": correct,
            "rank": rank,
            "top_distance": retrieved[0]["distance"] if retrieved else None
        })
    
    # Calculate overall metrics
    total = len(results)
    accuracy = sum(1 for r in results if r["correct"]) / total
    
    mrr = sum(1/r["rank"] for r in results if r["rank"]) / total
    
    avg_distance = sum(r["top_distance"] for r in results if r["top_distance"]) / total
    
    return {
        "accuracy": accuracy,
        "mrr": mrr,
        "avg_top_distance": avg_distance,
        "total_questions": total,
        "correct_retrievals": sum(1 for r in results if r["correct"]),
        "details": results
    }


def evaluate_generation_quality(questions: List[Dict], rag: RAGGenerator, top_k: int = 5) -> Dict:
    """
    Évalue la qualité de la génération.
    
    Métriques:
    - Response Time: Temps de génération
    - Answer Length: Longueur des réponses
    - Source Usage: Nombre de sources citées
    """
    results = []
    
    for q in questions:
        question = q["question"]
        
        # Generate
        start_time = time.time()
        result = rag.generate(question, top_k=top_k, return_sources=True)
        end_time = time.time()
        
        response_time = end_time - start_time
        answer_length = len(result["answer"])
        
        # Check for honesty indicators
        answer_lower = result["answer"].lower()
        honest_phrases = [
            "does not contain", "not found", "not mentioned",
            "not available", "cannot find", "no information"
        ]
        is_honest = any(phrase in answer_lower for phrase in honest_phrases)
        
        results.append({
            "question_id": q["id"],
            "response_time": response_time,
            "answer_length": answer_length,
            "num_sources": result["num_sources"],
            "is_honest": is_honest if q.get("expected_source") == "none" else None
        })
    
    # Calculate metrics
    avg_response_time = sum(r["response_time"] for r in results) / len(results)
    avg_answer_length = sum(r["answer_length"] for r in results) / len(results)
    avg_sources = sum(r["num_sources"] for r in results) / len(results)
    
    return {
        "avg_response_time": avg_response_time,
        "avg_answer_length": avg_answer_length,
        "avg_sources_used": avg_sources,
        "total_questions": len(results),
        "details": results
    }


def evaluate_full_system(top_k: int = 5) -> Dict:
    """Évaluation complète du système RAG."""
    
    print("=" * 70)
    print("ÉVALUATION COMPLÈTE DU SYSTÈME RAG")
    print("=" * 70)
    
    # Load dataset and system
    print("\n📚 Chargement du golden dataset...")
    questions = load_golden_dataset()
    print(f"   {len(questions)} questions chargées")
    
    print("\n🤖 Initialisation du système RAG...")
    rag = RAGGenerator()
    
    # Retrieval Evaluation
    print("\n" + "=" * 70)
    print("1️⃣ ÉVALUATION DU RETRIEVAL")
    print("=" * 70)
    
    retrieval_results = evaluate_retrieval_quality(questions, rag, top_k)
    
    print(f"\n✅ Accuracy: {retrieval_results['accuracy']:.2%}")
    print(f"📊 MRR: {retrieval_results['mrr']:.4f}")
    print(f"📏 Distance moyenne: {retrieval_results['avg_top_distance']:.4f}")
    print(f"✔️ Retrievals corrects: {retrieval_results['correct_retrievals']}/{retrieval_results['total_questions']}")
    
    # Generation Evaluation
    print("\n" + "=" * 70)
    print("2️⃣ ÉVALUATION DE LA GÉNÉRATION")
    print("=" * 70)
    
    generation_results = evaluate_generation_quality(questions, rag, top_k)
    
    print(f"\n⏱️ Temps de réponse moyen: {generation_results['avg_response_time']:.2f}s")
    print(f"📝 Longueur de réponse moyenne: {generation_results['avg_answer_length']} caractères")
    print(f"📚 Sources utilisées en moyenne: {generation_results['avg_sources_used']:.1f}")
    
    # Combined Results
    print("\n" + "=" * 70)
    print("📊 RÉSUMÉ GLOBAL")
    print("=" * 70)
    
    evaluation_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "top_k": top_k,
            "model": rag.model_name,
            "total_questions": len(questions)
        },
        "retrieval": {
            "accuracy": retrieval_results['accuracy'],
            "mrr": retrieval_results['mrr'],
            "avg_distance": retrieval_results['avg_top_distance']
        },
        "generation": {
            "avg_response_time": generation_results['avg_response_time'],
            "avg_answer_length": generation_results['avg_answer_length'],
            "avg_sources": generation_results['avg_sources_used']
        },
        "scores": {
            "retrieval_score": retrieval_results['accuracy'] * 100,
            "speed_score": max(0, 100 - generation_results['avg_response_time'] * 10),
            "overall_score": (retrieval_results['accuracy'] * 100 + max(0, 100 - generation_results['avg_response_time'] * 10)) / 2
        }
    }
    
    print(f"\n🎯 Score de Retrieval: {evaluation_summary['scores']['retrieval_score']:.1f}/100")
    print(f"⚡ Score de Rapidité: {evaluation_summary['scores']['speed_score']:.1f}/100")
    print(f"🏆 Score Global: {evaluation_summary['scores']['overall_score']:.1f}/100")
    
    # Save results
    print(f"\n💾 Sauvegarde des résultats...")
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(evaluation_summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    print(f"   Résultats sauvegardés: {RESULTS_PATH}")
    
    return evaluation_summary


def print_detailed_report(results: Dict):
    """Affiche un rapport détaillé."""
    
    print("\n" + "=" * 70)
    print("📋 RAPPORT DÉTAILLÉ")
    print("=" * 70)
    
    print(f"""
Configuration:
  • Top-K: {results['config']['top_k']}
  • Modèle: {results['config']['model']}
  • Questions: {results['config']['total_questions']}

Retrieval:
  • Accuracy: {results['retrieval']['accuracy']:.2%} ✅
  • MRR: {results['retrieval']['mrr']:.4f}
  • Distance moyenne: {results['retrieval']['avg_distance']:.4f}

Génération:
  • Temps moyen: {results['generation']['avg_response_time']:.2f}s
  • Longueur moyenne: {results['generation']['avg_answer_length']} caractères
  • Sources par réponse: {results['generation']['avg_sources']:.1f}

Scores finaux:
  • Retrieval: {results['scores']['retrieval_score']:.1f}/100
  • Rapidité: {results['scores']['speed_score']:.1f}/100
  • Global: {results['scores']['overall_score']:.1f}/100

Interprétation:
""")
    
    overall = results['scores']['overall_score']
    if overall >= 90:
        print("  🏆 EXCELLENT - Système production-ready")
    elif overall >= 75:
        print("  ✅ TRÈS BON - Quelques optimisations possibles")
    elif overall >= 60:
        print("  ⚠️ ACCEPTABLE - Nécessite des améliorations")
    else:
        print("  ❌ INSUFFISANT - Révision majeure nécessaire")


if __name__ == "__main__":
    results = evaluate_full_system(top_k=5)
    print_detailed_report(results)
    
    print("\n" + "=" * 70)
    print("✅ Évaluation terminée!")
    print("=" * 70)
