"""
Système d'évaluation complet avec métriques IR standards
Inclut: Recall@K, Precision@K, F1, NDCG, MAP
"""

import json
import time
from pathlib import Path
from typing import List, Dict, Set
import sys
import math

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.generation.rag_generator import RAGGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "golden_dataset.json"
RESULTS_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation_results_advanced.json"


def load_golden_dataset() -> List[Dict]:
    """Charge le golden dataset."""
    data = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    return data["questions"]


def calculate_precision_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """
    Precision@K = Nombre de documents pertinents dans top-K / K
    """
    top_k = retrieved[:k]
    relevant_in_top_k = sum(1 for doc in top_k if doc in relevant)
    return relevant_in_top_k / k if k > 0 else 0.0


def calculate_recall_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """
    Recall@K = Nombre de documents pertinents dans top-K / Nombre total de documents pertinents
    """
    top_k = retrieved[:k]
    relevant_in_top_k = sum(1 for doc in top_k if doc in relevant)
    return relevant_in_top_k / len(relevant) if len(relevant) > 0 else 0.0


def calculate_f1_score(precision: float, recall: float) -> float:
    """
    F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
    """
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def calculate_ndcg_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """
    NDCG@K (Normalized Discounted Cumulative Gain)
    Prend en compte la position des documents pertinents
    """
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k]):
        if doc in relevant:
            # Gain = 1 si pertinent, 0 sinon
            # Position = i+1 (1-indexed)
            dcg += 1.0 / math.log2(i + 2)  # +2 car log2(1) = 0
    
    # IDCG (Ideal DCG) : tous les docs pertinents en tête
    num_relevant = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(num_relevant))
    
    return dcg / idcg if idcg > 0 else 0.0


def calculate_map(retrieved: List[str], relevant: Set[str]) -> float:
    """
    MAP (Mean Average Precision)
    Moyenne des précisions à chaque position pertinente
    """
    if not relevant:
        return 0.0
    
    precisions = []
    num_relevant_found = 0
    
    for i, doc in enumerate(retrieved):
        if doc in relevant:
            num_relevant_found += 1
            precision_at_i = num_relevant_found / (i + 1)
            precisions.append(precision_at_i)
    
    return sum(precisions) / len(relevant) if precisions else 0.0


def evaluate_retrieval_with_ir_metrics(
    questions: List[Dict], 
    rag: RAGGenerator, 
    k_values: List[int] = [1, 3, 5, 10]
) -> Dict:
    """
    Évaluation complète du retrieval avec métriques IR standards.
    """
    
    all_results = []
    
    for q in questions:
        question = q["question"]
        expected_source = q["expected_source"]
        
        # Dans notre cas, chaque question a 1 seul document pertinent
        relevant_docs = {expected_source}
        
        # Retrieve top-10 (max K)
        max_k = max(k_values)
        retrieved = rag.retriever.retrieve(question, top_k=max_k)
        retrieved_sources = [r["metadata"]["source"] for r in retrieved]
        
        # Calculate metrics for each K
        metrics_per_k = {}
        for k in k_values:
            precision_k = calculate_precision_at_k(retrieved_sources, relevant_docs, k)
            recall_k = calculate_recall_at_k(retrieved_sources, relevant_docs, k)
            f1_k = calculate_f1_score(precision_k, recall_k)
            ndcg_k = calculate_ndcg_at_k(retrieved_sources, relevant_docs, k)
            
            metrics_per_k[f"k={k}"] = {
                "precision": precision_k,
                "recall": recall_k,
                "f1": f1_k,
                "ndcg": ndcg_k
            }
        
        # MAP (over all retrieved)
        map_score = calculate_map(retrieved_sources, relevant_docs)
        
        # MRR
        rank = None
        for i, doc in enumerate(retrieved_sources):
            if doc in relevant_docs:
                rank = i + 1
                break
        reciprocal_rank = 1.0 / rank if rank else 0.0
        
        all_results.append({
            "question_id": q["id"],
            "question": question,
            "metrics_per_k": metrics_per_k,
            "map": map_score,
            "reciprocal_rank": reciprocal_rank,
            "rank": rank
        })
    
    # Aggregate metrics
    aggregated = {
        "per_k": {},
        "map": sum(r["map"] for r in all_results) / len(all_results),
        "mrr": sum(r["reciprocal_rank"] for r in all_results) / len(all_results)
    }
    
    for k in k_values:
        key = f"k={k}"
        aggregated["per_k"][key] = {
            "precision": sum(r["metrics_per_k"][key]["precision"] for r in all_results) / len(all_results),
            "recall": sum(r["metrics_per_k"][key]["recall"] for r in all_results) / len(all_results),
            "f1": sum(r["metrics_per_k"][key]["f1"] for r in all_results) / len(all_results),
            "ndcg": sum(r["metrics_per_k"][key]["ndcg"] for r in all_results) / len(all_results)
        }
    
    return {
        "aggregated": aggregated,
        "per_question": all_results,
        "total_questions": len(all_results)
    }


def print_ir_metrics_report(results: Dict):
    """Affiche un rapport formaté des métriques IR."""
    
    print("\n" + "=" * 70)
    print("📊 MÉTRIQUES DE RETRIEVAL (Information Retrieval)")
    print("=" * 70)
    
    agg = results["aggregated"]
    
    print(f"\n🎯 Mean Average Precision (MAP): {agg['map']:.4f}")
    print(f"📈 Mean Reciprocal Rank (MRR): {agg['mrr']:.4f}")
    
    print("\n" + "-" * 70)
    print("Métriques par K:")
    print("-" * 70)
    
    # Table header
    print(f"\n{'K':<8} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'NDCG':<12}")
    print("-" * 70)
    
    # Table rows
    for k_str, metrics in agg["per_k"].items():
        k_val = k_str.split("=")[1]
        print(
            f"{k_val:<8} "
            f"{metrics['precision']:>6.2%}        "
            f"{metrics['recall']:>6.2%}        "
            f"{metrics['f1']:>6.2%}        "
            f"{metrics['ndcg']:>6.4f}"
        )
    
    print("\n" + "=" * 70)
    print("📖 INTERPRÉTATION DES MÉTRIQUES")
    print("=" * 70)
    
    print("""
• Precision@K : Proportion de documents pertinents parmi les K premiers
  → Plus élevé = moins de "faux positifs"
  
• Recall@K : Proportion de documents pertinents trouvés dans les K premiers
  → Plus élevé = moins de "faux négatifs"
  
• F1-Score : Moyenne harmonique de Precision et Recall
  → Équilibre entre les deux métriques
  
• NDCG@K : Prend en compte la position des documents pertinents
  → 1.0 = documents pertinents parfaitement classés en tête
  
• MAP : Moyenne des précisions à chaque position pertinente
  → Synthèse globale de la qualité du ranking
  
• MRR : Moyenne de 1/rang du premier document pertinent
  → 1.0 = document pertinent toujours en position 1
""")
    
    # Analyse des résultats
    print("=" * 70)
    print("🎓 ANALYSE DES RÉSULTATS")
    print("=" * 70)
    
    recall_5 = agg["per_k"]["k=5"]["recall"]
    precision_5 = agg["per_k"]["k=5"]["precision"]
    f1_5 = agg["per_k"]["k=5"]["f1"]
    ndcg_5 = agg["per_k"]["k=5"]["ndcg"]
    
    print(f"\nFocus sur K=5 (configuration par défaut):")
    print(f"  • Recall@5:    {recall_5:.2%} {'✅ Excellent' if recall_5 >= 0.95 else '⚠️ À améliorer'}")
    print(f"  • Precision@5: {precision_5:.2%} {'✅ Très bon' if precision_5 >= 0.20 else '⚠️ Peut mieux faire'}")
    print(f"  • F1@5:        {f1_5:.2%} {'✅ Équilibré' if f1_5 >= 0.30 else '⚠️ Déséquilibré'}")
    print(f"  • NDCG@5:      {ndcg_5:.4f} {'✅ Ranking optimal' if ndcg_5 >= 0.95 else '⚠️ Ranking sous-optimal'}")
    
    overall_quality = (recall_5 + ndcg_5 + agg['mrr']) / 3
    
    print(f"\n🏆 Score de Qualité du Retrieval: {overall_quality:.2%}")
    
    if overall_quality >= 0.95:
        print("   → 🌟 EXCELLENT - Retrieval de classe mondiale")
    elif overall_quality >= 0.85:
        print("   → ✅ TRÈS BON - Performance professionnelle")
    elif overall_quality >= 0.70:
        print("   → ⚠️ BON - Quelques optimisations recommandées")
    else:
        print("   → ❌ INSUFFISANT - Révision nécessaire")


def main():
    print("=" * 70)
    print("ÉVALUATION AVANCÉE AVEC MÉTRIQUES IR")
    print("=" * 70)
    
    # Load
    print("\n📚 Chargement du golden dataset...")
    questions = load_golden_dataset()
    print(f"   {len(questions)} questions chargées")
    
    print("\n🤖 Initialisation du système RAG...")
    rag = RAGGenerator()
    
    # Evaluate with IR metrics
    print("\n🔍 Calcul des métriques IR (Recall, Precision, F1, NDCG, MAP)...")
    k_values = [1, 3, 5, 10]
    results = evaluate_retrieval_with_ir_metrics(questions, rag, k_values)
    
    # Print report
    print_ir_metrics_report(results)
    
    # Save
    print("\n💾 Sauvegarde des résultats détaillés...")
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    save_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "k_values": k_values,
            "total_questions": len(questions)
        },
        "results": results
    }
    
    RESULTS_PATH.write_text(
        json.dumps(save_data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    print(f"   Résultats sauvegardés: {RESULTS_PATH}")
    
    print("\n" + "=" * 70)
    print("✅ Évaluation avec métriques IR terminée!")
    print("=" * 70)


if __name__ == "__main__":
    main()

