
"""
ResearchMate-AI
Evaluation du retrieval avec les metriques Information Retrieval.

Metriques :
- Precision@K
- Recall@K
- F1@K
- NDCG@K
- MAP
- MRR

Evaluation au niveau document (PDF), pas au niveau chunk.
Les doublons d'un meme PDF sont supprimes en conservant leur ordre.
"""

import json
import math
import sys
import time
from pathlib import Path
from typing import List, Dict, Set

# Ajouter la racine du projet au Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.generation.rag_generator import RAGGenerator


# Chemins des fichiers
GOLDEN_DATASET_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "golden_dataset.json"
)

RESULTS_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "evaluation_results_advanced.json"
)


def load_golden_dataset() -> List[Dict]:
    """Charge les questions du golden dataset."""

    if not GOLDEN_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Golden dataset introuvable : {GOLDEN_DATASET_PATH}"
        )

    data = json.loads(
        GOLDEN_DATASET_PATH.read_text(encoding="utf-8")
    )

    questions = data.get("questions", [])

    if not questions:
        raise ValueError("Le golden dataset ne contient aucune question.")

    return questions


def remove_duplicate_sources(retrieved: List[str]) -> List[str]:
    """
    Supprime les doublons de PDF tout en conservant leur ordre.

    Exemple :
    [A.pdf, A.pdf, B.pdf, A.pdf, C.pdf]
    devient :
    [A.pdf, B.pdf, C.pdf]
    """

    unique_sources = []
    seen = set()

    for source in retrieved:
        if source not in seen:
            unique_sources.append(source)
            seen.add(source)

    return unique_sources


def calculate_precision_at_k(
    retrieved: List[str],
    relevant: Set[str],
    k: int
) -> float:
    """Precision@K = documents pertinents dans top-K / K."""

    if k <= 0:
        raise ValueError("K doit être supérieur à zéro.")

    top_k = retrieved[:k]

    relevant_count = sum(
        1 for doc in top_k if doc in relevant
    )

    return relevant_count / k


def calculate_recall_at_k(
    retrieved: List[str],
    relevant: Set[str],
    k: int
) -> float:
    """Recall@K = documents pertinents trouvés / documents pertinents."""

    if k <= 0:
        raise ValueError("K doit être supérieur à zéro.")

    if not relevant:
        return 0.0

    top_k = retrieved[:k]

    relevant_count = sum(
        1 for doc in top_k if doc in relevant
    )

    return relevant_count / len(relevant)


def calculate_f1_score(
    precision: float,
    recall: float
) -> float:
    """Calcule le F1-Score."""

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
    ) / (precision + recall)


def calculate_ndcg_at_k(
    retrieved: List[str],
    relevant: Set[str],
    k: int
) -> float:
    """
    Calcule le NDCG@K avec une pertinence binaire.

    Un document pertinent possède un gain de 1.
    Un document non pertinent possède un gain de 0.
    """

    if k <= 0:
        raise ValueError("K doit être supérieur à zéro.")

    if not relevant:
        return 0.0

    dcg = 0.0

    for i, doc in enumerate(retrieved[:k]):
        if doc in relevant:
            dcg += 1.0 / math.log2(i + 2)

    # Score idéal : tous les documents pertinents en premier
    ideal_relevant_count = min(len(relevant), k)

    idcg = sum(
        1.0 / math.log2(i + 2)
        for i in range(ideal_relevant_count)
    )

    return dcg / idcg if idcg > 0 else 0.0


def calculate_map(
    retrieved: List[str],
    relevant: Set[str]
) -> float:
    """
    Calcule l'Average Precision pour une question.

    MAP sera la moyenne des Average Precision
    calculées sur toutes les questions.
    """

    if not relevant:
        return 0.0

    relevant_found = 0
    precision_sum = 0.0

    for i, doc in enumerate(retrieved):

        if doc in relevant:
            relevant_found += 1

            precision_at_i = relevant_found / (i + 1)

            precision_sum += precision_at_i

    return precision_sum / len(relevant)


def calculate_reciprocal_rank(
    retrieved: List[str],
    relevant: Set[str]
) -> float:
    """Calcule le Reciprocal Rank de la première bonne réponse."""

    for i, doc in enumerate(retrieved):

        if doc in relevant:
            return 1.0 / (i + 1)

    return 0.0


def evaluate_retrieval_with_ir_metrics(
    questions: List[Dict],
    rag: RAGGenerator,
    k_values: List[int] = None
) -> Dict:
    """
    Évalue le retrieval avec les métriques IR.

    L'évaluation est effectuée au niveau des documents PDF.
    """

    if not questions:
        raise ValueError("Aucune question à évaluer.")

    if k_values is None:
        k_values = [1, 3, 5, 10]

    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError("Les valeurs de K doivent être positives.")

    if len(k_values) != len(set(k_values)):
        raise ValueError("Les valeurs de K ne doivent pas être dupliquées.")

    max_k = max(k_values)

    all_results = []

    print(f"\nNombre de questions : {len(questions)}")
    print(f"Valeurs de K : {k_values}")

    for index, q in enumerate(questions, start=1):

        question = q["question"]
        expected_source = q["expected_source"]

        print(
            f"\nQuestion {index}/{len(questions)} : {q['id']}"
        )

        # Un seul PDF pertinent pour chaque question
        relevant_docs = (
            {expected_source}
            if expected_source and expected_source != "none"
            else set()
        )

        # Récupérer les chunks
        retrieved_chunks = rag.retriever.retrieve(
            question,
            top_k=max_k
        )

        # Extraire les noms des PDF
        retrieved_sources = [
            chunk["metadata"]["source"]
            for chunk in retrieved_chunks
        ]

        # Supprimer les PDF en double
        retrieved_sources = remove_duplicate_sources(
            retrieved_sources
        )

        print(f"Documents uniques récupérés : {len(retrieved_sources)}")

        # Calculer les métriques pour chaque K
        metrics_per_k = {}

        for k in k_values:

            precision = calculate_precision_at_k(
                retrieved_sources,
                relevant_docs,
                k
            )

            recall = calculate_recall_at_k(
                retrieved_sources,
                relevant_docs,
                k
            )

            f1 = calculate_f1_score(
                precision,
                recall
            )

            ndcg = calculate_ndcg_at_k(
                retrieved_sources,
                relevant_docs,
                k
            )

            metrics_per_k[f"k={k}"] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "ndcg": ndcg
            }

        # MAP et MRR
        map_score = calculate_map(
            retrieved_sources,
            relevant_docs
        )

        reciprocal_rank = calculate_reciprocal_rank(
            retrieved_sources,
            relevant_docs
        )

        # Rang du premier document pertinent
        rank = None

        for i, doc in enumerate(retrieved_sources):

            if doc in relevant_docs:
                rank = i + 1
                break

        all_results.append({
            "question_id": q["id"],
            "question": question,
            "expected_source": expected_source,
            "retrieved_sources": retrieved_sources,
            "metrics_per_k": metrics_per_k,
            "map": map_score,
            "reciprocal_rank": reciprocal_rank,
            "rank": rank
        })

    # Agrégation des métriques
    total_questions = len(all_results)

    aggregated = {
        "per_k": {},
        "map": sum(
            r["map"] for r in all_results
        ) / total_questions,
        "mrr": sum(
            r["reciprocal_rank"] for r in all_results
        ) / total_questions
    }

    for k in k_values:

        key = f"k={k}"

        aggregated["per_k"][key] = {
            metric: sum(
                r["metrics_per_k"][key][metric]
                for r in all_results
            ) / total_questions

            for metric in [
                "precision",
                "recall",
                "f1",
                "ndcg"
            ]
        }

    return {
        "aggregated": aggregated,
        "per_question": all_results,
        "total_questions": total_questions
    }


def print_ir_metrics_report(results: Dict):
    """Affiche le rapport des métriques IR."""

    print("\n" + "=" * 75)
    print("METRIQUES DE RETRIEVAL - INFORMATION RETRIEVAL")
    print("=" * 75)

    agg = results["aggregated"]

    print(f"\nNombre de questions : {results['total_questions']}")

    print(f"\nMAP : {agg['map']:.4f}")
    print(f"MRR : {agg['mrr']:.4f}")

    print("\n" + "-" * 75)
    print("METRIQUES PAR K")
    print("-" * 75)

    print(
        f"{'K':<8} {'Precision':<15} {'Recall':<15} "
        f"{'F1-Score':<15} {'NDCG':<15}"
    )

    print("-" * 75)

    for k_str, metrics in agg["per_k"].items():

        k_value = k_str.split("=")[1]

        print(
            f"{k_value:<8} "
            f"{metrics['precision']:<15.2%} "
            f"{metrics['recall']:<15.2%} "
            f"{metrics['f1']:<15.2%} "
            f"{metrics['ndcg']:<15.4f}"
        )

    print("\n" + "=" * 75)
    print("INTERPRETATION DES METRIQUES")
    print("=" * 75)

    print("""
Precision@K : Proportion de documents pertinents dans les K premiers.
Recall@K    : Proportion des documents pertinents retrouvés.
F1-Score    : Moyenne harmonique entre Precision et Recall.
NDCG@K      : Qualité du classement des documents pertinents.
MAP         : Moyenne des Average Precision sur les questions.
MRR         : Moyenne du rang réciproque du premier document pertinent.

Une valeur proche de 1 indique une meilleure performance.
""")

    # Focus sur K=5 uniquement si cette valeur existe
    if "k=5" in agg["per_k"]:

        metrics = agg["per_k"]["k=5"]

        print("-" * 75)
        print("ANALYSE POUR K=5")
        print("-" * 75)

        print(f"Precision@5 : {metrics['precision']:.2%}")
        print(f"Recall@5    : {metrics['recall']:.2%}")
        print(f"F1@5        : {metrics['f1']:.2%}")
        print(f"NDCG@5      : {metrics['ndcg']:.4f}")

    print("\n" + "=" * 75)


def main():
    """Point d'entrée principal."""

    print("=" * 75)
    print("RESEARCHMATE-AI - EVALUATION AVANCEE DU RETRIEVAL")
    print("=" * 75)

    # 1. Charger le dataset
    print("\nChargement du golden dataset...")

    questions = load_golden_dataset()

    print(f"{len(questions)} questions chargees.")

    # 2. Initialiser le RAG
    print("\nInitialisation du systeme RAG...")

    rag = RAGGenerator()

    # 3. Lancer l'évaluation
    print("\nCalcul des metriques IR...")

    k_values = [1, 3, 5, 10]

    results = evaluate_retrieval_with_ir_metrics(
        questions,
        rag,
        k_values
    )

    # 4. Afficher le rapport
    print_ir_metrics_report(results)

    # 5. Sauvegarder les résultats
    print("\nSauvegarde des resultats...")

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    save_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "k_values": k_values,
            "total_questions": len(questions),
            "evaluation_level": "document",
            "duplicate_sources_removed": True
        },
        "results": results
    }

    RESULTS_PATH.write_text(
        json.dumps(
            save_data,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(f"Resultats sauvegardes dans : {RESULTS_PATH}")

    print("\nEvaluation IR terminee avec succes !")


if __name__ == "__main__":
    main()

