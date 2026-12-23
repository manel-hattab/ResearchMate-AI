
"""
ResearchMate-AI
Evaluation finale des metriques Information Retrieval.

Metriques :
- Precision@K
- Recall@K
- F1@K
- NDCG@K
- MRR

Evaluation au niveau des documents PDF.
Les doublons sont supprimes avant le calcul.
"""

import json
import math
import sys
from pathlib import Path

# Ajouter la racine du projet au Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.generation.rag_generator import RAGGenerator


# Chemin du golden dataset
GOLDEN_DATASET_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "golden_dataset.json"
)


def load_golden_dataset():
    """Charger les questions du golden dataset."""

    if not GOLDEN_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {GOLDEN_DATASET_PATH}"
        )

    data = json.loads(
        GOLDEN_DATASET_PATH.read_text(encoding="utf-8")
    )

    questions = data.get("questions", [])

    if not questions:
        raise ValueError(
            "Le golden dataset ne contient aucune question."
        )

    return questions


def remove_duplicate_sources(sources):
    """Supprimer les PDF en double en conservant leur ordre."""

    unique_sources = []
    seen = set()

    for source in sources:
        if source not in seen:
            unique_sources.append(source)
            seen.add(source)

    return unique_sources


def calculate_metrics_at_k(
    retrieved_sources,
    expected_source,
    k
):
    """
    Calculer les metriques pour une question et une valeur K.

    Une seule source pertinente est attendue par question.
    """

    if k <= 0:
        raise ValueError("K doit etre superieur a zero.")

    top_k_sources = retrieved_sources[:k]

    # Verifier si le document attendu est present
    found = (
        expected_source in top_k_sources
        if expected_source and expected_source != "none"
        else False
    )

    # Precision@K
    precision = (1 / k) if found else 0.0

    # Recall@K : une seule source pertinente est attendue
    recall = 1.0 if found else 0.0

    # F1@K
    if precision + recall > 0:
        f1 = (
            2 * precision * recall
            / (precision + recall)
        )
    else:
        f1 = 0.0

    # NDCG@K avec un seul document pertinent
    if found:
        position = top_k_sources.index(expected_source) + 1
        ndcg = 1 / math.log2(position + 1)
    else:
        ndcg = 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ndcg": ndcg
    }


def evaluate_ir(
    questions,
    rag,
    k_values=None,
    retrieval_top_k=10
):
    """
    Evaluer le retrieval pour toutes les questions.

    Les resultats sont dedoublonnes au niveau PDF.
    """

    if not questions:
        raise ValueError("Aucune question a evaluer.")

    if k_values is None:
        k_values = [1, 2, 3]

    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError("Les valeurs de K doivent etre positives.")

    if len(set(k_values)) != len(k_values):
        raise ValueError("Les valeurs de K doivent etre uniques.")

    if retrieval_top_k <= 0:
        raise ValueError("retrieval_top_k doit etre positif.")

    all_metrics = {
        k: {
            "precision": [],
            "recall": [],
            "f1": [],
            "ndcg": [],
            "reciprocal_rank": []
        }
        for k in k_values
    }

    details = []

    for index, question_data in enumerate(
        questions,
        start=1
    ):

        question = question_data["question"]
        expected_source = question_data["expected_source"]

        print(
            f"\nQuestion {index}/{len(questions)} : "
            f"{question_data['id']}"
        )

        # Recuperer les chunks
        retrieved = rag.retriever.retrieve(
            question,
            top_k=retrieval_top_k
        )

        # Extraire les noms des PDF
        sources = [
            item["metadata"]["source"]
            for item in retrieved
        ]

        # Supprimer les doublons
        unique_sources = remove_duplicate_sources(sources)

        # Rang du document attendu
        rank = (
            unique_sources.index(expected_source) + 1
            if expected_source in unique_sources
            else None
        )

        details.append({
            "question_id": question_data["id"],
            "expected_source": expected_source,
            "retrieved_sources": unique_sources,
            "rank": rank
        })

        # Calcul des metriques pour chaque K
        for k in k_values:

            metrics = calculate_metrics_at_k(
                unique_sources,
                expected_source,
                k
            )

            all_metrics[k]["precision"].append(
                metrics["precision"]
            )

            all_metrics[k]["recall"].append(
                metrics["recall"]
            )

            all_metrics[k]["f1"].append(
                metrics["f1"]
            )

            all_metrics[k]["ndcg"].append(
                metrics["ndcg"]
            )

            # Reciprocal Rank
            reciprocal_rank = (
                1 / rank
                if rank is not None and rank <= k
                else 0.0
            )

            all_metrics[k]["reciprocal_rank"].append(
                reciprocal_rank
            )

    # Calcul des moyennes
    total_questions = len(questions)

    averages = {}

    for k in k_values:

        averages[k] = {}

        for metric_name, values in all_metrics[k].items():

            averages[k][metric_name] = (
                sum(values) / total_questions
            )

    return {
        "averages": averages,
        "details": details,
        "total_questions": total_questions
    }


def print_report(results):
    """Afficher le rapport final des metriques IR."""

    print("\n" + "=" * 85)
    print("EVALUATION IR : RESULTATS FINAUX")
    print("=" * 85)

    print(f"\nNombre de questions : {results['total_questions']}")

    print("\nMETRIQUES PAR VALEUR DE K")
    print("-" * 85)

    print(
        f"{'K':<8}"
        f"{'Precision@K':<17}"
        f"{'Recall@K':<17}"
        f"{'F1@K':<17}"
        f"{'NDCG@K':<17}"
        f"{'MRR@K':<17}"
    )

    print("-" * 85)

    for k, metrics in results["averages"].items():

        print(
            f"{k:<8}"
            f"{metrics['precision']:<17.4f}"
            f"{metrics['recall']:<17.4f}"
            f"{metrics['f1']:<17.4f}"
            f"{metrics['ndcg']:<17.4f}"
            f"{metrics['reciprocal_rank']:<17.4f}"
        )

    print("-" * 85)

    # Interpretation pour K=3
    if 3 in results["averages"]:

        metrics = results["averages"][3]

        print("\nINTERPRETATION POUR K=3")

        print(
            f"Precision@3 : {metrics['precision']:.2%}"
        )

        print(
            f"Recall@3 : {metrics['recall']:.2%}"
        )

        print(
            f"F1@3 : {metrics['f1']:.4f}"
        )

        print(
            f"NDCG@3 : {metrics['ndcg']:.4f}"
        )

        print(
            f"MRR@3 : {metrics['reciprocal_rank']:.4f}"
        )

    print("\n" + "=" * 85)


def main():
    """Point d'entree principal."""

    print("=" * 85)
    print("ResearchMate-AI | FINAL IR EVALUATION")
    print("=" * 85)

    # Charger le dataset
    questions = load_golden_dataset()

    print(
        f"\n{len(questions)} questions chargees."
    )

    # Initialiser le systeme RAG
    print("\nInitialisation du RAG...")

    rag = RAGGenerator()

    # Lancer l'evaluation
    results = evaluate_ir(
        questions=questions,
        rag=rag,
        k_values=[1, 2, 3],
        retrieval_top_k=10
    )

    # Afficher le rapport
    print_report(results)

    print("\nEvaluation terminee avec succes.")


if __name__ == "__main__":
    main()
