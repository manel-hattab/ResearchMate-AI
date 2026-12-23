
"""
ResearchMate-AI
Test de retrieval sur le golden dataset.

Metriques :
- Accuracy / Hit Rate
- Mean Reciprocal Rank (MRR)

Evaluation au niveau des documents PDF.
Les doublons sont supprimes avant le calcul.
"""

import json
import sys
from pathlib import Path
from typing import List, Dict

# Ajouter la racine du projet au Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.generation.rag_generator import RAGGenerator


# Chemin du golden dataset
GOLDEN_DATASET_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "golden_dataset.json"
)


def load_golden_dataset() -> List[Dict]:
    """Charger les questions du golden dataset."""

    if not GOLDEN_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {GOLDEN_DATASET_PATH}"
        )

    with open(
        GOLDEN_DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    questions = data.get("questions", [])

    if not questions:
        raise ValueError(
            "Le golden dataset ne contient aucune question."
        )

    return questions


def remove_duplicate_sources(sources: List[str]) -> List[str]:
    """Supprimer les doublons en conservant l'ordre."""

    unique_sources = []
    seen = set()

    for source in sources:
        if source not in seen:
            unique_sources.append(source)
            seen.add(source)

    return unique_sources


def calculate_metrics(results: List[Dict]) -> Dict:
    """
    Calculer Accuracy et MRR a partir des resultats.

    Le rang correspond a la position du PDF attendu
    dans la liste des sources uniques.
    """

    total = len(results)

    if total == 0:
        return {
            "accuracy": 0.0,
            "mrr": 0.0,
            "total_questions": 0,
            "correct_retrievals": 0
        }

    correct_retrievals = sum(
        1 for result in results
        if result["correct"]
    )

    accuracy = correct_retrievals / total

    reciprocal_ranks = []

    for result in results:

        rank = result["rank"]

        if rank is not None and rank > 0:
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0.0)

    mrr = sum(reciprocal_ranks) / total

    return {
        "accuracy": accuracy,
        "mrr": mrr,
        "total_questions": total,
        "correct_retrievals": correct_retrievals
    }


def evaluate_retrieval(
    questions: List[Dict],
    rag: RAGGenerator,
    top_k: int = 5
) -> Dict:
    """Tester le retrieval pour toutes les questions."""

    if not questions:
        raise ValueError("Aucune question a evaluer.")

    if top_k <= 0:
        raise ValueError("top_k doit etre superieur a zero.")

    results = []

    for index, question_data in enumerate(
        questions,
        start=1
    ):

        question = question_data["question"]
        expected_source = question_data.get("expected_source")

        print(
            f"\nQuestion {index}/{len(questions)} : "
            f"{question_data.get('id', index)}"
        )

        print(f"Question : {question}")

        # Recuperer les chunks pertinents
        retrieved = rag.retriever.retrieve(
            question,
            top_k=top_k
        )

        # Extraire les noms des PDF
        retrieved_sources = [
            item["metadata"]["source"]
            for item in retrieved
        ]

        # Supprimer les doublons
        unique_sources = remove_duplicate_sources(
            retrieved_sources
        )

        # Verifier si le document attendu a ete retrouve
        correct = (
            expected_source in unique_sources
            if expected_source and expected_source != "none"
            else False
        )

        # Calculer le rang du document attendu
        rank = (
            unique_sources.index(expected_source) + 1
            if correct
            else None
        )

        result = {
            "question_id": question_data.get("id", index),
            "question": question,
            "expected_source": expected_source,
            "retrieved_sources": unique_sources,
            "correct": correct,
            "rank": rank
        }

        results.append(result)

        # Afficher les sources sans supposer qu'elles existent
        if unique_sources:
            print("Sources retrouvees :")

            for position, source in enumerate(
                unique_sources,
                start=1
            ):
                print(f"  {position}. {source}")
        else:
            print("Aucune source retrouvee.")

        if correct:
            print(f"Resultat : CORRECT (rang {rank})")
        else:
            print("Resultat : INCORRECT")

    # Calcul des metriques globales
    metrics = calculate_metrics(results)

    return {
        "metrics": metrics,
        "details": results
    }


def print_report(results: Dict):
    """Afficher le rapport final."""

    metrics = results["metrics"]

    print("\n" + "=" * 70)
    print("RAPPORT FINAL - RETRIEVAL")
    print("=" * 70)

    print(
        f"Nombre de questions : "
        f"{metrics['total_questions']}"
    )

    print(
        f"Retrievals corrects : "
        f"{metrics['correct_retrievals']}"
    )

    print(
        f"Accuracy / Hit Rate : "
        f"{metrics['accuracy']:.2%}"
    )

    print(
        f"Mean Reciprocal Rank (MRR) : "
        f"{metrics['mrr']:.4f}"
    )

    print("=" * 70)


def main():
    """Point d'entree principal."""

    print("=" * 70)
    print("ResearchMate-AI | RETRIEVAL TEST")
    print("=" * 70)

    # Charger le dataset
    questions = load_golden_dataset()

    print(f"\n{len(questions)} questions chargees.")

    # Initialiser le RAG
    print("\nInitialisation du systeme RAG...")

    rag = RAGGenerator()

    # Lancer les tests
    results = evaluate_retrieval(
        questions=questions,
        rag=rag,
        top_k=5
    )

    # Afficher les resultats
    print_report(results)


if __name__ == "__main__":
    main()
