
"""
ResearchMate-AI
Evaluation complete du systeme RAG.

Deux parties :
1. Evaluation du retrieval
2. Evaluation de la generation

Les resultats sont presentes separement.
Aucun score global arbitraire n'est calcule.
"""

import json
import sys
import time
from pathlib import Path
from typing import List, Dict

# Ajouter la racine du projet au Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.generation.rag_generator import RAGGenerator


# Chemins des fichiers
GOLDEN_DATASET_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "golden_dataset.json"
)

RESULTS_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "evaluation_results.json"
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
        raise ValueError(
            "Le golden dataset ne contient aucune question."
        )

    return questions


def remove_duplicate_sources(retrieved: List[str]) -> List[str]:
    """Supprime les doublons de PDF en conservant leur ordre."""

    unique_sources = []
    seen = set()

    for source in retrieved:
        if source not in seen:
            unique_sources.append(source)
            seen.add(source)

    return unique_sources


def evaluate_retrieval_quality(
    questions: List[Dict],
    rag: RAGGenerator,
    top_k: int = 5
) -> Dict:
    """
    Evalue la qualite du retrieval.

    Metriques :
    - Accuracy / Hit Rate : bon document present dans le top-K.
    - MRR : position du premier document pertinent.
    - Average Top Distance : distance moyenne du premier resultat.
    """

    if not questions:
        raise ValueError("Aucune question a evaluer.")

    if top_k <= 0:
        raise ValueError("top_k doit etre superieur a zero.")

    results = []

    for index, q in enumerate(questions, start=1):

        question = q["question"]
        expected_source = q["expected_source"]

        print(
            f"\nRetrieval {index}/{len(questions)} : {q['id']}"
        )

        # Recuperer les chunks
        retrieved = rag.retriever.retrieve(
            question,
            top_k=top_k
        )

        # Extraire les sources et supprimer les doublons
        retrieved_sources = [
            r["metadata"]["source"]
            for r in retrieved
        ]

        retrieved_sources = remove_duplicate_sources(
            retrieved_sources
        )

        # Identifier si le bon document est present
        correct = expected_source in retrieved_sources

        # Trouver le rang du bon document
        rank = (
            retrieved_sources.index(expected_source) + 1
            if correct
            else None
        )

        # Recuperer la distance du premier chunk
        top_distance = (
            retrieved[0]["distance"]
            if retrieved
            else None
        )

        results.append({
            "question_id": q["id"],
            "question": question,
            "expected_source": expected_source,
            "retrieved_sources": retrieved_sources,
            "correct": correct,
            "rank": rank,
            "top_distance": top_distance
        })

    # Calcul des metriques
    total = len(results)

    correct_count = sum(
        1 for r in results if r["correct"]
    )

    accuracy = correct_count / total

    mrr = sum(
        1 / r["rank"]
        for r in results
        if r["rank"] is not None
    ) / total

    # Ne pas ignorer les distances egales a zero
    valid_distances = [
        r["top_distance"]
        for r in results
        if r["top_distance"] is not None
    ]

    avg_distance = (
        sum(valid_distances) / len(valid_distances)
        if valid_distances
        else None
    )

    return {
        "accuracy": accuracy,
        "mrr": mrr,
        "avg_top_distance": avg_distance,
        "total_questions": total,
        "correct_retrievals": correct_count,
        "details": results
    }


def evaluate_generation_quality(
    questions: List[Dict],
    rag: RAGGenerator,
    top_k: int = 5
) -> Dict:
    """
    Evalue les performances de generation.

    Mesures :
    - Temps de reponse
    - Longueur des reponses
    - Nombre de sources utilisees

    Ces mesures ne constituent pas une evaluation
    automatique de la factualite des reponses.
    """

    if not questions:
        raise ValueError("Aucune question a evaluer.")

    if top_k <= 0:
        raise ValueError("top_k doit etre superieur a zero.")

    results = []

    for index, q in enumerate(questions, start=1):

        question = q["question"]

        print(
            f"\nGeneration {index}/{len(questions)} : {q['id']}"
        )

        # Mesurer le temps de generation
        start_time = time.perf_counter()

        result = rag.generate(
            question,
            top_k=top_k,
            return_sources=True
        )

        end_time = time.perf_counter()

        response_time = end_time - start_time

        answer = result.get("answer") or ""

        answer_length = len(answer)

        num_sources = result.get("num_sources", 0)

        results.append({
            "question_id": q["id"],
            "question": question,
            "response_time": response_time,
            "answer_length": answer_length,
            "num_sources": num_sources
        })

    # Calcul des moyennes
    total = len(results)

    avg_response_time = sum(
        r["response_time"] for r in results
    ) / total

    avg_answer_length = sum(
        r["answer_length"] for r in results
    ) / total

    avg_sources = sum(
        r["num_sources"] for r in results
    ) / total

    return {
        "avg_response_time": avg_response_time,
        "avg_answer_length": avg_answer_length,
        "avg_sources_used": avg_sources,
        "total_questions": total,
        "details": results
    }


def evaluate_full_system(top_k: int = 5) -> Dict:
    """Lance l'evaluation complete du systeme RAG."""

    print("=" * 70)
    print("EVALUATION COMPLETE DU SYSTEME RAG")
    print("=" * 70)

    if top_k <= 0:
        raise ValueError("top_k doit etre superieur a zero.")

    # 1. Charger le dataset
    print("\nChargement du golden dataset...")

    questions = load_golden_dataset()

    print(f"{len(questions)} questions chargees.")

    # 2. Initialiser le systeme RAG
    print("\nInitialisation du systeme RAG...")

    rag = RAGGenerator()

    # 3. Evaluation du retrieval
    print("\n" + "=" * 70)
    print("1. EVALUATION DU RETRIEVAL")
    print("=" * 70)

    retrieval_results = evaluate_retrieval_quality(
        questions,
        rag,
        top_k
    )

    distance = retrieval_results["avg_top_distance"]

    print(
        f"\nAccuracy / Hit Rate : "
        f"{retrieval_results['accuracy']:.2%}"
    )

    print(
        f"MRR : {retrieval_results['mrr']:.4f}"
    )

    if distance is not None:
        print(
            f"Distance moyenne du premier resultat : {distance:.4f}"
        )
    else:
        print("Distance moyenne : aucune distance disponible.")

    print(
        f"Retrievals corrects : "
        f"{retrieval_results['correct_retrievals']}/"
        f"{retrieval_results['total_questions']}"
    )

    # 4. Evaluation de la generation
    print("\n" + "=" * 70)
    print("2. EVALUATION DE LA GENERATION")
    print("=" * 70)

    generation_results = evaluate_generation_quality(
        questions,
        rag,
        top_k
    )

    print(
        f"\nTemps de reponse moyen : "
        f"{generation_results['avg_response_time']:.2f} s"
    )

    print(
        f"Longueur moyenne des reponses : "
        f"{generation_results['avg_answer_length']:.1f} caracteres"
    )

    print(
        f"Sources utilisees en moyenne : "
        f"{generation_results['avg_sources_used']:.1f}"
    )

    # 5. Construire le rapport final
    evaluation_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),

        "config": {
            "top_k": top_k,
            "model": rag.model_name,
            "total_questions": len(questions)
        },

        "retrieval": {
            "accuracy": retrieval_results["accuracy"],
            "mrr": retrieval_results["mrr"],
            "avg_distance": retrieval_results["avg_top_distance"],
            "correct_retrievals": retrieval_results["correct_retrievals"],
            "total_questions": retrieval_results["total_questions"],
            "details": retrieval_results["details"]
        },

        "generation": {
            "avg_response_time": generation_results["avg_response_time"],
            "avg_answer_length": generation_results["avg_answer_length"],
            "avg_sources": generation_results["avg_sources_used"],
            "total_questions": generation_results["total_questions"],
            "details": generation_results["details"]
        }
    }

    # 6. Sauvegarder les resultats
    print("\n" + "=" * 70)
    print("SAUVEGARDE DES RESULTATS")
    print("=" * 70)

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_PATH.write_text(
        json.dumps(
            evaluation_summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(f"Resultats sauvegardes : {RESULTS_PATH}")

    return evaluation_summary


def print_detailed_report(results: Dict):
    """Affiche le rapport detaille de l'evaluation."""

    print("\n" + "=" * 70)
    print("RAPPORT DETAILLE")
    print("=" * 70)

    config = results["config"]
    retrieval = results["retrieval"]
    generation = results["generation"]

    print("\nCONFIGURATION")
    print(f"Top-K : {config['top_k']}")
    print(f"Modele : {config['model']}")
    print(f"Questions : {config['total_questions']}")

    print("\nRETRIEVAL")
    print(f"Accuracy / Hit Rate : {retrieval['accuracy']:.2%}")
    print(f"MRR : {retrieval['mrr']:.4f}")

    if retrieval["avg_distance"] is not None:
        print(
            f"Distance moyenne : {retrieval['avg_distance']:.4f}"
        )

    print(
        f"Retrievals corrects : "
        f"{retrieval['correct_retrievals']}/"
        f"{retrieval['total_questions']}"
    )

    print("\nGENERATION")
    print(
        f"Temps moyen : "
        f"{generation['avg_response_time']:.2f} s"
    )

    print(
        f"Longueur moyenne : "
        f"{generation['avg_answer_length']:.1f} caracteres"
    )

    print(
        f"Sources moyennes : "
        f"{generation['avg_sources']:.1f}"
    )

    print("\nRemarque :")
    print(
        "Les performances de retrieval et de generation "
        "sont presentees separement."
    )

    print(
        "La factualite des reponses necessite une evaluation "
        "qualitative ou des tests dedies."
    )

    print("\n" + "=" * 70)


if __name__ == "__main__":

    results = evaluate_full_system(top_k=5)

    print_detailed_report(results)

