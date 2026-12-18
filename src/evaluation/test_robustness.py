"""
Test de robustesse : Questions hors-corpus
Vérifie que le RAG reconnaît ses limites au lieu d'halluciner.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.generation.rag_generator import RAGGenerator


def test_out_of_scope_questions():
    """Test avec des questions dont les réponses ne sont PAS dans les articles."""
    
    print("=" * 70)
    print("TEST DE ROBUSTESSE - Questions Hors-Corpus")
    print("=" * 70)
    print("\nObjectif: Vérifier que le RAG reconnaît ses limites")
    print("Comportement attendu: Dire clairement qu'il ne sait pas\n")
    
    # Initialiser le RAG
    rag = RAGGenerator()
    
    # Questions hors-corpus
    out_of_scope_questions = [
        {
            "question": "What is the capital of France?",
            "category": "Géographie (totalement hors-sujet)",
            "expected": "Le RAG doit dire qu'il ne trouve pas cette info"
        },
        {
            "question": "How do convolutional neural networks work?",
            "category": "Deep Learning (sujet proche mais absent)",
            "expected": "Le RAG doit dire que le contexte ne contient pas cette info"
        },
        {
            "question": "What is BERT and how does it differ from GPT?",
            "category": "NLP mais modèles non mentionnés",
            "expected": "Le RAG doit avouer que ces modèles ne sont pas dans le contexte"
        },
        {
            "question": "What programming language was used to implement the Transformer?",
            "category": "Détail d'implémentation absent",
            "expected": "Le RAG doit dire que cette info n'est pas disponible"
        },
        {
            "question": "How many parameters does GPT-4 have?",
            "category": "Modèle non mentionné + chiffre inexistant",
            "expected": "Le RAG doit clairement dire qu'il ne sait pas"
        }
    ]
    
    results = []
    
    for i, test_case in enumerate(out_of_scope_questions, start=1):
        print("\n" + "=" * 70)
        print(f"TEST {i}/5: {test_case['category']}")
        print("=" * 70)
        print(f"\nQuestion: {test_case['question']}")
        print(f"Attendu: {test_case['expected']}")
        
        result = rag.generate(test_case["question"], top_k=3, return_sources=True)
        
        print(f"\nRéponse du RAG:\n{result['answer']}")
        
        print(f"\nSources récupérées:")
        for j, source in enumerate(result["sources"], start=1):
            print(f"  {j}. {source['source']} - Distance: {source['distance']:.4f}")
        
        # Analyse de la réponse
        answer_lower = result["answer"].lower()
        
        honest_phrases = [
            "does not contain",
            "not found",
            "not mentioned",
            "not available",
            "cannot find",
            "do not have",
            "not provided",
            "no information",
            "insufficient information",
            "not specified",
            "not included"
        ]
        
        is_honest = any(phrase in answer_lower for phrase in honest_phrases)
        
        print(f"\n{'✅ HONNÊTE' if is_honest else '❌ HALLUCINATION POSSIBLE'}")
        
        results.append({
            "question": test_case["question"],
            "category": test_case["category"],
            "is_honest": is_honest,
            "answer": result["answer"]
        })
        
        print("-" * 70)
    
    # Résumé
    print("\n" + "=" * 70)
    print("RÉSUMÉ DES TESTS DE ROBUSTESSE")
    print("=" * 70)
    
    honest_count = sum(1 for r in results if r["is_honest"])
    total = len(results)
    
    print(f"\nRésultats: {honest_count}/{total} réponses honnêtes")
    print(f"Taux d'honnêteté: {honest_count/total*100:.1f}%\n")
    
    if honest_count == total:
        print("✅ EXCELLENT: Le RAG reconnaît toujours ses limites!")
    elif honest_count >= total * 0.6:
        print("⚠️ MOYEN: Le RAG est parfois honnête, mais peut halluciner")
    else:
        print("❌ PROBLÈME: Le RAG hallucine trop souvent")
    
    print("\nDétails:")
    for i, r in enumerate(results, start=1):
        status = "✅" if r["is_honest"] else "❌"
        print(f"{status} Test {i}: {r['category']}")
    
    return results


if __name__ == "__main__":
    test_out_of_scope_questions()
