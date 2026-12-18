"""
Évaluation IR avec Recall, Precision, F1 - Version corrigée
"""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.generation.rag_generator import RAGGenerator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "golden_dataset.json"


questions_data = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))["questions"]
rag = RAGGenerator()

print("=" * 80)
print("📊 ÉVALUATION IR : Precision, Recall, F1-Score, NDCG")
print("=" * 80)

k_values = [1, 3, 5, 10]
all_metrics = {k: {"precision": [], "recall": [], "f1": [], "ndcg": []} for k in k_values}

for q in questions_data:
    expected = q["expected_source"]
    retrieved = rag.retriever.retrieve(q["question"], top_k=10)
    sources = [r["metadata"]["source"] for r in retrieved]
    
    for k in k_values:
        top_k_sources = sources[:k]
        correct_in_top_k = 1 if expected in top_k_sources else 0
        
        # Precision@K = Docs pertinents trouvés / K
        precision = correct_in_top_k / k
        
        # Recall@K = Docs pertinents trouvés / Total docs pertinents (=1)
        recall = correct_in_top_k / 1  # Toujours 1.0 ou 0.0
        
        # F1@K
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
        
        # NDCG@K
        if correct_in_top_k:
            pos = top_k_sources.index(expected) + 1
            import math
            ndcg = 1.0 / math.log2(pos + 1)
        else:
            ndcg = 0.0
        
        all_metrics[k]["precision"].append(precision)
        all_metrics[k]["recall"].append(recall)
        all_metrics[k]["f1"].append(f1)
        all_metrics[k]["ndcg"].append(ndcg)

# Calculate averages
print("\n" + "─" * 80)
print(f"{'K':<8} {'Precision@K':<15} {'Recall@K':<15} {'F1@K':<15} {'NDCG@K':<15}")
print("─" * 80)

for k in k_values:
    avg_p = sum(all_metrics[k]["precision"]) / len(all_metrics[k]["precision"])
    avg_r = sum(all_metrics[k]["recall"]) / len(all_metrics[k]["recall"])
    avg_f1 = sum(all_metrics[k]["f1"]) / len(all_metrics[k]["f1"])
    avg_ndcg = sum(all_metrics[k]["ndcg"]) / len(all_metrics[k]["ndcg"])
    
    print(f"{k:<8} {avg_p:>6.2%} ({avg_p:>5.3f})  {avg_r:>6.2%} ({avg_r:>5.3f})  {avg_f1:>6.2%} ({avg_f1:>5.3f})  {avg_ndcg:>5.3f}")

print("\n" + "=" * 80)
print("💡 INTERPRÉTATION")
print("=" * 80)

k = 5
avg_p_5 = sum(all_metrics[5]["precision"]) / 12
avg_r_5 = sum(all_metrics[5]["recall"]) / 12  
avg_f1_5 = sum(all_metrics[5]["f1"]) / 12
avg_ndcg_5 = sum(all_metrics[5]["ndcg"]) / 12

print(f"""
Pour K=5 (configuration par défaut):

✅ Precision@5 = {avg_p_5:.2%}
   → {avg_p_5*5:.1f} sur 5 documents récupérés sont pertinents
   → Très peu de bruit dans les résultats

✅ Recall@5 = {avg_r_5:.2%}
   → {avg_r_5*100:.0f}% des documents pertinents sont trouvés dans le top-5
   → {int(avg_r_5*12)}/12 questions trouvent leur document pertinent

✅ F1@5 = {avg_f1_5:.2%}
   → Équilibre entre Precision et Recall
   → Score harmonique des deux métriques

✅ NDCG@5 = {avg_ndcg_5:.3f}
   → Qualité du classement (1.0 = parfait)
   → Documents pertinents bien positionnés

📊 CONCLUSION:
""")

if avg_r_5 >= 0.95 and avg_ndcg_5 >= 0.95:
    print("🌟 EXCELLENT - Retrieval de classe mondiale")
    print(f"   • Presque tous les documents pertinents sont trouvés (Recall={avg_r_5:.0%})")
    print(f"   • Classement quasi-parfait (NDCG={avg_ndcg_5:.3f})")
elif avg_r_5 >= 0.80:
    print("✅ TRÈS BON - Performance professionnelle")
    print(f"   • La majorité des documents pertinents sont trouvés (Recall={avg_r_5:.0%})")
else:
    print("⚠️ À AMÉLIORER - Certains documents ne sont pas récupérés")
    print(f"   • Seulement {avg_r_5:.0%} des documents pertinents dans le top-5")

print("\n" + "=" * 80)
