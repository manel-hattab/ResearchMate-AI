# Étape 7 — Guardrails et vérification des réponses

## Objectif

Réduire les affirmations non étayées de l’Agentic RAG en contrôlant sa réponse
finale à partir des seules observations retournées par les outils documents,
SQL et Web.

## Vérification en deux passes

Après la réponse de l’agent, `AgenticRAG` effectue un appel de vérification
borné au même modèle :

1. Le vérificateur reçoit la question, la réponse provisoire et les résultats
   des outils.
2. Il vérifie les affirmations, conserve les citations pertinentes, retire ou
   corrige les affirmations non justifiées et retourne un objet JSON avec le
   statut, la réponse et les affirmations non étayées.
3. Le code valide le format de cette réponse. Une sortie mal formée ou une URL
   Web absente des résultats des outils fait échouer explicitement la requête.
4. Si aucun passage, résultat Web ou ligne SQL exploitable n’a été récupéré,
   la réponse provisoire est remplacée par un message d’insuffisance de preuves,
   même si le vérificateur l’a déclarée valide.

Le vérificateur applique des règles de citation distinctes : source et section
pour les articles, `[SQL result]` pour les métadonnées SQL et URL exacte pour
les affirmations Web. Une erreur Web n’est jamais considérée comme une preuve.
Cette passe augmente d’un appel modèle le coût et la latence de chaque réponse
Agentic RAG. La vérification s’appuie elle-même sur un modèle de langage :
elle réduit le risque d’affirmations non étayées, mais ne constitue pas une
preuve formelle de justesse factuelle.

## Statuts exposés

La réponse retournée par `AgenticRAG` inclut :

```python
result["verification"] == {
    "status": "verified" | "revised" | "insufficient_evidence",
    "unsupported_claims": [...],
}
```

Les appels et tokens du vérificateur sont ajoutés à `llm_calls` et
`token_usage`. Les erreurs de format ou de citation ne sont pas masquées :
elles lèvent une `ValueError`.

## Validation

Les tests simulent l’agent et le vérificateur, sans appel Gemini :

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_agentic_rag.py
```

Ils couvrent la réponse vérifiée, la correction d’une affirmation sans preuve,
l’absence totale de preuve, les URLs Web non retournées par les outils et une
réponse invalide du vérificateur.
