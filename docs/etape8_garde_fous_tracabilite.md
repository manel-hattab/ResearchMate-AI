# Étape 8 — Garde-fous et traçabilité

## Garde-fous

- L’agent et son vérificateur traitent les sorties des outils comme des données,
  jamais comme des instructions. Le RAG classique applique la même règle au
  contenu des documents et à l’historique.
- L’outil SQL génère seulement des requêtes en lecture. La validation des
  requêtes, la connexion SQLite en lecture seule et l’authorizer SQLite
  interdisent les écritures.
- Le vérificateur de l’Agentic RAG contrôle les réponses et refuse les URLs Web
  qui ne proviennent pas des outils.

## Interface

Streamlit utilise l’Agentic RAG comme système principal. Le code du RAG
classique reste dans le projet comme baseline, mais n’est pas proposé comme
second mode dans l’interface. Celle-ci affiche les documents avec leur nom et
section, les pages Web avec leur titre et leur lien, ainsi que le statut de
vérification.

En mode agentique, l’expandeur **Agent tool trace** affiche chaque appel :
outil, arguments, résultat brut structuré et erreur éventuelle. La trace est
conservée avec le message dans l’historique de la session Streamlit. Elle n’est
pas écrite sur disque.

## Métriques enregistrées

Chaque réponse expose `duration_seconds`, `llm_calls`, `token_usage` et
`token_usage_complete`. Les appels de génération SQL et leur usage de tokens
sont inclus lorsqu’ils ont des métadonnées d’usage disponibles. Une métrique
incomplète est marquée comme partielle dans l’interface plutôt que présentée
comme un total exact.

Les requêtes Gemini de l’agent ont un timeout de 30 secondes et une seule
reprise. Le client Gemini de SQL est limité à 30 secondes et deux tentatives
au total, avec un délai de reprise plafonné. L’interface signale séparément
une indisponibilité temporaire 503 au lieu de conseiller de vérifier la base
ou la clé API.

Les tests ciblés couvrent les traces d’outils, les erreurs, les appels et
tokens SQL, les métriques du RAG classique et les garde-fous de contenu :

```powershell
.\.venv\Scripts\python.exe -m pytest -q test_sql_security.py test_sql_engine.py tests\test_agentic_rag.py tests\test_document_mcp_server.py tests\test_web_search.py tests\test_rag_generator_guardrails.py
```
