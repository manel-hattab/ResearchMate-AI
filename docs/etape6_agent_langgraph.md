# Étape 6 — Single Agent avec LangGraph

## Objectif

Créer un agent unique capable de choisir et combiner les trois sources du
projet :

| Outil | Source | Rôle |
|---|---|---|
| `search_papers` | MCP → ChromaDB | Retrouver des passages des articles du corpus |
| `sql_search` | SQLite | Interroger les métadonnées des articles et auteurs en lecture seule |
| `web_search` | DuckDuckGo | Rechercher des informations externes et citer les URLs |
| `fetch_source_url` | Pages officielles allowlistées | Récupérer directement la page IBM Agentic RAG ou NVIDIA RAG Blueprint |

Le code du RAG classique reste inchangé comme baseline historique. L’agent,
qui constitue maintenant le système principal de l’application, est défini
dans `src/agent/agentic_rag.py`.

## Fonctionnement

`AgenticRAG.agenerate()` ouvre une session stdio avec le serveur MCP
documentaire, charge le tool `search_papers`, puis crée un graphe d’agent avec
les trois outils. LangChain `create_agent` construit le graphe LangGraph et
permet au modèle de sélectionner un outil, d’enchaîner des appels, ou de
combiner les résultats.

Le prompt système indique quand utiliser chaque source et demande à l’agent
de vérifier si les observations suffisent avant de répondre. Le graphe est
limité à 12 étapes pour éviter les boucles non bornées. L’historique transmis
est limité aux six derniers messages ; il sert à comprendre les questions de
suivi, pas de preuve factuelle.

Pour les métadonnées, le générateur SQL reçoit aussi la liste des titres
présents dans SQLite afin de rapprocher un nom de sujet comme « Transformer »
du titre canonique du corpus. Si une recherche SQL ne renvoie aucune ligne,
l’agent doit réessayer avec le titre complet retrouvé dans les documents, puis
indiquer que la base ne contient pas la réponse si la seconde recherche échoue.
Il ne doit pas compléter l’année ou les auteurs de mémoire.

Le résultat expose la réponse, les chunks documentaires, les sources Web, les
résultats SQL, les outils utilisés, le nombre d’appels au modèle et les tokens
rapportés par le modèle. Les URLs Web peuvent être affichées comme citations.
Si le modèle omet les URLs retournées par la recherche Web, l’agent les ajoute
dans une section `Web sources consulted`. Les erreurs Web sont exposées dans
`web_errors` ; l’agent doit les signaler et continuer avec les autres sources.
Quand une question nomme une page IBM ou NVIDIA approuvée, l’agent peut la
récupérer directement avec `fetch_source_url`, sans dépendre de DuckDuckGo.

Depuis l’étape 7, une passe de vérification séparée contrôle la réponse finale
contre les résultats des outils. Le résultat inclut `verification.status` et
`verification.unsupported_claims`; les tokens et appels du vérificateur sont
comptés dans les métriques du résultat. Voir
[`etape7_guardrails.md`](./etape7_guardrails.md).

## Dépendances et configuration

Les dépendances ajoutées sont :

- `langgraph` pour l’orchestration en graphe ;
- `langchain-google-genai` pour utiliser Gemini comme modèle LangChain ;
- `langchain-mcp-adapters` pour charger le tool du serveur MCP ;
- `mcp` pour le SDK du serveur ;
- `ddgs` pour la recherche Web.

Installer ou mettre à jour l’environnement :

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Configurer `GEMINI_API_KEY` dans `.env`. Le modèle utilise `GEMINI_MODEL` si
cette variable est définie, sinon `gemini-3.1-flash-lite`.

## Appel Python

Version asynchrone :

```python
import asyncio

from src.agent.agentic_rag import AgenticRAG

agent = AgenticRAG()
result = asyncio.run(agent.agenerate(
    "Who wrote the RAG paper, and what does it say about RAG-Sequence?"
))

print(result["answer"])
print(result["tools_used"])
print(result["sources"])
print(result["external_sources"])
print(result["sql_results"])
```

Pour du code synchrone, `agent.generate(question, history=...)` est également
disponible. Dans un event loop déjà actif, il faut `await agent.agenerate(...)`.

L’application Streamlit utilise l’Agentic RAG et affiche les sources, les
traces d’outils et les métriques d’exécution ; voir
[`etape8_garde_fous_tracabilite.md`](./etape8_garde_fous_tracabilite.md).

## Tests

Les tests simulent le modèle et les tools pour vérifier l’orchestration et la
combinaison des trois sources sans consommer d’appels Gemini :

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_agentic_rag.py
```

La connexion MCP réelle a été vérifiée au transport stdio lors de l’étape 5.
Des appels réels de bout en bout ont aussi vérifié le routage Gemini vers
documents, SQL et DuckDuckGo, ainsi que la récupération directe de la page IBM
allowlistée. DuckDuckGo peut ne pas trouver une requête donnée ; le tool renvoie
alors un état explicite et l’agent peut continuer avec les autres résultats.

Le test SQL manuel inclut une question sur le « Transformer paper » afin de
vérifier le rapprochement avec le titre stocké `Attention Is All You Need`.
