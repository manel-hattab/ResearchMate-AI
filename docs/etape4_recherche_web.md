# Étape 4 — Recherche Web

## Objectif

Ajouter une source d'information Web au futur Agentic RAG afin qu'il puisse
rechercher des informations externes et récentes, puis identifier les pages
consultées dans ses réponses.

## Implémentation

Le module `src/tools/web_search.py` fournit :

- `search_web_results(query, max_results=5)` pour effectuer une recherche et
  normaliser les résultats ;
- `web_search`, un outil LangChain appelable avec `.invoke()`, destiné à être
  fourni au Single Agent LangGraph lors de son intégration.

Le fournisseur utilisé est DuckDuckGo via le paquet `ddgs`. Il ne demande pas
de clé API, mais nécessite une connexion Internet.

Chaque résultat contient :

| Champ | Description |
|---|---|
| `title` | Titre de la page |
| `url` | URL de la page, utilisable comme référence |
| `snippet` | Extrait fourni par le moteur de recherche |
| `source` | Domaine de la page |

L'outil vérifie que la requête n'est pas vide et ne dépasse pas 500 caractères.
Le nombre de résultats doit être compris entre 1 et 10. Les résultats sans
titre ou URL HTTP(S) valide sont écartés, les URLs en double sont supprimées
et les extraits sont limités à 1 000 caractères. Les erreurs du fournisseur
ne sont pas masquées.

## Utilisation

Installer les dépendances du projet :

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Appeler l'outil depuis Python :

```python
from src.tools.web_search import web_search

results = web_search.invoke({
    "query": "Retrieval augmented generation research",
    "max_results": 5
})

print(results)
```

La valeur retournée est un JSON contenant le fournisseur, la requête et la
liste des résultats avec leurs URLs et domaines sources.

## Tests et validation

Les tests unitaires simulent le fournisseur ; ils ne nécessitent pas Internet :

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_web_search.py
```

La validation effectuée pour cette étape a donné **19 tests réussis** en
exécutant ensemble les tests Web et les tests de sécurité SQL. Une recherche
réelle DuckDuckGo a également retourné des résultats avec leurs URLs.

## Limites et suite

Les résultats dépendent de la disponibilité et du classement du fournisseur ;
une requête peut ne produire aucun résultat. Les URLs sont fournies pour
identifier et citer les pages, mais leur exactitude et leur fiabilité ne sont
pas vérifiées par l'outil.

À cette étape, l'outil n'est pas encore connecté à l'interface Streamlit ni à
l'agent LangGraph. Cette intégration permettra au Single Agent de choisir
dynamiquement la recherche Web et de combiner ses résultats avec les sources
documentaires et SQL.
