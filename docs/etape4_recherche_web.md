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

Le tool `fetch_source_url` récupère directement le texte de pages officielles
approuvées sans passer par le moteur de recherche. L'allowlist actuelle se
limite à la page IBM Agentic RAG et à la page NVIDIA RAG Blueprint. Les
redirections restent soumises à cette allowlist ; les autres URL sont refusées.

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

Récupérer directement une page approuvée :

```python
from src.tools.web_search import fetch_source_url

page = fetch_source_url.invoke({
    "url": "https://www.ibm.com/think/topics/agentic-rag"
})
print(page)
```

## Tests et validation

Les tests unitaires simulent le fournisseur ; ils ne nécessitent pas Internet :

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_web_search.py
```

Les tests vérifient la normalisation, la déduplication, les entrées invalides,
le repli de région, les erreurs fournisseur et la récupération directe des
pages allowlistées. Les tests unitaires simulent le fournisseur et ne
nécessitent pas Internet. Une recherche réelle DuckDuckGo a aussi retourné des
résultats avec leurs URLs.

## Limites et suite

Les résultats dépendent de la disponibilité et du classement du fournisseur ;
une requête peut ne produire aucun résultat. Après une recherche vide ou
`No results found` en région `us-en`, `search_web_results` effectue un seul
repli en région `uk-en` (anglais britannique, avec langue de résultats `en`).
Les autres erreurs ne déclenchent pas de nouvelle
requête. Le tool `web_search` distingue les résultats vides, les limitations
de débit, les délais dépassés et les indisponibilités dans son champ JSON
`error`, afin que l'agent puisse poursuivre avec les autres sources.
Les URLs sont fournies pour identifier et citer les pages, mais leur exactitude
et leur fiabilité ne sont pas vérifiées par l'outil.

`web_search` et `fetch_source_url` sont intégrés au Single Agent LangGraph de
l'étape 6. L'application Streamlit utilise maintenant l'agent comme système
principal ; voir les étapes 8 et 9 pour les garde-fous et l'interface.
