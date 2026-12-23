# Étape 5 — Exposer la recherche documentaire avec MCP

## Objectif

Exposer le retriever du RAG classique comme un outil MCP. Le Single Agent
LangGraph pourra ensuite appeler cet outil, en plus des outils SQL et Web.

## Outil exposé

Le serveur est défini dans `src/tools/document_mcp_server.py` avec le SDK
Python MCP (`FastMCP`). Il expose l'outil `search_papers` :

```text
search_papers(query: str, top_k: int = 5) -> JSON string
```

La réponse JSON contient la requête et les passages récupérés. Chaque passage
inclut le contenu, le nom du document source, la section, l'identifiant du
chunk et la distance retournée par ChromaDB. `top_k` est limité à 1–10.

Le retriever `ResearchRetriever` est initialisé à la première invocation,
plutôt qu'au démarrage du serveur. Ses sorties de diagnostic sont redirigées
vers stderr afin de ne pas corrompre le transport MCP stdio.

## Lancement

Après installation des dépendances (`mcp` est déclaré dans
`requirements.txt`), lancer depuis la racine du projet :

```powershell
.\.venv\Scripts\python.exe -m src.tools.document_mcp_server
```

Le serveur utilise stdio : un client MCP doit lancer ce processus et échanger
avec lui via le protocole. Il ne s'agit pas d'un serveur HTTP à ouvrir dans un
navigateur.

## Vérification

Les tests du tool remplacent le retriever par un faux retriever afin de vérifier
le format de réponse et la validation des paramètres sans télécharger ou
charger le modèle d'embeddings :

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_document_mcp_server.py
```

## Place dans l'architecture

À cette étape, le retriever documentaire est maintenant exposé par MCP. La
connexion du client MCP à LangGraph, ainsi que la sélection de `search_papers`,
de l'outil SQL ou de l'outil Web par l'agent, appartient à l'étape 6.
