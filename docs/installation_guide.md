# Guide d Installation - ResearchMate AI

## Configuration de l environnement

### 1. Verifier la version de Python

```bash
python --version
# Doit afficher Python 3.12.x
```

### 2. Activer l environnement virtuel

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Windows CMD
.\.venv\Scripts\activate.bat
```

### 3. Installer toutes les dependances

```bash
pip install -r requirements.txt
```

**Note** : L installation peut prendre 5-10 minutes selon votre connexion internet.

---

## Dependances principales installees

### Extraction PDF
- `docling>=2.0.0` - Extraction avancee avec preservation de structure
- `pypdf>=7.4.1` - Alternative pour extraction PDF simple

### RAG Framework
- `langchain>=0.3.0` - Framework principal
- `langchain-text-splitters>=0.3.0` - Pour le chunking

### Embeddings
- `sentence-transformers>=3.0.0` - Pour multilingual-e5-base
- `torch>=2.0.0` - Moteur de calcul (PyTorch)

### Vector Database
- `chromadb>=0.5.0` - Base de donnees vectorielle locale

### LLM
- `google-genai>=1.0.0`

### Interface
- `streamlit>=1.40.0` - Interface web utilisateur

### Evaluation
- `ragas>=0.1.0` - Framework d evaluation RAG
- `datasets>=2.16.0` - Jeux de donnees d evaluation

### Utilitaires
- `python-dotenv>=1.0.0` - Gestion variables environnement
- `pandas>=2.2.0` - Manipulation de donnees
- `tqdm>=4.66.0` - Barres de progression

---

## Configuration des variables d environnement

### 1. Creer le fichier .env

```bash
# Copier le template
copy .env.example .env

# Ou sur Linux/Mac
cp .env.example .env
```

### 2. Editer .env et ajouter votre cle API Gemini

```ini
GEMINI_API_KEY=votre_cle_api_gemini_ici
```

**Obtenir une cle API Gemini** :
1. Aller sur https://makersuite.google.com/app/apikey
2. Se connecter avec un compte Google
3. Creer une nouvelle cle API
4. Copier la cle dans le fichier .env

---

## Verification de l installation

### Verifier les packages installes

```bash
pip list | findstr "langchain chromadb sentence-transformers streamlit"
```

### Tester l import des packages principaux

```bash
python -c "import langchain; import chromadb; import sentence_transformers; print('OK')"
```

Si la commande affiche "OK", l installation est reussie.

---

## Telechargement du modele d embeddings

Le modele `intfloat/multilingual-e5-base` sera telecharge automatiquement lors de la premiere utilisation.

**Taille** : ~560 MB  
**Localisation** : `~/.cache/huggingface/`

Pour pre-telecharger le modele :

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-base")
print("Modele telecharge avec succes")
```

---

## Structure des dossiers apres installation

```
ResearchMate-AI/
├── .env                    # Configuration (a creer depuis .env.example)
├── .env.example            # Template de configuration
├── requirements.txt        # Dependances Python
├── .venv/                  # Environnement virtuel Python
├── data/
│   ├── papers/            # 3 PDF originaux
│   ├── cleaned/           # 3 MD nettoyes
│   ├── metadata/          # 3 JSON metadonnees
│   └── chunks/            # (a creer) Chunks generes
├── vectorstore/           # (a creer) Base ChromaDB
├── logs/                  # (a creer) Fichiers de log
└── src/                   # Code source
```

---

## Prochaines etapes

1. **Chunking** : Decouper les documents en morceaux
   - Script : `src/preprocessing/chunk_documents.py`
   - Sortie : ~208 chunks dans `data/chunks/`

2. **Embeddings** : Generer les vecteurs
   - Script : `src/embeddings/generate_embeddings.py`
   - Modele : `intfloat/multilingual-e5-base` (768D)

3. **Indexation** : Stocker dans ChromaDB
   - Script : `src/vectorstore/create_index.py`
   - Base : `vectorstore/`

4. **RAG Pipeline** : Retrieval + Generation
   - Retrieval : `src/retrieval/retrieve_chunks.py`
   - Generation : `src/generation/generate_answer.py`

5. **Interface** : Application Streamlit
   - Fichier : `app/streamlit_app.py`
   - Lancement : `streamlit run app/streamlit_app.py`

---

## Troubleshooting

### Erreur : "Microsoft Visual C++ 14.0 is required"
**Solution** : Installer Microsoft C++ Build Tools
https://visualstudio.microsoft.com/visual-cpp-build-tools/

### Erreur : "No module named torch"
**Solution** : Reinstaller PyTorch
```bash
pip install torch --upgrade
```

### Erreur ChromaDB : "sqlite3.OperationalError"
**Solution** : Verifier que le dossier vectorstore/ est accessible en ecriture

### Modele d embeddings lent a charger
**Normal** : Le premier chargement prend du temps (~560 MB a telecharger)
Les chargements suivants seront rapides (modele en cache)

---

## Initialiser la base SQL

La base relationnelle utilise SQLite. Pour creer ou completer la base a partir
du schema et des donnees d'exemple :

```bash
python -m src.database.initialize_database
```

Le script cree `data/database/researchmate.db`, active les cles etrangeres et
verifie l'integrite de la base. Il peut etre relance sans dupliquer les
enregistrements.

Les requetes applicatives passent par `src/database/database.py` et sont
executees en lecture seule. Pour lancer les tests de securite :

```bash
python -m pytest test_sql_security.py
```

---

## Recherche Web

L'outil `src/tools/web_search.py` utilise DuckDuckGo via le paquet `ddgs`.
Il ne necessite pas de cle API, mais une connexion Internet. Les resultats
incluent un titre, un extrait, une URL et le domaine source afin que l'agent
puisse identifier et citer les pages consultees.

Apres installation des dependances, l'outil peut etre appele depuis Python
ou LangChain :

```python
from src.tools.web_search import web_search

results = web_search.invoke({
    "query": "Retrieval augmented generation research",
    "max_results": 5
})
print(results)
```

Les erreurs du fournisseur sont remontees explicitement. Les tests unitaires,
qui simulent le fournisseur et ne necessitent pas Internet, se lancent avec :

```bash
python -m pytest tests/test_web_search.py
```

---

## Serveur MCP pour la recherche documentaire

Le serveur MCP expose le retriever ChromaDB existant avec l'outil
`search_papers`. Il utilise le transport stdio ; chaque client MCP lance le
serveur comme un sous-processus :

```powershell
.\.venv\Scripts\python.exe -m src.tools.document_mcp_server
```

Le processus attend les messages du protocole MCP sur stdin/stdout. Ne pas
lancer cette commande comme un serveur Web autonome ni ecrire de sorties de
diagnostic sur stdout. Le modele d'embeddings et ChromaDB sont initialises a la
premiere invocation de l'outil.

Les tests du wrapper MCP, sans chargement du modele d'embeddings, se lancent
avec :

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_document_mcp_server.py
```

Cette etape expose les documents comme outil MCP ; l'orchestrateur LangGraph
sera connecte dans l'etape suivante.

---

**Document cree le** : 17 decembre 2026  
**Projet** : ResearchMate AI - RAG classique  
**Phase** : Configuration de l environnement
