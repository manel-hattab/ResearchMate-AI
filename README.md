# ResearchMate AI

**Assistant intelligent de recherche scientifique base sur le RAG (Retrieval-Augmented Generation)**

---

## Description du projet

ResearchMate AI est un projet universitaire qui permet d interroger un corpus d articles scientifiques en langage naturel grace a la technologie RAG.

Le systeme recupere les passages pertinents dans les documents et genere des reponses fondees sur le contenu reel du corpus, evitant ainsi les hallucinations.

---

## Caracteristiques

- **Extraction PDF avancee** : Preservation de la structure (titres, tableaux) via Docling
- **Chunking intelligent** : Decoupage semantique avec RecursiveCharacterTextSplitter
- **Embeddings multilingues** : Modele intfloat/multilingual-e5-base (768D)
- **Base vectorielle locale** : ChromaDB pour le stockage et la recherche
- **Generation contextuelle** : Gemini API pour des reponses precises
- **Interface utilisateur** : Application Streamlit intuitive
- **Evaluation integree** : Metriques de qualite du retrieval et de la generation

---

## Corpus scientifique

Le corpus contient 3 articles scientifiques de reference :

1. **Attention Is All You Need** - Vaswani et al., NeurIPS 2017
2. **Dense Passage Retrieval for Open-Domain Question Answering** - Karpukhin et al., EMNLP 2020
3. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** - Lewis et al., NeurIPS 2020

**Statistiques** :
- 167,312 caracteres (~42K tokens)
- 78 sections
- 342 paragraphes
- ~208 chunks attendus

---

## Architecture technique

### Pipeline RAG

```
PDF → Extraction → Nettoyage → Chunking → Embeddings → ChromaDB
                                                            ↓
Question utilisateur → Embedding → Recherche similarite → Top-K chunks
                                                            ↓
                                            Context + Question → Gemini API
                                                            ↓
                                                    Reponse generee + Sources
```

### Technologies utilisees

| Composant | Technologie |
|-----------|-------------|
| **Langage** | Python 3.12 |
| **Framework RAG** | LangChain |
| **Extraction PDF** | Docling |
| **Chunking** | RecursiveCharacterTextSplitter |
| **Embeddings** | intfloat/multilingual-e5-base (768D) |
| **Vector DB** | ChromaDB |
| **LLM** | Gemini 1.5 Flash/Pro |
| **Interface** | Streamlit |
| **Evaluation** | RAGAS |

---

## Installation

### Prerequis

- Python 3.12
- Cle API Gemini (gratuite)
- 3-4 GB d espace disque

### Etapes

1. **Cloner le projet**
   ```bash
   git clone <url_du_repo>
   cd ResearchMate-AI
   ```

2. **Creer l environnement virtuel**
   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1  # Windows PowerShell
   ```

3. **Installer les dependances**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configurer les variables d environnement**
   ```bash
   copy .env.example .env
   # Editer .env et ajouter votre GEMINI_API_KEY
   ```

5. **Verifier l installation**
   ```bash
   python -c "import langchain; import chromadb; print('OK')"
   ```

Pour plus de details, consultez `docs/installation_guide.md`

---

## Utilisation

### 1. Generer les chunks

```bash
python src/preprocessing/chunk_documents.py
```

### 2. Generer les embeddings et indexer

```bash
python src/embeddings/generate_embeddings.py
python src/vectorstore/create_index.py
```

### 3. Lancer l interface Streamlit

```bash
streamlit run app/streamlit_app.py
```

### 4. Poser des questions

Exemples de questions :
- "What is the Transformer architecture?"
- "How does Dense Passage Retrieval work?"
- "What are the main components of RAG?"

---

## Structure du projet

```
ResearchMate-AI/
├── data/
│   ├── papers/              # PDF originaux (3 articles)
│   ├── cleaned/             # Documents Markdown nettoyes
│   ├── metadata/            # Metadonnees des documents
│   └── chunks/              # Chunks generes (non versionne)
├── src/
│   ├── ingestion/           # Extraction PDF
│   ├── preprocessing/       # Nettoyage et chunking
│   ├── embeddings/          # Generation d embeddings
│   ├── vectorstore/         # Indexation ChromaDB
│   ├── retrieval/           # Recherche de similarite
│   ├── generation/          # Generation de reponses (LLM)
│   └── evaluation/          # Metriques d evaluation
├── app/
│   └── streamlit_app.py     # Interface utilisateur
├── docs/
│   ├── analyse_corpus_pre_chunking.md
│   └── installation_guide.md
├── tests/                   # Tests unitaires
├── vectorstore/             # Base ChromaDB (non versionne)
├── requirements.txt         # Dependances Python
├── .env.example             # Template de configuration
└── README.md                # Ce fichier
```

---

## Configuration

Les parametres principaux sont dans `.env` :

```ini
# API Gemini
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-1.5-flash

# Embeddings
EMBEDDING_MODEL=intfloat/multilingual-e5-base
EMBEDDING_DIMENSION=768

# Chunking
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Retrieval
RETRIEVAL_TOP_K=5
```

---

## Evaluation

Le systeme inclut des metriques d evaluation :

- **Retrieval** : Recall@K, MRR, latence
- **Generation** : Fidelite, pertinence, detection hors corpus
- **End-to-End** : Qualite des reponses, satisfaction utilisateur

---

## Limitations et perspectives

### Limitations actuelles

- Corpus limite a 3 articles (~42K tokens)
- Pas de gestion multimodale (images, tableaux complexes)
- Reponses uniquement en anglais (corpus en anglais)

### Perspectives (Agentic RAG)

- Agent de decision pour recherche iterative
- Reformulation de questions
- Verification et auto-critique des reponses
- Multi-retrieval avec fusion de resultats

---

## Licence

Projet universitaire - Usage educatif uniquement

---

## Auteur

Projet realise dans le cadre du cours de Computer Vision & Prompt Engineering  
5eme annee - 2026

---

## References

- Vaswani et al. (2017). Attention Is All You Need. NeurIPS.
- Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS.
- Karpukhin et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP.

---

**Version** : 1.0.0 (RAG Classique)  
**Date** : Decembre 2026  
**Statut** : Phase de chunking
