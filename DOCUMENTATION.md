# 📚 Documentation Technique - ResearchMate AI

**Guide détaillé d'implémentation et d'utilisation**

---

## Table des Matières

1. [Architecture Technique](#1-architecture-technique)
2. [Pipeline Détaillé](#2-pipeline-détaillé)
3. [Configurations](#3-configurations)
4. [API Reference](#4-api-reference)
5. [Métriques d'Évaluation](#5-métriques-dévaluation)
6. [Troubleshooting](#6-troubleshooting)
7. [Optimisations](#7-optimisations)

---

## 1. Architecture Technique

### 1.1 Stack Technique

```
Application Layer
├── Streamlit UI (app.py)
└── Python Scripts (src/)

RAG Pipeline
├── Document Ingestion (Docling)
├── Chunking (LangChain)
├── Embeddings (Sentence Transformers)
├── Vector Store (ChromaDB)
├── Retrieval (Semantic Search)
└── Generation (Gemini API)

Data Layer
├── Raw PDFs (data/papers/)
├── Processed Markdown (data/processed/)
├── Chunks JSON (data/chunks/)
├── Embeddings (data/embeddings/)
└── Vector Index (data/chroma_db/)
```

### 1.2 Flux de Données

```
┌─────────┐     ┌──────────┐     ┌─────────┐     ┌──────────┐
│   PDF   │────▶│ Markdown │────▶│ Chunks  │────▶│Embeddings│
└─────────┘     └──────────┘     └─────────┘     └──────────┘
                                                          │
                                                          ▼
┌─────────┐     ┌──────────┐     ┌─────────┐     ┌──────────┐
│ Answer  │◀────│  Gemini  │◀────│Retrieved│◀────│ChromaDB  │
└─────────┘     └──────────┘     └─────────┘     └──────────┘
```

---

## 2. Pipeline Détaillé

### 2.1 Ingestion de Documents

**Fichier** : `src/ingestion/ingest_documents.py`

**Processus** :
1. Chargement des PDFs depuis `data/papers/`
2. Extraction avec Docling (do_ocr=False, do_table_structure=True)
3. Export en Markdown avec structure préservée
4. Sauvegarde dans `data/processed/`

**Code** :
```python
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions

pipeline_options = PdfPipelineOptions()
pipeline_options.do_ocr = False
pipeline_options.do_table_structure = True

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)

result = converter.convert(pdf_path)
markdown = result.document.export_to_markdown()
```

**Sortie** :
- Format : Markdown structuré
- Préservation : Titres, sections, tableaux, listes
- Métadonnées : Page count, sections, structure

### 2.2 Chunking

**Fichier** : `src/preprocessing/chunk_documents.py`

**Stratégie** : Recursive Character Text Splitter

**Configuration** :
```python
chunk_size = 1000       # Caractères par chunk
chunk_overlap = 200     # Chevauchement entre chunks
separators = ["\n\n", "\n", " ", ""]  # Priorité des séparateurs
```

**Algorithme** :
1. Tente de diviser sur `\n\n` (paragraphes)
2. Si trop grand, divise sur `\n` (lignes)
3. Si encore trop grand, divise sur ` ` (mots)
4. En dernier recours, divise sur caractères

**Métadonnées préservées** :
```json
{
  "chunk_id": "attention_is_all_you_need_0001",
  "source": "attention_is_all_you_need.pdf",
  "section": "Introduction",
  "section_path": ["Introduction"],
  "chunk_index": 1,
  "chunk_type": "text",
  "content": "..."
}
```

### 2.3 Génération d'Embeddings

**Fichier** : `src/embeddings/generate_embeddings.py`

**Modèle** : `intfloat/multilingual-e5-base`

**Spécifications** :
- Dimension : 768
- Max tokens : 512
- Langues : 102
- Normalisation : L2

**Préfixes obligatoires** (E5) :
```python
# Pour les documents
passage_text = "passage: " + chunk["content"]

# Pour les queries
query_text = "query: " + user_question
```

**Processus** :
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-base")

embeddings = model.encode(
    texts=["passage: " + c["content"] for c in chunks],
    normalize_embeddings=True,
    convert_to_numpy=True,
    batch_size=32,
    show_progress_bar=True
)
```

**Performance** :
- Temps : ~2-3s pour 238 chunks
- Mémoire : ~500MB
- CPU : Efficace (pas de GPU requis)

### 2.4 Indexation ChromaDB

**Fichier** : `src/indexing/build_index.py`

**Configuration** :
```python
import chromadb

client = chromadb.PersistentClient(
    path="./data/chroma_db"
)

collection = client.get_or_create_collection(
    name="researchmate_papers",
    metadata={"hnsw:space": "cosine"}  # Distance cosine
)
```

**Insertion par batch** :
```python
BATCH_SIZE = 100

for start in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[start:start + BATCH_SIZE]
    
    collection.upsert(
        ids=[c["chunk_id"] for c in batch],
        embeddings=[c["embedding"] for c in batch],
        documents=[c["content"] for c in batch],
        metadatas=[{
            "source": c["source"],
            "section": c["section"],
            "chunk_index": c["chunk_index"]
        } for c in batch]
    )
```

**Index HNSW** :
- Algorithme : Hierarchical Navigable Small World
- Distance : Cosine Similarity
- Performance : O(log N) pour la recherche

### 2.5 Retrieval

**Fichier** : `src/retrieval/retrieve.py`

**Classe** : `ResearchRetriever`

**Méthode principale** :
```python
def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
    # 1. Encode query avec préfixe
    query_text = "query: " + query.strip()
    query_embedding = self.model.encode(
        [query_text],
        normalize_embeddings=True,
        convert_to_numpy=True
    )[0]
    
    # 2. Recherche dans ChromaDB
    results = self.collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(top_k, self.collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    
    # 3. Format results
    retrieved = []
    for i in range(len(results["ids"][0])):
        retrieved.append({
            "chunk_id": results["ids"][0][i],
            "content": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })
    
    return retrieved
```

**Distances** :
- Valeurs : [0, 2]
- 0 = identique
- 2 = totalement différent
- Typiquement < 0.3 = très pertinent

### 2.6 Génération

**Fichier** : `src/generation/rag_generator.py`

**Classe** : `RAGGenerator`

**Prompt Template** :
```python
def _build_prompt(self, question: str, retrieved_chunks: List[Dict]) -> str:
    # Build context
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[Document {i}] {chunk['metadata']['source']} - {chunk['metadata']['section']}\n"
            f"{chunk['content']}"
        )
    context = "\n\n".join(context_parts)
    
    # Build prompt
    prompt = f"""You are an AI assistant specialized in scientific research papers.

Your task is to answer questions based ONLY on the provided context.

Context:
{context}

Question: {question}

Instructions:
1. Answer using ONLY information from the context
2. Cite sources when relevant
3. If context insufficient, say so clearly
4. Use technical language
5. Be concise but complete

Answer:"""
    
    return prompt
```

**Génération** :
```python
from google import genai

client = genai.Client(api_key=GEMINI_API_KEY)

response = client.models.generate_content(
    model="gemini-3.1-flash-lite",
    contents=prompt,
    config=types.GenerateContentConfig(
        temperature=0.1,  # Factuel
        max_output_tokens=1000
    )
)

answer = response.text
```

---

## 3. Configurations

### 3.1 Variables d'Environnement (.env)

```bash
# Gemini API
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.1-flash-lite
GEMINI_TEMPERATURE=0.1
GEMINI_MAX_TOKENS=1000

# Embeddings
EMBEDDING_MODEL=intfloat/multilingual-e5-base
EMBEDDING_DIMENSION=768
EMBEDDING_DEVICE=cpu
EMBEDDING_BATCH_SIZE=32

# Chunking
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# ChromaDB
CHROMADB_PERSIST_DIR=./data/chroma_db
CHROMADB_COLLECTION_NAME=researchmate_papers
CHROMADB_DISTANCE_METRIC=cosine

# Retrieval
RETRIEVAL_TOP_K=5
RETRIEVAL_MIN_SIMILARITY=0.5

# Streamlit
STREAMLIT_PORT=8501
APP_TITLE=ResearchMate AI
```

### 3.2 Configuration Optimale

**Chunking** :
- chunk_size=1000 : Équilibre contexte/précision
- chunk_overlap=200 : Évite la perte d'information aux frontières

**Retrieval** :
- top_k=5 : Bon équilibre performance/contexte
- Augmenter à 10 pour questions complexes
- Réduire à 3 pour réponses rapides

**Génération** :
- temperature=0.1 : Réponses factuelles
- max_tokens=1000 : Réponses complètes sans verbosité

---

## 4. API Reference

### 4.1 ResearchRetriever

```python
class ResearchRetriever:
    def __init__(self):
        """Initialize retriever with model and ChromaDB."""
        
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Retrieve top-K relevant chunks.
        
        Args:
            query: Question en langage naturel
            top_k: Nombre de chunks à retourner
            
        Returns:
            List[Dict]: Chunks avec métadonnées et distances
            [{
                "chunk_id": str,
                "content": str,
                "metadata": {"source": str, "section": str, ...},
                "distance": float
            }, ...]
        """
```

### 4.2 RAGGenerator

```python
class RAGGenerator:
    def __init__(self):
        """Initialize RAG system (retriever + LLM)."""
        
    def generate(
        self, 
        question: str, 
        top_k: int = 5,
        return_sources: bool = True
    ) -> Dict:
        """
        Generate answer using RAG.
        
        Args:
            question: Question en langage naturel
            top_k: Nombre de chunks à récupérer
            return_sources: Retourner les sources utilisées
            
        Returns:
            Dict: {
                "question": str,
                "answer": str,
                "model": str,
                "num_sources": int,
                "sources": List[Dict]  # si return_sources=True
            }
        """
```

### 4.3 QueryCache (🆕 BONUS)

`python
class QueryCache:
    def __init__(self, maxsize: int = 128):
        """
        Initialize LRU cache for retrieval queries.
        
        Args:
            maxsize: Maximum number of cached queries (default: 128)
        """
        
    def retrieve(
        self, 
        query: str, 
        top_k: int, 
        retriever
    ) -> Tuple[List[Dict], bool]:
        """
        Retrieve with caching.
        
        Args:
            query: Search query
            top_k: Number of results
            retriever: ResearchRetriever instance
            
        Returns:
            Tuple[List[Dict], bool]: (results, is_cached)
                - results: Retrieved chunks
                - is_cached: True if served from cache
        """
        
    def get_stats(self) -> Dict:
        """
        Get cache statistics.
        
        Returns:
            Dict: {
                "cache_hits": int,
                "cache_misses": int,
                "total_queries": int,
                "hit_rate_percent": float,
                "cache_size": int,
                "max_size": int
            }
        """
        
    def clear(self):
        """Clear the cache."""
`

**Utilisation :**

`python
from src.retrieval.retrieve import ResearchRetriever

# Avec caching activé (défaut)
retriever = ResearchRetriever(enable_cache=True, cache_maxsize=128)

# Première requête (cache miss)
results1 = retriever.retrieve("What is self-attention?", top_k=5)
# ⏱️ Time: ~0.14s

# Deuxième requête identique (cache hit)
results2 = retriever.retrieve("What is self-attention?", top_k=5)
# ⏱️ Time: ~0.00s (instantané!)

# Statistiques du cache
stats = retriever.get_cache_stats()
print(f"Hit rate: {stats['hit_rate_percent']}%")
# Hit rate: 100.0%

# Sans caching (désactiver)
retriever_no_cache = ResearchRetriever(enable_cache=False)
`

**Avantages :**

✅ **Performance** : Réponse instantanée pour requêtes répétées (~100x plus rapide)  
✅ **Efficacité** : Réduit la charge sur le modèle d'embeddings et ChromaDB  
✅ **Scalabilité** : Idéal pour applications en production avec trafic récurrent  
✅ **Transparence** : S'active/désactive facilement sans changer le code  
✅ **Statistiques** : Monitoring du hit rate et utilisation du cache  

**Stratégie LRU (Least Recently Used) :**

- Les requêtes les plus récentes sont gardées en cache
- Les anciennes requêtes sont évictées automatiquement
- Taille configurable (128 par défaut)
- Normalisation des requêtes (lowercase, trim) pour maximiser les hits

---

## 5. Métriques d'Évaluation

---

## 5. Métriques d'Évaluation

### 5.1 Métriques IR (Information Retrieval)

#### Precision@K
```
Precision@K = (Docs pertinents dans top-K) / K
```
Mesure la proportion de documents pertinents récupérés.

#### Recall@K
```
Recall@K = (Docs pertinents dans top-K) / (Total docs pertinents)
```
Mesure la capacité à trouver tous les documents pertinents.

#### F1@K
```
F1@K = 2 × (Precision × Recall) / (Precision + Recall)
```
Moyenne harmonique de Precision et Recall.

#### NDCG@K (Normalized Discounted Cumulative Gain)
```
DCG@K = Σ(i=1 to K) (rel_i / log2(i+1))
NDCG@K = DCG@K / IDCG@K
```
Prend en compte la position des documents pertinents.

#### MRR (Mean Reciprocal Rank)
```
MRR = (1/N) × Σ(i=1 to N) (1 / rank_i)
```
Moyenne de l'inverse du rang du premier document pertinent.

### 5.2 Résultats Obtenus

| Métrique | K=1 | K=3 | K=5 | K=10 |
|----------|-----|-----|-----|------|
| Precision | 100% | 33.3% | 20.0% | 10.0% |
| Recall | 100% | 100% | 100% | 100% |
| F1 | 100% | 50.0% | 33.3% | 18.2% |
| NDCG | 1.000 | 1.000 | 1.000 | 1.000 |

**MRR** : 1.000 (document pertinent toujours #1)

---

## 6. Troubleshooting

### 6.1 Problèmes Courants

#### Erreur : "GEMINI_API_KEY not found"
```bash
# Solution
echo "GEMINI_API_KEY=your_key" > .env
```

#### Erreur : "Module not found: sentence_transformers"
```bash
# Solution
pip install sentence-transformers
```

#### Erreur : ChromaDB "Collection not found"
```bash
# Solution : Réindexer
python src/indexing/build_index.py
```

#### Streamlit ne se lance pas
```bash
# Vérifier le port
netstat -ano | findstr :8501

# Changer le port
streamlit run app.py --server.port 8502
```

### 6.2 Performance Lente

**Symptômes** : Temps de réponse > 3s

**Solutions** :
1. Réduire top_k (5 → 3)
2. Vérifier la connexion Internet (Gemini API)
3. Utiliser un GPU pour les embeddings
4. Mettre en cache les embeddings fréquents

---

## 7. Optimisations

### 7.1 Optimisations Possibles

#### Chunking
- **Adaptif** : Ajuster chunk_size par section
- **Sémantique** : Couper sur les phrases complètes
- **Hiérarchique** : Préserver la structure document

#### Retrieval
- **Reranking** : Ajouter un modèle de reranking (Cross-Encoder)
- **Hybrid Search** : Combiner BM25 + Dense
- **Query Expansion** : Reformuler la query automatiquement

#### Génération
- **Few-shot** : Ajouter des exemples dans le prompt
- **Chain-of-Thought** : Demander un raisonnement étape par étape
- **Self-consistency** : Générer plusieurs réponses et voter

### 7.2 Scaling

**Pour corpus > 1000 documents** :

```python
# Indexation distribuée
from chromadb.config import Settings

client = chromadb.HttpClient(
    host="chromadb-server",
    port=8000,
    settings=Settings(allow_reset=False)
)

# Batch processing
for batch in chunked_corpus(BATCH_SIZE=10000):
    collection.upsert(batch)
```

**Caching** :

```python
from functools import lru_cache

@lru_cache(maxsize=1000)
def cached_retrieve(query: str, top_k: int) -> List[Dict]:
    return retriever.retrieve(query, top_k)
```

---

## 8. Références

### Articles Scientifiques

1. **Vaswani et al. (2017)** - Attention Is All You Need
2. **Karpukhin et al. (2020)** - Dense Passage Retrieval
3. **Lewis et al. (2020)** - Retrieval-Augmented Generation

### Documentation Technique

- [ChromaDB Docs](https://docs.trychroma.com/)
- [Sentence Transformers](https://www.sbert.net/)
- [LangChain Docs](https://python.langchain.com/)
- [Gemini API](https://ai.google.dev/docs)

---

**Dernière mise à jour** : Décembre 2024

