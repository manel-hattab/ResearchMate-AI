# Analyse du Corpus - ResearchMate AI

## Vue d ensemble du projet

**Projet** : ResearchMate AI - Assistant intelligent de recherche scientifique  
**Technologie** : RAG (Retrieval-Augmented Generation)  
**Phase actuelle** : Preparation avant chunking  
**Date d analyse** : 17 decembre 2026

---

## 📚 Corpus scientifique

Le corpus contient **3 articles scientifiques** originaux et evalues par les pairs :

1. **Attention Is All You Need** - Vaswani et al., NeurIPS 2017
2. **Dense Passage Retrieval for Open-Domain Question Answering** - Karpukhin et al., EMNLP 2020
3. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** - Lewis et al., NeurIPS 2020

---

## 📊 Statistiques globales du corpus

### Volumetrie

| Metrique | Valeur |
|----------|--------|
| **Caracteres totaux** | 167,312 |
| **Mots totaux** | ~23,159 |
| **Tokens estimes** | ~41,826 |
| **Sections totales** | 78 |
| **Paragraphes totaux** | 342 |
| **Lignes de tableau** | 136 |

### Estimation chunking

| Parametre | Valeur |
|-----------|--------|
| **Chunk size prevu** | 1,000 caracteres |
| **Chunk overlap prevu** | 200 caracteres |
| **Nombre de chunks attendus** | ~208 |
| **Taille moyenne chunk** | ~201 tokens |

---

## 📄 Statistiques par document

### 1. Attention Is All You Need

| Metrique | Valeur |
|----------|--------|
| **Caracteres** | 43,398 |
| **Tokens estimes** | 10,849 |
| **Lignes** | 278 |
| **Sections (H2)** | 25 |
| **Paragraphes** | 104 |
| **Longueur moy. paragraphe** | 415 caracteres |
| **Longueur min paragraphe** | 11 caracteres |
| **Longueur max paragraphe** | 9,283 caracteres |
| **Lignes de tableau** | 43 |
| **Chunks attendus** | ~54 |
| **Proportion du corpus** | 25.9% |

---

### 2. Dense Passage Retrieval

| Metrique | Valeur |
|----------|--------|
| **Caracteres** | 60,895 |
| **Tokens estimes** | 15,223 |
| **Lignes** | 351 |
| **Sections (H2)** | 27 |
| **Paragraphes** | 131 |
| **Longueur moy. paragraphe** | 462 caracteres |
| **Longueur min paragraphe** | 11 caracteres |
| **Longueur max paragraphe** | 4,899 caracteres |
| **Lignes de tableau** | 52 |
| **Chunks attendus** | ~76 |
| **Proportion du corpus** | 36.4% |

---

### 3. RAG NeurIPS 2020

| Metrique | Valeur |
|----------|--------|
| **Caracteres** | 63,019 |
| **Tokens estimes** | 15,754 |
| **Lignes** | 309 |
| **Sections (H2)** | 26 |
| **Paragraphes** | 107 |
| **Longueur moy. paragraphe** | 586 caracteres |
| **Longueur min paragraphe** | 9 caracteres |
| **Longueur max paragraphe** | 4,154 caracteres |
| **Lignes de tableau** | 41 |
| **Chunks attendus** | ~78 |
| **Proportion du corpus** | 37.7% |

---

## 🔍 Observations cles

### Points positifs

1. **Extraction reussie** : Les 3 PDF ont ete extraits avec succes via Docling
2. **Structure preservee** : Titres Markdown (H2), tableaux et paragraphes bien identifies
3. **Qualite elevee** : Aucun caractere de remplacement detecte
4. **Nettoyage valide** : Comparaison binaire confirme l integrite des fichiers
5. **Metadonnees sauvegardees** : JSON avec informations source, pages, dates de traitement
6. **Corpus equilibre** : Les 3 documents ont des tailles similaires (43K, 60K, 63K caracteres)

### Points d attention

1. **Heterogeneite des paragraphes** :
   - Paragraphes tres courts : 9-11 caracteres (probablement titres isoles)
   - Paragraphes tres longs : jusqu a 9,283 caracteres (risque de chunks mal decoupes)

2. **Distribution equilibree** :
   - RAG NeurIPS : 37.7% du corpus
   - DPR : 36.4% du corpus
   - Attention : 25.9% du corpus
   - Repartition plus homogene qu avant

3. **Tableaux nombreux** :
   - 136 lignes de tableau au total
   - Risque de decoupage au milieu d un tableau pendant le chunking
   - Necessite une strategie de preservation des tableaux

4. **Un paragraphe tres long** :
   - Le paragraphe max atteint 9,283 caracteres (9x la taille chunk prevue)
   - Peut necessiter des ajustements du chunk_size

---

## 🚀 Recommandations pour le chunking

### Parametres initiaux valides

Les parametres `chunk_size=1000` et `chunk_overlap=200` sont appropries pour ce corpus :
- Taille moyenne de chunk attendue : ~201 tokens
- Compatible avec le modele d embeddings `intfloat/multilingual-e5-base` (limite : 512 tokens)
- Overlap de 20% permet une bonne continuite contextuelle

### Strategies a implementer

1. **Respect des separateurs semantiques** :
   - Privilegier les coupures sur les doubles sauts de ligne
   - Eviter de couper au milieu d une phrase
   - RecursiveCharacterTextSplitter supporte cela nativement

2. **Gestion des tableaux** :
   - Detecter les blocs de tableau (lignes commencant par `|`)
   - Essayer de garder les tableaux entiers dans un chunk
   - Si trop grand, decouper par lignes de tableau

3. **Preservation des titres** :
   - Inclure le titre de section (H2) dans chaque chunk de cette section
   - Facilite la comprehension du contexte lors du retrieval

4. **Metadonnees a conserver pour chaque chunk** :
   - `document_id` : nom du document source
   - `document_title` : titre de l article
   - `section` : titre de la section H2
   - `chunk_index` : numero du chunk dans le document
   - `page_estimate` : estimation de la page source (optionnel)

---

## ✅ Validation de la phase pre-chunking

### Travail accompli

| Etape | Statut | Fichiers concernes |
|-------|--------|-------------------|
| **Extraction PDF** | Complete | `src/ingestion/save_documents.py` |
| **Documents processes** | Valides | `data/processed/*.md` (3 fichiers) |
| **Analyse qualite** | Completee | `src/preprocessing/analyze_documents.py` |
| **Nettoyage** | Valide | `src/preprocessing/clean_documents.py` |
| **Documents nettoyes** | Valides | `data/cleaned/*.md` (3 fichiers, identiques) |
| **Metadonnees** | Creees | `data/metadata/*.json` (3 fichiers) |
| **Analyse statistique** | Completee | `src/preprocessing/corpus_statistics.py` |
| **Reduction corpus** | Effectuee | Self-RAG supprime (trop volumineux) |

### Resultat de la comparaison binaire

Tous les fichiers de `data/processed/` sont **strictement identiques** a ceux de `data/cleaned/` :
- attention_is_all_you_need.md : identique
- dense_passage_retrieval.md : identique
- rag_neurips_2020.md : identique

**Conclusion** : Aucun nettoyage n etait necessaire, l extraction Docling a produit des documents deja propres.

---

## 🎯 Prochaine etape : Chunking

Le corpus est maintenant **pret pour le chunking**. Les elements en place :

1. 3 documents nettoyes et valides (~167K caracteres, ~42K tokens)
2. Metadonnees structurees disponibles
3. Statistiques du corpus analysees
4. Parametres de chunking dimensionnes (~208 chunks attendus)
5. Corpus equilibre et de taille raisonnable
6. `requirements.txt` a completer (non bloquant)
7. `.env.example` a creer (non bloquant)

### Outils a installer pour le chunking

```bash
pip install langchain-text-splitters
```

### Module a creer

- `src/preprocessing/chunk_documents.py` ou
- `src/chunking/chunk_documents.py` (nouveau module dedie)

---

## 📝 Notes methodologiques

Cette analyse suit une approche pedagogique et methodique conforme aux exigences d un projet universitaire :

1. **Validation progressive** : chaque etape validee avant de passer a la suivante
2. **Tracabilite** : metadonnees et analyses sauvegardees
3. **Reproductibilite** : scripts reutilisables et documentes
4. **Approche scientifique** : analyse quantitative avant decisions de parametrage
5. **Documentation continue** : chaque phase documentee pour le rapport final
6. **Ajustements justifies** : suppression de Self-RAG pour obtenir un corpus equilibre

---

**Document genere le** : 17 decembre 2026  
**Projet** : ResearchMate AI - RAG classique  
**Phase** : Pre-chunking (completee)  
**Corpus final** : 3 articles scientifiques (~42K tokens)
