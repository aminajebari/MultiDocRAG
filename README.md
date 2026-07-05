# Système RAG Multimodal — Documents Techniques et Normatifs

Ce projet correspond à la fiche de stage : pipeline complet d'extraction, indexation
et interrogation en langage naturel de documents PDF techniques (normes IEC,
recommandations UIT-T, manuels), avec restitution des figures/schémas pertinents.

---

## 1. Arborescence du projet

```
rag_multimodal_project/
├── requirements.txt          # Liste de tous les packages Python à installer
├── config.py                 # TOUS les paramètres réglables du projet
├── app.py                    # Interface de démonstration Streamlit
├── evaluate.py                # Script d'évaluation RAGAS
├── data/
│   ├── pdfs/                 # <-- METTEZ VOS PDF ICI
│   └── questions_reference.json  # (généré automatiquement pour l'évaluation)
├── outputs/
│   ├── figures/               # Figures extraites automatiquement (.png)
│   └── chunks/                # (réservé si vous voulez sauvegarder les chunks en JSON)
├── vector_store/              # Base ChromaDB (créée et remplie automatiquement)
├── src/
│   ├── extraction.py          # Étape 1 : extraction texte + tableaux (PyMuPDF, pdfplumber)
│   ├── figure_extraction.py   # Étape 2 : extraction des figures (OpenCV, PyMuPDF)
│   ├── chunking.py            # Étape 3 : découpage du texte en chunks
│   ├── embeddings.py          # Étape 4 : génération des embeddings (sentence-transformers)
│   ├── indexing.py            # Étape 5 : indexation dans ChromaDB
│   ├── retrieval.py           # Étape 6 : recherche hybride dense + BM25
│   ├── generation.py          # Étape 7 : génération de la réponse par le LLM (Ollama/Mistral)
│   └── figure_matching.py     # Étape 8 : association des figures pertinentes
└── scripts/
    └── ingest.py               # Script CLI pour ingérer tous les PDF de data/pdfs/
```

---

## 2. Installation — étape par étape

### 2.1. Prérequis système
- Python 3.10 ou 3.11 (recommandé)
- Git
- Environ 5 Go d'espace disque libre (modèles d'embedding + LLM)
- (Optionnel mais recommandé) Docker, si vous préférez Qdrant à ChromaDB

### 2.2. Créer un environnement virtuel Python
Cela évite que les packages du projet interfèrent avec d'autres projets Python sur votre machine.

```bash
cd rag_multimodal_project
python3 -m venv venv

# Activer l'environnement :
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 2.3. Installer tous les packages Python
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
Cette commande installe automatiquement : PyMuPDF, pdfplumber, opencv-python, Pillow,
sentence-transformers, torch, chromadb, rank-bm25, langchain, ollama (client Python),
streamlit, ragas, datasets, python-dotenv.

⚠️ `torch` peut prendre du temps à s'installer (plusieurs centaines de Mo).

### 2.4. Installer Ollama (pour faire tourner Mistral-7B en local, gratuitement)
Ollama est un petit serveur qui fait tourner des LLM open-source sur votre machine.

```bash
# Linux / macOS :
curl -fsSL https://ollama.com/install.sh | sh

# Windows : téléchargez l'installeur sur https://ollama.com/download
```

Ensuite, téléchargez le modèle Mistral (une seule fois, ~4 Go) :
```bash
ollama pull mistral
```

Vérifiez que le serveur tourne (il se lance normalement tout seul) :
```bash
ollama list
```

> 💡 Si votre machine n'a pas assez de RAM/GPU pour Mistral-7B, vous pouvez utiliser
> un modèle encore plus léger : `ollama pull mistral:7b-instruct-q4_0` (version quantifiée,
> plus rapide, un peu moins précise) et adapter `LLM_MODEL_NAME` dans `config.py`.

### 2.5. (Optionnel) Utiliser Qdrant au lieu de ChromaDB
Si votre encadrant préfère Qdrant :
```bash
docker run -p 6333:6333 qdrant/qdrant
```
puis remplacez le contenu de `src/indexing.py` par l'équivalent `qdrant-client`
(la logique reste la même : ajouter des vecteurs, puis les interroger).

---

## 3. Utilisation

### 3.1. Ajouter vos documents
Placez vos fichiers PDF (normes, manuels, rapports) dans le dossier :
```
data/pdfs/
```

### 3.2. Lancer l'ingestion (extraction + indexation)
```bash
python scripts/ingest.py
```
Ce script va, pour chaque PDF :
1. Extraire le texte et les tableaux
2. Extraire les figures/schémas
3. Découper le texte en chunks
4. Générer les embeddings et les indexer dans ChromaDB

La première exécution peut prendre quelques minutes (téléchargement du modèle
d'embedding `BAAI/bge-m3` depuis Hugging Face, ~2 Go).

### 3.3. Tester en ligne de commande
```bash
python -m src.pipeline "Quelle est la définition du paramètre S11 ?"
```

### 3.4. Lancer l'interface graphique
```bash
streamlit run app.py
```
Une page web s'ouvre automatiquement (http://localhost:8501). Vous pouvez :
- Uploader des PDF directement depuis l'interface
- Poser des questions en langage naturel
- Voir la réponse, les sources citées (document + page) et les figures associées

### 3.5. Évaluer le système avec RAGAS
```bash
python evaluate.py
```
Au premier lancement, un fichier `data/questions_reference.json` est généré
avec un exemple. Complétez-le avec vos propres questions/réponses de référence,
puis relancez le script pour obtenir les métriques (fidélité, pertinence, etc.).

---

## 4. Ordre logique du pipeline (pour bien comprendre le code)

```
PDF (data/pdfs/*.pdf)
   │
   ▼
extraction.py        →  texte brut + tableaux, page par page
figure_extraction.py →  images/schémas extraits, page par page
   │
   ▼
chunking.py           →  texte découpé en petits morceaux ("chunks")
   │
   ▼
embeddings.py          →  chaque chunk transformé en vecteur numérique
   │
   ▼
indexing.py            →  chunks + vecteurs stockés dans ChromaDB (vector_store/)
   │
   │   (à ce stade, l'ingestion est terminée — le système est prêt à répondre)
   │
   ▼  [ pour chaque question posée par l'utilisateur ]
retrieval.py           →  recherche hybride (dense + BM25) des chunks pertinents
generation.py          →  le LLM rédige une réponse à partir de ces chunks
figure_matching.py     →  les figures des mêmes pages sont associées à la réponse
   │
   ▼
pipeline.py             →  orchestre les 3 étapes ci-dessus, retourne le résultat final
app.py (Streamlit)      →  affiche tout à l'utilisateur
```

---

## 5. Pistes d'amélioration (pour la suite du stage)

- Remplacer le matching de figures "par page" (heuristique simple) par un matching
  basé sur l'embedding des légendes de figures (plus précis).
- Ajouter un cache pour éviter de ré-indexer un PDF déjà traité.
- Ajouter une étape de reranking (ex: cross-encoder) après le retrieval hybride.
- Dockeriser l'ensemble de l'application pour faciliter le déploiement.
