# Système RAG Multimodal — Documents Techniques et Normatifs

Ce projet correspond à la fiche de stage : pipeline complet d'extraction, indexation
et interrogation en langage naturel de documents PDF techniques (normes IEC,
recommandations UIT-T, manuels), avec restitution des figures/schémas/tableaux
pertinents — texte, figures ET tableaux sont cherchables en langage naturel,
100% en local (aucune clé API, aucune donnée envoyée à l'extérieur).

![Aperçu du projet MultiDocRAG](multi.png)

---

## 1. Arborescence du projet

```
MultiDocRAG/
├── requirements.txt          # Liste de tous les packages Python à installer
├── config.py                 # TOUS les paramètres réglables du projet
├── app.py                    # Interface de démonstration Streamlit (point d'entrée principal)
├── evaluate.py                # Script d'évaluation RAGAS
├── data/
│   ├── pdfs/                 # <-- METTEZ VOS PDF ICI
│   └── questions_reference.json  # (généré automatiquement pour l'évaluation)
├── outputs/
│   ├── figures/               # Figures extraites automatiquement (.png + figures_metadata.json)
│   └── chunks/                # (réservé si vous voulez sauvegarder les chunks en JSON)
├── vector_store/              # Base ChromaDB (créée et remplie automatiquement)
├── src/
│   ├── extraction.py          # Étape 1 : extraction texte + tableaux (PyMuPDF, pdfplumber)
│   ├── figure_extraction.py   # Étape 2 : extraction des figures, avec légende d'origine (OpenCV, PyMuPDF)
│   ├── chunking.py            # Étape 3 : découpage du texte en chunks
│   ├── embeddings.py          # Étape 4 : génération des embeddings (sentence-transformers)
│   ├── indexing.py            # Étape 5 : indexation dans ChromaDB
│   ├── query_rewrite.py       # Étape 6 : correction/clarification de la question (LLM léger)
│   ├── retrieval.py           # Étape 7 : recherche hybride dense + BM25
│   ├── generation.py          # Étape 8 : génération de la réponse par le LLM texte (Ollama/Mistral)
│   ├── figure_matching.py     # Étape 9 : association des figures pertinentes à une réponse texte
│   ├── vision_qa.py           # Interroge le CONTENU VISUEL d'une figure (modèle de vision Ollama)
│   ├── figure_search.py       # Trouve puis analyse LA figure correspondant à une question
│   ├── table_search.py        # Équivalent de figure_search.py, mais pour les tableaux
│   ├── structured_queries.py  # Questions de comptage/listage ("combien de figures ?") — réponse directe, sans LLM
│   ├── meta_handling.py       # Commandes de suivi (traduire/résumer) + questions sur l'assistant lui-même
│   ├── ollama_utils.py        # Wrapper centralisé pour TOUS les appels Ollama (gestion pannes + nettoyage LaTeX)
│   ├── chat_router.py         # Point d'entrée UNIQUE du chat : décide quel module traite chaque message
│   └── pipeline.py            # Orchestre extraction→retrieval→génération pour une question générale
└── scripts/
    ├── ingest.py               # Script CLI pour ingérer tous les PDF de data/pdfs/
    ├── caption_figures.py      # Légendage enrichi des figures par le modèle de vision (optionnel, lent)
    ├── ask_image.py            # Pose une question sur UNE image précise, en CLI
    ├── debug_figure_search.py  # Diagnostic : voir les scores de correspondance figure par figure
    └── inspect_db.py           # Inspecte le contenu de la base ChromaDB
```

---

## 2. Installation — étape par étape

### 2.1. Prérequis système
- Python 3.10+ (testé avec 3.13)
- Git
- Environ 8 Go d'espace disque libre (modèle d'embedding + 2 modèles Ollama)
- (Optionnel) [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki), pour l'OCR de secours sur les figures dont le texte n'est pas nativement extractible du PDF — voir §2.5

### 2.2. Créer un environnement virtuel Python
Cela évite que les packages du projet interfèrent avec d'autres projets Python sur votre machine.

```bash
cd MultiDocRAG
python -m venv venv

# Activer l'environnement :
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows (cmd/PowerShell)
```

### 2.3. Installer tous les packages Python
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
Cette commande installe automatiquement : PyMuPDF, pdfplumber, opencv-python, Pillow,
pytesseract, sentence-transformers, torch, chromadb, rank-bm25, ollama (client Python),
streamlit, ragas, datasets, python-dotenv.

⚠️ `torch` peut prendre du temps à s'installer (plusieurs centaines de Mo).

### 2.4. Installer Ollama et TÉLÉCHARGER LES 2 MODÈLES nécessaires
Ollama est un petit serveur qui fait tourner des LLM open-source sur votre machine.
Le projet utilise **deux modèles** distincts :
- `mistral` : LLM texte, pour rédiger les réponses générales, corriger les questions, etc.
- `qwen2.5vl` : modèle de **vision** (texte + image), pour analyser le contenu des figures/courbes.

```bash
# Linux / macOS :
curl -fsSL https://ollama.com/install.sh | sh

# Windows : téléchargez l'installeur sur https://ollama.com/download
```

Puis téléchargez les deux modèles (une seule fois) :
```bash
ollama pull mistral       # ~4 Go
ollama pull qwen2.5vl     # ~6 Go
```

Vérifiez que le serveur tourne et que les deux modèles sont bien listés :
```bash
ollama list
```

⚠️ **Important : lancez `ollama serve` dans un terminal DÉDIÉ, et laissez-le ouvert,
AVANT toute utilisation de l'application** (ingestion, chat, CLI...) :
```bash
ollama serve
```
Gardez ce terminal ouvert en arrière-plan pendant toute votre session de travail —
c'est ce serveur qui fait tourner les modèles. Sans lui, l'application reste
utilisable mais renvoie un message d'erreur clair au lieu de planter (voir
`src/ollama_utils.py`). Sur certaines installations, Ollama démarre automatiquement
en arrière-plan (icône dans la barre système) ; dans ce cas `ollama serve` répondra
que le port est déjà utilisé — c'est normal, le serveur tourne déjà.

### 2.5. (Optionnel) Installer Tesseract OCR
Sert uniquement de SECOURS pour les figures dont le texte (axes, légendes) n'est pas
extractible nativement du PDF (ex: figure scannée). Sans Tesseract, tout le reste
fonctionne normalement — seul ce secours est désactivé silencieusement.

- Windows : installez depuis https://github.com/UB-Mannheim/tesseract/wiki (chemin par
  défaut attendu : `C:\Program Files\Tesseract-OCR\tesseract.exe`, modifiable via
  `TESSERACT_CMD_PATH` dans `config.py`).
- Linux : `sudo apt install tesseract-ocr tesseract-ocr-fra`
- macOS : `brew install tesseract tesseract-lang`

---

## 3. Utilisation

### 3.1. Démarrer Ollama (à faire à CHAQUE session, en premier)
Avant toute autre commande — ingestion, chat, CLI — ouvrez un terminal dédié et lancez :
```bash
ollama serve
```
Laissez ce terminal ouvert en arrière-plan pendant toute votre session. Toutes les
commandes des étapes suivantes (ingestion, `streamlit run app.py`, `python -m
src...`) supposent qu'Ollama tourne déjà. Si le port est déjà utilisé, c'est
qu'Ollama tourne déjà en arrière-plan (ex: démarré automatiquement au démarrage de
Windows) — rien à faire de plus.

### 3.2. Ajouter vos documents
Placez vos fichiers PDF (normes, manuels, rapports) dans le dossier :
```
data/pdfs/
```

### 3.3. Lancer l'ingestion (extraction + indexation)
```bash
python scripts/ingest.py
```
Ce script va, pour chaque PDF :
1. Extraire le texte et les tableaux
2. Extraire les figures/schémas (avec leur légende d'origine et le texte réel de leur zone)
3. Découper le texte en chunks
4. Générer les embeddings et tout indexer dans ChromaDB
5. Indexer les figures/tableaux de façon "légère" (sans modèle de vision) pour qu'ils
   soient déjà cherchables en langage naturel juste après

La première exécution peut prendre du temps : téléchargement du modèle d'embedding
`BAAI/bge-m3` (~2 Go) puis génération des embeddings (plus long sur un PDF volumineux
sans GPU — comptez facilement 30 min+ pour un document de plusieurs centaines de pages
sur CPU seul).

Pour ajouter en plus des DESCRIPTIONS DE FIGURES générées par le modèle de vision
(plus précis pour la recherche en langage naturel, mais nettement plus lent — une
requête au modèle de vision par figure) :
```bash
python scripts/ingest.py --caption
```
ou lancez-le séparément plus tard, une fois l'ingestion de base terminée :
```bash
python scripts/caption_figures.py
```

### 3.4. Lancer l'interface graphique (recommandé)
```bash
streamlit run app.py
```
Une page web s'ouvre automatiquement (http://localhost:8501). Vous pouvez :
- Uploader des PDF directement depuis la barre latérale (avec la même option de
  légendage enrichi optionnel)
- Poser des questions en langage naturel : générales, sur une figure/courbe précise,
  sur un tableau, ou de comptage/listage ("combien de figures y a-t-il ?")
- Demander à traduire/résumer/reformuler la réponse précédente
- Voir la réponse, l'image ou le tableau associé, et les sources citées (document + page)

⚠️ Après avoir modifié un fichier dans `src/` ou `config.py`, redémarrez complètement
Streamlit (Ctrl+C puis `streamlit run app.py`) plutôt que de compter uniquement sur le
rechargement automatique — celui-ci ne recharge pas toujours fiablement toutes les
dépendances. Videz aussi la conversation ("🗑️ Effacer la conversation") pour ne pas
revoir d'anciennes réponses générées avec l'ancien code.

### 3.5. Tester en ligne de commande
```bash
# Question générale (RAG texte classique)
python -m src.pipeline "Quelle est la définition du paramètre S11 ?"

# Question routée automatiquement (texte / figure / tableau / comptage) — équivalent du chat
python -m src.chat_router "montre-moi la géométrie d'une antenne"

# Cibler directement une figure ou un tableau
python -m src.figure_search "courbe de rayonnement horizontal normalisé"
python -m src.table_search "tableau des classes d'installation"

# Poser une question libre sur UNE image précise
python -m scripts.ask_image outputs/figures/mon_fichier_p12_fig0.png "que montre cette courbe ?"
```

### 3.6. Évaluer le système avec RAGAS
```bash
python evaluate.py
```
Au premier lancement, un fichier `data/questions_reference.json` est généré
avec un exemple. Complétez-le avec vos propres questions/réponses de référence,
puis relancez le script pour obtenir les métriques (fidélité, pertinence, etc.).

---

## 4. Ordre logique du pipeline (pour bien comprendre le code)

Le chat (`app.py`) ne passe PAS directement par `pipeline.py` : chaque message
utilisateur est d'abord examiné par `chat_router.py`, qui décide quel module doit
répondre.

```
PDF (data/pdfs/*.pdf)
   │
   ▼
extraction.py         →  texte brut + tableaux, page par page
figure_extraction.py  →  images/schémas extraits, page par page (+ légende + texte réel)
   │
   ▼
chunking.py            →  texte découpé en petits morceaux ("chunks")
embeddings.py           →  chaque chunk (texte, légende de figure, tableau) → vecteur
indexing.py             →  tout est stocké dans ChromaDB (vector_store/)
   │
   │   (à ce stade, l'ingestion est terminée — le système est prêt à répondre)
   │
   ▼  [ pour chaque message utilisateur, dans app.py ]
chat_router.py — décide, dans cet ordre :
   │
   ├─ -1. Commande de suivi ("traduis", "résume")  → meta_handling.py
   ├─ -0.5. Question sur l'assistant lui-même       → meta_handling.py
   ├─  0. Comptage / listage générique              → structured_queries.py
   ├─  1. Intention visuelle + figure trouvée        → figure_search.py → vision_qa.py
   ├─  2. Intention visuelle + tableau trouvé         → table_search.py
   └─  3. Question générale (par défaut)              → pipeline.py
                                                            │
                                                            ▼
                                     query_rewrite.py → retrieval.py → generation.py → figure_matching.py
   │
   ▼
Tous les appels Ollama passent par ollama_utils.py (gestion des pannes +
nettoyage automatique d'éventuelle notation LaTeX mal formée dans la réponse)
   │
   ▼
app.py (Streamlit) → affiche la réponse, l'image/le tableau et les sources à l'utilisateur
```

---

## 5. Réglages utiles (`config.py`)

- `AUTO_CAPTION_ON_INGEST` : si `True`, lance le légendage enrichi par modèle de
  vision automatiquement à chaque `python scripts/ingest.py` (désactivé par défaut
  car lent — voir §3.2).
- `OCR_FALLBACK_ENABLED` / `TESSERACT_CMD_PATH` : active/configure l'OCR de secours
  sur les figures (voir §2.5).
- `FIGURE_MATCH_THRESHOLD` : score minimal de similarité pour qu'une figure/tableau
  soit considéré comme "trouvé" par une description en langage naturel.
- `VISION_MODEL_NAME` / `LLM_MODEL_NAME` : noms des modèles Ollama utilisés (doivent
  correspondre à ce que vous avez téléchargé avec `ollama pull`).
- `FIGURE_PADDING_PT`, `CAPTION_SEARCH_MARGIN_PT` : marges utilisées lors du
  recadrage des figures et de la recherche de leur légende d'origine.

---
