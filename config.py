"""
config.py
=========
Fichier de configuration CENTRAL du projet.
Toutes les valeurs modifiables (chemins, noms de modèles, paramètres)
sont regroupées ici pour éviter de les disperser dans le code.
"""

import os
import sys
from pathlib import Path

# CORRECTIF (Windows) : la console Windows utilise par défaut l'encodage
# cp1252, qui ne sait pas afficher les emojis (⚠️, 📁...) ni certains
# caractères accentués français utilisés dans les messages du projet. Sans ce
# correctif, un simple print() avec ces caractères fait planter le script
# (UnicodeEncodeError) — y compris DANS un bloc except, masquant l'erreur
# réelle. config.py est importé en tout premier partout dans le projet, donc
# c'est le point unique le plus fiable pour appliquer ce correctif.
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# ------------------------------------------------------------------
# 1. CHEMINS DU PROJET
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

PDF_DIR = BASE_DIR / "data" / "pdfs"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
CHUNKS_DIR = BASE_DIR / "outputs" / "chunks"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

for d in [PDF_DIR, FIGURES_DIR, CHUNKS_DIR, VECTOR_STORE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# 2. PARAMÈTRES DE CHUNKING
# ------------------------------------------------------------------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# ------------------------------------------------------------------
# 3. MODÈLE D'EMBEDDING
# ------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

# ------------------------------------------------------------------
# 4. BASE VECTORIELLE (ChromaDB)
# ------------------------------------------------------------------
COLLECTION_NAME = "documents_techniques"

# ------------------------------------------------------------------
# 5. RETRIEVAL HYBRIDE
# ------------------------------------------------------------------
TOP_K_DENSE = 5
TOP_K_SPARSE = 5
TOP_K_FINAL = 5
HYBRID_ALPHA = 0.5

# ------------------------------------------------------------------
# 6. LLM DE GÉNÉRATION
# ------------------------------------------------------------------
LLM_PROVIDER = "ollama"
LLM_MODEL_NAME = "mistral"
LLM_TEMPERATURE = 0.2

# ------------------------------------------------------------------
# 7. FIGURES
# ------------------------------------------------------------------
MIN_FIGURE_WIDTH = 100
MIN_FIGURE_HEIGHT = 100
FIGURE_PADDING_PT = 25
CAPTION_SEARCH_MARGIN_PT = 70

# ------------------------------------------------------------------
# 8. MODÈLE DE VISION (pour interroger le CONTENU des figures/images)
# ------------------------------------------------------------------
VISION_MODEL_NAME = "qwen2.5vl"

FIGURE_MATCH_THRESHOLD = 0.15

# ------------------------------------------------------------------
# 9. OCR DE SECOURS (uniquement pour les figures, PAS pour le document entier)
# ------------------------------------------------------------------
OCR_FALLBACK_ENABLED = True
OCR_MIN_REAL_TEXT_LENGTH = 30
TESSERACT_CMD_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ------------------------------------------------------------------
# 10. LÉGENDAGE AUTOMATIQUE DES FIGURES À L'INGESTION (NOUVEAU)
# ------------------------------------------------------------------
# Le légendage (modèle de vision + OCR sur CHAQUE figure) est l'étape la plus
# lente de l'ingestion sur une machine sans GPU — surtout sur un PDF volumineux
# avec de nombreuses figures. Par défaut, on ne le lance PLUS automatiquement
# à chaque ingestion : l'ingestion est donc beaucoup plus rapide.
#
# Pour rendre les figures cherchables en langage naturel (src/figure_search.py),
# lancez `python scripts/caption_figures.py` séparément, quand vous en avez
# vraiment besoin — ou passez `python scripts/ingest.py --caption` pour le
# faire en une seule commande comme avant.
AUTO_CAPTION_ON_INGEST = False
