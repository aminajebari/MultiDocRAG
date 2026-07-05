"""
config.py
=========
Fichier de configuration CENTRAL du projet.
Toutes les valeurs modifiables (chemins, noms de modèles, paramètres)
sont regroupées ici pour éviter de les disperser dans le code.

Si un jour vous changez de modèle d'embedding ou de LLM,
c'est le SEUL fichier que vous avez besoin de modifier.
"""

import os
from pathlib import Path

# ------------------------------------------------------------------
# 1. CHEMINS DU PROJET
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

PDF_DIR = BASE_DIR / "data" / "pdfs"                  # PDF sources à indexer
FIGURES_DIR = BASE_DIR / "outputs" / "figures"        # figures extraites (images .png)
CHUNKS_DIR = BASE_DIR / "outputs" / "chunks"           # chunks texte au format JSON
VECTOR_STORE_DIR = BASE_DIR / "vector_store"           # base vectorielle Chroma (persistante)

# Créer les dossiers s'ils n'existent pas encore
for d in [PDF_DIR, FIGURES_DIR, CHUNKS_DIR, VECTOR_STORE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# 2. PARAMÈTRES DE CHUNKING
# ------------------------------------------------------------------
CHUNK_SIZE = 800          # nombre de caractères par chunk (approximatif)
CHUNK_OVERLAP = 150       # chevauchement entre chunks pour ne pas couper une idée en deux

# ------------------------------------------------------------------
# 3. MODÈLE D'EMBEDDING
# ------------------------------------------------------------------
# BAAI/bge-m3 = très bon modèle multilingue (français/anglais), mais plus lourd.
# Si votre machine est modeste, remplacez par : "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

# ------------------------------------------------------------------
# 4. BASE VECTORIELLE (ChromaDB)
# ------------------------------------------------------------------
COLLECTION_NAME = "documents_techniques"

# ------------------------------------------------------------------
# 5. RETRIEVAL HYBRIDE
# ------------------------------------------------------------------
TOP_K_DENSE = 5            # nombre de chunks renvoyés par la recherche dense (vectorielle)
TOP_K_SPARSE = 5           # nombre de chunks renvoyés par la recherche sparse (BM25)
TOP_K_FINAL = 5            # nombre de chunks gardés après fusion dense + sparse
HYBRID_ALPHA = 0.5         # pondération : 0 = 100% BM25, 1 = 100% dense, 0.5 = équilibré

# ------------------------------------------------------------------
# 6. LLM DE GÉNÉRATION
# ------------------------------------------------------------------
# On utilise Ollama (serveur local léger) avec Mistral-7B.
# Avant de lancer le projet : `ollama pull mistral` (voir README.md)
LLM_PROVIDER = "ollama"          # "ollama" ou "transformers"
LLM_MODEL_NAME = "mistral"       # nom du modèle tel qu'enregistré dans Ollama
LLM_TEMPERATURE = 0.2            # basse température = réponses plus factuelles, moins créatives

# ------------------------------------------------------------------
# 7. FIGURES
# ------------------------------------------------------------------
MIN_FIGURE_WIDTH = 100     # largeur minimale (pixels) pour qu'une zone soit considérée figure
MIN_FIGURE_HEIGHT = 100    # hauteur minimale (pixels) idem
