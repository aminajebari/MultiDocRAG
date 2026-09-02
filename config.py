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

# CORRECTIF (Windows « Application Control ») : sur certaines machines, Smart
# App Control / WDAC bloque la DLL native de grpc, et `import chromadb`
# plante car ChromaDB importe sans condition l'exporteur OpenTelemetry
# OTLP/gRPC. config.py étant importé en tout premier, on installe ici (avant
# tout import de chromadb) un stub inoffensif — sans aucun effet si grpc se
# charge normalement. Détail : src/_grpc_shim.py.
try:
    from src import _grpc_shim  # noqa: F401
except Exception:
    pass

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
# Surchargeable par variable d'environnement (utile en conteneur Docker :
# la valeur est alors pilotée depuis docker-compose.yml / .env, sans éditer
# ce fichier). Le défaut reste BAAI/bge-m3 (multilingue : FR / EN / arabe).
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")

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
# Surchargeable par variable d'environnement (piloté depuis docker-compose.yml
# en conteneur). Doit correspondre à un modèle réellement téléchargé côté
# Ollama (`ollama pull <nom>`).
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "mistral")
LLM_TEMPERATURE = 0.2
# CORRECTIF (latence) : sans plafond, le modèle génère parfois des réponses
# bien plus longues que nécessaire (le temps de génération est ~proportionnel
# au nombre de tokens produits, le facteur dominant de la latence totale sur
# un LLM local CPU/GPU limité). Sert de garde-fou dur en complément des
# consignes de concision déjà données dans les prompts.
LLM_NUM_PREDICT = 500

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
VISION_MODEL_NAME = os.environ.get("VISION_MODEL_NAME", "qwen2.5vl")  # surchargeable (Docker)
VISION_NUM_PREDICT = 400  # voir LLM_NUM_PREDICT — les réponses sur figure doivent rester ciblées

FIGURE_MATCH_THRESHOLD = 0.15
# CORRECTIF (routage tableau/figure) : chat_router.py ne tentait la recherche
# de figure/tableau QUE si le message contenait un mot-clé visuel explicite
# ("figure", "tableau", "montre"...). Or une vraie question sur le CONTENU
# d'un tableau ("Décrire le processus de l'Exposure metrics validity...") n'a
# aucune raison de contenir un tel mot — elle ne déclenchait donc jamais la
# recherche, et aucun tableau n'était jamais affiché. On tente maintenant
# TOUJOURS la recherche figure/tableau, avec un seuil plus strict que
# FIGURE_MATCH_THRESHOLD quand aucune intention visuelle explicite n'a été
# détectée, pour éviter d'attacher une figure/tableau à une question générale
# qui n'y est que vaguement apparentée.
# Calibré empiriquement : sur ce corpus (dominé à 95% par un seul document,
# IEC 62232), une question générale SANS AUCUN rapport avec une figure/tableau
# obtient quand même un score de 0,41 à 0,50 contre le meilleur figure/tableau
# du corpus (simple proximité thématique de surface) ; les vraies
# correspondances observées se situent entre 0,53 et 0,74. 0,55 reste
# au-dessus du "bruit" mesuré tout en gardant une marge de sécurité.
FIGURE_MATCH_THRESHOLD_STRICT = 0.55

# ------------------------------------------------------------------
# 9. OCR DE SECOURS (uniquement pour les figures, PAS pour le document entier)
# ------------------------------------------------------------------
# CORRECTIF (conformité fiche de stage) : la fiche de stage demande un pipeline
# d'extraction "sans recours à l'OCR" (PyMuPDF/pdfplumber/OpenCV uniquement).
# L'extraction PRINCIPALE (texte, tableaux — voir extraction.py) n'a jamais
# utilisé l'OCR. Ce flag ne concerne QUE le texte à l'intérieur des figures/
# schémas (axes, étiquettes) quand il n'est pas nativement extractible du PDF —
# c'était activé par défaut, ce qui contredisait la fiche. Désactivé par défaut
# désormais ; reste disponible en secours optionnel si besoin (PDF scanné).
OCR_FALLBACK_ENABLED = False
OCR_MIN_REAL_TEXT_LENGTH = 30
TESSERACT_CMD_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# Langues passées à Tesseract (format "xxx+yyy"). Chaque code doit avoir son
# pack installé (ex: tesseract-ocr-ara pour "ara"). Ajoutez "ara" si vous
# ingérez des figures/schémas arabes SCANNÉS dont le texte n'est pas
# nativement extractible du PDF. Surchargeable par variable d'environnement
# (l'image Docker fournie installe déjà les packs eng+fra+ara).
OCR_LANGUAGES = os.environ.get("OCR_LANGUAGES", "eng+fra")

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
