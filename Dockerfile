# syntax=docker/dockerfile:1
# ============================================================================
# Image de l'application RAG multimodale (extraction + indexation + chat).
# Le LLM texte et le modèle de vision NE tournent PAS ici : ils sont servis
# par le conteneur `ollama` (voir docker-compose.yml).
#
# Base Debian bookworm (et non trixie) : noms de paquets système stables et
# testés (tesseract, libGL pour OpenCV...).
# ============================================================================
FROM python:3.13-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # bge-m3 (~2,3 Go) est mis en cache ici -> monté sur un volume nommé pour
    # ne pas le retélécharger à chaque recréation du conteneur.
    HF_HOME=/root/.cache/huggingface \
    # L'app parle à Ollama par le réseau Compose, pas en localhost.
    OLLAMA_HOST=http://ollama:11434

# --- Dépendances système ---
#  tesseract-ocr(+fra +ara) : OCR de secours sur les figures (config OCR_*) —
#                             le pack arabe est inclus pour les figures arabes scannées
#  libgl1 / libglib2.0-0 / libsm6 / libxext6 : requis par opencv-python
#  libgomp1 : OpenMP, requis par torch
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-fra \
        tesseract-ocr-ara \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- PyTorch en version CPU d'abord ---
# Sans l'index dédié, `pip install torch` récupère le build CUDA (~2,5 Go de
# wheels + libs GPU inutiles ici). L'index CPU officiel donne une image bien
# plus légère et « déployable n'importe où » (pas de driver NVIDIA requis).
RUN pip install --upgrade pip \
    && pip install "torch>=2.6.0" --index-url https://download.pytorch.org/whl/cpu

# --- Reste des dépendances Python ---
# Copié seul d'abord pour profiter du cache de couches Docker (les deps ne
# sont réinstallées que si requirements.txt change).
COPY requirements.txt .
RUN pip install -r requirements.txt

# --- Code de l'application ---
COPY . .

EXPOSE 8501

# Streamlit expose un endpoint de santé dédié (urlopen lève une exception si
# le service répond autre chose qu'un 2xx -> healthcheck en échec).
HEALTHCHECK --interval=15s --timeout=5s --start-period=45s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
