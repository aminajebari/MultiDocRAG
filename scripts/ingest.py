"""
scripts/ingest.py
==================
SCRIPT PRINCIPAL D'INGESTION.
C'est le premier script à lancer une fois vos PDF placés dans data/pdfs/.

Il exécute, pour chaque PDF trouvé :
    1. Extraction du texte + tableaux   (src/extraction.py)
    2. Extraction des figures           (src/figure_extraction.py)
    3. Chunking du texte                (src/chunking.py)
    4. Indexation dans ChromaDB         (src/indexing.py)

Usage :
    python scripts/ingest.py
"""

import sys
import json
from pathlib import Path

# permet d'importer les modules "src.xxx" et "config" même en lançant
# ce script depuis le dossier scripts/
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import PDF_DIR, FIGURES_DIR
from src.extraction import extract_document
from src.figure_extraction import extract_all_figures
from src.chunking import chunk_document
from src.indexing import index_chunks


def ingest_all_pdfs():
    pdf_files = list(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"Aucun PDF trouvé dans {PDF_DIR}. Placez vos fichiers .pdf dans ce dossier puis relancez.")
        return

    all_figures_metadata = []

    for pdf_path in pdf_files:
        print(f"\n=== Traitement de {pdf_path.name} ===")

        # 1. Extraction texte + tableaux
        print("-> Extraction du texte et des tableaux...")
        extracted = extract_document(str(pdf_path))

        # 2. Extraction des figures
        print("-> Extraction des figures/schémas...")
        figures = extract_all_figures(str(pdf_path), pdf_path.name)
        all_figures_metadata.extend(figures)
        print(f"   {len(figures)} figures extraites.")

        # 3. Chunking
        print("-> Découpage en chunks...")
        chunks = chunk_document(extracted)
        print(f"   {len(chunks)} chunks créés.")

        # 4. Indexation
        print("-> Indexation dans ChromaDB...")
        index_chunks(chunks)

    # Sauvegarder les métadonnées de TOUTES les figures pour le matching ultérieur
    metadata_path = FIGURES_DIR / "figures_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(all_figures_metadata, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Ingestion terminée. {len(pdf_files)} PDF traités, "
          f"{len(all_figures_metadata)} figures au total (métadonnées -> {metadata_path}).")


if __name__ == "__main__":
    ingest_all_pdfs()
