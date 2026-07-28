"""
scripts/ingest.py
==================
SCRIPT PRINCIPAL D'INGESTION.

Il exécute, pour chaque PDF trouvé :
    1. Extraction du texte + tableaux   (src/extraction.py)
    2. Extraction des figures           (src/figure_extraction.py)
    3. Chunking du texte                (src/chunking.py)
    4. Indexation dans ChromaDB         (src/indexing.py)
    5. Indexation LÉGÈRE des figures (NOUVEAU, toujours actif, rapide) —
       utilise la légende d'origine + le texte réel/OCR déjà extraits,
       SANS appeler le modèle de vision. Rend "montre-moi l'image de..."
       utilisable immédiatement après une ingestion de base.
    6. (OPTIONNEL, désactivé par défaut) Légendage ENRICHI par modèle de
       vision (scripts/caption_figures.py) — plus précis mais lent, à lancer
       séparément si besoin : `python scripts/ingest.py --caption`

Usage :
    python scripts/ingest.py              # rapide, figures cherchables quand même
    python scripts/ingest.py --caption    # + légendage enrichi par modèle de vision
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import PDF_DIR, FIGURES_DIR, AUTO_CAPTION_ON_INGEST
from src.extraction import extract_document
from src.figure_extraction import extract_all_figures
from src.chunking import chunk_document
from src.indexing import index_chunks


def index_figures_lightweight(all_figures_metadata: list[dict]) -> None:
    """
    Indexe chaque figure comme chunk "figure_caption" cherchable, en utilisant
    UNIQUEMENT ce qui a déjà été extrait par figure_extraction.py (légende
    d'origine trouvée par motif régulier + texte réel/OCR de la zone) — donc
    SANS appeler le modèle de vision. Rapide (juste des embeddings), même sur
    un PDF avec des centaines de figures.

    Si caption_figures.py est lancé plus tard, il ENRICHIT ces mêmes chunks
    (même chunk_id -> upsert) avec une vraie description générée par le
    modèle de vision, sans dupliquer.
    """
    if not all_figures_metadata:
        return

    chunks = []
    for fig in all_figures_metadata:
        caption = fig.get("caption", "")
        text_in_figure = fig.get("text_in_figure", "")
        # Texte indexé = ce qu'on a de mieux SANS modèle de vision : la légende
        # d'origine du document + le texte réel/OCR trouvé dans la zone.
        combined = " ".join(filter(None, [caption, text_in_figure]))
        if not combined.strip():
            combined = f"Figure page {fig['page_number']} (sans légende détectée)"

        chunks.append({
            "chunk_id": f"{Path(fig['figure_path']).stem}_caption",
            "text": f"[Figure : {combined}]",
            "source": fig["source"],
            "page_number": fig["page_number"],
            "type": "figure_caption",
            "figure_path": fig["figure_path"],
            "original_caption": caption,
            "text_in_figure": text_in_figure,
        })

    print(f"-> Indexation légère de {len(chunks)} figures (sans modèle de vision)...")
    index_chunks(chunks)


def ingest_all_pdfs(run_vision_captioning: bool = None):
    if run_vision_captioning is None:
        run_vision_captioning = AUTO_CAPTION_ON_INGEST

    pdf_files = list(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"Aucun PDF trouvé dans {PDF_DIR}. Placez vos fichiers .pdf dans ce dossier puis relancez.")
        return

    all_figures_metadata = []

    for pdf_path in pdf_files:
        print(f"\n=== Traitement de {pdf_path.name} ===")

        print("-> Extraction du texte et des tableaux...")
        extracted = extract_document(str(pdf_path))

        print("-> Extraction des figures/schémas...")
        figures = extract_all_figures(str(pdf_path), pdf_path.name)
        all_figures_metadata.extend(figures)
        print(f"   {len(figures)} figures extraites.")

        print("-> Découpage en chunks...")
        chunks = chunk_document(extracted)
        print(f"   {len(chunks)} chunks créés.")

        print("-> Indexation dans ChromaDB...")
        index_chunks(chunks)

    metadata_path = FIGURES_DIR / "figures_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(all_figures_metadata, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Extraction terminée. {len(pdf_files)} PDF traités, "
          f"{len(all_figures_metadata)} figures au total (métadonnées -> {metadata_path}).")

    # Indexation légère TOUJOURS active (rapide, pas de modèle de vision)
    index_figures_lightweight(all_figures_metadata)
    print("✅ Figures cherchables en langage naturel (recherche de base).")

    if run_vision_captioning:
        print("\n=== Légendage enrichi par modèle de vision (plus lent, plus précis) ===")
        try:
            from scripts.caption_figures import caption_all_figures
            caption_all_figures()
        except Exception as e:
            print(f"⚠️ Légendage enrichi échoué : {e}")
            print("   Vérifiez que le modèle de vision est installé (`ollama pull qwen2.5vl`).")
    else:
        print("ℹ️  Légendage enrichi par modèle de vision non lancé (plus lent). "
              "Pour l'activer : python scripts/ingest.py --caption")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingestion des PDF (extraction + indexation)")
    parser.add_argument("--caption", action="store_true",
                         help="Inclure le légendage enrichi par modèle de vision (plus lent)")
    args = parser.parse_args()

    ingest_all_pdfs(run_vision_captioning=True if args.caption else None)
