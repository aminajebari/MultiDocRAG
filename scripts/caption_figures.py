"""
scripts/caption_figures.py
============================
Génère automatiquement une LÉGENDE (description textuelle) pour chaque figure
déjà extraite (voir outputs/figures/figures_metadata.json), et indexe cette
légende dans ChromaDB comme un chunk normal (type "figure_caption").

Pourquoi ?
----------
Une fois indexées comme texte, les figures deviennent "cherchables" : si vous
posez une question en langage naturel qui correspond au contenu d'une courbe
ou d'un schéma, le retrieval hybride pourra la retrouver, même sans mentionner
explicitement une page ou un document précis.

Prérequis :
    ollama pull qwen2.5vl
    python scripts/ingest.py   (lance maintenant caption_figures.py automatiquement à la fin,
                                 mais ce script reste utilisable seul si besoin)

Usage :
    python scripts/caption_figures.py
"""

import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import FIGURES_DIR
from src.vision_qa import describe_figure
from src.indexing import index_chunks

METADATA_FILE = FIGURES_DIR / "figures_metadata.json"


def caption_all_figures():
    if not METADATA_FILE.exists():
        print(f"Aucun fichier {METADATA_FILE} trouvé. Lancez d'abord `python scripts/ingest.py`.")
        return

    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        figures = json.load(f)

    if not figures:
        print("Aucune figure à légender.")
        return

    caption_chunks = []

    for i, fig in enumerate(figures):
        original_caption = fig.get("caption", "")
        text_in_figure = fig.get("text_in_figure", "")
        print(f"[{i+1}/{len(figures)}] Légende de {fig['figure_path']}...")
        if original_caption:
            print(f"   (légende d'origine trouvée dans le document : « {original_caption} »)")

        try:
            # On transmet la légende d'origine ET le texte réel extrait (axes, chiffres)
            # au modèle de vision, pour qu'il décrive la figure en s'appuyant sur ce
            # contexte fiable plutôt que de deviner à l'aveugle (source d'hallucinations).
            description = describe_figure(
                fig["figure_path"],
                caption=original_caption,
                text_in_figure=text_in_figure,
            )
        except Exception as e:
            print(f"   ⚠️ Échec (modèle de vision indisponible ?) : {e}")
            continue

        print(f"   -> {description}")

        # Le chunk indexé combine la légende réelle du document (si trouvée)
        # ET la description générée, pour maximiser les chances d'être retrouvé
        # par une question en langage naturel.
        full_text = description
        if original_caption:
            full_text = f"{original_caption}. {description}"

        caption_chunks.append({
            "chunk_id": f"{Path(fig['figure_path']).stem}_caption",
            "text": f"[Figure : {full_text}]",
            "source": fig["source"],
            "page_number": fig["page_number"],
            "type": "figure_caption",
            "figure_path": fig["figure_path"],
            "original_caption": original_caption,
            "text_in_figure": text_in_figure,
        })

    if caption_chunks:
        print(f"\nIndexation de {len(caption_chunks)} légendes dans ChromaDB...")
        index_chunks(caption_chunks)
        print("✅ Terminé. Les figures sont maintenant cherchables en langage naturel.")


if __name__ == "__main__":
    caption_all_figures()
