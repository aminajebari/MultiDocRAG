"""
scripts/debug_figure_search.py
================================
Script de DIAGNOSTIC : affiche les meilleurs résultats de recherche parmi
les légendes de figures indexées, AVEC leur score réel, sans appliquer le
seuil de confiance (FIGURE_MATCH_THRESHOLD).

Utile pour comprendre pourquoi src/figure_search.py répond parfois
"Je n'ai pas de réponse." — soit aucune figure ne correspond vraiment,
soit le seuil est mal calibré.

Usage :
    python scripts/debug_figure_search.py "votre description de figure"
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.retrieval import dense_search_filtered
from src.indexing import get_collection


def main():
    if len(sys.argv) < 2:
        print('Usage : python scripts/debug_figure_search.py "votre description"')
        sys.exit(1)

    query = " ".join(sys.argv[1:])

    # 1. Combien de chunks de type figure_caption existent au total ?
    collection = get_collection()
    all_data = collection.get(include=["metadatas"])
    caption_count = sum(1 for m in all_data["metadatas"] if m.get("type") == "figure_caption")
    print(f"Nombre total de légendes de figures indexées : {caption_count}\n")

    if caption_count == 0:
        print("⚠️ Aucune légende de figure n'est indexée. "
              "Avez-vous bien lancé `python scripts/caption_figures.py` APRÈS `ingest.py` ?")
        return

    # 2. Recherche sans seuil, top 5, avec les scores bruts
    hits = dense_search_filtered(query, chunk_type="figure_caption", top_k=5)

    print(f"Top {len(hits)} résultats pour : « {query} »\n")
    for i, hit in enumerate(hits):
        meta = hit["metadata"]
        print(f"{i+1}. Score = {hit['dense_score']:.3f}")
        print(f"   Source : {meta.get('source')} | Page : {meta.get('page_number')}")
        print(f"   Figure : {meta.get('figure_path')}")
        print(f"   Texte  : {hit['text'][:200]}")
        print()


if __name__ == "__main__":
    main()
