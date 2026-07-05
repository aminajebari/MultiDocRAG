"""
src/figure_matching.py
========================
ÉTAPE 8 du pipeline : associer les figures/schémas/courbes pertinentes
aux chunks de texte retrouvés, pour les afficher en complément de la réponse.

Principe simple (basé sur la co-localisation page) :
------------------------------------------------------
Une figure a été extraite avec un `page_number` et un `source` (voir
figure_extraction.py). Si un chunk retrouvé par le retrieval provient de la
même page et du même document, on considère que la figure est probablement
liée au sujet de la réponse (ex : le chunk parle de "la courbe S11" et la
figure de la page 12 EST justement cette courbe).

C'est une heuristique simple mais efficace pour un premier prototype.
Amélioration possible plus tard : comparer l'embedding de la légende de la
figure à l'embedding de la question, pour un matching plus fin.
"""

import json
from pathlib import Path
from config import FIGURES_DIR


def load_all_figures_metadata(metadata_file: str = None) -> list[dict]:
    """
    Charge les métadonnées de toutes les figures extraites.
    On suppose qu'un fichier JSON récapitulatif a été sauvegardé par le
    script d'ingestion (scripts/ingest.py) -> outputs/figures/figures_metadata.json
    """
    metadata_file = metadata_file or (FIGURES_DIR / "figures_metadata.json")
    if not Path(metadata_file).exists():
        return []
    with open(metadata_file, "r", encoding="utf-8") as f:
        return json.load(f)


def match_figures_to_chunks(retrieved_chunks: list[dict], all_figures: list[dict] = None) -> list[dict]:
    """
    Pour une liste de chunks retrouvés, retourne la liste des figures
    correspondant aux mêmes (source, page_number), sans doublons.
    """
    all_figures = all_figures if all_figures is not None else load_all_figures_metadata()

    matched = []
    seen_paths = set()

    for chunk in retrieved_chunks:
        meta = chunk["metadata"]
        for fig in all_figures:
            if fig["source"] == meta["source"] and fig["page_number"] == meta["page_number"]:
                if fig["figure_path"] not in seen_paths:
                    matched.append(fig)
                    seen_paths.add(fig["figure_path"])

    return matched


if __name__ == "__main__":
    figs = load_all_figures_metadata()
    print(f"{len(figs)} figures disponibles dans les métadonnées.")
