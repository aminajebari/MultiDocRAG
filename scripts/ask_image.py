"""
scripts/ask_image.py
======================
Pose une question DIRECTE sur une image/figure précise (analyse visuelle réelle,
pas juste une recherche dans le texte).

Nouveauté : ce script retrouve AUTOMATIQUEMENT la légende d'origine du document
("Figure 5 – ...") associée à l'image demandée, via outputs/figures/figures_metadata.json,
et la transmet au modèle de vision pour des réponses plus précises.

Usage :
    python scripts\\ask_image.py outputs\\figures\\mon_fichier_p12_fig0.png "Que montre cette courbe ?"
"""

import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import FIGURES_DIR
from src.vision_qa import ask_about_figure, describe_figure

METADATA_FILE = FIGURES_DIR / "figures_metadata.json"


def _find_metadata_for_image(image_path: str) -> dict:
    """Cherche la légende d'origine ET le texte réel extrait associés à cette image."""
    if not METADATA_FILE.exists():
        return {}
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        figures = json.load(f)

    image_path_resolved = str(Path(image_path).resolve())
    for fig in figures:
        if str(Path(fig["figure_path"]).resolve()) == image_path_resolved:
            return {
                "caption": fig.get("caption", ""),
                "text_in_figure": fig.get("text_in_figure", ""),
            }
    return {}


def main():
    if len(sys.argv) < 2:
        print('Usage : python scripts/ask_image.py <chemin_image> ["question optionnelle"]')
        sys.exit(1)

    image_path = sys.argv[1]
    if not Path(image_path).exists():
        print(f"Fichier introuvable : {image_path}")
        sys.exit(1)

    meta = _find_metadata_for_image(image_path)
    caption = meta.get("caption", "")
    text_in_figure = meta.get("text_in_figure", "")

    if caption:
        print(f"(Légende d'origine trouvée dans le document : « {caption} »)")
    if text_in_figure:
        preview = text_in_figure[:150].replace("\n", " | ")
        print(f"(Texte réel extrait : {preview}{'...' if len(text_in_figure) > 150 else ''})")
    print()

    if len(sys.argv) >= 3:
        question = " ".join(sys.argv[2:])
        print(f"Question : {question}\n")
        answer = ask_about_figure(image_path, question, caption=caption, text_in_figure=text_in_figure)
    else:
        print("Aucune question fournie -> génération d'une description générale.\n")
        answer = describe_figure(image_path, caption=caption, text_in_figure=text_in_figure)

    print("Réponse :")
    print(answer)


if __name__ == "__main__":
    main()
