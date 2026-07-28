"""
src/vision_qa.py
=================
Permet de poser des questions sur le CONTENU VISUEL d'une figure/image
(courbe, schéma, photo), en utilisant un modèle multimodal (texte + image)
via Ollama — ici "llava".

Différence avec generation.py :
--------------------------------
- generation.py répond à partir de TEXTE retrouvé (chunks de documents).
- vision_qa.py répond en REGARDANT une image directement, pour des questions
  du type "que montre cette courbe ?", "quelles valeurs sont affichées ?".

Nouveauté (v2) : prise en compte de la LÉGENDE D'ORIGINE du document.
------------------------------------------------------------------------
Depuis la mise à jour de figure_extraction.py, chaque figure extraite est
maintenant accompagnée de sa légende réelle ("Figure 5 – ...") trouvée dans
le document, quand elle existe (voir outputs/figures/figures_metadata.json).

On transmet cette légende au modèle de vision en plus de l'image : le modèle
n'a plus besoin de "deviner" de quoi parle la figure, il part d'un contexte
fiable donné par le document lui-même, ce qui rend ses réponses beaucoup
plus précises et évite les réponses du type "il n'y a pas de légende visible".

Deux usages :
    1. describe_figure(image_path, caption="")       -> génère une description
                                                          automatique (utilisée pour
                                                          indexer les figures comme
                                                          texte cherchable, voir
                                                          scripts/caption_figures.py)
    2. ask_about_figure(image_path, question, caption="") -> répond à une question
                                                              précise posée sur cette image
"""

import base64
import ollama
from config import VISION_MODEL_NAME


def _encode_image(image_path: str) -> str:
    """Encode une image en base64, format attendu par l'API Ollama pour les modèles multimodaux."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def ask_vision_raw(image_path: str, prompt: str) -> str:
    """
    Fonction bas niveau : envoie un PROMPT LIBRE (déjà entièrement rédigé) au modèle
    de vision avec l'image. Utilisée quand on a besoin d'un contrôle total sur le
    texte envoyé au modèle (voir src/figure_search.py pour la réponse stricte
    "je n'ai pas de réponse si incertain").
    """
    image_b64 = _encode_image(image_path)
    response = ollama.chat(
        model=VISION_MODEL_NAME,
        messages=[{
            "role": "user",
            "content": prompt,
            "images": [image_b64],
        }],
    )
    return response["message"]["content"].strip()


def _build_caption_context(caption: str) -> str:
    """
    Construit la phrase de contexte à injecter dans le prompt si une légende
    d'origine a été trouvée dans le document. Retourne une chaîne vide sinon.
    """
    if not caption:
        return ""
    return (
        f"\n\nLe document original légende cette figure ainsi : « {caption} ». "
        "Utilise cette légende comme contexte fiable en plus de ce que tu observes "
        "dans l'image (elle t'indique le sujet exact et parfois les grandeurs/unités)."
    )


def _build_real_text_context(text_in_figure: str) -> str:
    """
    Construit le bloc de contexte contenant le TEXTE RÉEL extrait du PDF dans la
    zone de la figure (nombres d'axes, unités, étiquettes) — voir
    figure_extraction.py::_extract_real_text_in_region.

    C'est le point le plus important pour éviter les hallucinations : plutôt que
    de laisser le modèle de vision "deviner" les valeurs numériques affichées
    (ce que les modèles comme llava font mal), on lui donne le texte exact tel
    qu'il est écrit dans le document, et on lui interdit explicitement de le
    contredire.
    """
    if not text_in_figure or not text_in_figure.strip():
        return ""
    return (
        f"\n\nTexte RÉEL extrait du document dans la zone de cette figure "
        f"(garanti exact, ne JAMAIS le contredire ni inventer d'autres valeurs) :\n"
        f"---\n{text_in_figure.strip()}\n---"
    )


def describe_figure(image_path: str, caption: str = "", text_in_figure: str = "") -> str:
    """
    Génère automatiquement une description textuelle du contenu d'une figure.
    Cette description peut ensuite être indexée comme un chunk de texte normal,
    ce qui rend la figure "cherchable" par la recherche hybride classique.

    `caption` : légende d'origine trouvée dans le document.
    `text_in_figure` : texte réel extrait du PDF dans la zone de la figure
    (nombres d'axes, unités...), à transmettre pour ancrer la description
    dans des valeurs garanties exactes plutôt que devinées par le modèle.
    """
    prompt = (
        "Décris cette figure technique en une ou deux phrases précises et factuelles "
        "(type de graphique, grandeurs affichées, unités, tendance générale). "
        "N'invente AUCUNE valeur numérique : utilise uniquement celles données ci-dessous "
        "si elles sont fournies."
        + _build_caption_context(caption)
        + _build_real_text_context(text_in_figure)
    )
    return ask_vision_raw(image_path, prompt)


def ask_about_figure(image_path: str, question: str, caption: str = "", text_in_figure: str = "") -> str:
    """
    Pose une question précise sur le contenu visuel d'UNE figure donnée,
    et retourne la réponse du modèle de vision.

    `caption` : légende d'origine trouvée dans le document.
    `text_in_figure` : texte réel extrait du PDF dans la zone de la figure,
    à transmettre pour éviter que le modèle invente des valeurs numériques.
    """
    prompt = (
        "Tu analyses une figure technique extraite d'un document normatif/technique. "
        "Réponds en te basant sur ce que tu observes dans l'image ET, surtout, sur le "
        "texte réel fourni ci-dessous s'il est présent : n'invente JAMAIS de valeur "
        "numérique qui n'y figure pas."
        + _build_caption_context(caption)
        + _build_real_text_context(text_in_figure)
        + f"\n\nQuestion : {question}"
    )
    return ask_vision_raw(image_path, prompt)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage : python -m src.vision_qa <chemin_image> [question]")
        sys.exit(1)

    image_path = sys.argv[1]
    if len(sys.argv) >= 3:
        question = " ".join(sys.argv[2:])
        print(ask_about_figure(image_path, question))
    else:
        print(describe_figure(image_path))
