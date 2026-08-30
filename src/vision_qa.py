"""
src/vision_qa.py
=================
Permet de poser des questions sur le CONTENU VISUEL d'une figure/image,
en utilisant un modèle multimodal (texte + image) via Ollama.

Utilise maintenant src/ollama_utils.safe_chat_with_image pour éviter qu'une
panne d'Ollama ne fasse planter toute l'application.
"""

import base64
from pathlib import Path
from config import VISION_MODEL_NAME, VISION_NUM_PREDICT, FIGURES_DIR
from src.ollama_utils import safe_chat_with_image, OllamaUnavailableError
from src.lang_utils import detect_question_language, language_name


def resolve_figure_path(stored_path: str) -> Path:
    """
    Les chemins de figures indexés en base sont des chemins absolus figés au
    moment de l'extraction (voir figure_extraction.py), donc valables
    uniquement sur l'OS/la machine d'origine (ex: chemin Windows avec des
    "\\", invalide tel quel sous WSL/Linux). Si le chemin littéral n'existe
    pas, on retombe sur FIGURES_DIR + nom de fichier.
    """
    path = Path(stored_path)
    if path.exists():
        return path
    filename = stored_path.replace("\\", "/").rsplit("/", 1)[-1]
    return FIGURES_DIR / filename


def _encode_image(image_path: str) -> str:
    """Encode une image en base64, format attendu par l'API Ollama pour les modèles multimodaux."""
    with open(resolve_figure_path(image_path), "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def ask_vision_raw(image_path: str, prompt: str) -> str:
    """
    Envoie un PROMPT LIBRE au modèle de vision avec l'image. Si Ollama est
    indisponible, retourne un message d'erreur clair au lieu de planter.
    """
    image_b64 = _encode_image(image_path)
    try:
        return safe_chat_with_image(
            model=VISION_MODEL_NAME, prompt=prompt, image_b64=image_b64,
            options={"num_predict": VISION_NUM_PREDICT},
        )
    except OllamaUnavailableError as e:
        return str(e)


def _build_caption_context(caption: str) -> str:
    if not caption:
        return ""
    return (
        f"\n\nLe document original légende cette figure ainsi : « {caption} ». "
        "Utilise cette légende comme contexte fiable en plus de ce que tu observes "
        "dans l'image (elle t'indique le sujet exact et parfois les grandeurs/unités)."
    )


def _build_real_text_context(text_in_figure: str) -> str:
    if not text_in_figure or not text_in_figure.strip():
        return ""
    return (
        f"\n\nTexte RÉEL extrait du document dans la zone de cette figure "
        f"(garanti exact, ne JAMAIS le contredire ni inventer d'autres valeurs) :\n"
        f"---\n{text_in_figure.strip()}\n---"
    )


def describe_figure(image_path: str, caption: str = "", text_in_figure: str = "") -> str:
    """Génère automatiquement une description textuelle du contenu d'une figure."""
    prompt = (
        "Décris cette figure technique en une ou deux phrases précises et factuelles "
        "(type de graphique, grandeurs affichées, unités, tendance générale). "
        "N'invente AUCUNE valeur numérique : utilise uniquement celles données ci-dessous "
        "si elles sont fournies.\n\n"
        "Règle de format : n'utilise JAMAIS de notation LaTeX (pas de backslash, "
        "\\text{...}, \\frac{...}, accolades {}) — texte simple et lisible uniquement.\n\n"
        "Règle de langue : rédige cette description dans la même langue que la légende "
        "d'origine fournie ci-dessous si elle est présente (sinon en français)."
        + _build_caption_context(caption)
        + _build_real_text_context(text_in_figure)
    )
    return ask_vision_raw(image_path, prompt)


def ask_about_figure(image_path: str, question: str, caption: str = "", text_in_figure: str = "") -> str:
    """Pose une question précise sur le contenu visuel d'UNE figure donnée."""
    prompt = (
        "Tu analyses une figure technique extraite d'un document normatif/technique. "
        "Réponds en te basant sur ce que tu observes dans l'image ET, surtout, sur le "
        "texte réel fourni ci-dessous s'il est présent : n'invente JAMAIS de valeur "
        "numérique qui n'y figure pas.\n\n"
        "Règle de format : n'utilise JAMAIS de notation LaTeX (pas de backslash, "
        "\\text{...}, \\frac{...}, accolades {}) — texte simple et lisible uniquement.\n\n"
        "Règle de langue : réponds TOUJOURS dans la même langue que la question posée "
        "ci-dessous (question en anglais -> réponse en anglais ; question en français -> "
        "réponse en français ; question en arabe -> réponse en arabe), même si la légende "
        "ou le texte extrait sont dans une autre langue."
        + _build_caption_context(caption)
        + _build_real_text_context(text_in_figure)
        + f"\n\nQuestion : {question}"
        + f"\n\nConsigne finale, prioritaire sur toute autre consigne : rédige ta réponse "
          f"ENTIÈREMENT en {language_name(detect_question_language(question))}, même si la "
          f"légende ou le texte extrait ci-dessus sont dans une autre langue."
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
