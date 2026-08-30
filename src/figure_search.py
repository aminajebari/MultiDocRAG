"""
src/figure_search.py
======================
Permet de poser une question sur une figure sans la désigner explicitement.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import FIGURE_MATCH_THRESHOLD
from src.retrieval import dense_search_filtered
from src.vision_qa import ask_vision_raw, resolve_figure_path
from src.query_rewrite import rewrite_query
from src.conversation_context import format_history_block
from src.lang_utils import detect_question_language, language_name

NO_ANSWER = "Je n'ai pas de réponse."

STRICT_ANALYSIS_PROMPT_TEMPLATE = """Tu analyses UNE figure technique extraite d'un document normatif/technique.

{history_block}

Règle stricte : base ta réponse UNIQUEMENT sur ce qui est visible dans cette courbe/figure
et sur le texte réel fourni ci-dessous. N'invente JAMAIS de valeur numérique, d'unité ou
d'étiquette qui n'y figure pas explicitement. Si l'information demandée n'apparaît pas
clairement, dis-le simplement dans la langue de la question (l'équivalent de « {no_answer} »
en français, "I don't have an answer." en anglais, « لا أملك إجابة. » en arabe) — ne
réponds JAMAIS dans une autre langue que celle de la question.

Règle de format : n'utilise JAMAIS de notation LaTeX ou de code mathématique brut
(pas de backslash, pas de \\text{{...}}, \\frac{{...}}, accolades {{}}). Écris les
variables et formules en texte simple et lisible (ex: "L effectif" ou "L_eff", "bêta"
ou "β" — jamais "\\beta" ou "\\text{{eff}}").

Règle de langue : réponds TOUJOURS dans la même langue que la question de
l'utilisateur (question en anglais -> réponse en anglais ; question en
français -> réponse en français ; question en arabe -> réponse en arabe),
même si la légende d'origine ou le texte extrait ci-dessous sont dans une
autre langue.

Règle de pertinence : réponds D'ABORD et STRICTEMENT à la question posée. N'ajoute
des détails supplémentaires (tendance générale, comparaison, contexte normatif...)
que s'ils sont directement utiles pour répondre à CETTE question précise — pas
systématiquement. Une question ciblée mérite une réponse ciblée, pas une analyse
exhaustive de toute la figure.

Légende d'origine du document pour cette figure : « {caption} »

Texte RÉEL extrait du document dans la zone de cette figure (garanti exact) :
---
{text_in_figure}
---

Question de l'utilisateur : {question}

Réponds à cette question précise, en restant fidèle aux valeurs ci-dessus et à ce qui
est visible dans l'image. N'invente aucun chiffre absent du texte réel fourni.

Consigne finale, prioritaire sur toute autre consigne : rédige ta réponse
ENTIÈREMENT en {answer_language}, même si la légende ou le texte extrait
ci-dessus sont dans une autre langue.
"""


def find_matching_figure(description: str, top_k: int = 3, threshold: float | None = None) -> dict | None:
    """
    Cherche, parmi les légendes de figures indexées, celle qui correspond le
    mieux à `description`. Retourne None si le meilleur score ne dépasse pas
    le seuil de confiance (FIGURE_MATCH_THRESHOLD par défaut, personnalisable
    via `threshold` — voir chat_router.py qui utilise un seuil plus strict
    quand la question ne contient aucun mot-clé visuel explicite).
    """
    hits = dense_search_filtered(description, chunk_type="figure_caption", top_k=top_k)

    if not hits:
        return None

    best = hits[0]
    if best["dense_score"] < (threshold if threshold is not None else FIGURE_MATCH_THRESHOLD):
        return None

    meta = best["metadata"]
    if "figure_path" not in meta:
        return None

    return {
        "figure_path": meta["figure_path"],
        "caption": meta.get("original_caption", ""),
        "text_in_figure": meta.get("text_in_figure", ""),
        "source": meta["source"],
        "page_number": meta["page_number"],
        "score": best["dense_score"],
    }


def generate_figure_answer(match: dict, question: str, history: list[dict] | None = None) -> dict:
    """Construit la réponse finale (analyse + image) à partir d'une figure déjà trouvée."""
    prompt = STRICT_ANALYSIS_PROMPT_TEMPLATE.format(
        history_block=format_history_block(history),
        no_answer=NO_ANSWER,
        caption=match["caption"] or "(aucune légende d'origine trouvée)",
        text_in_figure=match["text_in_figure"] or "(aucun texte extrait pour cette figure)",
        question=question,
        answer_language=language_name(detect_question_language(question)),
    )

    answer = ask_vision_raw(match["figure_path"], prompt)
    source_info = f"(Figure trouvée : {match['source']}, page {match['page_number']}, " \
                  f"score de correspondance : {match['score']:.2f})"

    return {
        "found": True,
        "answer": answer,
        "figure_path": match["figure_path"],
        "caption": match["caption"],
        "source": match["source"],
        "page_number": match["page_number"],
        "score": match["score"],
        "source_info": source_info,
    }


def answer_question_about_figure(user_message: str) -> str:
    """Version "texte simple" (utilisée par le CLI)."""
    result = answer_question_about_figure_structured(user_message)
    if not result["found"]:
        return NO_ANSWER
    return result["answer"] + "\n\n" + result["source_info"]


def answer_question_about_figure_structured(user_message: str) -> dict:
    """Comme answer_question_about_figure, mais retourne un dictionnaire structuré."""
    corrected_message = rewrite_query(user_message)
    match = find_matching_figure(corrected_message)

    if match is None or not resolve_figure_path(match["figure_path"]).exists():
        return {
            "found": False,
            "answer": NO_ANSWER,
            "figure_path": None,
            "caption": "",
            "source": None,
            "page_number": None,
            "score": None,
            "source_info": "",
        }

    return generate_figure_answer(match, corrected_message)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage : python -m src.figure_search "votre question décrivant la figure"')
        sys.exit(1)

    user_message = " ".join(sys.argv[1:])
    print(answer_question_about_figure(user_message))
