"""
src/figure_search.py
======================
Permet de poser une question sur une figure SANS la désigner explicitement,
en la décrivant simplement en langage naturel.

CORRECTIF (important) : la version précédente exigeait que le meilleur score
dépasse le 2e résultat d'au moins 30% ("marge relative"), en plus du seuil
absolu. Sur un petit corpus (~11 figures), c'était un bon filtre. Mais sur un
corpus de 342 figures contenant plusieurs diagrammes très similaires (ex :
plusieurs diagrammes de rayonnement d'antenne), le 2e résultat est souvent
presque aussi proche que le 1er même quand celui-ci est le bon — la marge
relative rejetait alors à tort des réponses correctes (score 0,696 rejeté
car le 2e était à 0,598, alors que 0,696 était bien la bonne figure).
On garde donc uniquement le seuil absolu, qui reste un filtre suffisant.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import FIGURE_MATCH_THRESHOLD
from src.retrieval import dense_search_filtered
from src.vision_qa import ask_vision_raw
from src.query_rewrite import rewrite_query

NO_ANSWER = "Je n'ai pas de réponse."

STRICT_ANALYSIS_PROMPT_TEMPLATE = """Tu analyses UNE figure technique extraite d'un document normatif/technique.

Règle stricte : base ta réponse UNIQUEMENT sur ce qui est visible dans cette courbe/figure
et sur le texte réel fourni ci-dessous. N'invente JAMAIS de valeur numérique, d'unité ou
d'étiquette qui n'y figure pas explicitement. Si l'information demandée n'apparaît pas
clairement, réponds exactement : "{no_answer}"

Légende d'origine du document pour cette figure : « {caption} »

Texte RÉEL extrait du document dans la zone de cette figure (garanti exact) :
---
{text_in_figure}
---

Question de l'utilisateur : {question}

Fournis une analyse détaillée (tendance, valeurs clés, comparaison entre courbes si plusieurs
sont présentes) mais reste strictement fidèle aux valeurs ci-dessus et à ce qui est visible
dans l'image. N'invente aucun chiffre qui ne soit pas dans le texte réel fourni.
"""


def find_matching_figure(description: str, top_k: int = 3) -> dict | None:
    """
    Cherche, parmi les légendes de figures indexées, celle qui correspond le
    mieux à `description`. Retourne les métadonnées de la figure (avec son
    score de correspondance) ou None si le meilleur score ne dépasse pas le
    seuil absolu de confiance (FIGURE_MATCH_THRESHOLD).
    """
    hits = dense_search_filtered(description, chunk_type="figure_caption", top_k=top_k)

    if not hits:
        return None

    best = hits[0]
    if best["dense_score"] < FIGURE_MATCH_THRESHOLD:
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


def generate_figure_answer(match: dict, question: str) -> dict:
    """
    Construit la réponse finale (analyse + image) à partir d'une figure déjà
    trouvée (voir find_matching_figure) et d'une question déjà nettoyée.
    """
    prompt = STRICT_ANALYSIS_PROMPT_TEMPLATE.format(
        no_answer=NO_ANSWER,
        caption=match["caption"] or "(aucune légende d'origine trouvée)",
        text_in_figure=match["text_in_figure"] or "(aucun texte extrait pour cette figure)",
        question=question,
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
    """
    Comme answer_question_about_figure, mais retourne un dictionnaire structuré
    — utilisé par l'interface de chat pour afficher l'image séparément du texte.
    """
    corrected_message = rewrite_query(user_message)
    match = find_matching_figure(corrected_message)

    if match is None or not Path(match["figure_path"]).exists():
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
