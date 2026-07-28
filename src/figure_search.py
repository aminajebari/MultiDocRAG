"""
src/figure_search.py
======================
Permet de poser une question sur une figure SANS la désigner explicitement
(pas de chemin de fichier, pas de numéro de page), en la décrivant simplement
en langage naturel — ex :
    "montre-moi la figure qui visualise Labd en fonction de Eirp, donne une
    analyse détaillée en te référant uniquement à la courbe du document,
    sinon écris j'ai pas de réponse"

Fonctionnement :
------------------
1. On cherche, parmi les LÉGENDES de figures déjà indexées (voir
   scripts/caption_figures.py, chunks de type "figure_caption"), celle qui
   correspond le mieux à la description donnée.
2. Si le meilleur score de correspondance est trop faible (aucune figure ne
   semble vraiment correspondre), on répond directement "Je n'ai pas de réponse."
   sans jamais appeler le modèle de vision sur une figure non pertinente.
3. Sinon, on transmet l'image trouvée + sa légende d'origine au modèle de
   vision, avec une consigne stricte : répondre uniquement à partir de ce qui
   est visible dans la courbe/figure du document, et répondre explicitement
   "Je n'ai pas de réponse." si l'information demandée n'y figure pas.

Prérequis :
    python scripts/ingest.py           (extraction + indexation du texte)
    python scripts/caption_figures.py  (légendes des figures indexées)
    ollama pull llava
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
    score de correspondance) ou None si rien ne dépasse le seuil de confiance.

    Deux critères sont combinés (plus robuste qu'un seuil absolu seul, car
    l'échelle exacte des scores dépend du corpus et du modèle d'embedding) :
        1. Seuil absolu : le meilleur score doit dépasser FIGURE_MATCH_THRESHOLD.
        2. Marge relative : s'il y a plusieurs résultats, le meilleur doit
           devancer clairement le 2e (au moins 30% plus élevé), pour éviter de
           répondre quand plusieurs figures se valent (signe d'incertitude).
    """
    hits = dense_search_filtered(description, chunk_type="figure_caption", top_k=top_k)

    if not hits:
        return None

    best = hits[0]
    if best["dense_score"] < FIGURE_MATCH_THRESHOLD:
        return None

    if len(hits) > 1:
        second_score = hits[1]["dense_score"]
        if second_score > 0 and best["dense_score"] < 1.3 * second_score:
            return None  # trop proche du 2e résultat : pas assez de certitude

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
    Séparé de answer_question_about_figure_structured pour être réutilisable
    par le routeur de chat (src/chat_router.py) sans réécrire la requête deux fois.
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
    """
    Version "texte simple" (utilisée par le CLI). Voir answer_question_about_figure_structured
    pour la version utilisée par l'interface de chat, qui retourne l'image et le texte séparément.
    """
    result = answer_question_about_figure_structured(user_message)
    if not result["found"]:
        return NO_ANSWER
    return result["answer"] + "\n\n" + result["source_info"]


def answer_question_about_figure_structured(user_message: str) -> dict:
    """
    Comme answer_question_about_figure, mais retourne un dictionnaire structuré
    plutôt qu'une simple chaîne — nécessaire pour l'interface de chat, qui doit
    afficher l'image séparément du texte (en grand, au-dessus ou à côté de l'analyse).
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
