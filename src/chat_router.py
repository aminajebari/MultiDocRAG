"""
src/chat_router.py
====================
Point d'entrée UNIQUE pour l'interface de chat (app.py). Décide comment
répondre à un message utilisateur, dans cet ordre :

    -1. Commande de suivi sur la réponse précédente ("traduis en anglais",
        "résume") -> transforme la réponse précédente, sans toucher au corpus.
    -0.5. Question sur l'assistant lui-même -> réponse honnête directe,
        sans fausse citation.
    0. Question de COMPTAGE/LISTAGE GÉNÉRIQUE ("combien de figures ?",
       "liste tous les tableaux") -> réponse directe à partir des vraies
       métadonnées, jamais via un LLM qui devine. Une demande avec un
       descripteur précis ("...de rayonnement horizontal normalisé") n'est
       PAS interceptée ici : elle passe à l'étape 1 (recherche).
    1. Correspondance FIGURE trouvée (recherche TOUJOURS tentée, seuil de
       confiance plus permissif si un mot-clé visuel explicite est présent
       dans le message, plus strict sinon) -> analyse stricte, image affichée
       en grand.
    2. Correspondance TABLEAU trouvée (même logique) -> explication stricte.
    3. Question générale -> RAG texte classique, sans image imposée.
"""

import re

from config import FIGURE_MATCH_THRESHOLD, FIGURE_MATCH_THRESHOLD_STRICT
from src.query_rewrite import rewrite_query
from src.figure_search import find_matching_figure, generate_figure_answer
from src.table_search import find_matching_table, generate_table_answer
from src.pipeline import answer_question as answer_question_text
from src.structured_queries import detect_structured_intent, handle_count_query, handle_list_query
from src.meta_handling import (
    is_meta_transform_request,
    is_self_referential_question,
    handle_meta_transform,
    handle_self_referential_question,
)

_TABLE_INTENT_PATTERN = re.compile(
    r"\b(tableau|tableaux|table|tables)\b|جدول|جداول|الجدول|الجداول",
    re.IGNORECASE,
)

_FIGURE_INTENT_PATTERN = re.compile(
    r"\b("
    r"montre|montrer|voir|afficher|affiche|image|figure|sch[ée]ma|courbe|"
    r"diagramme?|graphique|photo|dessin|illustration|plan|"
    r"show|see|picture|pictures|display|drawing|diagram|chart|plot|graph|curve|"
    r"view|look"
    r")\b"
    r"|صورة|صور|شكل|أشكال|اشكال|رسم|رسوم|مخطط|مخططات|منحنى|منحنيات|أظهر|اظهر|أعرض|اعرض",
    re.IGNORECASE,
)

_VISUAL_INTENT_PATTERN = re.compile(
    _TABLE_INTENT_PATTERN.pattern + "|" + _FIGURE_INTENT_PATTERN.pattern, re.IGNORECASE
)

# Marge en-deçà de laquelle un score de figure et un score de tableau sont
# considérés comme "à égalité" — voir route_message : dans ce cas, on
# départage en faveur de la modalité que l'utilisateur a explicitement
# nommée ("tableau" vs "figure"/"schéma"/...) plutôt que de trancher sur un
# écart de score qui peut n'être que du bruit (la recherche approximative
# HNSW de ChromaDB n'est pas parfaitement stable d'une requête à l'autre).
_SCORE_TIE_MARGIN = 0.05

_STOPWORDS = {
    "je", "veux", "voir", "voulez", "montre", "montrer", "moi", "la", "le", "les",
    "l'", "de", "du", "des", "un", "une", "ce", "cette", "ne", "pas", "donne",
    "l", "image", "figure", "photo", "svp", "please", "the", "show", "me",
    # Équivalents anglais des mots-outils/génériques ci-dessus (une demande de
    # suivi vague comme "I want to see the picture and its explanation" ne
    # contient aucun mot DESCRIPTIF du sujet — sans ces mots, elle est comptée
    # à tort comme une question précise et perd le contexte du message précédent).
    "want", "wanna", "would", "like", "see", "picture", "pictures", "explanation",
    "explain", "display", "again", "also", "a", "an", "of", "to", "with", "for",
    "and", "it", "its", "this", "that", "give",
}


def _is_vague(message: str) -> bool:
    words = re.findall(r"\w+", message.lower())
    meaningful = [w for w in words if w not in _STOPWORDS and len(w) > 2]
    return len(meaningful) <= 1


def _wants_visual(message: str) -> bool:
    return bool(_VISUAL_INTENT_PATTERN.search(message))


def _empty(**kw) -> dict:
    return {"figure_path": None, "table_markdown": None, "sources": [], **kw}


def route_message(user_message: str, history: list[dict] | None = None) -> dict:
    """
    `history` : liste optionnelle des derniers messages, format
    [{"role": "user"/"assistant", "content": "..."}], le plus récent en dernier.
    """
    # -1. Commande de suivi sur la réponse précédente (traduire/résumer/reformuler)
    if history and is_meta_transform_request(user_message):
        previous_assistant_messages = [m["content"] for m in history if m["role"] == "assistant"]
        if previous_assistant_messages:
            answer = handle_meta_transform(user_message, previous_assistant_messages[-1])
            return _empty(type="meta", answer=answer)

    # -0.5. Question sur l'assistant lui-même (pas sur les documents)
    if is_self_referential_question(user_message):
        return _empty(type="meta", answer=handle_self_referential_question(user_message))

    # 0. Comptage / listage générique -> réponse directe depuis les vraies métadonnées
    intent = detect_structured_intent(user_message)
    if intent == "count":
        return _empty(type="count", answer=handle_count_query(user_message))
    if intent == "list":
        return _empty(type="list", answer=handle_list_query(user_message))

    # Mémoire de conversation pour les questions vagues de suivi
    search_message = user_message
    if history and _is_vague(user_message):
        previous_user_messages = [m["content"] for m in history if m["role"] == "user"]
        if previous_user_messages:
            search_message = previous_user_messages[-1] + " " + user_message

    corrected_message = rewrite_query(search_message)
    explicit_visual_request = _wants_visual(corrected_message)

    # CORRECTIF : la recherche figure/tableau était auparavant tentée
    # UNIQUEMENT si le message contenait un mot-clé visuel explicite
    # ("figure", "tableau", "montre"...). Une vraie question sur le CONTENU
    # d'un tableau ("Décrire le processus de l'Exposure metrics validity...")
    # n'a aucune raison de contenir un tel mot-clé — elle ne déclenchait donc
    # jamais cette recherche, et aucun tableau/figure n'était jamais affiché
    # pour ce genre de question pourtant légitime. On tente maintenant
    # TOUJOURS la recherche, avec un seuil de confiance plus strict quand
    # aucune intention visuelle explicite n'a été détectée, pour éviter
    # d'attacher une figure/tableau à une question généraliste qui n'y est
    # que vaguement apparentée.
    match_threshold = FIGURE_MATCH_THRESHOLD if explicit_visual_request else FIGURE_MATCH_THRESHOLD_STRICT

    fig_match = find_matching_figure(corrected_message, threshold=match_threshold)
    table_match = find_matching_table(corrected_message, threshold=match_threshold)

    # Si les DEUX modalités dépassent le seuil, garder seulement la plus
    # confiante plutôt que de toujours privilégier la figure par défaut — un
    # ordre fixe menait à afficher une figure vaguement apparentée (score
    # 0,53) au lieu du tableau réellement demandé (score 0,59). Quand les deux
    # scores sont quasi à égalité (±0,05 — la recherche HNSW de ChromaDB
    # n'est pas parfaitement stable d'une requête à l'autre), on départage en
    # faveur de la modalité explicitement nommée par l'utilisateur plutôt que
    # sur un écart qui peut n'être que du bruit.
    if fig_match is not None and table_match is not None:
        fig_score, table_score = fig_match["score"], table_match["score"]
        wants_table = bool(_TABLE_INTENT_PATTERN.search(corrected_message))
        wants_figure = bool(_FIGURE_INTENT_PATTERN.search(corrected_message))
        is_tied = abs(fig_score - table_score) <= _SCORE_TIE_MARGIN

        if is_tied and wants_table and not wants_figure:
            fig_match = None
        elif is_tied and wants_figure and not wants_table:
            table_match = None
        elif fig_score >= table_score:
            table_match = None
        else:
            fig_match = None

    if fig_match is not None:
        result = generate_figure_answer(fig_match, corrected_message, history=history)
        if result["found"]:
            return {
                "type": "figure",
                "answer": result["answer"],
                "figure_path": result["figure_path"],
                "table_markdown": None,
                "sources": [{
                    "source": result["source"],
                    "page_number": result["page_number"],
                    "caption": result["caption"],
                }],
            }

    if table_match is not None:
        result = generate_table_answer(table_match, corrected_message, history=history)
        if result["found"]:
            return {
                "type": "table",
                "answer": result["answer"],
                "figure_path": None,
                "table_markdown": result["table_markdown"],
                "sources": [{
                    "source": result["source"],
                    "page_number": result["page_number"],
                }],
            }

    # Question générale -> RAG texte, sans image imposée par défaut
    # (corrected_message a déjà été réécrit ci-dessus -> already_rewritten=True
    # pour éviter un 2e appel LLM redondant à rewrite_query dans pipeline.py)
    text_result = answer_question_text(corrected_message, already_rewritten=True, history=history)

    figure_path = None
    if explicit_visual_request and text_result["figures"]:
        figure_path = text_result["figures"][0].get("figure_path")

    return {
        "type": "text",
        "answer": text_result["answer"],
        "figure_path": figure_path,
        "table_markdown": None,
        "sources": [
            {"source": s["metadata"]["source"], "page_number": s["metadata"]["page_number"]}
            for s in text_result["sources"]
        ],
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print('Usage : python -m src.chat_router "votre question"')
        sys.exit(1)

    user_message = " ".join(sys.argv[1:])
    result = route_message(user_message)
    print(f"[Type de réponse : {result['type']}]\n")
    print(result["answer"])
    if result["figure_path"]:
        print(f"\n(Image à afficher : {result['figure_path']})")
    if result["table_markdown"]:
        print(f"\n(Tableau :\n{result['table_markdown']})")
