"""
src/pipeline.py
================
Point d'entrée UNIQUE pour poser une question au système RAG complet.
Ce module relie tout ce qui a été construit :

    question utilisateur
        -> retrieval hybride (dense + BM25)      [retrieval.py]
        -> génération de la réponse par le LLM    [generation.py]
        -> association des figures pertinentes    [figure_matching.py]
        -> retour d'un résultat complet

C'est CE module que l'interface Streamlit (app.py) appelle.
"""

from src.retrieval import hybrid_search
from src.generation import generate_answer
from src.figure_matching import match_figures_to_chunks
from src.query_rewrite import rewrite_query


def answer_question(question: str, already_rewritten: bool = False, history: list[dict] | None = None) -> dict:
    """
    Fonction "tout-en-un" : pose une question, retourne une réponse complète.

    `already_rewritten` : mettre à True si l'appelant a DÉJÀ passé `question`
    par rewrite_query() (c'est le cas de chat_router.py, qui doit de toute façon
    réécrire la question en amont pour détecter l'intention visuelle) — évite
    de payer un 2e appel LLM complet (~10-15s) pour réécrire une question déjà
    réécrite.

    `history` : derniers échanges de la conversation ([{"role", "content"}, ...],
    le plus récent en dernier), transmis au LLM pour qu'il comprenne les
    questions de suivi qui font référence à ce qui précède.

    Retourne :
        {
            "question": "...",              (question originale, telle que posée)
            "answer": "réponse générée par le LLM",
            "sources": [chunks utilisés avec leur score],
            "figures": [chemins des figures pertinentes],
        }
    """
    # 0. Corriger/clarifier la question (fautes d'orthographe, formulation maladroite)
    #    avant de chercher — améliore la pertinence du retrieval sans changer le sens.
    corrected_question = question if already_rewritten else rewrite_query(question)

    # 1. Retrouver les chunks les plus pertinents
    retrieved_chunks = hybrid_search(corrected_question)

    if not retrieved_chunks:
        return {
            "question": question,
            "answer": "Aucun document indexé ne semble correspondre à cette question. "
                      "Avez-vous lancé scripts/ingest.py ?",
            "sources": [],
            "figures": [],
        }

    # 2. Générer la réponse avec le LLM à partir de ces chunks
    answer = generate_answer(corrected_question, retrieved_chunks, history=history)

    # 3. Trouver les figures associées aux mêmes pages/documents
    figures = match_figures_to_chunks(retrieved_chunks)

    return {
        "question": question,
        "answer": answer,
        "sources": retrieved_chunks,
        "figures": figures,
    }


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "Quelle est la définition du paramètre S11 ?"
    result = answer_question(q)
    print("QUESTION:", result["question"])
    print("\nRÉPONSE:\n", result["answer"])
    print(f"\n{len(result['sources'])} sources utilisées, {len(result['figures'])} figures associées.")
