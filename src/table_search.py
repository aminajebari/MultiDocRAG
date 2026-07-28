"""
src/table_search.py
=====================
Équivalent de figure_search.py, mais pour les TABLEAUX : permet de poser une
question sur un tableau du document sans le désigner explicitement, et d'en
recevoir une explication destinée à un technicien (pas juste le tableau brut).

Les tableaux sont déjà indexés comme chunks de type "table" (voir chunking.py :
extraits en Markdown par pdfplumber, garantis fidèles). On les retrouve donc par
recherche dense classique, puis on demande au LLM de texte (pas de vision : un
tableau est déjà du texte structuré) d'en expliquer le contenu de façon claire.
"""

from pathlib import Path

from config import FIGURE_MATCH_THRESHOLD
from src.retrieval import dense_search_filtered
from src.generation import generate_answer
from src.query_rewrite import rewrite_query

NO_ANSWER = "Je n'ai pas de réponse."

TABLE_EXPLAIN_PROMPT = """Voici un tableau extrait d'un document technique/normatif (issu de {source}, page {page}) :

{table_markdown}

Question de l'utilisateur : {question}

Explique ce tableau de façon claire pour un technicien qui doit l'utiliser sur le terrain :
structure du tableau, signification des colonnes/lignes, valeurs clés pertinentes à la question.
Réponds UNIQUEMENT à partir des valeurs présentes dans ce tableau. Si l'information demandée n'y
figure pas, réponds exactement : "{no_answer}"
"""


def find_matching_table(description: str, top_k: int = 3) -> dict | None:
    """Cherche, parmi les tableaux indexés, celui qui correspond le mieux à `description`."""
    hits = dense_search_filtered(description, chunk_type="table", top_k=top_k)

    if not hits:
        return None

    best = hits[0]
    if best["dense_score"] < FIGURE_MATCH_THRESHOLD:
        return None

    if len(hits) > 1:
        second_score = hits[1]["dense_score"]
        if second_score > 0 and best["dense_score"] < 1.3 * second_score:
            return None

    return {
        "table_markdown": best["text"],
        "source": best["metadata"]["source"],
        "page_number": best["metadata"]["page_number"],
        "score": best["dense_score"],
    }


def generate_table_answer(match: dict, question: str) -> dict:
    """
    Construit la réponse finale (explication du tableau) à partir d'un tableau
    déjà trouvé (voir find_matching_table) et d'une question déjà nettoyée.
    Séparé pour être réutilisable par le routeur de chat sans réécrire la requête deux fois.
    """
    prompt = TABLE_EXPLAIN_PROMPT.format(
        source=match["source"],
        page=match["page_number"],
        table_markdown=match["table_markdown"],
        question=question,
        no_answer=NO_ANSWER,
    )

    from ollama import chat
    from config import LLM_MODEL_NAME, LLM_TEMPERATURE
    response = chat(
        model=LLM_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": LLM_TEMPERATURE},
    )
    answer = response["message"]["content"].strip()

    return {
        "found": True,
        "answer": answer,
        "table_markdown": match["table_markdown"],
        "source": match["source"],
        "page_number": match["page_number"],
        "score": match["score"],
    }


def answer_question_about_table_structured(user_message: str) -> dict:
    """
    Retourne un dictionnaire structuré (comme figure_search.answer_question_about_figure_structured),
    utilisé par l'interface de chat pour afficher le tableau et son explication.
    """
    corrected_message = rewrite_query(user_message)
    match = find_matching_table(corrected_message)

    if match is None:
        return {
            "found": False,
            "answer": NO_ANSWER,
            "table_markdown": None,
            "source": None,
            "page_number": None,
            "score": None,
        }

    return generate_table_answer(match, corrected_message)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print('Usage : python -m src.table_search "votre question sur un tableau"')
        sys.exit(1)

    user_message = " ".join(sys.argv[1:])
    result = answer_question_about_table_structured(user_message)
    print(result["answer"])
