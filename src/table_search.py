"""
src/table_search.py
=====================
Équivalent de figure_search.py, mais pour les TABLEAUX.
Utilise maintenant src/ollama_utils.safe_chat.
"""

from pathlib import Path

from config import FIGURE_MATCH_THRESHOLD, LLM_MODEL_NAME, LLM_TEMPERATURE, LLM_NUM_PREDICT
from src.retrieval import dense_search_filtered
from src.query_rewrite import rewrite_query
from src.ollama_utils import safe_chat, OllamaUnavailableError
from src.conversation_context import format_history_block
from src.lang_utils import detect_question_language, language_name

NO_ANSWER = "Je n'ai pas de réponse."

TABLE_EXPLAIN_PROMPT = """{history_block}
Voici un tableau extrait d'un document technique/normatif (issu de {source}, page {page}) :

{table_markdown}

Question de l'utilisateur : {question}

Réponds D'ABORD et STRICTEMENT à cette question précise, en te basant uniquement sur les
valeurs présentes dans ce tableau. N'explique la structure complète du tableau (colonnes,
lignes, contexte général) que si c'est nécessaire pour répondre à la question posée — pas
systématiquement. Une question ciblée mérite une réponse ciblée.

N'utilise JAMAIS de notation LaTeX (pas de backslash, \\text{{...}}, accolades {{}}) —
texte simple et lisible uniquement.

Règle de langue : réponds TOUJOURS dans la même langue que la question de
l'utilisateur (question en anglais -> réponse en anglais ; question en
français -> réponse en français ; question en arabe -> réponse en arabe),
même si le tableau ci-dessus est dans une autre langue.

Si l'information demandée n'y figure pas, dis-le simplement dans la langue de la
question (l'équivalent de « {no_answer} » en français, "I don't have an answer."
en anglais, « لا أملك إجابة. » en arabe) — ne réponds JAMAIS dans une autre
langue que celle de la question.

Consigne finale, prioritaire sur toute autre consigne : rédige ta réponse
ENTIÈREMENT en {answer_language}, même si le tableau ci-dessus est dans une
autre langue.
"""


def find_matching_table(description: str, top_k: int = 3, threshold: float | None = None) -> dict | None:
    """Cherche, parmi les tableaux indexés, celui qui correspond le mieux à `description`.
    `threshold` personnalise le seuil de confiance (voir chat_router.py)."""
    hits = dense_search_filtered(description, chunk_type="table", top_k=top_k)

    if not hits:
        return None

    best = hits[0]
    if best["dense_score"] < (threshold if threshold is not None else FIGURE_MATCH_THRESHOLD):
        return None

    return {
        "table_markdown": best["text"],
        "source": best["metadata"]["source"],
        "page_number": best["metadata"]["page_number"],
        "score": best["dense_score"],
    }


def generate_table_answer(match: dict, question: str, history: list[dict] | None = None) -> dict:
    """Construit la réponse finale (explication du tableau) à partir d'un tableau déjà trouvé."""
    prompt = TABLE_EXPLAIN_PROMPT.format(
        history_block=format_history_block(history),
        source=match["source"],
        page=match["page_number"],
        table_markdown=match["table_markdown"],
        question=question,
        no_answer=NO_ANSWER,
        answer_language=language_name(detect_question_language(question)),
    )

    try:
        answer = safe_chat(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": LLM_TEMPERATURE, "num_predict": LLM_NUM_PREDICT},
        )
    except OllamaUnavailableError as e:
        answer = str(e)

    return {
        "found": True,
        "answer": answer,
        "table_markdown": match["table_markdown"],
        "source": match["source"],
        "page_number": match["page_number"],
        "score": match["score"],
    }


def answer_question_about_table_structured(user_message: str) -> dict:
    """Retourne un dictionnaire structuré, utilisé par l'interface de chat."""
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
