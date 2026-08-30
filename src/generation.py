"""
src/generation.py
==================
ÉTAPE 7 du pipeline : donner les chunks retrouvés (le "contexte") + la question
à un LLM, pour qu'il rédige une réponse en langage naturel, SOURCÉE.

Utilise maintenant src/ollama_utils.safe_chat pour éviter qu'une panne
d'Ollama ne fasse planter toute l'application avec une traceback brute.
"""

from config import LLM_MODEL_NAME, LLM_TEMPERATURE, LLM_NUM_PREDICT
from src.ollama_utils import safe_chat, OllamaUnavailableError
from src.conversation_context import format_history_block
from src.lang_utils import detect_question_language, language_name

PROMPT_TEMPLATE = """Tu es un assistant technique spécialisé dans les documents normatifs et techniques (normes IEC, UIT-T, manuels d'équipements).

{history_block}
Réponds à la question UNIQUEMENT à partir du contexte fourni ci-dessous.
Si le contexte ne permet pas de répondre, dis clairement que l'information n'est pas disponible dans les documents fournis.
Cite systématiquement le document source et le numéro de page entre parenthèses, par exemple (source: norme_IEC61850.pdf, page 12).

Règle importante de pertinence : réponds STRICTEMENT à ce qui est demandé, sans
ajouter de sections, de contexte ou de récapitulatif non sollicités. Si la
question porte sur UN point précis, ne développe pas les points connexes sauf
s'ils sont nécessaires pour comprendre la réponse. Reste concis.

Règle de format : n'utilise JAMAIS de notation LaTeX (pas de backslash,
\text{{...}}, \frac{{...}}, accolades {{}}) — texte simple et lisible uniquement.

Règle de langue : réponds TOUJOURS dans la même langue que la question de
l'utilisateur (question en anglais -> réponse en anglais ; question en
français -> réponse en français ; question en arabe -> réponse en arabe),
même si le contexte fourni est dans une autre langue.

### Contexte ###
{context}

### Question ###
{question}

Consigne finale, prioritaire sur toute autre consigne : rédige ta réponse
ENTIÈREMENT en {answer_language}, même si le contexte ci-dessus est dans une
autre langue. N'écris aucun mot dans une autre langue que le {answer_language}.

### Réponse ###
"""


def build_context(chunks: list[dict]) -> str:
    """Assemble les chunks retrouvés en un bloc de texte, avec source et page pour chacun."""
    blocks = []
    for c in chunks:
        meta = c["metadata"]
        blocks.append(f"[Source: {meta['source']}, page {meta['page_number']}]\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(question: str, retrieved_chunks: list[dict], history: list[dict] | None = None) -> str:
    """
    Appelle le LLM (via Ollama) avec l'historique + le contexte + la question, retourne
    la réponse texte. Si Ollama est indisponible, retourne un message d'erreur clair
    au lieu de planter.
    """
    context = build_context(retrieved_chunks)
    answer_language = language_name(detect_question_language(question))
    prompt = PROMPT_TEMPLATE.format(
        history_block=format_history_block(history),
        context=context,
        question=question,
        answer_language=answer_language,
    )

    try:
        return safe_chat(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": LLM_TEMPERATURE, "num_predict": LLM_NUM_PREDICT},
        )
    except OllamaUnavailableError as e:
        return str(e)


if __name__ == "__main__":
    fake_chunks = [{
        "text": "La bande passante du dipôle testé est de 2.4 à 2.5 GHz.",
        "metadata": {"source": "test.pdf", "page_number": 5},
    }]
    print(generate_answer("Quelle est la bande passante du dipôle ?", fake_chunks))
