"""
src/generation.py
==================
ÉTAPE 7 du pipeline : donner les chunks retrouvés (le "contexte") + la question
à un LLM, pour qu'il rédige une réponse en langage naturel, SOURCÉE.

Pourquoi Ollama ?
-----------------
Ollama permet de faire tourner un LLM léger (ex: Mistral-7B quantifié) en
LOCAL, sur un ordinateur portable, sans clé API payante. C'est idéal pour
un projet de stage. Étapes d'installation détaillées dans le README.md.

Si vous préférez utiliser directement Hugging Face `transformers`
(nécessite un GPU costaud), le code est structuré pour que vous puissiez
remplacer uniquement la fonction `generate_answer` ci-dessous.
"""

import ollama
from config import LLM_MODEL_NAME, LLM_TEMPERATURE

PROMPT_TEMPLATE = """Tu es un assistant technique spécialisé dans les documents normatifs et techniques (normes IEC, UIT-T, manuels d'équipements).

Réponds à la question UNIQUEMENT à partir du contexte fourni ci-dessous.
Si le contexte ne permet pas de répondre, dis clairement que l'information n'est pas disponible dans les documents fournis.
Cite systématiquement le document source et le numéro de page entre parenthèses, par exemple (source: norme_IEC61850.pdf, page 12).

### Contexte ###
{context}

### Question ###
{question}

### Réponse ###
"""


def build_context(chunks: list[dict]) -> str:
    """
    Assemble les chunks retrouvés (retrieval.py) en un seul bloc de texte
    lisible par le LLM, avec la source et la page indiquées pour chaque chunk.
    """
    blocks = []
    for c in chunks:
        meta = c["metadata"]
        blocks.append(f"[Source: {meta['source']}, page {meta['page_number']}]\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(question: str, retrieved_chunks: list[dict]) -> str:
    """
    Appelle le LLM (via Ollama) avec le contexte + la question, retourne la réponse texte.
    """
    context = build_context(retrieved_chunks)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    response = ollama.chat(
        model=LLM_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": LLM_TEMPERATURE},
    )
    return response["message"]["content"]


if __name__ == "__main__":
    # Test avec un contexte factice
    fake_chunks = [{
        "text": "La bande passante du dipôle testé est de 2.4 à 2.5 GHz.",
        "metadata": {"source": "test.pdf", "page_number": 5},
    }]
    print(generate_answer("Quelle est la bande passante du dipôle ?", fake_chunks))
