"""
src/query_rewrite.py
======================
Technique RAG classique : avant de chercher dans la base vectorielle, on
demande à un LLM local de "nettoyer" la question de l'utilisateur : corriger
les fautes d'orthographe/de frappe, clarifier une formulation maladroite,
et en extraire l'intention centrale — sans changer le sens.

Pourquoi ?
----------
La recherche vectorielle (embeddings) est déjà assez tolérante aux petites
fautes, mais une question mal formulée, bourrée de fautes, ou qui mélange
plusieurs idées dans une seule phrase (ex: "en donnant une analyse detaillee
et en se referant selement de la courbe...") peut diluer le signal utile pour
la recherche. En passant d'abord par un LLM qui reformule proprement, on
améliore la qualité de la recherche ET la clarté de la question finale posée
au modèle de vision/génération.

Cette étape utilise un modèle LÉGER et RAPIDE (LLM_MODEL_NAME, ex: mistral),
pas le modèle de vision, car c'est une tâche purement textuelle et rapide.
"""

import ollama
from config import LLM_MODEL_NAME

REWRITE_PROMPT_TEMPLATE = """Tu corriges et clarifies une question technique, sans changer son sens ni ajouter d'information.

Tâche :
1. Corrige les fautes d'orthographe et de frappe.
2. Clarifie la formulation si elle est maladroite (garde le français ou l'anglais tel quel, ne traduis pas).
3. Garde TOUTE l'intention originale (ce qui est demandé, les conditions, les instructions de format).
4. Ne réponds PAS à la question, ne l'invente pas, ne l'étoffe pas avec des informations que tu ne connais pas.

Réponds UNIQUEMENT avec la question corrigée, sans préambule ni explication.

Question originale : {raw_question}

Question corrigée :"""


def rewrite_query(raw_question: str) -> str:
    """
    Corrige et clarifie une question en langage naturel via un LLM local léger.
    En cas d'échec (Ollama indisponible, erreur), retourne la question originale
    telle quelle plutôt que de faire planter le pipeline.
    """
    prompt = REWRITE_PROMPT_TEMPLATE.format(raw_question=raw_question)
    try:
        response = ollama.chat(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.0},  # déterministe : on veut une correction, pas de créativité
        )
        rewritten = response["message"]["content"].strip()
        # Garde-fou : si la réponse est vide ou anormalement différente (ex: le
        # modèle a répondu autre chose qu'une reformulation), on garde l'original.
        if not rewritten or len(rewritten) < len(raw_question) * 0.3:
            return raw_question
        return rewritten
    except Exception as e:
        print(f"⚠️ Réécriture de requête échouée ({e}), utilisation de la question originale.")
        return raw_question


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage : python -m src.query_rewrite \"votre question avec des fautes\"")
        sys.exit(1)

    raw = " ".join(sys.argv[1:])
    print(f"Original  : {raw}")
    print(f"Corrigée  : {rewrite_query(raw)}")
