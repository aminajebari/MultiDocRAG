"""
src/conversation_context.py
=============================
Formatte l'historique de conversation (liste de messages {"role", "content"})
en un bloc de texte à insérer dans les prompts LLM, pour que les réponses
tiennent compte de ce qui a déjà été dit dans la discussion (ex: une question
de suivi comme "et à 5 GHz ?" après une question sur une valeur à 2.4 GHz).

Sans ce module, l'historique transmis par app.py n'était utilisé que pour
détecter les commandes de suivi ("traduis", "résume") et les questions vagues
d'un seul mot — jamais par les LLM qui génèrent réellement les réponses, qui
n'avaient donc aucune mémoire conversationnelle réelle.
"""


def format_history_block(history: list[dict] | None, max_turns: int = 4) -> str:
    """
    `history` : messages précédents, format [{"role": "user"/"assistant",
    "content": "..."}], le plus récent en dernier. Retourne une chaîne vide
    si pas d'historique exploitable.
    """
    if not history:
        return ""

    recent = history[-(max_turns * 2):]
    lines = []
    for m in recent:
        role = "Utilisateur" if m.get("role") == "user" else "Assistant"
        content = (m.get("content") or "").strip()
        if content:
            lines.append(f"{role} : {content}")

    if not lines:
        return ""

    return (
        "### Historique récent de la conversation ###\n"
        + "\n".join(lines)
        + "\n(Cet historique sert UNIQUEMENT à comprendre le contexte d'une "
          "question de suivi — par ex. une référence implicite à ce qui "
          "précède. Ne t'en sers jamais comme source de vérité factuelle : "
          "base ta réponse sur le contexte documentaire fourni plus bas.)\n"
    )
