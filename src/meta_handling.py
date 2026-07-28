"""
src/meta_handling.py
======================
Deux catégories de messages qui NE DOIVENT PAS relancer une recherche dans
le corpus de documents :

1. COMMANDES DE SUIVI portant sur la réponse précédente ("traduis en anglais",
   "reformule plus simplement", "résume", "explique autrement"). Sans ce
   module, ces messages étaient envoyés tels quels à la recherche hybride, qui
   retrouvait des passages sans rapport (ex: "traduit it in english" → le
   système cherchait un passage parlant de traduction dans le PDF, au lieu de
   simplement traduire sa PROPRE réponse précédente).

2. QUESTIONS SUR L'ASSISTANT LUI-MÊME ("es-tu précis ?", "quel modèle es-tu ?").
   Ce ne sont pas des questions sur le contenu des documents : les laisser
   passer par le RAG produit une fausse citation forcée (le système invente un
   lien avec un passage sans rapport plutôt que de répondre honnêtement).
"""

import re
import ollama
from config import LLM_MODEL_NAME, LLM_TEMPERATURE

_META_TRANSFORM_PATTERN = re.compile(
    r"\b("
    r"traduis|traduit|traduire|translate|"
    r"reformule|reformuler|rephrase|"
    r"r[ée]sume|r[ée]sumer|summarize|summarise|"
    r"explique autrement|explain differently|explain again|"
    r"plus simple|plus court|plus clair|"
    r"en anglais|in english|en fran[çc]ais|in french"
    r")\b",
    re.IGNORECASE,
)

_SELF_REFERENTIAL_PATTERN = re.compile(
    r"\b("
    r"qui es[- ]tu|who are you|es[- ]tu (pr[ée]cis|fiable|s[uû]r)|"
    r"are you (accurate|reliable|sure|precise)|call yourself|"
    r"what model|quel mod[èe]le|es[- ]tu claude|are you claude|"
    r"comment tu fonctionnes|how do you work|ton avis|your opinion"
    r")\b",
    re.IGNORECASE,
)


def is_meta_transform_request(message: str) -> bool:
    """Vrai si le message demande de transformer la réponse précédente (traduire, résumer...)."""
    return bool(_META_TRANSFORM_PATTERN.search(message))


def is_self_referential_question(message: str) -> bool:
    """Vrai si la question porte sur l'assistant lui-même, pas sur les documents."""
    return bool(_SELF_REFERENTIAL_PATTERN.search(message))


def handle_meta_transform(message: str, previous_answer: str) -> str:
    """
    Applique l'instruction de l'utilisateur (traduire/reformuler/résumer...)
    directement à la réponse précédente, sans toucher au corpus de documents.
    """
    prompt = (
        "Voici une réponse précédemment donnée à l'utilisateur :\n"
        "---\n"
        f"{previous_answer}\n"
        "---\n\n"
        f"Instruction de l'utilisateur : {message}\n\n"
        "Applique cette instruction UNIQUEMENT au texte ci-dessus (traduire, reformuler, "
        "résumer, etc. selon la demande). Ne modifie pas le sens, n'ajoute aucune "
        "information qui n'y figure pas déjà. Donne uniquement le résultat, sans préambule."
    )
    response = ollama.chat(
        model=LLM_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": LLM_TEMPERATURE},
    )
    return response["message"]["content"].strip()


def handle_self_referential_question(message: str) -> str:
    """
    Réponse honnête et directe à une question sur l'assistant lui-même,
    sans fausse citation d'un passage du document sans rapport.
    """
    return (
        "Je suis un assistant local (pas Claude) qui s'appuie sur des modèles open-source "
        "exécutés via Ollama — un LLM texte (Mistral) pour les questions générales, et un "
        "modèle de vision (Qwen2.5-VL) pour analyser les figures. Je n'ai pas de jugement "
        "sur ma propre fiabilité : mes réponses sont construites pour rester strictement "
        "ancrées sur le contenu réellement extrait des documents indexés, et je réponds "
        "explicitement que je ne sais pas plutôt que d'inventer quand l'information n'y "
        "figure pas. Cette question ne concerne pas le contenu d'un document, donc je n'y "
        "réponds pas en citant une source."
    )
