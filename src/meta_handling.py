"""
src/meta_handling.py
======================
Gère les commandes de suivi (traduire/reformuler/résumer) et les questions
sur l'assistant lui-même. Utilise maintenant src/ollama_utils.safe_chat.
"""

import re
from config import LLM_MODEL_NAME, LLM_TEMPERATURE, LLM_NUM_PREDICT
from src.ollama_utils import safe_chat, OllamaUnavailableError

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
    return bool(_META_TRANSFORM_PATTERN.search(message))


def is_self_referential_question(message: str) -> bool:
    return bool(_SELF_REFERENTIAL_PATTERN.search(message))


def handle_meta_transform(message: str, previous_answer: str) -> str:
    """Applique l'instruction de l'utilisateur directement à la réponse précédente."""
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
    try:
        return safe_chat(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": LLM_TEMPERATURE, "num_predict": LLM_NUM_PREDICT},
        )
    except OllamaUnavailableError as e:
        return str(e)


def handle_self_referential_question(message: str) -> str:
    """Réponse honnête et directe à une question sur l'assistant lui-même."""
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
