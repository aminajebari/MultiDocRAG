"""
src/lang_utils.py
===================
Détection heuristique de la langue d'une question (français / anglais /
arabe), pour pouvoir nommer EXPLICITEMENT la langue de réponse attendue
dans le prompt (ex: "réponds en français") plutôt que de compter sur le
LLM pour déduire lui-même "la même langue que la question" — une règle
abstraite que les petits modèles (ex: mistral 7B) suivent mal quand le
contexte documentaire fourni est volontairement dans une autre langue
(normes IEC/UIT-T en anglais), même sur la toute première question d'une
conversation sans historique.

Langues couvertes :
- arabe    : détecté en priorité par la présence de caractères de l'écriture
             arabe (plage Unicode U+0600–U+06FF principalement). L'écriture
             est sans ambiguïté, donc une seule lettre arabe suffit.
- français : accents + mots-outils courants.
- anglais  : mots-outils courants.
Par défaut "fr" si aucun signal (public principal du projet).
"""

import re

# Écriture arabe : arabe de base + supplément + formes de présentation A/B.
_ARABIC_CHARS = re.compile(
    "[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]"
)

_FR_MARKERS = re.compile(
    r"[éèêëàâîïôûùç]"
    r"|\b(le|la|les|des|une|un|est|dans|pour|avec|selon|décri(?:re|vez|s)|"
    r"expliqu(?:er|ez)|quel|quelle|quels|quelles|comment|pourquoi|combien|"
    r"qu'est-ce|processus|produit|conformité)\b",
    re.IGNORECASE,
)

_EN_MARKERS = re.compile(
    r"\b(the|is|are|what|how|why|describe|explain|according|which|does|do|"
    r"can|please|process|product|compliance)\b",
    re.IGNORECASE,
)


def is_arabic(text: str) -> bool:
    """Vrai si le texte contient au moins un caractère de l'écriture arabe."""
    return bool(_ARABIC_CHARS.search(text or ""))


def detect_question_language(text: str) -> str:
    """
    Retourne "ar", "en" ou "fr".
    - "ar" dès qu'un caractère arabe est présent (écriture sans ambiguïté).
    - sinon "en" si les marqueurs anglais l'emportent.
    - "fr" par défaut (public principal du projet) si ambigu.
    """
    if is_arabic(text):
        return "ar"
    fr_hits = len(_FR_MARKERS.findall(text or ""))
    en_hits = len(_EN_MARKERS.findall(text or ""))
    return "en" if en_hits > fr_hits else "fr"


def language_name(code: str) -> str:
    return {"en": "anglais", "ar": "arabe"}.get(code, "français")
