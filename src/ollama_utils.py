"""
src/ollama_utils.py
=====================
Wrapper centralisé pour TOUS les appels à Ollama dans le projet.

Deux protections appliquées automatiquement à chaque réponse :

1. Gestion des pannes : si Ollama est injoignable, un message clair est
   retourné au lieu de faire planter toute l'application (voir
   OllamaUnavailableError).

2. Nettoyage de notation mathématique (NOUVEAU) : les modèles (surtout le
   modèle de vision) produisent parfois du LaTeX mal formé — par exemple
   "( L_{\\text{eff}} )" au lieu d'un texte lisible. Streamlit ne rend pas ça
   comme des vraies formules (il faudrait des délimiteurs $...$), donc ça
   s'affiche brut et illisible. On nettoie systématiquement ce genre de
   notation en texte simple, en plus d'une consigne explicite dans les
   prompts pour que le modèle évite ça dès le départ.
"""

import re
import ollama

OLLAMA_UNAVAILABLE_MESSAGE = (
    "⚠️ Le modèle local (Ollama) n'est pas accessible. Vérifiez qu'Ollama est "
    "bien démarré (`ollama serve` dans un terminal, ou l'application Ollama "
    "lancée), puis réessayez."
)


class OllamaUnavailableError(Exception):
    """Levée quand Ollama est injoignable ou renvoie une erreur — message déjà utilisateur-friendly."""
    pass


# Symboles grecs LaTeX les plus courants dans les documents techniques,
# convertis en vrais caractères Unicode (lisibles directement, sans backslash).
_GREEK_LETTERS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "Delta": "Δ",
    "theta": "θ", "phi": "φ", "Phi": "Φ", "lambda": "λ", "mu": "μ",
    "pi": "π", "sigma": "σ", "Sigma": "Σ", "omega": "ω", "Omega": "Ω",
    "epsilon": "ε", "eta": "η", "rho": "ρ", "tau": "τ", "psi": "ψ",
}


def clean_math_notation(text: str) -> str:
    """
    Convertit la notation LaTeX mal formée (ou mal rendue hors contexte LaTeX)
    en texte simple lisible :
        "( L_{\\text{eff}} )"      -> "L_eff"
        "\\frac{a}{b}"              -> "a/b"
        "\\beta"                    -> "β"
        "\\text{quelque chose}"     -> "quelque chose"

    CORRECTIF (LaTeX imbriqué) : un seul passage de ces substitutions ne
    suffisait pas pour des cas imbriqués comme "\\frac{L_{\\text{eff}}}{2}" —
    au premier passage, \\frac{...}{...} ne matchait pas car son 1er groupe
    contenait encore des accolades (\\text{eff}), donc \\frac restait tel
    quel et finissait mutilé en "fracL_eff2" (le "/2" disparaissait). On
    boucle donc sur ces mêmes substitutions jusqu'à stabilisation : le 1er
    passage résout \\text{eff} -> eff (accolades internes disparaissent),
    ce qui permet au 2e passage de résoudre \\frac{...}{...} correctement.
    """
    if not text:
        return text

    previous = None
    iterations = 0
    while text != previous and iterations < 6:
        previous = text

        # \frac{a}{b} -> a/b (seulement une fois a et b sans accolades imbriquées)
        text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", text)

        # \text{...} -> ... (garder juste le contenu)
        text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)

        # Lettres grecques en notation LaTeX -> caractère Unicode réel
        for name, symbol in _GREEK_LETTERS.items():
            text = re.sub(rf"\\{name}\b", symbol, text)

        # Indices/exposants restants du type X_{yyy} -> X_yyy (retire les accolades)
        text = re.sub(r"_\{([^{}]*)\}", r"_\1", text)
        text = re.sub(r"\^\{([^{}]*)\}", r"^\1", text)

        iterations += 1

    # Backslash restants devant un mot (commandes LaTeX non traitées ci-dessus)
    # -> on retire juste le backslash, garde le mot lisible
    text = re.sub(r"\\([a-zA-Z]+)", r"\1", text)

    # Accolades orphelines restantes -> supprimées
    text = text.replace("{", "").replace("}", "")

    return text


def safe_chat(model: str, messages: list[dict], options: dict | None = None) -> str:
    """
    Appelle ollama.chat() de façon protégée. Retourne le contenu de la réponse
    (str, nettoyé de toute notation LaTeX mal formée) en cas de succès.
    Lève OllamaUnavailableError en cas d'échec.
    """
    try:
        response = ollama.chat(model=model, messages=messages, options=options or {})
        return clean_math_notation(response["message"]["content"])
    except Exception as e:
        raise _translate_error(e, model) from e


def safe_chat_with_image(model: str, prompt: str, image_b64: str, options: dict | None = None) -> str:
    """Variante de safe_chat pour les appels au modèle de vision (avec image en base64)."""
    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt, "images": [image_b64]}],
            options=options or {},
        )
        return clean_math_notation(response["message"]["content"])
    except Exception as e:
        raise _translate_error(e, model) from e


def _translate_error(e: Exception, model: str) -> "OllamaUnavailableError":
    """Convertit une exception Ollama/réseau brute en message clair pour l'utilisateur."""
    error_text = str(e).lower()

    if "actively refused" in error_text or "connect" in error_text or "connection" in error_text:
        return OllamaUnavailableError(OLLAMA_UNAVAILABLE_MESSAGE)

    if "not found" in error_text and model.lower() in error_text:
        return OllamaUnavailableError(
            f"⚠️ Le modèle '{model}' n'est pas installé dans Ollama. "
            f"Lancez : `ollama pull {model}`"
        )

    return OllamaUnavailableError(
        f"⚠️ Une erreur est survenue en contactant le modèle local ({model}) : {e}"
    )
