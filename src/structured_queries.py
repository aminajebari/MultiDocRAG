"""
src/structured_queries.py
============================
Certaines questions ("combien de figures y a-t-il ?", "liste-moi les tableaux")
NE DOIVENT PAS passer par un LLM qui lit 5-10 passages retrouvés et devine un
nombre — c'est structurellement incapable de compter juste, puisqu'il ne voit
qu'un petit échantillon du corpus, jamais l'ensemble.

Ce module répond à ces questions directement à partir des données réelles :
    - outputs/figures/figures_metadata.json (liste EXHAUSTIVE des figures)
    - ChromaDB, chunks de type "table" (liste EXHAUSTIVE des tableaux)

IMPORTANT (correctif) : le mode LISTE ne se déclenche que si la demande est
GÉNÉRIQUE ("liste toutes les figures", "montre-moi tous les tableaux"). Si un
mot-clé descriptif précis est présent ("...de rayonnement horizontal
normalisé"), ce n'est PAS une demande de liste complète mais une recherche
précise — on laisse alors le routeur normal (figure_search) s'en charger,
sinon on renvoyait à tort un dump brut des 342 figures sans rapport avec la
description demandée.
"""

import re
import json

from config import FIGURES_DIR
from src.indexing import get_collection

_COUNT_PATTERN = re.compile(
    r"\b(combien|quel est le nombre|nombre de|how many|number of|count)\b"
    r"|كم\s|عدد|ما\s*عدد",
    re.IGNORECASE,
)

_LIST_TRIGGER_PATTERN = re.compile(
    r"\b(liste[zr]?|donne[- ]?moi (la liste|tous|toutes|ces)|"
    r"montre[- ]?moi (tous|toutes|ces)|show me all|\blist\b|énumère)\b"
    r"|اذكر|اعرض|أعرض|قائمة|كل\s|جميع|كافة",
    re.IGNORECASE,
)

_FIGURE_KEYWORDS = re.compile(
    r"\b(images?|photos?|figures?|diagrammes?|sch[ée]mas?|courbes?|pictures?|graphiques?)\b"
    r"|صور|صورة|شكل|أشكال|اشكال|رسم|رسوم|مخطط|مخططات|منحنى|منحنيات",
    re.IGNORECASE,
)
_TABLE_KEYWORDS = re.compile(r"\b(tableaux?|tables?)\b|جدول|جداول|الجدول|الجداول", re.IGNORECASE)

# Mots à retirer du message avant de juger s'il reste un descripteur précis
_GENERIC_STOPWORDS = {
    "donne", "moi", "la", "le", "les", "de", "des", "du", "un", "une", "ces",
    "tous", "toutes", "liste", "listez", "montre", "montrez", "afficher",
    "affiche", "figures", "figure", "tableaux", "tableau", "images", "image",
    "photos", "photo", "diagrammes", "diagramme", "schémas", "schéma",
    "courbes", "courbe", "pictures", "picture", "graphiques", "graphique",
    "s'il", "vous", "plait", "plaît", "svp",
    # Mots génériques arabes (demande de liste : « اذكر كل الجداول »).
    "اذكر", "اعرض", "أعرض", "قائمة", "كل", "جميع", "كافة", "لي", "من", "فضلك",
    "الصور", "صور", "صورة", "الأشكال", "أشكال", "اشكال", "الشكل", "شكل",
    "الجداول", "جداول", "الجدول", "جدول", "الرسوم", "المخططات", "المنحنيات",
}


def _has_specific_descriptor(message: str) -> bool:
    """
    Vrai si, après avoir retiré les mots génériques de la demande de liste,
    il reste un contenu descriptif substantiel (ex: "rayonnement horizontal
    normalisé") — signe qu'il s'agit d'une RECHERCHE précise, pas d'une
    demande de liste complète.
    """
    words = re.findall(r"\w+", message.lower())
    remaining = [w for w in words if w not in _GENERIC_STOPWORDS and len(w) > 2]
    return len(remaining) >= 2


def detect_structured_intent(message: str) -> str | None:
    """
    Retourne "count", "list", ou None (pas une question structurée générique —
    laisser le routeur normal gérer via recherche sémantique/RAG).
    """
    has_figure_or_table_word = bool(_FIGURE_KEYWORDS.search(message) or _TABLE_KEYWORDS.search(message))
    if not has_figure_or_table_word:
        return None

    if _COUNT_PATTERN.search(message):
        return "count"

    if _LIST_TRIGGER_PATTERN.search(message):
        # Correctif clé : si la demande contient un descripteur précis
        # ("...de rayonnement horizontal normalisé"), ce n'est pas une
        # demande de liste complète mais une recherche -> ne PAS intercepter.
        if _has_specific_descriptor(message):
            return None
        return "list"

    return None


def _load_figures_metadata() -> list[dict]:
    metadata_path = FIGURES_DIR / "figures_metadata.json"
    if not metadata_path.exists():
        return []
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _count_tables() -> int:
    collection = get_collection()
    data = collection.get(where={"type": "table"}, include=[])
    return len(data["ids"])


def handle_count_query(message: str) -> str:
    figures = _load_figures_metadata()
    n_tables = _count_tables()

    sources = {}
    for fig in figures:
        sources[fig["source"]] = sources.get(fig["source"], 0) + 1

    lines = [f"Le document contient **{len(figures)} figure(s)** (images, schémas, courbes) "
             f"et **{n_tables} tableau(x)** au total, d'après l'extraction réelle du PDF."]

    if len(sources) > 1:
        lines.append("\nRépartition par document :")
        for src, count in sources.items():
            lines.append(f"- {src} : {count} figures")

    return "\n".join(lines)


def handle_list_query(message: str, max_items: int = 20) -> str:
    wants_figures = bool(_FIGURE_KEYWORDS.search(message))
    wants_tables = bool(_TABLE_KEYWORDS.search(message))
    if not wants_figures and not wants_tables:
        wants_figures = wants_tables = True

    parts = []

    if wants_figures:
        figures = _load_figures_metadata()
        figures_sorted = sorted(figures, key=lambda f: (f["source"], f["page_number"]))
        parts.append(f"**Figures ({len(figures_sorted)} au total) :**")
        for fig in figures_sorted[:max_items]:
            caption = fig.get("caption") or "(sans légende détectée)"
            parts.append(f"- Page {fig['page_number']} : {caption}")
        if len(figures_sorted) > max_items:
            parts.append(f"... et {len(figures_sorted) - max_items} autres. "
                         f"Précisez une page ou un mot-clé pour affiner la recherche.")

    if wants_tables:
        collection = get_collection()
        data = collection.get(where={"type": "table"}, include=["documents", "metadatas"])
        rows = sorted(zip(data["metadatas"], data["documents"]), key=lambda x: (x[0]["source"], x[0]["page_number"]))
        parts.append(f"\n**Tableaux ({len(rows)} au total) :**")
        for meta, doc in rows[:max_items]:
            preview = doc.strip().split("\n")[0][:80]
            parts.append(f"- Page {meta['page_number']} : {preview}...")
        if len(rows) > max_items:
            parts.append(f"... et {len(rows) - max_items} autres.")

    return "\n".join(parts)


if __name__ == "__main__":
    import sys
    msg = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "combien de figures ?"
    intent = detect_structured_intent(msg)
    print(f"Intent détecté : {intent}")
    if intent == "count":
        print(handle_count_query(msg))
    elif intent == "list":
        print(handle_list_query(msg))
