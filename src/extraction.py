"""
src/extraction.py
==================
ÉTAPE 1 du pipeline : extraction structurée du contenu des PDF.

Pourquoi deux bibliothèques différentes ?
------------------------------------------
- PyMuPDF (fitz)  -> rapide, excellent pour extraire le texte brut page par page
                     et pour rendre une page entière en image (utile pour les figures).
- pdfplumber      -> moins rapide mais BEAUCOUP plus précis pour repérer les
                     tableaux et leur structure en lignes/colonnes.

On combine donc les deux : PyMuPDF pour le texte général, pdfplumber pour les tableaux.
Aucun OCR n'est utilisé car les PDF sont "numériques" (texte déjà encodé), pas scannés.
"""

import re
import fitz  # PyMuPDF
import pdfplumber
from pathlib import Path

TABLE_CAPTION_PATTERN = re.compile(
    r"^\s*(table|tableau|tab\.?)\s*[A-Za-z]{0,3}[\.\-]?\s*\d+", re.IGNORECASE
)
TABLE_CAPTION_SEARCH_MARGIN_PT = 30  # les titres de tableau sont conventionnellement juste au-dessus


def _get_text_blocks(page: "fitz.Page") -> list[dict]:
    blocks = []
    for b in page.get_text("blocks"):
        x0, y0, x1, y1, text, block_no, block_type = b
        if block_type == 0:
            blocks.append({"bbox": (x0, y0, x1, y1), "text": text.strip()})
    return blocks


def _find_table_caption(table_bbox: tuple, text_blocks: list[dict]) -> str:
    """
    Cherche le titre d'un tableau ("Table B.3 -- Antenna variables") juste
    au-dessus de sa zone. Contrairement aux figures (légende en dessous), la
    convention des normes IEC/UIT place le titre du tableau AU-DESSUS.

    CORRECTIF (bug observé) : sans ce titre, un tableau générique de symboles
    ("Variable | Unité | Description") n'a aucun moyen de se distinguer
    sémantiquement d'un autre tableau sans rapport -- ex: "Table B.3 --
    Antenna variables" restait introuvable pour la question "table of
    antenna variables", éclipsé par un tableau totalement différent (liste
    de stations de base numérotées, "Table B.20") qui partage juste les mots
    "antenna"/"table" dans son contenu brut.
    """
    x0, y0, x1, y1 = table_bbox
    candidates = [
        b for b in text_blocks
        if y0 - TABLE_CAPTION_SEARCH_MARGIN_PT <= b["bbox"][3] <= y0
        and b["bbox"][0] < x1 and b["bbox"][2] > x0
    ]
    candidates.sort(key=lambda b: -b["bbox"][3])  # le plus proche du tableau d'abord
    for b in candidates:
        if TABLE_CAPTION_PATTERN.match(b["text"]):
            return " ".join(b["text"].split())
    return ""


def extract_text_by_page(pdf_path: str) -> list[dict]:
    """
    Extrait le texte brut de chaque page d'un PDF avec PyMuPDF.

    Retourne une liste de dictionnaires, un par page :
        {"page_number": 1, "text": "..."}
    """
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text("text")  # "text" = extraction texte simple (ordre de lecture)
        pages.append({"page_number": i + 1, "text": text})
    doc.close()
    return pages


def _is_real_table(table: list[list]) -> bool:
    """
    Écarte les faux positifs de détection de tableau de pdfplumber : une ligne
    d'en-tête/pied de page ou un bloc de métadonnées (numéro d'édition, date,
    DOI...) est parfois détecté à tort comme un "tableau" à une seule ligne.
    CORRECTIF (bug observé) : un tel faux tableau ("| 7.0 | | ITU-T K.52 | |
    2024-08-13 | ... |") indexé comme chunk "table" pouvait ensuite être
    retourné par erreur, avec un bon score, pour une question générale
    mentionnant simplement le nom du document (correspondance purement
    lexicale sur "ITU-T K.52", sans aucune vraie donnée normative dedans).
    Un vrai tableau normatif a toujours au moins une ligne de données
    au-delà de l'en-tête, avec un contenu substantiel.
    """
    if len(table) < 2:  # pas de ligne de données au-delà de l'en-tête
        return False
    non_empty_chars = sum(len(str(c).strip()) for row in table for c in row if c)
    return non_empty_chars >= 20


def extract_tables_by_page(pdf_path: str) -> list[dict]:
    """
    Extrait les tableaux de chaque page avec pdfplumber, avec leur titre
    d'origine ("Table X -- ...") quand il est trouvable (voir
    _find_table_caption) -- utilise PyMuPDF en parallèle pour localiser ce
    titre par position, pdfplumber ne donnant que le contenu des cellules.

    Retourne une liste de dictionnaires :
        {"page_number": 1, "tables": [{"rows": [[cell, ...], ...], "caption": "..."}]}
    """
    results = []
    doc = fitz.open(pdf_path)
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text_blocks = _get_text_blocks(doc[i])
            page_tables = []
            for t in page.find_tables():
                rows = t.extract()
                if not _is_real_table(rows):
                    continue
                page_tables.append({
                    "rows": rows,
                    "caption": _find_table_caption(t.bbox, text_blocks),
                })
            if page_tables:
                results.append({"page_number": i + 1, "tables": page_tables})
    doc.close()
    return results


def table_to_markdown(table: dict) -> str:
    """
    Convertit un tableau ({"rows": [...], "caption": "..."}) en texte Markdown
    lisible, précédé de son titre d'origine s'il a été trouvé. On transforme
    le tableau en texte pour pouvoir ensuite le "chunker" et l'indexer comme
    n'importe quel autre morceau de texte -- le titre est ce qui permet à la
    recherche sémantique de distinguer ce tableau d'un autre qui lui ressemble
    en surface (voir _find_table_caption).
    """
    rows = table["rows"]
    if not rows:
        return ""
    lines = []
    if table.get("caption"):
        lines.append(table["caption"])
    header = rows[0]
    lines.append(" | ".join(str(c or "") for c in header))
    lines.append(" | ".join(["---"] * len(header)))
    for row in rows[1:]:
        lines.append(" | ".join(str(c or "") for c in row))
    return "\n".join(lines)


def extract_document(pdf_path: str) -> dict:
    """
    Fonction principale de ce module : extrait TOUT le contenu structuré
    d'un PDF (texte + tableaux convertis en markdown), organisé page par page.

    Retourne :
        {
            "source": "nom_du_fichier.pdf",
            "pages": [
                {"page_number": 1, "text": "...", "tables_markdown": ["| a | b |\n..."]},
                ...
            ]
        }
    """
    text_pages = extract_text_by_page(pdf_path)
    table_pages = extract_tables_by_page(pdf_path)

    # indexer les tableaux par numéro de page pour les retrouver rapidement
    tables_by_page = {tp["page_number"]: tp["tables"] for tp in table_pages}

    pages = []
    for tp in text_pages:
        page_number = tp["page_number"]
        tables_md = [table_to_markdown(t) for t in tables_by_page.get(page_number, [])]
        pages.append({
            "page_number": page_number,
            "text": tp["text"],
            "tables_markdown": tables_md,
        })

    return {
        "source": Path(pdf_path).name,
        "pages": pages,
    }


if __name__ == "__main__":
    # Petit test manuel : python src/extraction.py chemin/vers/fichier.pdf
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage : python src/extraction.py <chemin_du_pdf>")
        sys.exit(1)

    result = extract_document(sys.argv[1])
    print(json.dumps(result, indent=2, ensure_ascii=False)[:2000])  # aperçu
