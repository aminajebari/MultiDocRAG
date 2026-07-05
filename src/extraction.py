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

import fitz  # PyMuPDF
import pdfplumber
from pathlib import Path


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


def extract_tables_by_page(pdf_path: str) -> list[dict]:
    """
    Extrait les tableaux de chaque page avec pdfplumber.

    Retourne une liste de dictionnaires :
        {"page_number": 1, "tables": [[[cell, cell, ...], ...], ...]}
    Chaque tableau est représenté comme une liste de lignes, chaque ligne
    étant une liste de cellules (texte).
    """
    results = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            tables = page.extract_tables()
            if tables:
                results.append({"page_number": i + 1, "tables": tables})
    return results


def table_to_markdown(table: list[list[str]]) -> str:
    """
    Convertit un tableau (liste de listes) en texte Markdown lisible.
    On transforme le tableau en texte pour pouvoir ensuite le "chunker"
    et l'indexer comme n'importe quel autre morceau de texte.
    """
    if not table:
        return ""
    lines = []
    header = table[0]
    lines.append(" | ".join(str(c or "") for c in header))
    lines.append(" | ".join(["---"] * len(header)))
    for row in table[1:]:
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
