"""
src/chunking.py
================
ÉTAPE 3 du pipeline : découpage ("chunking") du texte extrait en petits
morceaux ("chunks") adaptés à l'indexation vectorielle.

Pourquoi chunker ?
------------------
Un LLM et un moteur de recherche vectorielle fonctionnent mieux sur des
petits morceaux de texte cohérents (quelques phrases/paragraphes) plutôt
que sur un document entier de 50 pages. On découpe donc chaque page en
chunks de taille contrôlée, avec un léger chevauchement pour ne pas couper
une idée importante pile au milieu.

Chaque chunk garde des métadonnées (source du PDF, numéro de page) pour
pouvoir toujours "remonter à la source" et citer le document d'origine.
"""

from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Découpe un texte long en morceaux de taille ~chunk_size caractères,
    avec un chevauchement de `overlap` caractères entre chaque morceau.

    On essaie de couper sur une fin de phrase (point, saut de ligne) plutôt
    qu'au milieu d'un mot, pour garder des chunks lisibles.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # Chercher le point de coupure "propre" le plus proche : fin de phrase
        # (point latin, mais aussi ponctuation de fin de phrase arabe : « ؟ »
        # point d'interrogation, « ؛ » point-virgule, « ۔ » point) ou saut de
        # ligne. Sans les variantes arabes, un texte arabe (sans « . » latin)
        # n'aurait aucun point de coupure propre et serait tranché en plein mot.
        if end < text_length:
            cut_candidates = [
                text.rfind(".", start, end),
                text.rfind("\n", start, end),
                text.rfind("؟", start, end),
                text.rfind("؛", start, end),
                text.rfind("۔", start, end),
            ]
            best_cut = max(cut_candidates)
            if best_cut > start + int(chunk_size * 0.5):  # éviter des chunks trop courts
                end = best_cut + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # avancer en reculant de `overlap` caractères pour créer le chevauchement
        start = end - overlap if end - overlap > start else end

    return chunks


def chunk_document(extracted_doc: dict) -> list[dict]:
    """
    Prend le résultat de extraction.extract_document() et produit une liste
    de chunks prêts à être indexés.

    Chaque chunk est un dictionnaire :
        {
            "chunk_id": "nom_fichier_p3_c0",
            "text": "...",
            "source": "nom_fichier.pdf",
            "page_number": 3,
            "type": "text" | "table",
        }
    """
    all_chunks = []
    source = extracted_doc["source"]

    for page in extracted_doc["pages"]:
        page_number = page["page_number"]

        # 1) Chunker le texte normal de la page
        text_chunks = split_text(page["text"])
        for i, chunk_text in enumerate(text_chunks):
            all_chunks.append({
                "chunk_id": f"{source}_p{page_number}_text{i}",
                "text": chunk_text,
                "source": source,
                "page_number": page_number,
                "type": "text",
            })

        # 2) Garder les tableaux comme chunks À PART (ne pas les mélanger au texte)
        #    car un tableau normatif a une structure importante à préserver telle quelle.
        for j, table_md in enumerate(page.get("tables_markdown", [])):
            if table_md.strip():
                all_chunks.append({
                    "chunk_id": f"{source}_p{page_number}_table{j}",
                    "text": table_md,
                    "source": source,
                    "page_number": page_number,
                    "type": "table",
                })

    return all_chunks


if __name__ == "__main__":
    # Test rapide avec un texte factice
    sample = "Ceci est une phrase. " * 100
    result = split_text(sample, chunk_size=200, overlap=50)
    print(f"{len(result)} chunks générés depuis le texte de test.")
