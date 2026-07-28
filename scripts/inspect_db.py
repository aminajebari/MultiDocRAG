"""
scripts/inspect_db.py
======================
Petit script pour INSPECTER le contenu actuel de la base ChromaDB.
Utile pour vérifier ce qui a été indexé après un `python scripts/ingest.py`.

Usage :
    python scripts/inspect_db.py                  -> résumé global
    python scripts/inspect_db.py --sample 10       -> affiche 10 chunks au hasard
    python scripts/inspect_db.py --source mon.pdf  -> affiche seulement les chunks de ce PDF
    python scripts/inspect_db.py --type table       -> affiche seulement les chunks de type "table"
"""

import sys
import argparse
from pathlib import Path
from collections import Counter

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.indexing import get_collection


def main():
    parser = argparse.ArgumentParser(description="Inspecter le contenu de ChromaDB")
    parser.add_argument("--sample", type=int, default=5, help="Nombre de chunks à afficher (défaut: 5)")
    parser.add_argument("--source", type=str, default=None, help="Filtrer par nom de fichier source")
    parser.add_argument("--type", type=str, default=None, choices=["text", "table", "figure_caption"], help="Filtrer par type de chunk")
    args = parser.parse_args()

    collection = get_collection()
    total = collection.count()
    print(f"\n📊 Total de chunks indexés : {total}\n")

    if total == 0:
        print("La base est vide. Avez-vous lancé `python scripts/ingest.py` ?")
        return

    # Récupérer TOUT (id, texte, métadonnées) pour faire des stats et un filtrage simple
    data = collection.get(include=["documents", "metadatas"])
    ids, docs, metas = data["ids"], data["documents"], data["metadatas"]

    # --- Résumé par source et par type ---
    sources = Counter(m["source"] for m in metas)
    types = Counter(m["type"] for m in metas)

    print("📁 Répartition par document source :")
    for src, count in sources.items():
        print(f"   - {src} : {count} chunks")

    print("\n🏷️  Répartition par type :")
    for t, count in types.items():
        print(f"   - {t} : {count} chunks")

    # --- Filtrage optionnel ---
    filtered = list(zip(ids, docs, metas))
    if args.source:
        filtered = [(i, d, m) for i, d, m in filtered if args.source.lower() in m["source"].lower()]
    if args.type:
        filtered = [(i, d, m) for i, d, m in filtered if m["type"] == args.type]

    print(f"\n🔎 Aperçu de {min(args.sample, len(filtered))} chunk(s) "
          f"(sur {len(filtered)} correspondant aux filtres) :\n")

    for chunk_id, doc_text, meta in filtered[:args.sample]:
        print(f"--- {chunk_id} ---")
        print(f"Source : {meta['source']} | Page : {meta['page_number']} | Type : {meta['type']}")
        preview = doc_text[:300].replace("\n", " ")
        print(f"Texte  : {preview}{'...' if len(doc_text) > 300 else ''}")
        print()


if __name__ == "__main__":
    main()
