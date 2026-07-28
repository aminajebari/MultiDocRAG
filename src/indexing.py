"""
src/indexing.py
================
ÉTAPE 5 du pipeline : stocker les chunks (texte + vecteur + métadonnées)
dans une base vectorielle persistante, ici ChromaDB.

Pourquoi ChromaDB plutôt que Qdrant ?
--------------------------------------
La fiche de stage propose "Qdrant OU ChromaDB". ChromaDB est plus simple à
démarrer car il fonctionne en local, sans serveur ni Docker (mode "embedded").
Qdrant est plus robuste en production mais nécessite de lancer un serveur
(souvent via Docker). Pour un projet de stage / prototype, Chroma suffit
largement et vous fait gagner du temps d'installation.

>>> Si votre encadrant exige Qdrant, remplacez simplement ce fichier par
    l'équivalent utilisant `qdrant-client` — la logique reste identique
    (add / query), seule l'API change légèrement.
"""

import chromadb
from config import VECTOR_STORE_DIR, COLLECTION_NAME
from src.embeddings import embed_texts


def get_collection():
    """
    Ouvre (ou crée si elle n'existe pas encore) la collection Chroma.
    PersistentClient = les données sont sauvegardées sur disque dans
    VECTOR_STORE_DIR et survivent au redémarrage du programme.

    IMPORTANT : on force explicitement la distance COSINUS ("hnsw:space": "cosine").
    Par défaut, ChromaDB utilise la distance L2 (euclidienne), qui n'a pas une
    échelle 0-1 interprétable comme un score de similarité. Nos calculs de score
    (dense_score = 1 - distance, dans retrieval.py) supposent une distance cosinus ;
    sans ce paramètre, les scores obtenus n'ont aucun sens (ils peuvent même être
    négatifs), ce qui rend tout seuil de confiance inutilisable.
    """
    client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def index_chunks(chunks: list[dict]) -> None:
    """
    Indexe une liste de chunks (voir chunking.py pour leur format) dans Chroma.

    Étapes :
      1. Générer l'embedding de chaque chunk (via sentence-transformers).
      2. Envoyer à Chroma : id unique, texte, vecteur, métadonnées.
    """
    if not chunks:
        print("Aucun chunk à indexer.")
        return

    collection = get_collection()

    texts = [c["text"] for c in chunks]
    ids = [c["chunk_id"] for c in chunks]
    metadatas = []
    for c in chunks:
        meta = {"source": c["source"], "page_number": c["page_number"], "type": c["type"]}
        # Les chunks de type "figure_caption" (voir scripts/caption_figures.py) portent
        # aussi le chemin de l'image associée, pour pouvoir la retrouver directement
        # sans avoir à la déduire (voir src/figure_search.py).
        if "figure_path" in c:
            meta["figure_path"] = c["figure_path"]
        if "original_caption" in c:
            meta["original_caption"] = c["original_caption"]
        if "text_in_figure" in c:
            meta["text_in_figure"] = c["text_in_figure"]
        metadatas.append(meta)

    print(f"Génération des embeddings pour {len(chunks)} chunks...")
    vectors = embed_texts(texts)

    print("Envoi vers ChromaDB...")
    collection.upsert(
        ids=ids,
        embeddings=vectors,
        documents=texts,
        metadatas=metadatas,
    )
    print(f"{len(chunks)} chunks indexés avec succès dans la collection '{COLLECTION_NAME}'.")


def get_all_documents_for_bm25() -> tuple[list[str], list[str], list[dict]]:
    """
    Récupère TOUS les chunks stockés (texte + métadonnées) pour construire
    l'index BM25 (sparse) en mémoire — voir src/retrieval.py.

    Retourne (ids, textes, métadonnées) dans le même ordre.
    """
    collection = get_collection()
    data = collection.get(include=["documents", "metadatas"])
    return data["ids"], data["documents"], data["metadatas"]


if __name__ == "__main__":
    ids, docs, metas = get_all_documents_for_bm25()
    print(f"La base contient actuellement {len(ids)} chunks indexés.")
