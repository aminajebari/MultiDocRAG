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
    """
    client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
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
    metadatas = [
        {"source": c["source"], "page_number": c["page_number"], "type": c["type"]}
        for c in chunks
    ]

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
