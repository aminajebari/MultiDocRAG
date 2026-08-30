"""
src/retrieval.py
=================
ÉTAPE 6 du pipeline : retrouver les chunks les plus pertinents pour une
question donnée, en combinant DEUX méthodes complémentaires :

1. Recherche DENSE (sémantique) : compare le vecteur de la question aux
   vecteurs des chunks. Trouve des chunks proches en SENS, même si les mots
   exacts diffèrent (ex : "câble" vs "conducteur").

2. Recherche SPARSE (BM25) : compare les mots-clés exacts. Très efficace
   pour les termes techniques précis (ex : "IEC 61850", "S11", "VNA") que
   la recherche dense peut parfois "diluer".

On fusionne les deux classements (hybrid search) pour avoir le meilleur
des deux mondes : précision sur les termes techniques + compréhension
du sens général.
"""

import re

from rank_bm25 import BM25Okapi

from config import TOP_K_DENSE, TOP_K_SPARSE, TOP_K_FINAL, HYBRID_ALPHA
from src.embeddings import embed_query
from src.indexing import get_collection, get_all_documents_for_bm25

# CORRECTIF (latence) : sparse_search() reconstruisait l'index BM25 EN ENTIER
# (récupération de tous les chunks + tokenisation + calcul des fréquences) à
# CHAQUE question — coûteux et strictement redondant tant que le corpus n'a
# pas changé. On le construit une seule fois par processus et on le réutilise.
# invalidate_bm25_cache() doit être appelée après toute nouvelle indexation
# dans le MÊME processus (ex: upload de PDF depuis l'app Streamlit) pour que
# les nouveaux chunks soient pris en compte par la recherche sparse.
_bm25_cache: dict = {"bm25": None, "ids": None, "docs": None, "metas": None}

# Diacritiques arabes (tashkîl) + tatwîl (ـ, allongement purement graphique).
_ARABIC_DIACRITICS = re.compile(r"[ًٌٍَُِّْٰـ]")


def _tokenize(text: str) -> list[str]:
    """
    Tokenisation partagée entre la construction de l'index BM25 et la requête
    (elles DOIVENT être identiques, sinon les termes ne correspondent plus).

    Pour l'arabe : on retire les diacritiques et le tatwîl, et on normalise
    les variantes d'une même lettre (أ إ آ -> ا, ى -> ي, ة -> ه) — les textes
    et les questions ne les écrivent pas de façon cohérente, sans quoi
    « الهوائي » et « الهوائى » seraient traités comme deux mots différents.
    Sans effet sur le français/anglais.
    """
    text = _ARABIC_DIACRITICS.sub("", text.lower())
    text = text.translate(str.maketrans("أإآىة", "ااايه"))
    return text.split()


def invalidate_bm25_cache() -> None:
    """Force la reconstruction de l'index BM25 en mémoire au prochain appel."""
    _bm25_cache["bm25"] = None


def _get_bm25_index() -> tuple:
    if _bm25_cache["bm25"] is None:
        ids, docs, metas = get_all_documents_for_bm25()
        bm25 = BM25Okapi([_tokenize(doc) for doc in docs]) if docs else None
        _bm25_cache.update(bm25=bm25, ids=ids, docs=docs, metas=metas)
    return _bm25_cache["bm25"], _bm25_cache["ids"], _bm25_cache["docs"], _bm25_cache["metas"]


def dense_search(query: str, top_k: int = TOP_K_DENSE) -> list[dict]:
    """Recherche vectorielle (sémantique) dans ChromaDB."""
    collection = get_collection()
    query_vector = embed_query(query)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
    )

    hits = []
    for i in range(len(results["ids"][0])):
        hits.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            # Chroma renvoie une distance (plus petit = plus proche) ; on la convertit en score de similarité
            "dense_score": 1 - results["distances"][0][i],
        })
    return hits


def dense_search_filtered(query: str, chunk_type: str, top_k: int = TOP_K_DENSE) -> list[dict]:
    """
    Recherche vectorielle limitée à un TYPE de chunk précis (ex: "figure_caption").
    Utilisé pour retrouver une figure à partir de sa description en langage naturel,
    sans chercher parmi le texte normal ou les tableaux.
    """
    collection = get_collection()
    query_vector = embed_query(query)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where={"type": chunk_type},
    )

    hits = []
    for i in range(len(results["ids"][0])):
        hits.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "dense_score": 1 - results["distances"][0][i],
        })
    return hits


def sparse_search(query: str, top_k: int = TOP_K_SPARSE) -> list[dict]:
    """Recherche par mots-clés (BM25) sur l'ensemble des chunks indexés."""
    bm25, ids, docs, metas = _get_bm25_index()
    if not docs or bm25 is None:
        return []

    tokenized_query = _tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    # trier par score décroissant et garder les top_k
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    hits = []
    for idx in ranked_indices:
        hits.append({
            "chunk_id": ids[idx],
            "text": docs[idx],
            "metadata": metas[idx],
            "sparse_score": float(scores[idx]),
        })
    return hits


def _normalize_scores(hits: list[dict], key: str) -> dict:
    """Ramène les scores d'une liste de hits entre 0 et 1 (normalisation min-max)."""
    if not hits:
        return {}
    values = [h[key] for h in hits]
    min_v, max_v = min(values), max(values)
    span = (max_v - min_v) or 1e-9
    return {h["chunk_id"]: (h[key] - min_v) / span for h in hits}


def hybrid_search(query: str, top_k: int = TOP_K_FINAL, alpha: float = HYBRID_ALPHA) -> list[dict]:
    """
    Fusionne dense_search et sparse_search en un seul classement.

    `alpha` contrôle le poids de chaque méthode :
        score_final = alpha * score_dense_normalisé + (1 - alpha) * score_sparse_normalisé
    """
    dense_hits = dense_search(query, top_k=TOP_K_DENSE)
    sparse_hits = sparse_search(query, top_k=TOP_K_SPARSE)

    dense_norm = _normalize_scores(dense_hits, "dense_score")
    sparse_norm = _normalize_scores(sparse_hits, "sparse_score")

    # rassembler tous les chunks candidats (union des deux recherches) sans doublon
    all_chunks = {h["chunk_id"]: h for h in dense_hits}
    for h in sparse_hits:
        all_chunks.setdefault(h["chunk_id"], h)

    combined = []
    for chunk_id, chunk in all_chunks.items():
        d_score = dense_norm.get(chunk_id, 0.0)
        s_score = sparse_norm.get(chunk_id, 0.0)
        final_score = alpha * d_score + (1 - alpha) * s_score
        combined.append({**chunk, "final_score": final_score})

    combined.sort(key=lambda c: c["final_score"], reverse=True)
    return combined[:top_k]


if __name__ == "__main__":
    import sys
    query = sys.argv[1] if len(sys.argv) > 1 else "Quelle est la fréquence de résonance ?"
    results = hybrid_search(query)
    for r in results:
        print(f"[{r['final_score']:.3f}] {r['metadata']['source']} p.{r['metadata']['page_number']} -> {r['text'][:100]}...")
