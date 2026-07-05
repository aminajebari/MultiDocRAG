"""
src/embeddings.py
==================
ÉTAPE 4 du pipeline : transformer chaque chunk de texte en vecteur numérique
("embedding") qui capture son SENS. Deux chunks qui parlent de la même chose
auront des vecteurs proches, même s'ils n'utilisent pas les mêmes mots.

On utilise sentence-transformers, qui charge un modèle pré-entraîné
(ex: BAAI/bge-m3) et transforme du texte en vecteur en une ligne de code.
"""

from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL_NAME

# On charge le modèle UNE SEULE FOIS (variable globale au niveau du module)
# car le chargement est coûteux (plusieurs secondes) — on ne veut pas le refaire
# à chaque appel de fonction.
_model = None


def get_embedding_model() -> SentenceTransformer:
    """Charge le modèle d'embedding (une seule fois, puis le réutilise)."""
    global _model
    if _model is None:
        print(f"Chargement du modèle d'embedding : {EMBEDDING_MODEL_NAME} (peut prendre 1-2 min la 1ère fois)...")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Transforme une liste de textes en une liste de vecteurs.
    Utilisé en masse lors de l'indexation (plusieurs centaines de chunks d'un coup).
    """
    model = get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """
    Transforme UNE SEULE question utilisateur en vecteur.
    Utilisé au moment du retrieval (recherche), pas de l'indexation.
    """
    model = get_embedding_model()
    embedding = model.encode([query], normalize_embeddings=True)
    return embedding[0].tolist()


if __name__ == "__main__":
    vecs = embed_texts(["Le protocole IEC 61850 définit...", "La courbe de puissance montre..."])
    print(f"{len(vecs)} vecteurs générés, dimension = {len(vecs[0])}")
