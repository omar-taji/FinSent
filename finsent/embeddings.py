"""Embeddings de phrases : un seul modèle multilingue pour tout le projet (questions en français possibles)."""
from functools import lru_cache

import numpy as np

from finsent.data import DATA

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def encodeur():
    from sentence_transformers import SentenceTransformer
    # Sur CPU : la mémoire du GPU est laissée au LLM (Ollama)
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def encoder(phrases):
    """Vecteurs normalisés : le produit scalaire donne directement la similarité cosinus."""
    return encodeur().encode(list(phrases), normalize_embeddings=True, batch_size=64, show_progress_bar=False)


@lru_cache(maxsize=1)
def embeddings_train():
    """Embeddings des 3386 phrases d'entraînement, calculés une fois puis relus sur le disque."""
    from finsent.data import get_splits
    chemin = DATA / "embeddings_train.npy"
    train, _, _ = get_splits()
    if chemin.exists():
        emb = np.load(chemin)
        if len(emb) == len(train):
            return emb
    print("  Calcul des embeddings du train (une seule fois)...")
    emb = encoder(train["sentence"])
    chemin.parent.mkdir(exist_ok=True)
    np.save(chemin, emb)
    return emb
