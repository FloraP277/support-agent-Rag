"""Embedders behind one interface.

`lsa` is the offline default: TF-IDF (word 1-2 grams) reduced with truncated SVD and
L2-normalised. It is fitted on the help-center corpus at ingest time and saved, so queries
are embedded with exactly the same model. It is weaker than a neural embedding model, and
that is the point of measuring vector-only vs hybrid search on the eval set.
"""
from __future__ import annotations

import os
import pickle

import numpy as np

from .config import EMBED_DIM, EMBEDDER, ROOT

MODEL_PATH = ROOT / "db" / "lsa.pkl"


class LSAEmbedder:
    name = "lsa-tfidf-svd"

    def __init__(self, fit_corpus: list[str] | None = None, dim: int = EMBED_DIM):
        if fit_corpus is not None:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
            X = self.tfidf.fit_transform(fit_corpus)
            self.svd = TruncatedSVD(n_components=min(dim, X.shape[1] - 1), random_state=0).fit(X)
            MODEL_PATH.parent.mkdir(exist_ok=True)
            MODEL_PATH.write_bytes(pickle.dumps((self.tfidf, self.svd)))
        else:
            self.tfidf, self.svd = pickle.loads(MODEL_PATH.read_bytes())

    def embed(self, texts: list[str]) -> np.ndarray:
        v = self.svd.transform(self.tfidf.transform(texts))
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return (v / np.where(n == 0, 1, n)).astype(np.float32)


class VoyageEmbedder:  # used when VOYAGE_API_KEY is set and EMBEDDER=voyage
    name = "voyage-3.5-lite"

    def __init__(self, **_):
        import voyageai
        self.client = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 128):
            out += self.client.embed(texts[i:i + 128], model=self.name).embeddings
        return np.asarray(out, dtype=np.float32)


class OpenAIEmbedder:  # EMBEDDER=openai
    name = "text-embedding-3-small"

    def __init__(self, **_):
        from openai import OpenAI
        self.client = OpenAI()

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 256):
            r = self.client.embeddings.create(model=self.name, input=texts[i:i + 256])
            out += [d.embedding for d in r.data]
        return np.asarray(out, dtype=np.float32)


def get_embedder(fit_corpus: list[str] | None = None, kind: str = EMBEDDER):
    if kind == "lsa":
        return LSAEmbedder(fit_corpus=fit_corpus)
    if kind == "voyage":
        return VoyageEmbedder()
    if kind == "openai":
        return OpenAIEmbedder()
    raise ValueError(kind)
