# uscode_embed.py
from __future__ import annotations
import numpy as np
import voyageai
from uscode_core import l2_normalize

class VoyageEmbedder:
    def __init__(self, api_key: str | None = None, model: str = "voyage-law-2"):
        self.client = voyageai.Client(api_key=api_key)  # uses VOYAGE_API_KEY if None
        self.model = model

    def embed_docs(self, texts, batch_size: int = 128) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            resp = self.client.embed(batch, model=self.model, input_type="document")
            vecs.extend(np.asarray(v, dtype=np.float32) for v in resp.embeddings)
        arr = np.vstack(vecs) if vecs else np.zeros((0, 1024), dtype=np.float32)
        return l2_normalize(arr)

    def embed_query(self, query: str) -> np.ndarray:
        resp = self.client.embed([query], model=self.model, input_type="query")
        arr = np.asarray(resp.embeddings[0], dtype=np.float32)[None, :]
        return l2_normalize(arr)
