# uscode_index_search.py
from __future__ import annotations
from typing import List, Dict, Tuple, Optional, Set
import numpy as np
import faiss

from uscode_core import write_jsonl, read_jsonl, l2_normalize, sanitize_id, preview
from uscode_embed import VoyageEmbedder

def _build_faiss_ip_index(vecs: np.ndarray) -> faiss.Index:
    d = vecs.shape[1] if vecs.size else 1024
    idx = faiss.IndexFlatIP(d)  # cosine via IP on L2-normalized vectors
    if vecs.size:
        idx.add(vecs.astype(np.float32))
    return idx

def build_indices_from_subset(
    subset: List[Dict],
    out_prefix: str,
    api_key: Optional[str] = None,
    model: str = "voyage-law-2",
    batch_size: int = 128,
) -> Dict[str, str]:
    if not subset:
        raise ValueError("subset is empty")
    emb = VoyageEmbedder(api_key=api_key, model=model)

    # Leaf embeddings
    leaf_texts = [r["text"] for r in subset]
    leaf_vecs = emb.embed_docs(leaf_texts, batch_size=batch_size)
    leaf_index = _build_faiss_ip_index(leaf_vecs)
    leaf_meta_path = f"{out_prefix}_leaf_meta.jsonl"
    leaf_index_path = f"{out_prefix}_leaf.index"
    write_jsonl(leaf_meta_path, subset)
    faiss.write_index(leaf_index, leaf_index_path)

    # Section centroids (backstop)
    groups: Dict[Tuple[str, str], List[int]] = {}
    for i, r in enumerate(subset):
        groups.setdefault((r["title"], r["section"]), []).append(i)

    centroid_meta: List[Dict] = []
    cvecs = []
    for (title, section), idxs in groups.items():
        g = l2_normalize(leaf_vecs[idxs, :].mean(axis=0, keepdims=True))
        cvecs.append(g)
        centroid_meta.append({
            "id": sanitize_id(f"centroid_{title}_{section}"),
            "title": title,
            "section": section,
            "subsection": "",
            "text": "",
        })

    centroid_vecs = np.vstack(cvecs) if cvecs else np.zeros((0, leaf_vecs.shape[1]), dtype=np.float32)
    centroid_index = _build_faiss_ip_index(centroid_vecs)
    centroid_meta_path = f"{out_prefix}_centroid_meta.jsonl"
    centroid_index_path = f"{out_prefix}_centroid.index"
    write_jsonl(centroid_meta_path, centroid_meta)
    faiss.write_index(centroid_index, centroid_index_path)

    return {
        "leaf_meta": leaf_meta_path,
        "leaf_index": leaf_index_path,
        "centroid_meta": centroid_meta_path,
        "centroid_index": centroid_index_path,
        "model": model,
    }

def _faiss_search(index: faiss.Index, qvec: np.ndarray, topk: int):
    if index.ntotal == 0:
        return np.zeros((1, 0), dtype=np.float32), np.zeros((1, 0), dtype=np.int64)
    return index.search(qvec.astype(np.float32), topk)

def search_with_indices(
    query: str,
    paths: Dict[str, str],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    topk: int = 5,
    centroid_weight: float = 0.85,
) -> List[Dict]:
    model = model or paths.get("model") or "voyage-law-2"
    emb = VoyageEmbedder(api_key=api_key, model=model)

    leaf_idx = faiss.read_index(paths["leaf_index"])
    cent_idx = faiss.read_index(paths["centroid_index"])
    leaf_meta = read_jsonl(paths["leaf_meta"])
    cent_meta = read_jsonl(paths["centroid_meta"])

    q = emb.embed_query(query)

    D_leaf, I_leaf = _faiss_search(leaf_idx, q, topk=topk*2)
    D_leaf, I_leaf = D_leaf[0], I_leaf[0]

    D_cent, I_cent = _faiss_search(cent_idx, q, topk=topk*2)
    D_cent, I_cent = (D_cent[0] * centroid_weight), I_cent[0]

    results: List[Tuple[float, Dict]] = []
    seen_sections: Set[Tuple[str, str]] = set()

    for s, i in zip(D_leaf, I_leaf):
        if i < 0: continue
        m = leaf_meta[int(i)]
        key = (m["title"], m["section"])
        seen_sections.add(key)
        results.append((float(s), {
            "score": float(s),
            "title": m["title"],
            "section": m["section"],
            "subsection": m.get("subsection",""),
            "id": m.get("id",""),
            "preview": preview(m.get("text","")),
        }))

    for s, i in zip(D_cent, I_cent):
        if i < 0: continue
        m = cent_meta[int(i)]
        key = (m["title"], m["section"])
        if key in seen_sections: continue
        results.append((float(s), {
            "score": float(s),
            "title": m["title"],
            "section": m["section"],
            "subsection": "",
            "id": m.get("id",""),
            "preview": "(section centroid)",
        }))

    results.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in results[:topk]]
