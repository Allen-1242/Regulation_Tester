# uscode_embed_subset_first.py
# Subset FIRST -> then embed -> build FAISS indices -> search
from __future__ import annotations

import json, lzma, os, re
from dataclasses import dataclass, field
from typing import Optional, Iterable, List, Dict, Tuple, Set

import numpy as np

# pip install faiss-cpu
import faiss  # type: ignore

# pip install voyageai
import voyageai


# -----------------------------
# Config and basic utilities
# -----------------------------
@dataclass
class Config:
    inpath: str = "uscode_subsections_clean.jsonl.xz"
    title_whitelist: Optional[Set[str]] = None          # e.g., {"18"}
    section_whitelist: Optional[Set[str]] = None        # e.g., {"§1343","§1030"}
    require_subsection: bool = True                     # only leaf chunks like (a)(1)(A)
    max_records: Optional[int] = None                   # cap for testing

_whitespace_re = re.compile(r"\s+")

def _sanitize_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-§\(\)]+", "_", s)

def _preview(txt: str, n: int = 220) -> str:
    t = _whitespace_re.sub(" ", txt).strip()
    return (t[:n] + "…") if len(t) > n else t

def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


# -----------------------------
# Subsetting
# -----------------------------
def subset_records(cfg: Config) -> List[Dict]:
    """Read jsonl.xz and return a filtered list of records with keys:
       id, title, section, subsection, text
    """
    out: List[Dict] = []
    title_w = set(cfg.title_whitelist) if cfg.title_whitelist else None
    section_w = set(cfg.section_whitelist) if cfg.section_whitelist else None

    with lzma.open(cfg.inpath, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            title = str(rec.get("title", "")).strip()
            section = str(rec.get("section", "")).strip()
            subsection = str(rec.get("subsection", "")).strip()
            text = rec.get("text", "")

            if title_w and title not in title_w:
                continue
            if section_w and section not in section_w:
                continue
            if cfg.require_subsection:
                # Skip roots or empty subsections
                if not subsection or subsection.lower() == "root":
                    continue
            rid = rec.get("id") or _sanitize_id(f"title{title}_{section}_{subsection}")
            out.append({
                "id": rid,
                "title": title,
                "section": section,
                "subsection": subsection,
                "text": text,
            })
            if cfg.max_records and len(out) >= cfg.max_records:
                break
    return out


# -----------------------------
# Embedding (Voyage)
# -----------------------------
class VoyageEmbedder:
    def __init__(self, api_key: Optional[str] = None, model: str = "voyage-law-2"):
        # Uses VOYAGE_API_KEY env if api_key is None
        self.client = voyageai.Client(api_key=api_key)
        self.model = model

    def embed_docs(self, texts: List[str], batch_size: int = 128) -> np.ndarray:
        """Embeds long statute text; returns (N, D) float32 normalized vectors."""
        vecs: List[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.client.embed(batch, model=self.model, input_type="document")
            vecs.extend(np.asarray(v, dtype=np.float32) for v in resp.embeddings)
        arr = np.vstack(vecs) if vecs else np.zeros((0, 1024), dtype=np.float32)
        return _l2_normalize(arr)

    def embed_query(self, query: str) -> np.ndarray:
        """Embeds a query; returns (1, D) float32 normalized vector."""
        resp = self.client.embed([query], model=self.model, input_type="query")
        arr = np.asarray(resp.embeddings[0], dtype=np.float32)[None, :]
        return _l2_normalize(arr)


# -----------------------------
# Index building
# -----------------------------
def _write_jsonl(path: str, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def _read_jsonl(path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def _build_faiss_ip_index(vecs: np.ndarray) -> faiss.Index:
    # Cosine search = inner product on L2-normalized vectors
    d = vecs.shape[1]
    idx = faiss.IndexFlatIP(d)
    if vecs.shape[0]:
        idx.add(vecs.astype(np.float32))
    return idx

def build_indices_from_subset(
    subset: List[Dict],
    out_prefix: str,
    api_key: Optional[str] = None,
    model: str = "voyage-law-2",
    batch_size: int = 128,
) -> Dict[str, str]:
    """Build leaf and section-centroid FAISS indices from a pre-filtered subset.
       Returns paths dict.
    """
    if not subset:
        raise ValueError("subset is empty")

    emb = VoyageEmbedder(api_key=api_key, model=model)

    # 1) Leaf index (subsections)
    leaf_texts = [r["text"] for r in subset]
    leaf_vecs = emb.embed_docs(leaf_texts, batch_size=batch_size)  # (N, D)
    leaf_index = _build_faiss_ip_index(leaf_vecs)

    leaf_meta_path = f"{out_prefix}_leaf_meta.jsonl"
    leaf_index_path = f"{out_prefix}_leaf.index"
    _write_jsonl(leaf_meta_path, subset)
    faiss.write_index(leaf_index, leaf_index_path)

    # 2) Section centroids (backstop / recall)
    #    Group leaf vectors by (title, section) and average
    groups: Dict[Tuple[str, str], List[int]] = {}
    for i, r in enumerate(subset):
        key = (r["title"], r["section"])
        groups.setdefault(key, []).append(i)

    centroid_meta: List[Dict] = []
    centroid_vecs_list: List[np.ndarray] = []
    for (title, section), idxs in groups.items():
        gvec = leaf_vecs[idxs, :].mean(axis=0, keepdims=True)  # average, stays normalized enough for IP
        gvec = _l2_normalize(gvec)
        centroid_vecs_list.append(gvec)
        centroid_meta.append({
            "id": _sanitize_id(f"centroid_{title}_{section}"),
            "title": title,
            "section": section,
            "subsection": "",     # intentionally blank to mark parent
            "text": "",           # optional (we search to route to leaves)
        })

    centroid_vecs = np.vstack(centroid_vecs_list) if centroid_vecs_list else np.zeros((0, leaf_vecs.shape[1]), dtype=np.float32)
    centroid_index = _build_faiss_ip_index(centroid_vecs)

    centroid_meta_path = f"{out_prefix}_centroid_meta.jsonl"
    centroid_index_path = f"{out_prefix}_centroid.index"
    _write_jsonl(centroid_meta_path, centroid_meta)
    faiss.write_index(centroid_index, centroid_index_path)

    return {
        "leaf_meta": leaf_meta_path,
        "leaf_index": leaf_index_path,
        "centroid_meta": centroid_meta_path,
        "centroid_index": centroid_index_path,
        "model": model,
    }


# -----------------------------
# Search
# -----------------------------
def _faiss_search(index: faiss.Index, qvec: np.ndarray, topk: int) -> Tuple[np.ndarray, np.ndarray]:
    if index.ntotal == 0:
        return np.zeros((1, 0), dtype=np.float32), np.zeros((1, 0), dtype=np.int64)
    D, I = index.search(qvec.astype(np.float32), topk)
    return D, I

def search_with_indices(
    query: str,
    paths: Dict[str, str],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    topk: int = 5,
    centroid_weight: float = 0.85,     # optional boost for centroid matches
) -> List[Dict]:
    """Search both leaf and centroid indices; prefer leaf matches and drop parent
       sections when a child is already present.
    """
    model = model or paths.get("model") or "voyage-law-2"
    emb = VoyageEmbedder(api_key=api_key, model=model)

    # Load indices + meta
    leaf_idx = faiss.read_index(paths["leaf_index"])
    leaf_meta = _read_jsonl(paths["leaf_meta"])
    cent_idx = faiss.read_index(paths["centroid_index"])
    cent_meta = _read_jsonl(paths["centroid_meta"])

    q = emb.embed_query(query)  # (1, D)

    # Search leaves
    D_leaf, I_leaf = _faiss_search(leaf_idx, q, topk=topk * 2)
    D_leaf, I_leaf = D_leaf[0], I_leaf[0]

    # Search centroids (backstop)
    D_cent, I_cent = _faiss_search(cent_idx, q, topk=topk * 2)
    D_cent, I_cent = D_cent[0] * centroid_weight, I_cent[0]

    # Collect leaf hits first (prefer more specific)
    results: List[Tuple[float, Dict]] = []
    seen_sections: Set[Tuple[str, str]] = set()

    for score, idx in zip(D_leaf, I_leaf):
        if idx < 0:
            continue
        m = leaf_meta[int(idx)]
        key = (m["title"], m["section"])
        seen_sections.add(key)
        results.append((
            float(score),
            {
                "score": float(score),
                "title": m["title"],
                "section": m["section"],
                "subsection": m.get("subsection", ""),
                "id": m.get("id", ""),
                "preview": _preview(m.get("text", "")),
            },
        ))

    # Add centroid hits only for sections not already represented by a leaf
    for score, idx in zip(D_cent, I_cent):
        if idx < 0:
            continue
        m = cent_meta[int(idx)]
        key = (m["title"], m["section"])
        if key in seen_sections:
            continue
        results.append((
            float(score),
            {
                "score": float(score),
                "title": m["title"],
                "section": m["section"],
                "subsection": "",    # parent
                "id": m.get("id", ""),
                "preview": "(section centroid)",
            },
        ))

    # Sort and trim
    results.sort(key=lambda x: x[0], reverse=True)
    out = [r for _, r in results[:topk]]
    return out
