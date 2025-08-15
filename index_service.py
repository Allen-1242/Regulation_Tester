# index_service.py
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import numpy as np
import faiss
import json
import os

# -------- Settings ----------
INDEX_PATH = os.getenv("INDEX_PATH", "ivf.index")
ID_MAP_PATH = os.getenv("ID_MAP_PATH", "id_map.json")
API_TOKEN = os.getenv("API_TOKEN", "")  # optional bearer token
NPROBE = int(os.getenv("NPROBE", "16"))
USE_IP = os.getenv("USE_IP", "false").lower() == "true"  # inner product vs L2

# Optional: load a server-side embedder (uncomment & pip install if using)
# from sentence_transformers import SentenceTransformer
# EMB_MODEL_NAME = os.getenv("EMB_MODEL_NAME", "all-MiniLM-L6-v2")
# EMB = SentenceTransformer(EMB_MODEL_NAME)

app = FastAPI(title="Centroid Index Service")

# -------- Load index & id map once ----------
if not os.path.exists(INDEX_PATH):
    raise RuntimeError(f"Missing index at {INDEX_PATH}")

INDEX = faiss.read_index(INDEX_PATH)
D = INDEX.d

try:
    INDEX.nprobe = NPROBE
except Exception:
    pass

ID_MAP: Dict[int, Any] = {}
if os.path.exists(ID_MAP_PATH):
    with open(ID_MAP_PATH, "r") as f:
        ID_MAP = {int(k): v for k, v in json.load(f).items()}

def auth_or_403(authorization: Optional[str]):
    if not API_TOKEN:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=403, detail="Forbidden")
    token = authorization.split(" ", 1)[1].strip()
    if token != API_TOKEN:
        raise HTTPException(status_code=403, detail="Forbidden")


# -------- Request/Response models ----------
class SearchVecReq(BaseModel):
    vectors: List[List[float]]  # shape [N, d]
    topk: int = 10
    nprobe: Optional[int] = None

class SearchTextReq(BaseModel):
    texts: List[str]
    topk: int = 10
    nprobe: Optional[int] = None

class SearchRes(BaseModel):
    ids: List[List[int]]
    scores: List[List[float]]
    payloads: List[List[Optional[Dict[str, Any]]]]
    d: int


# -------- Helpers ----------
def _search(vectors: np.ndarray, topk: int, nprobe: Optional[int]):
    if vectors.dtype != np.float32:
        vectors = vectors.astype(np.float32)
    if USE_IP:
        # normalize for cosine similarity if index is IP and vectors unnormalized
        faiss.normalize_L2(vectors)
    if nprobe is not None:
        try:
            INDEX.nprobe = int(nprobe)
        except Exception:
            pass
    scores, ids = INDEX.search(vectors, topk)
    return scores, ids


# -------- Endpoints ----------
@app.get("/healthz")
def healthz():
    return {"ok": True, "d": int(D), "nprobe": getattr(INDEX, "nprobe", None)}

@app.post("/search_vec", response_model=SearchRes)
def search_vec(req: SearchVecReq, authorization: Optional[str] = Header(default=None)):
    auth_or_403(authorization)
    vec = np.array(req.vectors, dtype=np.float32)
    if vec.ndim != 2 or vec.shape[1] != D:
        raise HTTPException(status_code=400, detail=f"Expected vectors shape [N,{D}]")
    scores, ids = _search(vec, req.topk, req.nprobe)
    all_ids = ids.tolist()
    all_scores = scores.tolist()
    all_payloads = [[ID_MAP.get(int(i)) if int(i) != -1 else None for i in row] for row in all_ids]
    return {"ids": all_ids, "scores": all_scores, "payloads": all_payloads, "d": int(D)}

# If you want server-side embedding, uncomment this endpoint and the imports above.
# @app.post("/search_text", response_model=SearchRes)
# def search_text(req: SearchTextReq, authorization: Optional[str] = Header(default=None)):
#     auth_or_403(authorization)
#     if not req.texts:
#         raise HTTPException(status_code=400, detail="No texts")
#     embs = EMB.encode(req.texts, normalize_embeddings=USE_IP)
#     embs = np.array(embs, dtype=np.float32)
#     scores, ids = _search(embs, req.topk, req.nprobe)
#     all_ids = ids.tolist()
#     all_scores = scores.tolist()
#     all_payloads = [[ID_MAP.get(int(i)) if int(i) != -1 else None for i in row] for row in all_ids]
#     return {"ids": all_ids, "scores": all_scores, "payloads": all_payloads, "d": int(D)}
