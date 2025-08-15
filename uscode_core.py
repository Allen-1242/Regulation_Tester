# uscode_core.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Set, List, Dict
import re, json
import numpy as np

_whitespace_re = re.compile(r"\s+")

@dataclass
class Config:
    inpath: str = "uscode_subsections_clean.jsonl.xz"
    title_whitelist: Optional[Set[str]] = None
    section_whitelist: Optional[Set[str]] = None
    require_subsection: bool = True
    max_records: Optional[int] = None

def sanitize_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-§\(\)]+", "_", s)

def preview(txt: str, n: int = 220) -> str:
    t = _whitespace_re.sub(" ", (txt or "")).strip()
    return (t[:n] + "…") if len(t) > n else t

def l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms

def write_jsonl(path: str, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def read_jsonl(path: str) -> List[Dict]:
    out: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
