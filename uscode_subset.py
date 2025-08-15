# uscode_subset.py
from __future__ import annotations
import json, lzma
from typing import List, Dict
from uscode_core import Config, sanitize_id

def subset_records(cfg: Config) -> List[Dict]:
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
            if cfg.require_subsection and (not subsection or subsection.lower() == "root"):
                continue

            rid = rec.get("id") or sanitize_id(f"title{title}_{section}_{subsection}")
            out.append({"id": rid, "title": title, "section": section,
                        "subsection": subsection, "text": text})

            if cfg.max_records and len(out) >= cfg.max_records:
                break
    return out
