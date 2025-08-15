import json
import lzma
import os
import re
import unicodedata
from collections import defaultdict

# --------- configure these two paths ----------
INPUT_FILE  = "train.uscode.jsonl.xz"      # or "train.uscode.jsonl"
OUTPUT_FILE = "uscode_stitched.jsonl.xz"
# ---------------------------------------------

# Patterns for parsing subsection keys and ordering
PAREN_LOWER = re.compile(r'^\([a-z]\)$')
PAREN_UPPER = re.compile(r'^\([A-Z]\)$')
PAREN_NUM   = re.compile(r'^\(\d+\)$')
PAREN_ROMAN = re.compile(r'^\([ivxlcdm]+\)$', re.IGNORECASE)

# If your JSONL has raw Unicode punctuation, normalize a bit
SMARTS = {
    "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-",
    "\u00A0": " ",  # NBSP
}

def norm(s: str) -> str:
    if not s: return ""
    s = unicodedata.normalize("NFC", s)
    for k, v in SMARTS.items():
        s = s.replace(k, v)
    return " ".join(s.split()).strip()

def open_maybe_xz(path, mode):
    if path.endswith(".xz"):
        # 'rt' (read text) or 'wt' (write text)
        return lzma.open(path, mode, encoding="utf-8")
    # fallback to normal open
    if "r" in mode:
        return open(path, mode.replace("t",""), encoding="utf-8")
    else:
        # writing text
        return open(path, mode.replace("t",""), encoding="utf-8")

def split_subsection_key(key: str):
    """
    "(a)(1)(A)" -> ["(a)","(1)","(A)"]
    ""          -> []
    """
    if not key:
        return []
    # tokens are already parenthetical; split by ')(' boundaries
    # safer: find all occurrences of '(...)'
    return re.findall(r'\([^\)]+\)', key)

def roman_tuple(token: str):
    # rough roman ordering: by (length, value-ish string), we don’t need exact value for ordering across types
    t = token.strip("()").lower()
    return (len(t), t)

def subsection_sort_key(subkey: str):
    """
    Produce a tuple that reflects legal ordering across levels:
      lower letters -> numbers -> upper letters -> roman -> others
    Each level contributes one piece to the tuple. Empty subsection sorts before any specific one.
    """
    if not subkey:
        # root-level text directly under the section heading
        return ((0, -1),)  # ensure it comes first

    tokens = split_subsection_key(subkey)
    key_parts = []
    for t in tokens:
        if PAREN_LOWER.match(t):
            key_parts.append((1, ord(t[1]) - 97))            # (a)=0, (b)=1, ...
        elif PAREN_NUM.match(t):
            key_parts.append((2, int(t[1:-1])))              # (1)=1, (2)=2, ...
        elif PAREN_UPPER.match(t):
            key_parts.append((3, ord(t[1]) - 65))            # (A)=0, (B)=1, ...
        elif PAREN_ROMAN.match(t):
            key_parts.append((4, roman_tuple(t)))            # e.g., (i), (ii), (iii)
        else:
            key_parts.append((9, t))                         # unknowns go last
    return tuple(key_parts)

# Group text by (title, section, subsection)
groups = defaultdict(list)

with open_maybe_xz(INPUT_FILE, "rt") as fin:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue

        title = (rec.get("title") or "").strip()
        section = (rec.get("section") or "").strip()
        subsection = (rec.get("subsection") or "").strip()
        text = rec.get("text") or ""

        # normalize lighty; keep deliberate newlines inside text
        title = norm(title)
        section = norm(section)
        subsection = subsection.strip()  # don't collapse content—ordering relies on tokens
        text = text.strip()

        if not title or not section or not text:
            continue

        groups[(title, section, subsection)].append(text)

# Stitch per (title, section, subsection)
stitched = defaultdict(str)
for key, fragments in groups.items():
    # preserve sentences/paragraph breaks between fragments
    stitched_text = "\n\n".join(t for t in fragments if t)
    stitched[key] = stitched_text

# Now sort by (title, section), then number-aware subsection order
# and write out in that order:
with open_maybe_xz(OUTPUT_FILE, "wt") as fout:
    # Build index: (title, section) -> list of (subsection, text)
    by_section = defaultdict(list)
    for (title, section, subsection), text in stitched.items():
        by_section[(title, section)].append((subsection, text))

    for (title, section), items in by_section.items():
        # sort subsections: ROOT (empty) first, then (a), (b), (1), (A), (i), ...
        items.sort(key=lambda it: subsection_sort_key(it[0]))
        for subsection, text in items:
            obj = {
                "title": title,
                "section": section,
                "subsection": subsection,  # "" for root under section heading
                "text": text
            }
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

print(f"Stitched file saved to {OUTPUT_FILE}")
