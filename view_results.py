from collections import Counter
from uscode_core import Config
from uscode_subset import subset_records

cfg = Config(
    inpath="uscode_subsections_clean.jsonl.xz",
    title_whitelist={"18"},
    require_subsection=True,
    max_records=None
)
subset = subset_records(cfg)
print("records:", len(subset))
print("some sections:", sorted({r["section"] for r in subset})[:25])
print("has §1343?", any(r["section"]=="§1343" for r in subset))
print("top sections:", Counter(r["section"] for r in subset).most_common(10))
